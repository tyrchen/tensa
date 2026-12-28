// Zero-Sync GPU Grouped-MoE Forward & Backward CUDA Kernels (`clade:DES-545` §2.3 #3,
// `clade:PLAN-125` PR-5.1).
//
// Supports up to 256 experts, top-K <= 16, SwiGLU and ReLU^2 (Nemotron-H) expert MLPs,
// GPU-built expert tile work-tables (zero host synchronization, zero warp divergence across
// experts), Switch Aux Load-Balance Loss, and Router Z-Loss with exact end-to-end gradients.

#include "common.cuh"

static constexpr uint MOE_TR_MAX_EXPERTS = 256u;
static constexpr uint MOE_TR_MAX_TOP_K = 16u;
static constexpr uint MOE_TR_TILE_M = 16u;
static constexpr uint MOE_TR_TILE_N = 16u;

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

TENSA_KERNEL moe_router_topk_softmax_fwd_f32(
    TENSA_GRID_PARAM,
    const float* router_logits,
    float* softmax_probs,
    float* lse_out,
    uint* topk_ids,
    float* topk_weights,
    uint* expert_counts,
    float* expert_prob_sum,
    float* z_loss_accum,
    const MoeRouterTrainParams p
) {
    const uint t = thread_position_in_grid().x;
    if (t >= p.num_tokens) return;
    const uint e_cnt = p.num_experts;
    const uint k_cnt = p.top_k;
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
    atomicAdd(z_loss_accum, lse * lse);

    for (uint e = 0u; e < e_cnt; ++e) {
        float pr = softmax_probs[row_base + e] * inv_sum;
        softmax_probs[row_base + e] = pr;
        atomicAdd(expert_prob_sum + e, pr);
    }

    // Deterministic top-K extraction over `softmax_probs[t, 0..E)` using IEEE total order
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
        atomicAdd(expert_counts + best_e, 1u);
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

TENSA_KERNEL moe_expert_prefix_tiles_u32(
    TENSA_GRID_PARAM,
    const uint* expert_counts,
    const float* expert_prob_sum,
    const float* z_loss_accum,
    uint* expert_offsets,
    uint* expert_cursor,
    uint* tile_expert,
    uint* tile_start,
    uint* tile_rows,
    uint* tile_count_out,
    float* losses_out,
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
            const uint chunk = (rem > MOE_TR_TILE_M) ? MOE_TR_TILE_M : rem;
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

TENSA_KERNEL moe_permute_tokens_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const uint* topk_ids,
    const uint* expert_offsets,
    uint* expert_cursor,
    float* perm_x,
    uint* tok_k_to_slot,
    uint* perm_to_tok,
    const MoePermuteParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.total_slots) return;
    const uint t = gid / p.top_k;
    const uint e = topk_ids[gid];
    const uint local = atomicAdd(expert_cursor + e, 1u);
    const uint slot = expert_offsets[e] + local;
    tok_k_to_slot[gid] = slot;
    perm_to_tok[slot] = t;
    const ulong src_base = static_cast<ulong>(t) * p.hidden_dim;
    const ulong dst_base = static_cast<ulong>(slot) * p.hidden_dim;
    for (uint d = 0u; d < p.hidden_dim; ++d) {
        perm_x[dst_base + d] = __ldg(x + src_base + d);
    }
}

TENSA_KERNEL moe_grouped_gemm_fwd_f32(
    TENSA_GRID_PARAM,
    const float* perm_x,
    const float* expert_w,
    const uint* tile_expert,
    const uint* tile_start,
    const uint* tile_rows,
    const uint* tile_count,
    float* out_y,
    const MoeGroupedGemmParams p
) {
    const uint tile_id = threadgroup_position_in_grid().y;
    if (tile_id >= tile_count[0]) return;
    const uint col_tile = threadgroup_position_in_grid().x;
    const uint lx = thread_position_in_threadgroup().x;
    const uint ly = thread_position_in_threadgroup().y;

    const uint e = tile_expert[tile_id];
    const uint s0 = tile_start[tile_id];
    const uint rows = tile_rows[tile_id];
    const uint col = col_tile * MOE_TR_TILE_N + lx;

    __shared__ float sh_a[MOE_TR_TILE_M][MOE_TR_TILE_N];
    __shared__ float sh_b[MOE_TR_TILE_N][MOE_TR_TILE_N];

    const ulong w_expert_base = static_cast<ulong>(e) * p.out_dim * p.in_dim;
    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.in_dim; k0 += MOE_TR_TILE_N) {
        const uint k_a = k0 + lx;
        sh_a[ly][lx] = (ly < rows && k_a < p.in_dim)
            ? __ldg(perm_x + static_cast<ulong>(s0 + ly) * p.in_dim + k_a)
            : 0.0f;
        const uint k_b = k0 + ly;
        sh_b[ly][lx] = (col < p.out_dim && k_b < p.in_dim)
            ? __ldg(expert_w + w_expert_base + static_cast<ulong>(col) * p.in_dim + k_b)
            : 0.0f;
        __syncthreads();
        for (uint kk = 0u; kk < MOE_TR_TILE_N; ++kk) {
            acc = fmaf(sh_a[ly][kk], sh_b[kk][lx], acc);
        }
        __syncthreads();
    }
    if (ly < rows && col < p.out_dim) {
        out_y[static_cast<ulong>(s0 + ly) * p.out_dim + col] = acc;
    }
}

TENSA_KERNEL moe_grouped_gemm_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* d_y,
    const float* expert_w,
    const uint* tile_expert,
    const uint* tile_start,
    const uint* tile_rows,
    const uint* tile_count,
    float* d_x,
    const MoeGroupedGemmParams p
) {
    const uint tile_id = threadgroup_position_in_grid().y;
    if (tile_id >= tile_count[0]) return;
    const uint in_tile = threadgroup_position_in_grid().x;
    const uint lx = thread_position_in_threadgroup().x;
    const uint ly = thread_position_in_threadgroup().y;

    const uint e = tile_expert[tile_id];
    const uint s0 = tile_start[tile_id];
    const uint rows = tile_rows[tile_id];
    const uint col_in = in_tile * MOE_TR_TILE_N + lx;

    __shared__ float sh_dy[MOE_TR_TILE_M][MOE_TR_TILE_N];
    __shared__ float sh_w[MOE_TR_TILE_N][MOE_TR_TILE_N];

    const ulong w_expert_base = static_cast<ulong>(e) * p.out_dim * p.in_dim;
    float acc = 0.0f;
    for (uint o0 = 0u; o0 < p.out_dim; o0 += MOE_TR_TILE_N) {
        const uint o_dy = o0 + lx;
        sh_dy[ly][lx] = (ly < rows && o_dy < p.out_dim)
            ? __ldg(d_y + static_cast<ulong>(s0 + ly) * p.out_dim + o_dy)
            : 0.0f;
        const uint o_w = o0 + ly;
        sh_w[ly][lx] = (o_w < p.out_dim && col_in < p.in_dim)
            ? __ldg(expert_w + w_expert_base + static_cast<ulong>(o_w) * p.in_dim + col_in)
            : 0.0f;
        __syncthreads();
        for (uint kk = 0u; kk < MOE_TR_TILE_N; ++kk) {
            acc = fmaf(sh_dy[ly][kk], sh_w[kk][lx], acc);
        }
        __syncthreads();
    }
    if (ly < rows && col_in < p.in_dim) {
        const ulong idx = static_cast<ulong>(s0 + ly) * p.in_dim + col_in;
        if (p.act_mode != 0u) {
            d_x[idx] += acc;
        } else {
            d_x[idx] = acc;
        }
    }
}

TENSA_KERNEL moe_grouped_gemm_bwd_dw_f32(
    TENSA_GRID_PARAM,
    const float* d_y,
    const float* perm_x,
    const uint* tile_expert,
    const uint* tile_start,
    const uint* tile_rows,
    const uint* tile_count,
    float* d_w,
    const MoeGroupedGemmParams p
) {
    const uint tile_id = threadgroup_position_in_grid().z;
    if (tile_id >= tile_count[0]) return;
    const uint lx = thread_position_in_threadgroup().x;
    const uint ly = thread_position_in_threadgroup().y;
    const uint col_in = threadgroup_position_in_grid().x * MOE_TR_TILE_N + lx;
    const uint row_out = threadgroup_position_in_grid().y * MOE_TR_TILE_M + ly;

    const uint e = tile_expert[tile_id];
    const uint s0 = tile_start[tile_id];
    const uint rows = tile_rows[tile_id];

    // Shared-memory tiled outer-product reduction (16x less global HBM traffic)
    __shared__ float s_dy[MOE_TR_TILE_M][MOE_TR_TILE_M];
    __shared__ float s_x[MOE_TR_TILE_M][MOE_TR_TILE_N];

    // Thread (ly, lx) loads d_y[s0 + lx, row_out] and perm_x[s0 + ly, col_in]
    s_dy[ly][lx] = (lx < rows && row_out < p.out_dim)
        ? __ldg(d_y + static_cast<ulong>(s0 + lx) * p.out_dim + row_out)
        : 0.0f;
    s_x[ly][lx] = (ly < rows && col_in < p.in_dim)
        ? __ldg(perm_x + static_cast<ulong>(s0 + ly) * p.in_dim + col_in)
        : 0.0f;
    threadgroup_barrier();

    if (col_in >= p.in_dim || row_out >= p.out_dim) return;
    float acc = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < MOE_TR_TILE_M; ++r) {
        acc = fmaf(s_dy[ly][r], s_x[r][lx], acc);
    }
    const ulong dst = (static_cast<ulong>(e) * p.out_dim + row_out) * p.in_dim + col_in;
    atomicAdd(d_w + dst, acc);
}

TENSA_KERNEL moe_unpermute_combine_fwd_f32(
    TENSA_GRID_PARAM,
    const float* expert_out,
    const uint* tok_k_to_slot,
    const float* topk_weights,
    float* y_out,
    const MoePermuteParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.hidden_dim || t >= p.num_tokens) return;
    float acc = 0.0f;
    const ulong tk_base = static_cast<ulong>(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint slot = tok_k_to_slot[tk_base + k];
        const float w = topk_weights[tk_base + k];
        acc = fmaf(w, __ldg(expert_out + static_cast<ulong>(slot) * p.hidden_dim + d), acc);
    }
    y_out[static_cast<ulong>(t) * p.hidden_dim + d] = acc;
}

TENSA_KERNEL moe_unpermute_combine_bwd_f32(
    TENSA_GRID_PARAM,
    const float* d_y,
    const float* expert_out,
    const uint* tok_k_to_slot,
    const float* topk_weights,
    float* d_expert_out,
    float* d_topk_weights,
    const MoePermuteParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.total_slots) return;
    const uint t = gid / p.top_k;
    const uint slot = tok_k_to_slot[gid];
    const float w = topk_weights[gid];
    const ulong dy_base = static_cast<ulong>(t) * p.hidden_dim;
    const ulong sl_base = static_cast<ulong>(slot) * p.hidden_dim;
    float dw = 0.0f;
    for (uint d = 0u; d < p.hidden_dim; ++d) {
        const float g = __ldg(d_y + dy_base + d);
        d_expert_out[sl_base + d] = g * w;
        dw = fmaf(g, __ldg(expert_out + sl_base + d), dw);
    }
    d_topk_weights[gid] = dw;
}

TENSA_KERNEL moe_unpermute_dx_f32(
    TENSA_GRID_PARAM,
    const float* d_perm_x,
    const uint* tok_k_to_slot,
    float* d_x,
    const MoePermuteParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.hidden_dim || t >= p.num_tokens) return;
    float acc = 0.0f;
    const ulong tk_base = static_cast<ulong>(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint slot = tok_k_to_slot[tk_base + k];
        acc += __ldg(d_perm_x + static_cast<ulong>(slot) * p.hidden_dim + d);
    }
    d_x[static_cast<ulong>(t) * p.hidden_dim + d] = acc;
}

TENSA_KERNEL moe_router_bwd_f32(
    TENSA_GRID_PARAM,
    const float* softmax_probs,
    const float* lse_in,
    const uint* topk_ids,
    const float* topk_weights,
    const float* d_topk_weights,
    const uint* expert_counts,
    float* d_router_logits,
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

TENSA_KERNEL moe_relu2_act_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    const uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float v = fmaxf(__ldg(x + gid), 0.0f);
    y[gid] = v * v;
}

TENSA_KERNEL moe_relu2_act_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* d_y,
    float* d_x,
    const uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float v = fmaxf(__ldg(x + gid), 0.0f);
    d_x[gid] = 2.0f * v * __ldg(d_y + gid);
}

TENSA_KERNEL moe_silu_act_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    const uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float v = __ldg(x + gid);
    const float sig = 1.0f / (1.0f + expf(-v));
    y[gid] = v * sig;
}

TENSA_KERNEL moe_silu_act_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* d_y,
    float* d_x,
    const uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float v = __ldg(x + gid);
    const float sig = 1.0f / (1.0f + expf(-v));
    const float dsilu = sig * (1.0f + v * (1.0f - sig));
    d_x[gid] = __ldg(d_y + gid) * dsilu;
}

TENSA_KERNEL moe_swiglu_act_fwd_f32(
    TENSA_GRID_PARAM,
    const float* gate,
    const float* up,
    float* out,
    const uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float g = __ldg(gate + gid);
    const float u = __ldg(up + gid);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[gid] = (g * sig) * u;
}

TENSA_KERNEL moe_swiglu_act_bwd_f32(
    TENSA_GRID_PARAM,
    const float* gate,
    const float* up,
    const float* d_out,
    float* d_gate,
    float* d_up,
    const uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float g = __ldg(gate + gid);
    const float u = __ldg(up + gid);
    const float dy = __ldg(d_out + gid);
    const float sig = 1.0f / (1.0f + expf(-g));
    const float silu_g = g * sig;
    const float dsilu = sig * (1.0f + g * (1.0f - sig));
    d_gate[gid] = dy * u * dsilu;
    d_up[gid] = dy * silu_g;
}

TENSA_KERNEL moe_router_loss_bwd_f32(
    TENSA_GRID_PARAM,
    const float* softmax_probs,
    const float* lse_in,
    const uint* expert_counts,
    const float* d_aux_scalar,
    const float* d_z_scalar,
    float* d_router_logits,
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
