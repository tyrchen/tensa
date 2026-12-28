// Zero-Sync GPU Grouped-MoE Forward & Backward Metal Shaders (`clade:DES-545` §2.3 #3,
// `clade:PLAN-125` PR-5.1).
//
// 1:1 ABI and mathematical parity with `crates/ops/cuda/moe_train.cu` and
// `crates/ops/src/cpu_moe_train.rs`. Compiles cleanly across Metal 2.4 / 3.1 / 4.0 / 4.1.

#include <metal_stdlib>
using namespace metal;

constant uint MOE_TR_TILE_M_MTL = 16u;
constant uint MOE_TR_TILE_N_MTL = 16u;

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

static inline uint moe_f32_order_key(float v) {
    uint bits = as_type<uint>(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

static inline void moe_atomic_add_f32(device atomic_uint* addr, float val) {
    if (val == 0.0f) return;
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float next = as_type<float>(expected) + val;
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, as_type<uint>(next),
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

kernel void moe_router_topk_softmax_fwd_f32(
    device const float* router_logits [[buffer(0)]],
    device float* softmax_probs [[buffer(1)]],
    device float* lse_out [[buffer(2)]],
    device uint* topk_ids [[buffer(3)]],
    device float* topk_weights [[buffer(4)]],
    device atomic_uint* expert_counts [[buffer(5)]],
    device atomic_uint* expert_prob_sum [[buffer(6)]],
    device atomic_uint* z_loss_accum [[buffer(7)]],
    constant MoeRouterTrainParams& p [[buffer(8)]],
    uint t [[thread_position_in_grid]]
) {
    if (t >= p.num_tokens) return;
    uint e_cnt = p.num_experts;
    uint k_cnt = p.top_k;
    ulong row_base = ulong(t) * e_cnt;

    float max_v = -1e38f;
    for (uint e = 0u; e < e_cnt; ++e) {
        max_v = max(max_v, router_logits[row_base + e]);
    }
    float sum_e = 0.0f;
    for (uint e = 0u; e < e_cnt; ++e) {
        float ex = exp(router_logits[row_base + e] - max_v);
        softmax_probs[row_base + e] = ex;
        sum_e += ex;
    }
    float inv_sum = 1.0f / max(sum_e, 1e-30f);
    float lse = max_v + log(max(sum_e, 1e-30f));
    lse_out[t] = lse;
    moe_atomic_add_f32(z_loss_accum, lse * lse);

    for (uint e = 0u; e < e_cnt; ++e) {
        float pr = softmax_probs[row_base + e] * inv_sum;
        softmax_probs[row_base + e] = pr;
        moe_atomic_add_f32(expert_prob_sum + e, pr);
    }

    uint prev_key = 0u;
    uint prev_idx = 0u;
    bool has_prev = false;
    float w_sum = 0.0f;
    ulong tk_base = ulong(t) * k_cnt;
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
        atomic_fetch_add_explicit(expert_counts + best_e, 1u, memory_order_relaxed);
        prev_key = best_k;
        prev_idx = best_e;
        has_prev = true;
    }
    if (p.norm_topk_prob != 0u && w_sum > 0.0f) {
        float inv_w = 1.0f / w_sum;
        for (uint slot = 0u; slot < k_cnt; ++slot) {
            topk_weights[tk_base + slot] *= inv_w;
        }
    }
}

kernel void moe_expert_prefix_tiles_u32(
    device const uint* expert_counts [[buffer(0)]],
    device const float* expert_prob_sum [[buffer(1)]],
    device const float* z_loss_accum [[buffer(2)]],
    device uint* expert_offsets [[buffer(3)]],
    device uint* expert_cursor [[buffer(4)]],
    device uint* tile_expert [[buffer(5)]],
    device uint* tile_start [[buffer(6)]],
    device uint* tile_rows [[buffer(7)]],
    device uint* tile_count_out [[buffer(8)]],
    device float* losses_out [[buffer(9)]],
    constant MoeRouterTrainParams& p [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint e_cnt = p.num_experts;
    float n_f = float(p.num_tokens > 0u ? p.num_tokens : 1u);
    float nk_f = float((p.num_tokens * p.top_k) > 0u ? (p.num_tokens * p.top_k) : 1u);

    uint off = 0u;
    uint t_cnt = 0u;
    float aux_dot = 0.0f;
    for (uint e = 0u; e < e_cnt; ++e) {
        uint cnt = expert_counts[e];
        expert_offsets[e] = off;
        expert_cursor[e] = 0u;
        float f_e = float(cnt) / nk_f;
        float p_e = expert_prob_sum[e] / n_f;
        aux_dot += f_e * p_e;

        uint rem = cnt;
        uint cur = off;
        while (rem > 0u) {
            uint chunk = min(rem, MOE_TR_TILE_M_MTL);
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
    losses_out[0] = p.aux_loss_coef * float(e_cnt) * aux_dot;
    losses_out[1] = p.z_loss_coef * (z_loss_accum[0] / n_f);
}

kernel void moe_permute_tokens_f32(
    device const float* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uint* expert_offsets [[buffer(2)]],
    device atomic_uint* expert_cursor [[buffer(3)]],
    device float* perm_x [[buffer(4)]],
    device uint* tok_k_to_slot [[buffer(5)]],
    device uint* perm_to_tok [[buffer(6)]],
    constant MoePermuteParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_slots) return;
    uint t = gid / p.top_k;
    uint e = topk_ids[gid];
    uint local = atomic_fetch_add_explicit(expert_cursor + e, 1u, memory_order_relaxed);
    uint slot = expert_offsets[e] + local;
    tok_k_to_slot[gid] = slot;
    perm_to_tok[slot] = t;
    ulong src_base = ulong(t) * p.hidden_dim;
    ulong dst_base = ulong(slot) * p.hidden_dim;
    for (uint d = 0u; d < p.hidden_dim; ++d) {
        perm_x[dst_base + d] = x[src_base + d];
    }
}

kernel void moe_grouped_gemm_fwd_f32(
    device const float* perm_x [[buffer(0)]],
    device const float* expert_w [[buffer(1)]],
    device const uint* tile_expert [[buffer(2)]],
    device const uint* tile_start [[buffer(3)]],
    device const uint* tile_rows [[buffer(4)]],
    device const uint* tile_count [[buffer(5)]],
    device float* out_y [[buffer(6)]],
    constant MoeGroupedGemmParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]
) {
    uint tile_id = tg_pos.y;
    if (tile_id >= tile_count[0]) return;
    uint col = tg_pos.x * MOE_TR_TILE_N_MTL + lpos.x;
    uint e = tile_expert[tile_id];
    uint s0 = tile_start[tile_id];
    uint rows = tile_rows[tile_id];

    threadgroup float sh_a[MOE_TR_TILE_M_MTL][MOE_TR_TILE_N_MTL];
    threadgroup float sh_b[MOE_TR_TILE_N_MTL][MOE_TR_TILE_N_MTL];

    ulong w_expert_base = ulong(e) * p.out_dim * p.in_dim;
    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.in_dim; k0 += MOE_TR_TILE_N_MTL) {
        uint k_a = k0 + lpos.x;
        sh_a[lpos.y][lpos.x] = (lpos.y < rows && k_a < p.in_dim)
            ? perm_x[ulong(s0 + lpos.y) * p.in_dim + k_a]
            : 0.0f;
        uint k_b = k0 + lpos.y;
        sh_b[lpos.y][lpos.x] = (col < p.out_dim && k_b < p.in_dim)
            ? expert_w[w_expert_base + ulong(col) * p.in_dim + k_b]
            : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < MOE_TR_TILE_N_MTL; ++kk) {
            acc = fma(sh_a[lpos.y][kk], sh_b[kk][lpos.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lpos.y < rows && col < p.out_dim) {
        out_y[ulong(s0 + lpos.y) * p.out_dim + col] = acc;
    }
}

kernel void moe_grouped_gemm_bwd_dx_f32(
    device const float* d_y [[buffer(0)]],
    device const float* expert_w [[buffer(1)]],
    device const uint* tile_expert [[buffer(2)]],
    device const uint* tile_start [[buffer(3)]],
    device const uint* tile_rows [[buffer(4)]],
    device const uint* tile_count [[buffer(5)]],
    device float* d_x [[buffer(6)]],
    constant MoeGroupedGemmParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]
) {
    uint tile_id = tg_pos.y;
    if (tile_id >= tile_count[0]) return;
    uint col_in = tg_pos.x * MOE_TR_TILE_N_MTL + lpos.x;
    uint e = tile_expert[tile_id];
    uint s0 = tile_start[tile_id];
    uint rows = tile_rows[tile_id];

    threadgroup float sh_dy[MOE_TR_TILE_M_MTL][MOE_TR_TILE_N_MTL];
    threadgroup float sh_w[MOE_TR_TILE_N_MTL][MOE_TR_TILE_N_MTL];

    ulong w_expert_base = ulong(e) * p.out_dim * p.in_dim;
    float acc = 0.0f;
    for (uint o0 = 0u; o0 < p.out_dim; o0 += MOE_TR_TILE_N_MTL) {
        uint o_dy = o0 + lpos.x;
        sh_dy[lpos.y][lpos.x] = (lpos.y < rows && o_dy < p.out_dim)
            ? d_y[ulong(s0 + lpos.y) * p.out_dim + o_dy]
            : 0.0f;
        uint o_w = o0 + lpos.y;
        sh_w[lpos.y][lpos.x] = (o_w < p.out_dim && col_in < p.in_dim)
            ? expert_w[w_expert_base + ulong(o_w) * p.in_dim + col_in]
            : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < MOE_TR_TILE_N_MTL; ++kk) {
            acc = fma(sh_dy[lpos.y][kk], sh_w[kk][lpos.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lpos.y < rows && col_in < p.in_dim) {
        ulong idx = ulong(s0 + lpos.y) * p.in_dim + col_in;
        if (p.act_mode != 0u) {
            d_x[idx] += acc;
        } else {
            d_x[idx] = acc;
        }
    }
}

kernel void moe_grouped_gemm_bwd_dw_f32(
    device const float* d_y [[buffer(0)]],
    device const float* perm_x [[buffer(1)]],
    device const uint* tile_expert [[buffer(2)]],
    device const uint* tile_start [[buffer(3)]],
    device const uint* tile_rows [[buffer(4)]],
    device const uint* tile_count [[buffer(5)]],
    device atomic_uint* d_w [[buffer(6)]],
    constant MoeGroupedGemmParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]
) {
    uint tile_id = tg_pos.z;
    if (tile_id >= tile_count[0]) return;
    uint col_in = tg_pos.x * MOE_TR_TILE_N_MTL + lpos.x;
    uint row_out = tg_pos.y * MOE_TR_TILE_M_MTL + lpos.y;
    if (col_in >= p.in_dim || row_out >= p.out_dim) return;

    uint e = tile_expert[tile_id];
    uint s0 = tile_start[tile_id];
    uint rows = tile_rows[tile_id];
    float acc = 0.0f;
    for (uint r = 0u; r < rows; ++r) {
        float dy_v = d_y[ulong(s0 + r) * p.out_dim + row_out];
        float x_v = perm_x[ulong(s0 + r) * p.in_dim + col_in];
        acc = fma(dy_v, x_v, acc);
    }
    ulong dst = (ulong(e) * p.out_dim + row_out) * p.in_dim + col_in;
    moe_atomic_add_f32(d_w + dst, acc);
}

kernel void moe_unpermute_combine_fwd_f32(
    device const float* expert_out [[buffer(0)]],
    device const uint* tok_k_to_slot [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device float* y_out [[buffer(3)]],
    constant MoePermuteParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.hidden_dim || t >= p.num_tokens) return;
    float acc = 0.0f;
    ulong tk_base = ulong(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint slot = tok_k_to_slot[tk_base + k];
        float w = topk_weights[tk_base + k];
        acc = fma(w, expert_out[ulong(slot) * p.hidden_dim + d], acc);
    }
    y_out[ulong(t) * p.hidden_dim + d] = acc;
}

kernel void moe_unpermute_combine_bwd_f32(
    device const float* d_y [[buffer(0)]],
    device const float* expert_out [[buffer(1)]],
    device const uint* tok_k_to_slot [[buffer(2)]],
    device const float* topk_weights [[buffer(3)]],
    device float* d_expert_out [[buffer(4)]],
    device float* d_topk_weights [[buffer(5)]],
    constant MoePermuteParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_slots) return;
    uint t = gid / p.top_k;
    uint slot = tok_k_to_slot[gid];
    float w = topk_weights[gid];
    ulong dy_base = ulong(t) * p.hidden_dim;
    ulong sl_base = ulong(slot) * p.hidden_dim;
    float dw = 0.0f;
    for (uint d = 0u; d < p.hidden_dim; ++d) {
        float g = d_y[dy_base + d];
        d_expert_out[sl_base + d] = g * w;
        dw = fma(g, expert_out[sl_base + d], dw);
    }
    d_topk_weights[gid] = dw;
}

kernel void moe_unpermute_dx_f32(
    device const float* d_perm_x [[buffer(0)]],
    device const uint* tok_k_to_slot [[buffer(1)]],
    device float* d_x [[buffer(2)]],
    constant MoePermuteParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.hidden_dim || t >= p.num_tokens) return;
    float acc = 0.0f;
    ulong tk_base = ulong(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint slot = tok_k_to_slot[tk_base + k];
        acc += d_perm_x[ulong(slot) * p.hidden_dim + d];
    }
    d_x[ulong(t) * p.hidden_dim + d] = acc;
}

kernel void moe_router_bwd_f32(
    device const float* softmax_probs [[buffer(0)]],
    device const float* lse_in [[buffer(1)]],
    device const uint* topk_ids [[buffer(2)]],
    device const float* topk_weights [[buffer(3)]],
    device const float* d_topk_weights [[buffer(4)]],
    device const uint* expert_counts [[buffer(5)]],
    device float* d_router_logits [[buffer(6)]],
    constant MoeRouterTrainParams& p [[buffer(7)]],
    uint t [[thread_position_in_grid]]
) {
    if (t >= p.num_tokens) return;
    uint e_cnt = p.num_experts;
    uint k_cnt = p.top_k;
    ulong row_base = ulong(t) * e_cnt;
    ulong tk_base = ulong(t) * k_cnt;
    float n_f = float(p.num_tokens > 0u ? p.num_tokens : 1u);
    float nk_f = float((p.num_tokens * k_cnt) > 0u ? (p.num_tokens * k_cnt) : 1u);

    float sel_sum = 0.0f;
    float gw_dot_w = 0.0f;
    for (uint k = 0u; k < k_cnt; ++k) {
        uint id = topk_ids[tk_base + k];
        sel_sum += softmax_probs[row_base + id];
        gw_dot_w = fma(d_topk_weights[tk_base + k], topk_weights[tk_base + k], gw_dot_w);
    }
    float inv_sel = 1.0f / max(sel_sum, 1e-30f);

    float dot_p = 0.0f;
    for (uint e = 0u; e < e_cnt; ++e) {
        float pr = softmax_probs[row_base + e];
        float f_e = float(expert_counts[e]) / nk_f;
        float dp = p.aux_loss_coef * (float(e_cnt) / n_f) * f_e;
        for (uint k = 0u; k < k_cnt; ++k) {
            if (topk_ids[tk_base + k] == e) {
                float gw = d_topk_weights[tk_base + k];
                dp += (p.norm_topk_prob != 0u) ? ((gw - gw_dot_w) * inv_sel) : gw;
            }
        }
        dot_p = fma(pr, dp, dot_p);
    }

    float z_scale = 2.0f * p.z_loss_coef * lse_in[t] / n_f;
    for (uint e = 0u; e < e_cnt; ++e) {
        float pr = softmax_probs[row_base + e];
        float f_e = float(expert_counts[e]) / nk_f;
        float dp = p.aux_loss_coef * (float(e_cnt) / n_f) * f_e;
        for (uint k = 0u; k < k_cnt; ++k) {
            if (topk_ids[tk_base + k] == e) {
                float gw = d_topk_weights[tk_base + k];
                dp += (p.norm_topk_prob != 0u) ? ((gw - gw_dot_w) * inv_sel) : gw;
            }
        }
        d_router_logits[row_base + e] = pr * (dp - dot_p) + z_scale * pr;
    }
}

kernel void moe_relu2_act_fwd_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = max(x[gid], 0.0f);
    y[gid] = v * v;
}

kernel void moe_relu2_act_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* d_y [[buffer(1)]],
    device float* d_x [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = max(x[gid], 0.0f);
    d_x[gid] = 2.0f * v * d_y[gid];
}

kernel void moe_silu_act_fwd_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = x[gid];
    float sig = 1.0f / (1.0f + exp(-v));
    y[gid] = v * sig;
}

kernel void moe_silu_act_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* d_y [[buffer(1)]],
    device float* d_x [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = x[gid];
    float sig = 1.0f / (1.0f + exp(-v));
    float dsilu = sig * (1.0f + v * (1.0f - sig));
    d_x[gid] = d_y[gid] * dsilu;
}

kernel void moe_swiglu_act_fwd_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = gate[gid];
    float u = up[gid];
    float sig = 1.0f / (1.0f + exp(-g));
    out[gid] = (g * sig) * u;
}

kernel void moe_swiglu_act_bwd_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device const float* d_out [[buffer(2)]],
    device float* d_gate [[buffer(3)]],
    device float* d_up [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = gate[gid];
    float u = up[gid];
    float dy = d_out[gid];
    float sig = 1.0f / (1.0f + exp(-g));
    float silu_g = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    d_gate[gid] = dy * u * dsilu;
    d_up[gid] = dy * silu_g;
}

kernel void moe_router_loss_bwd_f32(
    device const float* softmax_probs [[buffer(0)]],
    device const float* lse_in [[buffer(1)]],
    device const uint* expert_counts [[buffer(2)]],
    device const float* d_aux_scalar [[buffer(3)]],
    device const float* d_z_scalar [[buffer(4)]],
    device float* d_router_logits [[buffer(5)]],
    constant MoeRouterTrainParams& p [[buffer(6)]],
    uint t [[thread_position_in_grid]]
) {
    if (t >= p.num_tokens) return;
    uint e_cnt = p.num_experts;
    uint k_cnt = p.top_k;
    ulong row_base = ulong(t) * e_cnt;
    float n_f = float(p.num_tokens > 0u ? p.num_tokens : 1u);
    float nk_f = float((p.num_tokens * k_cnt) > 0u ? (p.num_tokens * k_cnt) : 1u);
    float d_aux = d_aux_scalar[0] * p.aux_loss_coef;
    float d_z = d_z_scalar[0] * p.z_loss_coef;

    float dot_p = 0.0f;
    for (uint e = 0u; e < e_cnt; ++e) {
        float pr = softmax_probs[row_base + e];
        float f_e = float(expert_counts[e]) / nk_f;
        float dp = d_aux * (float(e_cnt) / n_f) * f_e;
        dot_p = fma(pr, dp, dot_p);
    }
    float z_scale = 2.0f * d_z * lse_in[t] / n_f;
    for (uint e = 0u; e < e_cnt; ++e) {
        float pr = softmax_probs[row_base + e];
        float f_e = float(expert_counts[e]) / nk_f;
        float dp = d_aux * (float(e_cnt) / n_f) * f_e;
        d_router_logits[row_base + e] = pr * (dp - dot_p) + z_scale * pr;
    }
}
