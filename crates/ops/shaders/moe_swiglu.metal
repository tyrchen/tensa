// Shared backend-generic zero-sync SwiGLU MoE Metal kernels (BF16 and MLX-Affine Q4)
// for `tensa-ops` (`clade:RFC-175`, `clade:DES-598`).
//
// Two-dispatch zero-atomic design:
//   1. `moe_swiglu_gate_up_{bf16,q4}`: computes `act[T, K, I] = silu(x @ W_gate^T) * (x @ W_up^T)`
//      directly indexing stacked expert banks `[E, I, D]` via GPU-resident `topk_idx[T, K]`.
//   2. `moe_swiglu_down_reduce_{bf16,q4}`: computes
//      `out[T, D] = shared_out[T, D] + sum_k topk_w[T, k] * (act[T, k] @ W_down[e]^T)`.

#include "tensa_bf16_compat.h"

struct SwiGluMoeParams {
    uint num_tokens;
    uint hidden_dim;
    uint inter_dim;
    uint num_experts;
    uint top_k;
    uint group_size; // 32 or 64 for Q4; ignored for BF16
    uint add_shared; // 1 to add `SharedOut[T, D]` into `Out[T, D]`
    uint pad0;
};

inline float swiglu_moe_q4_dot8(uint pk, float4 a0, float4 a1) {
    float4 w0 = float4(
        float(pk & 15u),
        float((pk >> 4u) & 15u),
        float((pk >> 8u) & 15u),
        float((pk >> 12u) & 15u)
    );
    float4 w1 = float4(
        float((pk >> 16u) & 15u),
        float((pk >> 20u) & 15u),
        float((pk >> 24u) & 15u),
        float((pk >> 28u) & 15u)
    );
    return dot(a0, w0) + dot(a1, w1);
}

inline float swiglu_silu_f32(float x) {
    return (x >= -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

// ============================================================================
// 1A. BF16 SwiGLU MoE Gate + Up
//     Grid: (ceil(inter_dim / 8), top_k, num_tokens), TG: (32, 8, 1)
// ============================================================================
kernel void moe_swiglu_gate_up_bf16(
    const device bf16_t* X [[buffer(0)]],        // [T, D]
    const device uint* TopkIdx [[buffer(1)]],    // [T, K]
    const device bf16_t* WGate [[buffer(2)]],    // [E, I, D]
    const device bf16_t* WUp [[buffer(3)]],      // [E, I, D]
    device bf16_t* ActOut [[buffer(4)]],         // [T, K, I]
    constant SwiGluMoeParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 8u + lid.y;
    uint k_slot = tgid.y;
    uint t = tgid.z;
    if (row >= p.inter_dim || k_slot >= p.top_k || t >= p.num_tokens) return;

    uint e = TopkIdx[ulong(t) * p.top_k + k_slot];
    if (e >= p.num_experts) return;

    ulong x_off = ulong(t) * p.hidden_dim;
    ulong w_off = (ulong(e) * p.inter_dim + row) * p.hidden_dim;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint d = lid.x; d < p.hidden_dim; d += 32u) {
        float xv = bf16_to_f32(X[x_off + d]);
        g_acc = fma(xv, bf16_to_f32(WGate[w_off + d]), g_acc);
        u_acc = fma(xv, bf16_to_f32(WUp[w_off + d]), u_acc);
    }
    float g = simd_sum(g_acc);
    float u = simd_sum(u_acc);
    if (lid.x == 0u) {
        ActOut[(ulong(t) * p.top_k + k_slot) * p.inter_dim + row] =
            f32_to_bf16(swiglu_silu_f32(g) * u);
    }
}

// ============================================================================
// 1B. MLX-Affine Q4 SwiGLU MoE Gate + Up (group_size = 32 or 64)
//     Threadgroup-staged X + precomputed per-group X sums + shift-indexed Q4 groups.
//     Grid: (ceil(inter_dim / 8), top_k, num_tokens), TG: (32, 8, 1)
// ============================================================================
kernel void moe_swiglu_gate_up_q4(
    const device bf16_t* X [[buffer(0)]],        // [T, D]
    const device uint* TopkIdx [[buffer(1)]],    // [T, K]
    const device uint* WGateQ [[buffer(2)]],     // [E, I, D/8]
    const device bf16_t* WGateS [[buffer(3)]],   // [E, I, D/gs]
    const device bf16_t* WGateB [[buffer(4)]],   // [E, I, D/gs]
    const device uint* WUpQ [[buffer(5)]],       // [E, I, D/8]
    const device bf16_t* WUpS [[buffer(6)]],     // [E, I, D/gs]
    const device bf16_t* WUpB [[buffer(7)]],     // [E, I, D/gs]
    device bf16_t* ActOut [[buffer(8)]],         // [T, K, I]
    constant SwiGluMoeParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 8u + lid.y;
    uint k_slot = tgid.y;
    uint t = tgid.z;
    if (k_slot >= p.top_k || t >= p.num_tokens) return;

    uint words_per_row = p.hidden_dim >> 3u;
    uint words_per_group = p.group_size >> 3u;
    uint groups_per_row = p.hidden_dim / p.group_size;
    uint g_shift = (words_per_group == 8u) ? 3u : 2u;
    ulong x_off = ulong(t) * p.hidden_dim;

    // Stage X[t, 0..D] once in threadgroup SRAM (up to 2048 floats = 8 KiB) so all 8 rows
    // avoid redundant global/L1 traffic and precompute each group's bias dot-sum once!
    threadgroup float xs[2048];
    threadgroup float x_gsum[64];
    bool use_sram = (p.hidden_dim <= 2048u && groups_per_row <= 64u && (words_per_group == 4u || words_per_group == 8u));
    if (use_sram) {
        uint tid = lid.y * 32u + lid.x;
        const device ushort4* x4 = reinterpret_cast<const device ushort4*>(X + x_off);
        uint d4 = p.hidden_dim >> 2u;
        for (uint i = tid; i < d4; i += 256u) {
            ushort4 xv = x4[i];
            uint b = i << 2u;
            xs[b]      = as_type<float>(uint(xv.x) << 16u);
            xs[b + 1u] = as_type<float>(uint(xv.y) << 16u);
            xs[b + 2u] = as_type<float>(uint(xv.z) << 16u);
            xs[b + 3u] = as_type<float>(uint(xv.w) << 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = lid.y; g < groups_per_row; g += 8u) {
            float part = 0.0f;
            uint base = g * p.group_size;
            for (uint j = lid.x; j < p.group_size; j += 32u) {
                part += xs[base + j];
            }
            float tot = simd_sum(part);
            if (lid.x == 0u) x_gsum[g] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row >= p.inter_dim) return;
    uint e = TopkIdx[ulong(t) * p.top_k + k_slot];
    if (e >= p.num_experts) return;

    ulong q_off = (ulong(e) * p.inter_dim + row) * words_per_row;
    ulong sb_off = (ulong(e) * p.inter_dim + row) * groups_per_row;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (use_sram) {
        // Pre-accumulate bias terms once per group (lane 0 only, or distributed over lanes)
        for (uint g = lid.x; g < groups_per_row; g += 32u) {
            float xg = x_gsum[g];
            g_acc = fma(xg, bf16_to_f32(WGateB[sb_off + g]), g_acc);
            u_acc = fma(xg, bf16_to_f32(WUpB[sb_off + g]), u_acc);
        }
        uint cached_g = 0xFFFFFFFFu;
        float gs = 0.0f, us = 0.0f;
        for (uint w_idx = lid.x; w_idx < words_per_row; w_idx += 32u) {
            uint g_idx = w_idx >> g_shift;
            if (g_idx != cached_g) {
                cached_g = g_idx;
                gs = bf16_to_f32(WGateS[sb_off + g_idx]);
                us = bf16_to_f32(WUpS[sb_off + g_idx]);
            }
            uint b = w_idx << 3u;
            float4 a0 = float4(xs[b], xs[b + 1u], xs[b + 2u], xs[b + 3u]);
            float4 a1 = float4(xs[b + 4u], xs[b + 5u], xs[b + 6u], xs[b + 7u]);

            uint gpk = WGateQ[q_off + w_idx];
            g_acc = fma(swiglu_moe_q4_dot8(gpk, a0, a1), gs, g_acc);

            uint upk = WUpQ[q_off + w_idx];
            u_acc = fma(swiglu_moe_q4_dot8(upk, a0, a1), us, u_acc);
        }
    } else {
        const device ushort4* x4 = reinterpret_cast<const device ushort4*>(X + x_off);
        uint cached_g = 0xFFFFFFFFu;
        float gs = 0.0f, gb = 0.0f, us = 0.0f, ub = 0.0f;
        for (uint w_idx = lid.x; w_idx < words_per_row; w_idx += 32u) {
            uint g_idx = w_idx / words_per_group;
            if (g_idx != cached_g) {
                cached_g = g_idx;
                gs = bf16_to_f32(WGateS[sb_off + g_idx]);
                gb = bf16_to_f32(WGateB[sb_off + g_idx]);
                us = bf16_to_f32(WUpS[sb_off + g_idx]);
                ub = bf16_to_f32(WUpB[sb_off + g_idx]);
            }
            ushort4 xv0 = x4[w_idx * 2u];
            ushort4 xv1 = x4[w_idx * 2u + 1u];
            float4 a0 = float4(
                as_type<float>(uint(xv0.x) << 16u),
                as_type<float>(uint(xv0.y) << 16u),
                as_type<float>(uint(xv0.z) << 16u),
                as_type<float>(uint(xv0.w) << 16u)
            );
            float4 a1 = float4(
                as_type<float>(uint(xv1.x) << 16u),
                as_type<float>(uint(xv1.y) << 16u),
                as_type<float>(uint(xv1.z) << 16u),
                as_type<float>(uint(xv1.w) << 16u)
            );
            float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);

            uint gpk = WGateQ[q_off + w_idx];
            g_acc = fma(swiglu_moe_q4_dot8(gpk, a0, a1), gs, fma(xsum, gb, g_acc));

            uint upk = WUpQ[q_off + w_idx];
            u_acc = fma(swiglu_moe_q4_dot8(upk, a0, a1), us, fma(xsum, ub, u_acc));
        }
    }
    float g = simd_sum(g_acc);
    float u = simd_sum(u_acc);
    if (lid.x == 0u) {
        ActOut[(ulong(t) * p.top_k + k_slot) * p.inter_dim + row] =
            f32_to_bf16(swiglu_silu_f32(g) * u);
    }
}

// ============================================================================
// 2A. BF16 SwiGLU MoE Down + Weighted Reduce (+ optional Shared Expert Add)
//     Grid: (ceil(hidden_dim / 8), num_tokens, 1), TG: (32, 8, 1)
// ============================================================================
kernel void moe_swiglu_down_reduce_bf16(
    const device bf16_t* Act [[buffer(0)]],       // [T, K, I]
    const device uint* TopkIdx [[buffer(1)]],     // [T, K]
    const device float* TopkW [[buffer(2)]],      // [T, K]
    const device bf16_t* WDown [[buffer(3)]],     // [E, D, I]
    const device bf16_t* SharedOut [[buffer(4)]], // [T, D] (unused if add_shared == 0)
    device bf16_t* Out [[buffer(5)]],             // [T, D]
    constant SwiGluMoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 8u + lid.y;
    uint t = tgid.y;
    if (row >= p.hidden_dim || t >= p.num_tokens) return;

    float total = 0.0f;
    for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        uint e = TopkIdx[ulong(t) * p.top_k + k_slot];
        if (e >= p.num_experts) continue;
        float weight = TopkW[ulong(t) * p.top_k + k_slot];
        ulong a_off = (ulong(t) * p.top_k + k_slot) * p.inter_dim;
        ulong w_off = (ulong(e) * p.hidden_dim + row) * p.inter_dim;
        float acc = 0.0f;
        for (uint i = lid.x; i < p.inter_dim; i += 32u) {
            acc = fma(bf16_to_f32(Act[a_off + i]), bf16_to_f32(WDown[w_off + i]), acc);
        }
        total = fma(weight, simd_sum(acc), total);
    }
    if (lid.x == 0u) {
        if (p.add_shared != 0u) {
            total += bf16_to_f32(SharedOut[ulong(t) * p.hidden_dim + row]);
        }
        Out[ulong(t) * p.hidden_dim + row] = f32_to_bf16(total);
    }
}

// ============================================================================
// 2B. MLX-Affine Q4 SwiGLU MoE Down + Weighted Reduce (+ optional Shared Expert Add)
//     Zero-barrier L1-cached ushort4 reads + shift-indexed Q4 groups.
//     Grid: (ceil(hidden_dim / 8), num_tokens, 1), TG: (32, 8, 1)
// ============================================================================
kernel void moe_swiglu_down_reduce_q4(
    const device bf16_t* Act [[buffer(0)]],       // [T, K, I]
    const device uint* TopkIdx [[buffer(1)]],     // [T, K]
    const device float* TopkW [[buffer(2)]],      // [T, K]
    const device uint* WDownQ [[buffer(3)]],      // [E, D, I/8]
    const device bf16_t* WDownS [[buffer(4)]],    // [E, D, I/gs]
    const device bf16_t* WDownB [[buffer(5)]],    // [E, D, I/gs]
    const device bf16_t* SharedOut [[buffer(6)]], // [T, D]
    device bf16_t* Out [[buffer(7)]],             // [T, D]
    constant SwiGluMoeParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 8u + lid.y;
    uint t = tgid.y;
    if (row >= p.hidden_dim || t >= p.num_tokens) return;

    uint words_per_row = p.inter_dim >> 3u;
    uint words_per_group = p.group_size >> 3u;
    uint groups_per_row = p.inter_dim / p.group_size;
    bool pow2_g = (words_per_group == 4u || words_per_group == 8u);
    uint g_shift = (words_per_group == 8u) ? 3u : 2u;

    float total = 0.0f;
    for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        uint e = TopkIdx[ulong(t) * p.top_k + k_slot];
        if (e >= p.num_experts) continue;
        float weight = TopkW[ulong(t) * p.top_k + k_slot];
        ulong a_off = (ulong(t) * p.top_k + k_slot) * p.inter_dim;
        ulong q_off = (ulong(e) * p.hidden_dim + row) * words_per_row;
        ulong sb_off = (ulong(e) * p.hidden_dim + row) * groups_per_row;

        const device ushort4* act4 = reinterpret_cast<const device ushort4*>(Act + a_off);
        float acc = 0.0f;
        uint cached_g = 0xFFFFFFFFu;
        float ds = 0.0f, db = 0.0f;
        for (uint w_idx = lid.x; w_idx < words_per_row; w_idx += 32u) {
            uint g_idx = pow2_g ? (w_idx >> g_shift) : (w_idx / words_per_group);
            if (g_idx != cached_g) {
                cached_g = g_idx;
                ds = bf16_to_f32(WDownS[sb_off + g_idx]);
                db = bf16_to_f32(WDownB[sb_off + g_idx]);
            }
            ushort4 xv0 = act4[w_idx * 2u];
            ushort4 xv1 = act4[w_idx * 2u + 1u];
            float4 a0 = float4(
                as_type<float>(uint(xv0.x) << 16u),
                as_type<float>(uint(xv0.y) << 16u),
                as_type<float>(uint(xv0.z) << 16u),
                as_type<float>(uint(xv0.w) << 16u)
            );
            float4 a1 = float4(
                as_type<float>(uint(xv1.x) << 16u),
                as_type<float>(uint(xv1.y) << 16u),
                as_type<float>(uint(xv1.z) << 16u),
                as_type<float>(uint(xv1.w) << 16u)
            );
            float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
            uint pk = WDownQ[q_off + w_idx];
            acc = fma(swiglu_moe_q4_dot8(pk, a0, a1), ds, fma(xsum, db, acc));
        }
        total = fma(weight, simd_sum(acc), total);
    }
    if (lid.x == 0u) {
        if (p.add_shared != 0u) {
            total += bf16_to_f32(SharedOut[ulong(t) * p.hidden_dim + row]);
        }
        Out[ulong(t) * p.hidden_dim + row] = f32_to_bf16(total);
    }
}
