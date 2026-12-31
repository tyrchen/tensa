// Shared backend-generic zero-sync SwiGLU MoE CUDA kernels (BF16 and MLX-Affine Q4)
// for `tensa-ops` (`clade:RFC-175`, `clade:DES-598`).

struct SwiGluMoeParams {
    uint num_tokens;
    uint hidden_dim;
    uint inter_dim;
    uint num_experts;
    uint top_k;
    uint group_size;
    uint add_shared;
    uint pad0;
};

__device__ __forceinline__ float swiglu_moe_q4_dot8(uint pk, float4 a0, float4 a1) {
    float d0 = fmaf(
        a0.x, static_cast<float>(pk & 15u),
        fmaf(
            a0.y, static_cast<float>((pk >> 4u) & 15u),
            fmaf(
                a0.z, static_cast<float>((pk >> 8u) & 15u),
                a0.w * static_cast<float>((pk >> 12u) & 15u)
            )
        )
    );
    float d1 = fmaf(
        a1.x, static_cast<float>((pk >> 16u) & 15u),
        fmaf(
            a1.y, static_cast<float>((pk >> 20u) & 15u),
            fmaf(
                a1.z, static_cast<float>((pk >> 24u) & 15u),
                a1.w * static_cast<float>((pk >> 28u) & 15u)
            )
        )
    );
    return d0 + d1;
}

TENSA_KERNEL moe_swiglu_gate_up_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uint* TopkIdx,
    const bf16_t* WGate,
    const bf16_t* WUp,
    bf16_t* ActOut,
    SwiGluMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint row = tgid.x * 8u + threadIdx.y;
    uint k_slot = tgid.y;
    uint t = tgid.z;
    uint lane = threadIdx.x;
    if (row >= p.inter_dim || k_slot >= p.top_k || t >= p.num_tokens) return;

    uint e = TopkIdx[static_cast<ulong>(t) * p.top_k + k_slot];
    if (e >= p.num_experts) return;

    ulong x_off = static_cast<ulong>(t) * p.hidden_dim;
    ulong w_off = (static_cast<ulong>(e) * p.inter_dim + row) * p.hidden_dim;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float xv = bf16_to_f32(__ldg(X + x_off + d));
        g_acc = fmaf(xv, bf16_to_f32(__ldg(WGate + w_off + d)), g_acc);
        u_acc = fmaf(xv, bf16_to_f32(__ldg(WUp + w_off + d)), u_acc);
    }
    float g = simd_sum(g_acc);
    float u = simd_sum(u_acc);
    if (lane == 0u) {
        ActOut[(static_cast<ulong>(t) * p.top_k + k_slot) * p.inter_dim + row] =
            f32_to_bf16(tensa_silu_f32(g) * u);
    }
}

TENSA_KERNEL moe_swiglu_gate_up_q4(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uint* TopkIdx,
    const uint* WGateQ,
    const bf16_t* WGateS,
    const bf16_t* WGateB,
    const uint* WUpQ,
    const bf16_t* WUpS,
    const bf16_t* WUpB,
    bf16_t* ActOut,
    SwiGluMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint row = tgid.x * 8u + threadIdx.y;
    uint k_slot = tgid.y;
    uint t = tgid.z;
    uint lane = threadIdx.x;
    if (row >= p.inter_dim || k_slot >= p.top_k || t >= p.num_tokens) return;

    uint e = TopkIdx[static_cast<ulong>(t) * p.top_k + k_slot];
    if (e >= p.num_experts) return;

    uint words_per_row = p.hidden_dim >> 3u;
    uint groups_per_row = p.hidden_dim / p.group_size;
    ulong x_off = static_cast<ulong>(t) * p.hidden_dim;
    ulong q_off = (static_cast<ulong>(e) * p.inter_dim + row) * words_per_row;
    ulong sb_off = (static_cast<ulong>(e) * p.inter_dim + row) * groups_per_row;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
        uint d0 = w_idx << 3u;
        uint g_idx = d0 / p.group_size;
        float4 a0 = bf16x4_to_f32x4(X + x_off + d0);
        float4 a1 = bf16x4_to_f32x4(X + x_off + d0 + 4u);
        float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);

        uint gpk = __ldg(WGateQ + q_off + w_idx);
        float gs = bf16_to_f32(__ldg(WGateS + sb_off + g_idx));
        float gb = bf16_to_f32(__ldg(WGateB + sb_off + g_idx));
        g_acc = fmaf(swiglu_moe_q4_dot8(gpk, a0, a1), gs, fmaf(xsum, gb, g_acc));

        uint upk = __ldg(WUpQ + q_off + w_idx);
        float us = bf16_to_f32(__ldg(WUpS + sb_off + g_idx));
        float ub = bf16_to_f32(__ldg(WUpB + sb_off + g_idx));
        u_acc = fmaf(swiglu_moe_q4_dot8(upk, a0, a1), us, fmaf(xsum, ub, u_acc));
    }
    float g = simd_sum(g_acc);
    float u = simd_sum(u_acc);
    if (lane == 0u) {
        ActOut[(static_cast<ulong>(t) * p.top_k + k_slot) * p.inter_dim + row] =
            f32_to_bf16(tensa_silu_f32(g) * u);
    }
}

TENSA_KERNEL moe_swiglu_down_reduce_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Act,
    const uint* TopkIdx,
    const float* TopkW,
    const bf16_t* WDown,
    const bf16_t* SharedOut,
    bf16_t* Out,
    SwiGluMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint row = tgid.x * 8u + threadIdx.y;
    uint t = tgid.y;
    uint lane = threadIdx.x;
    if (row >= p.hidden_dim || t >= p.num_tokens) return;

    float total = 0.0f;
    for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        uint e = TopkIdx[static_cast<ulong>(t) * p.top_k + k_slot];
        if (e >= p.num_experts) continue;
        float weight = TopkW[static_cast<ulong>(t) * p.top_k + k_slot];
        ulong a_off = (static_cast<ulong>(t) * p.top_k + k_slot) * p.inter_dim;
        ulong w_off = (static_cast<ulong>(e) * p.hidden_dim + row) * p.inter_dim;
        float acc = 0.0f;
        for (uint i = lane; i < p.inter_dim; i += 32u) {
            acc = fmaf(bf16_to_f32(__ldg(Act + a_off + i)), bf16_to_f32(__ldg(WDown + w_off + i)), acc);
        }
        total = fmaf(weight, simd_sum(acc), total);
    }
    if (lane == 0u) {
        if (p.add_shared != 0u) {
            total += bf16_to_f32(SharedOut[static_cast<ulong>(t) * p.hidden_dim + row]);
        }
        Out[static_cast<ulong>(t) * p.hidden_dim + row] = f32_to_bf16(total);
    }
}

TENSA_KERNEL moe_swiglu_down_reduce_q4(
    TENSA_GRID_PARAM,
    const bf16_t* Act,
    const uint* TopkIdx,
    const float* TopkW,
    const uint* WDownQ,
    const bf16_t* WDownS,
    const bf16_t* WDownB,
    const bf16_t* SharedOut,
    bf16_t* Out,
    SwiGluMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint row = tgid.x * 8u + threadIdx.y;
    uint t = tgid.y;
    uint lane = threadIdx.x;
    if (row >= p.hidden_dim || t >= p.num_tokens) return;

    uint words_per_row = p.inter_dim >> 3u;
    uint groups_per_row = p.inter_dim / p.group_size;

    float total = 0.0f;
    for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        uint e = TopkIdx[static_cast<ulong>(t) * p.top_k + k_slot];
        if (e >= p.num_experts) continue;
        float weight = TopkW[static_cast<ulong>(t) * p.top_k + k_slot];
        ulong a_off = (static_cast<ulong>(t) * p.top_k + k_slot) * p.inter_dim;
        ulong q_off = (static_cast<ulong>(e) * p.hidden_dim + row) * words_per_row;
        ulong sb_off = (static_cast<ulong>(e) * p.hidden_dim + row) * groups_per_row;

        float acc = 0.0f;
        for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
            uint i0 = w_idx << 3u;
            uint g_idx = i0 / p.group_size;
            float4 a0 = bf16x4_to_f32x4(Act + a_off + i0);
            float4 a1 = bf16x4_to_f32x4(Act + a_off + i0 + 4u);
            float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
            uint pk = __ldg(WDownQ + q_off + w_idx);
            float ds = bf16_to_f32(__ldg(WDownS + sb_off + g_idx));
            float db = bf16_to_f32(__ldg(WDownB + sb_off + g_idx));
            acc = fmaf(swiglu_moe_q4_dot8(pk, a0, a1), ds, fmaf(xsum, db, acc));
        }
        total = fmaf(weight, simd_sum(acc), total);
    }
    if (lane == 0u) {
        if (p.add_shared != 0u) {
            total += bf16_to_f32(SharedOut[static_cast<ulong>(t) * p.hidden_dim + row]);
        }
        Out[static_cast<ulong>(t) * p.hidden_dim + row] = f32_to_bf16(total);
    }
}

TENSA_KERNEL moe_swiglu_group_tokens(
    TENSA_GRID_PARAM,
    const uint* TopkIdx,
    uint* ExpertCount,
    uint* ExpertSlots,
    SwiGluMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint e = tgid.x;
    uint lane = threadIdx.x & 31u;
    if (e >= p.num_experts) return;

    uint total = p.num_tokens * p.top_k;
    uint count = 0u;
    for (uint base = 0u; base < total; base += 32u) {
        uint idx = base + lane;
        bool match = (idx < total) && (TopkIdx[idx] == e);
        unsigned mask = __ballot_sync(0xFFFFFFFFu, match);
        uint off = __popc(mask & ((1u << lane) - 1u));
        uint step_cnt = __popc(mask);
        if (match) {
            uint pos = count + off;
            if (pos < p.num_tokens) {
                uint t = idx / p.top_k;
                uint k_slot = idx - t * p.top_k;
                ExpertSlots[static_cast<ulong>(e) * p.num_tokens + pos] =
                    (t << 8u) | (k_slot & 0xFFu);
            }
        }
        count += step_cnt;
    }
    if (lane == 0u) {
        ExpertCount[e] = (count < p.num_tokens) ? count : p.num_tokens;
    }
}

TENSA_KERNEL moe_swiglu_gate_up_grouped_q4(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uint* ExpertCount,
    const uint* ExpertSlots,
    const uint* WGateQ,
    const bf16_t* WGateS,
    const bf16_t* WGateB,
    const uint* WUpQ,
    const bf16_t* WUpS,
    const bf16_t* WUpB,
    bf16_t* ActOut,
    SwiGluMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint e = tgid.y;
    uint row = tgid.x * 8u + threadIdx.y;
    uint lane = threadIdx.x;
    if (e >= p.num_experts || row >= p.inter_dim) return;

    uint cnt = ExpertCount[e];
    if (cnt == 0u) return;

    uint words_per_row = p.hidden_dim >> 3u;
    uint groups_per_row = p.hidden_dim / p.group_size;
    ulong q_off = (static_cast<ulong>(e) * p.inter_dim + row) * words_per_row;
    ulong sb_off = (static_cast<ulong>(e) * p.inter_dim + row) * groups_per_row;
    ulong slot_base = static_cast<ulong>(e) * p.num_tokens;

    for (uint base = 0u; base < cnt; base += 4u) {
        uint rem = cnt - base;
        uint bm = (rem < 4u) ? rem : 4u;
        uint ts[4];
        uint ks[4];
        for (uint m = 0u; m < bm; ++m) {
            uint packed = ExpertSlots[slot_base + base + m];
            ts[m] = packed >> 8u;
            ks[m] = packed & 0xFFu;
        }

        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
            uint d0 = w_idx << 3u;
            uint g_idx = d0 / p.group_size;
            uint gpk = __ldg(WGateQ + q_off + w_idx);
            float gs = bf16_to_f32(__ldg(WGateS + sb_off + g_idx));
            float gb = bf16_to_f32(__ldg(WGateB + sb_off + g_idx));
            uint upk = __ldg(WUpQ + q_off + w_idx);
            float us = bf16_to_f32(__ldg(WUpS + sb_off + g_idx));
            float ub = bf16_to_f32(__ldg(WUpB + sb_off + g_idx));

            for (uint m = 0u; m < bm; ++m) {
                ulong x_off = static_cast<ulong>(ts[m]) * p.hidden_dim + d0;
                float4 a0 = bf16x4_to_f32x4(X + x_off);
                float4 a1 = bf16x4_to_f32x4(X + x_off + 4u);
                float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                g_acc[m] = fmaf(swiglu_moe_q4_dot8(gpk, a0, a1), gs, fmaf(xsum, gb, g_acc[m]));
                u_acc[m] = fmaf(swiglu_moe_q4_dot8(upk, a0, a1), us, fmaf(xsum, ub, u_acc[m]));
            }
        }
        for (uint m = 0u; m < bm; ++m) {
            float g = simd_sum(g_acc[m]);
            float u = simd_sum(u_acc[m]);
            if (lane == 0u) {
                ActOut[(static_cast<ulong>(ts[m]) * p.top_k + ks[m]) * p.inter_dim + row] =
                    f32_to_bf16(tensa_silu_f32(g) * u);
            }
        }
    }
}

TENSA_KERNEL moe_swiglu_down_grouped_q4(
    TENSA_GRID_PARAM,
    const bf16_t* Act,
    const uint* ExpertCount,
    const uint* ExpertSlots,
    const uint* WDownQ,
    const bf16_t* WDownS,
    const bf16_t* WDownB,
    bf16_t* DownSlots,
    SwiGluMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint e = tgid.y;
    uint row = tgid.x * 8u + threadIdx.y;
    uint lane = threadIdx.x;
    if (e >= p.num_experts || row >= p.hidden_dim) return;

    uint cnt = ExpertCount[e];
    if (cnt == 0u) return;

    uint words_per_row = p.inter_dim >> 3u;
    uint groups_per_row = p.inter_dim / p.group_size;
    ulong q_off = (static_cast<ulong>(e) * p.hidden_dim + row) * words_per_row;
    ulong sb_off = (static_cast<ulong>(e) * p.hidden_dim + row) * groups_per_row;
    ulong slot_base = static_cast<ulong>(e) * p.num_tokens;

    for (uint base = 0u; base < cnt; base += 4u) {
        uint rem = cnt - base;
        uint bm = (rem < 4u) ? rem : 4u;
        uint ts[4];
        uint ks[4];
        for (uint m = 0u; m < bm; ++m) {
            uint packed = ExpertSlots[slot_base + base + m];
            ts[m] = packed >> 8u;
            ks[m] = packed & 0xFFu;
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
            uint i0 = w_idx << 3u;
            uint g_idx = i0 / p.group_size;
            uint pk = __ldg(WDownQ + q_off + w_idx);
            float ds = bf16_to_f32(__ldg(WDownS + sb_off + g_idx));
            float db = bf16_to_f32(__ldg(WDownB + sb_off + g_idx));

            for (uint m = 0u; m < bm; ++m) {
                ulong a_off = (static_cast<ulong>(ts[m]) * p.top_k + ks[m]) * p.inter_dim + i0;
                float4 a0 = bf16x4_to_f32x4(Act + a_off);
                float4 a1 = bf16x4_to_f32x4(Act + a_off + 4u);
                float xsum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                acc[m] = fmaf(swiglu_moe_q4_dot8(pk, a0, a1), ds, fmaf(xsum, db, acc[m]));
            }
        }
        for (uint m = 0u; m < bm; ++m) {
            float val = simd_sum(acc[m]);
            if (lane == 0u) {
                DownSlots[(static_cast<ulong>(ts[m]) * p.top_k + ks[m]) * p.hidden_dim + row] =
                    f32_to_bf16(val);
            }
        }
    }
}

TENSA_KERNEL moe_swiglu_weighted_reduce_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* DownSlots,
    const uint* TopkIdx,
    const float* TopkW,
    const bf16_t* SharedOut,
    bf16_t* Out,
    SwiGluMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint d = tgid.x * 64u + threadIdx.x;
    uint t = tgid.y;
    if (d >= p.hidden_dim || t >= p.num_tokens) return;

    float total = (p.add_shared != 0u)
        ? bf16_to_f32(SharedOut[static_cast<ulong>(t) * p.hidden_dim + d])
        : 0.0f;
    for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        uint e = TopkIdx[static_cast<ulong>(t) * p.top_k + k_slot];
        if (e < p.num_experts) {
            float w = TopkW[static_cast<ulong>(t) * p.top_k + k_slot];
            float v = bf16_to_f32(
                DownSlots[(static_cast<ulong>(t) * p.top_k + k_slot) * p.hidden_dim + d]
            );
            total = fmaf(w, v, total);
        }
    }
    Out[static_cast<ulong>(t) * p.hidden_dim + d] = f32_to_bf16(total);
}
