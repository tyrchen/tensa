// Shared backend-generic Mamba-2 Selective State Space (SSD) Metal compute kernels for
// `tensa-ops` (`clade:RFC-160`, `clade:PLAN-122`).
//
// Strictly matches NVIDIA `NemotronHMamba2Mixer` (`modeling_nemotron_h.py`):
// - Fused `in_proj` layout: `[z (d_inner) | x_B_C (conv_dim) | dt (num_heads)]`
// - Causal depthwise Conv1d (`k <= 8`, optional `conv_bias`) + SiLU + state update
// - Contiguous group mapping `g = h / (num_heads / n_groups)`
// - FP32 recurrent state `ssm_state[num_heads, d_head, n_state]`
// - Decode (`T == 1`): single-dispatch bandwidth-optimal `mamba2_ssm_step_f32`
// - Prefill (`T >= 2`): 4-stage Chunked SSD (`chunk_size <= 128`) with zero global M-matrix
// - `MambaRMSNormGated` (`norm_before_gate = false`, `group_size = d_inner / n_groups`)

#include "tensa_bf16_compat.h"

struct Mamba2ConvParams {
    uint num_tokens;
    uint in_stride;
    uint conv_off;
    uint conv_dim;
    uint conv_k;
    uint has_bias;
    uint pad0;
    uint pad1;
};

struct Mamba2SsmParams {
    uint num_tokens;
    uint in_stride;
    uint dt_off;
    uint conv_dim;
    uint num_heads;
    uint d_head;
    uint n_state;
    uint n_groups;
    uint chunk_size;
    uint num_chunks;
    float dt_min;
    float dt_max;
};

struct Mamba2NormParams {
    uint num_tokens;
    uint in_stride;
    uint d_inner;
    uint n_groups;
    float eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

inline float mamba2_silu_f32(float x) {
    return (x >= -80.0f) ? (x / (1.0f + precise::exp(-x))) : 0.0f;
}

inline float mamba2_softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + precise::exp(x));
}

// ============================================================================
// 1. Causal Depthwise Conv1d + optional bias + SiLU + conv_state update
//    Grid: (ceil(conv_dim / 64), num_tokens, 1), TG: (64, 1, 1)
// ============================================================================
kernel void mamba2_conv1d_silu_bf16(
    const device bf16_t* ProjIn [[buffer(0)]],        // [T, in_stride]
    const device bf16_t* PrevConvState [[buffer(1)]], // [conv_k - 1, conv_dim]
    const device bf16_t* ConvW [[buffer(2)]],         // [conv_dim, conv_k]
    const device bf16_t* ConvB [[buffer(3)]],         // [conv_dim] (dummy when has_bias == 0)
    device bf16_t* XbcOut [[buffer(4)]],              // [T, conv_dim]
    device bf16_t* NewConvState [[buffer(5)]],        // [conv_k - 1, conv_dim]
    constant Mamba2ConvParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint t = gid.y;
    if (ch >= p.conv_dim || t >= p.num_tokens) return;

    uint keep = p.conv_k - 1u;
    const device bf16_t* cw = ConvW + ulong(ch) * p.conv_k;
    float acc = (p.has_bias != 0u) ? bf16_to_f32(ConvB[ch]) : 0.0f;

    for (uint tap = 0u; tap < p.conv_k; ++tap) {
        int src = int(t) + int(tap) - int(keep);
        float v;
        if (src < 0) {
            v = bf16_to_f32(PrevConvState[ulong(src + int(keep)) * p.conv_dim + ch]);
        } else {
            v = bf16_to_f32(ProjIn[ulong(src) * p.in_stride + p.conv_off + ch]);
        }
        acc = fma(v, bf16_to_f32(cw[tap]), acc);
    }
    XbcOut[ulong(t) * p.conv_dim + ch] = f32_to_bf16(mamba2_silu_f32(acc));

    if (t == p.num_tokens - 1u && keep > 0u) {
        for (uint slot = 0u; slot < keep; ++slot) {
            int src = int(p.num_tokens) - int(keep) + int(slot);
            bf16_t val;
            if (src < 0) {
                val = PrevConvState[ulong(src + int(keep)) * p.conv_dim + ch];
            } else {
                val = ProjIn[ulong(src) * p.in_stride + p.conv_off + ch];
            }
            NewConvState[ulong(slot) * p.conv_dim + ch] = val;
        }
    }
}

// ============================================================================
// 1b. Zero-Replay Speculative Verify Conv1d + SiLU (`2 <= M <= 4`)
//     Computes XbcOut[0..M], updates NewConvState (post token M-1), AND writes
//     intermediate post-token conv states `StageConvStates[t, keep, conv_dim]`
//     for every `t in 0..M-1` so partial speculative acceptance rolls back in O(1)!
//     Grid: (ceil(conv_dim / 64), 1, 1), TG: (64, 1, 1)
// ============================================================================
kernel void mamba2_conv1d_silu_verify_bf16(
    const device bf16_t* ProjIn [[buffer(0)]],        // [M, in_stride]
    const device bf16_t* PrevConvState [[buffer(1)]], // [keep, conv_dim]
    const device bf16_t* ConvW [[buffer(2)]],         // [conv_dim, conv_k]
    const device bf16_t* ConvB [[buffer(3)]],         // [conv_dim]
    device bf16_t* XbcOut [[buffer(4)]],              // [M, conv_dim]
    device bf16_t* NewConvState [[buffer(5)]],        // [keep, conv_dim]
    device bf16_t* StageConvStates [[buffer(6)]],     // [M - 1, keep, conv_dim]
    constant Mamba2ConvParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ch = gid;
    if (ch >= p.conv_dim || p.num_tokens == 0u || p.num_tokens > 4u) return;

    uint keep = p.conv_k - 1u;
    const device bf16_t* cw = ConvW + ulong(ch) * p.conv_k;
    float bias = (p.has_bias != 0u) ? bf16_to_f32(ConvB[ch]) : 0.0f;

    float w_reg[8];
    for (uint tap = 0u; tap < p.conv_k && tap < 8u; ++tap) {
        w_reg[tap] = bf16_to_f32(cw[tap]);
    }
    bf16_t win[11];
    for (uint s = 0u; s < keep && s < 7u; ++s) {
        win[s] = PrevConvState[ulong(s) * p.conv_dim + ch];
    }
    for (uint t = 0u; t < p.num_tokens; ++t) {
        win[keep + t] = ProjIn[ulong(t) * p.in_stride + p.conv_off + ch];
    }

    ulong stage_stride = ulong(keep) * p.conv_dim;
    for (uint t = 0u; t < p.num_tokens; ++t) {
        float acc = bias;
        for (uint tap = 0u; tap < p.conv_k; ++tap) {
            float v = (p.conv_k <= 8u)
                ? bf16_to_f32(win[t + tap])
                : (((int(t) + int(tap) - int(keep)) < 0)
                    ? bf16_to_f32(PrevConvState[ulong(int(t) + int(tap)) * p.conv_dim + ch])
                    : bf16_to_f32(ProjIn[ulong(int(t) + int(tap) - int(keep)) * p.in_stride + p.conv_off + ch]));
            float wv = (tap < 8u) ? w_reg[tap] : bf16_to_f32(cw[tap]);
            acc = fma(v, wv, acc);
        }
        XbcOut[ulong(t) * p.conv_dim + ch] = f32_to_bf16(mamba2_silu_f32(acc));

        if (keep > 0u) {
            device bf16_t* dst = (t + 1u < p.num_tokens)
                ? (StageConvStates + ulong(t) * stage_stride)
                : NewConvState;
            for (uint slot = 0u; slot < keep; ++slot) {
                int src = int(t + 1u) - int(keep) + int(slot);
                bf16_t val = (p.conv_k <= 8u)
                    ? win[uint(src + int(keep))]
                    : ((src < 0)
                        ? PrevConvState[ulong(src + int(keep)) * p.conv_dim + ch]
                        : ProjIn[ulong(src) * p.in_stride + p.conv_off + ch]);
                dst[ulong(slot) * p.conv_dim + ch] = val;
            }
        }
    }
}

// ============================================================================
// 2. Decode Single-Token Selective SSM Update (`T == 1`, in-place FP32 state)
//    4 contiguous `p_idx` per TG sharing B/C/dt/da loads 4x with 4-way MLP!
//    Grid: (num_heads, ceil(d_head / 4), 1), TG: (32, 1, 1)
// ============================================================================
kernel void mamba2_ssm_step_f32(
    const device bf16_t* Xbc [[buffer(0)]],     // [1, conv_dim]
    const device bf16_t* ProjIn [[buffer(1)]],  // [1, in_stride] (dt at dt_off)
    const device float* ALog [[buffer(2)]],     // [num_heads]
    const device float* DtBias [[buffer(3)]],   // [num_heads]
    const device float* DSkip [[buffer(4)]],    // [num_heads]
    device float* SsmState [[buffer(5)]],       // [num_heads, d_head, n_state]
    device float* YOut [[buffer(6)]],           // [1, num_heads * d_head]
    constant Mamba2SsmParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    if (h >= p.num_heads || p0 >= p.d_head) return;

    uint p_cnt = min(4u, p.d_head - p0);
    uint d_inner = p.num_heads * p.d_head;
    uint h_per_g = p.num_heads / p.n_groups;
    uint g = h / h_per_g;

    float dt_raw = bf16_to_f32(ProjIn[p.dt_off + h]);
    float dt = clamp(mamba2_softplus_f32(dt_raw + DtBias[h]), p.dt_min, p.dt_max);
    float a_val = -precise::exp(ALog[h]);
    float da = precise::exp(dt * a_val);
    float d_val = DSkip[h];

    uint x_base = h * p.d_head + p0;
    float x0 = bf16_to_f32(Xbc[x_base]);
    float x1 = (p_cnt > 1u) ? bf16_to_f32(Xbc[x_base + 1u]) : 0.0f;
    float x2 = (p_cnt > 2u) ? bf16_to_f32(Xbc[x_base + 2u]) : 0.0f;
    float x3 = (p_cnt > 3u) ? bf16_to_f32(Xbc[x_base + 3u]) : 0.0f;
    float dtx0 = dt * x0;
    float dtx1 = dt * x1;
    float dtx2 = dt * x2;
    float dtx3 = dt * x3;

    uint b_base = d_inner + g * p.n_state;
    uint c_base = d_inner + (p.n_groups + g) * p.n_state;
    device float* st0 = SsmState + (ulong(h) * p.d_head + p0) * p.n_state;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    if ((p.n_state & 3u) == 0u
        && (((ulong)st0 & 15ul) == 0ul)
        && (((ulong)(Xbc + b_base) | (ulong)(Xbc + c_base)) & 7ul) == 0ul) {
        uint n4 = p.n_state >> 2;
        device float4* s0_4 = reinterpret_cast<device float4*>(st0);
        device float4* s1_4 = reinterpret_cast<device float4*>(st0 + p.n_state);
        device float4* s2_4 = reinterpret_cast<device float4*>(st0 + 2ul * p.n_state);
        device float4* s3_4 = reinterpret_cast<device float4*>(st0 + 3ul * p.n_state);
        for (uint i = lane; i < n4; i += 32u) {
            uint n0 = i << 2;
            float4 bv = bf16x4_to_f32x4(Xbc + b_base + n0);
            float4 cv = bf16x4_to_f32x4(Xbc + c_base + n0);

            float4 v0 = fma(s0_4[i], float4(da), float4(dtx0) * bv);
            s0_4[i] = v0;
            acc0 += dot(v0, cv);

            if (p_cnt > 1u) {
                float4 v1 = fma(s1_4[i], float4(da), float4(dtx1) * bv);
                s1_4[i] = v1;
                acc1 += dot(v1, cv);
            }
            if (p_cnt > 2u) {
                float4 v2 = fma(s2_4[i], float4(da), float4(dtx2) * bv);
                s2_4[i] = v2;
                acc2 += dot(v2, cv);
            }
            if (p_cnt > 3u) {
                float4 v3 = fma(s3_4[i], float4(da), float4(dtx3) * bv);
                s3_4[i] = v3;
                acc3 += dot(v3, cv);
            }
        }
    } else {
        for (uint n = lane; n < p.n_state; n += 32u) {
            float bv = bf16_to_f32(Xbc[b_base + n]);
            float cv = bf16_to_f32(Xbc[c_base + n]);
            float v0 = fma(st0[n], da, dtx0 * bv);
            st0[n] = v0;
            acc0 = fma(v0, cv, acc0);
            if (p_cnt > 1u) {
                float v1 = fma(st0[p.n_state + n], da, dtx1 * bv);
                st0[p.n_state + n] = v1;
                acc1 = fma(v1, cv, acc1);
            }
            if (p_cnt > 2u) {
                float v2 = fma(st0[2ul * p.n_state + n], da, dtx2 * bv);
                st0[2ul * p.n_state + n] = v2;
                acc2 = fma(v2, cv, acc2);
            }
            if (p_cnt > 3u) {
                float v3 = fma(st0[3ul * p.n_state + n], da, dtx3 * bv);
                st0[3ul * p.n_state + n] = v3;
                acc3 = fma(v3, cv, acc3);
            }
        }
    }

    float y0 = simd_sum(acc0);
    float y1 = simd_sum(acc1);
    float y2 = simd_sum(acc2);
    float y3 = simd_sum(acc3);
    if (lane == 0u) {
        YOut[x_base] = fma(d_val, x0, y0);
        if (p_cnt > 1u) YOut[x_base + 1u] = fma(d_val, x1, y1);
        if (p_cnt > 2u) YOut[x_base + 2u] = fma(d_val, x2, y2);
        if (p_cnt > 3u) YOut[x_base + 3u] = fma(d_val, x3, y3);
    }
}

// ============================================================================
// 2b. Zero-Replay Speculative Verify SSM Recurrence (`2 <= M <= 4`)
//     Loads SsmState ONCE, advances M sequential tokens in registers, writes
//     YOut[0..M], saves intermediate post-token states `StageSsmStates[0..M-1]`,
//     and updates live SsmState to post token M-1!
//     Grid: (num_heads, ceil(d_head / 4), 1), TG: (32, 1, 1)
// ============================================================================
kernel void mamba2_ssm_verify_f32(
    const device bf16_t* Xbc [[buffer(0)]],        // [M, conv_dim]
    const device bf16_t* ProjIn [[buffer(1)]],     // [M, in_stride]
    const device float* ALog [[buffer(2)]],        // [num_heads]
    const device float* DtBias [[buffer(3)]],      // [num_heads]
    const device float* DSkip [[buffer(4)]],       // [num_heads]
    device float* SsmState [[buffer(5)]],          // [num_heads, d_head, n_state]
    device float* StageSsmStates [[buffer(6)]],    // [M - 1, num_heads, d_head, n_state]
    device float* YOut [[buffer(7)]],              // [M, num_heads * d_head]
    constant Mamba2SsmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    if (h >= p.num_heads || p0 >= p.d_head || p.num_tokens == 0u || p.num_tokens > 4u) return;

    uint p_cnt = min(4u, p.d_head - p0);
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    float a_val = -precise::exp(ALog[h]);
    float dt_b = DtBias[h];
    float d_val = DSkip[h];

    uint b_off = d_inner + g * p.n_state;
    uint c_off = d_inner + (p.n_groups + g) * p.n_state;
    ulong state_elems = ulong(p.num_heads) * p.d_head * p.n_state;
    ulong row_off = (ulong(h) * p.d_head + p0) * p.n_state;
    device float* st0 = SsmState + row_off;

    // Fast 1-float4-per-lane register-resident path for n_state <= 128 multiple of 4 (Cascade-3: 128):
    // reads SsmState ONCE for all M tokens!
    if ((p.n_state & 3u) == 0u
        && p.n_state <= 128u
        && (p.conv_dim & 3u) == 0u
        && (b_off & 3u) == 0u
        && (c_off & 3u) == 0u
        && (((ulong)st0 & 15ul) == 0ul)
        && (((ulong)StageSsmStates & 15ul) == 0ul)
        && (((ulong)Xbc & 7ul) == 0ul)) {
        uint n4 = p.n_state >> 2;
        bool active = (lane < n4);
        float4 v0 = active ? reinterpret_cast<device float4*>(st0)[lane] : float4(0.0f);
        float4 v1 = (active && p_cnt > 1u) ? reinterpret_cast<device float4*>(st0 + p.n_state)[lane] : float4(0.0f);
        float4 v2 = (active && p_cnt > 2u) ? reinterpret_cast<device float4*>(st0 + 2ul * p.n_state)[lane] : float4(0.0f);
        float4 v3 = (active && p_cnt > 3u) ? reinterpret_cast<device float4*>(st0 + 3ul * p.n_state)[lane] : float4(0.0f);

        for (uint t = 0u; t < p.num_tokens; ++t) {
            float dt_raw = bf16_to_f32(ProjIn[ulong(t) * p.in_stride + p.dt_off + h]);
            float dt = clamp(mamba2_softplus_f32(dt_raw + dt_b), p.dt_min, p.dt_max);
            float da = precise::exp(dt * a_val);

            const device bf16_t* xbc_t = Xbc + ulong(t) * p.conv_dim;
            uint x_base = h * p.d_head + p0;
            float x0 = bf16_to_f32(xbc_t[x_base]);
            float x1 = (p_cnt > 1u) ? bf16_to_f32(xbc_t[x_base + 1u]) : 0.0f;
            float x2 = (p_cnt > 2u) ? bf16_to_f32(xbc_t[x_base + 2u]) : 0.0f;
            float x3 = (p_cnt > 3u) ? bf16_to_f32(xbc_t[x_base + 3u]) : 0.0f;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (active) {
                uint n0 = lane << 2;
                float4 bv = bf16x4_to_f32x4(xbc_t + b_off + n0);
                float4 cv = bf16x4_to_f32x4(xbc_t + c_off + n0);

                v0 = fma(v0, float4(da), float4(dt * x0) * bv);
                acc0 = dot(v0, cv);
                if (p_cnt > 1u) {
                    v1 = fma(v1, float4(da), float4(dt * x1) * bv);
                    acc1 = dot(v1, cv);
                }
                if (p_cnt > 2u) {
                    v2 = fma(v2, float4(da), float4(dt * x2) * bv);
                    acc2 = dot(v2, cv);
                }
                if (p_cnt > 3u) {
                    v3 = fma(v3, float4(da), float4(dt * x3) * bv);
                    acc3 = dot(v3, cv);
                }

                device float* dst = (t + 1u < p.num_tokens)
                    ? (StageSsmStates + ulong(t) * state_elems + row_off)
                    : st0;
                reinterpret_cast<device float4*>(dst)[lane] = v0;
                if (p_cnt > 1u) reinterpret_cast<device float4*>(dst + p.n_state)[lane] = v1;
                if (p_cnt > 2u) reinterpret_cast<device float4*>(dst + 2ul * p.n_state)[lane] = v2;
                if (p_cnt > 3u) reinterpret_cast<device float4*>(dst + 3ul * p.n_state)[lane] = v3;
            }

            float y0 = simd_sum(acc0);
            float y1 = simd_sum(acc1);
            float y2 = simd_sum(acc2);
            float y3 = simd_sum(acc3);
            if (lane == 0u) {
                ulong yo = ulong(t) * d_inner + x_base;
                YOut[yo] = fma(d_val, x0, y0);
                if (p_cnt > 1u) YOut[yo + 1u] = fma(d_val, x1, y1);
                if (p_cnt > 2u) YOut[yo + 2u] = fma(d_val, x2, y2);
                if (p_cnt > 3u) YOut[yo + 3u] = fma(d_val, x3, y3);
            }
        }
        return;
    }

    // General fallback for any n_state or unaligned buffers.
    for (uint t = 0u; t < p.num_tokens; ++t) {
        float dt_raw = bf16_to_f32(ProjIn[ulong(t) * p.in_stride + p.dt_off + h]);
        float dt = clamp(mamba2_softplus_f32(dt_raw + dt_b), p.dt_min, p.dt_max);
        float da = precise::exp(dt * a_val);

        const device bf16_t* xbc_t = Xbc + ulong(t) * p.conv_dim;
        uint x_base = h * p.d_head + p0;
        float x0 = bf16_to_f32(xbc_t[x_base]);
        float x1 = (p_cnt > 1u) ? bf16_to_f32(xbc_t[x_base + 1u]) : 0.0f;
        float x2 = (p_cnt > 2u) ? bf16_to_f32(xbc_t[x_base + 2u]) : 0.0f;
        float x3 = (p_cnt > 3u) ? bf16_to_f32(xbc_t[x_base + 3u]) : 0.0f;
        device float* stage_dst = (t + 1u < p.num_tokens)
            ? (StageSsmStates + ulong(t) * state_elems + row_off)
            : st0;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint n = lane; n < p.n_state; n += 32u) {
            float bv = bf16_to_f32(xbc_t[b_off + n]);
            float cv = bf16_to_f32(xbc_t[c_off + n]);
            float v0 = fma(st0[n], da, dt * x0 * bv);
            st0[n] = v0;
            if (t + 1u < p.num_tokens) stage_dst[n] = v0;
            acc0 = fma(v0, cv, acc0);
            if (p_cnt > 1u) {
                float v1 = fma(st0[p.n_state + n], da, dt * x1 * bv);
                st0[p.n_state + n] = v1;
                if (t + 1u < p.num_tokens) stage_dst[p.n_state + n] = v1;
                acc1 = fma(v1, cv, acc1);
            }
            if (p_cnt > 2u) {
                float v2 = fma(st0[2ul * p.n_state + n], da, dt * x2 * bv);
                st0[2ul * p.n_state + n] = v2;
                if (t + 1u < p.num_tokens) stage_dst[2ul * p.n_state + n] = v2;
                acc2 = fma(v2, cv, acc2);
            }
            if (p_cnt > 3u) {
                float v3 = fma(st0[3ul * p.n_state + n], da, dt * x3 * bv);
                st0[3ul * p.n_state + n] = v3;
                if (t + 1u < p.num_tokens) stage_dst[3ul * p.n_state + n] = v3;
                acc3 = fma(v3, cv, acc3);
            }
        }
        float y0 = simd_sum(acc0);
        float y1 = simd_sum(acc1);
        float y2 = simd_sum(acc2);
        float y3 = simd_sum(acc3);
        if (lane == 0u) {
            ulong yo = ulong(t) * d_inner + x_base;
            YOut[yo] = fma(d_val, x0, y0);
            if (p_cnt > 1u) YOut[yo + 1u] = fma(d_val, x1, y1);
            if (p_cnt > 2u) YOut[yo + 2u] = fma(d_val, x2, y2);
            if (p_cnt > 3u) YOut[yo + 3u] = fma(d_val, x3, y3);
        }
    }
}

// ============================================================================
// 3. Chunked SSD Prefill (4-stage pipeline, T_win <= MAX_CHUNKS * chunk_size)
// ============================================================================

// Stage 3a: Compute per-token discretized dt and chunk-local cumulative A_cs (32-lane warp scan).
// Grid: (num_chunks, num_heads, 1), TG: (32, 1, 1)
kernel void mamba2_ssd_prep_dt_acs_f32(
    const device bf16_t* ProjIn [[buffer(0)]], // [T_win, in_stride]
    const device float* ALog [[buffer(1)]],    // [num_heads]
    const device float* DtBias [[buffer(2)]],  // [num_heads]
    device float* DtOut [[buffer(3)]],         // [T_win, num_heads]
    device float* AcsOut [[buffer(4)]],        // [T_win, num_heads]
    constant Mamba2SsmParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c = tgid.x;
    uint h = tgid.y;
    if (c >= p.num_chunks || h >= p.num_heads) return;

    uint t0 = c * p.chunk_size;
    uint len = min(p.chunk_size, p.num_tokens - t0);
    float a_val = -precise::exp(ALog[h]);
    float bias = DtBias[h];

    float dt_loc[4];
    float acs_loc[4];
    float lane_sum = 0.0f;
    uint i_base = lane << 2;
    for (uint k = 0u; k < 4u; ++k) {
        uint i = i_base + k;
        if (i < len) {
            uint t = t0 + i;
            float dt_raw = bf16_to_f32(ProjIn[ulong(t) * p.in_stride + p.dt_off + h]);
            float dt = clamp(mamba2_softplus_f32(dt_raw + bias), p.dt_min, p.dt_max);
            lane_sum += a_val * dt;
            dt_loc[k] = dt;
            acs_loc[k] = lane_sum;
        }
    }
    float lane_excl = simd_prefix_exclusive_sum(lane_sum);
    for (uint k = 0u; k < 4u; ++k) {
        uint i = i_base + k;
        if (i < len) {
            ulong idx = ulong(t0 + i) * p.num_heads + h;
            DtOut[idx] = dt_loc[k];
            AcsOut[idx] = lane_excl + acs_loc[k];
        }
    }
}

// Stage 3b: Compute intra-chunk state contributions `ChunkStates[c, h, p, n]` (4 p_idx per TG,
// sharing B[t_j] & exp(a_end - acs) * dt loads 4x across contiguous head dims!).
// Grid: (num_chunks, num_heads, ceil(d_head / 4)), TG: (32, 1, 1)
kernel void mamba2_ssd_chunk_dstate_f32(
    const device bf16_t* Xbc [[buffer(0)]],      // [T_win, conv_dim]
    const device float* DtIn [[buffer(1)]],      // [T_win, num_heads]
    const device float* AcsIn [[buffer(2)]],     // [T_win, num_heads]
    device float* ChunkStates [[buffer(3)]],     // [num_chunks, num_heads, d_head, n_state]
    constant Mamba2SsmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c = tgid.x;
    uint h = tgid.y;
    uint p0 = tgid.z * 4u;
    if (c >= p.num_chunks || h >= p.num_heads || p0 >= p.d_head) return;

    uint p_cnt = min(4u, p.d_head - p0);
    uint t0 = c * p.chunk_size;
    uint len = min(p.chunk_size, p.num_tokens - t0);
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    uint b_off = d_inner + g * p.n_state;
    float a_end = AcsIn[ulong(t0 + len - 1u) * p.num_heads + h];
    ulong dst_base = ((ulong(c) * p.num_heads + h) * p.d_head + p0) * p.n_state;

    // Fast path for n_state <= 128 multiple of 4 (Cascade-3: n_state == 128, d_head == 64):
    // 1 float4 per lane, 4 p_idx sharing 1 B[t_j] load & 1 exp2!
    if ((p.n_state & 3u) == 0u
        && p.n_state <= 128u
        && (p.conv_dim & 3u) == 0u
        && (b_off & 3u) == 0u
        && (((ulong)Xbc & 7ul) == 0ul)
        && (((ulong)(ChunkStates + dst_base) & 15ul) == 0ul)) {
        uint n4 = p.n_state >> 2;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float4 acc2 = float4(0.0f);
        float4 acc3 = float4(0.0f);
        uint x_ch0 = h * p.d_head + p0;
        bool aligned_x4 = (p_cnt == 4u) && ((x_ch0 & 3u) == 0u);
        const float kLog2E = 1.4426950408889634f;
        for (uint j = 0u; j < len; ++j) {
            uint t = t0 + j;
            ulong th = ulong(t) * p.num_heads + h;
            float decay_dt = exp2((a_end - AcsIn[th]) * kLog2E) * DtIn[th];
            const device bf16_t* x_ptr = Xbc + ulong(t) * p.conv_dim + x_ch0;
            float4 xv = aligned_x4
                ? bf16x4_to_f32x4(x_ptr)
                : float4(
                    bf16_to_f32(x_ptr[0]),
                    (p_cnt > 1u) ? bf16_to_f32(x_ptr[1]) : 0.0f,
                    (p_cnt > 2u) ? bf16_to_f32(x_ptr[2]) : 0.0f,
                    (p_cnt > 3u) ? bf16_to_f32(x_ptr[3]) : 0.0f
                );
            xv *= decay_dt;
            if (lane < n4) {
                float4 bv = bf16x4_to_f32x4(Xbc + ulong(t) * p.conv_dim + b_off + (lane << 2));
                acc0 = fma(float4(xv.x), bv, acc0);
                acc1 = fma(float4(xv.y), bv, acc1);
                acc2 = fma(float4(xv.z), bv, acc2);
                acc3 = fma(float4(xv.w), bv, acc3);
            }
        }
        if (lane < n4) {
            reinterpret_cast<device float4*>(ChunkStates + dst_base)[lane] = acc0;
            if (p_cnt > 1u) {
                reinterpret_cast<device float4*>(ChunkStates + dst_base + p.n_state)[lane] = acc1;
            }
            if (p_cnt > 2u) {
                reinterpret_cast<device float4*>(ChunkStates + dst_base + 2ul * p.n_state)[lane] = acc2;
            }
            if (p_cnt > 3u) {
                reinterpret_cast<device float4*>(ChunkStates + dst_base + 3ul * p.n_state)[lane] = acc3;
            }
        }
        return;
    }

    for (uint dp = 0u; dp < p_cnt; ++dp) {
        uint p_idx = p0 + dp;
        device float* dst = ChunkStates
            + ((ulong(c) * p.num_heads + h) * p.d_head + p_idx) * p.n_state;
        for (uint n = lane; n < p.n_state; n += 32u) {
            float s = 0.0f;
            for (uint j = 0u; j < len; ++j) {
                uint t = t0 + j;
                ulong th = ulong(t) * p.num_heads + h;
                float coeff = precise::exp(a_end - AcsIn[th]) * DtIn[th]
                    * bf16_to_f32(Xbc[ulong(t) * p.conv_dim + h * p.d_head + p_idx]);
                s = fma(coeff, bf16_to_f32(Xbc[ulong(t) * p.conv_dim + b_off + n]), s);
            }
            dst[n] = s;
        }
    }
}

// Stage 3c: Inter-chunk recurrence across `num_chunks` (replaces ChunkStates[c] with pre-chunk
// state and writes final state into SsmState).
// Grid: (num_heads, d_head, 1), TG: (32, 1, 1)
kernel void mamba2_ssd_inter_chunk_scan_f32(
    const device float* AcsIn [[buffer(0)]],   // [T_win, num_heads]
    device float* ChunkStates [[buffer(1)]],   // [num_chunks, num_heads, d_head, n_state]
    device float* SsmState [[buffer(2)]],      // [num_heads, d_head, n_state]
    constant Mamba2SsmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint p_idx = tgid.y;
    if (h >= p.num_heads || p_idx >= p.d_head) return;

    ulong state_stride = ulong(p.num_heads) * p.d_head * p.n_state;
    ulong hp_off = (ulong(h) * p.d_head + p_idx) * p.n_state;
    device float* final_st = SsmState + hp_off;

    for (uint n = lane; n < p.n_state; n += 32u) {
        float running = final_st[n];
        for (uint c = 0u; c < p.num_chunks; ++c) {
            uint t_last = min((c + 1u) * p.chunk_size, p.num_tokens) - 1u;
            float decay = precise::exp(AcsIn[ulong(t_last) * p.num_heads + h]);
            ulong c_idx = ulong(c) * state_stride + hp_off + n;
            float d_s = ChunkStates[c_idx];
            ChunkStates[c_idx] = running;
            running = fma(running, decay, d_s);
        }
        final_st[n] = running;
    }
}

// Stage 3d: 4-token-tiled coalesced vectorized intra-chunk Y_diag + inter-chunk Y_off + D*x!
// Shares `ChunkStates` (4x less DRAM!), `B[t_j]` (4x less DRAM!), and `Xbc` across 4 tokens
// `i0..i0+3`, with 100% active threads even when `d_head == 64`.
// Grid: (num_chunks, num_heads, ceil(chunk_size / 4)), TG: (128, 1, 1)
kernel void mamba2_ssd_chunk_output_f32(
    const device bf16_t* Xbc [[buffer(0)]],       // [T_win, conv_dim]
    const device float* DtIn [[buffer(1)]],       // [T_win, num_heads]
    const device float* AcsIn [[buffer(2)]],      // [T_win, num_heads]
    const device float* ChunkStates [[buffer(3)]],// [num_chunks, num_heads, d_head, n_state] (pre)
    const device float* DSkip [[buffer(4)]],      // [num_heads]
    device float* YOut [[buffer(5)]],             // [T_win, num_heads * d_head]
    constant Mamba2SsmParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c = tgid.x;
    uint h = tgid.y;
    uint i0 = tgid.z * 4u;
    if (c >= p.num_chunks || h >= p.num_heads) return;
    uint t0 = c * p.chunk_size;
    if (t0 >= p.num_tokens) return;
    uint chunk_len = min(p.chunk_size, p.num_tokens - t0);
    if (i0 >= chunk_len) return;
    uint bi = min(4u, chunk_len - i0);
    uint i_last = i0 + bi - 1u;

    uint tid = sgitg * 32u + lane;
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    uint b_off = d_inner + g * p.n_state;
    uint c_off = d_inner + (p.n_groups + g) * p.n_state;

    threadgroup float c_shared[4][256];
    threadgroup float m_shared[4][128];
    threadgroup float y_off_s[4][256];

    float acs_b[4];
    float out_decay_b[4];
    const float kLog2E = 1.4426950408889634f;
    for (uint b = 0u; b < bi; ++b) {
        uint t_i = t0 + i0 + b;
        const device bf16_t* c_row = Xbc + ulong(t_i) * p.conv_dim + c_off;
        for (uint n = tid; n < p.n_state; n += 128u) {
            c_shared[b][n] = bf16_to_f32(c_row[n]);
        }
        float a = AcsIn[ulong(t_i) * p.num_heads + h];
        acs_b[b] = a;
        out_decay_b[b] = exp2(a * kLog2E);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool vec4_n = (p.n_state & 3u) == 0u;
    bool vec4_b = vec4_n && ((p.conv_dim & 3u) == 0u) && ((b_off & 3u) == 0u) && (((ulong)Xbc & 7ul) == 0ul);
    uint n4 = p.n_state >> 2;

    // 1. Vectorized m_shared[b][j] = dot(C[t0+i0+b], B[t0+j]) * exp(acs_b - acs_j) * dt_j
    //    Reads B[t0+j] ONCE for all 4 tokens!
    for (uint j = sgitg; j <= i_last; j += 4u) {
        uint t_j = t0 + j;
        const device bf16_t* b_row = Xbc + ulong(t_j) * p.conv_dim + b_off;
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
        if (vec4_b) {
            for (uint q = lane; q < n4; q += 32u) {
                uint n0 = q << 2;
                float4 bv = bf16x4_to_f32x4(b_row + n0);
                dot0 += dot(*reinterpret_cast<const threadgroup float4*>(&c_shared[0][n0]), bv);
                if (bi > 1u) dot1 += dot(*reinterpret_cast<const threadgroup float4*>(&c_shared[1][n0]), bv);
                if (bi > 2u) dot2 += dot(*reinterpret_cast<const threadgroup float4*>(&c_shared[2][n0]), bv);
                if (bi > 3u) dot3 += dot(*reinterpret_cast<const threadgroup float4*>(&c_shared[3][n0]), bv);
            }
        } else {
            for (uint n = lane; n < p.n_state; n += 32u) {
                float bv = bf16_to_f32(b_row[n]);
                dot0 = fma(c_shared[0][n], bv, dot0);
                if (bi > 1u) dot1 = fma(c_shared[1][n], bv, dot1);
                if (bi > 2u) dot2 = fma(c_shared[2][n], bv, dot2);
                if (bi > 3u) dot3 = fma(c_shared[3][n], bv, dot3);
            }
        }
        float s0 = simd_sum(dot0);
        float s1 = (bi > 1u) ? simd_sum(dot1) : 0.0f;
        float s2 = (bi > 2u) ? simd_sum(dot2) : 0.0f;
        float s3 = (bi > 3u) ? simd_sum(dot3) : 0.0f;
        if (lane == 0u) {
            ulong th_j = ulong(t_j) * p.num_heads + h;
            float acs_j = AcsIn[th_j];
            float dt_j = DtIn[th_j];
            m_shared[0][j] = (j <= i0) ? (s0 * exp2((acs_b[0] - acs_j) * kLog2E) * dt_j) : 0.0f;
            if (bi > 1u) {
                m_shared[1][j] = (j <= i0 + 1u) ? (s1 * exp2((acs_b[1] - acs_j) * kLog2E) * dt_j) : 0.0f;
            }
            if (bi > 2u) {
                m_shared[2][j] = (j <= i0 + 2u) ? (s2 * exp2((acs_b[2] - acs_j) * kLog2E) * dt_j) : 0.0f;
            }
            if (bi > 3u) {
                m_shared[3][j] = (j <= i0 + 3u) ? (s3 * exp2((acs_b[3] - acs_j) * kLog2E) * dt_j) : 0.0f;
            }
        }
    }

    // 2. Vectorized y_off[b][p_idx] = dot(C[t0+i0+b], pre_state[p_idx]) * exp(acs_b)
    //    Reads ChunkStates ONCE for all 4 tokens (4x DRAM reduction!).
    const device float* pre_head = ChunkStates
        + (ulong(c) * p.num_heads + h) * ulong(p.d_head) * p.n_state;
    for (uint p_idx = sgitg; p_idx < p.d_head; p_idx += 4u) {
        const device float* pre_hp = pre_head + ulong(p_idx) * p.n_state;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (vec4_n && (((ulong)pre_hp & 15ul) == 0ul)) {
            const device float4* pre4 = reinterpret_cast<const device float4*>(pre_hp);
            for (uint q = lane; q < n4; q += 32u) {
                uint n0 = q << 2;
                float4 sv = pre4[q];
                o0 += dot(*reinterpret_cast<const threadgroup float4*>(&c_shared[0][n0]), sv);
                if (bi > 1u) o1 += dot(*reinterpret_cast<const threadgroup float4*>(&c_shared[1][n0]), sv);
                if (bi > 2u) o2 += dot(*reinterpret_cast<const threadgroup float4*>(&c_shared[2][n0]), sv);
                if (bi > 3u) o3 += dot(*reinterpret_cast<const threadgroup float4*>(&c_shared[3][n0]), sv);
            }
        } else {
            for (uint n = lane; n < p.n_state; n += 32u) {
                float sv = pre_hp[n];
                o0 = fma(c_shared[0][n], sv, o0);
                if (bi > 1u) o1 = fma(c_shared[1][n], sv, o1);
                if (bi > 2u) o2 = fma(c_shared[2][n], sv, o2);
                if (bi > 3u) o3 = fma(c_shared[3][n], sv, o3);
            }
        }
        float r0 = simd_sum(o0) * out_decay_b[0];
        float r1 = (bi > 1u) ? (simd_sum(o1) * out_decay_b[1]) : 0.0f;
        float r2 = (bi > 2u) ? (simd_sum(o2) * out_decay_b[2]) : 0.0f;
        float r3 = (bi > 3u) ? (simd_sum(o3) * out_decay_b[3]) : 0.0f;
        if (lane == 0u && p_idx < 256u) {
            y_off_s[0][p_idx] = r0;
            if (bi > 1u) y_off_s[1][p_idx] = r1;
            if (bi > 2u) y_off_s[2][p_idx] = r2;
            if (bi > 3u) y_off_s[3][p_idx] = r3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Coalesced Y_diag across p_idx with 100% active threads for d_head <= 64!
    float d_val = DSkip[h];
    uint head_base = h * p.d_head;
    if (p.d_head <= 64u) {
        uint grp = tid >> 6u;      // 0 -> tokens (0, 1); 1 -> tokens (2, 3)
        uint p_idx = tid & 63u;
        uint b0 = grp << 1u;
        if (p_idx < p.d_head && b0 < bi) {
            bool has_b1 = (b0 + 1u) < bi;
            uint x_ch = head_base + p_idx;
            uint j_end = has_b1 ? (i0 + b0 + 1u) : (i0 + b0);
            float yd0 = 0.0f;
            float yd1 = 0.0f;
            for (uint j = 0u; j <= j_end; ++j) {
                float x_jp = bf16_to_f32(Xbc[ulong(t0 + j) * p.conv_dim + x_ch]);
                yd0 = fma(m_shared[b0][j], x_jp, yd0);
                if (has_b1) yd1 = fma(m_shared[b0 + 1u][j], x_jp, yd1);
            }
            uint t_a = t0 + i0 + b0;
            float x_a = bf16_to_f32(Xbc[ulong(t_a) * p.conv_dim + x_ch]);
            YOut[ulong(t_a) * d_inner + x_ch] = fma(d_val, x_a, yd0 + y_off_s[b0][p_idx]);
            if (has_b1) {
                uint t_b = t_a + 1u;
                float x_b = bf16_to_f32(Xbc[ulong(t_b) * p.conv_dim + x_ch]);
                YOut[ulong(t_b) * d_inner + x_ch] = fma(d_val, x_b, yd1 + y_off_s[b0 + 1u][p_idx]);
            }
        }
        return;
    }

    for (uint p_idx = tid; p_idx < p.d_head; p_idx += 128u) {
        uint x_ch = head_base + p_idx;
        float yd0 = 0.0f, yd1 = 0.0f, yd2 = 0.0f, yd3 = 0.0f;
        for (uint j = 0u; j <= i_last; ++j) {
            float x_jp = bf16_to_f32(Xbc[ulong(t0 + j) * p.conv_dim + x_ch]);
            yd0 = fma(m_shared[0][j], x_jp, yd0);
            if (bi > 1u) yd1 = fma(m_shared[1][j], x_jp, yd1);
            if (bi > 2u) yd2 = fma(m_shared[2][j], x_jp, yd2);
            if (bi > 3u) yd3 = fma(m_shared[3][j], x_jp, yd3);
        }
        float off0 = (p_idx < 256u) ? y_off_s[0][p_idx] : 0.0f;
        uint t_0 = t0 + i0;
        YOut[ulong(t_0) * d_inner + x_ch] =
            fma(d_val, bf16_to_f32(Xbc[ulong(t_0) * p.conv_dim + x_ch]), yd0 + off0);
        if (bi > 1u) {
            float off1 = (p_idx < 256u) ? y_off_s[1][p_idx] : 0.0f;
            YOut[ulong(t_0 + 1u) * d_inner + x_ch] =
                fma(d_val, bf16_to_f32(Xbc[ulong(t_0 + 1u) * p.conv_dim + x_ch]), yd1 + off1);
        }
        if (bi > 2u) {
            float off2 = (p_idx < 256u) ? y_off_s[2][p_idx] : 0.0f;
            YOut[ulong(t_0 + 2u) * d_inner + x_ch] =
                fma(d_val, bf16_to_f32(Xbc[ulong(t_0 + 2u) * p.conv_dim + x_ch]), yd2 + off2);
        }
        if (bi > 3u) {
            float off3 = (p_idx < 256u) ? y_off_s[3][p_idx] : 0.0f;
            YOut[ulong(t_0 + 3u) * d_inner + x_ch] =
                fma(d_val, bf16_to_f32(Xbc[ulong(t_0 + 3u) * p.conv_dim + x_ch]), yd3 + off3);
        }
    }
}

// ============================================================================
// 4. MambaRMSNormGated (`norm_before_gate = false`, 4-SG single-pass register-cached)
//    u = y_f32 * silu(z_bf16), then per-group RMSNorm(u) * weight_f32 -> BF16
//    Grid: (n_groups, num_tokens, 1), TG: (128, 1, 1)
// ============================================================================
kernel void mamba2_grouped_rmsnorm_gated_bf16(
    const device float* YIn [[buffer(0)]],     // [T, d_inner]
    const device bf16_t* ProjIn [[buffer(1)]], // [T, in_stride] (z at offset 0)
    const device float* Weight [[buffer(2)]],  // [d_inner]
    device bf16_t* Out [[buffer(3)]],          // [T, d_inner]
    constant Mamba2NormParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x;
    uint t = tgid.y;
    if (g >= p.n_groups || t >= p.num_tokens) return;

    uint tid = (sgitg << 5) + lane;
    uint g_size = p.d_inner / p.n_groups;
    uint g0 = g * g_size;
    ulong y_base = ulong(t) * p.d_inner + g0;
    ulong z_base = ulong(t) * p.in_stride + g0;

    threadgroup float sg_sq[4];

    // Single-pass zero-recompute fast path for g_size <= 512 multiple of 4 (Cascade-3: g_size == 512):
    // each of 128 threads loads 1 float4, computes silu(z) ONCE, reduces across 4 SGs, and stores!
    if (g_size <= 512u
        && (g_size & 3u) == 0u
        && (((ulong)(YIn + y_base) | (ulong)(Weight + g0)) & 15ul) == 0ul
        && (((ulong)(ProjIn + z_base)) & 7ul) == 0ul) {
        uint g4 = g_size >> 2;
        float4 uv = float4(0.0f);
        float sq = 0.0f;
        if (tid < g4) {
            const device float4* y4 = reinterpret_cast<const device float4*>(YIn + y_base);
            float4 yv = y4[tid];
            float4 zv = bf16x4_to_f32x4(ProjIn + z_base + (tid << 2));
            uv = float4(
                yv.x * mamba2_silu_f32(zv.x),
                yv.y * mamba2_silu_f32(zv.y),
                yv.z * mamba2_silu_f32(zv.z),
                yv.w * mamba2_silu_f32(zv.w)
            );
            sq = dot(uv, uv);
        }
        float w_sum = simd_sum(sq);
        if (lane == 0u) sg_sq[sgitg] = w_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
        float rstd = rsqrt(tot_sq / float(g_size) + p.eps);
        if (tid < g4) {
            const device float4* w4 = reinterpret_cast<const device float4*>(Weight + g0);
            float4 wv = w4[tid] * rstd;
            uint o0 = tid << 2;
            Out[y_base + o0]      = f32_to_bf16(uv.x * wv.x);
            Out[y_base + o0 + 1u] = f32_to_bf16(uv.y * wv.y);
            Out[y_base + o0 + 2u] = f32_to_bf16(uv.z * wv.z);
            Out[y_base + o0 + 3u] = f32_to_bf16(uv.w * wv.w);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint i = tid; i < g_size; i += 128u) {
        float u = YIn[y_base + i] * mamba2_silu_f32(bf16_to_f32(ProjIn[z_base + i]));
        sum_sq = fma(u, u, sum_sq);
    }
    float w_sum = simd_sum(sum_sq);
    if (lane == 0u) sg_sq[sgitg] = w_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
    float rstd = rsqrt(tot_sq / float(g_size) + p.eps);

    for (uint i = tid; i < g_size; i += 128u) {
        float u = YIn[y_base + i] * mamba2_silu_f32(bf16_to_f32(ProjIn[z_base + i]));
        Out[y_base + i] = f32_to_bf16(u * rstd * Weight[g0 + i]);
    }
}

// ============================================================================
// 5. Vectorized GPU-to-GPU State Copy (used for O(1) speculative rollback)
//    Grid: (ceil(count_u32 / 1024), 1, 1), TG: (256, 1, 1) (4 u32 / thread)
// ============================================================================
kernel void mamba2_copy_u32(
    const device uint* Src [[buffer(0)]],
    device uint* Dst [[buffer(1)]],
    constant uint& count_u32 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint i0 = gid << 2;
    if (i0 + 3u < count_u32) {
        *reinterpret_cast<device uint4*>(Dst + i0) = *reinterpret_cast<const device uint4*>(Src + i0);
    } else {
        for (uint i = i0; i < count_u32 && i < i0 + 4u; ++i) {
            Dst[i] = Src[i];
        }
    }
}

// ============================================================================
// 6. Single-Token In-Place Causal Conv1d + SiLU + Shift (`T == 1`)
//    Eliminates double-buffer `swap_conv` ping-pong on B=1 decode so GPU graphs
//    require only ONE graph variant with zero buffer pointer toggles.
//    Grid: (ceil(conv_dim / 64), 1, 1), TG: (64, 1, 1)
// ============================================================================
kernel void mamba2_conv1d_silu_step_inplace_bf16(
    const device bf16_t* ProjIn [[buffer(0)]], // [1, in_stride]
    device bf16_t* ConvState [[buffer(1)]],    // [conv_k - 1, conv_dim] (updated in place)
    const device bf16_t* ConvW [[buffer(2)]],  // [conv_dim, conv_k]
    const device bf16_t* ConvB [[buffer(3)]],  // [conv_dim]
    device bf16_t* XbcOut [[buffer(4)]],       // [1, conv_dim]
    constant Mamba2ConvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ch = gid;
    if (ch >= p.conv_dim || p.conv_k == 0u) return;

    uint keep = p.conv_k - 1u;
    const device bf16_t* cw = ConvW + ulong(ch) * p.conv_k;
    float acc = (p.has_bias != 0u) ? bf16_to_f32(ConvB[ch]) : 0.0f;

    bf16_t cur_in = ProjIn[p.conv_off + ch];
    for (uint tap = 0u; tap < keep; ++tap) {
        bf16_t prev_v = ConvState[ulong(tap) * p.conv_dim + ch];
        acc = fma(bf16_to_f32(prev_v), bf16_to_f32(cw[tap]), acc);
        if (tap > 0u) {
            ConvState[ulong(tap - 1u) * p.conv_dim + ch] = prev_v;
        }
    }
    acc = fma(bf16_to_f32(cur_in), bf16_to_f32(cw[keep]), acc);
    XbcOut[ch] = f32_to_bf16(mamba2_silu_f32(acc));
    if (keep > 0u) {
        ConvState[ulong(keep - 1u) * p.conv_dim + ch] = cur_in;
    }
}

// ============================================================================
// 7. Decode Single-Token Selective SSM Update (`T == 1`, in-place FP16 state)
//    Dequantizes FP16 -> FP32 registers, executes exact FP32 recurrence, stores FP16.
//    Grid: (num_heads, ceil(d_head / 4), 1), TG: (32, 1, 1)
// ============================================================================
kernel void mamba2_ssm_step_f16(
    const device bf16_t* Xbc [[buffer(0)]],
    const device bf16_t* ProjIn [[buffer(1)]],
    const device float* ALog [[buffer(2)]],
    const device float* DtBias [[buffer(3)]],
    const device float* DSkip [[buffer(4)]],
    device half* SsmState [[buffer(5)]],
    device float* YOut [[buffer(6)]],
    constant Mamba2SsmParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    if (h >= p.num_heads || p0 >= p.d_head) return;

    uint p_cnt = min(4u, p.d_head - p0);
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);

    float dt_raw = bf16_to_f32(ProjIn[p.dt_off + h]);
    float dt = clamp(mamba2_softplus_f32(dt_raw + DtBias[h]), p.dt_min, p.dt_max);
    float da = precise::exp(dt * (-precise::exp(ALog[h])));
    float d_val = DSkip[h];

    uint x_base = h * p.d_head + p0;
    float x0 = bf16_to_f32(Xbc[x_base]);
    float x1 = (p_cnt > 1u) ? bf16_to_f32(Xbc[x_base + 1u]) : 0.0f;
    float x2 = (p_cnt > 2u) ? bf16_to_f32(Xbc[x_base + 2u]) : 0.0f;
    float x3 = (p_cnt > 3u) ? bf16_to_f32(Xbc[x_base + 3u]) : 0.0f;
    float dtx0 = dt * x0;
    float dtx1 = dt * x1;
    float dtx2 = dt * x2;
    float dtx3 = dt * x3;

    uint b_base = d_inner + g * p.n_state;
    uint c_base = d_inner + (p.n_groups + g) * p.n_state;
    device half* st0 = SsmState + (ulong(h) * p.d_head + p0) * p.n_state;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if ((p.n_state & 3u) == 0u
        && (((ulong)st0 & 7ul) == 0ul)
        && (((ulong)(Xbc + b_base) | (ulong)(Xbc + c_base)) & 7ul) == 0ul) {
        uint n4 = p.n_state >> 2;
        device half4* s0_4 = reinterpret_cast<device half4*>(st0);
        device half4* s1_4 = reinterpret_cast<device half4*>(st0 + p.n_state);
        device half4* s2_4 = reinterpret_cast<device half4*>(st0 + 2ul * p.n_state);
        device half4* s3_4 = reinterpret_cast<device half4*>(st0 + 3ul * p.n_state);
        for (uint i = lane; i < n4; i += 32u) {
            uint n0 = i << 2;
            float4 bv = bf16x4_to_f32x4(Xbc + b_base + n0);
            float4 cv = bf16x4_to_f32x4(Xbc + c_base + n0);

            float4 v0 = fma(float4(s0_4[i]), float4(da), float4(dtx0) * bv);
            s0_4[i] = half4(v0);
            acc0 += dot(v0, cv);

            if (p_cnt > 1u) {
                float4 v1 = fma(float4(s1_4[i]), float4(da), float4(dtx1) * bv);
                s1_4[i] = half4(v1);
                acc1 += dot(v1, cv);
            }
            if (p_cnt > 2u) {
                float4 v2 = fma(float4(s2_4[i]), float4(da), float4(dtx2) * bv);
                s2_4[i] = half4(v2);
                acc2 += dot(v2, cv);
            }
            if (p_cnt > 3u) {
                float4 v3 = fma(float4(s3_4[i]), float4(da), float4(dtx3) * bv);
                s3_4[i] = half4(v3);
                acc3 += dot(v3, cv);
            }
        }
    } else {
        for (uint n = lane; n < p.n_state; n += 32u) {
            float bv = bf16_to_f32(Xbc[b_base + n]);
            float cv = bf16_to_f32(Xbc[c_base + n]);
            float v0 = fma(float(st0[n]), da, dtx0 * bv);
            st0[n] = half(v0);
            acc0 = fma(v0, cv, acc0);
            if (p_cnt > 1u) {
                float v1 = fma(float(st0[p.n_state + n]), da, dtx1 * bv);
                st0[p.n_state + n] = half(v1);
                acc1 = fma(v1, cv, acc1);
            }
            if (p_cnt > 2u) {
                float v2 = fma(float(st0[2ul * p.n_state + n]), da, dtx2 * bv);
                st0[2ul * p.n_state + n] = half(v2);
                acc2 = fma(v2, cv, acc2);
            }
            if (p_cnt > 3u) {
                float v3 = fma(float(st0[3ul * p.n_state + n]), da, dtx3 * bv);
                st0[3ul * p.n_state + n] = half(v3);
                acc3 = fma(v3, cv, acc3);
            }
        }
    }

    float y0 = simd_sum(acc0);
    float y1 = simd_sum(acc1);
    float y2 = simd_sum(acc2);
    float y3 = simd_sum(acc3);
    if (lane == 0u) {
        YOut[x_base] = fma(d_val, x0, y0);
        if (p_cnt > 1u) YOut[x_base + 1u] = fma(d_val, x1, y1);
        if (p_cnt > 2u) YOut[x_base + 2u] = fma(d_val, x2, y2);
        if (p_cnt > 3u) YOut[x_base + 3u] = fma(d_val, x3, y3);
    }
}

inline char mamba2_quant_i8_elem(float v, float inv_scale) {
    float q = clamp(rint(v * inv_scale), -127.0f, 127.0f);
    return static_cast<char>(int(q));
}

// ============================================================================
// 8. Decode Single-Token Selective SSM Update (`T == 1`, symmetric per-row INT8 state)
//    SsmState: [num_heads, d_head, n_state] int8 (`char`)
//    SsmScales: [num_heads, d_head] float32 (`scale = amax / 127.0`)
//    Dequantizes to FP32 registers during recurrence, computes per-row amax via
//    `simd_max`, and requantizes on writeback (~3.9x smaller state & HBM traffic).
//    Grid: (num_heads, ceil(d_head / 4), 1), TG: (32, 1, 1)
// ============================================================================
kernel void mamba2_ssm_step_i8(
    const device bf16_t* Xbc [[buffer(0)]],
    const device bf16_t* ProjIn [[buffer(1)]],
    const device float* ALog [[buffer(2)]],
    const device float* DtBias [[buffer(3)]],
    const device float* DSkip [[buffer(4)]],
    device char* SsmState [[buffer(5)]],
    device float* SsmScales [[buffer(6)]],
    device float* YOut [[buffer(7)]],
    constant Mamba2SsmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    if (h >= p.num_heads || p0 >= p.d_head || p.n_state > 256u) return;

    uint p_cnt = min(4u, p.d_head - p0);
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);

    float dt_raw = bf16_to_f32(ProjIn[p.dt_off + h]);
    float dt = clamp(mamba2_softplus_f32(dt_raw + DtBias[h]), p.dt_min, p.dt_max);
    float da = precise::exp(dt * (-precise::exp(ALog[h])));
    float d_val = DSkip[h];

    uint x_base = h * p.d_head + p0;
    float x[4];
    float dtx[4];
    float sc_old[4];
    for (uint r = 0u; r < 4u; ++r) {
        x[r] = (r < p_cnt) ? bf16_to_f32(Xbc[x_base + r]) : 0.0f;
        dtx[r] = dt * x[r];
        sc_old[r] = (r < p_cnt) ? SsmScales[ulong(h) * p.d_head + p0 + r] : 0.0f;
    }

    uint b_base = d_inner + g * p.n_state;
    uint c_base = d_inner + (p.n_groups + g) * p.n_state;
    device char* st0 = SsmState + (ulong(h) * p.d_head + p0) * p.n_state;

    // Fast 1-char4-per-lane register-resident path for n_state <= 128 multiple of 4 (Cascade-3: 128)
    if (p.n_state <= 128u
        && (p.n_state & 3u) == 0u
        && (((ulong)st0 & 3ul) == 0ul)
        && (((ulong)(Xbc + b_base) | (ulong)(Xbc + c_base)) & 7ul) == 0ul) {
        uint n4 = p.n_state >> 2;
        bool active = (lane < n4);
        float4 bv = active ? bf16x4_to_f32x4(Xbc + b_base + (lane << 2)) : float4(0.0f);
        float4 cv = active ? bf16x4_to_f32x4(Xbc + c_base + (lane << 2)) : float4(0.0f);

        for (uint r = 0u; r < p_cnt; ++r) {
            device char4* sr = reinterpret_cast<device char4*>(st0 + ulong(r) * p.n_state);
            float4 v = float4(0.0f);
            float acc = 0.0f;
            float local_max = 0.0f;
            if (active) {
                char4 q_old = sr[lane];
                float4 s_old = float4(q_old) * sc_old[r];
                v = fma(s_old, float4(da), float4(dtx[r]) * bv);
                acc = dot(v, cv);
                float4 av = fabs(v);
                local_max = max(max(av.x, av.y), max(av.z, av.w));
            }
            float y = simd_sum(acc);
            float amax = simd_max(local_max);
            float new_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (active) {
                sr[lane] = char4(
                    mamba2_quant_i8_elem(v.x, inv_scale),
                    mamba2_quant_i8_elem(v.y, inv_scale),
                    mamba2_quant_i8_elem(v.z, inv_scale),
                    mamba2_quant_i8_elem(v.w, inv_scale)
                );
            }
            if (lane == 0u) {
                SsmScales[ulong(h) * p.d_head + p0 + r] = new_scale;
                YOut[x_base + r] = fma(d_val, x[r], y);
            }
        }
        return;
    }

    // General single-pass path for any n_state <= 256 (up to 8 elements per lane).
    float b_reg[8];
    float c_reg[8];
    uint n_iters = (p.n_state + 31u) >> 5;
    for (uint it = 0u; it < n_iters; ++it) {
        uint n = lane + (it << 5);
        b_reg[it] = (n < p.n_state) ? bf16_to_f32(Xbc[b_base + n]) : 0.0f;
        c_reg[it] = (n < p.n_state) ? bf16_to_f32(Xbc[c_base + n]) : 0.0f;
    }

    for (uint r = 0u; r < p_cnt; ++r) {
        device char* sr = st0 + ulong(r) * p.n_state;
        float v_reg[8];
        float acc = 0.0f;
        float local_max = 0.0f;
        for (uint it = 0u; it < n_iters; ++it) {
            uint n = lane + (it << 5);
            if (n < p.n_state) {
                float s_old = float(int(sr[n])) * sc_old[r];
                float v = fma(s_old, da, dtx[r] * b_reg[it]);
                v_reg[it] = v;
                acc = fma(v, c_reg[it], acc);
                local_max = max(local_max, fabs(v));
            } else {
                v_reg[it] = 0.0f;
            }
        }
        float y = simd_sum(acc);
        float amax = simd_max(local_max);
        float new_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (uint it = 0u; it < n_iters; ++it) {
            uint n = lane + (it << 5);
            if (n < p.n_state) {
                sr[n] = mamba2_quant_i8_elem(v_reg[it], inv_scale);
            }
        }
        if (lane == 0u) {
            SsmScales[ulong(h) * p.d_head + p0 + r] = new_scale;
            YOut[x_base + r] = fma(d_val, x[r], y);
        }
    }
}

// ============================================================================
// 9. SSM State Precision Conversion Kernels (FP16 <-> FP32, INT8 <-> FP32)
// ============================================================================
kernel void mamba2_ssm_state_f16_to_f32(
    const device half* Src [[buffer(0)]],
    device float* Dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        Dst[gid] = float(Src[gid]);
    }
}

kernel void mamba2_ssm_state_f32_to_f16(
    const device float* Src [[buffer(0)]],
    device half* Dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        Dst[gid] = half(Src[gid]);
    }
}

kernel void mamba2_ssm_state_i8_to_f32(
    const device char* Src [[buffer(0)]],
    const device float* Scales [[buffer(1)]],
    device float* Dst [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& n_state [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    if (row >= num_rows) return;
    float sc = Scales[row];
    ulong base = ulong(row) * n_state;
    for (uint n = lane; n < n_state; n += 32u) {
        Dst[base + n] = float(int(Src[base + n])) * sc;
    }
}

kernel void mamba2_ssm_state_f32_to_i8(
    const device float* Src [[buffer(0)]],
    device char* Dst [[buffer(1)]],
    device float* Scales [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& n_state [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    if (row >= num_rows) return;
    ulong base = ulong(row) * n_state;
    float local_max = 0.0f;
    for (uint n = lane; n < n_state; n += 32u) {
        local_max = max(local_max, fabs(Src[base + n]));
    }
    float amax = simd_max(local_max);
    float new_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint n = lane; n < n_state; n += 32u) {
        Dst[base + n] = mamba2_quant_i8_elem(Src[base + n], inv_scale);
    }
    if (lane == 0u) {
        Scales[row] = new_scale;
    }
}
