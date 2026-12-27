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
// 2. Decode Single-Token Selective SSM Update (`T == 1`, in-place FP32 state)
//    Grid: (num_heads, d_head, 1), TG: (32, 1, 1) — 1 simdgroup per (h, p)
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
    uint p_idx = tgid.y;
    if (h >= p.num_heads || p_idx >= p.d_head) return;

    uint d_inner = p.num_heads * p.d_head;
    uint h_per_g = p.num_heads / p.n_groups;
    uint g = h / h_per_g;

    float dt_raw = bf16_to_f32(ProjIn[p.dt_off + h]);
    float dt = clamp(mamba2_softplus_f32(dt_raw + DtBias[h]), p.dt_min, p.dt_max);
    float a_val = -precise::exp(ALog[h]);
    float da = precise::exp(dt * a_val);

    float x_hp = bf16_to_f32(Xbc[h * p.d_head + p_idx]);
    float dt_x = dt * x_hp;

    uint b_base = d_inner + g * p.n_state;
    uint c_base = d_inner + (p.n_groups + g) * p.n_state;
    device float* st = SsmState + (ulong(h) * p.d_head + p_idx) * p.n_state;

    float acc = 0.0f;
    if ((p.n_state & 3u) == 0u && (((ulong)st & 15ul) == 0ul)) {
        uint n4 = p.n_state >> 2;
        device float4* st4 = reinterpret_cast<device float4*>(st);
        for (uint i = lane; i < n4; i += 32u) {
            uint n0 = i << 2;
            float4 s = st4[i];
            float4 bv = bf16x4_to_f32x4(Xbc + b_base + n0);
            float4 cv = bf16x4_to_f32x4(Xbc + c_base + n0);
            s = fma(s, float4(da), float4(dt_x) * bv);
            st4[i] = s;
            acc += dot(s, cv);
        }
    } else {
        for (uint n = lane; n < p.n_state; n += 32u) {
            float bv = bf16_to_f32(Xbc[b_base + n]);
            float cv = bf16_to_f32(Xbc[c_base + n]);
            float s = fma(st[n], da, dt_x * bv);
            st[n] = s;
            acc = fma(s, cv, acc);
        }
    }

    float y_val = simd_sum(acc);
    if (lane == 0u) {
        YOut[h * p.d_head + p_idx] = fma(DSkip[h], x_hp, y_val);
    }
}

// ============================================================================
// 3. Chunked SSD Prefill (4-stage pipeline, T_win <= MAX_CHUNKS * chunk_size)
// ============================================================================

// Stage 3a: Compute per-token discretized dt and chunk-local cumulative A_cs.
// Grid: (num_chunks, num_heads, 1), TG: (1, 1, 1)
kernel void mamba2_ssd_prep_dt_acs_f32(
    const device bf16_t* ProjIn [[buffer(0)]], // [T_win, in_stride]
    const device float* ALog [[buffer(1)]],    // [num_heads]
    const device float* DtBias [[buffer(2)]],  // [num_heads]
    device float* DtOut [[buffer(3)]],         // [T_win, num_heads]
    device float* AcsOut [[buffer(4)]],        // [T_win, num_heads]
    constant Mamba2SsmParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint h = gid.y;
    if (c >= p.num_chunks || h >= p.num_heads) return;

    uint t0 = c * p.chunk_size;
    uint len = min(p.chunk_size, p.num_tokens - t0);
    float a_val = -precise::exp(ALog[h]);
    float bias = DtBias[h];
    float running = 0.0f;

    for (uint i = 0u; i < len; ++i) {
        uint t = t0 + i;
        float dt_raw = bf16_to_f32(ProjIn[ulong(t) * p.in_stride + p.dt_off + h]);
        float dt = clamp(mamba2_softplus_f32(dt_raw + bias), p.dt_min, p.dt_max);
        running += a_val * dt;
        ulong idx = ulong(t) * p.num_heads + h;
        DtOut[idx] = dt;
        AcsOut[idx] = running;
    }
}

// Stage 3b: Compute intra-chunk state contributions `ChunkStates[c, h, p, n]`.
// Grid: (num_chunks, num_heads, d_head), TG: (32, 1, 1)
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
    uint p_idx = tgid.z;
    if (c >= p.num_chunks || h >= p.num_heads || p_idx >= p.d_head) return;

    uint t0 = c * p.chunk_size;
    uint len = min(p.chunk_size, p.num_tokens - t0);
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    uint b_off = d_inner + g * p.n_state;
    float a_end = AcsIn[ulong(t0 + len - 1u) * p.num_heads + h];

    device float* dst = ChunkStates
        + ((ulong(c) * p.num_heads + h) * p.d_head + p_idx) * p.n_state;

    // Fast path for n_state <= 256 (up to 8 registers/lane -> 1 pass over j in 0..len).
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_iters = (p.n_state + 31u) >> 5;
    if (n_iters <= 8u) {
        for (uint j = 0u; j < len; ++j) {
            uint t = t0 + j;
            ulong th = ulong(t) * p.num_heads + h;
            float coeff = precise::exp(a_end - AcsIn[th]) * DtIn[th]
                * bf16_to_f32(Xbc[ulong(t) * p.conv_dim + h * p.d_head + p_idx]);
            const device bf16_t* b_row = Xbc + ulong(t) * p.conv_dim + b_off;
            for (uint it = 0u; it < n_iters; ++it) {
                uint n = lane + (it << 5);
                if (n < p.n_state) {
                    acc[it] = fma(coeff, bf16_to_f32(b_row[n]), acc[it]);
                }
            }
        }
        for (uint it = 0u; it < n_iters; ++it) {
            uint n = lane + (it << 5);
            if (n < p.n_state) {
                dst[n] = acc[it];
            }
        }
    } else {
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

// Stage 3d: Fused intra-chunk Y_diag + inter-chunk Y_off + D*x with ZERO global M_mat buffer!
// Grid: (num_chunks, num_heads, chunk_size), TG: (128, 1, 1) (4 simdgroups per (c, h, i))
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
    uint i = tgid.z;
    if (c >= p.num_chunks || h >= p.num_heads) return;
    uint t0 = c * p.chunk_size;
    uint t_i = t0 + i;
    if (t_i >= p.num_tokens || i >= p.chunk_size) return;

    uint tid = sgitg * 32u + lane;
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    uint b_off = d_inner + g * p.n_state;
    uint c_off = d_inner + (p.n_groups + g) * p.n_state;

    threadgroup float c_shared[256];
    threadgroup float m_shared[128];

    const device bf16_t* c_row = Xbc + ulong(t_i) * p.conv_dim + c_off;
    for (uint n = tid; n < p.n_state; n += 128u) {
        c_shared[n] = bf16_to_f32(c_row[n]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acs_i = AcsIn[ulong(t_i) * p.num_heads + h];
    float out_decay = precise::exp(acs_i);

    // Cooperatively compute m_shared[j] = dot(C[t_i], B[t0+j]) * exp(acs_i - acs_j) * dt_j
    for (uint j = sgitg; j <= i; j += 4u) {
        uint t_j = t0 + j;
        const device bf16_t* b_row = Xbc + ulong(t_j) * p.conv_dim + b_off;
        float dot_cb = 0.0f;
        for (uint n = lane; n < p.n_state; n += 32u) {
            dot_cb = fma(c_shared[n], bf16_to_f32(b_row[n]), dot_cb);
        }
        float sum_cb = simd_sum(dot_cb);
        if (lane == 0u) {
            ulong th_j = ulong(t_j) * p.num_heads + h;
            m_shared[j] = sum_cb * precise::exp(acs_i - AcsIn[th_j]) * DtIn[th_j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float d_val = DSkip[h];
    const device float* pre_head = ChunkStates
        + (ulong(c) * p.num_heads + h) * ulong(p.d_head) * p.n_state;

    for (uint p_idx = sgitg; p_idx < p.d_head; p_idx += 4u) {
        float y_diag = 0.0f;
        uint x_ch = h * p.d_head + p_idx;
        for (uint j = lane; j <= i; j += 32u) {
            float x_jp = bf16_to_f32(Xbc[ulong(t0 + j) * p.conv_dim + x_ch]);
            y_diag = fma(m_shared[j], x_jp, y_diag);
        }
        float diag_sum = simd_sum(y_diag);

        const device float* pre_hp = pre_head + ulong(p_idx) * p.n_state;
        float y_off = 0.0f;
        for (uint n = lane; n < p.n_state; n += 32u) {
            y_off = fma(c_shared[n], pre_hp[n], y_off);
        }
        float off_sum = simd_sum(y_off) * out_decay;

        if (lane == 0u) {
            float x_ip = bf16_to_f32(Xbc[ulong(t_i) * p.conv_dim + x_ch]);
            YOut[ulong(t_i) * d_inner + x_ch] = fma(d_val, x_ip, diag_sum + off_sum);
        }
    }
}

// ============================================================================
// 4. MambaRMSNormGated (`norm_before_gate = false`, per-group RMSNorm)
//    u = y_f32 * silu(z_bf16), then per-group RMSNorm(u) * weight_f32 -> BF16
//    Grid: (n_groups, num_tokens, 1), TG: (32, 1, 1)
// ============================================================================
kernel void mamba2_grouped_rmsnorm_gated_bf16(
    const device float* YIn [[buffer(0)]],     // [T, d_inner]
    const device bf16_t* ProjIn [[buffer(1)]], // [T, in_stride] (z at offset 0)
    const device float* Weight [[buffer(2)]],  // [d_inner]
    device bf16_t* Out [[buffer(3)]],          // [T, d_inner]
    constant Mamba2NormParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x;
    uint t = tgid.y;
    if (g >= p.n_groups || t >= p.num_tokens) return;

    uint g_size = p.d_inner / p.n_groups;
    uint g0 = g * g_size;
    ulong y_base = ulong(t) * p.d_inner + g0;
    ulong z_base = ulong(t) * p.in_stride + g0;

    float sum_sq = 0.0f;
    for (uint i = lane; i < g_size; i += 32u) {
        float u = YIn[y_base + i] * mamba2_silu_f32(bf16_to_f32(ProjIn[z_base + i]));
        sum_sq = fma(u, u, sum_sq);
    }
    float mean_sq = simd_sum(sum_sq) / float(g_size);
    float rstd = rsqrt(mean_sq + p.eps);

    for (uint i = lane; i < g_size; i += 32u) {
        float u = YIn[y_base + i] * mamba2_silu_f32(bf16_to_f32(ProjIn[z_base + i]));
        Out[y_base + i] = f32_to_bf16(u * rstd * Weight[g0 + i]);
    }
}
