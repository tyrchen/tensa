// Shared backend-generic Mamba-2 Selective State Space (SSD) NVIDIA CUDA kernels for
// `tensa-ops` (`clade:RFC-160`, `clade:PLAN-122`).
//
// 100% ABI-matched with `crates/ops/shaders/mamba2.metal` and `crates/ops/src/mamba2.rs`.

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

__device__ __forceinline__ float mamba2_silu_f32(float x) {
    return (x >= -80.0f) ? (x / (1.0f + expf(-x))) : 0.0f;
}

__device__ __forceinline__ float mamba2_softplus_f32(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

__device__ __forceinline__ float mamba2_clamp_f32(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

TENSA_KERNEL mamba2_conv1d_silu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* ProjIn,
    const bf16_t* PrevConvState,
    const bf16_t* ConvW,
    const bf16_t* ConvB,
    bf16_t* XbcOut,
    bf16_t* NewConvState,
    Mamba2ConvParams p
) {
    uint3 gid = thread_position_in_grid();
    uint ch = gid.x;
    uint t = gid.y;
    if (ch >= p.conv_dim || t >= p.num_tokens) return;

    uint keep = p.conv_k - 1u;
    const bf16_t* cw = ConvW + static_cast<ulong>(ch) * p.conv_k;
    float acc = (p.has_bias != 0u) ? bf16_to_f32(ConvB[ch]) : 0.0f;

    for (uint tap = 0u; tap < p.conv_k; ++tap) {
        int src = static_cast<int>(t) + static_cast<int>(tap) - static_cast<int>(keep);
        float v;
        if (src < 0) {
            v = bf16_to_f32(PrevConvState[static_cast<ulong>(src + static_cast<int>(keep)) * p.conv_dim + ch]);
        } else {
            v = bf16_to_f32(ProjIn[static_cast<ulong>(src) * p.in_stride + p.conv_off + ch]);
        }
        acc = fmaf(v, bf16_to_f32(cw[tap]), acc);
    }
    XbcOut[static_cast<ulong>(t) * p.conv_dim + ch] = f32_to_bf16(mamba2_silu_f32(acc));

    if (t == p.num_tokens - 1u && keep > 0u) {
        for (uint slot = 0u; slot < keep; ++slot) {
            int src = static_cast<int>(p.num_tokens) - static_cast<int>(keep) + static_cast<int>(slot);
            bf16_t val;
            if (src < 0) {
                val = PrevConvState[static_cast<ulong>(src + static_cast<int>(keep)) * p.conv_dim + ch];
            } else {
                val = ProjIn[static_cast<ulong>(src) * p.in_stride + p.conv_off + ch];
            }
            NewConvState[static_cast<ulong>(slot) * p.conv_dim + ch] = val;
        }
    }
}

TENSA_KERNEL mamba2_conv1d_silu_verify_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* ProjIn,
    const bf16_t* PrevConvState,
    const bf16_t* ConvW,
    const bf16_t* ConvB,
    bf16_t* XbcOut,
    bf16_t* NewConvState,
    bf16_t* StageConvStates,
    Mamba2ConvParams p
) {
    uint3 gid = thread_position_in_grid();
    uint ch = gid.x;
    if (ch >= p.conv_dim || p.num_tokens == 0u || p.num_tokens > 4u) return;

    uint keep = p.conv_k - 1u;
    const bf16_t* cw = ConvW + static_cast<ulong>(ch) * p.conv_k;
    float bias = (p.has_bias != 0u) ? bf16_to_f32(ConvB[ch]) : 0.0f;
    ulong stage_stride = static_cast<ulong>(keep) * p.conv_dim;

    for (uint t = 0u; t < p.num_tokens; ++t) {
        float acc = bias;
        for (uint tap = 0u; tap < p.conv_k; ++tap) {
            int src = static_cast<int>(t) + static_cast<int>(tap) - static_cast<int>(keep);
            float v = (src < 0)
                ? bf16_to_f32(PrevConvState[static_cast<ulong>(src + static_cast<int>(keep)) * p.conv_dim + ch])
                : bf16_to_f32(ProjIn[static_cast<ulong>(src) * p.in_stride + p.conv_off + ch]);
            acc = fmaf(v, bf16_to_f32(cw[tap]), acc);
        }
        XbcOut[static_cast<ulong>(t) * p.conv_dim + ch] = f32_to_bf16(mamba2_silu_f32(acc));

        if (keep > 0u) {
            bf16_t* dst = (t + 1u < p.num_tokens)
                ? (StageConvStates + static_cast<ulong>(t) * stage_stride)
                : NewConvState;
            for (uint slot = 0u; slot < keep; ++slot) {
                int src = static_cast<int>(t + 1u) - static_cast<int>(keep) + static_cast<int>(slot);
                bf16_t val = (src < 0)
                    ? PrevConvState[static_cast<ulong>(src + static_cast<int>(keep)) * p.conv_dim + ch]
                    : ProjIn[static_cast<ulong>(src) * p.in_stride + p.conv_off + ch];
                dst[static_cast<ulong>(slot) * p.conv_dim + ch] = val;
            }
        }
    }
}

TENSA_KERNEL mamba2_ssm_step_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Xbc,
    const bf16_t* ProjIn,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    float* SsmState,
    float* YOut,
    Mamba2SsmParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    if (h >= p.num_heads || p0 >= p.d_head) return;

    uint p_cnt = (p.d_head - p0 < 4u) ? (p.d_head - p0) : 4u;
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);

    float dt_raw = bf16_to_f32(ProjIn[p.dt_off + h]);
    float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + DtBias[h]), p.dt_min, p.dt_max);
    float da = expf(dt * (-expf(ALog[h])));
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
    float* st0 = SsmState + (static_cast<ulong>(h) * p.d_head + p0) * p.n_state;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint n = lane; n < p.n_state; n += 32u) {
        float bv = bf16_to_f32(Xbc[b_base + n]);
        float cv = bf16_to_f32(Xbc[c_base + n]);
        float v0 = fmaf(st0[n], da, dtx0 * bv);
        st0[n] = v0;
        acc0 = fmaf(v0, cv, acc0);
        if (p_cnt > 1u) {
            float v1 = fmaf(st0[p.n_state + n], da, dtx1 * bv);
            st0[p.n_state + n] = v1;
            acc1 = fmaf(v1, cv, acc1);
        }
        if (p_cnt > 2u) {
            float v2 = fmaf(st0[2ul * p.n_state + n], da, dtx2 * bv);
            st0[2ul * p.n_state + n] = v2;
            acc2 = fmaf(v2, cv, acc2);
        }
        if (p_cnt > 3u) {
            float v3 = fmaf(st0[3ul * p.n_state + n], da, dtx3 * bv);
            st0[3ul * p.n_state + n] = v3;
            acc3 = fmaf(v3, cv, acc3);
        }
    }

    float y0 = simd_sum(acc0);
    float y1 = simd_sum(acc1);
    float y2 = simd_sum(acc2);
    float y3 = simd_sum(acc3);
    if (lane == 0u) {
        YOut[x_base] = fmaf(d_val, x0, y0);
        if (p_cnt > 1u) YOut[x_base + 1u] = fmaf(d_val, x1, y1);
        if (p_cnt > 2u) YOut[x_base + 2u] = fmaf(d_val, x2, y2);
        if (p_cnt > 3u) YOut[x_base + 3u] = fmaf(d_val, x3, y3);
    }
}

TENSA_KERNEL mamba2_ssm_verify_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Xbc,
    const bf16_t* ProjIn,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    float* SsmState,
    float* StageSsmStates,
    float* YOut,
    Mamba2SsmParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    if (h >= p.num_heads || p0 >= p.d_head || p.num_tokens == 0u || p.num_tokens > 4u) return;

    uint p_cnt = (p.d_head - p0 < 4u) ? (p.d_head - p0) : 4u;
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    float a_val = -expf(ALog[h]);
    float dt_b = DtBias[h];
    float d_val = DSkip[h];

    uint b_off = d_inner + g * p.n_state;
    uint c_off = d_inner + (p.n_groups + g) * p.n_state;
    ulong state_elems = static_cast<ulong>(p.num_heads) * p.d_head * p.n_state;
    ulong row_off = (static_cast<ulong>(h) * p.d_head + p0) * p.n_state;
    float* st0 = SsmState + row_off;

    for (uint t = 0u; t < p.num_tokens; ++t) {
        float dt_raw = bf16_to_f32(ProjIn[static_cast<ulong>(t) * p.in_stride + p.dt_off + h]);
        float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + dt_b), p.dt_min, p.dt_max);
        float da = expf(dt * a_val);

        const bf16_t* xbc_t = Xbc + static_cast<ulong>(t) * p.conv_dim;
        uint x_base = h * p.d_head + p0;
        float x0 = bf16_to_f32(xbc_t[x_base]);
        float x1 = (p_cnt > 1u) ? bf16_to_f32(xbc_t[x_base + 1u]) : 0.0f;
        float x2 = (p_cnt > 2u) ? bf16_to_f32(xbc_t[x_base + 2u]) : 0.0f;
        float x3 = (p_cnt > 3u) ? bf16_to_f32(xbc_t[x_base + 3u]) : 0.0f;
        float* stage_dst = (t + 1u < p.num_tokens)
            ? (StageSsmStates + static_cast<ulong>(t) * state_elems + row_off)
            : st0;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint n = lane; n < p.n_state; n += 32u) {
            float bv = bf16_to_f32(xbc_t[b_off + n]);
            float cv = bf16_to_f32(xbc_t[c_off + n]);
            float v0 = fmaf(st0[n], da, dt * x0 * bv);
            st0[n] = v0;
            if (t + 1u < p.num_tokens) stage_dst[n] = v0;
            acc0 = fmaf(v0, cv, acc0);
            if (p_cnt > 1u) {
                float v1 = fmaf(st0[p.n_state + n], da, dt * x1 * bv);
                st0[p.n_state + n] = v1;
                if (t + 1u < p.num_tokens) stage_dst[p.n_state + n] = v1;
                acc1 = fmaf(v1, cv, acc1);
            }
            if (p_cnt > 2u) {
                float v2 = fmaf(st0[2ul * p.n_state + n], da, dt * x2 * bv);
                st0[2ul * p.n_state + n] = v2;
                if (t + 1u < p.num_tokens) stage_dst[2ul * p.n_state + n] = v2;
                acc2 = fmaf(v2, cv, acc2);
            }
            if (p_cnt > 3u) {
                float v3 = fmaf(st0[3ul * p.n_state + n], da, dt * x3 * bv);
                st0[3ul * p.n_state + n] = v3;
                if (t + 1u < p.num_tokens) stage_dst[3ul * p.n_state + n] = v3;
                acc3 = fmaf(v3, cv, acc3);
            }
        }
        float y0 = simd_sum(acc0);
        float y1 = simd_sum(acc1);
        float y2 = simd_sum(acc2);
        float y3 = simd_sum(acc3);
        if (lane == 0u) {
            ulong yo = static_cast<ulong>(t) * d_inner + x_base;
            YOut[yo] = fmaf(d_val, x0, y0);
            if (p_cnt > 1u) YOut[yo + 1u] = fmaf(d_val, x1, y1);
            if (p_cnt > 2u) YOut[yo + 2u] = fmaf(d_val, x2, y2);
            if (p_cnt > 3u) YOut[yo + 3u] = fmaf(d_val, x3, y3);
        }
    }
}

TENSA_KERNEL mamba2_ssd_prep_dt_acs_f32(
    TENSA_GRID_PARAM,
    const bf16_t* ProjIn,
    const float* ALog,
    const float* DtBias,
    float* DtOut,
    float* AcsOut,
    Mamba2SsmParams p
) {
    uint3 gid = thread_position_in_grid();
    uint c = gid.x;
    uint h = gid.y;
    if (c >= p.num_chunks || h >= p.num_heads) return;

    uint t0 = c * p.chunk_size;
    uint len = (p.num_tokens - t0 < p.chunk_size) ? (p.num_tokens - t0) : p.chunk_size;
    float a_val = -expf(ALog[h]);
    float bias = DtBias[h];
    float running = 0.0f;

    for (uint i = 0u; i < len; ++i) {
        uint t = t0 + i;
        float dt_raw = bf16_to_f32(ProjIn[static_cast<ulong>(t) * p.in_stride + p.dt_off + h]);
        float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + bias), p.dt_min, p.dt_max);
        running += a_val * dt;
        ulong idx = static_cast<ulong>(t) * p.num_heads + h;
        DtOut[idx] = dt;
        AcsOut[idx] = running;
    }
}

TENSA_KERNEL mamba2_ssd_chunk_dstate_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Xbc,
    const float* DtIn,
    const float* AcsIn,
    float* ChunkStates,
    Mamba2SsmParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint c = tgid.x;
    uint h = tgid.y;
    uint p0 = tgid.z * 4u;
    if (c >= p.num_chunks || h >= p.num_heads || p0 >= p.d_head) return;

    uint p_cnt = (p.d_head - p0 < 4u) ? (p.d_head - p0) : 4u;
    uint t0 = c * p.chunk_size;
    uint len = (p.num_tokens - t0 < p.chunk_size) ? (p.num_tokens - t0) : p.chunk_size;
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    uint b_off = d_inner + g * p.n_state;
    float a_end = AcsIn[static_cast<ulong>(t0 + len - 1u) * p.num_heads + h];

    // Vectorized 4-p_idx register-shared B-load fast path: reads B once for all 4 d_head rows
    // (4x less HBM traffic on Stage 2) with 128-bit float4 stores when n_state is multiple of 4.
    if ((p.n_state & 3u) == 0u && p.n_state <= 128u && (b_off & 3u) == 0u) {
        const uint n4 = p.n_state >> 2;
        if (lane < n4) {
            const uint n0 = lane << 2;
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 s2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 s3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint j = 0u; j < len; ++j) {
                const uint t = t0 + j;
                const ulong th = static_cast<ulong>(t) * p.num_heads + h;
                const float decay_dt = expf(a_end - AcsIn[th]) * DtIn[th];
                const bf16_t* xbc_t = Xbc + static_cast<ulong>(t) * p.conv_dim;
                const float4 bv = bf16x4_to_f32x4(xbc_t + b_off + n0);
                const uint xb = h * p.d_head + p0;
                const float c0 = decay_dt * bf16_to_f32(xbc_t[xb]);
                s0.x = fmaf(c0, bv.x, s0.x); s0.y = fmaf(c0, bv.y, s0.y);
                s0.z = fmaf(c0, bv.z, s0.z); s0.w = fmaf(c0, bv.w, s0.w);
                if (p_cnt > 1u) {
                    const float c1 = decay_dt * bf16_to_f32(xbc_t[xb + 1u]);
                    s1.x = fmaf(c1, bv.x, s1.x); s1.y = fmaf(c1, bv.y, s1.y);
                    s1.z = fmaf(c1, bv.z, s1.z); s1.w = fmaf(c1, bv.w, s1.w);
                }
                if (p_cnt > 2u) {
                    const float c2 = decay_dt * bf16_to_f32(xbc_t[xb + 2u]);
                    s2.x = fmaf(c2, bv.x, s2.x); s2.y = fmaf(c2, bv.y, s2.y);
                    s2.z = fmaf(c2, bv.z, s2.z); s2.w = fmaf(c2, bv.w, s2.w);
                }
                if (p_cnt > 3u) {
                    const float c3 = decay_dt * bf16_to_f32(xbc_t[xb + 3u]);
                    s3.x = fmaf(c3, bv.x, s3.x); s3.y = fmaf(c3, bv.y, s3.y);
                    s3.z = fmaf(c3, bv.z, s3.z); s3.w = fmaf(c3, bv.w, s3.w);
                }
            }
            float* dst0 = ChunkStates
                + ((static_cast<ulong>(c) * p.num_heads + h) * p.d_head + p0) * p.n_state;
            reinterpret_cast<float4*>(dst0)[lane] = s0;
            if (p_cnt > 1u) reinterpret_cast<float4*>(dst0 + p.n_state)[lane] = s1;
            if (p_cnt > 2u) reinterpret_cast<float4*>(dst0 + 2ull * p.n_state)[lane] = s2;
            if (p_cnt > 3u) reinterpret_cast<float4*>(dst0 + 3ull * p.n_state)[lane] = s3;
        }
        return;
    }

    for (uint dp = 0u; dp < p_cnt; ++dp) {
        uint p_idx = p0 + dp;
        float* dst = ChunkStates
            + ((static_cast<ulong>(c) * p.num_heads + h) * p.d_head + p_idx) * p.n_state;
        for (uint n = lane; n < p.n_state; n += 32u) {
            float s = 0.0f;
            for (uint j = 0u; j < len; ++j) {
                uint t = t0 + j;
                ulong th = static_cast<ulong>(t) * p.num_heads + h;
                float coeff = expf(a_end - AcsIn[th]) * DtIn[th]
                    * bf16_to_f32(Xbc[static_cast<ulong>(t) * p.conv_dim + h * p.d_head + p_idx]);
                s = fmaf(coeff, bf16_to_f32(Xbc[static_cast<ulong>(t) * p.conv_dim + b_off + n]), s);
            }
            dst[n] = s;
        }
    }
}

TENSA_KERNEL mamba2_ssd_inter_chunk_scan_f32(
    TENSA_GRID_PARAM,
    const float* AcsIn,
    float* ChunkStates,
    float* SsmState,
    Mamba2SsmParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint p_idx = tgid.y;
    if (h >= p.num_heads || p_idx >= p.d_head) return;

    ulong state_stride = static_cast<ulong>(p.num_heads) * p.d_head * p.n_state;
    ulong hp_off = (static_cast<ulong>(h) * p.d_head + p_idx) * p.n_state;
    float* final_st = SsmState + hp_off;

    for (uint n = lane; n < p.n_state; n += 32u) {
        float running = final_st[n];
        for (uint c = 0u; c < p.num_chunks; ++c) {
            uint end_t = (c + 1u) * p.chunk_size;
            uint t_last = ((end_t < p.num_tokens) ? end_t : p.num_tokens) - 1u;
            float decay = expf(AcsIn[static_cast<ulong>(t_last) * p.num_heads + h]);
            ulong c_idx = static_cast<ulong>(c) * state_stride + hp_off + n;
            float d_s = ChunkStates[c_idx];
            ChunkStates[c_idx] = running;
            running = fmaf(running, decay, d_s);
        }
        final_st[n] = running;
    }
}

TENSA_KERNEL mamba2_ssd_chunk_output_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Xbc,
    const float* DtIn,
    const float* AcsIn,
    const float* ChunkStates,
    const float* DSkip,
    float* YOut,
    Mamba2SsmParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint tid = threadIdx.x;

    uint c = tgid.x;
    uint h = tgid.y;
    uint i0 = tgid.z * 4u;
    if (c >= p.num_chunks || h >= p.num_heads) return;
    uint t0 = c * p.chunk_size;
    if (t0 >= p.num_tokens) return;
    uint chunk_len = (p.num_tokens - t0 < p.chunk_size) ? (p.num_tokens - t0) : p.chunk_size;
    if (i0 >= chunk_len) return;
    uint bi = (chunk_len - i0 < 4u) ? (chunk_len - i0) : 4u;

    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    uint b_off = d_inner + g * p.n_state;
    uint c_off = d_inner + (p.n_groups + g) * p.n_state;

    __shared__ float c_sh[4][256];
    __shared__ float m_sh[4][128];
    __shared__ float diag_red[4][4][128];

    float d_val = DSkip[h];
    const float* pre_head = ChunkStates
        + (static_cast<ulong>(c) * p.num_heads + h) * static_cast<ulong>(p.d_head) * p.n_state;

    // High-bandwidth coalesced fast path (d_head <= 128 multiple of 32, n_state <= 256 multiple
    // of 4, chunk_size <= 128): computes all `bi <= 4` tokens simultaneously, reading `B[t0+j]`,
    // `X[t0+j]` (100% coalesced across `d_head`!), and `ChunkStates` (`float4`) only ONCE per
    // 4-token block instead of 64x uncoalesced strided reads.
    if (p.d_head <= 128u && (p.d_head & 31u) == 0u && p.n_state <= 256u && (p.n_state & 3u) == 0u
        && p.chunk_size <= 128u && (b_off & 3u) == 0u && (c_off & 3u) == 0u
        && ((reinterpret_cast<size_t>(Xbc) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(pre_head) & 15u) == 0u)) {
        const uint n4 = p.n_state >> 2;
        float acs_b[4];
        float out_decay_b[4];
        for (uint b = 0u; b < bi; ++b) {
            const uint t_i = t0 + i0 + b;
            acs_b[b] = AcsIn[static_cast<ulong>(t_i) * p.num_heads + h];
            out_decay_b[b] = expf(acs_b[b]);
            const bf16_t* c_row = Xbc + static_cast<ulong>(t_i) * p.conv_dim + c_off;
            for (uint q = tid; q < n4; q += 128u) {
                const float4 cv = bf16x4_to_f32x4(c_row + (q << 2));
                const uint n0 = q << 2;
                c_sh[b][n0] = cv.x;
                c_sh[b][n0 + 1u] = cv.y;
                c_sh[b][n0 + 2u] = cv.z;
                c_sh[b][n0 + 3u] = cv.w;
            }
        }
        __syncthreads();

        // Stage A: compute all `bi` rows of `m_sh[b][j]` in ONE pass over `B[t0 + j]`.
        const uint i_last = i0 + bi - 1u;
        for (uint j = sgitg; j <= i_last; j += 4u) {
            const uint t_j = t0 + j;
            const bf16_t* b_row = Xbc + static_cast<ulong>(t_j) * p.conv_dim + b_off;
            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
            for (uint q = lane; q < n4; q += 32u) {
                const float4 bv = bf16x4_to_f32x4(b_row + (q << 2));
                const uint n0 = q << 2;
                const float4 c0 = *reinterpret_cast<const float4*>(&c_sh[0][n0]);
                dot0 += tensa_dot4(c0, bv);
                if (bi > 1u) {
                    const float4 c1 = *reinterpret_cast<const float4*>(&c_sh[1][n0]);
                    dot1 += tensa_dot4(c1, bv);
                }
                if (bi > 2u) {
                    const float4 c2 = *reinterpret_cast<const float4*>(&c_sh[2][n0]);
                    dot2 += tensa_dot4(c2, bv);
                }
                if (bi > 3u) {
                    const float4 c3 = *reinterpret_cast<const float4*>(&c_sh[3][n0]);
                    dot3 += tensa_dot4(c3, bv);
                }
            }
            const float s0 = simd_sum(dot0);
            const float s1 = (bi > 1u) ? simd_sum(dot1) : 0.0f;
            const float s2 = (bi > 2u) ? simd_sum(dot2) : 0.0f;
            const float s3 = (bi > 3u) ? simd_sum(dot3) : 0.0f;
            if (lane == 0u) {
                const ulong th_j = static_cast<ulong>(t_j) * p.num_heads + h;
                const float acs_j = AcsIn[th_j];
                const float dt_j = DtIn[th_j];
                m_sh[0][j] = (j <= i0) ? (s0 * expf(acs_b[0] - acs_j) * dt_j) : 0.0f;
                if (bi > 1u) m_sh[1][j] = (j <= i0 + 1u) ? (s1 * expf(acs_b[1] - acs_j) * dt_j) : 0.0f;
                if (bi > 2u) m_sh[2][j] = (j <= i0 + 2u) ? (s2 * expf(acs_b[2] - acs_j) * dt_j) : 0.0f;
                if (bi > 3u) m_sh[3][j] = (j <= i0 + 3u) ? (s3 * expf(acs_b[3] - acs_j) * dt_j) : 0.0f;
            }
        }
        __syncthreads();

        // Stage B: 100% coalesced `y_diag` across `d_head` (each warp splits `j`, 32 lanes read
        // contiguous `X[t0 + j, h*d_head + 0..d_head]` cache lines once for all `bi` tokens!).
        const uint p_iters = p.d_head >> 5;  // 1..4
        float diag_acc[4][4];
#pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
#pragma unroll
            for (uint ip = 0u; ip < 4u; ++ip) diag_acc[b][ip] = 0.0f;
        }
        const uint x_head_off = h * p.d_head;
        for (uint j = sgitg; j <= i_last; j += 4u) {
            const bf16_t* x_row = Xbc + static_cast<ulong>(t0 + j) * p.conv_dim + x_head_off;
            const float m0 = m_sh[0][j];
            const float m1 = (bi > 1u) ? m_sh[1][j] : 0.0f;
            const float m2 = (bi > 2u) ? m_sh[2][j] : 0.0f;
            const float m3 = (bi > 3u) ? m_sh[3][j] : 0.0f;
            for (uint ip = 0u; ip < p_iters; ++ip) {
                const float xv = bf16_to_f32(__ldg(x_row + (ip << 5) + lane));
                diag_acc[0][ip] = fmaf(m0, xv, diag_acc[0][ip]);
                if (bi > 1u) diag_acc[1][ip] = fmaf(m1, xv, diag_acc[1][ip]);
                if (bi > 2u) diag_acc[2][ip] = fmaf(m2, xv, diag_acc[2][ip]);
                if (bi > 3u) diag_acc[3][ip] = fmaf(m3, xv, diag_acc[3][ip]);
            }
        }
        for (uint b = 0u; b < bi; ++b) {
            for (uint ip = 0u; ip < p_iters; ++ip) {
                diag_red[sgitg][b][(ip << 5) + lane] = diag_acc[b][ip];
            }
        }
        __syncthreads();

        // Stage C: 128-bit `float4` `ChunkStates @ C` once for all `bi` tokens + final write.
        for (uint p_idx = sgitg; p_idx < p.d_head; p_idx += 4u) {
            const float4* pre4 = reinterpret_cast<const float4*>(
                pre_head + static_cast<ulong>(p_idx) * p.n_state
            );
            float off0 = 0.0f, off1 = 0.0f, off2 = 0.0f, off3 = 0.0f;
            for (uint q = lane; q < n4; q += 32u) {
                const float4 pv = __ldg(pre4 + q);
                const uint n0 = q << 2;
                off0 += tensa_dot4(*reinterpret_cast<const float4*>(&c_sh[0][n0]), pv);
                if (bi > 1u) off1 += tensa_dot4(*reinterpret_cast<const float4*>(&c_sh[1][n0]), pv);
                if (bi > 2u) off2 += tensa_dot4(*reinterpret_cast<const float4*>(&c_sh[2][n0]), pv);
                if (bi > 3u) off3 += tensa_dot4(*reinterpret_cast<const float4*>(&c_sh[3][n0]), pv);
            }
            const float os0 = simd_sum(off0) * out_decay_b[0];
            const float os1 = (bi > 1u) ? (simd_sum(off1) * out_decay_b[1]) : 0.0f;
            const float os2 = (bi > 2u) ? (simd_sum(off2) * out_decay_b[2]) : 0.0f;
            const float os3 = (bi > 3u) ? (simd_sum(off3) * out_decay_b[3]) : 0.0f;
            if (lane == 0u) {
                const uint x_ch = x_head_off + p_idx;
                const float d0 = (diag_red[0][0][p_idx] + diag_red[1][0][p_idx])
                               + (diag_red[2][0][p_idx] + diag_red[3][0][p_idx]);
                const float x0 = bf16_to_f32(__ldg(Xbc + static_cast<ulong>(t0 + i0) * p.conv_dim + x_ch));
                YOut[static_cast<ulong>(t0 + i0) * d_inner + x_ch] = fmaf(d_val, x0, d0 + os0);
                if (bi > 1u) {
                    const float d1 = (diag_red[0][1][p_idx] + diag_red[1][1][p_idx])
                                   + (diag_red[2][1][p_idx] + diag_red[3][1][p_idx]);
                    const float x1 = bf16_to_f32(__ldg(Xbc + static_cast<ulong>(t0 + i0 + 1u) * p.conv_dim + x_ch));
                    YOut[static_cast<ulong>(t0 + i0 + 1u) * d_inner + x_ch] = fmaf(d_val, x1, d1 + os1);
                }
                if (bi > 2u) {
                    const float d2 = (diag_red[0][2][p_idx] + diag_red[1][2][p_idx])
                                   + (diag_red[2][2][p_idx] + diag_red[3][2][p_idx]);
                    const float x2 = bf16_to_f32(__ldg(Xbc + static_cast<ulong>(t0 + i0 + 2u) * p.conv_dim + x_ch));
                    YOut[static_cast<ulong>(t0 + i0 + 2u) * d_inner + x_ch] = fmaf(d_val, x2, d2 + os2);
                }
                if (bi > 3u) {
                    const float d3 = (diag_red[0][3][p_idx] + diag_red[1][3][p_idx])
                                   + (diag_red[2][3][p_idx] + diag_red[3][3][p_idx]);
                    const float x3 = bf16_to_f32(__ldg(Xbc + static_cast<ulong>(t0 + i0 + 3u) * p.conv_dim + x_ch));
                    YOut[static_cast<ulong>(t0 + i0 + 3u) * d_inner + x_ch] = fmaf(d_val, x3, d3 + os3);
                }
            }
        }
        return;
    }

    float* c_shared = c_sh[0];
    float* m_shared = m_sh[0];

    for (uint b = 0u; b < bi; ++b) {
        uint i = i0 + b;
        uint t_i = t0 + i;
        const bf16_t* c_row = Xbc + static_cast<ulong>(t_i) * p.conv_dim + c_off;
        for (uint n = tid; n < p.n_state; n += 128u) {
            c_shared[n] = bf16_to_f32(c_row[n]);
        }
        __syncthreads();

        float acs_i = AcsIn[static_cast<ulong>(t_i) * p.num_heads + h];
        float out_decay = expf(acs_i);

        for (uint j = sgitg; j <= i; j += 4u) {
            uint t_j = t0 + j;
            const bf16_t* b_row = Xbc + static_cast<ulong>(t_j) * p.conv_dim + b_off;
            float dot_cb = 0.0f;
            for (uint n = lane; n < p.n_state; n += 32u) {
                dot_cb = fmaf(c_shared[n], bf16_to_f32(b_row[n]), dot_cb);
            }
            float sum_cb = simd_sum(dot_cb);
            if (lane == 0u) {
                ulong th_j = static_cast<ulong>(t_j) * p.num_heads + h;
                m_shared[j] = sum_cb * expf(acs_i - AcsIn[th_j]) * DtIn[th_j];
            }
        }
        __syncthreads();

        for (uint p_idx = sgitg; p_idx < p.d_head; p_idx += 4u) {
            float y_diag = 0.0f;
            uint x_ch = h * p.d_head + p_idx;
            for (uint j = lane; j <= i; j += 32u) {
                float x_jp = bf16_to_f32(Xbc[static_cast<ulong>(t0 + j) * p.conv_dim + x_ch]);
                y_diag = fmaf(m_shared[j], x_jp, y_diag);
            }
            float diag_sum = simd_sum(y_diag);

            const float* pre_hp = pre_head + static_cast<ulong>(p_idx) * p.n_state;
            float y_off = 0.0f;
            for (uint n = lane; n < p.n_state; n += 32u) {
                y_off = fmaf(c_shared[n], pre_hp[n], y_off);
            }
            float off_sum = simd_sum(y_off) * out_decay;

            if (lane == 0u) {
                float x_ip = bf16_to_f32(Xbc[static_cast<ulong>(t_i) * p.conv_dim + x_ch]);
                YOut[static_cast<ulong>(t_i) * d_inner + x_ch] = fmaf(d_val, x_ip, diag_sum + off_sum);
            }
        }
        __syncthreads();
    }
}

TENSA_KERNEL mamba2_grouped_rmsnorm_gated_bf16(
    TENSA_GRID_PARAM,
    const float* YIn,
    const bf16_t* ProjIn,
    const float* Weight,
    bf16_t* Out,
    Mamba2NormParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint g = tgid.x;
    uint t = tgid.y;
    if (g >= p.n_groups || t >= p.num_tokens) return;

    __shared__ float sg_sq[4];
    uint g_size = p.d_inner / p.n_groups;
    uint g0 = g * g_size;
    ulong y_base = static_cast<ulong>(t) * p.d_inner + g0;
    ulong z_base = static_cast<ulong>(t) * p.in_stride + g0;

    float sum_sq = 0.0f;
    for (uint i = tid; i < g_size; i += 128u) {
        float u = YIn[y_base + i] * mamba2_silu_f32(bf16_to_f32(ProjIn[z_base + i]));
        sum_sq = fmaf(u, u, sum_sq);
    }
    float w_sum = simd_sum(sum_sq);
    if (lane == 0u) sg_sq[sgitg] = w_sum;
    __syncthreads();
    float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
    float rstd = rsqrtf(tot_sq / static_cast<float>(g_size) + p.eps);

    for (uint i = tid; i < g_size; i += 128u) {
        float u = YIn[y_base + i] * mamba2_silu_f32(bf16_to_f32(ProjIn[z_base + i]));
        Out[y_base + i] = f32_to_bf16(u * rstd * Weight[g0 + i]);
    }
}

TENSA_KERNEL mamba2_copy_u32(
    TENSA_GRID_PARAM,
    const uint* Src,
    uint* Dst,
    uint count_u32
) {
    uint3 gid = thread_position_in_grid();
    uint i0 = gid.x << 2;
    for (uint i = i0; i < count_u32 && i < i0 + 4u; ++i) {
        Dst[i] = Src[i];
    }
}
