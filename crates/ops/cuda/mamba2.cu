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

// High-bandwidth shift-register causal Conv1d + SiLU for prefill (conv_k == 4, 16 tokens/thread):
// reads ConvW[ch, 0..3] ONCE per 16 tokens and each ProjIn[t, ch] ONCE instead of 4x (eliminates
// 4x HBM read amplification & 4x strided ConvW reads on 2K-4K prefills).
// Grid: (ceil(conv_dim / 64), ceil(num_tokens / 16), 1), Block: (64, 1, 1).
TENSA_KERNEL_BOUNDS(64, 4) mamba2_conv1d_silu_tiled_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* ProjIn,
    const bf16_t* PrevConvState,
    const bf16_t* ConvW,
    const bf16_t* ConvB,
    bf16_t* XbcOut,
    bf16_t* NewConvState,
    Mamba2ConvParams p
) {
    const uint ch = threadgroup_position_in_grid().x * 64u + threadIdx.x;
    const uint t0 = threadgroup_position_in_grid().y * 16u;
    if (ch >= p.conv_dim || t0 >= p.num_tokens) return;

    const bf16_t* cw = ConvW + static_cast<ulong>(ch) * 4ull;
    const float w0 = bf16_to_f32(__ldg(cw));
    const float w1 = bf16_to_f32(__ldg(cw + 1));
    const float w2 = bf16_to_f32(__ldg(cw + 2));
    const float w3 = bf16_to_f32(__ldg(cw + 3));
    const float bias = (p.has_bias != 0u) ? bf16_to_f32(__ldg(ConvB + ch)) : 0.0f;

    auto read_in = [&](int idx) -> bf16_t {
        if (idx < 0) {
            return __ldg(PrevConvState + static_cast<ulong>(idx + 3) * p.conv_dim + ch);
        }
        return __ldg(ProjIn + static_cast<ulong>(idx) * p.in_stride + p.conv_off + ch);
    };

    bf16_t b0 = read_in(static_cast<int>(t0) - 3);
    bf16_t b1 = read_in(static_cast<int>(t0) - 2);
    bf16_t b2 = read_in(static_cast<int>(t0) - 1);
    float v0 = bf16_to_f32(b0);
    float v1 = bf16_to_f32(b1);
    float v2 = bf16_to_f32(b2);

    const uint t_end = ((t0 + 16u) < p.num_tokens) ? (t0 + 16u) : p.num_tokens;
    for (uint t = t0; t < t_end; ++t) {
        const bf16_t b3 = __ldg(ProjIn + static_cast<ulong>(t) * p.in_stride + p.conv_off + ch);
        const float v3 = bf16_to_f32(b3);
        const float acc = fmaf(v3, w3, fmaf(v2, w2, fmaf(v1, w1, fmaf(v0, w0, bias))));
        XbcOut[static_cast<ulong>(t) * p.conv_dim + ch] = f32_to_bf16(mamba2_silu_f32(acc));
        b0 = b1; b1 = b2; b2 = b3;
        v0 = v1; v1 = v2; v2 = v3;
    }

    if (t_end == p.num_tokens) {
        NewConvState[ch] = b0;
        NewConvState[static_cast<ulong>(p.conv_dim) + ch] = b1;
        NewConvState[static_cast<ulong>(p.conv_dim) * 2ull + ch] = b2;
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
    if (p.n_state == 128u) {
        // 128-bit coalesced float4 state load/store + 64-bit uint2 BF16 B/C load (1 pass/warp).
        const uint2 bv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + b_base) + lane);
        const uint2 cv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + c_base) + lane);
        const float4 b4 = make_float4(
            bf16_to_f32(bv2.x & 0xFFFFu), bf16_to_f32(bv2.x >> 16),
            bf16_to_f32(bv2.y & 0xFFFFu), bf16_to_f32(bv2.y >> 16)
        );
        const float4 c4 = make_float4(
            bf16_to_f32(cv2.x & 0xFFFFu), bf16_to_f32(cv2.x >> 16),
            bf16_to_f32(cv2.y & 0xFFFFu), bf16_to_f32(cv2.y >> 16)
        );
        float4* st4 = reinterpret_cast<float4*>(st0);
        auto step_row = [&](uint row_idx, float dtx, float& acc) {
            float4 s = st4[row_idx * 32u + lane];
            s.x = fmaf(s.x, da, dtx * b4.x);
            s.y = fmaf(s.y, da, dtx * b4.y);
            s.z = fmaf(s.z, da, dtx * b4.z);
            s.w = fmaf(s.w, da, dtx * b4.w);
            st4[row_idx * 32u + lane] = s;
            acc = fmaf(s.x, c4.x, fmaf(s.y, c4.y, fmaf(s.z, c4.z, fmaf(s.w, c4.w, acc))));
        };
        step_row(0u, dtx0, acc0);
        if (p_cnt > 1u) step_row(1u, dtx1, acc1);
        if (p_cnt > 2u) step_row(2u, dtx2, acc2);
        if (p_cnt > 3u) step_row(3u, dtx3, acc3);
    } else {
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
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint c = tgid.x;
    uint h = tgid.y;
    if (c >= p.num_chunks || h >= p.num_heads) return;

    uint t0 = c * p.chunk_size;
    uint len = (p.num_tokens - t0 < p.chunk_size) ? (p.num_tokens - t0) : p.chunk_size;
    float a_val = -expf(ALog[h]);
    float bias = DtBias[h];

    // Warp-parallel 32-lane prefix sum over up to 128 tokens (4 contiguous tokens/lane).
    float dt_loc[4];
    float acs_loc[4];
    float lane_sum = 0.0f;
    uint i_base = lane << 2;
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint i = i_base + k;
        if (i < len) {
            uint t = t0 + i;
            float dt_raw = bf16_to_f32(__ldg(ProjIn + static_cast<ulong>(t) * p.in_stride + p.dt_off + h));
            float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + bias), p.dt_min, p.dt_max);
            lane_sum += a_val * dt;
            dt_loc[k] = dt;
            acs_loc[k] = lane_sum;
        }
    }
    float scan = lane_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= static_cast<uint>(off)) scan += prev;
    }
    float lane_excl = scan - lane_sum;
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint i = i_base + k;
        if (i < len) {
            ulong idx = static_cast<ulong>(t0 + i) * p.num_heads + h;
            DtOut[idx] = dt_loc[k];
            AcsOut[idx] = lane_excl + acs_loc[k];
        }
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
            constexpr float LOG2E = 1.4426950408889634f;
            for (uint j = 0u; j < len; ++j) {
                const uint t = t0 + j;
                const ulong th = static_cast<ulong>(t) * p.num_heads + h;
                const float decay_dt = tensa_exp2f((a_end - __ldg(AcsIn + th)) * LOG2E) * __ldg(DtIn + th);
                const bf16_t* xbc_t = Xbc + static_cast<ulong>(t) * p.conv_dim;
                const float4 bv = bf16x4_to_f32x4(xbc_t + b_off + n0);
                const uint xb = h * p.d_head + p0;
                const float c0 = decay_dt * bf16_to_f32(__ldg(xbc_t + xb));
                s0.x = fmaf(c0, bv.x, s0.x); s0.y = fmaf(c0, bv.y, s0.y);
                s0.z = fmaf(c0, bv.z, s0.z); s0.w = fmaf(c0, bv.w, s0.w);
                if (p_cnt > 1u) {
                    const float c1 = decay_dt * bf16_to_f32(__ldg(xbc_t + xb + 1u));
                    s1.x = fmaf(c1, bv.x, s1.x); s1.y = fmaf(c1, bv.y, s1.y);
                    s1.z = fmaf(c1, bv.z, s1.z); s1.w = fmaf(c1, bv.w, s1.w);
                }
                if (p_cnt > 2u) {
                    const float c2 = decay_dt * bf16_to_f32(__ldg(xbc_t + xb + 2u));
                    s2.x = fmaf(c2, bv.x, s2.x); s2.y = fmaf(c2, bv.y, s2.y);
                    s2.z = fmaf(c2, bv.z, s2.z); s2.w = fmaf(c2, bv.w, s2.w);
                }
                if (p_cnt > 3u) {
                    const float c3 = decay_dt * bf16_to_f32(__ldg(xbc_t + xb + 3u));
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

    // Single-pass float4-vectorized scan (`n_state <= 128 && % 4 == 0`, 16B aligned):
    // 1x 512B coalesced burst per chunk + 1x exp2f/chunk (vs 4x strided scalar passes).
    if ((p.n_state & 3u) == 0u && p.n_state <= 128u
        && ((reinterpret_cast<size_t>(ChunkStates) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(SsmState) & 15u) == 0u)) {
        const uint n4 = p.n_state >> 2;
        if (lane < n4) {
            constexpr float LOG2E = 1.4426950408889634f;
            float4* st4 = reinterpret_cast<float4*>(final_st);
            float4* cs4 = reinterpret_cast<float4*>(ChunkStates);
            const ulong stride4 = state_stride >> 2;
            const ulong off4 = hp_off >> 2;
            float4 run = st4[lane];
            for (uint c = 0u; c < p.num_chunks; ++c) {
                const uint end_t = (c + 1u) * p.chunk_size;
                const uint t_last = ((end_t < p.num_tokens) ? end_t : p.num_tokens) - 1u;
                const float decay = tensa_exp2f(
                    __ldg(AcsIn + static_cast<ulong>(t_last) * p.num_heads + h) * LOG2E
                );
                const ulong c_idx = static_cast<ulong>(c) * stride4 + off4 + lane;
                const float4 d_s = cs4[c_idx];
                cs4[c_idx] = run;
                run.x = fmaf(run.x, decay, d_s.x);
                run.y = fmaf(run.y, decay, d_s.y);
                run.z = fmaf(run.z, decay, d_s.z);
                run.w = fmaf(run.w, decay, d_s.w);
            }
            st4[lane] = run;
        }
        return;
    }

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
        constexpr float LOG2E = 1.4426950408889634f;
        const uint n4 = p.n_state >> 2;
        float acs_b[4];
        float out_decay_b[4];
        for (uint b = 0u; b < bi; ++b) {
            const uint t_i = t0 + i0 + b;
            acs_b[b] = __ldg(AcsIn + static_cast<ulong>(t_i) * p.num_heads + h);
            out_decay_b[b] = tensa_exp2f(acs_b[b] * LOG2E);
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
                const float acs_j = __ldg(AcsIn + th_j);
                const float dt_j = __ldg(DtIn + th_j);
                m_sh[0][j] = (j <= i0) ? (s0 * tensa_exp2f((acs_b[0] - acs_j) * LOG2E) * dt_j) : 0.0f;
                if (bi > 1u) m_sh[1][j] = (j <= i0 + 1u) ? (s1 * tensa_exp2f((acs_b[1] - acs_j) * LOG2E) * dt_j) : 0.0f;
                if (bi > 2u) m_sh[2][j] = (j <= i0 + 2u) ? (s2 * tensa_exp2f((acs_b[2] - acs_j) * LOG2E) * dt_j) : 0.0f;
                if (bi > 3u) m_sh[3][j] = (j <= i0 + 3u) ? (s3 * tensa_exp2f((acs_b[3] - acs_j) * LOG2E) * dt_j) : 0.0f;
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
    if (g_size <= 2048u) {
        // Single-pass register-cached gated RMSNorm: halves GDDR7 reads & silu(z) compute.
        float u_reg[16];
        uint cnt = 0u;
        for (uint i = tid; i < g_size; i += 128u) {
            float u = __ldg(YIn + y_base + i) * mamba2_silu_f32(bf16_to_f32(__ldg(ProjIn + z_base + i)));
            u_reg[cnt++] = u;
            sum_sq = fmaf(u, u, sum_sq);
        }
        float w_sum = simd_sum(sum_sq);
        if (lane == 0u) sg_sq[sgitg] = w_sum;
        __syncthreads();
        float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
        float rstd = rsqrtf(tot_sq / static_cast<float>(g_size) + p.eps);
        uint c2 = 0u;
        for (uint i = tid; i < g_size; i += 128u) {
            Out[y_base + i] = f32_to_bf16(u_reg[c2++] * rstd * __ldg(Weight + g0 + i));
        }
        return;
    }
    for (uint i = tid; i < g_size; i += 128u) {
        float u = __ldg(YIn + y_base + i) * mamba2_silu_f32(bf16_to_f32(__ldg(ProjIn + z_base + i)));
        sum_sq = fmaf(u, u, sum_sq);
    }
    float w_sum = simd_sum(sum_sq);
    if (lane == 0u) sg_sq[sgitg] = w_sum;
    __syncthreads();
    float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
    float rstd = rsqrtf(tot_sq / static_cast<float>(g_size) + p.eps);

    for (uint i = tid; i < g_size; i += 128u) {
        float u = __ldg(YIn + y_base + i) * mamba2_silu_f32(bf16_to_f32(__ldg(ProjIn + z_base + i)));
        Out[y_base + i] = f32_to_bf16(u * rstd * __ldg(Weight + g0 + i));
    }
}

// Fused MambaRMSNormGated -> NVFP4 block-16 quantization using static `out_in_scale`
// (SM120a Blackwell). Eliminates `normed_bf16` HBM roundtrip and `nvfp4_quant_rows_bf16`
// before NVFP4 `MambaOut` projection (`g_size <= 2048` and `g_size % 16 == 0`).
#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
TENSA_KERNEL_BOUNDS(128, 4) mamba2_grouped_rmsnorm_gated_fp4(
    TENSA_GRID_PARAM,
    const float* YIn,
    const bf16_t* ProjIn,
    const float* Weight,
    uchar* OutPk,
    uchar* OutSf,
    float* OutRowScale,
    float out_in_scale,
    Mamba2NormParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint g = tgid.x;
    uint t = tgid.y;
    uint g_size = p.d_inner / p.n_groups;
    if (g >= p.n_groups || t >= p.num_tokens || g_size > 2048u || (g_size & 15u) != 0u) return;

    __shared__ float sg_sq[4];
    __shared__ float s_out[2048];
    uint g0 = g * g_size;
    ulong y_base = static_cast<ulong>(t) * p.d_inner + g0;
    ulong z_base = static_cast<ulong>(t) * p.in_stride + g0;

    float sum_sq = 0.0f;
    for (uint i = tid; i < g_size; i += 128u) {
        float u = __ldg(YIn + y_base + i) * mamba2_silu_f32(bf16_to_f32(__ldg(ProjIn + z_base + i)));
        s_out[i] = u;
        sum_sq = fmaf(u, u, sum_sq);
    }
    float w_sum = simd_sum(sum_sq);
    if (lane == 0u) sg_sq[sgitg] = w_sum;
    __syncthreads();
    float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
    float rstd = rsqrtf(tot_sq / static_cast<float>(g_size) + p.eps);

    for (uint i = tid; i < g_size; i += 128u) {
        s_out[i] = s_out[i] * rstd * __ldg(Weight + g0 + i);
    }
    __syncthreads();

    const float eff_sc = (out_in_scale > 0.0f) ? out_in_scale : 1.0f;
    const float inv_in_sc = 1.0f / eff_sc;
    if (g == 0u && tid == 0u) {
        OutRowScale[t] = eff_sc;
    }
    const uint num_blks = g_size >> 4;
    if (tid < num_blks) {
        uint pk0, pk1;
        uchar sf;
        tensa_quant_f32x16_to_nvfp4(s_out + tid * 16u, inv_in_sc, pk0, pk1, sf);
        const ulong pk_off = static_cast<ulong>(t) * (p.d_inner >> 1) + (g0 >> 1) + static_cast<ulong>(tid) * 8u;
        const ulong sf_off = static_cast<ulong>(t) * (p.d_inner >> 4) + (g0 >> 4) + tid;
        *reinterpret_cast<uint2*>(OutPk + pk_off) = make_uint2(pk0, pk1);
        OutSf[sf_off] = sf;
    }
}
#endif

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

// ============================================================================
// 4. SM80+ Hardware BF16 Tensor Core Chunked SSD Prefill (`d_head == 64`,
//    `n_state == 128`, `chunk_size <= 128`) — 10x+ faster long-context TTFT!
// ============================================================================

// Stage 3b TC: ChunkStates[c, h, 64, 128] = (X * decay * dt)^T @ B via mma.sync.m16n8k16.
// Grid: (num_chunks, num_heads, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 2) mamba2_ssd_chunk_dstate_tc_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Xbc,
    const float* DtIn,
    const float* AcsIn,
    float* ChunkStates,
    Mamba2SsmParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint c = tgid.x;
    uint h = tgid.y;
    if (c >= p.num_chunks || h >= p.num_heads || p.d_head != 64u || p.n_state != 128u) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BK = 32u;
    constexpr uint K_PAD = 40u;
    constexpr float LOG2E = 1.4426950408889634f;
    __shared__ __align__(16) ushort sA[64u * K_PAD];
    __shared__ __align__(16) ushort sB[128u * K_PAD];
    __shared__ float sDecayDt[BK];

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_col_off = (mat >> 1) << 3;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_col_off = (mat & 1u) << 3;

    const uint t0 = c * p.chunk_size;
    const uint len = (p.num_tokens - t0 < p.chunk_size) ? (p.num_tokens - t0) : p.chunk_size;
    const uint d_inner = p.num_heads * 64u;
    const uint g = h / (p.num_heads / p.n_groups);
    const uint x_off = h * 64u;
    const uint b_off = d_inner + g * 128u;
    const float a_end = __ldg(AcsIn + static_cast<ulong>(t0 + len - 1u) * p.num_heads + h);

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < len; k0 += BK) {
        if (tid < BK) {
            const uint j = k0 + tid;
            if (j < len) {
                const ulong th = static_cast<ulong>(t0 + j) * p.num_heads + h;
                sDecayDt[tid] = tensa_exp2f((a_end - __ldg(AcsIn + th)) * LOG2E) * __ldg(DtIn + th);
            } else {
                sDecayDt[tid] = 0.0f;
            }
        }
        __syncthreads();

        // Cooperative coalesced load of X[t0+k0..+32, 0..64] * decay_dt -> sA[64, 36]
        for (uint e = tid; e < 64u * BK; e += 128u) {
            const uint j_loc = e >> 6;
            const uint p_idx = e & 63u;
            const uint j = k0 + j_loc;
            ushort val = 0u;
            if (j < len) {
                const float xv = bf16_to_f32(__ldg(
                    Xbc + static_cast<ulong>(t0 + j) * p.conv_dim + x_off + p_idx
                ));
                val = f32_to_bf16(xv * sDecayDt[j_loc]);
            }
            sA[p_idx * K_PAD + j_loc] = val;
        }

        // Cooperative coalesced load of B[t0+k0..+32, 0..128] -> sB[128, 36] (native BF16!)
        for (uint e = tid; e < 128u * BK; e += 128u) {
            const uint j_loc = e >> 7;
            const uint n_idx = e & 127u;
            const uint j = k0 + j_loc;
            ushort val = 0u;
            if (j < len) {
                val = __ldg(Xbc + static_cast<ulong>(t0 + j) * p.conv_dim + b_off + n_idx);
            }
            sB[n_idx * K_PAD + j_loc] = val;
        }
        __syncthreads();

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a_frag[2][4];
            tensa_ldmatrix_x4(a_frag[0], sA + (wm * 32u + a_row_off) * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(a_frag[1], sA + (wm * 32u + 16u + a_row_off) * K_PAD + k_sub + a_col_off);
#pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                uint bp[4];
                tensa_ldmatrix_x4(bp, sB + (wn * 64u + static_cast<uint>(ng) * 16u + b_row_off) * K_PAD + k_sub + b_col_off);
                const uint bf0[2] = {bp[0], bp[1]};
                const uint bf1[2] = {bp[2], bp[3]};
                tensa_mma_m16n8k16_bf16(acc[0][ng * 2],     a_frag[0], bf0, acc[0][ng * 2]);
                tensa_mma_m16n8k16_bf16(acc[1][ng * 2],     a_frag[1], bf0, acc[1][ng * 2]);
                tensa_mma_m16n8k16_bf16(acc[0][ng * 2 + 1], a_frag[0], bf1, acc[0][ng * 2 + 1]);
                tensa_mma_m16n8k16_bf16(acc[1][ng * 2 + 1], a_frag[1], bf1, acc[1][ng * 2 + 1]);
            }
        }
        __syncthreads();
    }

    float* dst_head = ChunkStates
        + (static_cast<ulong>(c) * p.num_heads + h) * (64ul * 128ul);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r0 = wm * 32u + static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const uint col0 = wn * 64u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            dst_head[static_cast<ulong>(r0) * 128ul + col0]      = acc[mi][ni][0];
            dst_head[static_cast<ulong>(r0) * 128ul + col0 + 1u] = acc[mi][ni][1];
            dst_head[static_cast<ulong>(r1) * 128ul + col0]      = acc[mi][ni][2];
            dst_head[static_cast<ulong>(r1) * 128ul + col0 + 1u] = acc[mi][ni][3];
        }
    }
#endif
}

// Stage 3d TC: Fused 3-GEMM on-chip SMEM Tensor Core Chunked SSD output:
//   Step 1: M[64, 128] = causal(C[64, 128] @ B[128, 128]^T) * exp(acs_i - acs_j) * dt_j
//   Step 2: Y_diag[64, 64] = M[64, 128] @ X[128, 64]
//   Step 3: Y_off[64, 64]  = (C[64, 128] @ ChunkStates[64, 128]^T) * exp(acs_i) + D * X
// Grid: (num_chunks, num_heads, ceil(min(num_tokens, chunk_size) / 64)), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 1) mamba2_ssd_chunk_output_tc_f32(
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
    const uint c = tgid.x;
    const uint h = tgid.y;
    const uint i0 = tgid.z * 64u;
    if (c >= p.num_chunks || h >= p.num_heads || p.d_head != 64u || p.n_state != 128u
        || p.chunk_size > 128u) return;
    const uint t0 = c * p.chunk_size;
    if (t0 >= p.num_tokens) return;
    const uint chunk_len = (p.num_tokens - t0 < p.chunk_size) ? (p.num_tokens - t0) : p.chunk_size;
    if (i0 >= chunk_len) return;
    const uint bi = (chunk_len - i0 < 64u) ? (chunk_len - i0) : 64u;
    const uint j_limit = i0 + bi;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BK = 32u;
    constexpr uint K_PAD = 40u;
    constexpr uint FULL_PAD = 136u;
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ __align__(16) ushort sC[64u * FULL_PAD];
    __shared__ __align__(16) ushort sM[64u * FULL_PAD];
    __shared__ __align__(16) ushort sTile[128u * K_PAD];
    __shared__ float sAcs[128u];
    __shared__ float sDt[128u];

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_col_off = (mat >> 1) << 3;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_col_off = (mat & 1u) << 3;

    const uint d_inner = p.num_heads * 64u;
    const uint g = h / (p.num_heads / p.n_groups);
    const uint x_off = h * 64u;
    const uint b_off = d_inner + g * 128u;
    const uint c_off = d_inner + (p.n_groups + g) * 128u;
    const float d_val = __ldg(DSkip + h);

    // Load per-token Acs & Dt for this chunk into SMEM
    if (tid < 128u) {
        if (tid < chunk_len) {
            const ulong th = static_cast<ulong>(t0 + tid) * p.num_heads + h;
            sAcs[tid] = __ldg(AcsIn + th);
            sDt[tid] = __ldg(DtIn + th);
        } else {
            sAcs[tid] = 0.0f;
            sDt[tid] = 0.0f;
        }
    }

    // Load C[t0+i0..+bi, 0..128] once into sC[64, 132] (reused in Step 1 and Step 3!)
    for (uint e = tid; e < 64u * 128u; e += 128u) {
        const uint r = e >> 7;
        const uint k = e & 127u;
        sC[r * FULL_PAD + k] = (r < bi)
            ? __ldg(Xbc + static_cast<ulong>(t0 + i0 + r) * p.conv_dim + c_off + k)
            : 0u;
    }
    __syncthreads();

    // ---- Step 1: M[64, 128] = causal(C @ B^T) * exp(acs_i - acs_j) * dt_j ----
    float cb[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            cb[mi][ni][0] = 0.0f;
            cb[mi][ni][1] = 0.0f;
            cb[mi][ni][2] = 0.0f;
            cb[mi][ni][3] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < 128u; k0 += BK) {
        for (uint e = tid; e < 128u * BK; e += 128u) {
            const uint j = e >> 5;
            const uint dk = e & 31u;
            sTile[j * K_PAD + dk] = (j < j_limit)
                ? __ldg(Xbc + static_cast<ulong>(t0 + j) * p.conv_dim + b_off + k0 + dk)
                : 0u;
        }
        __syncthreads();

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a_frag[2][4];
            tensa_ldmatrix_x4(a_frag[0], sC + (wm * 32u + a_row_off) * FULL_PAD + k0 + k_sub + a_col_off);
            tensa_ldmatrix_x4(a_frag[1], sC + (wm * 32u + 16u + a_row_off) * FULL_PAD + k0 + k_sub + a_col_off);
#pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                uint bp[4];
                tensa_ldmatrix_x4(bp, sTile + (wn * 64u + static_cast<uint>(ng) * 16u + b_row_off) * K_PAD + k_sub + b_col_off);
                const uint bf0[2] = {bp[0], bp[1]};
                const uint bf1[2] = {bp[2], bp[3]};
                tensa_mma_m16n8k16_bf16(cb[0][ng * 2],     a_frag[0], bf0, cb[0][ng * 2]);
                tensa_mma_m16n8k16_bf16(cb[1][ng * 2],     a_frag[1], bf0, cb[1][ng * 2]);
                tensa_mma_m16n8k16_bf16(cb[0][ng * 2 + 1], a_frag[0], bf1, cb[0][ng * 2 + 1]);
                tensa_mma_m16n8k16_bf16(cb[1][ng * 2 + 1], a_frag[1], bf1, cb[1][ng * 2 + 1]);
            }
        }
        __syncthreads();
    }

    // Apply causal decay mask & write sM[64, 136] BF16
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r0 = wm * 32u + static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
        const uint abs_r0 = i0 + r0;
        const uint abs_r1 = i0 + r1;
        const float acs_r0 = (r0 < bi) ? sAcs[abs_r0] : 0.0f;
        const float acs_r1 = (r1 < bi) ? sAcs[abs_r1] : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const uint j0 = wn * 64u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint j1 = j0 + 1u;
            const float dt0 = sDt[j0];
            const float dt1 = sDt[j1];
            const float aj0 = sAcs[j0];
            const float aj1 = sAcs[j1];

            const float m00 = (r0 < bi && j0 <= abs_r0)
                ? (cb[mi][ni][0] * tensa_exp2f((acs_r0 - aj0) * LOG2E) * dt0) : 0.0f;
            const float m01 = (r0 < bi && j1 <= abs_r0)
                ? (cb[mi][ni][1] * tensa_exp2f((acs_r0 - aj1) * LOG2E) * dt1) : 0.0f;
            const float m10 = (r1 < bi && j0 <= abs_r1)
                ? (cb[mi][ni][2] * tensa_exp2f((acs_r1 - aj0) * LOG2E) * dt0) : 0.0f;
            const float m11 = (r1 < bi && j1 <= abs_r1)
                ? (cb[mi][ni][3] * tensa_exp2f((acs_r1 - aj1) * LOG2E) * dt1) : 0.0f;

            *reinterpret_cast<uint*>(sM + r0 * FULL_PAD + j0) = tensa_f32x2_to_bf16x2(m00, m01);
            *reinterpret_cast<uint*>(sM + r1 * FULL_PAD + j0) = tensa_f32x2_to_bf16x2(m10, m11);
        }
    }
    __syncthreads();

    // ---- Step 2: Y_diag[64, 64] = sM[64, 128] @ X[128, 64] ----
    float y_diag[2][4][4];
    float y_off[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            y_diag[mi][ni][0] = 0.0f; y_diag[mi][ni][1] = 0.0f;
            y_diag[mi][ni][2] = 0.0f; y_diag[mi][ni][3] = 0.0f;
            y_off[mi][ni][0]  = 0.0f; y_off[mi][ni][1]  = 0.0f;
            y_off[mi][ni][2]  = 0.0f; y_off[mi][ni][3]  = 0.0f;
        }
    }

    for (uint j0 = 0u; j0 < j_limit; j0 += BK) {
        // Transpose X[t0+j0..+32, 0..64] -> sTile[64, 36]
        for (uint e = tid; e < 64u * BK; e += 128u) {
            const uint dj = e >> 6;
            const uint p_idx = e & 63u;
            const uint j = j0 + dj;
            sTile[p_idx * K_PAD + dj] = (j < j_limit)
                ? __ldg(Xbc + static_cast<ulong>(t0 + j) * p.conv_dim + x_off + p_idx)
                : 0u;
        }
        __syncthreads();

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a_frag[2][4];
            tensa_ldmatrix_x4(a_frag[0], sM + (wm * 32u + a_row_off) * FULL_PAD + j0 + k_sub + a_col_off);
            tensa_ldmatrix_x4(a_frag[1], sM + (wm * 32u + 16u + a_row_off) * FULL_PAD + j0 + k_sub + a_col_off);
            uint bp0[4], bp1[4];
            tensa_ldmatrix_x4(bp0, sTile + (wn * 32u + b_row_off) * K_PAD + k_sub + b_col_off);
            tensa_ldmatrix_x4(bp1, sTile + (wn * 32u + 16u + b_row_off) * K_PAD + k_sub + b_col_off);
            const uint bf0[2] = {bp0[0], bp0[1]};
            const uint bf1[2] = {bp0[2], bp0[3]};
            const uint bf2[2] = {bp1[0], bp1[1]};
            const uint bf3[2] = {bp1[2], bp1[3]};
            tensa_mma_m16n8k16_bf16(y_diag[0][0], a_frag[0], bf0, y_diag[0][0]);
            tensa_mma_m16n8k16_bf16(y_diag[1][0], a_frag[1], bf0, y_diag[1][0]);
            tensa_mma_m16n8k16_bf16(y_diag[0][1], a_frag[0], bf1, y_diag[0][1]);
            tensa_mma_m16n8k16_bf16(y_diag[1][1], a_frag[1], bf1, y_diag[1][1]);
            tensa_mma_m16n8k16_bf16(y_diag[0][2], a_frag[0], bf2, y_diag[0][2]);
            tensa_mma_m16n8k16_bf16(y_diag[1][2], a_frag[1], bf2, y_diag[1][2]);
            tensa_mma_m16n8k16_bf16(y_diag[0][3], a_frag[0], bf3, y_diag[0][3]);
            tensa_mma_m16n8k16_bf16(y_diag[1][3], a_frag[1], bf3, y_diag[1][3]);
        }
        __syncthreads();
    }

    // ---- Step 3: Y_off[64, 64] = sC[64, 128] @ ChunkStates[64, 128]^T ----
    const float* pre_head = ChunkStates
        + (static_cast<ulong>(c) * p.num_heads + h) * (64ul * 128ul);
    for (uint k0 = 0u; k0 < 128u; k0 += BK) {
        for (uint e = tid; e < 64u * BK; e += 128u) {
            const uint p_idx = e >> 5;
            const uint dk = e & 31u;
            const float v = __ldg(pre_head + static_cast<ulong>(p_idx) * 128ul + k0 + dk);
            sTile[p_idx * K_PAD + dk] = f32_to_bf16(v);
        }
        __syncthreads();

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a_frag[2][4];
            tensa_ldmatrix_x4(a_frag[0], sC + (wm * 32u + a_row_off) * FULL_PAD + k0 + k_sub + a_col_off);
            tensa_ldmatrix_x4(a_frag[1], sC + (wm * 32u + 16u + a_row_off) * FULL_PAD + k0 + k_sub + a_col_off);
            uint bp0[4], bp1[4];
            tensa_ldmatrix_x4(bp0, sTile + (wn * 32u + b_row_off) * K_PAD + k_sub + b_col_off);
            tensa_ldmatrix_x4(bp1, sTile + (wn * 32u + 16u + b_row_off) * K_PAD + k_sub + b_col_off);
            const uint bf0[2] = {bp0[0], bp0[1]};
            const uint bf1[2] = {bp0[2], bp0[3]};
            const uint bf2[2] = {bp1[0], bp1[1]};
            const uint bf3[2] = {bp1[2], bp1[3]};
            tensa_mma_m16n8k16_bf16(y_off[0][0], a_frag[0], bf0, y_off[0][0]);
            tensa_mma_m16n8k16_bf16(y_off[1][0], a_frag[1], bf0, y_off[1][0]);
            tensa_mma_m16n8k16_bf16(y_off[0][1], a_frag[0], bf1, y_off[0][1]);
            tensa_mma_m16n8k16_bf16(y_off[1][1], a_frag[1], bf1, y_off[1][1]);
            tensa_mma_m16n8k16_bf16(y_off[0][2], a_frag[0], bf2, y_off[0][2]);
            tensa_mma_m16n8k16_bf16(y_off[1][2], a_frag[1], bf2, y_off[1][2]);
            tensa_mma_m16n8k16_bf16(y_off[0][3], a_frag[0], bf3, y_off[0][3]);
            tensa_mma_m16n8k16_bf16(y_off[1][3], a_frag[1], bf3, y_off[1][3]);
        }
        __syncthreads();
    }

    // Final write: YOut = y_diag + y_off * exp(acs) + D * X
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r0 = wm * 32u + static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
        const float dec0 = (r0 < bi) ? tensa_exp2f(sAcs[i0 + r0] * LOG2E) : 0.0f;
        const float dec1 = (r1 < bi) ? tensa_exp2f(sAcs[i0 + r1] * LOG2E) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint col0 = wn * 32u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint col1 = col0 + 1u;
            if (r0 < bi) {
                const ulong ti = static_cast<ulong>(t0 + i0 + r0);
                const float x0 = bf16_to_f32(__ldg(Xbc + ti * p.conv_dim + x_off + col0));
                const float x1 = bf16_to_f32(__ldg(Xbc + ti * p.conv_dim + x_off + col1));
                YOut[ti * d_inner + x_off + col0] = fmaf(d_val, x0, y_diag[mi][ni][0] + y_off[mi][ni][0] * dec0);
                YOut[ti * d_inner + x_off + col1] = fmaf(d_val, x1, y_diag[mi][ni][1] + y_off[mi][ni][1] * dec0);
            }
            if (r1 < bi) {
                const ulong ti = static_cast<ulong>(t0 + i0 + r1);
                const float x0 = bf16_to_f32(__ldg(Xbc + ti * p.conv_dim + x_off + col0));
                const float x1 = bf16_to_f32(__ldg(Xbc + ti * p.conv_dim + x_off + col1));
                YOut[ti * d_inner + x_off + col0] = fmaf(d_val, x0, y_diag[mi][ni][2] + y_off[mi][ni][2] * dec1);
                YOut[ti * d_inner + x_off + col1] = fmaf(d_val, x1, y_diag[mi][ni][3] + y_off[mi][ni][3] * dec1);
            }
        }
    }
#endif
}

struct Mamba2PtrTable32 {
    ulong ptrs[32];
};

// Pointer-table batched causal Conv1d + SiLU + state shift for `1 <= B <= 32` decode slots
// (`p.num_tokens == B`). Eliminates `B` per-slot kernel launches per Mamba-2 layer.
// Grid: (ceil(conv_dim / 64), B, 1), Block: (64, 1, 1).
TENSA_KERNEL mamba2_conv1d_silu_batched_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* ProjIn,
    const bf16_t* ConvW,
    const bf16_t* ConvB,
    bf16_t* XbcOut,
    Mamba2ConvParams p,
    Mamba2PtrTable32 prev_ptrs,
    Mamba2PtrTable32 new_ptrs
) {
    uint3 gid = thread_position_in_grid();
    uint ch = gid.x;
    uint bi = gid.y;
    if (ch >= p.conv_dim || bi >= p.num_tokens || bi >= 32u) return;

    const bf16_t* PrevConvState = reinterpret_cast<const bf16_t*>(tensa_select_u64_32(prev_ptrs.ptrs, bi));
    bf16_t* NewConvState = reinterpret_cast<bf16_t*>(tensa_select_u64_32(new_ptrs.ptrs, bi));
    uint keep = p.conv_k - 1u;
    const bf16_t* cw = ConvW + static_cast<ulong>(ch) * p.conv_k;
    float acc = (p.has_bias != 0u) ? bf16_to_f32(__ldg(ConvB + ch)) : 0.0f;

    bf16_t cur_in = __ldg(ProjIn + static_cast<ulong>(bi) * p.in_stride + p.conv_off + ch);
    for (uint tap = 0u; tap < keep; ++tap) {
        bf16_t prev_v = PrevConvState[static_cast<ulong>(tap) * p.conv_dim + ch];
        acc = fmaf(bf16_to_f32(prev_v), bf16_to_f32(__ldg(cw + tap)), acc);
        if (tap > 0u) {
            NewConvState[static_cast<ulong>(tap - 1u) * p.conv_dim + ch] = prev_v;
        }
    }
    acc = fmaf(bf16_to_f32(cur_in), bf16_to_f32(__ldg(cw + keep)), acc);
    XbcOut[static_cast<ulong>(bi) * p.conv_dim + ch] = f32_to_bf16(mamba2_silu_f32(acc));
    if (keep > 0u) {
        NewConvState[static_cast<ulong>(keep - 1u) * p.conv_dim + ch] = cur_in;
    }
}

// Pointer-table batched single-token selective SSM recurrence for `1 <= B <= 32` decode slots
// (`p.num_tokens == B`). Launches one unified `(num_heads, ceil(d_head / 4), B)` grid instead
// of `B` separate kernels per Mamba-2 layer.
TENSA_KERNEL mamba2_ssm_step_batched_f32(
    TENSA_GRID_PARAM,
    const bf16_t* XbcAll,
    const bf16_t* ProjInAll,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    float* YOutAll,
    Mamba2SsmParams p,
    Mamba2PtrTable32 state_ptrs
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    uint bi = tgid.z;
    if (h >= p.num_heads || p0 >= p.d_head || bi >= p.num_tokens || bi >= 32u) return;

    const bf16_t* Xbc = XbcAll + static_cast<ulong>(bi) * p.conv_dim;
    const bf16_t* ProjIn = ProjInAll + static_cast<ulong>(bi) * p.in_stride;
    float* SsmState = reinterpret_cast<float*>(tensa_select_u64_32(state_ptrs.ptrs, bi));
    float* YOut = YOutAll + static_cast<ulong>(bi) * (p.num_heads * p.d_head);

    uint p_cnt = (p.d_head - p0 < 4u) ? (p.d_head - p0) : 4u;
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);

    float dt_raw = bf16_to_f32(__ldg(ProjIn + p.dt_off + h));
    float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + __ldg(DtBias + h)), p.dt_min, p.dt_max);
    float da = expf(dt * (-expf(__ldg(ALog + h))));
    float d_val = __ldg(DSkip + h);

    uint x_base = h * p.d_head + p0;
    float x0 = bf16_to_f32(__ldg(Xbc + x_base));
    float x1 = (p_cnt > 1u) ? bf16_to_f32(__ldg(Xbc + x_base + 1u)) : 0.0f;
    float x2 = (p_cnt > 2u) ? bf16_to_f32(__ldg(Xbc + x_base + 2u)) : 0.0f;
    float x3 = (p_cnt > 3u) ? bf16_to_f32(__ldg(Xbc + x_base + 3u)) : 0.0f;
    float dtx0 = dt * x0;
    float dtx1 = dt * x1;
    float dtx2 = dt * x2;
    float dtx3 = dt * x3;

    uint b_base = d_inner + g * p.n_state;
    uint c_base = d_inner + (p.n_groups + g) * p.n_state;
    float* st0 = SsmState + (static_cast<ulong>(h) * p.d_head + p0) * p.n_state;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (p.n_state == 128u) {
        const uint2 bv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + b_base) + lane);
        const uint2 cv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + c_base) + lane);
        const float4 b4 = make_float4(
            bf16_to_f32(bv2.x & 0xFFFFu), bf16_to_f32(bv2.x >> 16),
            bf16_to_f32(bv2.y & 0xFFFFu), bf16_to_f32(bv2.y >> 16)
        );
        const float4 c4 = make_float4(
            bf16_to_f32(cv2.x & 0xFFFFu), bf16_to_f32(cv2.x >> 16),
            bf16_to_f32(cv2.y & 0xFFFFu), bf16_to_f32(cv2.y >> 16)
        );
        float4* st4 = reinterpret_cast<float4*>(st0);
        auto step_row = [&](uint row_idx, float dtx, float& acc) {
            float4 s = st4[row_idx * 32u + lane];
            s.x = fmaf(s.x, da, dtx * b4.x);
            s.y = fmaf(s.y, da, dtx * b4.y);
            s.z = fmaf(s.z, da, dtx * b4.z);
            s.w = fmaf(s.w, da, dtx * b4.w);
            st4[row_idx * 32u + lane] = s;
            acc = fmaf(s.x, c4.x, fmaf(s.y, c4.y, fmaf(s.z, c4.z, fmaf(s.w, c4.w, acc))));
        };
        step_row(0u, dtx0, acc0);
        if (p_cnt > 1u) step_row(1u, dtx1, acc1);
        if (p_cnt > 2u) step_row(2u, dtx2, acc2);
        if (p_cnt > 3u) step_row(3u, dtx3, acc3);
    } else {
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

struct Mamba2VarlenTable32 {
    uint offsets[32];
    uint lens[32];
};

// Pointer-table batched variable-length causal Conv1d + SiLU + state update for `1 <= B <= 32`
// packed short-prefill sequences (`p.num_tokens == B`). Eliminates `B` serial kernel launches
// per Mamba-2 layer while holding Conv1d taps and weights in registers.
// Grid: (ceil(conv_dim / 64), B, 1), Block: (64, 1, 1).
TENSA_KERNEL_BOUNDS(64, 4) mamba2_conv1d_silu_varlen_batched_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* ProjIn,
    const bf16_t* ConvW,
    const bf16_t* ConvB,
    bf16_t* XbcOut,
    Mamba2ConvParams p,
    Mamba2VarlenTable32 vt,
    Mamba2PtrTable32 prev_ptrs,
    Mamba2PtrTable32 new_ptrs
) {
    uint3 gid = thread_position_in_grid();
    uint ch = gid.x;
    uint bi = gid.y;
    if (ch >= p.conv_dim || bi >= p.num_tokens || bi >= 32u) return;

    const uint off = tensa_select_u32_32(vt.offsets, bi);
    const uint len = tensa_select_u32_32(vt.lens, bi);
    if (len == 0u) return;

    const bf16_t* PrevConvState = reinterpret_cast<const bf16_t*>(tensa_select_u64_32(prev_ptrs.ptrs, bi));
    bf16_t* NewConvState = reinterpret_cast<bf16_t*>(tensa_select_u64_32(new_ptrs.ptrs, bi));
    const uint keep = p.conv_k - 1u;
    const bf16_t* cw = ConvW + static_cast<ulong>(ch) * p.conv_k;
    const float bias = (p.has_bias != 0u) ? bf16_to_f32(__ldg(ConvB + ch)) : 0.0f;

    if (p.conv_k == 4u) {
        const float w0 = bf16_to_f32(__ldg(cw + 0u));
        const float w1 = bf16_to_f32(__ldg(cw + 1u));
        const float w2 = bf16_to_f32(__ldg(cw + 2u));
        const float w3 = bf16_to_f32(__ldg(cw + 3u));
        bf16_t b0 = __ldg(PrevConvState + static_cast<ulong>(0u) * p.conv_dim + ch);
        bf16_t b1 = __ldg(PrevConvState + static_cast<ulong>(1u) * p.conv_dim + ch);
        bf16_t b2 = __ldg(PrevConvState + static_cast<ulong>(2u) * p.conv_dim + ch);
        float s0 = bf16_to_f32(b0);
        float s1 = bf16_to_f32(b1);
        float s2 = bf16_to_f32(b2);
        for (uint t = 0u; t < len; ++t) {
            const ulong tok = static_cast<ulong>(off + t);
            const bf16_t b3 = __ldg(ProjIn + tok * p.in_stride + p.conv_off + ch);
            const float s3 = bf16_to_f32(b3);
            const float acc = fmaf(s3, w3, fmaf(s2, w2, fmaf(s1, w1, fmaf(s0, w0, bias))));
            XbcOut[tok * p.conv_dim + ch] = f32_to_bf16(mamba2_silu_f32(acc));
            b0 = b1; b1 = b2; b2 = b3;
            s0 = s1; s1 = s2; s2 = s3;
        }
        NewConvState[static_cast<ulong>(0u) * p.conv_dim + ch] = b0;
        NewConvState[static_cast<ulong>(1u) * p.conv_dim + ch] = b1;
        NewConvState[static_cast<ulong>(2u) * p.conv_dim + ch] = b2;
        return;
    }

    for (uint t = 0u; t < len; ++t) {
        float acc = bias;
        for (uint tap = 0u; tap < p.conv_k; ++tap) {
            int src_t = static_cast<int>(t) - static_cast<int>(keep) + static_cast<int>(tap);
            bf16_t v = (src_t < 0)
                ? __ldg(PrevConvState + static_cast<ulong>(src_t + static_cast<int>(keep)) * p.conv_dim + ch)
                : __ldg(ProjIn + static_cast<ulong>(off + static_cast<uint>(src_t)) * p.in_stride + p.conv_off + ch);
            acc = fmaf(bf16_to_f32(v), bf16_to_f32(__ldg(cw + tap)), acc);
        }
        XbcOut[static_cast<ulong>(off + t) * p.conv_dim + ch] = f32_to_bf16(mamba2_silu_f32(acc));
    }
    for (uint slot = 0u; slot < keep; ++slot) {
        int src_t = static_cast<int>(len) - static_cast<int>(keep) + static_cast<int>(slot);
        bf16_t v = (src_t < 0)
            ? __ldg(PrevConvState + static_cast<ulong>(src_t + static_cast<int>(keep)) * p.conv_dim + ch)
            : __ldg(ProjIn + static_cast<ulong>(off + static_cast<uint>(src_t)) * p.in_stride + p.conv_off + ch);
        NewConvState[static_cast<ulong>(slot) * p.conv_dim + ch] = v;
    }
}

// Pointer-table batched variable-length selective SSM recurrence for `1 <= B <= 32` packed
// short-prefill sequences (`p.num_tokens == B`). Holds `ssm_state[h, p0..p0+4, 0..128]` in
// registers across all `lens[bi]` tokens — 1x HBM read + 1x HBM write per sequence, replacing
// `4 * B` serial SSD launches per layer with ONE unified `(num_heads, ceil(d_head / 4), B)` grid.
TENSA_KERNEL_BOUNDS(32, 4) mamba2_ssm_varlen_batched_f32(
    TENSA_GRID_PARAM,
    const bf16_t* XbcAll,
    const bf16_t* ProjInAll,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    float* YOutAll,
    Mamba2SsmParams p,
    Mamba2VarlenTable32 vt,
    Mamba2PtrTable32 state_ptrs
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    uint bi = tgid.z;
    if (h >= p.num_heads || p0 >= p.d_head || bi >= p.num_tokens || bi >= 32u) return;

    const uint off = tensa_select_u32_32(vt.offsets, bi);
    const uint len = tensa_select_u32_32(vt.lens, bi);
    if (len == 0u) return;

    float* SsmState = reinterpret_cast<float*>(tensa_select_u64_32(state_ptrs.ptrs, bi));
    const uint p_cnt = (p.d_head - p0 < 4u) ? (p.d_head - p0) : 4u;
    const uint d_inner = p.num_heads * p.d_head;
    const uint g = h / (p.num_heads / p.n_groups);
    const float a_neg = -expf(__ldg(ALog + h));
    const float dt_bias = __ldg(DtBias + h);
    const float d_val = __ldg(DSkip + h);

    const uint x_base = h * p.d_head + p0;
    const uint b_base = d_inner + g * p.n_state;
    const uint c_base = d_inner + (p.n_groups + g) * p.n_state;
    float* st0 = SsmState + (static_cast<ulong>(h) * p.d_head + p0) * p.n_state;

    if (p.n_state == 128u) {
        float4* st4 = reinterpret_cast<float4*>(st0);
        float4 s0 = st4[0u * 32u + lane];
        float4 s1 = (p_cnt > 1u) ? st4[1u * 32u + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 s2 = (p_cnt > 2u) ? st4[2u * 32u + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 s3 = (p_cnt > 3u) ? st4[3u * 32u + lane] : make_float4(0.f, 0.f, 0.f, 0.f);

        for (uint t = 0u; t < len; ++t) {
            const ulong tok = static_cast<ulong>(off + t);
            const bf16_t* Xbc = XbcAll + tok * p.conv_dim;
            const bf16_t* ProjIn = ProjInAll + tok * p.in_stride;
            float* YOut = YOutAll + tok * d_inner;

            const float dt_raw = bf16_to_f32(__ldg(ProjIn + p.dt_off + h));
            const float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + dt_bias), p.dt_min, p.dt_max);
            const float da = expf(dt * a_neg);

            const float x0 = bf16_to_f32(__ldg(Xbc + x_base));
            const float x1 = (p_cnt > 1u) ? bf16_to_f32(__ldg(Xbc + x_base + 1u)) : 0.0f;
            const float x2 = (p_cnt > 2u) ? bf16_to_f32(__ldg(Xbc + x_base + 2u)) : 0.0f;
            const float x3 = (p_cnt > 3u) ? bf16_to_f32(__ldg(Xbc + x_base + 3u)) : 0.0f;
            const float dtx0 = dt * x0;
            const float dtx1 = dt * x1;
            const float dtx2 = dt * x2;
            const float dtx3 = dt * x3;

            const uint2 bv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + b_base) + lane);
            const uint2 cv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + c_base) + lane);
            const float4 b4 = make_float4(
                bf16_to_f32(bv2.x & 0xFFFFu), bf16_to_f32(bv2.x >> 16),
                bf16_to_f32(bv2.y & 0xFFFFu), bf16_to_f32(bv2.y >> 16)
            );
            const float4 c4 = make_float4(
                bf16_to_f32(cv2.x & 0xFFFFu), bf16_to_f32(cv2.x >> 16),
                bf16_to_f32(cv2.y & 0xFFFFu), bf16_to_f32(cv2.y >> 16)
            );

            auto step_reg = [&](float4& s, float dtx) -> float {
                s.x = fmaf(s.x, da, dtx * b4.x);
                s.y = fmaf(s.y, da, dtx * b4.y);
                s.z = fmaf(s.z, da, dtx * b4.z);
                s.w = fmaf(s.w, da, dtx * b4.w);
                return fmaf(s.x, c4.x, fmaf(s.y, c4.y, fmaf(s.z, c4.z, s.w * c4.w)));
            };
            const float y0 = simd_sum(step_reg(s0, dtx0));
            const float y1 = (p_cnt > 1u) ? simd_sum(step_reg(s1, dtx1)) : 0.0f;
            const float y2 = (p_cnt > 2u) ? simd_sum(step_reg(s2, dtx2)) : 0.0f;
            const float y3 = (p_cnt > 3u) ? simd_sum(step_reg(s3, dtx3)) : 0.0f;
            if (lane == 0u) {
                YOut[x_base] = fmaf(d_val, x0, y0);
                if (p_cnt > 1u) YOut[x_base + 1u] = fmaf(d_val, x1, y1);
                if (p_cnt > 2u) YOut[x_base + 2u] = fmaf(d_val, x2, y2);
                if (p_cnt > 3u) YOut[x_base + 3u] = fmaf(d_val, x3, y3);
            }
        }
        st4[0u * 32u + lane] = s0;
        if (p_cnt > 1u) st4[1u * 32u + lane] = s1;
        if (p_cnt > 2u) st4[2u * 32u + lane] = s2;
        if (p_cnt > 3u) st4[3u * 32u + lane] = s3;
        return;
    }

    for (uint t = 0u; t < len; ++t) {
        const ulong tok = static_cast<ulong>(off + t);
        const bf16_t* Xbc = XbcAll + tok * p.conv_dim;
        const bf16_t* ProjIn = ProjInAll + tok * p.in_stride;
        float* YOut = YOutAll + tok * d_inner;

        const float dt_raw = bf16_to_f32(__ldg(ProjIn + p.dt_off + h));
        const float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + dt_bias), p.dt_min, p.dt_max);
        const float da = expf(dt * a_neg);
        const float x0 = bf16_to_f32(__ldg(Xbc + x_base));
        const float x1 = (p_cnt > 1u) ? bf16_to_f32(__ldg(Xbc + x_base + 1u)) : 0.0f;
        const float x2 = (p_cnt > 2u) ? bf16_to_f32(__ldg(Xbc + x_base + 2u)) : 0.0f;
        const float x3 = (p_cnt > 3u) ? bf16_to_f32(__ldg(Xbc + x_base + 3u)) : 0.0f;
        const float dtx0 = dt * x0;
        const float dtx1 = dt * x1;
        const float dtx2 = dt * x2;
        const float dtx3 = dt * x3;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint n = lane; n < p.n_state; n += 32u) {
            const float bv = bf16_to_f32(__ldg(Xbc + b_base + n));
            const float cv = bf16_to_f32(__ldg(Xbc + c_base + n));
            const float v0 = fmaf(st0[n], da, dtx0 * bv);
            st0[n] = v0;
            acc0 = fmaf(v0, cv, acc0);
            if (p_cnt > 1u) {
                const float v1 = fmaf(st0[p.n_state + n], da, dtx1 * bv);
                st0[p.n_state + n] = v1;
                acc1 = fmaf(v1, cv, acc1);
            }
            if (p_cnt > 2u) {
                const float v2 = fmaf(st0[2ul * p.n_state + n], da, dtx2 * bv);
                st0[2ul * p.n_state + n] = v2;
                acc2 = fmaf(v2, cv, acc2);
            }
            if (p_cnt > 3u) {
                const float v3 = fmaf(st0[3ul * p.n_state + n], da, dtx3 * bv);
                st0[3ul * p.n_state + n] = v3;
                acc3 = fmaf(v3, cv, acc3);
            }
        }
        const float y0 = simd_sum(acc0);
        const float y1 = simd_sum(acc1);
        const float y2 = simd_sum(acc2);
        const float y3 = simd_sum(acc3);
        if (lane == 0u) {
            YOut[x_base] = fmaf(d_val, x0, y0);
            if (p_cnt > 1u) YOut[x_base + 1u] = fmaf(d_val, x1, y1);
            if (p_cnt > 2u) YOut[x_base + 2u] = fmaf(d_val, x2, y2);
            if (p_cnt > 3u) YOut[x_base + 3u] = fmaf(d_val, x3, y3);
        }
    }
}

// ============================================================================
// Single-Token In-Place Causal Conv1d + SiLU + Shift (`T == 1`)
// Eliminates B=1 conv_state double-buffer ping-pong (`swap_conv`) so B=1
// CUDA Graph replay uses ONE invariant graph with zero buffer pointer toggles.
// ============================================================================
TENSA_KERNEL mamba2_conv1d_silu_step_inplace_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* ProjIn,
    bf16_t* ConvState,
    const bf16_t* ConvW,
    const bf16_t* ConvB,
    bf16_t* XbcOut,
    Mamba2ConvParams p
) {
    uint3 gid = thread_position_in_grid();
    uint ch = gid.x;
    if (ch >= p.conv_dim || p.conv_k == 0u) return;

    uint keep = p.conv_k - 1u;
    const bf16_t* cw = ConvW + static_cast<ulong>(ch) * p.conv_k;
    float acc = (p.has_bias != 0u) ? bf16_to_f32(__ldg(ConvB + ch)) : 0.0f;

    bf16_t cur_in = __ldg(ProjIn + p.conv_off + ch);
    for (uint tap = 0u; tap < keep; ++tap) {
        bf16_t prev_v = ConvState[static_cast<ulong>(tap) * p.conv_dim + ch];
        acc = fmaf(bf16_to_f32(prev_v), bf16_to_f32(__ldg(cw + tap)), acc);
        if (tap > 0u) {
            ConvState[static_cast<ulong>(tap - 1u) * p.conv_dim + ch] = prev_v;
        }
    }
    acc = fmaf(bf16_to_f32(cur_in), bf16_to_f32(__ldg(cw + keep)), acc);
    XbcOut[ch] = f32_to_bf16(mamba2_silu_f32(acc));
    if (keep > 0u) {
        ConvState[static_cast<ulong>(keep - 1u) * p.conv_dim + ch] = cur_in;
    }
}

__device__ __forceinline__ signed char mamba2_quant_i8_elem(float v, float inv_scale) {
    float q = mamba2_clamp_f32(rintf(v * inv_scale), -127.0f, 127.0f);
    return static_cast<signed char>(static_cast<int>(q));
}

__device__ __forceinline__ void mamba2_ssm_step_f16_core(
    const bf16_t* Xbc,
    const bf16_t* ProjIn,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    ushort* SsmState,
    float* YOut,
    Mamba2SsmParams p,
    uint h,
    uint p0,
    uint lane
) {
    uint p_cnt = (p.d_head - p0 < 4u) ? (p.d_head - p0) : 4u;
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);

    float dt_raw = bf16_to_f32(__ldg(ProjIn + p.dt_off + h));
    float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + __ldg(DtBias + h)), p.dt_min, p.dt_max);
    float da = expf(dt * (-expf(__ldg(ALog + h))));
    float d_val = __ldg(DSkip + h);

    uint x_base = h * p.d_head + p0;
    float x0 = bf16_to_f32(__ldg(Xbc + x_base));
    float x1 = (p_cnt > 1u) ? bf16_to_f32(__ldg(Xbc + x_base + 1u)) : 0.0f;
    float x2 = (p_cnt > 2u) ? bf16_to_f32(__ldg(Xbc + x_base + 2u)) : 0.0f;
    float x3 = (p_cnt > 3u) ? bf16_to_f32(__ldg(Xbc + x_base + 3u)) : 0.0f;
    float dtx0 = dt * x0;
    float dtx1 = dt * x1;
    float dtx2 = dt * x2;
    float dtx3 = dt * x3;

    uint b_base = d_inner + g * p.n_state;
    uint c_base = d_inner + (p.n_groups + g) * p.n_state;
    ushort* st0 = SsmState + (static_cast<ulong>(h) * p.d_head + p0) * p.n_state;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (p.n_state == 128u) {
        const uint2 bv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + b_base) + lane);
        const uint2 cv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + c_base) + lane);
        const float4 b4 = make_float4(
            bf16_to_f32(bv2.x & 0xFFFFu), bf16_to_f32(bv2.x >> 16),
            bf16_to_f32(bv2.y & 0xFFFFu), bf16_to_f32(bv2.y >> 16)
        );
        const float4 c4 = make_float4(
            bf16_to_f32(cv2.x & 0xFFFFu), bf16_to_f32(cv2.x >> 16),
            bf16_to_f32(cv2.y & 0xFFFFu), bf16_to_f32(cv2.y >> 16)
        );
        uint2* st2 = reinterpret_cast<uint2*>(st0);
        auto step_row = [&](uint row_idx, float dtx, float& acc) {
            uint2 raw = st2[row_idx * 32u + lane];
            float s0 = fmaf(f16_to_f32(static_cast<ushort>(raw.x & 0xFFFFu)), da, dtx * b4.x);
            float s1 = fmaf(f16_to_f32(static_cast<ushort>(raw.x >> 16)),      da, dtx * b4.y);
            float s2 = fmaf(f16_to_f32(static_cast<ushort>(raw.y & 0xFFFFu)), da, dtx * b4.z);
            float s3 = fmaf(f16_to_f32(static_cast<ushort>(raw.y >> 16)),      da, dtx * b4.w);
            uint lo = static_cast<uint>(f32_to_f16(s0)) | (static_cast<uint>(f32_to_f16(s1)) << 16);
            uint hi = static_cast<uint>(f32_to_f16(s2)) | (static_cast<uint>(f32_to_f16(s3)) << 16);
            st2[row_idx * 32u + lane] = make_uint2(lo, hi);
            acc = fmaf(s0, c4.x, fmaf(s1, c4.y, fmaf(s2, c4.z, fmaf(s3, c4.w, acc))));
        };
        step_row(0u, dtx0, acc0);
        if (p_cnt > 1u) step_row(1u, dtx1, acc1);
        if (p_cnt > 2u) step_row(2u, dtx2, acc2);
        if (p_cnt > 3u) step_row(3u, dtx3, acc3);
    } else {
        for (uint n = lane; n < p.n_state; n += 32u) {
            float bv = bf16_to_f32(__ldg(Xbc + b_base + n));
            float cv = bf16_to_f32(__ldg(Xbc + c_base + n));
            float v0 = fmaf(f16_to_f32(st0[n]), da, dtx0 * bv);
            st0[n] = f32_to_f16(v0);
            acc0 = fmaf(v0, cv, acc0);
            if (p_cnt > 1u) {
                float v1 = fmaf(f16_to_f32(st0[p.n_state + n]), da, dtx1 * bv);
                st0[p.n_state + n] = f32_to_f16(v1);
                acc1 = fmaf(v1, cv, acc1);
            }
            if (p_cnt > 2u) {
                float v2 = fmaf(f16_to_f32(st0[2ul * p.n_state + n]), da, dtx2 * bv);
                st0[2ul * p.n_state + n] = f32_to_f16(v2);
                acc2 = fmaf(v2, cv, acc2);
            }
            if (p_cnt > 3u) {
                float v3 = fmaf(f16_to_f32(st0[3ul * p.n_state + n]), da, dtx3 * bv);
                st0[3ul * p.n_state + n] = f32_to_f16(v3);
                acc3 = fmaf(v3, cv, acc3);
            }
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

__device__ __forceinline__ void mamba2_ssm_step_i8_core(
    const bf16_t* Xbc,
    const bf16_t* ProjIn,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    signed char* SsmState,
    float* SsmScales,
    float* YOut,
    Mamba2SsmParams p,
    uint h,
    uint p0,
    uint lane
) {
    if (p.n_state > 256u) return;
    uint p_cnt = (p.d_head - p0 < 4u) ? (p.d_head - p0) : 4u;
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);

    float dt_raw = bf16_to_f32(__ldg(ProjIn + p.dt_off + h));
    float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + __ldg(DtBias + h)), p.dt_min, p.dt_max);
    float da = expf(dt * (-expf(__ldg(ALog + h))));
    float d_val = __ldg(DSkip + h);

    uint x_base = h * p.d_head + p0;
    float x[4];
    float dtx[4];
    float sc_old[4];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        x[r] = (r < p_cnt) ? bf16_to_f32(__ldg(Xbc + x_base + r)) : 0.0f;
        dtx[r] = dt * x[r];
        sc_old[r] = (r < p_cnt) ? SsmScales[static_cast<ulong>(h) * p.d_head + p0 + r] : 0.0f;
    }

    uint b_base = d_inner + g * p.n_state;
    uint c_base = d_inner + (p.n_groups + g) * p.n_state;
    signed char* st0 = SsmState + (static_cast<ulong>(h) * p.d_head + p0) * p.n_state;

    if (p.n_state == 128u) {
        const uint2 bv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + b_base) + lane);
        const uint2 cv2 = __ldg(reinterpret_cast<const uint2*>(Xbc + c_base) + lane);
        const float4 b4 = make_float4(
            bf16_to_f32(bv2.x & 0xFFFFu), bf16_to_f32(bv2.x >> 16),
            bf16_to_f32(bv2.y & 0xFFFFu), bf16_to_f32(bv2.y >> 16)
        );
        const float4 c4 = make_float4(
            bf16_to_f32(cv2.x & 0xFFFFu), bf16_to_f32(cv2.x >> 16),
            bf16_to_f32(cv2.y & 0xFFFFu), bf16_to_f32(cv2.y >> 16)
        );
        uint* st_u32 = reinterpret_cast<uint*>(st0);
        // Issue all 4 row loads upfront so HBM latency overlaps across rows.
        uint packed_rows[4];
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            packed_rows[r] = (r < p_cnt) ? st_u32[r * 32u + lane] : 0u;
        }
        const float inv127 = 1.0f / 127.0f;
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r >= p_cnt) break;
            const uint packed = packed_rows[r];
            const signed char q0 = static_cast<signed char>(packed & 0xFFu);
            const signed char q1 = static_cast<signed char>((packed >> 8) & 0xFFu);
            const signed char q2 = static_cast<signed char>((packed >> 16) & 0xFFu);
            const signed char q3 = static_cast<signed char>((packed >> 24) & 0xFFu);
            const float sc_da = sc_old[r] * da;
            const float dtx_r = dtx[r];
            const float v0 = fmaf(static_cast<float>(q0), sc_da, dtx_r * b4.x);
            const float v1 = fmaf(static_cast<float>(q1), sc_da, dtx_r * b4.y);
            const float v2 = fmaf(static_cast<float>(q2), sc_da, dtx_r * b4.z);
            const float v3 = fmaf(static_cast<float>(q3), sc_da, dtx_r * b4.w);
            const float acc = fmaf(v0, c4.x, fmaf(v1, c4.y, fmaf(v2, c4.z, v3 * c4.w)));
            const float local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            const float y = simd_sum(acc);
            const float amax = simd_max_f32(local_max);
            const float new_scale = amax * inv127;
            const float inv_scale = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
            const int i0 = max(-127, min(127, __float2int_rn(v0 * inv_scale)));
            const int i1 = max(-127, min(127, __float2int_rn(v1 * inv_scale)));
            const int i2 = max(-127, min(127, __float2int_rn(v2 * inv_scale)));
            const int i3 = max(-127, min(127, __float2int_rn(v3 * inv_scale)));
            st_u32[r * 32u + lane] = (static_cast<uint>(i0) & 0xFFu)
                | ((static_cast<uint>(i1) & 0xFFu) << 8)
                | ((static_cast<uint>(i2) & 0xFFu) << 16)
                | ((static_cast<uint>(i3) & 0xFFu) << 24);
            if (lane == 0u) {
                SsmScales[static_cast<ulong>(h) * p.d_head + p0 + r] = new_scale;
                YOut[x_base + r] = fmaf(d_val, x[r], y);
            }
        }
        return;
    }

    float b_reg[8];
    float c_reg[8];
    uint n_iters = (p.n_state + 31u) >> 5;
    for (uint it = 0u; it < n_iters; ++it) {
        uint n = lane + (it << 5);
        b_reg[it] = (n < p.n_state) ? bf16_to_f32(__ldg(Xbc + b_base + n)) : 0.0f;
        c_reg[it] = (n < p.n_state) ? bf16_to_f32(__ldg(Xbc + c_base + n)) : 0.0f;
    }
    for (uint r = 0u; r < p_cnt; ++r) {
        signed char* sr = st0 + static_cast<ulong>(r) * p.n_state;
        float v_reg[8];
        float acc = 0.0f;
        float local_max = 0.0f;
        for (uint it = 0u; it < n_iters; ++it) {
            uint n = lane + (it << 5);
            if (n < p.n_state) {
                float s_old = static_cast<float>(static_cast<int>(sr[n])) * sc_old[r];
                float v = fmaf(s_old, da, dtx[r] * b_reg[it]);
                v_reg[it] = v;
                acc = fmaf(v, c_reg[it], acc);
                local_max = fmaxf(local_max, fabsf(v));
            } else {
                v_reg[it] = 0.0f;
            }
        }
        float y = simd_sum(acc);
        float amax = simd_max_f32(local_max);
        float new_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (uint it = 0u; it < n_iters; ++it) {
            uint n = lane + (it << 5);
            if (n < p.n_state) {
                sr[n] = mamba2_quant_i8_elem(v_reg[it], inv_scale);
            }
        }
        if (lane == 0u) {
            SsmScales[static_cast<ulong>(h) * p.d_head + p0 + r] = new_scale;
            YOut[x_base + r] = fmaf(d_val, x[r], y);
        }
    }
}

TENSA_KERNEL mamba2_ssm_step_f16(
    TENSA_GRID_PARAM,
    const bf16_t* Xbc,
    const bf16_t* ProjIn,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    ushort* SsmState,
    float* YOut,
    Mamba2SsmParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    if (h >= p.num_heads || p0 >= p.d_head) return;
    mamba2_ssm_step_f16_core(Xbc, ProjIn, ALog, DtBias, DSkip, SsmState, YOut, p, h, p0, lane);
}

TENSA_KERNEL mamba2_ssm_step_i8(
    TENSA_GRID_PARAM,
    const bf16_t* Xbc,
    const bf16_t* ProjIn,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    signed char* SsmState,
    float* SsmScales,
    float* YOut,
    Mamba2SsmParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    if (h >= p.num_heads || p0 >= p.d_head) return;
    mamba2_ssm_step_i8_core(
        Xbc, ProjIn, ALog, DtBias, DSkip, SsmState, SsmScales, YOut, p, h, p0, lane
    );
}

TENSA_KERNEL mamba2_ssm_step_batched_f16(
    TENSA_GRID_PARAM,
    const bf16_t* XbcAll,
    const bf16_t* ProjInAll,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    float* YOutAll,
    Mamba2SsmParams p,
    Mamba2PtrTable32 state_ptrs
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    uint bi = tgid.z;
    if (h >= p.num_heads || p0 >= p.d_head || bi >= p.num_tokens || bi >= 32u) return;

    const bf16_t* Xbc = XbcAll + static_cast<ulong>(bi) * p.conv_dim;
    const bf16_t* ProjIn = ProjInAll + static_cast<ulong>(bi) * p.in_stride;
    ushort* SsmState = reinterpret_cast<ushort*>(tensa_select_u64_32(state_ptrs.ptrs, bi));
    float* YOut = YOutAll + static_cast<ulong>(bi) * (p.num_heads * p.d_head);
    mamba2_ssm_step_f16_core(Xbc, ProjIn, ALog, DtBias, DSkip, SsmState, YOut, p, h, p0, lane);
}

TENSA_KERNEL mamba2_ssm_step_batched_i8(
    TENSA_GRID_PARAM,
    const bf16_t* XbcAll,
    const bf16_t* ProjInAll,
    const float* ALog,
    const float* DtBias,
    const float* DSkip,
    float* YOutAll,
    Mamba2SsmParams p,
    Mamba2PtrTable32 state_ptrs,
    Mamba2PtrTable32 scale_ptrs
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint p0 = tgid.y * 4u;
    uint bi = tgid.z;
    if (h >= p.num_heads || p0 >= p.d_head || bi >= p.num_tokens || bi >= 32u) return;

    const bf16_t* Xbc = XbcAll + static_cast<ulong>(bi) * p.conv_dim;
    const bf16_t* ProjIn = ProjInAll + static_cast<ulong>(bi) * p.in_stride;
    signed char* SsmState = reinterpret_cast<signed char*>(tensa_select_u64_32(state_ptrs.ptrs, bi));
    float* SsmScales = reinterpret_cast<float*>(tensa_select_u64_32(scale_ptrs.ptrs, bi));
    float* YOut = YOutAll + static_cast<ulong>(bi) * (p.num_heads * p.d_head);
    mamba2_ssm_step_i8_core(
        Xbc, ProjIn, ALog, DtBias, DSkip, SsmState, SsmScales, YOut, p, h, p0, lane
    );
}

TENSA_KERNEL mamba2_ssm_state_f16_to_f32(
    TENSA_GRID_PARAM,
    const ushort* Src,
    float* Dst,
    uint count
) {
    uint gid = thread_position_in_grid().x;
    if (gid < count) {
        Dst[gid] = f16_to_f32(Src[gid]);
    }
}

TENSA_KERNEL mamba2_ssm_state_f32_to_f16(
    TENSA_GRID_PARAM,
    const float* Src,
    ushort* Dst,
    uint count
) {
    uint gid = thread_position_in_grid().x;
    if (gid < count) {
        Dst[gid] = f32_to_f16(Src[gid]);
    }
}

TENSA_KERNEL mamba2_ssm_state_i8_to_f32(
    TENSA_GRID_PARAM,
    const signed char* Src,
    const float* Scales,
    float* Dst,
    uint num_rows,
    uint n_state
) {
    uint row = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (row >= num_rows) return;
    float sc = __ldg(Scales + row);
    ulong base = static_cast<ulong>(row) * n_state;
    for (uint n = lane; n < n_state; n += 32u) {
        Dst[base + n] = static_cast<float>(static_cast<int>(Src[base + n])) * sc;
    }
}

TENSA_KERNEL mamba2_ssm_state_f32_to_i8(
    TENSA_GRID_PARAM,
    const float* Src,
    signed char* Dst,
    float* Scales,
    uint num_rows,
    uint n_state
) {
    uint row = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (row >= num_rows) return;
    ulong base = static_cast<ulong>(row) * n_state;
    float local_max = 0.0f;
    for (uint n = lane; n < n_state; n += 32u) {
        local_max = fmaxf(local_max, fabsf(Src[base + n]));
    }
    float amax = simd_max_f32(local_max);
    float new_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint n = lane; n < n_state; n += 32u) {
        Dst[base + n] = mamba2_quant_i8_elem(Src[base + n], inv_scale);
    }
    if (lane == 0u) {
        Scales[row] = new_scale;
    }
}
