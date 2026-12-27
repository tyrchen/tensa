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
    uint p_idx = tgid.y;
    if (h >= p.num_heads || p_idx >= p.d_head) return;

    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);

    float dt_raw = bf16_to_f32(ProjIn[p.dt_off + h]);
    float dt = mamba2_clamp_f32(mamba2_softplus_f32(dt_raw + DtBias[h]), p.dt_min, p.dt_max);
    float da = expf(dt * (-expf(ALog[h])));

    float x_hp = bf16_to_f32(Xbc[h * p.d_head + p_idx]);
    float dt_x = dt * x_hp;

    uint b_base = d_inner + g * p.n_state;
    uint c_base = d_inner + (p.n_groups + g) * p.n_state;
    float* st = SsmState + (static_cast<ulong>(h) * p.d_head + p_idx) * p.n_state;

    float acc = 0.0f;
    for (uint n = lane; n < p.n_state; n += 32u) {
        float bv = bf16_to_f32(Xbc[b_base + n]);
        float cv = bf16_to_f32(Xbc[c_base + n]);
        float s = fmaf(st[n], da, dt_x * bv);
        st[n] = s;
        acc = fmaf(s, cv, acc);
    }

    float y_val = simd_sum(acc);
    if (lane == 0u) {
        YOut[h * p.d_head + p_idx] = fmaf(DSkip[h], x_hp, y_val);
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
    uint p_idx = tgid.z;
    if (c >= p.num_chunks || h >= p.num_heads || p_idx >= p.d_head) return;

    uint t0 = c * p.chunk_size;
    uint len = (p.num_tokens - t0 < p.chunk_size) ? (p.num_tokens - t0) : p.chunk_size;
    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    uint b_off = d_inner + g * p.n_state;
    float a_end = AcsIn[static_cast<ulong>(t0 + len - 1u) * p.num_heads + h];

    float* dst = ChunkStates
        + ((static_cast<ulong>(c) * p.num_heads + h) * p.d_head + p_idx) * p.n_state;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_iters = (p.n_state + 31u) >> 5;
    if (n_iters <= 8u) {
        for (uint j = 0u; j < len; ++j) {
            uint t = t0 + j;
            ulong th = static_cast<ulong>(t) * p.num_heads + h;
            float coeff = expf(a_end - AcsIn[th]) * DtIn[th]
                * bf16_to_f32(Xbc[static_cast<ulong>(t) * p.conv_dim + h * p.d_head + p_idx]);
            const bf16_t* b_row = Xbc + static_cast<ulong>(t) * p.conv_dim + b_off;
            for (uint it = 0u; it < n_iters; ++it) {
                uint n = lane + (it << 5);
                if (n < p.n_state) {
                    acc[it] = fmaf(coeff, bf16_to_f32(b_row[n]), acc[it]);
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
    uint i = tgid.z;
    if (c >= p.num_chunks || h >= p.num_heads) return;
    uint t0 = c * p.chunk_size;
    uint t_i = t0 + i;
    if (t_i >= p.num_tokens || i >= p.chunk_size) return;

    uint d_inner = p.num_heads * p.d_head;
    uint g = h / (p.num_heads / p.n_groups);
    uint b_off = d_inner + g * p.n_state;
    uint c_off = d_inner + (p.n_groups + g) * p.n_state;

    __shared__ float c_shared[256];
    __shared__ float m_shared[128];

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

    float d_val = DSkip[h];
    const float* pre_head = ChunkStates
        + (static_cast<ulong>(c) * p.num_heads + h) * static_cast<ulong>(p.d_head) * p.n_state;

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
    uint lane = threadIdx.x & 31u;
    uint g = tgid.x;
    uint t = tgid.y;
    if (g >= p.n_groups || t >= p.num_tokens) return;

    uint g_size = p.d_inner / p.n_groups;
    uint g0 = g * g_size;
    ulong y_base = static_cast<ulong>(t) * p.d_inner + g0;
    ulong z_base = static_cast<ulong>(t) * p.in_stride + g0;

    float sum_sq = 0.0f;
    for (uint i = lane; i < g_size; i += 32u) {
        float u = YIn[y_base + i] * mamba2_silu_f32(bf16_to_f32(ProjIn[z_base + i]));
        sum_sq = fmaf(u, u, sum_sq);
    }
    float mean_sq = simd_sum(sum_sq) / static_cast<float>(g_size);
    float rstd = rsqrtf(mean_sq + p.eps);

    for (uint i = lane; i < g_size; i += 32u) {
        float u = YIn[y_base + i] * mamba2_silu_f32(bf16_to_f32(ProjIn[z_base + i]));
        Out[y_base + i] = f32_to_bf16(u * rstd * Weight[g0 + i]);
    }
}
