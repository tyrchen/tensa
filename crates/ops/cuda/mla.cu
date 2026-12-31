// Shared backend-generic Multi-Head Latent Attention (MLA) with compressed latent KV cache,
// interleaved/split partial RoPE, head-wise output gating, and Split-KV FlashDecoding CUDA
// kernels for `tensa-ops` (`clade:RFC-175`, `clade:DES-598`).

struct MlaRopeParams {
    uint num_tokens;
    uint n_heads;
    uint rope_dim;
    uint start_pos;
    uint layout_mode;
    float rope_theta;
    uint pad0;
    uint pad1;
};

struct MlaKvAppendParams {
    uint num_tokens;
    uint kv_lora_rank;
    uint rope_dim;
    uint start_pos;
    uint capacity;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MlaAttnParams {
    uint q_len;
    uint kv_len;
    uint start_pos;
    uint n_heads;
    uint kv_lora_rank;
    uint rope_dim;
    uint num_splits;
    uint preview_bidir;
    float scale;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MlaHeadGateParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint pad0;
};

struct MlaBatchedHeadProjParams {
    uint num_tokens;
    uint n_heads;
    uint k_in;
    uint n_out;
};

struct MlaSplit2dParams {
    uint num_rows;
    uint dim_a;
    uint dim_b;
    uint pad0;
};

__device__ __forceinline__ void mla_rope_apply_pair(
    const bf16_t* XIn,
    bf16_t* XOut,
    uint pair_idx,
    uint t,
    uint start_pos,
    const MlaRopeParams& p
) {
    uint half_d = p.rope_dim >> 1u;
    uint h = pair_idx / half_d;
    uint i = pair_idx - h * half_d;
    ulong base = (static_cast<ulong>(t) * p.n_heads + h) * p.rope_dim;

    float pos = static_cast<float>(start_pos + t);
    float freq = powf(p.rope_theta, -static_cast<float>(2u * i) / static_cast<float>(p.rope_dim));
    float phase = pos * freq;
    float c = cosf(phase);
    float s = sinf(phase);

    float a, b;
    if (p.layout_mode == 2u) {
        a = bf16_to_f32(XIn[base + i]);
        b = bf16_to_f32(XIn[base + half_d + i]);
    } else {
        a = bf16_to_f32(XIn[base + 2u * i]);
        b = bf16_to_f32(XIn[base + 2u * i + 1u]);
    }

    float ra = a * c - b * s;
    float rb = b * c + a * s;

    if (p.layout_mode == 1u) {
        XOut[base + 2u * i] = f32_to_bf16(ra);
        XOut[base + 2u * i + 1u] = f32_to_bf16(rb);
    } else {
        XOut[base + i] = f32_to_bf16(ra);
        XOut[base + half_d + i] = f32_to_bf16(rb);
    }
}

TENSA_KERNEL mla_rope_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* XIn,
    bf16_t* XOut,
    MlaRopeParams p
) {
    uint3 gid = thread_position_in_grid();
    uint half_d = p.rope_dim >> 1u;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.num_tokens) return;
    mla_rope_apply_pair(XIn, XOut, gid.x, gid.y, p.start_pos, p);
}

TENSA_KERNEL mla_rope_devpos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* XIn,
    bf16_t* XOut,
    const uint* StartPosDev,
    MlaRopeParams p
) {
    uint3 gid = thread_position_in_grid();
    uint half_d = p.rope_dim >> 1u;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.num_tokens) return;
    mla_rope_apply_pair(XIn, XOut, gid.x, gid.y, StartPosDev[0], p);
}

TENSA_KERNEL mla_kv_append_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* CKv,
    const bf16_t* KRope,
    bf16_t* KvCache,
    MlaKvAppendParams p
) {
    uint3 gid = thread_position_in_grid();
    uint stride = p.kv_lora_rank + p.rope_dim;
    uint d = gid.x;
    uint t = gid.y;
    if (d >= stride || t >= p.num_tokens) return;
    uint dst_pos = p.start_pos + t;
    if (dst_pos >= p.capacity) return;

    bf16_t v = (d < p.kv_lora_rank)
        ? CKv[static_cast<ulong>(t) * p.kv_lora_rank + d]
        : KRope[static_cast<ulong>(t) * p.rope_dim + (d - p.kv_lora_rank)];
    KvCache[static_cast<ulong>(dst_pos) * stride + d] = v;
}

TENSA_KERNEL mla_kv_append_devpos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* CKv,
    const bf16_t* KRope,
    bf16_t* KvCache,
    const uint* StartPosDev,
    MlaKvAppendParams p
) {
    uint3 gid = thread_position_in_grid();
    uint stride = p.kv_lora_rank + p.rope_dim;
    uint d = gid.x;
    uint t = gid.y;
    if (d >= stride || t >= p.num_tokens) return;
    uint dst_pos = StartPosDev[0] + t;
    if (dst_pos >= p.capacity) return;

    bf16_t v = (d < p.kv_lora_rank)
        ? CKv[static_cast<ulong>(t) * p.kv_lora_rank + d]
        : KRope[static_cast<ulong>(t) * p.rope_dim + (d - p.kv_lora_rank)];
    KvCache[static_cast<ulong>(dst_pos) * stride + d] = v;
}

TENSA_KERNEL mla_attn_absorbed_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* QAbs,
    const bf16_t* QRope,
    const bf16_t* KvCache,
    bf16_t* OutLatent,
    MlaAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x * 4u + sgitg;
    uint qi = tgid.y;
    if (qi >= p.q_len || p.kv_lora_rank > 512u || p.rope_dim > 128u) return;

    uint stride = p.kv_lora_rank + p.rope_dim;
    uint lim = p.start_pos + qi + 1u;
    uint max_k = p.preview_bidir ? p.kv_len : ((lim < p.kv_len) ? lim : p.kv_len);
    uint per_lane_kv = (p.kv_lora_rank + 31u) >> 5u;
    uint per_lane_r = (p.rope_dim + 31u) >> 5u;

    float q_kv[16];
    float q_r[4];
    float o_acc[16];
    for (uint i = 0u; i < 16u; ++i) { q_kv[i] = 0.0f; o_acc[i] = 0.0f; }
    for (uint i = 0u; i < 4u; ++i) { q_r[i] = 0.0f; }

    bool active_head = (h < p.n_heads);
    if (active_head) {
        ulong qkv_off = (static_cast<ulong>(qi) * p.n_heads + h) * p.kv_lora_rank;
        for (uint i = 0u; i < per_lane_kv; ++i) {
            uint d = lane + i * 32u;
            if (d < p.kv_lora_rank) q_kv[i] = bf16_to_f32(QAbs[qkv_off + d]);
        }
        ulong qr_off = (static_cast<ulong>(qi) * p.n_heads + h) * p.rope_dim;
        for (uint i = 0u; i < per_lane_r; ++i) {
            uint d = lane + i * 32u;
            if (d < p.rope_dim) q_r[i] = bf16_to_f32(QRope[qr_off + d]);
        }
    }

    __shared__ float kv_s[640];
    uint tid = threadIdx.x;
    float m_run = -INFINITY;
    float l_run = 0.0f;
    float scale_log2 = p.scale * 1.4426950408889634f;

    for (uint ki = 0u; ki < max_k; ++ki) {
        ulong row_off = static_cast<ulong>(ki) * stride;
        for (uint d = tid; d < stride; d += 128u) {
            kv_s[d] = bf16_to_f32(__ldg(KvCache + row_off + d));
        }
        __syncthreads();

        if (active_head) {
            float dot = 0.0f;
            for (uint i = 0u; i < per_lane_kv; ++i) {
                uint d = lane + i * 32u;
                if (d < p.kv_lora_rank) dot = fmaf(q_kv[i], kv_s[d], dot);
            }
            for (uint i = 0u; i < per_lane_r; ++i) {
                uint d = lane + i * 32u;
                if (d < p.rope_dim) dot = fmaf(q_r[i], kv_s[p.kv_lora_rank + d], dot);
            }
            float s_log2 = simd_sum(dot) * scale_log2;
            float m_new = (s_log2 > m_run) ? s_log2 : m_run;
            float alpha = (m_run == -INFINITY) ? 0.0f : tensa_exp2f(m_run - m_new);
            float w = tensa_exp2f(s_log2 - m_new);
            l_run = l_run * alpha + w;
            for (uint i = 0u; i < per_lane_kv; ++i) {
                uint d = lane + i * 32u;
                if (d < p.kv_lora_rank) o_acc[i] = fmaf(w, kv_s[d], o_acc[i] * alpha);
            }
            m_run = m_new;
        }
        __syncthreads();
    }

    if (active_head) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        ulong out_off = (static_cast<ulong>(qi) * p.n_heads + h) * p.kv_lora_rank;
        for (uint i = 0u; i < per_lane_kv; ++i) {
            uint d = lane + i * 32u;
            if (d < p.kv_lora_rank) OutLatent[out_off + d] = f32_to_bf16(o_acc[i] * inv_l);
        }
    }
}

TENSA_KERNEL mla_decode_splitkv_pass1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* QAbs,
    const bf16_t* QRope,
    const bf16_t* KvCache,
    float* PartialO,
    float* PartialLse,
    MlaAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x * 4u + sgitg;
    uint sp = tgid.y;
    if (sp >= p.num_splits || p.kv_lora_rank > 512u || p.rope_dim > 128u) return;

    uint stride = p.kv_lora_rank + p.rope_dim;
    uint chunk = (p.kv_len + p.num_splits - 1u) / p.num_splits;
    uint k_start = sp * chunk;
    uint k_end = (k_start + chunk < p.kv_len) ? (k_start + chunk) : p.kv_len;
    uint per_lane_kv = (p.kv_lora_rank + 31u) >> 5u;
    uint per_lane_r = (p.rope_dim + 31u) >> 5u;

    float q_kv[16];
    float q_r[4];
    float o_acc[16];
    for (uint i = 0u; i < 16u; ++i) { q_kv[i] = 0.0f; o_acc[i] = 0.0f; }
    for (uint i = 0u; i < 4u; ++i) { q_r[i] = 0.0f; }

    bool active_head = (h < p.n_heads);
    if (active_head && k_start < k_end) {
        ulong qkv_off = static_cast<ulong>(h) * p.kv_lora_rank;
        for (uint i = 0u; i < per_lane_kv; ++i) {
            uint d = lane + i * 32u;
            if (d < p.kv_lora_rank) q_kv[i] = bf16_to_f32(QAbs[qkv_off + d]);
        }
        ulong qr_off = static_cast<ulong>(h) * p.rope_dim;
        for (uint i = 0u; i < per_lane_r; ++i) {
            uint d = lane + i * 32u;
            if (d < p.rope_dim) q_r[i] = bf16_to_f32(QRope[qr_off + d]);
        }
    }

    __shared__ float kv_s[640];
    uint tid = threadIdx.x;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint ki = k_start; ki < k_end; ++ki) {
        ulong row_off = static_cast<ulong>(ki) * stride;
        for (uint d = tid; d < stride; d += 128u) {
            kv_s[d] = bf16_to_f32(__ldg(KvCache + row_off + d));
        }
        __syncthreads();

        if (active_head) {
            float dot = 0.0f;
            for (uint i = 0u; i < per_lane_kv; ++i) {
                uint d = lane + i * 32u;
                if (d < p.kv_lora_rank) dot = fmaf(q_kv[i], kv_s[d], dot);
            }
            for (uint i = 0u; i < per_lane_r; ++i) {
                uint d = lane + i * 32u;
                if (d < p.rope_dim) dot = fmaf(q_r[i], kv_s[p.kv_lora_rank + d], dot);
            }
            float s = simd_sum(dot) * p.scale;
            float m_new = (s > m_run) ? s : m_run;
            float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
            float w = expf(s - m_new);
            l_run = l_run * alpha + w;
            for (uint i = 0u; i < per_lane_kv; ++i) {
                uint d = lane + i * 32u;
                if (d < p.kv_lora_rank) o_acc[i] = fmaf(w, kv_s[d], o_acc[i] * alpha);
            }
            m_run = m_new;
        }
        __syncthreads();
    }

    if (active_head) {
        ulong po_off = (static_cast<ulong>(h) * p.num_splits + sp) * p.kv_lora_rank;
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        for (uint i = 0u; i < per_lane_kv; ++i) {
            uint d = lane + i * 32u;
            if (d < p.kv_lora_rank) PartialO[po_off + d] = o_acc[i] * inv_l;
        }
        if (lane == 0u) {
            PartialLse[static_cast<ulong>(h) * p.num_splits + sp] =
                (l_run > 0.0f) ? (m_run + logf(l_run)) : -INFINITY;
        }
    }
}

TENSA_KERNEL mla_decode_splitkv_pass2_bf16(
    TENSA_GRID_PARAM,
    const float* PartialO,
    const float* PartialLse,
    bf16_t* OutLatent,
    MlaAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint h = tgid.x;
    uint tid = threadIdx.x;
    if (h >= p.n_heads) return;

    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float lse = PartialLse[static_cast<ulong>(h) * p.num_splits + sp];
        if (lse > m_max) m_max = lse;
    }

    float denom = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float lse = PartialLse[static_cast<ulong>(h) * p.num_splits + sp];
        if (lse > -1e30f) denom += expf(lse - m_max);
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    for (uint d = tid; d < p.kv_lora_rank; d += 128u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            float lse = PartialLse[static_cast<ulong>(h) * p.num_splits + sp];
            if (lse > -1e30f) {
                float w = expf(lse - m_max) * inv_denom;
                acc = fmaf(
                    w,
                    PartialO[(static_cast<ulong>(h) * p.num_splits + sp) * p.kv_lora_rank + d],
                    acc
                );
            }
        }
        OutLatent[static_cast<ulong>(h) * p.kv_lora_rank + d] = f32_to_bf16(acc);
    }
}

TENSA_KERNEL mla_head_gate_bf16(
    TENSA_GRID_PARAM,
    bf16_t* Out,
    const bf16_t* Gate,
    MlaHeadGateParams p
) {
    uint3 gid = thread_position_in_grid();
    uint row = p.n_heads * p.head_dim;
    uint idx = gid.x;
    uint t = gid.y;
    if (idx >= row || t >= p.num_tokens) return;
    uint h = idx / p.head_dim;
    float s = tensa_sigmoid_f32(bf16_to_f32(Gate[static_cast<ulong>(t) * p.n_heads + h]));
    ulong off = static_cast<ulong>(t) * row + idx;
    Out[off] = f32_to_bf16(bf16_to_f32(Out[off]) * s);
}

TENSA_KERNEL mla_batched_head_proj_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* W,
    bf16_t* Out,
    MlaBatchedHeadProjParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint3 lid = thread_position_in_threadgroup();
    uint n = tgid.x * 4u + lid.y;
    uint h = tgid.y;
    uint t = tgid.z;
    if (h >= p.n_heads || t >= p.num_tokens) return;

    ulong x_off = (static_cast<ulong>(t) * p.n_heads + h) * p.k_in;
    __shared__ float xs[1024];
    bool use_sram = (p.k_in <= 1024u);
    if (use_sram) {
        uint tid = lid.y * 32u + lid.x;
        for (uint i = tid; i < p.k_in; i += 128u) {
            xs[i] = bf16_to_f32(X[x_off + i]);
        }
        __syncthreads();
    }
    if (n >= p.n_out) return;

    ulong w_off = (static_cast<ulong>(h) * p.n_out + n) * p.k_in;
    float acc = 0.0f;
    for (uint k = lid.x; k < p.k_in; k += 32u) {
        float xv = use_sram ? xs[k] : bf16_to_f32(X[x_off + k]);
        acc = fmaf(xv, bf16_to_f32(W[w_off + k]), acc);
    }
    float total = simd_sum(acc);
    if (lid.x == 0u) {
        Out[(static_cast<ulong>(t) * p.n_heads + h) * p.n_out + n] = f32_to_bf16(total);
    }
}

TENSA_KERNEL mla_split_2d_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Src,
    bf16_t* DstA,
    bf16_t* DstB,
    MlaSplit2dParams p
) {
    uint3 gid = thread_position_in_grid();
    uint col = gid.x;
    uint r = gid.y;
    uint total = p.dim_a + p.dim_b;
    if (col >= total || r >= p.num_rows) return;
    bf16_t val = Src[static_cast<ulong>(r) * total + col];
    if (col < p.dim_a) {
        DstA[static_cast<ulong>(r) * p.dim_a + col] = val;
    } else {
        DstB[static_cast<ulong>(r) * p.dim_b + (col - p.dim_a)] = val;
    }
}
