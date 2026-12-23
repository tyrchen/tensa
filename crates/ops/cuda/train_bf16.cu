// Shared NVIDIA CUDA BF16 / FP32 training backward & optimizer kernels for `tensa-ops`
// (`clade:DES-466`, Phase 1).
//
// 1:1 ABI and mathematical parity with `crates/ops/shaders/train_bf16.metal`.

#include "common.cuh"

struct GemmTrainParams {
    uint m;
    uint k;
    uint n;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct RmsNormBwdParams {
    uint s;
    uint d;
    uint has_weight;
    float eps;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct RopeBwdParams {
    uint s;
    uint heads;
    uint head_dim;
    uint _pad;
};

struct GatedSplitBwdParams {
    uint m;
    uint inter;
    uint _pad0;
    uint _pad1;
};

struct SdpaBwdParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint mask_mode;
    uint split_or_window;
    uint accumulate_kv;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ReadoutCeBwdParams {
    uint rows;
    uint vocab;
    uint mode;
    float softcap;
    float temperature;
    float emd_weight;
    uint _pad0;
    uint _pad1;
};

struct AdamWStepParams {
    uint count;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float grad_scale;
    float bc1;
    float bc2;
    uint zero_grad;
    uint sync_bf16;
    uint _pad;
};

// ============================================================================
// 1. General-Transpose BF16 GEMM (`NN` for dX, `TN -> F32` for dA / dB)
// ============================================================================

TENSA_KERNEL bf16_gemm_nn(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* y,
    const GemmTrainParams p
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    __shared__ float sA[BM][BK + 1u];
    __shared__ float sB[BK][BN + 1u];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    const uint tr = threadIdx.y;
    const uint tc = threadIdx.x;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint dr = 0u; dr < 2u; ++dr) {
            uint lr = tr * 2u + dr;
            uint gr = row0 + lr;
            uint gk = k0 + tc;
            sA[lr][tc] = (gr < p.m && gk < p.k)
                ? bf16_to_f32(__ldg(a + static_cast<ulong>(gr) * p.k + gk))
                : 0.0f;
        }
        for (uint dc = 0u; dc < 2u; ++dc) {
            uint lc = tc * 2u + dc;
            uint gk = k0 + tr;
            uint gc = col0 + lc;
            sB[tr][lc] = (gk < p.k && gc < p.n)
                ? bf16_to_f32(__ldg(b + static_cast<ulong>(gk) * p.n + gc))
                : 0.0f;
        }
        __syncthreads();

        uint r0 = tr * 2u;
        uint c0 = tc * 2u;
#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            float a0 = sA[r0][kk];
            float a1 = sA[r0 + 1u][kk];
            float b0 = sB[kk][c0];
            float b1 = sB[kk][c0 + 1u];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    float vals[2][2] = {{c00, c01}, {c10, c11}};
    for (uint dr = 0u; dr < 2u; ++dr) {
        uint gr = row0 + tr * 2u + dr;
        if (gr >= p.m) continue;
        for (uint dc = 0u; dc < 2u; ++dc) {
            uint gc = col0 + tc * 2u + dc;
            if (gc >= p.n) continue;
            ulong idx = static_cast<ulong>(gr) * p.n + gc;
            float out = p.alpha * vals[dr][dc];
            if (p.beta != 0.0f) {
                out = fmaf(p.beta, bf16_to_f32(y[idx]), out);
            }
            y[idx] = f32_to_bf16(out);
        }
    }
}

TENSA_KERNEL bf16_gemm_tn_f32(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    float* c,
    const GemmTrainParams p
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    __shared__ float sA[BK][BM + 1u];
    __shared__ float sB[BK][BN + 1u];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    const uint tr = threadIdx.y;
    const uint tc = threadIdx.x;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        uint gk = k0 + tr;
        for (uint dm = 0u; dm < 2u; ++dm) {
            uint lm = tc * 2u + dm;
            uint gm = row0 + lm;
            sA[tr][lm] = (gk < p.k && gm < p.m)
                ? bf16_to_f32(__ldg(a + static_cast<ulong>(gk) * p.m + gm))
                : 0.0f;
        }
        for (uint dn = 0u; dn < 2u; ++dn) {
            uint ln = tc * 2u + dn;
            uint gn = col0 + ln;
            sB[tr][ln] = (gk < p.k && gn < p.n)
                ? bf16_to_f32(__ldg(b + static_cast<ulong>(gk) * p.n + gn))
                : 0.0f;
        }
        __syncthreads();

        uint r0 = tr * 2u;
        uint c0 = tc * 2u;
#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            float a0 = sA[kk][r0];
            float a1 = sA[kk][r0 + 1u];
            float b0 = sB[kk][c0];
            float b1 = sB[kk][c0 + 1u];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    float vals[2][2] = {{c00, c01}, {c10, c11}};
    for (uint dr = 0u; dr < 2u; ++dr) {
        uint gm = row0 + tr * 2u + dr;
        if (gm >= p.m) continue;
        for (uint dc = 0u; dc < 2u; ++dc) {
            uint gn = col0 + tc * 2u + dc;
            if (gn >= p.n) continue;
            ulong idx = static_cast<ulong>(gm) * p.n + gn;
            float out = p.alpha * vals[dr][dc];
            if (p.beta != 0.0f) {
                out = fmaf(p.beta, c[idx], out);
            }
            c[idx] = out;
        }
    }
}

// ============================================================================
// 2. RMSNorm Backward (FP32 Reductions)
// ============================================================================

TENSA_KERNEL rmsnorm_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* dy,
    bf16_t* dx,
    const RmsNormBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint s = tgid.y;
    if (s >= p.s) return;
    const uint tid = thread_index_in_threadgroup();
    const ulong base = static_cast<ulong>(s) * p.d;

    float sq = 0.0f;
    float dot_dy_w_x = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float xv = bf16_to_f32(x[base + i]);
        float dyv = bf16_to_f32(dy[base + i]);
        float wv = (p.has_weight != 0u) ? bf16_to_f32(w[i]) : 1.0f;
        sq = fmaf(xv, xv, sq);
        dot_dy_w_x = fmaf(dyv * wv, xv, dot_dy_w_x);
    }

    __shared__ float sg_sq[8];
    __shared__ float sg_dot[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float s_sq = simd_sum(sq);
    float s_dot = simd_sum(dot_dy_w_x);
    if (lane == 0u) {
        sg_sq[sg] = s_sq;
        sg_dot[sg] = s_dot;
    }
    __syncthreads();

    __shared__ float inv_rms_s;
    __shared__ float coeff_s;
    if (sg == 0u) {
        float tot_sq = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
        float tot_dot = simd_sum((lane < 8u) ? sg_dot[lane] : 0.0f);
        if (lane == 0u) {
            float ir = rsqrtf(tot_sq / static_cast<float>(p.d) + p.eps);
            inv_rms_s = ir;
            coeff_s = (tot_dot / static_cast<float>(p.d)) * ir * ir;
        }
    }
    __syncthreads();

    const float ir = inv_rms_s;
    const float coeff = coeff_s;
    for (uint i = tid; i < p.d; i += 256u) {
        float xv = bf16_to_f32(x[base + i]);
        float dyv = bf16_to_f32(dy[base + i]);
        float wv = (p.has_weight != 0u) ? bf16_to_f32(w[i]) : 1.0f;
        float out = ir * (dyv * wv - coeff * xv);
        if (p.beta != 0.0f) {
            out = fmaf(p.beta, bf16_to_f32(dx[base + i]), out);
        }
        dx[base + i] = f32_to_bf16(out);
    }
}

// ============================================================================
// 3. Inverse Half-Split RoPE Backward
// ============================================================================

TENSA_KERNEL rope_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const uint* pos_ids,
    const float* cos_tbl,
    const float* sin_tbl,
    bf16_t* dx,
    const RopeBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = p.head_dim >> 1;
    const uint i = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    if (i >= half_d || h >= p.heads || s >= p.s) return;

    const uint pos = pos_ids[s];
    const float c = cos_tbl[static_cast<ulong>(pos) * half_d + i];
    const float sn = sin_tbl[static_cast<ulong>(pos) * half_d + i];
    const ulong base = (static_cast<ulong>(s) * p.heads + h) * p.head_dim;
    const float dy0 = bf16_to_f32(dy[base + i]);
    const float dy1 = bf16_to_f32(dy[base + half_d + i]);
    dx[base + i] = f32_to_bf16(fmaf(dy0, c, dy1 * sn));
    dx[base + half_d + i] = f32_to_bf16(fmaf(dy1, c, -dy0 * sn));
}

// ============================================================================
// 4. Split-GeGLU & Split-SwiGLU Backward
// ============================================================================

TENSA_KERNEL geglu_split_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate_up,
    const bf16_t* dy,
    bf16_t* d_gate_up,
    const GatedSplitBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint i = gid.x;
    const uint m = gid.y;
    if (i >= p.inter || m >= p.m) return;

    const ulong row2 = static_cast<ulong>(m) * p.inter * 2u;
    const float g = bf16_to_f32(gate_up[row2 + i]);
    const float u = bf16_to_f32(gate_up[row2 + p.inter + i]);
    const float dyv = bf16_to_f32(dy[static_cast<ulong>(m) * p.inter + i]);

    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K = 0.044715f;
    const float g2 = g * g;
    const float inner_raw = fmaf(K, g2 * g, g) * SQRT_2_OVER_PI;
    const float inner = fminf(fmaxf(inner_raw, -15.0f), 15.0f);
    const float t = tanhf(inner);
    const float gelu_val = 0.5f * g * (1.0f + t);
    const float sech2 = (inner_raw > -15.0f && inner_raw < 15.0f) ? (1.0f - t * t) : 0.0f;
    const float d_inner = SQRT_2_OVER_PI * fmaf(3.0f * K, g2, 1.0f);
    const float gelu_grad = 0.5f * (1.0f + t) + 0.5f * g * sech2 * d_inner;

    d_gate_up[row2 + i] = f32_to_bf16(dyv * u * gelu_grad);
    d_gate_up[row2 + p.inter + i] = f32_to_bf16(dyv * gelu_val);
}

TENSA_KERNEL swiglu_split_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate_up,
    const bf16_t* dy,
    bf16_t* d_gate_up,
    const GatedSplitBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint i = gid.x;
    const uint m = gid.y;
    if (i >= p.inter || m >= p.m) return;

    const ulong row2 = static_cast<ulong>(m) * p.inter * 2u;
    const float g = bf16_to_f32(gate_up[row2 + i]);
    const float u = bf16_to_f32(gate_up[row2 + p.inter + i]);
    const float dyv = bf16_to_f32(dy[static_cast<ulong>(m) * p.inter + i]);

    const float sig = (g >= -80.0f) ? (1.0f / (1.0f + expf(-g))) : 0.0f;
    const float silu_val = g * sig;
    const float silu_grad = sig * (1.0f + g * (1.0f - sig));

    d_gate_up[row2 + i] = f32_to_bf16(dyv * u * silu_grad);
    d_gate_up[row2 + p.inter + i] = f32_to_bf16(dyv * silu_val);
}

// ============================================================================
// 5. Two-Pass Atomic-Free FP32-Accumulated SDPA Backward
// ============================================================================

__device__ __forceinline__ uint2 tensa_sdpa_k_range(uint qi, const SdpaBwdParams& p) {
    if (p.mask_mode == 1u) {
        return make_uint2(0u, min(qi + 1u, p.kv_len));
    }
    if (p.mask_mode == 2u) {
        uint w = max(p.split_or_window, 1u);
        uint start = (qi + 1u > w) ? (qi + 1u - w) : 0u;
        return make_uint2(start, min(qi + 1u, p.kv_len));
    }
    if (p.mask_mode == 3u) {
        uint end = (p.split_or_window > 0u && qi < p.split_or_window)
            ? min(p.split_or_window, p.kv_len)
            : p.kv_len;
        return make_uint2(0u, end);
    }
    return make_uint2(0u, p.kv_len);
}

__device__ __forceinline__ uint2 tensa_sdpa_q_range(uint kj, const SdpaBwdParams& p) {
    if (p.mask_mode == 1u) {
        return make_uint2(min(kj, p.q_len), p.q_len);
    }
    if (p.mask_mode == 2u) {
        uint w = max(p.split_or_window, 1u);
        return make_uint2(min(kj, p.q_len), min(kj + w, p.q_len));
    }
    if (p.mask_mode == 3u) {
        uint start = (p.split_or_window > 0u && kj >= p.split_or_window)
            ? min(p.split_or_window, p.q_len)
            : 0u;
        return make_uint2(start, p.q_len);
    }
    return make_uint2(0u, p.q_len);
}

TENSA_KERNEL sdpa_bwd_dq_lse_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* o,
    const bf16_t* do_in,
    bf16_t* dq,
    float* lse_out,
    float* delta_out,
    const SdpaBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qi = tgid.y;
    const uint h = tgid.z;
    if (qi >= p.q_len || h >= p.n_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint hd = p.head_dim;
    const uint gqa_ratio = p.n_heads / p.kv_heads;
    const uint kvh = h / gqa_ratio;
    const ulong q_off = (static_cast<ulong>(qi) * p.n_heads + h) * hd;

    __shared__ float q_s[512];
    __shared__ float do_s[512];
    __shared__ float dq_s[512];
    __shared__ float sg_buf[8];
    __shared__ float sg_dp[8];
    __shared__ float shared_scalar;

    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    float d_dot = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float qv = bf16_to_f32(q[q_off + i]);
        float ov = bf16_to_f32(o[q_off + i]);
        float dov = bf16_to_f32(do_in[q_off + i]);
        q_s[i] = qv;
        do_s[i] = dov;
        dq_s[i] = 0.0f;
        d_dot = fmaf(dov, ov, d_dot);
    }
    float s_d = simd_sum(d_dot);
    if (lane == 0u) sg_buf[sg] = s_d;
    __syncthreads();
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) shared_scalar = tot;
    }
    __syncthreads();
    const float delta_val = shared_scalar;

    const uint2 kr = tensa_sdpa_k_range(qi, p);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint kj = kr.x; kj < kr.y; ++kj) {
        const ulong kv_off = (static_cast<ulong>(kj) * p.kv_heads + kvh) * hd;
        float dot_qk = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_qk = fmaf(q_s[i], bf16_to_f32(k[kv_off + i]), dot_qk);
        }
        float sq = simd_sum(dot_qk);
        if (lane == 0u) sg_buf[sg] = sq;
        __syncthreads();
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
            if (lane == 0u) shared_scalar = tot * p.scale;
        }
        __syncthreads();
        float score = shared_scalar;
        float m_new = (kj == kr.x) ? score : fmaxf(m_max, score);
        float alpha = (kj == kr.x) ? 0.0f : expf(m_max - m_new);
        l_sum = fmaf(l_sum, alpha, expf(score - m_new));
        m_max = m_new;
    }

    const float lse_val = (kr.y > kr.x) ? (m_max + logf(l_sum)) : 0.0f;
    if (tid == 0u) {
        const ulong stat_idx = static_cast<ulong>(qi) * p.n_heads + h;
        lse_out[stat_idx] = lse_val;
        delta_out[stat_idx] = delta_val;
    }

    for (uint kj = kr.x; kj < kr.y; ++kj) {
        const ulong kv_off = (static_cast<ulong>(kj) * p.kv_heads + kvh) * hd;
        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_qk = fmaf(q_s[i], bf16_to_f32(k[kv_off + i]), dot_qk);
            dot_dov = fmaf(do_s[i], bf16_to_f32(v[kv_off + i]), dot_dov);
        }
        float s1 = simd_sum(dot_qk);
        float s2 = simd_sum(dot_dov);
        if (lane == 0u) {
            sg_buf[sg] = s1;
            sg_dp[sg] = s2;
        }
        __syncthreads();
        if (sg == 0u) {
            float tot_qk = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
            float tot_dp = simd_sum((lane < 8u) ? sg_dp[lane] : 0.0f);
            if (lane == 0u) {
                float prob = expf(tot_qk * p.scale - lse_val);
                shared_scalar = prob * (tot_dp - delta_val) * p.scale;
            }
        }
        __syncthreads();
        const float ds = shared_scalar;
        for (uint i = tid; i < hd; i += 256u) {
            dq_s[i] = fmaf(ds, bf16_to_f32(k[kv_off + i]), dq_s[i]);
        }
    }

    for (uint i = tid; i < hd; i += 256u) {
        dq[q_off + i] = f32_to_bf16(dq_s[i]);
    }
}

TENSA_KERNEL sdpa_bwd_dkv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* do_in,
    const float* lse_in,
    const float* delta_in,
    float* dk_f32,
    float* dv_f32,
    const SdpaBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint kj = tgid.y;
    const uint kvh = tgid.z;
    if (kj >= p.kv_len || kvh >= p.kv_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint hd = p.head_dim;
    const uint gqa_ratio = p.n_heads / p.kv_heads;
    const uint h_start = kvh * gqa_ratio;
    const uint h_end = h_start + gqa_ratio;
    const ulong kv_off = (static_cast<ulong>(kj) * p.kv_heads + kvh) * hd;

    __shared__ float k_s[512];
    __shared__ float v_s[512];
    __shared__ float dk_s[512];
    __shared__ float dv_s[512];
    __shared__ float sg_qk[8];
    __shared__ float sg_dp[8];
    __shared__ float prob_s;
    __shared__ float ds_s;

    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    for (uint i = tid; i < hd; i += 256u) {
        k_s[i] = bf16_to_f32(k[kv_off + i]);
        v_s[i] = bf16_to_f32(v[kv_off + i]);
        dk_s[i] = 0.0f;
        dv_s[i] = 0.0f;
    }
    __syncthreads();

    const uint2 qr = tensa_sdpa_q_range(kj, p);
    for (uint h = h_start; h < h_end; ++h) {
        for (uint qi = qr.x; qi < qr.y; ++qi) {
            const ulong q_off = (static_cast<ulong>(qi) * p.n_heads + h) * hd;
            float dot_qk = 0.0f;
            float dot_dov = 0.0f;
            for (uint i = tid; i < hd; i += 256u) {
                dot_qk = fmaf(bf16_to_f32(q[q_off + i]), k_s[i], dot_qk);
                dot_dov = fmaf(bf16_to_f32(do_in[q_off + i]), v_s[i], dot_dov);
            }
            float s1 = simd_sum(dot_qk);
            float s2 = simd_sum(dot_dov);
            if (lane == 0u) {
                sg_qk[sg] = s1;
                sg_dp[sg] = s2;
            }
            __syncthreads();
            if (sg == 0u) {
                float tot_qk = simd_sum((lane < 8u) ? sg_qk[lane] : 0.0f);
                float tot_dp = simd_sum((lane < 8u) ? sg_dp[lane] : 0.0f);
                if (lane == 0u) {
                    const ulong stat_idx = static_cast<ulong>(qi) * p.n_heads + h;
                    float prob = expf(tot_qk * p.scale - lse_in[stat_idx]);
                    prob_s = prob;
                    ds_s = prob * (tot_dp - delta_in[stat_idx]) * p.scale;
                }
            }
            __syncthreads();
            const float prob = prob_s;
            const float ds = ds_s;
            for (uint i = tid; i < hd; i += 256u) {
                dv_s[i] = fmaf(prob, bf16_to_f32(do_in[q_off + i]), dv_s[i]);
                dk_s[i] = fmaf(ds, bf16_to_f32(q[q_off + i]), dk_s[i]);
            }
        }
    }

    for (uint i = tid; i < hd; i += 256u) {
        if (p.accumulate_kv != 0u) {
            dk_f32[kv_off + i] += dk_s[i];
            dv_f32[kv_off + i] += dv_s[i];
        } else {
            dk_f32[kv_off + i] = dk_s[i];
            dv_f32[kv_off + i] = dv_s[i];
        }
    }
}

// ============================================================================
// 6. Fused Softcapped Readout / CE / Linear / Score(CE+EMD^2) Backward
// ============================================================================

__device__ __forceinline__ float tensa_apply_softcap(float z, float c) {
    return (c > 0.0f) ? (tanhf(z / c) * c) : z;
}

__device__ __forceinline__ float tensa_softcap_deriv(float z, float c) {
    if (c <= 0.0f) return 1.0f;
    float t = tanhf(z / c);
    return 1.0f - t * t;
}

TENSA_KERNEL readout_ce_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* logits_raw,
    const uint* targets,
    const float* row_weights,
    bf16_t* d_logits_raw,
    float* loss_out,
    float* logprob_out,
    float* entropy_out,
    const ReadoutCeBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint r = tgid.y;
    if (r >= p.rows) return;

    const uint tid = thread_index_in_threadgroup();
    const ulong base = static_cast<ulong>(r) * p.vocab;
    const uint target = targets[r];
    const float rw = row_weights[r];
    const float inv_t = 1.0f / p.temperature;

    __shared__ float sg_buf[8];
    __shared__ float sg_ent[8];
    __shared__ float row_max_s;
    __shared__ float row_sum_s;
    __shared__ float row_ent_s;

    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    float local_max = -1e30f;
    for (uint j = tid; j < p.vocab; j += 256u) {
        float s = tensa_apply_softcap(bf16_to_f32(logits_raw[base + j]), p.softcap) * inv_t;
        local_max = fmaxf(local_max, s);
    }
    float sm = simd_max(local_max);
    if (lane == 0u) sg_buf[sg] = sm;
    __syncthreads();
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -1e30f);
        if (lane == 0u) row_max_s = m;
    }
    __syncthreads();
    const float rmax = row_max_s;

    float local_sum = 0.0f;
    float local_s_exp = 0.0f;
    for (uint j = tid; j < p.vocab; j += 256u) {
        float s = tensa_apply_softcap(bf16_to_f32(logits_raw[base + j]), p.softcap) * inv_t;
        float e = expf(s - rmax);
        local_sum += e;
        local_s_exp = fmaf(e, s - rmax, local_s_exp);
    }
    float ss = simd_sum(local_sum);
    float se = simd_sum(local_s_exp);
    if (lane == 0u) {
        sg_buf[sg] = ss;
        sg_ent[sg] = se;
    }
    __syncthreads();
    if (sg == 0u) {
        float tot_s = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        float tot_e = simd_sum((lane < 8u) ? sg_ent[lane] : 0.0f);
        if (lane == 0u) {
            row_sum_s = tot_s;
            row_ent_s = logf(tot_s) - tot_e / tot_s;
        }
    }
    __syncthreads();
    const float inv_sum = 1.0f / row_sum_s;
    const float lse = rmax + logf(row_sum_s);

    if (p.mode == 2u && p.vocab <= 256u) {
        __shared__ float probs_s[256];
        __shared__ float suffix_s[256];
        __shared__ float dot_ps_s;
        __shared__ float emd_loss_s;

        if (tid < p.vocab) {
            float s = tensa_apply_softcap(bf16_to_f32(logits_raw[base + tid]), p.softcap) * inv_t;
            probs_s[tid] = expf(s - rmax) * inv_sum;
        }
        __syncthreads();

        if (tid == 0u) {
            float cdf = 0.0f;
            float emd_sq = 0.0f;
            float g_cdf[256];
            for (uint j = 0u; j < p.vocab; ++j) {
                cdf += probs_s[j];
                float truth = (j >= target) ? 1.0f : 0.0f;
                float diff = cdf - truth;
                emd_sq += diff * diff;
                g_cdf[j] = (2.0f * p.emd_weight / static_cast<float>(p.vocab)) * diff;
            }
            float acc = 0.0f;
            float dot_ps = 0.0f;
            for (int j = static_cast<int>(p.vocab) - 1; j >= 0; --j) {
                acc += g_cdf[j];
                suffix_s[j] = acc;
                dot_ps = fmaf(probs_s[j], acc, dot_ps);
            }
            dot_ps_s = dot_ps;
            emd_loss_s = p.emd_weight * (emd_sq / static_cast<float>(p.vocab));
            float z_t = tensa_apply_softcap(bf16_to_f32(logits_raw[base + target]), p.softcap) * inv_t;
            float lp = z_t - lse;
            logprob_out[r] = lp;
            entropy_out[r] = row_ent_s;
            loss_out[r] = rw * (-lp + emd_loss_s);
        }
        __syncthreads();

        if (tid < p.vocab) {
            float z_raw = bf16_to_f32(logits_raw[base + tid]);
            float ind = (tid == target) ? 1.0f : 0.0f;
            float d_s = (probs_s[tid] - ind) + probs_s[tid] * (suffix_s[tid] - dot_ps_s);
            float d_z = rw * d_s * inv_t * tensa_softcap_deriv(z_raw, p.softcap);
            d_logits_raw[base + tid] = f32_to_bf16(d_z);
        }
        return;
    }

    const float sign = (p.mode == 1u) ? -1.0f : 1.0f;
    if (tid == 0u) {
        float z_t = tensa_apply_softcap(bf16_to_f32(logits_raw[base + target]), p.softcap) * inv_t;
        float lp = z_t - lse;
        logprob_out[r] = lp;
        entropy_out[r] = row_ent_s;
        loss_out[r] = (p.mode == 1u) ? (rw * lp) : (rw * (-lp));
    }

    for (uint j = tid; j < p.vocab; j += 256u) {
        float z_raw = bf16_to_f32(logits_raw[base + j]);
        float s = tensa_apply_softcap(z_raw, p.softcap) * inv_t;
        float prob = expf(s - rmax) * inv_sum;
        float ind = (j == target) ? 1.0f : 0.0f;
        float d_s = sign * rw * (prob - ind);
        float d_z = d_s * inv_t * tensa_softcap_deriv(z_raw, p.softcap);
        d_logits_raw[base + j] = f32_to_bf16(d_z);
    }
}

// ============================================================================
// 7. Fused FP32 AdamW Step (+ Optional Zero-Grad & BF16 Sync) + Grad Norm Sq
// ============================================================================

TENSA_KERNEL adamw_step_f32(
    TENSA_GRID_PARAM,
    float* param_f32,
    float* grad_f32,
    float* m_f32,
    float* v_f32,
    bf16_t* param_bf16,
    const AdamWStepParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    const float g = grad_f32[gid] * p.grad_scale;
    const float mi = fmaf(p.beta1, m_f32[gid], (1.0f - p.beta1) * g);
    const float vi = fmaf(p.beta2, v_f32[gid], (1.0f - p.beta2) * g * g);
    m_f32[gid] = mi;
    v_f32[gid] = vi;

    const float m_hat = mi / p.bc1;
    const float v_hat = vi / p.bc2;
    float w = param_f32[gid];
    if (p.weight_decay > 0.0f) {
        w -= p.lr * p.weight_decay * w;
    }
    w -= p.lr * m_hat / (sqrtf(v_hat) + p.eps);
    param_f32[gid] = w;

    if (p.zero_grad != 0u) {
        grad_f32[gid] = 0.0f;
    }
    if (p.sync_bf16 != 0u) {
        param_bf16[gid] = f32_to_bf16(w);
    }
}

TENSA_KERNEL grad_norm_sq_f32(
    TENSA_GRID_PARAM,
    const float* grad_f32,
    float* partial_sq,
    const uint count
) {
    const uint tid = thread_index_in_threadgroup();
    const uint tgid = threadgroup_position_in_grid().x;
    const uint num_tgs = gridDim.x;
    float acc = 0.0f;
    const uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < count; i += stride) {
        float g = grad_f32[i];
        acc = fmaf(g, g, acc);
    }
    __shared__ float sg_buf[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) partial_sq[tgid] = tot;
    }
}
