#include "common.cuh"

// ============================================================================
// FastConformer Subsampler (8x Conv2d) + Conformer Conv Module + Encoder Attn
// ============================================================================

/// Standard 2D Conv (layer 0 of subsampler):
/// Input: [1, T_in, F_in] (row-major [T_in, F_in]), Output: [C_out, T_out, F_out] (NCHW)
/// with k=3, s=2, p=1, SiLU activation, and zeroing for t_out >= valid_t_out.
TENSA_KERNEL subsampler_conv0_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    const bfloat* w,     // [C_out, 1, 3, 3]
    const bfloat* bias,  // [C_out]
    bfloat* out,         // [C_out, T_out, F_out]
    uint t_in,
    uint f_in,
    uint c_out,
    uint t_out,
    uint f_out,
    uint valid_t_out
) {
    const uint3 gid = thread_position_in_grid();
    const uint fo = gid.x;
    const uint to = gid.y;
    const uint co = gid.z;
    if (fo >= f_out || to >= t_out || co >= c_out) return;

    const ulong out_idx = (static_cast<ulong>(co) * static_cast<ulong>(t_out) + static_cast<ulong>(to)) * static_cast<ulong>(f_out) + static_cast<ulong>(fo);
    if (to >= valid_t_out) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    const bfloat* w_c = w + static_cast<ulong>(co) * 9u;
    float acc = static_cast<float>(bias[co]);
    const int ti0 = static_cast<int>(to) * 2 - 1;
    const int fi0 = static_cast<int>(fo) * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        const int ti = ti0 + kt;
        if (ti < 0 || ti >= static_cast<int>(t_in)) continue;
        for (int kf = 0; kf < 3; ++kf) {
            const int fi = fi0 + kf;
            if (fi < 0 || fi >= static_cast<int>(f_in)) continue;
            acc = fmaf(
                static_cast<float>(x[static_cast<ulong>(ti) * static_cast<ulong>(f_in) + static_cast<ulong>(fi)]),
                static_cast<float>(w_c[kt * 3 + kf]),
                acc
            );
        }
    }
    out[out_idx] = bfloat(tensa_silu_f32(acc));
}

/// Depthwise 2D Conv (subsampler layers 2 and 5):
/// Input: [C, T_in, F_in], Weight: [C, 1, 3, 3], Output: [C, T_out, F_out], k=3, s=2, p=1.
/// Zeroes t_out >= valid_t_out (matches NeMo masking after each Conv2d).
TENSA_KERNEL subsampler_dw_conv2d_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    const bfloat* w,
    const bfloat* bias,
    bfloat* out,
    uint channels,
    uint t_in,
    uint f_in,
    uint t_out,
    uint f_out,
    uint valid_t_out
) {
    const uint3 gid = thread_position_in_grid();
    const uint fo = gid.x;
    const uint to = gid.y;
    const uint c = gid.z;
    if (fo >= f_out || to >= t_out || c >= channels) return;

    const ulong out_idx = (static_cast<ulong>(c) * static_cast<ulong>(t_out) + static_cast<ulong>(to)) * static_cast<ulong>(f_out) + static_cast<ulong>(fo);
    if (to >= valid_t_out) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    const bfloat* x_c = x + static_cast<ulong>(c) * static_cast<ulong>(t_in) * static_cast<ulong>(f_in);
    const bfloat* w_c = w + static_cast<ulong>(c) * 9u;
    float acc = static_cast<float>(bias[c]);
    const int ti0 = static_cast<int>(to) * 2 - 1;
    const int fi0 = static_cast<int>(fo) * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        const int ti = ti0 + kt;
        if (ti < 0 || ti >= static_cast<int>(t_in)) continue;
        for (int kf = 0; kf < 3; ++kf) {
            const int fi = fi0 + kf;
            if (fi < 0 || fi >= static_cast<int>(f_in)) continue;
            acc = fmaf(
                static_cast<float>(x_c[static_cast<ulong>(ti) * static_cast<ulong>(f_in) + static_cast<ulong>(fi)]),
                static_cast<float>(w_c[kt * 3 + kf]),
                acc
            );
        }
    }
    out[out_idx] = bfloat(acc);
}

/// Pointwise 1x1 2D Conv + SiLU + mask (subsampler layers 3 and 6):
/// Input: [C, T, F], Weight: [C, C, 1, 1], Output: [C, T, F].
TENSA_KERNEL subsampler_pw_conv2d_silu_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    const bfloat* w,
    const bfloat* bias,
    bfloat* out,
    uint channels,
    uint t_dim,
    uint f_dim,
    uint valid_t
) {
    const uint3 gid = thread_position_in_grid();
    const uint f = gid.x;
    const uint t = gid.y;
    const uint co = gid.z;
    if (f >= f_dim || t >= t_dim || co >= channels) return;

    const ulong spatial = static_cast<ulong>(t_dim) * static_cast<ulong>(f_dim);
    const ulong tf = static_cast<ulong>(t) * static_cast<ulong>(f_dim) + static_cast<ulong>(f);
    const ulong out_idx = static_cast<ulong>(co) * spatial + tf;
    if (t >= valid_t) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    const bfloat* w_row = w + static_cast<ulong>(co) * static_cast<ulong>(channels);
    float acc = static_cast<float>(bias[co]);
    for (uint ci = 0; ci < channels; ++ci) {
        acc = fmaf(static_cast<float>(x[static_cast<ulong>(ci) * spatial + tf]), static_cast<float>(w_row[ci]), acc);
    }
    out[out_idx] = bfloat(tensa_silu_f32(acc));
}

/// Transposes [C, T, F] -> [T, C * F] for `encoder.pre_encode.out` linear projection.
TENSA_KERNEL subsampler_flatten_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    bfloat* out,
    uint channels,
    uint t_dim,
    uint f_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint f = gid.x;
    const uint c = gid.y;
    const uint t = gid.z;
    if (f >= f_dim || c >= channels || t >= t_dim) return;

    const ulong src_idx = (static_cast<ulong>(c) * static_cast<ulong>(t_dim) + static_cast<ulong>(t)) * static_cast<ulong>(f_dim) + static_cast<ulong>(f);
    const ulong dst_idx = (static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)) * static_cast<ulong>(f_dim) + static_cast<ulong>(f);
    out[dst_idx] = x[src_idx];
}

/// GLU along channel dim (C = half of 2C) + zeroing padded frames `t >= valid_t`.
/// Input: [T, 2*C], Output: [T, C].
TENSA_KERNEL conformer_glu_mask_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    bfloat* out,
    uint t_dim,
    uint c_dim,
    uint valid_t
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= c_dim || t >= t_dim) return;

    const ulong dst_idx = static_cast<ulong>(t) * static_cast<ulong>(c_dim) + static_cast<ulong>(c);
    if (t >= valid_t) {
        out[dst_idx] = bfloat(0.0f);
        return;
    }
    const ulong base = static_cast<ulong>(t) * static_cast<ulong>(2u * c_dim);
    const float a = static_cast<float>(x[base + c]);
    const float b = static_cast<float>(x[base + c_dim + c]);
    out[dst_idx] = bfloat(a * tensa_sigmoid_f32(b));
}

/// Depthwise 1D Conv (BatchNorm folded into weight & bias at load time) + SiLU.
/// Input: [T, C], Weight: [C, K], Bias: [C], Output: [T, C].
TENSA_KERNEL conformer_dw_conv1d_silu_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    const bfloat* w,
    const bfloat* bias,
    bfloat* out,
    uint t_dim,
    uint c_dim,
    uint kernel_size
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= c_dim || t >= t_dim) return;

    const int pad = static_cast<int>(kernel_size / 2u);
    const bfloat* w_c = w + static_cast<ulong>(c) * static_cast<ulong>(kernel_size);
    float acc = static_cast<float>(bias[c]);
    for (uint k = 0; k < kernel_size; ++k) {
        const int ti = static_cast<int>(t) + static_cast<int>(k) - pad;
        if (ti < 0 || ti >= static_cast<int>(t_dim)) continue;
        acc = fmaf(
            static_cast<float>(x[static_cast<ulong>(ti) * static_cast<ulong>(c_dim) + static_cast<ulong>(c)]),
            static_cast<float>(w_c[k]),
            acc
        );
    }
    out[static_cast<ulong>(t) * static_cast<ulong>(c_dim) + static_cast<ulong>(c)] = bfloat(tensa_silu_f32(acc));
}

/// Bidirectional online-softmax FlashAttention for FastConformer Encoder.
/// Q, K, V, O: [T, H, D]. Valid keys are [0 .. valid_t).
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1) (1 warp per query (t, h)).
TENSA_KERNEL encoder_flash_attn_bf16(
    TENSA_GRID_PARAM,
    const bfloat* q,
    const bfloat* k,
    const bfloat* v,
    bfloat* out,
    uint t_dim,
    uint valid_t,
    uint num_heads,
    uint head_dim
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h = tgid.x;
    const uint tq = tgid.y;
    if (h >= num_heads || tq >= t_dim) return;

    const bfloat* q_ptr = q + (static_cast<ulong>(tq) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    bfloat* o_ptr = out + (static_cast<ulong>(tq) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

    const float scale = rsqrtf(static_cast<float>(head_dim));

    // Cache Q slice in registers (head_dim <= 128 -> at most 4 elements per lane).
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n_el = (head_dim + 31u) / 32u;
    for (uint j = 0; j < n_el; ++j) {
        const uint d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? static_cast<float>(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const uint kv_end = (valid_t < t_dim) ? valid_t : t_dim;

    for (uint tk = 0; tk < kv_end; ++tk) {
        const bfloat* k_ptr = k + (static_cast<ulong>(tk) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
        const bfloat* v_ptr = v + (static_cast<ulong>(tk) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                dot_qk = fmaf(q_reg[j], static_cast<float>(k_ptr[d]), dot_qk);
            }
        }
        dot_qk = simd_sum(dot_qk) * scale;

        const float m_new = fmaxf(m_max, dot_qk);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot_qk - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                acc[j] = fmaf(acc[j], alpha, beta * static_cast<float>(v_ptr[d]));
            }
        }
    }

    const float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        const uint d = lane + j * 32u;
        if (d < head_dim) {
            o_ptr[d] = bfloat(acc[j] * inv_l);
        }
    }
}

/// Fused QKV split + per-head QK RMSNorm + half-split RoPE for FastConformer Encoder.
/// Input: `qkv` [T, 3 * H * D], Outputs: `q_out`, `k_out`, `v_out` [T, H, D].
/// Grid: (3 * H, T, 1), Block: (32, 1, 1).
TENSA_KERNEL enc_qkv_split_norm_rope_bf16(
    TENSA_GRID_PARAM,
    const bfloat* qkv,
    const bfloat* q_norm_w,
    const bfloat* k_norm_w,
    bfloat* q_out,
    bfloat* k_out,
    bfloat* v_out,
    uint num_heads,
    uint head_dim,
    float rope_theta,
    float eps
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h_all = tgid.x;
    const uint t = tgid.y;
    const uint d_total = num_heads * head_dim;
    const bfloat* row = qkv + static_cast<ulong>(t) * static_cast<ulong>(3u * d_total);

    if (h_all >= 2u * num_heads) {
        const uint h = h_all - 2u * num_heads;
        if (h >= num_heads) return;
        const bfloat* src = row + 2u * d_total + h * head_dim;
        bfloat* dst = v_out + (static_cast<ulong>(t) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
        for (uint d = lane; d < head_dim; d += 32u) {
            dst[d] = src[d];
        }
        return;
    }

    const bool is_q = (h_all < num_heads);
    const uint h = is_q ? h_all : (h_all - num_heads);
    const bfloat* src = row + (is_q ? 0u : d_total) + h * head_dim;
    const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;
    bfloat* dst = (is_q ? q_out : k_out) + (static_cast<ulong>(t) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        const float v = static_cast<float>(src[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    const uint half_d = head_dim >> 1;
    const float pos = static_cast<float>(t);
    const float log_theta = logf(rope_theta);
    for (uint i = lane; i < half_d; i += 32u) {
        const float x1 = static_cast<float>(bfloat(static_cast<float>(src[i]) * inv_rms)) * static_cast<float>(norm_w[i]);
        const float x2 = static_cast<float>(bfloat(static_cast<float>(src[i + half_d]) * inv_rms)) * static_cast<float>(norm_w[i + half_d]);
        const float inv_freq = expf((-static_cast<float>(2u * i) / static_cast<float>(head_dim)) * log_theta);
        const float angle = pos * inv_freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        dst[i] = bfloat(fmaf(x1, c, -x2 * s));
        dst[i + half_d] = bfloat(fmaf(x2, c, x1 * s));
    }
}

/// Tiled FlashAttention-2 for FastConformer Encoder on CUDA SM80+ BF16 Tensor Cores.
/// Supports any `head_dim` multiple of 16 up to 128 (`64`, `96`, `128`).
/// Q, K, V, O: [T, H, D]. Valid keys: [0 .. valid_t).
/// Grid: (H, ceil(T / 64), 1), Block: (128, 1, 1) (4 warps x 16 queries/warp = 64 queries/block).
TENSA_KERNEL_BOUNDS(128, 2) encoder_flash_attn_fa2_bf16(
    TENSA_GRID_PARAM,
    const bfloat* q,
    const bfloat* k,
    const bfloat* v,
    bfloat* out,
    uint t_dim,
    uint valid_t,
    uint num_heads,
    uint head_dim
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 32u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint h = tgid.x;
    const uint q_base = tgid.y * BQ;
    if (h >= num_heads || q_base >= t_dim) return;

    const uint stride = num_heads * head_dim;
    const uint kv_end = (valid_t < t_dim) ? valid_t : t_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Shared memory: sQ[64, 128] (16 KiB), sK[32, 128] (8 KiB), sV[32, 128] (8 KiB) = 32 KiB
    __shared__ ushort sQ[BQ * 128u];
    __shared__ ushort sK[BK * 128u];
    __shared__ ushort sV[BK * 128u];

    const uint d_tiles = head_dim >> 3;   // head_dim / 8 (<= 16)
    const uint k_tiles = head_dim >> 4;   // head_dim / 16 (<= 8)

    // Load Q tile [BQ, head_dim] into sQ
    for (uint idx = tid; idx < BQ * head_dim; idx += 128u) {
        const uint r = idx / head_dim;
        const uint d = idx % head_dim;
        const uint gq = q_base + r;
        sQ[r * 128u + d] = (gq < t_dim)
            ? reinterpret_cast<const ushort*>(q)[static_cast<ulong>(gq) * stride + h * head_dim + d]
            : 0u;
    }
    __syncthreads();

    const uint warp_q0 = sg * 16u;
    const uint g = lane >> 2;        // 0..7
    const uint t4 = lane & 3u;       // 0..3

    float o_acc[16][4];
#pragma unroll
    for (uint di = 0u; di < 16u; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }
    float m_row[2] = {-1e30f, -1e30f};
    float l_row[2] = {0.0f, 0.0f};

    for (uint k0 = 0u; k0 < kv_end; k0 += BK) {
        const uint k_lim = (k0 + BK <= kv_end) ? BK : (kv_end - k0);
        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            const uint r = idx / head_dim;
            const uint d = idx % head_dim;
            const uint gk = k0 + r;
            const ulong off = static_cast<ulong>(gk) * stride + h * head_dim + d;
            sK[r * 128u + d] = (r < k_lim) ? reinterpret_cast<const ushort*>(k)[off] : 0u;
            sV[r * 128u + d] = (r < k_lim) ? reinterpret_cast<const ushort*>(v)[off] : 0u;
        }
        __syncthreads();

        // S[16, 32] = Q[warp_q0..+16, head_dim] @ K[0..32, head_dim]^T via mma.m16n8k16
        float s_tile[4][4];
#pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            s_tile[ni][0] = 0.0f; s_tile[ni][1] = 0.0f; s_tile[ni][2] = 0.0f; s_tile[ni][3] = 0.0f;
        }
        for (uint kk = 0u; kk < k_tiles; ++kk) {
            const uint d0 = kk * 16u;
            const uint q_r0 = warp_q0 + g;
            const uint q_r1 = warp_q0 + g + 8u;
            uint a_reg[4];
            a_reg[0] = static_cast<uint>(sQ[q_r0 * 128u + d0 + 2u * t4])
                     | (static_cast<uint>(sQ[q_r0 * 128u + d0 + 2u * t4 + 1u]) << 16);
            a_reg[1] = static_cast<uint>(sQ[q_r1 * 128u + d0 + 2u * t4])
                     | (static_cast<uint>(sQ[q_r1 * 128u + d0 + 2u * t4 + 1u]) << 16);
            a_reg[2] = static_cast<uint>(sQ[q_r0 * 128u + d0 + 8u + 2u * t4])
                     | (static_cast<uint>(sQ[q_r0 * 128u + d0 + 8u + 2u * t4 + 1u]) << 16);
            a_reg[3] = static_cast<uint>(sQ[q_r1 * 128u + d0 + 8u + 2u * t4])
                     | (static_cast<uint>(sQ[q_r1 * 128u + d0 + 8u + 2u * t4 + 1u]) << 16);
#pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint k_r = ni * 8u + g;
                uint b_reg[2];
                b_reg[0] = static_cast<uint>(sK[k_r * 128u + d0 + 2u * t4])
                         | (static_cast<uint>(sK[k_r * 128u + d0 + 2u * t4 + 1u]) << 16);
                b_reg[1] = static_cast<uint>(sK[k_r * 128u + d0 + 8u + 2u * t4])
                         | (static_cast<uint>(sK[k_r * 128u + d0 + 8u + 2u * t4 + 1u]) << 16);
                tensa_mma_m16n8k16_bf16(s_tile[ni], a_reg, b_reg, s_tile[ni]);
            }
        }

        // Warp-local online softmax across the 4 lanes owning each row (group g)
        float row_max[2] = {-1e30f, -1e30f};
#pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            const uint k_c0 = ni * 8u + 2u * t4;
            const uint k_c1 = k_c0 + 1u;
            s_tile[ni][0] = (k_c0 < k_lim) ? (s_tile[ni][0] * scale) : -1e30f;
            s_tile[ni][1] = (k_c1 < k_lim) ? (s_tile[ni][1] * scale) : -1e30f;
            s_tile[ni][2] = (k_c0 < k_lim) ? (s_tile[ni][2] * scale) : -1e30f;
            s_tile[ni][3] = (k_c1 < k_lim) ? (s_tile[ni][3] * scale) : -1e30f;
            row_max[0] = fmaxf(row_max[0], fmaxf(s_tile[ni][0], s_tile[ni][1]));
            row_max[1] = fmaxf(row_max[1], fmaxf(s_tile[ni][2], s_tile[ni][3]));
        }
        row_max[0] = fmaxf(row_max[0], __shfl_xor_sync(0xffffffffu, row_max[0], 1));
        row_max[0] = fmaxf(row_max[0], __shfl_xor_sync(0xffffffffu, row_max[0], 2));
        row_max[1] = fmaxf(row_max[1], __shfl_xor_sync(0xffffffffu, row_max[1], 1));
        row_max[1] = fmaxf(row_max[1], __shfl_xor_sync(0xffffffffu, row_max[1], 2));

        const float m_new0 = fmaxf(m_row[0], row_max[0]);
        const float m_new1 = fmaxf(m_row[1], row_max[1]);
        const float a0 = (k0 == 0u) ? 0.0f : expf(m_row[0] - m_new0);
        const float a1 = (k0 == 0u) ? 0.0f : expf(m_row[1] - m_new1);
        if (k0 > 0u) {
            for (uint di = 0u; di < d_tiles; ++di) {
                o_acc[di][0] *= a0; o_acc[di][1] *= a0;
                o_acc[di][2] *= a1; o_acc[di][3] *= a1;
            }
        }

        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        uint p_reg[2][4];
#pragma unroll
        for (uint half_k = 0u; half_k < 2u; ++half_k) {
            const uint n0 = half_k * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = (n0 * 8u + 2u * t4 < k_lim) ? expf(s_tile[n0][0] - m_new0) : 0.0f;
            const float p01 = (n0 * 8u + 2u * t4 + 1u < k_lim) ? expf(s_tile[n0][1] - m_new0) : 0.0f;
            const float p02 = (n0 * 8u + 2u * t4 < k_lim) ? expf(s_tile[n0][2] - m_new1) : 0.0f;
            const float p03 = (n0 * 8u + 2u * t4 + 1u < k_lim) ? expf(s_tile[n0][3] - m_new1) : 0.0f;
            const float p10 = (n1 * 8u + 2u * t4 < k_lim) ? expf(s_tile[n1][0] - m_new0) : 0.0f;
            const float p11 = (n1 * 8u + 2u * t4 + 1u < k_lim) ? expf(s_tile[n1][1] - m_new0) : 0.0f;
            const float p12 = (n1 * 8u + 2u * t4 < k_lim) ? expf(s_tile[n1][2] - m_new1) : 0.0f;
            const float p13 = (n1 * 8u + 2u * t4 + 1u < k_lim) ? expf(s_tile[n1][3] - m_new1) : 0.0f;
            p_sum0 += (p00 + p01) + (p10 + p11);
            p_sum1 += (p02 + p03) + (p12 + p13);
            p_reg[half_k][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_reg[half_k][1] = tensa_f32x2_to_bf16x2(p02, p03);
            p_reg[half_k][2] = tensa_f32x2_to_bf16x2(p10, p11);
            p_reg[half_k][3] = tensa_f32x2_to_bf16x2(p12, p13);
        }
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
        l_row[0] = fmaf(l_row[0], a0, p_sum0);
        l_row[1] = fmaf(l_row[1], a1, p_sum1);
        m_row[0] = m_new0;
        m_row[1] = m_new1;

        // O[16, head_dim] += P[16, 32] @ V[32, head_dim] via mma.m16n8k16
        for (uint di = 0u; di < d_tiles; ++di) {
            const uint col = di * 8u + g;
#pragma unroll
            for (uint half_k = 0u; half_k < 2u; ++half_k) {
                const uint k_off = half_k * 16u;
                uint v_reg[2];
                v_reg[0] = static_cast<uint>(sV[(k_off + 2u * t4) * 128u + col])
                         | (static_cast<uint>(sV[(k_off + 2u * t4 + 1u) * 128u + col]) << 16);
                v_reg[1] = static_cast<uint>(sV[(k_off + 8u + 2u * t4) * 128u + col])
                         | (static_cast<uint>(sV[(k_off + 8u + 2u * t4 + 1u) * 128u + col]) << 16);
                tensa_mma_m16n8k16_bf16(o_acc[di], p_reg[half_k], v_reg, o_acc[di]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l_row[0] > 1e-20f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 1e-20f) ? (1.0f / l_row[1]) : 0.0f;
    const uint gq0 = q_base + warp_q0 + g;
    const uint gq1 = gq0 + 8u;
    for (uint di = 0u; di < d_tiles; ++di) {
        const uint d0 = di * 8u + 2u * t4;
        if (gq0 < t_dim) {
            bfloat* o0 = out + static_cast<ulong>(gq0) * stride + h * head_dim;
            o0[d0]      = bfloat(o_acc[di][0] * inv0);
            o0[d0 + 1u] = bfloat(o_acc[di][1] * inv0);
        }
        if (gq1 < t_dim) {
            bfloat* o1 = out + static_cast<ulong>(gq1) * stride + h * head_dim;
            o1[d0]      = bfloat(o_acc[di][2] * inv1);
            o1[d0 + 1u] = bfloat(o_acc[di][3] * inv1);
        }
    }
#else
    // Portable fallback for pre-SM80 GPUs
    for (uint r = sg; r < BQ; r += 4u) {
        const uint tq = q_base + r;
        if (tq >= t_dim) continue;
        const bfloat* q_ptr = q + static_cast<ulong>(tq) * stride + h * head_dim;
        bfloat* o_ptr = out + static_cast<ulong>(tq) * stride + h * head_dim;
        float q_reg[4];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            q_reg[j] = (d < head_dim) ? static_cast<float>(q_ptr[d]) : 0.0f;
        }
        float m_max = -1e30f, l_sum = 0.0f;
        for (uint tk = 0u; tk < kv_end; ++tk) {
            const bfloat* k_ptr = k + static_cast<ulong>(tk) * stride + h * head_dim;
            const bfloat* v_ptr = v + static_cast<ulong>(tk) * stride + h * head_dim;
            float dot_qk = 0.0f;
            for (uint j = 0u; j < n_el; ++j) {
                const uint d = lane + j * 32u;
                if (d < head_dim) dot_qk = fmaf(q_reg[j], static_cast<float>(k_ptr[d]), dot_qk);
            }
            dot_qk = simd_sum(dot_qk) * scale;
            const float m_new = fmaxf(m_max, dot_qk);
            const float a = expf(m_max - m_new), b = expf(dot_qk - m_new);
            l_sum = fmaf(l_sum, a, b);
            m_max = m_new;
            for (uint j = 0u; j < n_el; ++j) {
                const uint d = lane + j * 32u;
                if (d < head_dim) acc[j] = fmaf(acc[j], a, b * static_cast<float>(v_ptr[d]));
            }
        }
        const float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
        for (uint j = 0u; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) o_ptr[d] = bfloat(acc[j] * inv_l);
        }
    }
#endif
}

// ============================================================================
// Fused Batched Decoder QKV+QK-Norm+RoPE+KV Write & Devpos Causal GQA
// ============================================================================

static __device__ __forceinline__ void dec_qkv_split_norm_rope_kv_bf16_core(
    const bfloat* qkv,
    const bfloat* q_norm_w,
    const bfloat* k_norm_w,
    bfloat* q_out,
    bfloat* k_cache,
    bfloat* v_cache,
    uint seq_len,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint pos_offset,
    uint kv_cache_stride,
    uint batch_slot_offset,
    float rope_theta,
    float eps,
    uint3 tgid,
    uint lane
) {
    const uint h_all = tgid.x;
    const uint row = tgid.y;
    const uint b = row / seq_len;
    const uint t = row % seq_len;

    const uint q_dim = num_q_heads * head_dim;
    const uint kv_dim = num_kv_heads * head_dim;
    const uint qkv_dim = q_dim + 2u * kv_dim;
    const bfloat* qkv_row = qkv + static_cast<ulong>(row) * static_cast<ulong>(qkv_dim);

    if (h_all >= num_q_heads + num_kv_heads) {
        const uint hkv = h_all - num_q_heads - num_kv_heads;
        if (hkv >= num_kv_heads) return;
        const ulong cache_pos = static_cast<ulong>(b + batch_slot_offset) * static_cast<ulong>(kv_cache_stride)
                              + static_cast<ulong>(pos_offset + t);
        const bfloat* src = qkv_row + q_dim + kv_dim + hkv * head_dim;
        bfloat* dst = v_cache + (cache_pos * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(hkv)) * static_cast<ulong>(head_dim);
        for (uint d = lane; d < head_dim; d += 32u) {
            dst[d] = src[d];
        }
        return;
    }

    const bool is_q = (h_all < num_q_heads);
    const uint h = is_q ? h_all : (h_all - num_q_heads);
    const bfloat* src = qkv_row + (is_q ? (h * head_dim) : (q_dim + h * head_dim));
    const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;
    bfloat* dst;
    if (is_q) {
        dst = q_out + (static_cast<ulong>(row) * static_cast<ulong>(num_q_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    } else {
        const ulong cache_pos = static_cast<ulong>(b + batch_slot_offset) * static_cast<ulong>(kv_cache_stride)
                              + static_cast<ulong>(pos_offset + t);
        dst = k_cache + (cache_pos * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    }

    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        const float v = static_cast<float>(src[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    const uint half_d = head_dim >> 1;
    const float pos = static_cast<float>(pos_offset + t);
    const float log_theta = logf(rope_theta);
    for (uint i = lane; i < half_d; i += 32u) {
        const float x1 = static_cast<float>(bfloat(static_cast<float>(src[i]) * inv_rms)) * static_cast<float>(norm_w[i]);
        const float x2 = static_cast<float>(bfloat(static_cast<float>(src[i + half_d]) * inv_rms)) * static_cast<float>(norm_w[i + half_d]);
        const float inv_freq = expf((-static_cast<float>(2u * i) / static_cast<float>(head_dim)) * log_theta);
        const float angle = pos * inv_freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        dst[i] = bfloat(fmaf(x1, c, -x2 * s));
        dst[i + half_d] = bfloat(fmaf(x2, c, x1 * s));
    }
}

TENSA_KERNEL dec_qkv_split_norm_rope_kv_bf16(
    TENSA_GRID_PARAM,
    const bfloat* qkv,
    const bfloat* q_norm_w,
    const bfloat* k_norm_w,
    bfloat* q_out,
    bfloat* k_cache,
    bfloat* v_cache,
    uint seq_len,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint pos_offset,
    uint kv_cache_stride,
    uint batch_slot_offset,
    float rope_theta,
    float eps
) {
    dec_qkv_split_norm_rope_kv_bf16_core(
        qkv, q_norm_w, k_norm_w, q_out, k_cache, v_cache, seq_len, num_q_heads, num_kv_heads,
        head_dim, pos_offset, kv_cache_stride, batch_slot_offset, rope_theta, eps,
        threadgroup_position_in_grid(), thread_index_in_simdgroup()
    );
}

TENSA_KERNEL dec_qkv_split_norm_rope_kv_devpos_bf16(
    TENSA_GRID_PARAM,
    const bfloat* qkv,
    const bfloat* q_norm_w,
    const bfloat* k_norm_w,
    bfloat* q_out,
    bfloat* k_cache,
    bfloat* v_cache,
    uint seq_len,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    const uint* pos_offset_dev,
    uint kv_cache_stride,
    uint batch_slot_offset,
    float rope_theta,
    float eps
) {
    dec_qkv_split_norm_rope_kv_bf16_core(
        qkv, q_norm_w, k_norm_w, q_out, k_cache, v_cache, seq_len, num_q_heads, num_kv_heads,
        head_dim, pos_offset_dev[0], kv_cache_stride, batch_slot_offset, rope_theta, eps,
        threadgroup_position_in_grid(), thread_index_in_simdgroup()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) decoder_causal_gqa_batched_devpos_bf16(
    TENSA_GRID_PARAM,
    const bfloat* q,
    const bfloat* k_cache,
    const bfloat* v_cache,
    bfloat* out,
    uint t_q,
    const uint* pos_offset_dev,
    uint kv_cache_stride,
    uint batch_slot_offset,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint hq = tgid.x;
    const uint row = tgid.y;
    if (hq >= num_q_heads) return;

    const uint b = row / t_q;
    const uint tq = row % t_q;
    const uint group_size = num_q_heads / num_kv_heads;
    const uint hkv = hq / group_size;

    const bfloat* q_ptr = q + (static_cast<ulong>(row) * static_cast<ulong>(num_q_heads) + static_cast<ulong>(hq)) * static_cast<ulong>(head_dim);
    bfloat* o_ptr = out + (static_cast<ulong>(row) * static_cast<ulong>(num_q_heads) + static_cast<ulong>(hq)) * static_cast<ulong>(head_dim);
    const ulong batch_base = static_cast<ulong>(b + batch_slot_offset) * static_cast<ulong>(kv_cache_stride);

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint kv_len = pos_offset_dev[0] + tq + 1u;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    if (head_dim == 128u) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr + lane * 4u));
        const float q0 = bf16_to_f32(qv.x & 0xffffu), q1 = bf16_to_f32(qv.x >> 16);
        const float q2 = bf16_to_f32(qv.y & 0xffffu), q3 = bf16_to_f32(qv.y >> 16);
        for (uint tk = sg; tk < kv_len; tk += 4u) {
            const ulong off = ((batch_base + static_cast<ulong>(tk)) * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(hkv)) * 128ul + lane * 4u;
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_cache + off));
            const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_cache + off));
            float dot_qk = fmaf(q0, bf16_to_f32(kv.x & 0xffffu),
                           fmaf(q1, bf16_to_f32(kv.x >> 16),
                           fmaf(q2, bf16_to_f32(kv.y & 0xffffu),
                                q3 * bf16_to_f32(kv.y >> 16))));
            dot_qk = simd_sum(dot_qk) * scale;
            const float m_new = fmaxf(m_max, dot_qk);
            const float alpha = expf(m_max - m_new);
            const float beta = expf(dot_qk - m_new);
            l_sum = fmaf(l_sum, alpha, beta);
            m_max = m_new;
            acc[0] = fmaf(acc[0], alpha, beta * bf16_to_f32(vv.x & 0xffffu));
            acc[1] = fmaf(acc[1], alpha, beta * bf16_to_f32(vv.x >> 16));
            acc[2] = fmaf(acc[2], alpha, beta * bf16_to_f32(vv.y & 0xffffu));
            acc[3] = fmaf(acc[3], alpha, beta * bf16_to_f32(vv.y >> 16));
        }
    } else {
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            q_reg[j] = (d < head_dim) ? static_cast<float>(q_ptr[d]) : 0.0f;
        }
        for (uint tk = sg; tk < kv_len; tk += 4u) {
            const ulong base = ((batch_base + static_cast<ulong>(tk)) * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(hkv)) * static_cast<ulong>(head_dim);
            const bfloat* k_ptr = k_cache + base;
            const bfloat* v_ptr = v_cache + base;
            float dot_qk = 0.0f;
            for (uint j = 0u; j < n_el; ++j) {
                const uint d = lane + j * 32u;
                if (d < head_dim) dot_qk = fmaf(q_reg[j], static_cast<float>(k_ptr[d]), dot_qk);
            }
            dot_qk = simd_sum(dot_qk) * scale;
            const float m_new = fmaxf(m_max, dot_qk);
            const float alpha = expf(m_max - m_new);
            const float beta = expf(dot_qk - m_new);
            l_sum = fmaf(l_sum, alpha, beta);
            m_max = m_new;
            for (uint j = 0u; j < n_el; ++j) {
                const uint d = lane + j * 32u;
                if (d < head_dim) acc[j] = fmaf(acc[j], alpha, beta * static_cast<float>(v_ptr[d]));
            }
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4 * 128];
    if (lane == 0u) {
        s_m[sg] = m_max;
        s_l[sg] = l_sum;
    }
    if (head_dim == 128u) {
        s_acc[sg * 128u + lane * 4u + 0u] = acc[0];
        s_acc[sg * 128u + lane * 4u + 1u] = acc[1];
        s_acc[sg * 128u + lane * 4u + 2u] = acc[2];
        s_acc[sg * 128u + lane * 4u + 3u] = acc[3];
    } else {
        const uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) s_acc[sg * 128u + d] = acc[j];
        }
    }
    __syncthreads();

    if (sg != 0u) return;
    const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - gm) : 0.0f;
    const float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - gm) : 0.0f;
    const float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - gm) : 0.0f;
    const float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - gm) : 0.0f;
    const float gl = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
    const float inv_l = (gl > 1e-20f) ? (1.0f / gl) : 0.0f;

    if (head_dim == 128u) {
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = lane * 4u + k;
            const float o = w0 * s_acc[0u * 128u + d]
                          + w1 * s_acc[1u * 128u + d]
                          + w2 * s_acc[2u * 128u + d]
                          + w3 * s_acc[3u * 128u + d];
            o_ptr[d] = bfloat(o * inv_l);
        }
    } else {
        const uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                const float o = w0 * s_acc[0u * 128u + d]
                              + w1 * s_acc[1u * 128u + d]
                              + w2 * s_acc[2u * 128u + d]
                              + w3 * s_acc[3u * 128u + d];
                o_ptr[d] = bfloat(o * inv_l);
            }
        }
    }
}

// ============================================================================
// FP32 Alignment Heads: SM80 TC CTC Head + Pre-projected Boundary Head
// ============================================================================

TENSA_KERNEL masked_groupnorm1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* weight,
    const bfloat* bias,
    float* out,
    uint t_mel,
    uint valid_t,
    uint c_dim
) {
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];

    const ulong total_valid = static_cast<ulong>(valid_t) * static_cast<ulong>(c_dim);
    float local_sum = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        local_sum += x[i];
    }
    s_sum[tid] = local_sum;
    __syncthreads();
    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    const float mean = (total_valid > 0u) ? (s_sum[0] / static_cast<float>(total_valid)) : 0.0f;

    float local_sq = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        const float d = x[i] - mean;
        local_sq = fmaf(d, d, local_sq);
    }
    s_sq[tid] = local_sq;
    __syncthreads();
    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        __syncthreads();
    }
    const float var = (total_valid > 0u) ? (s_sq[0] / static_cast<float>(total_valid)) : 0.0f;
    const float inv_std = rsqrtf(var + 1e-5f);

    const ulong total_all = static_cast<ulong>(t_mel) * static_cast<ulong>(c_dim);
    for (ulong i = tid; i < total_all; i += tg_size) {
        const uint t = static_cast<uint>(i / c_dim);
        const uint c = static_cast<uint>(i % c_dim);
        if (t >= valid_t) {
            out[i] = 0.0f;
        } else {
            out[i] = fmaf((x[i] - mean) * inv_std, static_cast<float>(weight[c]), static_cast<float>(bias[c]));
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) ctc_head_tiled_f32(
    TENSA_GRID_PARAM,
    const bfloat* h,
    const bfloat* w,
    const bfloat* bias,
    float* out,
    uint t_enc,
    uint d_enc,
    uint vocab
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= t_enc || col0 >= vocab) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ ushort sA[BM * BK];
    __shared__ ushort sB[BN * BK];

    const uint warp_m = (sg >> 1) * 16u;
    const uint warp_n = (sg & 1u) * 32u;
    const uint g = lane >> 2;
    const uint t4 = lane & 3u;

    float c[4][4];
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        c[ni][0] = 0.0f; c[ni][1] = 0.0f; c[ni][2] = 0.0f; c[ni][3] = 0.0f;
    }

    for (uint k0 = 0u; k0 < d_enc; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            const uint r = idx >> 5;
            const uint k = idx & 31u;
            const uint gr = row0 + r;
            const uint gk = k0 + k;
            sA[idx] = (gr < t_enc && gk < d_enc)
                ? reinterpret_cast<const ushort*>(h)[static_cast<ulong>(gr) * d_enc + gk]
                : 0u;
        }
        for (uint idx = tid; idx < BN * BK; idx += 128u) {
            const uint r = idx >> 5;
            const uint k = idx & 31u;
            const uint gc = col0 + r;
            const uint gk = k0 + k;
            sB[idx] = (gc < vocab && gk < d_enc)
                ? reinterpret_cast<const ushort*>(w)[static_cast<ulong>(gc) * d_enc + gk]
                : 0u;
        }
        __syncthreads();

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint ko = ks * 16u;
            const uint ar0 = warp_m + g;
            const uint ar1 = warp_m + g + 8u;
            uint a_reg[4];
            a_reg[0] = static_cast<uint>(sA[ar0 * BK + ko + 2u * t4])
                     | (static_cast<uint>(sA[ar0 * BK + ko + 2u * t4 + 1u]) << 16);
            a_reg[1] = static_cast<uint>(sA[ar1 * BK + ko + 2u * t4])
                     | (static_cast<uint>(sA[ar1 * BK + ko + 2u * t4 + 1u]) << 16);
            a_reg[2] = static_cast<uint>(sA[ar0 * BK + ko + 8u + 2u * t4])
                     | (static_cast<uint>(sA[ar0 * BK + ko + 8u + 2u * t4 + 1u]) << 16);
            a_reg[3] = static_cast<uint>(sA[ar1 * BK + ko + 8u + 2u * t4])
                     | (static_cast<uint>(sA[ar1 * BK + ko + 8u + 2u * t4 + 1u]) << 16);
#pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint br = warp_n + ni * 8u + g;
                uint b_reg[2];
                b_reg[0] = static_cast<uint>(sB[br * BK + ko + 2u * t4])
                         | (static_cast<uint>(sB[br * BK + ko + 2u * t4 + 1u]) << 16);
                b_reg[1] = static_cast<uint>(sB[br * BK + ko + 8u + 2u * t4])
                         | (static_cast<uint>(sB[br * BK + ko + 8u + 2u * t4 + 1u]) << 16);
                tensa_mma_m16n8k16_bf16(c[ni], a_reg, b_reg, c[ni]);
            }
        }
        __syncthreads();
    }

    const uint gm0 = row0 + warp_m + g;
    const uint gm1 = gm0 + 8u;
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint gn0 = col0 + warp_n + ni * 8u + 2u * t4;
        const uint gn1 = gn0 + 1u;
        if (gm0 < t_enc && gn0 < vocab) out[static_cast<ulong>(gm0) * vocab + gn0] = c[ni][0] + static_cast<float>(bias[gn0]);
        if (gm0 < t_enc && gn1 < vocab) out[static_cast<ulong>(gm0) * vocab + gn1] = c[ni][1] + static_cast<float>(bias[gn1]);
        if (gm1 < t_enc && gn0 < vocab) out[static_cast<ulong>(gm1) * vocab + gn0] = c[ni][2] + static_cast<float>(bias[gn0]);
        if (gm1 < t_enc && gn1 < vocab) out[static_cast<ulong>(gm1) * vocab + gn1] = c[ni][3] + static_cast<float>(bias[gn1]);
    }
#else
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx / BN;
        const uint col = idx % BN;
        const uint gr = row0 + r;
        const uint gc = col0 + col;
        if (gr >= t_enc || gc >= vocab) continue;
        float acc = static_cast<float>(bias[gc]);
        const bfloat* hr = h + static_cast<ulong>(gr) * d_enc;
        const bfloat* wr = w + static_cast<ulong>(gc) * d_enc;
        for (uint k = 0u; k < d_enc; ++k) {
            acc = fmaf(static_cast<float>(hr[k]), static_cast<float>(wr[k]), acc);
        }
        out[static_cast<ulong>(gr) * vocab + gc] = acc;
    }
#endif
}

TENSA_KERNEL boundary_enc_proj_f32(
    TENSA_GRID_PARAM,
    const bfloat* h18,
    const bfloat* enc_w,
    const bfloat* enc_b,
    float* enc_proj,
    uint t_enc,
    uint d_enc,
    uint c_align
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint c = tgid.x;
    const uint te = tgid.y;
    if (c >= c_align || te >= t_enc) return;

    const bfloat* hr = h18 + static_cast<ulong>(te) * static_cast<ulong>(d_enc);
    const bfloat* wr = enc_w + static_cast<ulong>(c) * static_cast<ulong>(d_enc);
    float acc = 0.0f;
    for (uint d = lane; d < d_enc; d += 32u) {
        acc = fmaf(static_cast<float>(hr[d]), static_cast<float>(wr[d]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        enc_proj[static_cast<ulong>(te) * static_cast<ulong>(c_align) + static_cast<ulong>(c)] =
            acc + static_cast<float>(enc_b[c]);
    }
}

TENSA_KERNEL boundary_projector_preproj_f32(
    TENSA_GRID_PARAM,
    const float* enc_proj,
    const bfloat* sub,
    const float* mel,
    const bfloat* mel_w_t,
    const bfloat* mel_b,
    float* out,
    uint t_mel,
    uint t_enc,
    uint num_mel,
    uint c_align,
    uint sub_factor
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint tm = gid.y;
    if (c >= c_align || tm >= t_mel) return;

    const uint te = tm / sub_factor;
    const uint sf = tm % sub_factor;
    const float enc_val = (te < t_enc)
        ? (enc_proj[static_cast<ulong>(te) * static_cast<ulong>(c_align) + static_cast<ulong>(c)]
           + static_cast<float>(sub[static_cast<ulong>(sf) * static_cast<ulong>(c_align) + static_cast<ulong>(c)]))
        : 0.0f;

    float mel_val = static_cast<float>(mel_b[c]);
    const bfloat* mw_c = mel_w_t + static_cast<ulong>(c) * 5ul * static_cast<ulong>(num_mel);
    const uint m4 = num_mel >> 2;
    for (int k = 0; k < 5; ++k) {
        const int ti = static_cast<int>(tm) + k - 2;
        if (ti < 0 || ti >= static_cast<int>(t_mel)) continue;
        const float* mr = mel + static_cast<ulong>(ti) * static_cast<ulong>(num_mel);
        const bfloat* wk = mw_c + static_cast<ulong>(k) * static_cast<ulong>(num_mel);
        for (uint i = 0u; i < m4; ++i) {
            const uint b = i << 2;
            const float4 mv = *reinterpret_cast<const float4*>(mr + b);
            const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wk + b));
            mel_val = fmaf(mv.x, bf16_to_f32(wv.x & 0xffffu),
                      fmaf(mv.y, bf16_to_f32(wv.x >> 16),
                      fmaf(mv.z, bf16_to_f32(wv.y & 0xffffu),
                      fmaf(mv.w, bf16_to_f32(wv.y >> 16), mel_val))));
        }
        for (uint m = m4 << 2; m < num_mel; ++m) {
            mel_val = fmaf(mr[m], static_cast<float>(wk[m]), mel_val);
        }
    }
    out[static_cast<ulong>(tm) * static_cast<ulong>(c_align) + static_cast<ulong>(c)] = enc_val + mel_val;
}

TENSA_KERNEL boundary_dilated_conv_gelu_v4_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* w_t,
    const bfloat* bias,
    float* out,
    uint t_mel,
    uint c_dim,
    uint dilation
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint tm = gid.y;
    if (co >= c_dim || tm >= t_mel) return;

    const bfloat* w_co = w_t + static_cast<ulong>(co) * 5ul * static_cast<ulong>(c_dim);
    float acc = static_cast<float>(bias[co]);
    const int pad = static_cast<int>(2u * dilation);
    const uint c4 = c_dim >> 2;
    for (int k = 0; k < 5; ++k) {
        const int ti = static_cast<int>(tm) + k * static_cast<int>(dilation) - pad;
        if (ti < 0 || ti >= static_cast<int>(t_mel)) continue;
        const float* xr = x + static_cast<ulong>(ti) * static_cast<ulong>(c_dim);
        const bfloat* wk = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_dim);
        for (uint i = 0u; i < c4; ++i) {
            const uint b = i << 2;
            const float4 xv = *reinterpret_cast<const float4*>(xr + b);
            const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wk + b));
            acc = fmaf(xv.x, bf16_to_f32(wv.x & 0xffffu),
                  fmaf(xv.y, bf16_to_f32(wv.x >> 16),
                  fmaf(xv.z, bf16_to_f32(wv.y & 0xffffu),
                  fmaf(xv.w, bf16_to_f32(wv.y >> 16), acc))));
        }
        for (uint ci = c4 << 2; ci < c_dim; ++ci) {
            acc = fmaf(xr[ci], static_cast<float>(wk[ci]), acc);
        }
    }
    out[static_cast<ulong>(tm) * static_cast<ulong>(c_dim) + static_cast<ulong>(co)] = tensa_gelu_exact_f32(acc);
}

TENSA_KERNEL boundary_pw_conv_v4_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* w,
    const bfloat* bias,
    const float* residual,
    float* out,
    uint t_mel,
    uint valid_t,
    uint c_in,
    uint c_out,
    uint add_residual,
    uint apply_mask
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint tm = gid.y;
    if (co >= c_out || tm >= t_mel) return;

    const ulong out_idx = static_cast<ulong>(tm) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
    if (apply_mask != 0u && tm >= valid_t) {
        out[out_idx] = 0.0f;
        return;
    }

    const float* xr = x + static_cast<ulong>(tm) * static_cast<ulong>(c_in);
    const bfloat* wr = w + static_cast<ulong>(co) * static_cast<ulong>(c_in);
    float acc = static_cast<float>(bias[co]);
    const uint c4 = c_in >> 2;
    for (uint i = 0u; i < c4; ++i) {
        const uint b = i << 2;
        const float4 xv = *reinterpret_cast<const float4*>(xr + b);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wr + b));
        acc = fmaf(xv.x, bf16_to_f32(wv.x & 0xffffu),
              fmaf(xv.y, bf16_to_f32(wv.x >> 16),
              fmaf(xv.z, bf16_to_f32(wv.y & 0xffffu),
              fmaf(xv.w, bf16_to_f32(wv.y >> 16), acc))));
    }
    for (uint ci = c4 << 2; ci < c_in; ++ci) {
        acc = fmaf(xr[ci], static_cast<float>(wr[ci]), acc);
    }
    if (add_residual != 0u) {
        acc += residual[out_idx];
    }
    out[out_idx] = acc;
}
