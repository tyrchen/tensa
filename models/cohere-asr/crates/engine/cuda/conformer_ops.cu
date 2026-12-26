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

/// Per-head RMSNorm + standard half-split RoPE in-place on [T, H, D].
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1) (1 warp per (t, h)).
TENSA_KERNEL qk_norm_rope_bf16(
    TENSA_GRID_PARAM,
    bfloat* buf,
    const bfloat* norm_w,
    uint num_heads,
    uint head_dim,
    uint pos_offset,
    float rope_theta,
    float eps
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= num_heads) return;

    bfloat* ptr = buf + (static_cast<ulong>(t) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

    // 1. Per-head RMSNorm
    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        const float v = static_cast<float>(ptr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    // 2. Apply weight and half-split RoPE (pairs (i, i + half))
    const uint half_d = head_dim / 2u;
    const float pos = static_cast<float>(t + pos_offset);
    const float log_theta = logf(rope_theta);
    for (uint i = lane; i < half_d; i += 32u) {
        const float x1 = static_cast<float>(bfloat(static_cast<float>(ptr[i]) * inv_rms)) * static_cast<float>(norm_w[i]);
        const float x2 = static_cast<float>(bfloat(static_cast<float>(ptr[i + half_d]) * inv_rms)) * static_cast<float>(norm_w[i + half_d]);
        const float inv_freq = expf((-static_cast<float>(2u * i) / static_cast<float>(head_dim)) * log_theta);
        const float angle = pos * inv_freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        ptr[i] = bfloat(fmaf(x1, c, -x2 * s));
        ptr[i + half_d] = bfloat(fmaf(x2, c, x1 * s));
    }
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
