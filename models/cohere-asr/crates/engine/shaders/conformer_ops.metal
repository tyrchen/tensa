#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// FastConformer Subsampler (8x Conv2d) + Conformer Conv Module + Encoder Attn
// ============================================================================

/// Standard 2D Conv (layer 0 of subsampler):
/// Input: [1, T_in, F_in] (row-major [T_in, F_in]), Output: [C_out, T_out, F_out] (NCHW)
/// with k=3, s=2, p=1, SiLU activation, and zeroing for t_out >= valid_t_out.
kernel void subsampler_conv0_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],     // [C_out, 1, 3, 3]
    device const bfloat* bias [[buffer(2)]],  // [C_out]
    device bfloat* out [[buffer(3)]],         // [C_out, T_out, F_out]
    constant uint& t_in [[buffer(4)]],
    constant uint& f_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& t_out [[buffer(7)]],
    constant uint& f_out [[buffer(8)]],
    constant uint& valid_t_out [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint fo = gid.x;
    uint to = gid.y;
    uint co = gid.z;
    if (fo >= f_out || to >= t_out || co >= c_out) return;

    ulong out_idx = ((ulong)co * (ulong)t_out + (ulong)to) * (ulong)f_out + (ulong)fo;
    if (to >= valid_t_out) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    device const bfloat* w_c = w + (ulong)co * 9;
    float acc = float(bias[co]);
    int ti0 = int(to) * 2 - 1;
    int fi0 = int(fo) * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        int ti = ti0 + kt;
        if (ti < 0 || ti >= int(t_in)) continue;
        for (int kf = 0; kf < 3; ++kf) {
            int fi = fi0 + kf;
            if (fi < 0 || fi >= int(f_in)) continue;
            acc += float(x[(ulong)ti * (ulong)f_in + (ulong)fi]) * float(w_c[kt * 3 + kf]);
        }
    }
    // SiLU
    float y = acc / (1.0f + exp(-acc));
    out[out_idx] = bfloat(y);
}

/// Depthwise 2D Conv (subsampler layers 2 and 5):
/// Input: [C, T_in, F_in], Weight: [C, 1, 3, 3], Output: [C, T_out, F_out], k=3, s=2, p=1.
/// Zeroes t_out >= valid_t_out (matches NeMo masking after each Conv2d).
kernel void subsampler_dw_conv2d_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& t_in [[buffer(5)]],
    constant uint& f_in [[buffer(6)]],
    constant uint& t_out [[buffer(7)]],
    constant uint& f_out [[buffer(8)]],
    constant uint& valid_t_out [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint fo = gid.x;
    uint to = gid.y;
    uint c = gid.z;
    if (fo >= f_out || to >= t_out || c >= channels) return;

    ulong out_idx = ((ulong)c * (ulong)t_out + (ulong)to) * (ulong)f_out + (ulong)fo;
    if (to >= valid_t_out) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    device const bfloat* x_c = x + (ulong)c * (ulong)t_in * (ulong)f_in;
    device const bfloat* w_c = w + (ulong)c * 9;
    float acc = float(bias[c]);
    int ti0 = int(to) * 2 - 1;
    int fi0 = int(fo) * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        int ti = ti0 + kt;
        if (ti < 0 || ti >= int(t_in)) continue;
        for (int kf = 0; kf < 3; ++kf) {
            int fi = fi0 + kf;
            if (fi < 0 || fi >= int(f_in)) continue;
            acc += float(x_c[(ulong)ti * (ulong)f_in + (ulong)fi]) * float(w_c[kt * 3 + kf]);
        }
    }
    out[out_idx] = bfloat(acc);
}

/// Pointwise 1x1 2D Conv + SiLU + mask (subsampler layers 3 and 6):
/// Input: [C, T, F], Weight: [C, C, 1, 1], Output: [C, T, F].
kernel void subsampler_pw_conv2d_silu_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& t_dim [[buffer(5)]],
    constant uint& f_dim [[buffer(6)]],
    constant uint& valid_t [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint f = gid.x;
    uint t = gid.y;
    uint co = gid.z;
    if (f >= f_dim || t >= t_dim || co >= channels) return;

    ulong spatial = (ulong)t_dim * (ulong)f_dim;
    ulong tf = (ulong)t * (ulong)f_dim + (ulong)f;
    ulong out_idx = (ulong)co * spatial + tf;
    if (t >= valid_t) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    device const bfloat* w_row = w + (ulong)co * (ulong)channels;
    float acc = float(bias[co]);
    for (uint ci = 0; ci < channels; ++ci) {
        acc += float(x[(ulong)ci * spatial + tf]) * float(w_row[ci]);
    }
    float y = acc / (1.0f + exp(-acc));
    out[out_idx] = bfloat(y);
}

/// Transposes [C, T, F] -> [T, C * F] for `encoder.pre_encode.out` linear projection.
kernel void subsampler_flatten_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant uint& t_dim [[buffer(3)]],
    constant uint& f_dim [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint f = gid.x;
    uint c = gid.y;
    uint t = gid.z;
    if (f >= f_dim || c >= channels || t >= t_dim) return;

    ulong src_idx = ((ulong)c * (ulong)t_dim + (ulong)t) * (ulong)f_dim + (ulong)f;
    ulong dst_idx = ((ulong)t * (ulong)channels + (ulong)c) * (ulong)f_dim + (ulong)f;
    out[dst_idx] = x[src_idx];
}

/// GLU along channel dim (C = half of 2C) + zeroing padded frames `t >= valid_t`.
/// Input: [T, 2*C], Output: [T, C].
kernel void conformer_glu_mask_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint& t_dim [[buffer(2)]],
    constant uint& c_dim [[buffer(3)]],
    constant uint& valid_t [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= c_dim || t >= t_dim) return;

    ulong dst_idx = (ulong)t * (ulong)c_dim + (ulong)c;
    if (t >= valid_t) {
        out[dst_idx] = bfloat(0.0f);
        return;
    }
    ulong base = (ulong)t * (ulong)(2 * c_dim);
    float a = float(x[base + c]);
    float b = float(x[base + c_dim + c]);
    out[dst_idx] = bfloat(a / (1.0f + exp(-b)));
}

/// Depthwise 1D Conv (BatchNorm folded into weight & bias at load time) + SiLU.
/// Input: [T, C], Weight: [C, K], Bias: [C], Output: [T, C].
kernel void conformer_dw_conv1d_silu_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_dim [[buffer(4)]],
    constant uint& c_dim [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= c_dim || t >= t_dim) return;

    int pad = int(kernel_size / 2);
    device const bfloat* w_c = w + (ulong)c * (ulong)kernel_size;
    float acc = float(bias[c]);
    for (uint k = 0; k < kernel_size; ++k) {
        int ti = int(t) + int(k) - pad;
        if (ti < 0 || ti >= int(t_dim)) continue;
        acc += float(x[(ulong)ti * (ulong)c_dim + (ulong)c]) * float(w_c[k]);
    }
    float y = acc / (1.0f + exp(-acc));
    out[(ulong)t * (ulong)c_dim + (ulong)c] = bfloat(y);
}

/// Bidirectional online-softmax FlashAttention for FastConformer Encoder.
/// Q, K, V, O: [T, H, D]. Valid keys are [0 .. valid_t).
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1) (1 simdgroup per query (t, h)).
kernel void encoder_flash_attn_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_dim [[buffer(4)]],
    constant uint& valid_t [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint tq = tgid.y;
    if (h >= num_heads || tq >= t_dim) return;

    device const bfloat* q_ptr = q + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

    float scale = rsqrt(float(head_dim));

    // Cache Q slice in registers (head_dim <= 128 -> at most 4 elements per lane).
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_el = (head_dim + 31) / 32;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    uint kv_end = min(valid_t, t_dim);

    for (uint tk = 0; tk < kv_end; ++tk) {
        device const bfloat* k_ptr = k + ((ulong)tk * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
        device const bfloat* v_ptr = v + ((ulong)tk * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) {
                dot_qk += q_reg[j] * float(k_ptr[d]);
            }
        }
        dot_qk = simd_sum(dot_qk) * scale;

        float m_new = max(m_max, dot_qk);
        float alpha = exp(m_max - m_new);
        float beta = exp(dot_qk - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) {
                acc[j] = acc[j] * alpha + beta * float(v_ptr[d]);
            }
        }
    }

    float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        if (d < head_dim) {
            o_ptr[d] = bfloat(acc[j] * inv_l);
        }
    }
}

/// Fused QKV split + per-head QK RMSNorm + half-split RoPE for FastConformer Encoder.
/// Input: `qkv` [T, 3 * H * D], Outputs: `q_out`, `k_out`, `v_out` [T, H, D].
/// Grid: (3 * H, T, 1), Threadgroup: (32, 1, 1).
kernel void enc_qkv_split_norm_rope_bf16(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_out [[buffer(4)]],
    device bfloat* v_out [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& rope_theta [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_all = tgid.x;
    uint t = tgid.y;
    uint d_total = num_heads * head_dim;
    device const bfloat* row = qkv + (ulong)t * (ulong)(3u * d_total);

    if (h_all >= 2u * num_heads) {
        uint h = h_all - 2u * num_heads;
        if (h >= num_heads) return;
        device const bfloat* src = row + 2u * d_total + h * head_dim;
        device bfloat* dst = v_out + ((ulong)t * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
        for (uint d = lane; d < head_dim; d += 32u) {
            dst[d] = src[d];
        }
        return;
    }

    bool is_q = (h_all < num_heads);
    uint h = is_q ? h_all : (h_all - num_heads);
    device const bfloat* src = row + (is_q ? 0u : d_total) + h * head_dim;
    device const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;
    device bfloat* dst = (is_q ? q_out : k_out) + ((ulong)t * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        float v = float(src[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);

    uint half_d = head_dim >> 1;
    float pos = float(t);
    for (uint i = lane; i < half_d; i += 32u) {
        float x1 = float(bfloat(float(src[i]) * inv_rms)) * float(norm_w[i]);
        float x2 = float(bfloat(float(src[i + half_d]) * inv_rms)) * float(norm_w[i + half_d]);
        float inv_freq = pow(rope_theta, -float(2u * i) / float(head_dim));
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        dst[i] = bfloat(x1 * c - x2 * s);
        dst[i + half_d] = bfloat(x2 * c + x1 * s);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Tiled FlashAttention-2 for FastConformer Encoder using direct-device Metal 4 NAX matmul2d.
/// Q, K, V, O: [T, H, HD]. Valid keys are [0 .. valid_t).
/// Grid: (H, ceil(T / 32), 1), Threadgroup: (128, 1, 1).
template <uint HD>
static inline void encoder_flash_attn_nax_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device bfloat* out,
    uint t_dim,
    uint valid_t,
    uint num_heads,
    uint2 tgid,
    uint sg,
    uint lane,
    threadgroup float* sS,
    threadgroup bfloat* sP,
    threadgroup float* sAlpha,
    threadgroup float* sInvSum
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;

    uint h = tgid.x;
    uint q_base = tgid.y * BQ;
    if (h >= num_heads || q_base >= t_dim) return;

    uint q_lim = min(BQ, t_dim - q_base);
    uint kv_end = min(valid_t, t_dim);
    uint stride = num_heads * HD;
    float scale = rsqrt(float(HD));

    using DevBf16T = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T  = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(HD),
        false, true, true,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(HD), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto sT = mm_qk.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    auto oT = mm_pv.template get_destination_cooperative_tensor<TgBf16T, DevBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    device bfloat* q_ptr = const_cast<device bfloat*>(q) + size_t(q_base) * size_t(stride) + size_t(h * HD);
    auto tQ = DevBf16T(q_ptr, dextents<int, 2>(int(HD), int(q_lim)), array<int, 2>{1, int(stride)});
    auto tP = TgBf16T(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    float rmax[8];
    float rsum[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }
    uint sg_q0 = sg * 8u;

    for (uint k_base = 0u; k_base < kv_end; k_base += BK) {
        uint k_lim = min(BK, kv_end - k_base);
        device bfloat* k_ptr = const_cast<device bfloat*>(k) + size_t(k_base) * size_t(stride) + size_t(h * HD);
        device bfloat* v_ptr = const_cast<device bfloat*>(v) + size_t(k_base) * size_t(stride) + size_t(h * HD);
        auto tK = DevBf16T(k_ptr, dextents<int, 2>(int(HD), int(k_lim)), array<int, 2>{1, int(stride)});
        auto tV = DevBf16T(v_ptr, dextents<int, 2>(int(HD), int(k_lim)), array<int, 2>{1, int(stride)});

        mm_qk.run(tQ, tK, sT);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto coord = sT.get_multidimensional_index(i);
                sS[uint(coord[1]) * BK + uint(coord[0])] = sT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_q0 + r;
            float sc = (lane < k_lim) ? (sS[row * BK + lane] * scale) : -1e30f;
            float tile_max = simd_max(sc);
            float new_max = max(rmax[r], tile_max);
            float a = (k_base == 0u) ? 0.0f : exp(rmax[r] - new_max);
            float pv = (lane < k_lim) ? exp(sc - new_max) : 0.0f;
            float p_sum = simd_sum(pv);
            rsum[r] = fma(rsum[r], a, p_sum);
            rmax[r] = new_max;
            if (lane == 0u) sAlpha[row] = a;
            sP[row * BK + lane] = bfloat(pv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_base > 0u) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    auto coord = oT.get_multidimensional_index(i);
                    oT[i] *= sAlpha[uint(coord[1])];
                }
            }
        }
        mm_pv.run(tP, tV, oT);
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            sInvSum[sg_q0 + r] = (rsum[r] > 1e-20f) ? (1.0f / rsum[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* o_base = out + size_t(q_base) * size_t(stride) + size_t(h * HD);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto coord = oT.get_multidimensional_index(i);
            uint r = uint(coord[1]);
            uint d = uint(coord[0]);
            if (r < q_lim && d < HD) {
                o_base[size_t(r) * size_t(stride) + size_t(d)] = bfloat(oT[i] * sInvSum[r]);
            }
        }
    }
}

kernel void encoder_flash_attn_nax_d64_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_dim [[buffer(4)]],
    constant uint& valid_t [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[32u * 32u];
    threadgroup bfloat sP[32u * 32u];
    threadgroup float sAlpha[32u];
    threadgroup float sInvSum[32u];
    encoder_flash_attn_nax_impl<64u>(q, k, v, out, t_dim, valid_t, num_heads, tgid, sg, lane, sS, sP, sAlpha, sInvSum);
}

kernel void encoder_flash_attn_nax_d96_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_dim [[buffer(4)]],
    constant uint& valid_t [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[32u * 32u];
    threadgroup bfloat sP[32u * 32u];
    threadgroup float sAlpha[32u];
    threadgroup float sInvSum[32u];
    encoder_flash_attn_nax_impl<96u>(q, k, v, out, t_dim, valid_t, num_heads, tgid, sg, lane, sS, sP, sAlpha, sInvSum);
}

kernel void encoder_flash_attn_nax_d128_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_dim [[buffer(4)]],
    constant uint& valid_t [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[32u * 32u];
    threadgroup bfloat sP[32u * 32u];
    threadgroup float sAlpha[32u];
    threadgroup float sInvSum[32u];
    encoder_flash_attn_nax_impl<128u>(q, k, v, out, t_dim, valid_t, num_heads, tgid, sg, lane, sS, sP, sAlpha, sInvSum);
}
#endif

// ============================================================================
// Fused Batched Decoder QKV+QK-Norm+RoPE+KV Write & Devpos Causal GQA
// (QK-Norm, KV-write, host-pos GQA, Cross-Attn, Argmax, and Gather are routed
//  onto shared `tensa-ops` primitives.)
// ============================================================================

static inline void dec_qkv_split_norm_rope_kv_bf16_core(
    device const bfloat* qkv,
    device const bfloat* q_norm_w,
    device const bfloat* k_norm_w,
    device bfloat* q_out,
    device bfloat* k_cache,
    device bfloat* v_cache,
    uint seq_len,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint pos_offset,
    uint kv_cache_stride,
    uint batch_slot_offset,
    float rope_theta,
    float eps,
    uint2 tgid,
    uint lane
) {
    uint h_all = tgid.x;
    uint row = tgid.y;
    uint b = row / seq_len;
    uint t = row % seq_len;

    uint q_dim = num_q_heads * head_dim;
    uint kv_dim = num_kv_heads * head_dim;
    uint qkv_dim = q_dim + 2u * kv_dim;
    device const bfloat* qkv_row = qkv + (ulong)row * (ulong)qkv_dim;

    if (h_all >= num_q_heads + num_kv_heads) {
        uint hkv = h_all - num_q_heads - num_kv_heads;
        if (hkv >= num_kv_heads) return;
        ulong cache_pos = (ulong)(b + batch_slot_offset) * (ulong)kv_cache_stride + (ulong)(pos_offset + t);
        device const bfloat* src = qkv_row + q_dim + kv_dim + hkv * head_dim;
        device bfloat* dst = v_cache + (cache_pos * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;
        for (uint d = lane; d < head_dim; d += 32u) {
            dst[d] = src[d];
        }
        return;
    }

    bool is_q = (h_all < num_q_heads);
    uint h = is_q ? h_all : (h_all - num_q_heads);
    device const bfloat* src = qkv_row + (is_q ? (h * head_dim) : (q_dim + h * head_dim));
    device const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;
    device bfloat* dst;
    if (is_q) {
        dst = q_out + ((ulong)row * (ulong)num_q_heads + (ulong)h) * (ulong)head_dim;
    } else {
        ulong cache_pos = (ulong)(b + batch_slot_offset) * (ulong)kv_cache_stride + (ulong)(pos_offset + t);
        dst = k_cache + (cache_pos * (ulong)num_kv_heads + (ulong)h) * (ulong)head_dim;
    }

    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        float v = float(src[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);

    uint half_d = head_dim >> 1;
    float pos = float(pos_offset + t);
    for (uint i = lane; i < half_d; i += 32u) {
        float x1 = float(bfloat(float(src[i]) * inv_rms)) * float(norm_w[i]);
        float x2 = float(bfloat(float(src[i + half_d]) * inv_rms)) * float(norm_w[i + half_d]);
        float inv_freq = pow(rope_theta, -float(2u * i) / float(head_dim));
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        dst[i] = bfloat(x1 * c - x2 * s);
        dst[i + half_d] = bfloat(x2 * c + x1 * s);
    }
}

kernel void dec_qkv_split_norm_rope_kv_bf16(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]],
    device bfloat* v_cache [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& num_q_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant uint& pos_offset [[buffer(10)]],
    constant uint& kv_cache_stride [[buffer(11)]],
    constant uint& batch_slot_offset [[buffer(12)]],
    constant float& rope_theta [[buffer(13)]],
    constant float& eps [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    dec_qkv_split_norm_rope_kv_bf16_core(
        qkv, q_norm_w, k_norm_w, q_out, k_cache, v_cache, seq_len, num_q_heads, num_kv_heads,
        head_dim, pos_offset, kv_cache_stride, batch_slot_offset, rope_theta, eps, tgid, lane
    );
}

kernel void dec_qkv_split_norm_rope_kv_devpos_bf16(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]],
    device bfloat* v_cache [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& num_q_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    device const uint* pos_offset_dev [[buffer(10)]],
    constant uint& kv_cache_stride [[buffer(11)]],
    constant uint& batch_slot_offset [[buffer(12)]],
    constant float& rope_theta [[buffer(13)]],
    constant float& eps [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    dec_qkv_split_norm_rope_kv_bf16_core(
        qkv, q_norm_w, k_norm_w, q_out, k_cache, v_cache, seq_len, num_q_heads, num_kv_heads,
        head_dim, pos_offset_dev[0], kv_cache_stride, batch_slot_offset, rope_theta, eps, tgid, lane
    );
}

/// Graph-invariant 4-warp Split-KV Batched Causal GQA Self-Attention reading `pos_offset` from
/// device buffer `pos_offset_dev[0]` (zero scalar param updates across decode steps).
kernel void decoder_causal_gqa_batched_devpos_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_q [[buffer(4)]],
    device const uint* pos_offset_dev [[buffer(5)]],
    constant uint& kv_cache_stride [[buffer(6)]],
    constant uint& batch_slot_offset [[buffer(7)]],
    constant uint& num_q_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_acc[4 * 128];

    uint hq = tgid.x;
    uint row = tgid.y;
    if (hq >= num_q_heads) return;

    uint b = row / t_q;
    uint tq = row % t_q;
    uint group_size = num_q_heads / num_kv_heads;
    uint hkv = hq / group_size;

    device const bfloat* q_ptr = q + ((ulong)row * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)row * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;
    ulong batch_base = (ulong)(b + batch_slot_offset) * (ulong)kv_cache_stride;

    float scale = rsqrt(float(head_dim));
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint kv_len = pos_offset_dev[0] + tq + 1u;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    if (head_dim == 128u) {
        float4 qf = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + lane * 4u));
        float4 accf = float4(0.0f);
        for (uint tk = sg; tk < kv_len; tk += 4u) {
            ulong off = ((batch_base + (ulong)tk) * (ulong)num_kv_heads + (ulong)hkv) * 128ul + lane * 4u;
            float4 kf = float4(*reinterpret_cast<device const bfloat4*>(k_cache + off));
            float4 vf = float4(*reinterpret_cast<device const bfloat4*>(v_cache + off));
            float dot_qk = simd_sum(dot(qf, kf)) * scale;
            float m_new = max(m_max, dot_qk);
            float alpha = exp(m_max - m_new);
            float beta = exp(dot_qk - m_new);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
            accf = fma(accf, alpha, beta * vf);
        }
        acc[0] = accf.x; acc[1] = accf.y; acc[2] = accf.z; acc[3] = accf.w;
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        }
        for (uint tk = sg; tk < kv_len; tk += 4u) {
            ulong base = ((batch_base + (ulong)tk) * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;
            device const bfloat* k_ptr = k_cache + base;
            device const bfloat* v_ptr = v_cache + base;
            float dot_qk = 0.0f;
            for (uint j = 0u; j < n_el; ++j) {
                uint d = lane + j * 32u;
                if (d < head_dim) dot_qk = fma(q_reg[j], float(k_ptr[d]), dot_qk);
            }
            dot_qk = simd_sum(dot_qk) * scale;
            float m_new = max(m_max, dot_qk);
            float alpha = exp(m_max - m_new);
            float beta = exp(dot_qk - m_new);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
            for (uint j = 0u; j < n_el; ++j) {
                uint d = lane + j * 32u;
                if (d < head_dim) acc[j] = fma(acc[j], alpha, beta * float(v_ptr[d]));
            }
        }
    }

    if (lane == 0u) {
        s_m[sg] = m_max;
        s_l[sg] = l_sum;
    }
    if (head_dim == 128u) {
        *reinterpret_cast<threadgroup float4*>(s_acc + sg * 128u + lane * 4u) =
            float4(acc[0], acc[1], acc[2], acc[3]);
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            if (d < head_dim) s_acc[sg * 128u + d] = acc[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0u) return;
    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? exp(s_m[0] - gm) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? exp(s_m[1] - gm) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? exp(s_m[2] - gm) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? exp(s_m[3] - gm) : 0.0f;
    float gl = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
    float inv_l = (gl > 1e-20f) ? (1.0f / gl) : 0.0f;

    if (head_dim == 128u) {
        float4 o = w0 * (*reinterpret_cast<threadgroup float4*>(s_acc + 0u * 128u + lane * 4u))
                 + w1 * (*reinterpret_cast<threadgroup float4*>(s_acc + 1u * 128u + lane * 4u))
                 + w2 * (*reinterpret_cast<threadgroup float4*>(s_acc + 2u * 128u + lane * 4u))
                 + w3 * (*reinterpret_cast<threadgroup float4*>(s_acc + 3u * 128u + lane * 4u));
        *reinterpret_cast<device bfloat4*>(o_ptr + lane * 4u) = bfloat4(o * inv_l);
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            if (d < head_dim) {
                float o = w0 * s_acc[0u * 128u + d]
                        + w1 * s_acc[1u * 128u + d]
                        + w2 * s_acc[2u * 128u + d]
                        + w3 * s_acc[3u * 128u + d];
                o_ptr[d] = bfloat(o * inv_l);
            }
        }
    }
}

// ============================================================================
// FP32 Alignment Heads: CTC Word Timestamp Head + Dilated Word Boundary Head
// ============================================================================

static inline float exact_gelu(float x) {
    float z = x * 0.7071067811865475f;
    float sign = (z < 0.0f) ? -1.0f : 1.0f;
    float a = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_v = sign * (1.0f - poly * exp(-a * a));
    return 0.5f * x * (1.0f + erf_v);
}

/// Exact MaskedGroupNorm(num_groups=1) over [0 .. valid_t) x [0 .. C).
kernel void masked_groupnorm1_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& t_mel [[buffer(4)]],
    constant uint& valid_t [[buffer(5)]],
    constant uint& c_dim [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_sum[256];
    threadgroup float s_sq[256];

    ulong total_valid = (ulong)valid_t * (ulong)c_dim;
    float local_sum = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        local_sum += x[i];
    }
    s_sum[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = (total_valid > 0) ? (s_sum[0] / float(total_valid)) : 0.0f;

    float local_sq = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        float d = x[i] - mean;
        local_sq += d * d;
    }
    s_sq[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float var = (total_valid > 0) ? (s_sq[0] / float(total_valid)) : 0.0f;
    float inv_std = rsqrt(var + 1e-5f);

    ulong total_all = (ulong)t_mel * (ulong)c_dim;
    for (ulong i = tid; i < total_all; i += tg_size) {
        uint t = uint(i / c_dim);
        uint c = uint(i % c_dim);
        if (t >= valid_t) {
            out[i] = 0.0f;
        } else {
            out[i] = (x[i] - mean) * inv_std * float(weight[c]) + float(bias[c]);
        }
    }
}

/// Portable tiled simdgroup_float8x8 CTC head (`[T_enc, D_enc]` bf16 -> `[T_enc, V]` f32).
kernel void ctc_head_tiled_f32(
    device const bfloat* h [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& t_enc [[buffer(4)]],
    constant uint& d_enc [[buffer(5)]],
    constant uint& vocab [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, BK_PAD = 36u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= t_enc || col0 >= vocab) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;
    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < d_enc; k0 += BK) {
        for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;
            threadgroup float* da = sA + r * BK_PAD + c;
            threadgroup float* db = sB + r * BK_PAD + c;
            for (uint i = 0u; i < 4u; ++i) {
                uint gk = k0 + c + i;
                da[i] = (gr < t_enc && gk < d_enc) ? float(h[(ulong)gr * (ulong)d_enc + gk]) : 0.0f;
                db[i] = (gc < vocab && gk < d_enc) ? float(w[(ulong)gc * (ulong)d_enc + gk]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16u + 0u) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16u + 8u) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16u + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n * 16u + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < t_enc && gc < vocab) {
            out[(ulong)gr * (ulong)vocab + (ulong)gc] = sA[idx] + float(bias[gc]);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Direct-device Metal 4 NAX CTC head (`[T_enc, D_enc]` bf16 -> `[T_enc, V]` exact FP32).
kernel void ctc_head_nax_f32(
    device const bfloat* h [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& t_enc [[buffer(4)]],
    constant uint& d_enc [[buffer(5)]],
    constant uint& vocab [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= t_enc || col0 >= vocab) return;

    int m_rem = int(min(BM, t_enc - row0));
    int n_rem = int(min(BN, vocab - col0));

    using DevBf16T = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* h_base = const_cast<device bfloat*>(h) + size_t(row0) * size_t(d_enc);
    device bfloat* w_base = const_cast<device bfloat*>(w) + size_t(col0) * size_t(d_enc);
    for (uint k0 = 0u; k0 < d_enc; k0 += BK) {
        int k_rem = int(min(BK, d_enc - k0));
        auto tA = DevBf16T(h_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(d_enc)});
        auto tB = DevBf16T(w_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(d_enc)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < t_enc && gn < vocab) {
                out[size_t(gm) * size_t(vocab) + size_t(gn)] = cT[i] + float(bias[gn]);
            }
        }
    }
}
#endif

/// Precomputes `enc_proj[t_enc, c_align] = h18[t_enc, d_enc] @ enc_w[c_align, d_enc]^T + enc_b`.
kernel void boundary_enc_proj_f32(
    device const bfloat* h18 [[buffer(0)]],
    device const bfloat* enc_w [[buffer(1)]],
    device const bfloat* enc_b [[buffer(2)]],
    device float* enc_proj [[buffer(3)]],
    constant uint& t_enc [[buffer(4)]],
    constant uint& d_enc [[buffer(5)]],
    constant uint& c_align [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c = tgid.x;
    uint te = tgid.y;
    if (c >= c_align || te >= t_enc) return;

    device const bfloat* hr = h18 + (ulong)te * (ulong)d_enc;
    device const bfloat* wr = enc_w + (ulong)c * (ulong)d_enc;
    float acc = 0.0f;
    if ((d_enc & 3u) == 0u) {
        uint d4 = d_enc >> 2;
        for (uint i = lane; i < d4; i += 32u) {
            uint b = i << 2;
            float4 hv = float4(*reinterpret_cast<device const bfloat4*>(hr + b));
            float4 wv = float4(*reinterpret_cast<device const bfloat4*>(wr + b));
            acc += dot(hv, wv);
        }
    } else {
        for (uint d = lane; d < d_enc; d += 32u) {
            acc = fma(float(hr[d]), float(wr[d]), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        enc_proj[(ulong)te * (ulong)c_align + (ulong)c] = acc + float(enc_b[c]);
    }
}

/// Fast boundary projector using precomputed `enc_proj[t_enc, c_align]` + transposed `mel_w_t`.
kernel void boundary_projector_preproj_f32(
    device const float* enc_proj [[buffer(0)]],
    device const bfloat* sub [[buffer(1)]],
    device const float* mel [[buffer(2)]],
    device const bfloat* mel_w_t [[buffer(3)]],
    device const bfloat* mel_b [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& t_mel [[buffer(6)]],
    constant uint& t_enc [[buffer(7)]],
    constant uint& num_mel [[buffer(8)]],
    constant uint& c_align [[buffer(9)]],
    constant uint& sub_factor [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint tm = gid.y;
    if (c >= c_align || tm >= t_mel) return;

    uint te = tm / sub_factor;
    uint sf = tm % sub_factor;
    float enc_val = (te < t_enc)
        ? (enc_proj[(ulong)te * (ulong)c_align + (ulong)c] + float(sub[(ulong)sf * (ulong)c_align + (ulong)c]))
        : 0.0f;

    float mel_val = float(mel_b[c]);
    device const bfloat* mw_c = mel_w_t + (ulong)c * 5ul * (ulong)num_mel;
    uint m4 = num_mel >> 2;
    for (int k = 0; k < 5; ++k) {
        int ti = int(tm) + k - 2;
        if (ti < 0 || ti >= int(t_mel)) continue;
        device const float* mr = mel + (ulong)ti * (ulong)num_mel;
        device const bfloat* wk = mw_c + (ulong)k * (ulong)num_mel;
        for (uint i = 0u; i < m4; ++i) {
            uint b = i << 2;
            float4 mv = *reinterpret_cast<device const float4*>(mr + b);
            float4 wv = float4(*reinterpret_cast<device const bfloat4*>(wk + b));
            mel_val += dot(mv, wv);
        }
        for (uint m = m4 << 2; m < num_mel; ++m) {
            mel_val = fma(mr[m], float(wk[m]), mel_val);
        }
    }
    out[(ulong)tm * (ulong)c_align + (ulong)c] = enc_val + mel_val;
}

/// Vectorized dilated Conv1d + exact GELU reading transposed `w_t[C, 5, C]`.
kernel void boundary_dilated_conv_gelu_v4_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* w_t [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& t_mel [[buffer(4)]],
    constant uint& c_dim [[buffer(5)]],
    constant uint& dilation [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint tm = gid.y;
    if (co >= c_dim || tm >= t_mel) return;

    device const bfloat* w_co = w_t + (ulong)co * 5ul * (ulong)c_dim;
    float acc = float(bias[co]);
    int pad = int(2u * dilation);
    uint c4 = c_dim >> 2;
    for (int k = 0; k < 5; ++k) {
        int ti = int(tm) + k * int(dilation) - pad;
        if (ti < 0 || ti >= int(t_mel)) continue;
        device const float* xr = x + (ulong)ti * (ulong)c_dim;
        device const bfloat* wk = w_co + (ulong)k * (ulong)c_dim;
        for (uint i = 0u; i < c4; ++i) {
            uint b = i << 2;
            float4 xv = *reinterpret_cast<device const float4*>(xr + b);
            float4 wv = float4(*reinterpret_cast<device const bfloat4*>(wk + b));
            acc += dot(xv, wv);
        }
        for (uint ci = c4 << 2; ci < c_dim; ++ci) {
            acc = fma(xr[ci], float(wk[ci]), acc);
        }
    }
    out[(ulong)tm * (ulong)c_dim + (ulong)co] = exact_gelu(acc);
}

/// Vectorized pointwise 1x1 Conv1d (handles any `c_in >= 1` via vec4 + scalar tail).
kernel void boundary_pw_conv_v4_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& t_mel [[buffer(5)]],
    constant uint& valid_t [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& add_residual [[buffer(9)]],
    constant uint& apply_mask [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint tm = gid.y;
    if (co >= c_out || tm >= t_mel) return;

    ulong out_idx = (ulong)tm * (ulong)c_out + (ulong)co;
    if (apply_mask != 0u && tm >= valid_t) {
        out[out_idx] = 0.0f;
        return;
    }

    device const float* xr = x + (ulong)tm * (ulong)c_in;
    device const bfloat* wr = w + (ulong)co * (ulong)c_in;
    float acc = float(bias[co]);
    uint c4 = c_in >> 2;
    for (uint i = 0u; i < c4; ++i) {
        uint b = i << 2;
        float4 xv = *reinterpret_cast<device const float4*>(xr + b);
        float4 wv = float4(*reinterpret_cast<device const bfloat4*>(wr + b));
        acc += dot(xv, wv);
    }
    for (uint ci = c4 << 2; ci < c_in; ++ci) {
        acc = fma(xr[ci], float(wr[ci]), acc);
    }
    if (add_residual != 0u) {
        acc += residual[out_idx];
    }
    out[out_idx] = acc;
}
