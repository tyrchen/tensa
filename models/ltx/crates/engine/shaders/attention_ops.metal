#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// LTX-2.5 Split-RoPE & Tiled FlashAttention (Self / Cross / GQA / Causal)
// Layout: Q[L_q, H_q, D], K[L_k, H_kv, D], V[L_k, H_kv, D], Out[L_q, H_q, D]
// ============================================================================

/// Applies LTX-2.5 Split-RoPE in-place to `x[L, H, D]` (BF16).
/// `cos_table` / `sin_table` have shape `[L, H * (D / 2)]` in FP32 (matching per-head split freqs).
/// For each head `h` and `k in [0..D/2)`:
///   `out[k]        = x[k] * cos - x[k + half] * sin`
///   `out[k + half] = x[k + half] * cos + x[k] * sin`
/// Grid: `(D/2, H, L)`.
kernel void apply_split_rope_bf16(
    device bfloat* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint k = gid.x;
    uint h = gid.y;
    uint l = gid.z;
    if (k >= half_d || h >= num_heads || l >= seq_len) return;

    ulong x_base = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    ulong f_idx = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)half_d + (ulong)k;

    float x0 = float(x[x_base + k]);
    float x1 = float(x[x_base + k + half_d]);
    float c = cos_table[f_idx];
    float s = sin_table[f_idx];

    x[x_base + k]          = bfloat(fma(x0, c, -x1 * s));
    x[x_base + k + half_d] = bfloat(fma(x1, c,  x0 * s));
}

/// Applies broadcast-across-heads Split-RoPE (Gemma 4 default & proportional RoPE) in-place
/// to `x[L, H, D]` (BF16). `cos_table` / `sin_table` have shape `[L, D/2]` (FP32).
/// Grid: `(D/2, H, L)`.
kernel void apply_shared_rope_bf16(
    device bfloat* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint k = gid.x;
    uint h = gid.y;
    uint l = gid.z;
    if (k >= half_d || h >= num_heads || l >= seq_len) return;

    ulong x_base = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    ulong f_idx = (ulong)l * (ulong)half_d + (ulong)k;

    float x0 = float(x[x_base + k]);
    float x1 = float(x[x_base + k + half_d]);
    float c = cos_table[f_idx];
    float s = sin_table[f_idx];

    x[x_base + k]          = bfloat(fma(x0, c, -x1 * s));
    x[x_base + k + half_d] = bfloat(fma(x1, c,  x0 * s));
}

/// Portable Metal 3 Online-Softmax FlashAttention (`L_q != L_k`, GQA/MHA, optional causal mask
/// and optional sliding window). Supports `head_dim <= 512` (covers Gemma 4 `global_head_dim=512`
/// and `head_dim=256` as well as LTX-2.5 `128`/`64`).
/// Grid: `(H_q, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void flash_sdpa_bf16_m3(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    constant uint& l_k [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant uint& is_causal [[buffer(10)]],
    constant uint& sliding_window [[buffer(11)]],
    constant uint& first_valid_k [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    if (head >= num_heads || q_pos >= l_q) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint k_limit = (is_causal != 0) ? min(l_k, q_pos + 1) : l_k;
    uint k_start = (is_causal != 0 && sliding_window > 0 && q_pos + 1 > sliding_window)
        ? (q_pos + 1 - sliding_window)
        : 0u;
    if (first_valid_k > k_start) {
        k_start = first_valid_k;
    }
    uint q_stride = num_heads * head_dim;
    uint kv_stride = num_kv_heads * head_dim;

    device const bfloat* q_ptr = q + (ulong)q_pos * (ulong)q_stride + (ulong)head * (ulong)head_dim;

    float q_reg[16];
    float acc[16];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    if (k_start < k_limit) {
        for (uint k_pos = k_start; k_pos < k_limit; ++k_pos) {
            ulong kv_off = (ulong)k_pos * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim;
            device const bfloat* k_ptr = k + kv_off;
            float dot_val = 0.0f;
            for (uint j = 0; j < n_iters; ++j) {
                uint d = j * 32 + lane;
                if (d < head_dim) {
                    dot_val = fma(q_reg[j], float(k_ptr[d]), dot_val);
                }
            }
            float score = simd_sum(dot_val) * scale;
            float new_max = max(running_max, score);
            float alpha = (k_pos == k_start) ? 0.0f : exp(running_max - new_max);
            float w = exp(score - new_max);
            running_sum = fma(running_sum, alpha, w);
            running_max = new_max;

            device const bfloat* v_ptr = v + kv_off;
            for (uint j = 0; j < n_iters; ++j) {
                uint d = j * 32 + lane;
                if (d < head_dim) {
                    acc[j] = fma(acc[j], alpha, w * float(v_ptr[d]));
                }
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device bfloat* out_ptr = out + (ulong)q_pos * (ulong)q_stride + (ulong)head * (ulong)head_dim;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = bfloat(acc[j] * inv_sum);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX Direct-Device FlashAttention-2 v3 (`BQ=32, BK=32`, specialized for `HD in {64, 128}`):
/// - Streams Q, K, V directly from Unified Memory via `DevBf16T` (`tensor_inline`), eliminating
///   the 16 KB `sQ`/`sKV` staging buffers and 2 threadgroup barriers per K-tile!
/// - Total threadgroup SRAM <= 6.4 KB (3x higher GPU core occupancy on Apple M5 Pro).
/// - Register-resident `oT` accumulator rescaled and written out directly without `sS` staging.
template <uint HD>
static inline void flash_sdpa_nax_direct_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device bfloat* out,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint num_kv_heads,
    float scale,
    uint is_causal,
    uint2 tgid,
    uint sgitg,
    uint lane,
    threadgroup float* sS,
    threadgroup bfloat* sP,
    threadgroup float* sAlpha,
    threadgroup float* sInvSum
) {
    constexpr uint BQ = 32u, BK = 32u;
    uint head = tgid.x;
    uint q_start = tgid.y * BQ;
    if (head >= num_heads || q_start >= l_q) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_lim = min(BQ, l_q - q_start);
    uint q_stride = num_heads * HD;
    uint kv_stride = num_kv_heads * HD;
    uint k_end = (is_causal != 0u) ? min(l_k, q_start + q_lim) : l_k;

    using DevBf16T = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T  = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(HD), false, true, true, matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(HD), int(BK), false, false, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto sT = mm_qk.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    auto oT = mm_pv.template get_destination_cooperative_tensor<TgBf16T, DevBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    device bfloat* q_ptr = const_cast<device bfloat*>(q) + size_t(q_start) * size_t(q_stride) + size_t(head * HD);
    auto tQ = DevBf16T(q_ptr, dextents<int, 2>(int(HD), int(q_lim)), array<int, 2>{1, int(q_stride)});
    auto tP = TgBf16T(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    float rmax[8];
    float rsum[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) { rmax[r] = -1e30f; rsum[r] = 0.0f; }
    uint sg_q0 = sgitg * 8u;

    for (uint k_start = 0u; k_start < k_end; k_start += BK) {
        uint k_lim = min(BK, k_end - k_start);
        device bfloat* k_ptr = const_cast<device bfloat*>(k) + size_t(k_start) * size_t(kv_stride) + size_t(kv_head * HD);
        device bfloat* v_ptr = const_cast<device bfloat*>(v) + size_t(k_start) * size_t(kv_stride) + size_t(kv_head * HD);
        auto tK = DevBf16T(k_ptr, dextents<int, 2>(int(HD), int(k_lim)), array<int, 2>{1, int(kv_stride)});
        auto tV = DevBf16T(v_ptr, dextents<int, 2>(int(HD), int(k_lim)), array<int, 2>{1, int(kv_stride)});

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
            uint gq = q_start + row;
            uint gk = k_start + lane;
            bool k_ok = (lane < k_lim) && (is_causal == 0u || gk <= gq);
            float sc = k_ok ? (sS[row * BK + lane] * scale) : -1e30f;
            float tile_max = simd_max(sc);
            float new_max = max(rmax[r], tile_max);
            float a = (k_start == 0u) ? 0.0f : exp(rmax[r] - new_max);
            float pv = k_ok ? exp(sc - new_max) : 0.0f;
            float p_sum = simd_sum(pv);
            rsum[r] = fma(rsum[r], a, p_sum);
            rmax[r] = new_max;
            if (lane == 0u) sAlpha[row] = a;
            sP[row * BK + lane] = bfloat(pv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_start > 0u) {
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

    device bfloat* o_base = out + size_t(q_start) * size_t(q_stride) + size_t(head * HD);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto coord = oT.get_multidimensional_index(i);
            uint r = uint(coord[1]);
            uint d = uint(coord[0]);
            if (r < q_lim && d < HD) {
                o_base[size_t(r) * size_t(q_stride) + size_t(d)] = bfloat(oT[i] * sInvSum[r]);
            }
        }
    }
}

/// Grid: `(H_q, ceil(L_q / 32), 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 simdgroups).
kernel void flash_sdpa_bf16_nax(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    constant uint& l_k [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant uint& is_causal [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float  sS[32u * 32u];
    threadgroup bfloat sP[32u * 32u];
    threadgroup float  sAlpha[32u];
    threadgroup float  sInvSum[32u];
    if (head_dim == 64u) {
        flash_sdpa_nax_direct_impl<64u>(q, k, v, out, l_q, l_k, num_heads, num_kv_heads, scale, is_causal, tgid, sgitg, lane, sS, sP, sAlpha, sInvSum);
    } else {
        flash_sdpa_nax_direct_impl<128u>(q, k, v, out, l_q, l_k, num_heads, num_kv_heads, scale, is_causal, tgid, sgitg, lane, sS, sP, sAlpha, sInvSum);
    }
}
#endif

/// LTX-2.5 Gated Attention modulation: `x[l, h, d] *= 2.0 * sigmoid(gate_logits[l, h])`.
kernel void apply_attn_gate_bf16(
    device bfloat* x [[buffer(0)]],
    device const bfloat* gate_logits [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint l = gid.z;
    if (d >= head_dim || h >= num_heads || l >= seq_len) return;
    float g = float(gate_logits[(ulong)l * (ulong)num_heads + (ulong)h]);
    float mult = 2.0f / (1.0f + exp(-g));
    ulong idx = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)head_dim + (ulong)d;
    x[idx] = bfloat(float(x[idx]) * mult);
}
