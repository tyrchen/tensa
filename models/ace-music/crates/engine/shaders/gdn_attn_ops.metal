#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Gated Delta Net (GDN), Causal Depthwise Conv1d + SiLU, Partial NeoX RoPE,
// KV Cache Write, and GQA Online-Softmax FlashAttention (`clade:DES-438`).
// ============================================================================

inline float safe_silu_gdn(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + exp(-x)));
}

inline float safe_sigmoid_gdn(float x) {
    if (x >= 0.0f) {
        float z = exp(-x);
        return 1.0f / (1.0f + z);
    }
    float z = exp(x);
    return z / (1.0f + z);
}

/// Causal depthwise Conv1d (`kernel_size <= 8`, typically 4) + SiLU activation on `x[T, C]` (BF16).
/// - `conv_state[K-1, C]` holds the prior `K-1` pre-conv rows (used when `has_state != 0`).
/// - When `update_state != 0`, updates `conv_state` with the final `K-1` pre-conv rows.
/// - When `reverse != 0` (DiT odd-indexed GDN layers), scans `x` in reverse time order (`T-1..0`)
///   and writes output in reversed order (zero-padded at the start of the reversed sequence).
/// Grid: `(C, 1, 1)`.
kernel void causal_depthwise_conv1d_silu_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* conv_state [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant uint& has_state [[buffer(7)]],
    constant uint& update_state [[buffer(8)]],
    constant uint& reverse [[buffer(9)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= channels) return;
    uint state_len = kernel_size - 1u;

    // Load weights for this channel into registers (K <= 8).
    float w[8];
    for (uint k = 0u; k < kernel_size; ++k) {
        w[k] = float(weight[(ulong)c * (ulong)kernel_size + (ulong)k]);
    }

    // Ring window of the previous (K-1) pre-conv inputs.
    float hist[8];
    for (uint i = 0u; i < state_len; ++i) {
        hist[i] = (has_state != 0u && reverse == 0u)
            ? float(conv_state[(ulong)i * (ulong)channels + (ulong)c])
            : 0.0f;
    }

    for (uint t = 0u; t < seq_len; ++t) {
        uint src_t = (reverse != 0u) ? (seq_len - 1u - t) : t;
        float cur = float(x[(ulong)src_t * (ulong)channels + (ulong)c]);

        float acc = 0.0f;
        for (uint k = 0u; k < state_len; ++k) {
            acc = fma(hist[k], w[k], acc);
        }
        acc = fma(cur, w[state_len], acc);

        // SiLU in FP32 with overflow guard
        out[(ulong)t * (ulong)channels + (ulong)c] = bfloat(safe_silu_gdn(acc));

        // Shift history window
        for (uint k = 0u; k + 1u < state_len; ++k) {
            hist[k] = hist[k + 1u];
        }
        if (state_len > 0u) {
            hist[state_len - 1u] = cur;
        }
    }

    if (update_state != 0u && reverse == 0u) {
        for (uint i = 0u; i < state_len; ++i) {
            conv_state[(ulong)i * (ulong)channels + (ulong)c] = bfloat(hist[i]);
        }
    }
}

/// Parallel 2D causal depthwise Conv1d + SiLU for stateless multi-token sequences (DiT GDN layers,
/// `has_state == 0 && update_state == 0`). Eliminates the `O(T)` serial loop per channel.
/// Grid: `(C, T, 1)`.
kernel void causal_depthwise_conv1d_silu_parallel_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& kernel_size [[buffer(5)]],
    constant uint& reverse [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= seq_len) return;
    uint state_len = kernel_size - 1u;
    ulong w_base = (ulong)c * (ulong)kernel_size;
    float acc = 0.0f;
    for (uint k = 0u; k < kernel_size; ++k) {
        int logic_t = int(t) + int(k) - int(state_len);
        if (logic_t >= 0) {
            uint src_t = (reverse != 0u) ? (seq_len - 1u - uint(logic_t)) : uint(logic_t);
            acc = fma(float(x[(ulong)src_t * (ulong)channels + (ulong)c]), float(weight[w_base + k]), acc);
        }
    }
    out[(ulong)t * (ulong)channels + (ulong)c] = bfloat(safe_silu_gdn(acc));
}

static inline void partial_rope_bf16_core(
    device bfloat* x,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    uint rotary_dim,
    uint pos_offset,
    float rope_theta,
    uint3 gid
) {
    uint half_r = rotary_dim >> 1;
    uint k = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (k >= half_r || h >= num_heads || t >= seq_len) return;

    float exp_arg = -float(2u * k) / float(rotary_dim);
    float inv_freq = pow(rope_theta, exp_arg);
    float angle = float(pos_offset + t) * inv_freq;
    float c = cos(angle);
    float s = sin(angle);

    ulong base = ((ulong)t * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    float x0 = float(x[base + k]);
    float x1 = float(x[base + k + half_r]);
    x[base + k] = bfloat(fma(x0, c, -x1 * s));
    x[base + k + half_r] = bfloat(fma(x1, c, x0 * s));
}

/// Partial NeoX (half-split) RoPE in-place on `x[seq_len, num_heads, head_dim]` (BF16).
/// Rotates leading `rotary_dim` dimensions (`64` for Qwen3.5, `256` for DSpark), leaves the rest
/// unchanged. Computes frequencies in FP32 (`theta = 1e7`).
/// Grid: `(rotary_dim / 2, num_heads, seq_len)`.
kernel void partial_rope_bf16(
    device bfloat* x [[buffer(0)]],
    constant uint& seq_len [[buffer(1)]],
    constant uint& num_heads [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& rotary_dim [[buffer(4)]],
    constant uint& pos_offset [[buffer(5)]],
    constant float& rope_theta [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    partial_rope_bf16_core(x, seq_len, num_heads, head_dim, rotary_dim, pos_offset, rope_theta, gid);
}

/// Graph-invariant Partial NeoX RoPE reading `pos_offset` from device buffer `pos_dev[0]`.
kernel void partial_rope_devpos_bf16(
    device bfloat* x [[buffer(0)]],
    constant uint& seq_len [[buffer(1)]],
    constant uint& num_heads [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& rotary_dim [[buffer(4)]],
    device const uint* pos_dev [[buffer(5)]],
    constant float& rope_theta [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    partial_rope_bf16_core(x, seq_len, num_heads, head_dim, rotary_dim, pos_dev[0], rope_theta, gid);
}

/// Graph-invariant KV-cache write reading `pos_offset` from device buffer `pos_dev[0]`.
kernel void kv_cache_write_devpos_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* cache [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& row_elems [[buffer(3)]],
    device const uint* pos_dev [[buffer(4)]],
    constant uint& max_seq [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= row_elems || t >= seq_len) return;
    uint dst_pos = pos_dev[0] + t;
    if (dst_pos >= max_seq) return;
    cache[(ulong)dst_pos * (ulong)row_elems + (ulong)d] = src[(ulong)t * (ulong)row_elems + (ulong)d];
}

/// Splits interleaved `[seq_len, num_q_heads, 2 * head_dim]` (output of Qwen3.5 `q_proj`)
/// into contiguous `q_out[seq_len, num_q_heads, head_dim]` and `gate_out[seq_len, num_q_heads, head_dim]`.
/// Grid: `(head_dim, num_q_heads, seq_len)`.
kernel void split_q_gate_bf16(
    device const bfloat* q_gate [[buffer(0)]],
    device bfloat* q_out [[buffer(1)]],
    device bfloat* gate_out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_q_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= head_dim || h >= num_q_heads || t >= seq_len) return;

    ulong src_base = ((ulong)t * (ulong)num_q_heads + (ulong)h) * (ulong)(2u * head_dim);
    ulong dst_base = ((ulong)t * (ulong)num_q_heads + (ulong)h) * (ulong)head_dim;
    q_out[dst_base + d] = q_gate[src_base + d];
    gate_out[dst_base + d] = q_gate[src_base + head_dim + d];
}

// ============================================================================
// High-Throughput GDN (Zero-Spill 4-Warp Decode + Chunkwise Parallel WY C=32)
// & GQA SDPA (4-Warp Split-KV Decode + NAX FlashAttention-2)
// ============================================================================

/// Zero-register-spill 4-warp GDN recurrent scan (`s_col[32]` per thread instead of `s_col[128]`).
/// Splits `head_k_dim <= 128` across 4 simdgroups (32 rows/warp). Exact FP32 arithmetic.
/// Grid: `(head_v_dim / 32, num_v_heads, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void gdn_recurrent_scan_fast_f32(
    device const bfloat* mixed [[buffer(0)]],
    device const bfloat* b_raw [[buffer(1)]],
    device const bfloat* a_raw [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* state [[buffer(5)]],
    device float* out_f32 [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& commit_len [[buffer(8)]],
    constant uint& num_k_heads [[buffer(9)]],
    constant uint& num_v_heads [[buffer(10)]],
    constant uint& head_k_dim [[buffer(11)]],
    constant uint& head_v_dim [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint v_tile = tgid.x;
    uint hv = tgid.y;
    if (hv >= num_v_heads) return;

    uint tid = sg * 32u + lane;
    uint dv = v_tile * 32u + lane;
    bool valid_dv = (dv < head_v_dim);
    uint dk_base = sg * 32u;
    uint dk_len = (dk_base < head_k_dim) ? min(32u, head_k_dim - dk_base) : 0u;

    uint hk = hv / (num_v_heads / num_k_heads);
    uint q_total = num_k_heads * head_k_dim;
    uint conv_dim = q_total * 2u + num_v_heads * head_v_dim;

    float neg_exp_a = -exp(a_log[hv]);
    float dt_b = dt_bias[hv];
    float q_scale = 1.0f / sqrt(float(head_k_dim));

    device float* s_head = state + (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;
    threadgroup float q_hat[128];
    threadgroup float k_hat[128];
    threadgroup float s_red[4];
    threadgroup float s_red_k[4];
    threadgroup float s_part[4 * 32];

    float s_col[32];
    if (valid_dv) {
        for (uint i = 0u; i < dk_len; ++i) {
            s_col[i] = s_head[(ulong)(dk_base + i) * (ulong)head_v_dim + (ulong)dv];
        }
    }

    for (uint t = 0u; t < seq_len; ++t) {
        ulong row_base = (ulong)t * (ulong)conv_dim;
        device const bfloat* q_ptr = mixed + row_base + (ulong)hk * (ulong)head_k_dim;
        device const bfloat* k_ptr = mixed + row_base + (ulong)q_total + (ulong)hk * (ulong)head_k_dim;
        device const bfloat* v_ptr = mixed + row_base + (ulong)(q_total * 2u) + (ulong)hv * (ulong)head_v_dim;

        float q_v = (tid < head_k_dim) ? float(q_ptr[tid]) : 0.0f;
        float k_v = (tid < head_k_dim) ? float(k_ptr[tid]) : 0.0f;
        float q_sg = simd_sum(q_v * q_v);
        float k_sg = simd_sum(k_v * k_v);
        if (lane == 0u) {
            s_red[sg] = q_sg;
            s_red_k[sg] = k_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float k_tot = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
        float inv_q = (1.0f / sqrt(q_tot + 1e-6f)) * q_scale;
        float inv_k = 1.0f / sqrt(k_tot + 1e-6f);
        if (tid < head_k_dim) {
            q_hat[tid] = q_v * inv_q;
            k_hat[tid] = k_v * inv_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_part = 0.0f;
        if (valid_dv) {
            for (uint i = 0u; i < dk_len; ++i) {
                kv_part = fma(s_col[i], k_hat[dk_base + i], kv_part);
            }
        }
        s_part[sg * 32u + lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_dot = s_part[lane] + s_part[32u + lane] + s_part[64u + lane] + s_part[96u + lane];
        float b_val = float(b_raw[(ulong)t * (ulong)num_v_heads + (ulong)hv]);
        float a_val = float(a_raw[(ulong)t * (ulong)num_v_heads + (ulong)hv]);
        float beta = safe_sigmoid_gdn(b_val);
        float sp_in = a_val + dt_b;
        float softplus_val = (sp_in > 20.0f) ? sp_in : ((sp_in < -80.0f) ? 0.0f : log(1.0f + exp(sp_in)));
        float gamma = exp(neg_exp_a * softplus_val);
        float v_val = valid_dv ? float(v_ptr[dv]) : 0.0f;
        float delta = beta * (v_val - gamma * kv_dot);

        float y_part = 0.0f;
        if (valid_dv) {
            for (uint i = 0u; i < dk_len; ++i) {
                float s_new = fma(k_hat[dk_base + i], delta, gamma * s_col[i]);
                s_col[i] = s_new;
                y_part = fma(s_new, q_hat[dk_base + i], y_part);
            }
        }
        s_part[sg * 32u + lane] = y_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u && valid_dv) {
            float y_val = s_part[lane] + s_part[32u + lane] + s_part[64u + lane] + s_part[96u + lane];
            out_f32[((ulong)t * (ulong)num_v_heads + (ulong)hv) * (ulong)head_v_dim + (ulong)dv] = y_val;
        }
        if (t + 1u == commit_len && valid_dv) {
            for (uint i = 0u; i < dk_len; ++i) {
                s_head[(ulong)(dk_base + i) * (ulong)head_v_dim + (ulong)dv] = s_col[i];
            }
        }
    }
}

/// Chunkwise Parallel WY GDN Phase 1 (`C = 32`, strict FP32):
/// 100% parallel across `(num_chunks, num_v_heads)`.
/// Scratch layout per `(chunk, hv)` (`chunk_elems = 32*(3*D_k + D_v + 32) + 1` floats):
///   `[0 .. 32*D_k)`                : `W`       (`T @ (diag(exp(G)) K_hat)`)
///   `[32*D_k .. 64*D_k)`           : `Q_decay` (`diag(exp(G)) Q_hat`)
///   `[64*D_k .. 96*D_k)`           : `K_decay` (`diag(exp(G_last - G)) K_hat`)
///   `[96*D_k .. 96*D_k + 32*D_v)`  : `U`       (`T @ V`)
///   `[.. + 1024)`                  : `A_intra` (`lower-tri exp(G_i - G_j) * (Q_hat_i . K_hat_j)`)
///   `[.. + 1)`                     : `exp(G_last)`
/// Grid: `(num_chunks, num_v_heads, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void gdn_wy_prep_f32(
    device const bfloat* mixed [[buffer(0)]],
    device const bfloat* b_raw [[buffer(1)]],
    device const bfloat* a_raw [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* scratch [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& num_k_heads [[buffer(7)]],
    constant uint& num_v_heads [[buffer(8)]],
    constant uint& head_k_dim [[buffer(9)]],
    constant uint& head_v_dim [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint C = 32u;
    uint chunk = tgid.x;
    uint hv = tgid.y;
    uint t0 = chunk * C;
    if (hv >= num_v_heads || t0 >= seq_len) return;

    uint tid = sg * 32u + lane;
    uint clen = min(C, seq_len - t0);
    uint hk = hv / (num_v_heads / num_k_heads);
    uint q_total = num_k_heads * head_k_dim;
    uint conv_dim = q_total * 2u + num_v_heads * head_v_dim;
    float neg_exp_a = -exp(a_log[hv]);
    float dt_b = dt_bias[hv];
    float q_scale = 1.0f / sqrt(float(head_k_dim));

    uint num_chunks = (seq_len + C - 1u) / C;
    ulong chunk_stride = (ulong)C * (ulong)(3u * head_k_dim + head_v_dim + C) + 1ul;
    device float* base = scratch + ((ulong)hv * (ulong)num_chunks + (ulong)chunk) * chunk_stride;
    device float* W_out = base;
    device float* Qd_out = W_out + (ulong)C * (ulong)head_k_dim;
    device float* Kd_out = Qd_out + (ulong)C * (ulong)head_k_dim;
    device float* U_out = Kd_out + (ulong)C * (ulong)head_k_dim;
    device float* A_out = U_out + (ulong)C * (ulong)head_v_dim;
    device float* Glast_out = A_out + (ulong)(C * C);

    // Shared memory: sQ[32*128] (16 KiB) + sK[32*128] (16 KiB)? Too large (32 KiB limit)!
    // Keep only sG[32], sBeta[32], sM[32*32] (4 KiB), sT[32*32] (4 KiB), sK[32*64] (8 KiB) -> 16.25 KiB!
    // Write normalized q_hat/k_hat directly into Qd_out / Kd_out scratch (L1-resident!) first.
    threadgroup float sG[32];
    threadgroup float sBeta[32];
    threadgroup float sM[32 * 32];
    threadgroup float sT[32 * 32];

    // 1. Compute g[i], beta[i], prefix sum G[i] in warp 0
    if (sg == 0u) {
        float gi = 0.0f;
        float bi = 0.0f;
        if (lane < clen) {
            float bv = float(b_raw[(ulong)(t0 + lane) * (ulong)num_v_heads + (ulong)hv]);
            float av = float(a_raw[(ulong)(t0 + lane) * (ulong)num_v_heads + (ulong)hv]);
            bi = safe_sigmoid_gdn(bv);
            float sp_in = av + dt_b;
            float sp = (sp_in > 20.0f) ? sp_in : ((sp_in < -80.0f) ? 0.0f : log(1.0f + exp(sp_in)));
            gi = neg_exp_a * sp;
        }
        float G_i = simd_prefix_inclusive_sum(gi);
        sG[lane] = G_i;
        sBeta[lane] = bi;
        if (lane == clen - 1u) {
            Glast_out[0] = exp(G_i);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float G_last = sG[clen - 1u];

    // 2. L2-normalize Q and K for each of the `clen` tokens (4 warps split `i = sg; i < clen; i += 4`)
    // Store q_hat in Qd_out (temporarily unscaled by exp(G)), k_hat in W_out (temporarily)!
    for (uint i = sg; i < clen; i += 4u) {
        ulong row_base = (ulong)(t0 + i) * (ulong)conv_dim;
        device const bfloat* q_ptr = mixed + row_base + (ulong)hk * (ulong)head_k_dim;
        device const bfloat* k_ptr = mixed + row_base + (ulong)q_total + (ulong)hk * (ulong)head_k_dim;
        float q_sq = 0.0f, k_sq = 0.0f;
        for (uint d = lane; d < head_k_dim; d += 32u) {
            float qv = float(q_ptr[d]), kv = float(k_ptr[d]);
            q_sq = fma(qv, qv, q_sq);
            k_sq = fma(kv, kv, k_sq);
        }
        float inv_q = (1.0f / sqrt(simd_sum(q_sq) + 1e-6f)) * q_scale;
        float inv_k = 1.0f / sqrt(simd_sum(k_sq) + 1e-6f);
        float decay_last = exp(G_last - sG[i]);
        for (uint d = lane; d < head_k_dim; d += 32u) {
            float qh = float(q_ptr[d]) * inv_q;
            float kh = float(k_ptr[d]) * inv_k;
            // Store unscaled q_hat in Qd_out (scaled by exp(G[i]) after Step 3 to avoid exp(-G[j]) overflow),
            // k_hat * exp(G_last - G[i]) in Kd_out, and raw k_hat in W_out.
            Qd_out[(ulong)i * (ulong)head_k_dim + d] = qh;
            Kd_out[(ulong)i * (ulong)head_k_dim + d] = kh * decay_last;
            W_out[(ulong)i * (ulong)head_k_dim + d] = kh;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 3. Compute strictly lower-triangular M[i, j] and lower-triangular A_intra[i, j]
    for (uint idx = tid; idx < C * C; idx += 128u) {
        uint i = idx >> 5;
        uint j = idx & 31u;
        float m_val = 0.0f;
        float a_val = 0.0f;
        if (i < clen && j < clen && i >= j) {
            float g_diff = exp(sG[i] - sG[j]);
            device const float* ki = W_out + (ulong)i * (ulong)head_k_dim;
            device const float* kj = W_out + (ulong)j * (ulong)head_k_dim;
            device const float* qi = Qd_out + (ulong)i * (ulong)head_k_dim;
            float dot_kk = 0.0f;
            float dot_qk = 0.0f;
            uint d4 = head_k_dim >> 2;
            for (uint d = 0u; d < d4; ++d) {
                uint o = d << 2;
                float4 kjv = *reinterpret_cast<device const float4*>(kj + o);
                float4 qiv = *reinterpret_cast<device const float4*>(qi + o);
                dot_qk += dot(qiv, kjv);
                if (i > j) {
                    float4 kiv = *reinterpret_cast<device const float4*>(ki + o);
                    dot_kk += dot(kiv, kjv);
                }
            }
            a_val = g_diff * dot_qk;
            if (i > j) {
                m_val = sBeta[i] * g_diff * dot_kk;
            }
        }
        sM[idx] = m_val;
        sT[idx] = (i == j && i < clen) ? 1.0f : 0.0f;
        A_out[idx] = a_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scale Qd_out[i, d] *= exp(G[i]) now that Step 3 has finished reading unscaled q_hat.
    for (uint i = sg; i < clen; i += 4u) {
        float decay_start = exp(sG[i]);
        for (uint d = lane; d < head_k_dim; d += 32u) {
            Qd_out[(ulong)i * (ulong)head_k_dim + d] *= decay_start;
        }
    }

    // 4. Exact forward substitution: L = (I + M)^{-1} in warp 0 (32 lanes = 32 columns j)
    if (sg == 0u) {
        for (uint i = 1u; i < clen; ++i) {
            float sum = 0.0f;
            if (lane < i) {
                for (uint m = lane; m < i; ++m) {
                    sum = fma(sM[i * C + m], sT[m * C + lane], sum);
                }
                sT[i * C + lane] = -sum;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Multiply T[i, j] = L[i, j] * beta[j] in-place in sT, and store T_W[i, j] = L[i, j] * beta[j] * exp(G[j]) in sM!
    for (uint idx = tid; idx < C * C; idx += 128u) {
        uint j = idx & 31u;
        float t_ij = sT[idx] * sBeta[j];
        sT[idx] = t_ij;
        sM[idx] = t_ij * exp(sG[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Compute W[i, dk] = sum_{j<=i} sM[i, j] * k_hat[j, dk] (store back to W_out using sK buffer? Use registers!)
    // Since each thread owns one column `dk = tid` (D_k <= 128 -> 1 thread per column!), load column `k_hat[0..clen, dk]` into registers!
    if (tid < head_k_dim) {
        float k_col[32];
        for (uint j = 0u; j < clen; ++j) {
            k_col[j] = W_out[(ulong)j * (ulong)head_k_dim + tid];
        }
        for (uint i = 0u; i < clen; ++i) {
            float acc = 0.0f;
            for (uint j = 0u; j <= i; ++j) {
                acc = fma(sM[i * C + j], k_col[j], acc);
            }
            W_out[(ulong)i * (ulong)head_k_dim + tid] = acc;
        }
    }

    // 6. Compute U[i, dv] = sum_{j<=i} sT[i, j] * V[j, dv] (1 thread per column `dv = tid` when D_v <= 128!)
    for (uint dv = tid; dv < head_v_dim; dv += 128u) {
        float v_col[32];
        for (uint j = 0u; j < clen; ++j) {
            ulong row_base = (ulong)(t0 + j) * (ulong)conv_dim;
            v_col[j] = float(mixed[row_base + (ulong)(q_total * 2u) + (ulong)hv * (ulong)head_v_dim + dv]);
        }
        for (uint i = 0u; i < clen; ++i) {
            float acc = 0.0f;
            for (uint j = 0u; j <= i; ++j) {
                acc = fma(sT[i * C + j], v_col[j], acc);
            }
            U_out[(ulong)i * (ulong)head_v_dim + dv] = acc;
        }
    }
}

/// Chunkwise Parallel WY GDN Phase 2 (`C = 32`, strict FP32, zero register spill `s_col[32]`):
/// Loops over `num_chunks` (32x fewer iterations than serial!), keeping state `S[D_k, D_v]`
/// split across 4 warps (32 floats/thread).
/// Grid: `(head_v_dim / 32, num_v_heads, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void gdn_wy_scan_f32(
    device const float* scratch [[buffer(0)]],
    device float* state [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& commit_len [[buffer(4)]],
    constant uint& num_v_heads [[buffer(5)]],
    constant uint& head_k_dim [[buffer(6)]],
    constant uint& head_v_dim [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint C = 32u;
    uint v_tile = tgid.x;
    uint hv = tgid.y;
    if (hv >= num_v_heads) return;

    uint dv = v_tile * 32u + lane;
    bool valid_dv = (dv < head_v_dim);
    uint dk_base = sg * 32u;
    uint dk_len = (dk_base < head_k_dim) ? min(32u, head_k_dim - dk_base) : 0u;

    uint num_chunks = (seq_len + C - 1u) / C;
    ulong chunk_stride = (ulong)C * (ulong)(3u * head_k_dim + head_v_dim + C) + 1ul;
    device float* s_head = state + (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;

    // Shared memory: s_ws[4 * 32 * 32] (16 KiB) + s_vnew[32 * 32] (4 KiB) + s_mat[32 * 32] (4 KiB) = 24 KiB!
    threadgroup float s_ws[4 * 32 * 32];
    threadgroup float s_vnew[32 * 32];
    threadgroup float s_mat[32 * 32];

    float s_col[32];
    if (valid_dv) {
        for (uint i = 0u; i < dk_len; ++i) {
            s_col[i] = s_head[(ulong)(dk_base + i) * (ulong)head_v_dim + (ulong)dv];
        }
    }

    for (uint chunk = 0u; chunk < num_chunks; ++chunk) {
        uint t0 = chunk * C;
        uint clen = min(C, seq_len - t0);
        device const float* base = scratch + ((ulong)hv * (ulong)num_chunks + (ulong)chunk) * chunk_stride;
        device const float* W_in = base;
        device const float* Qd_in = W_in + (ulong)C * (ulong)head_k_dim;
        device const float* Kd_in = Qd_in + (ulong)C * (ulong)head_k_dim;
        device const float* U_in = Kd_in + (ulong)C * (ulong)head_k_dim;
        device const float* A_in = U_in + (ulong)C * (ulong)head_v_dim;
        float exp_glast = A_in[C * C];

        // 1. V_new[t, dv] = U[t, dv] - sum_{dk} W[t, dk] * S[dk, dv]
        for (uint t = 0u; t < clen; ++t) {
            float acc = 0.0f;
            if (valid_dv) {
                device const float* wt = W_in + (ulong)t * (ulong)head_k_dim + dk_base;
                for (uint i = 0u; i < dk_len; ++i) {
                    acc = fma(wt[i], s_col[i], acc);
                }
            }
            s_ws[(sg * C + t) * 32u + lane] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u && valid_dv) {
            for (uint t = 0u; t < clen; ++t) {
                float ws = s_ws[(0u * C + t) * 32u + lane]
                         + s_ws[(1u * C + t) * 32u + lane]
                         + s_ws[(2u * C + t) * 32u + lane]
                         + s_ws[(3u * C + t) * 32u + lane];
                s_vnew[t * 32u + lane] = U_in[(ulong)t * (ulong)head_v_dim + (ulong)dv] - ws;
            }
        }

        // 2. O_inter[t, dv] = sum_{dk} Q_decay[t, dk] * S[dk, dv] (computed while S is still S_prev!)
        // Wait: reuse s_ws after barrier so sg==0 finishes reading s_ws first!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < clen; ++t) {
            float acc = 0.0f;
            if (valid_dv) {
                device const float* qt = Qd_in + (ulong)t * (ulong)head_k_dim + dk_base;
                for (uint i = 0u; i < dk_len; ++i) {
                    acc = fma(qt[i], s_col[i], acc);
                }
            }
            s_ws[(sg * C + t) * 32u + lane] = acc;
        }
        // Load A_intra into s_mat cooperatively
        uint tid = sg * 32u + lane;
        for (uint idx = tid; idx < C * C; idx += 128u) {
            s_mat[idx] = A_in[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Combine O[t, dv] = O_inter[t, dv] + sum_{j<=t} A_intra[t, j] * V_new[j, dv]
        // Parallel across all 4 warps: each warp computes 8 rows `t = sg; t < clen; t += 4`!
        if (valid_dv) {
            for (uint t = sg; t < clen; t += 4u) {
                float o_val = s_ws[(0u * C + t) * 32u + lane]
                            + s_ws[(1u * C + t) * 32u + lane]
                            + s_ws[(2u * C + t) * 32u + lane]
                            + s_ws[(3u * C + t) * 32u + lane];
                for (uint j = 0u; j <= t; ++j) {
                    o_val = fma(s_mat[t * C + j], s_vnew[j * 32u + lane], o_val);
                }
                out_f32[((ulong)(t0 + t) * (ulong)num_v_heads + (ulong)hv) * (ulong)head_v_dim + (ulong)dv] = o_val;
            }
        }

        // 4. State update: S[dk, dv] = exp(G_last) * S[dk, dv] + sum_{t=0..clen-1} K_decay[t, dk] * V_new[t, dv]
        if (valid_dv) {
            for (uint i = 0u; i < dk_len; ++i) {
                s_col[i] *= exp_glast;
            }
            for (uint t = 0u; t < clen; ++t) {
                float vn = s_vnew[t * 32u + lane];
                device const float* kt = Kd_in + (ulong)t * (ulong)head_k_dim + dk_base;
                for (uint i = 0u; i < dk_len; ++i) {
                    s_col[i] = fma(kt[i], vn, s_col[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (commit_len == seq_len && valid_dv) {
        for (uint i = 0u; i < dk_len; ++i) {
            s_head[(ulong)(dk_base + i) * (ulong)head_v_dim + (ulong)dv] = s_col[i];
        }
    }
}

/// Shared 4-warp Split-KV GQA FlashAttention core with optional sigmoid output gate
/// (`head_dim <= 256`, vectorized `bfloat4` loads when `head_dim == 256` and 8-byte aligned).
static inline void sdpa_gqa_gated_4warp_core(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device const bfloat* gate,
    device bfloat* out,
    uint l_q,
    uint l_k,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint is_causal,
    uint q_offset,
    uint has_gate,
    uint2 tgid,
    uint sg,
    uint lane,
    threadgroup float* s_m,
    threadgroup float* s_l,
    threadgroup float* s_acc
) {
    uint head = tgid.x;
    uint q_idx = tgid.y;
    if (head >= num_q_heads || q_idx >= l_q) return;

    uint kv_head = head / (num_q_heads / num_kv_heads);
    uint k_limit = (is_causal != 0u) ? min(l_k, q_offset + q_idx + 1u) : l_k;
    uint q_stride = num_q_heads * head_dim;
    uint kv_stride = num_kv_heads * head_dim;

    device const bfloat* q_ptr = q + (ulong)q_idx * (ulong)q_stride + (ulong)head * (ulong)head_dim;
    device bfloat* out_ptr = out + (ulong)q_idx * (ulong)q_stride + (ulong)head * (ulong)head_dim;
    device const bfloat* gate_ptr = gate + (ulong)q_idx * (ulong)q_stride + (ulong)head * (ulong)head_dim;

    bool use_vec4 = (head_dim == 256u)
        && ((((ulong)q | (ulong)k | (ulong)v | (ulong)out
              | (has_gate != 0u ? (ulong)gate : 0ul)) & 7ul) == 0ul);

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (use_vec4) {
        float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + lane * 8u));
        float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + lane * 8u + 4u));
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint kp = sg; kp < k_limit; kp += 4u) {
            ulong kv_base = (ulong)kp * (ulong)kv_stride + (ulong)kv_head * 256ul + lane * 8u;
            float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(k + kv_base));
            float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(k + kv_base + 4u));
            float4 v0 = float4(*reinterpret_cast<device const bfloat4*>(v + kv_base));
            float4 v1 = float4(*reinterpret_cast<device const bfloat4*>(v + kv_base + 4u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
            float new_max = max(max_score, score);
            float alpha = (sum_exp == 0.0f) ? 0.0f : exp(max_score - new_max);
            float p = exp(score - new_max);
            sum_exp = fma(sum_exp, alpha, p);
            max_score = new_max;
            a0 = fma(a0, alpha, p * v0);
            a1 = fma(a1, alpha, p * v1);
        }
        acc[0] = a0.x; acc[1] = a0.y; acc[2] = a0.z; acc[3] = a0.w;
        acc[4] = a1.x; acc[5] = a1.y; acc[6] = a1.z; acc[7] = a1.w;
    } else {
        float q_reg[8];
        uint n_iters = (head_dim + 31u) >> 5;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        }
        for (uint kp = sg; kp < k_limit; kp += 4u) {
            ulong kv_base = (ulong)kp * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim;
            device const bfloat* k_ptr = k + kv_base;
            device const bfloat* v_ptr = v + kv_base;
            float dot_qk = 0.0f;
            for (uint j = 0u; j < n_iters; ++j) {
                uint d = (j << 5) + lane;
                if (d < head_dim) dot_qk = fma(q_reg[j], float(k_ptr[d]), dot_qk);
            }
            float score = simd_sum(dot_qk) * scale;
            float new_max = max(max_score, score);
            float alpha = (sum_exp == 0.0f) ? 0.0f : exp(max_score - new_max);
            float p = exp(score - new_max);
            sum_exp = fma(sum_exp, alpha, p);
            max_score = new_max;
            for (uint j = 0u; j < n_iters; ++j) {
                uint d = (j << 5) + lane;
                if (d < head_dim) acc[j] = fma(acc[j], alpha, p * float(v_ptr[d]));
            }
        }
    }

    if (lane == 0u) {
        s_m[sg] = max_score;
        s_l[sg] = sum_exp;
    }
    if (use_vec4) {
        *reinterpret_cast<threadgroup float4*>(s_acc + sg * 256u + lane * 8u) =
            float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<threadgroup float4*>(s_acc + sg * 256u + lane * 8u + 4u) =
            float4(acc[4], acc[5], acc[6], acc[7]);
    } else {
        uint n_iters = (head_dim + 31u) >> 5;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            if (d < head_dim) s_acc[sg * 256u + d] = acc[j];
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
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    if (use_vec4) {
        float4 o0 = (w0 * (*reinterpret_cast<threadgroup float4*>(s_acc + 0u * 256u + lane * 8u))
                   + w1 * (*reinterpret_cast<threadgroup float4*>(s_acc + 1u * 256u + lane * 8u))
                   + w2 * (*reinterpret_cast<threadgroup float4*>(s_acc + 2u * 256u + lane * 8u))
                   + w3 * (*reinterpret_cast<threadgroup float4*>(s_acc + 3u * 256u + lane * 8u))) * inv_l;
        float4 o1 = (w0 * (*reinterpret_cast<threadgroup float4*>(s_acc + 0u * 256u + lane * 8u + 4u))
                   + w1 * (*reinterpret_cast<threadgroup float4*>(s_acc + 1u * 256u + lane * 8u + 4u))
                   + w2 * (*reinterpret_cast<threadgroup float4*>(s_acc + 2u * 256u + lane * 8u + 4u))
                   + w3 * (*reinterpret_cast<threadgroup float4*>(s_acc + 3u * 256u + lane * 8u + 4u))) * inv_l;
        if (has_gate != 0u) {
            float4 g0 = float4(*reinterpret_cast<device const bfloat4*>(gate_ptr + lane * 8u));
            float4 g1 = float4(*reinterpret_cast<device const bfloat4*>(gate_ptr + lane * 8u + 4u));
            o0 *= float4(safe_sigmoid_gdn(g0.x), safe_sigmoid_gdn(g0.y), safe_sigmoid_gdn(g0.z), safe_sigmoid_gdn(g0.w));
            o1 *= float4(safe_sigmoid_gdn(g1.x), safe_sigmoid_gdn(g1.y), safe_sigmoid_gdn(g1.z), safe_sigmoid_gdn(g1.w));
        }
        *reinterpret_cast<device bfloat4*>(out_ptr + lane * 8u) = bfloat4(o0);
        *reinterpret_cast<device bfloat4*>(out_ptr + lane * 8u + 4u) = bfloat4(o1);
    } else {
        uint n_iters = (head_dim + 31u) >> 5;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            if (d < head_dim) {
                float val = (w0 * s_acc[0u * 256u + d] + w1 * s_acc[1u * 256u + d]
                           + w2 * s_acc[2u * 256u + d] + w3 * s_acc[3u * 256u + d]) * inv_l;
                if (has_gate != 0u) val *= safe_sigmoid_gdn(float(gate_ptr[d]));
                out_ptr[d] = bfloat(val);
            }
        }
    }
}

/// 4-warp Split-KV GQA FlashAttention with optional sigmoid output gate (`head_dim <= 256`).
/// Grid: `(num_q_heads, l_q, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void sdpa_gqa_gated_decode_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& l_q [[buffer(5)]],
    constant uint& l_k [[buffer(6)]],
    constant uint& num_q_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& is_causal [[buffer(11)]],
    constant uint& q_offset [[buffer(12)]],
    constant uint& has_gate [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_acc[4 * 256];
    sdpa_gqa_gated_4warp_core(
        q, k, v, gate, out, l_q, l_k, num_q_heads, num_kv_heads, head_dim,
        scale, is_causal, q_offset, has_gate, tgid, sg, lane, s_m, s_l, s_acc
    );
}

/// Graph-invariant 4-warp Split-KV GQA FlashAttention reading `l_k` and `q_offset` from device
/// buffers `kv_len_dev[0]` and `pos_dev[0]`. Grid: `(num_q_heads, l_q, 1)`, TG: `(128, 1, 1)`.
kernel void sdpa_gqa_gated_devlen_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& l_q [[buffer(5)]],
    device const uint* kv_len_dev [[buffer(6)]],
    constant uint& num_q_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& is_causal [[buffer(11)]],
    device const uint* pos_dev [[buffer(12)]],
    constant uint& has_gate [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_acc[4 * 256];
    sdpa_gqa_gated_4warp_core(
        q, k, v, gate, out, l_q, kv_len_dev[0], num_q_heads, num_kv_heads, head_dim,
        scale, is_causal, pos_dev[0], has_gate, tgid, sg, lane, s_m, s_l, s_acc
    );
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX Tiled FlashAttention-2 for DiT / LM Prefill (`BQ=32, BK=32`, `HD in {128, 256}`)
/// with optional causal mask and Qwen3.5 sigmoid output gate.
/// Grid: `(num_q_heads, ceil(l_q / 32), 1)`, Threadgroup: `(128, 1, 1)`.
template <uint HD>
static inline void sdpa_gqa_gated_nax_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device const bfloat* gate,
    device bfloat* out,
    uint l_q,
    uint l_k,
    uint num_q_heads,
    uint num_kv_heads,
    float scale,
    uint is_causal,
    uint q_offset,
    uint has_gate,
    uint2 tgid,
    uint sg,
    uint lane,
    threadgroup float* sS,
    threadgroup bfloat* sP,
    threadgroup float* sAlpha,
    threadgroup float* sInvSum
) {
    constexpr uint BQ = 32u, BK = 32u;
    uint head = tgid.x;
    uint q_base = tgid.y * BQ;
    if (head >= num_q_heads || q_base >= l_q) return;

    uint kv_head = head / (num_q_heads / num_kv_heads);
    uint q_lim = min(BQ, l_q - q_base);
    uint q_stride = num_q_heads * HD;
    uint kv_stride = num_kv_heads * HD;
    uint k_max = (is_causal != 0u) ? min(l_k, q_offset + q_base + q_lim) : l_k;

    using DevBf16T = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T  = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(int(BQ), int(BK), int(HD), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(int(BQ), int(HD), int(BK), false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto sT = mm_qk.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    auto oT = mm_pv.template get_destination_cooperative_tensor<TgBf16T, DevBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    device bfloat* q_ptr = const_cast<device bfloat*>(q) + size_t(q_base) * size_t(q_stride) + size_t(head * HD);
    auto tQ = DevBf16T(q_ptr, dextents<int, 2>(int(HD), int(q_lim)), array<int, 2>{1, int(q_stride)});
    auto tP = TgBf16T(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    float rmax[8];
    float rsum[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) { rmax[r] = -1e30f; rsum[r] = 0.0f; }
    uint sg_q0 = sg * 8u;

    for (uint k_base = 0u; k_base < k_max; k_base += BK) {
        uint k_lim = min(BK, k_max - k_base);
        device bfloat* k_ptr = const_cast<device bfloat*>(k) + size_t(k_base) * size_t(kv_stride) + size_t(kv_head * HD);
        device bfloat* v_ptr = const_cast<device bfloat*>(v) + size_t(k_base) * size_t(kv_stride) + size_t(kv_head * HD);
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
            uint gq = q_offset + q_base + row;
            uint gk = k_base + lane;
            bool k_ok = (lane < k_lim) && (is_causal == 0u || gk <= gq);
            float sc = k_ok ? (sS[row * BK + lane] * scale) : -1e30f;
            float tile_max = simd_max(sc);
            float new_max = max(rmax[r], tile_max);
            float a = (k_base == 0u) ? 0.0f : exp(rmax[r] - new_max);
            float pv = k_ok ? exp(sc - new_max) : 0.0f;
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

    device bfloat* o_base = out + size_t(q_base) * size_t(q_stride) + size_t(head * HD);
    device const bfloat* g_base = gate + size_t(q_base) * size_t(q_stride) + size_t(head * HD);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto coord = oT.get_multidimensional_index(i);
            uint r = uint(coord[1]);
            uint d = uint(coord[0]);
            if (r < q_lim && d < HD) {
                float val = oT[i] * sInvSum[r];
                if (has_gate != 0u) {
                    val *= safe_sigmoid_gdn(float(g_base[size_t(r) * size_t(q_stride) + size_t(d)]));
                }
                o_base[size_t(r) * size_t(q_stride) + size_t(d)] = bfloat(val);
            }
        }
    }
}

kernel void sdpa_gqa_gated_nax_d128_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& l_q [[buffer(5)]],
    constant uint& l_k [[buffer(6)]],
    constant uint& num_q_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant uint& is_causal [[buffer(10)]],
    constant uint& q_offset [[buffer(11)]],
    constant uint& has_gate [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[32u * 32u];
    threadgroup bfloat sP[32u * 32u];
    threadgroup float sAlpha[32u];
    threadgroup float sInvSum[32u];
    sdpa_gqa_gated_nax_impl<128u>(q, k, v, gate, out, l_q, l_k, num_q_heads, num_kv_heads, scale, is_causal, q_offset, has_gate, tgid, sg, lane, sS, sP, sAlpha, sInvSum);
}

kernel void sdpa_gqa_gated_nax_d256_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& l_q [[buffer(5)]],
    constant uint& l_k [[buffer(6)]],
    constant uint& num_q_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant uint& is_causal [[buffer(10)]],
    constant uint& q_offset [[buffer(11)]],
    constant uint& has_gate [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[32u * 32u];
    threadgroup bfloat sP[32u * 32u];
    threadgroup float sAlpha[32u];
    threadgroup float sInvSum[32u];
    sdpa_gqa_gated_nax_impl<256u>(q, k, v, gate, out, l_q, l_k, num_q_heads, num_kv_heads, scale, is_causal, q_offset, has_gate, tgid, sg, lane, sS, sP, sAlpha, sInvSum);
}
#endif

// ============================================================================
// ACE-Music Unique Dense, Norm, Looped Injection & DiT Kernels (`clade:DES-438`)
// ============================================================================

/// Qwen3.5 zero-centered RMSNorm (`(1.0 + weight) * x / sqrt(mean(x^2) + eps)`), FP32 reduction.
kernel void rmsnorm_offset_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tgid >= num_rows) return;
    threadgroup float shared_sum[8];
    ulong base = (ulong)tgid * (ulong)dim;
    float partial = 0.0f;
    for (uint d = tid; d < dim; d += tg_size) {
        float v = float(x[base + d]);
        partial = fma(v, v, partial);
    }
    uint simd_id = tid >> 5;
    uint lane = tid & 31u;
    float sg = simd_sum(partial);
    if (lane == 0u) shared_sum[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float total = simd_sum((lane < num_sg) ? shared_sum[lane] : 0.0f);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared_sum[0];
    for (uint d = tid; d < dim; d += tg_size) {
        y[base + d] = bfloat(float(x[base + d]) * inv_rms * (1.0f + float(weight[d])));
    }
}

/// Fused residual add + Qwen3.5 zero-centered RMSNorm (`res_out = a + b`). Safe when `res_out == a`.
kernel void add_rmsnorm_offset_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device bfloat* res_out [[buffer(3)]],
    device bfloat* norm_out [[buffer(4)]],
    constant uint& num_rows [[buffer(5)]],
    constant uint& dim [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tgid >= num_rows) return;
    threadgroup float shared_sum[8];
    ulong base = (ulong)tgid * (ulong)dim;
    float partial = 0.0f;
    if ((dim & 3u) == 0u) {
        uint d4 = dim >> 2;
        for (uint i = tid; i < d4; i += tg_size) {
            uint off = i << 2;
            float4 av = float4(*reinterpret_cast<device const bfloat4*>(a + base + off));
            float4 bv = float4(*reinterpret_cast<device const bfloat4*>(b + base + off));
            bfloat4 rv_bf = bfloat4(av + bv);
            *reinterpret_cast<device bfloat4*>(res_out + base + off) = rv_bf;
            float4 rv = float4(rv_bf);
            partial += dot(rv, rv);
        }
    } else {
        for (uint d = tid; d < dim; d += tg_size) {
            bfloat rv_bf = bfloat(float(a[base + d]) + float(b[base + d]));
            res_out[base + d] = rv_bf;
            float rv = float(rv_bf);
            partial = fma(rv, rv, partial);
        }
    }
    uint simd_id = tid >> 5;
    uint lane = tid & 31u;
    float sg = simd_sum(partial);
    if (lane == 0u) shared_sum[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float total = simd_sum((lane < num_sg) ? shared_sum[lane] : 0.0f);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared_sum[0];
    if ((dim & 3u) == 0u) {
        uint d4 = dim >> 2;
        for (uint i = tid; i < d4; i += tg_size) {
            uint off = i << 2;
            float4 rv = float4(*reinterpret_cast<device const bfloat4*>(res_out + base + off));
            float4 wv = float4(1.0f) + float4(*reinterpret_cast<device const bfloat4*>(weight + off));
            *reinterpret_cast<device bfloat4*>(norm_out + base + off) = bfloat4(rv * inv_rms * wv);
        }
    } else {
        for (uint d = tid; d < dim; d += tg_size) {
            norm_out[base + d] = bfloat(float(res_out[base + d]) * inv_rms * (1.0f + float(weight[d])));
        }
    }
}

/// GDN gated output RMSNorm (plain `weight`, NO `+1`, multiplied by FP32 `SiLU(z)`).
kernel void rmsnorm_gated_bf16(
    device const float* x_f32 [[buffer(0)]],
    device const bfloat* z_bf16 [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tgid >= num_rows) return;
    threadgroup float shared_sum[4];
    ulong base = (ulong)tgid * (ulong)head_dim;
    float partial = 0.0f;
    for (uint d = tid; d < head_dim; d += tg_size) {
        float v = x_f32[base + d];
        partial = fma(v, v, partial);
    }
    uint simd_id = tid >> 5;
    uint lane = tid & 31u;
    float sg = simd_sum(partial);
    if (lane == 0u) shared_sum[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float total = simd_sum((lane < num_sg) ? shared_sum[lane] : 0.0f);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrt(total / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared_sum[0];
    for (uint d = tid; d < head_dim; d += tg_size) {
        float normed = x_f32[base + d] * inv_rms * float(weight[d]);
        y[base + d] = bfloat(normed * safe_silu_gdn(float(z_bf16[base + d])));
    }
}

/// Per-column FP32 scaling of BF16 rows: `out[r, d] = bfloat(float(x[r, d]) * scale[d])`.
kernel void scale_rows_bf16_by_f32(
    device const bfloat* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dim || gid.y >= num_rows) return;
    ulong idx = (ulong)gid.y * (ulong)dim + (ulong)gid.x;
    out[idx] = bfloat(float(x[idx]) * scale[gid.x]);
}

/// Scatters `src[num_rows, dim]` into `dst[num_rows, num_taps * dim]` at column `tap_slot * dim`.
kernel void scatter_tap_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& num_rows [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& tap_slot [[buffer(4)]],
    constant uint& num_taps [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dim || gid.y >= num_rows) return;
    ulong dst_stride = (ulong)num_taps * (ulong)dim;
    dst[(ulong)gid.y * dst_stride + (ulong)tap_slot * (ulong)dim + (ulong)gid.x] =
        src[(ulong)gid.y * (ulong)dim + (ulong)gid.x];
}

static inline void loop_ortho_inject_bf16_core(
    device const bfloat* state_table,
    device const bfloat* write_buf,
    device const float* decay,
    device bfloat* out,
    uint pos_off,
    uint num_rows,
    uint dim,
    float ortho_eps,
    uint use_ortho,
    uint tgid,
    uint tid,
    uint tg_size,
    threadgroup float* sh_rw,
    threadgroup float* sh_ww
) {
    if (tgid >= num_rows) return;
    ulong st_base = (ulong)(pos_off + tgid) * (ulong)dim;
    ulong base = (ulong)tgid * (ulong)dim;
    float alpha = 0.0f;
    if (use_ortho != 0u) {
        float partial_rw = 0.0f, partial_ww = 0.0f;
        for (uint d = tid; d < dim; d += tg_size) {
            float r = float(state_table[st_base + d]) * decay[d];
            float w = float(write_buf[base + d]);
            partial_rw = fma(r, w, partial_rw);
            partial_ww = fma(w, w, partial_ww);
        }
        uint simd_id = tid >> 5;
        uint lane = tid & 31u;
        float sg_rw = simd_sum(partial_rw);
        float sg_ww = simd_sum(partial_ww);
        if (lane == 0u) { sh_rw[simd_id] = sg_rw; sh_ww[simd_id] = sg_ww; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint num_sg = (tg_size + 31u) >> 5;
        if (simd_id == 0u) {
            float tot_rw = simd_sum((lane < num_sg) ? sh_rw[lane] : 0.0f);
            float tot_ww = simd_sum((lane < num_sg) ? sh_ww[lane] : 0.0f);
            if (lane == 0u) sh_rw[0] = tot_rw / (tot_ww + ortho_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        alpha = sh_rw[0];
    }
    for (uint d = tid; d < dim; d += tg_size) {
        float r = float(state_table[st_base + d]) * decay[d];
        float w = float(write_buf[base + d]);
        out[base + d] = bfloat(((use_ortho != 0u) ? (r - alpha * w) : r) + w);
    }
}

kernel void loop_ortho_inject_bf16(
    device const bfloat* state [[buffer(0)]],
    device const bfloat* write_buf [[buffer(1)]],
    device const float* decay [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant float& ortho_eps [[buffer(6)]],
    constant uint& use_ortho [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sh_rw[8], sh_ww[8];
    loop_ortho_inject_bf16_core(state, write_buf, decay, out, 0u, num_rows, dim, ortho_eps, use_ortho, tgid, tid, tg_size, sh_rw, sh_ww);
}

kernel void loop_ortho_inject_devpos_bf16(
    device const bfloat* state_table [[buffer(0)]],
    device const bfloat* write_buf [[buffer(1)]],
    device const float* decay [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device const uint* pos_dev [[buffer(4)]],
    constant uint& num_rows [[buffer(5)]],
    constant uint& dim [[buffer(6)]],
    constant float& ortho_eps [[buffer(7)]],
    constant uint& use_ortho [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sh_rw[8], sh_ww[8];
    loop_ortho_inject_bf16_core(state_table, write_buf, decay, out, pos_dev[0], num_rows, dim, ortho_eps, use_ortho, tgid, tid, tg_size, sh_rw, sh_ww);
}

template <typename T>
static inline void dit_reverse_rows_impl(
    device const T* src, device T* dst, uint seq_len, uint dim, uint2 gid
) {
    if (gid.x >= dim || gid.y >= seq_len) return;
    uint rev_t = seq_len - 1u - gid.y;
    dst[(ulong)gid.y * (ulong)dim + (ulong)gid.x] = src[(ulong)rev_t * (ulong)dim + (ulong)gid.x];
}

kernel void dit_reverse_rows_bf16(
    device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]], constant uint& dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) { dit_reverse_rows_impl(src, dst, seq_len, dim, gid); }

kernel void dit_reverse_rows_f32(
    device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]], constant uint& dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) { dit_reverse_rows_impl(src, dst, seq_len, dim, gid); }

kernel void dit_extract_gdn_audio_q_bf16(
    device const bfloat* mixed [[buffer(0)]],
    device bfloat* audio_q [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& conv_dim [[buffer(3)]],
    constant uint& q_dim [[buffer(4)]],
    constant uint& audio_start [[buffer(5)]],
    constant uint& audio_frames [[buffer(6)]],
    constant uint& reverse [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= q_dim || gid.y >= audio_frames) return;
    uint forward_row = audio_start + gid.y;
    uint scan_row = (reverse != 0u) ? (seq_len - 1u - forward_row) : forward_row;
    audio_q[(ulong)gid.y * (ulong)q_dim + (ulong)gid.x] = mixed[(ulong)scan_row * (ulong)conv_dim + (ulong)gid.x];
}

kernel void dit_concat4_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const bfloat* c [[buffer(2)]],
    device const bfloat* d_in [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& frames [[buffer(5)]],
    constant uint& hidden [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= hidden || gid.y >= frames) return;
    ulong src_idx = (ulong)gid.y * (ulong)hidden + (ulong)gid.x;
    ulong dst_base = (ulong)gid.y * (ulong)(4u * hidden);
    out[dst_base + gid.x] = a[src_idx];
    out[dst_base + hidden + gid.x] = b[src_idx];
    out[dst_base + 2u * hidden + gid.x] = c[src_idx];
    out[dst_base + 3u * hidden + gid.x] = d_in[src_idx];
}
