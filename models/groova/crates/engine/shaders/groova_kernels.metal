// GroovaMusic extreme-performance Metal 2.4 / 3.1 / 4.0 compute kernels
// (`clade:RFC-174`, `clade:DES-597`).
//
// Zero-sync design:
// - Fused QKV split + optional RoPE + on-device-position KV cache scatter
// - Causal GQA FlashAttention (prefill + on-device-length single-token decode)
// - Threadgroup-resident bidirectional DiT/Encoder SDPA with inline `cond_free_layers` mask
// - Single-threadgroup 256-lane on-device CFM ODE step (CFG-Zero* + APG momentum + Euler)
// - On-device history ring shift + time-dependent history noise conditioning
// - BigVGAN v2 fused Kaiser-Sinc + SnakeBeta (`kaiser_act1d_f32`), phase-grouped tiled
//   `conv_transpose1d_tiled_f32`, and `im2col_1d_f32` for Metal 4 NAX FP32 GEMM.

#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
typedef bfloat bf16_t;
inline float bf16_to_f32(bf16_t v) { return float(v); }
inline bf16_t f32_to_bf16(float v) { return bf16_t(v); }
#else
typedef ushort bf16_t;
inline float bf16_to_f32(bf16_t v) { return as_type<float>(uint(v) << 16); }
inline bf16_t f32_to_bf16(float v) {
    uint bits = as_type<uint>(v);
    uint round = bits + 0x7FFFu + ((bits >> 16) & 1u);
    return ushort(round >> 16);
}
#endif

// ============================================================================
// 1. Qwen2.5 LM + Encoder + DiT QKV Split / RoPE / KV Scatter
// ============================================================================

/// Splits fused `qkv[M, (Hq + 2*Hkv)*D]` into `q_out[M, Hq, D]`, applies optional half-rotation
/// RoPE (`apply_rope != 0`), and optionally scatters `k`/`v` into pre-allocated KV cache
/// `k_cache/v_cache[max_len, Hkv, D]` at `pos = (use_dev_pos ? dev_pos[0] : host_pos) + m`.
/// When `write_kv == 0`, writes `k_out[M, Hkv, D]` and `v_out[M, Hkv, D]` linearly at offset `m`.
/// Grid: `(Hq + Hkv, M, 1)` threadgroups? Better: 1D thread per `(row, head, pair)`:
/// Grid: `(M * (Hq + Hkv) * (D/2))` threads.
kernel void groova_split_qkv_rope_kv_bf16(
    device const bf16_t* qkv [[buffer(0)]],
    device bf16_t* q_out [[buffer(1)]],
    device bf16_t* k_dst [[buffer(2)]],
    device bf16_t* v_dst [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* dev_pos [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& num_q_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant uint& host_pos [[buffer(11)]],
    constant uint& use_dev_pos [[buffer(12)]],
    constant uint& apply_rope [[buffer(13)]],
    constant uint& kv_write_at_pos [[buffer(14)]],
    constant uint& batch_size [[buffer(15)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint total_heads = num_q_heads + num_kv_heads;
    uint total_rows = batch_size * seq_len;
    uint total_work = total_rows * total_heads * half_d;
    if (gid >= total_work) return;

    uint d = gid % half_d;
    uint tmp = gid / half_d;
    uint h_idx = tmp % total_heads;
    uint row = tmp / total_heads;
    uint b = row / seq_len;
    uint s = row % seq_len;

    uint q_dim = num_q_heads * head_dim;
    uint kv_dim = num_kv_heads * head_dim;
    uint qkv_stride = q_dim + 2u * kv_dim;
    device const bf16_t* row_ptr = qkv + ulong(row) * ulong(qkv_stride);

    uint base_pos = (use_dev_pos != 0u) ? dev_pos[0] : host_pos;
    uint pos = base_pos + s;

    float c0 = 1.0f;
    float s0 = 0.0f;
    if (apply_rope != 0u) {
        ulong r_off = ulong(pos) * ulong(half_d) + ulong(d);
        c0 = cos_tbl[r_off];
        s0 = sin_tbl[r_off];
    }

    if (h_idx < num_q_heads) {
        uint h = h_idx;
        device const bf16_t* src = row_ptr + ulong(h) * ulong(head_dim);
        float x0 = bf16_to_f32(src[d]);
        float x1 = bf16_to_f32(src[d + half_d]);
        float y0 = (apply_rope != 0u) ? (x0 * c0 - x1 * s0) : x0;
        float y1 = (apply_rope != 0u) ? (x1 * c0 + x0 * s0) : x1;
        device bf16_t* dst = q_out + (ulong(row) * ulong(num_q_heads) + ulong(h)) * ulong(head_dim);
        dst[d] = f32_to_bf16(y0);
        dst[d + half_d] = f32_to_bf16(y1);
    } else {
        uint hk = h_idx - num_q_heads;
        device const bf16_t* src_k = row_ptr + ulong(q_dim) + ulong(hk) * ulong(head_dim);
        device const bf16_t* src_v = row_ptr + ulong(q_dim + kv_dim) + ulong(hk) * ulong(head_dim);
        float k0 = bf16_to_f32(src_k[d]);
        float k1 = bf16_to_f32(src_k[d + half_d]);
        float rk0 = (apply_rope != 0u) ? (k0 * c0 - k1 * s0) : k0;
        float rk1 = (apply_rope != 0u) ? (k1 * c0 + k0 * s0) : k1;

        ulong dst_row = (kv_write_at_pos != 0u) ? ulong(pos) : ulong(b * seq_len + s);
        ulong dst_off = (dst_row * ulong(num_kv_heads) + ulong(hk)) * ulong(head_dim);
        k_dst[dst_off + d] = f32_to_bf16(rk0);
        k_dst[dst_off + d + half_d] = f32_to_bf16(rk1);
        v_dst[dst_off + d] = src_v[d];
        v_dst[dst_off + d + half_d] = src_v[d + half_d];
    }
}

// ============================================================================
// 2. Causal GQA Attention (Prefill & On-Device-Length Single-Step Decode)
// ============================================================================

/// Causal GQA FlashAttention (online softmax, FP32 accumulation).
/// - `q`: `[q_len, Hq, D]`
/// - `k_cache`, `v_cache`: `[max_len, Hkv, D]`
/// - `out`: `[q_len, Hq, D]`
/// Grid: `(Hq, q_len, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 simdgroups).
/// Each thread handles `D/32` elements (supports `head_dim <= 128`).
kernel void groova_sdpa_causal_gqa_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k_cache [[buffer(1)]],
    device const bf16_t* v_cache [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    device const uint* dev_pos [[buffer(4)]],
    constant uint& q_len [[buffer(5)]],
    constant uint& num_q_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant uint& host_pos [[buffer(9)]],
    constant uint& use_dev_pos [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint hq = tgid.x;
    uint qi = tgid.y;
    if (hq >= num_q_heads || qi >= q_len) return;

    uint base_pos = (use_dev_pos != 0u) ? dev_pos[0] : host_pos;
    uint kv_len = base_pos + qi + 1u;
    uint gqa_ratio = num_q_heads / num_kv_heads;
    uint hkv = hq / gqa_ratio;

    device const bf16_t* q_row = q + (ulong(qi) * ulong(num_q_heads) + ulong(hq)) * ulong(head_dim);

    // Load Q into registers (up to 4 elements per lane for D <= 128)
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint d_iters = (head_dim + 31u) / 32u;
    for (uint i = 0; i < d_iters; ++i) {
        uint d = lane + i * 32u;
        if (d < head_dim) q_reg[i] = bf16_to_f32(q_row[d]) * scale;
    }

    // 4 simdgroups split keys strided by 4, then merge via shared memory
    float m_local = -INFINITY;
    float l_local = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ki = sgitg; ki < kv_len; ki += 4u) {
        ulong kv_off = (ulong(ki) * ulong(num_kv_heads) + ulong(hkv)) * ulong(head_dim);
        device const bf16_t* k_row = k_cache + kv_off;
        device const bf16_t* v_row = v_cache + kv_off;

        float dot_val = 0.0f;
        for (uint i = 0; i < d_iters; ++i) {
            uint d = lane + i * 32u;
            if (d < head_dim) dot_val = fma(q_reg[i], bf16_to_f32(k_row[d]), dot_val);
        }
        float score = simd_sum(dot_val);

        float m_new = max(m_local, score);
        float alpha = (m_local == -INFINITY) ? 0.0f : exp(m_local - m_new);
        float p = exp(score - m_new);
        l_local = l_local * alpha + p;
        for (uint i = 0; i < d_iters; ++i) {
            uint d = lane + i * 32u;
            float v_val = (d < head_dim) ? bf16_to_f32(v_row[d]) : 0.0f;
            acc[i] = fma(acc[i], alpha, p * v_val);
        }
        m_local = m_new;
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_o[4][128];

    if (lane == 0u) {
        s_m[sgitg] = m_local;
        s_l[sgitg] = l_local;
    }
    for (uint i = 0; i < d_iters; ++i) {
        uint d = lane + i * 32u;
        if (d < head_dim) s_o[sgitg][d] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float m_global = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float l_global = 0.0f;
        float w_sg[4];
        for (uint g = 0u; g < 4u; ++g) {
            w_sg[g] = (s_l[g] > 0.0f) ? exp(s_m[g] - m_global) : 0.0f;
            l_global += s_l[g] * w_sg[g];
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        device bf16_t* o_row = out + (ulong(qi) * ulong(num_q_heads) + ulong(hq)) * ulong(head_dim);
        for (uint i = 0; i < d_iters; ++i) {
            uint d = lane + i * 32u;
            if (d < head_dim) {
                float sum_o = s_o[0][d] * w_sg[0] + s_o[1][d] * w_sg[1]
                            + s_o[2][d] * w_sg[2] + s_o[3][d] * w_sg[3];
                o_row[d] = f32_to_bf16(sum_o * inv_l);
            }
        }
    }
}

// ============================================================================
// 3. Specialized Bidirectional DiT / Encoder SDPA with Inline `cond_free` Mask
// ============================================================================

/// Bidirectional MHA SDPA for FlowHead DiT (`B=2, S=23, H=16, D=96`) and AudioFeatureEncoder
/// (`B=1, S=5, H=16, D=64`) with inline branchless `cond_free_layers` history mask:
/// when `cond_free != 0`, keys in `[cond_start, cond_end)` are masked out for queries outside
/// `[cond_start, cond_end)` (exact parity with `groova/model/transformer.py`).
/// Grid: `(H, S, B)` threadgroups, Threadgroup: `(32, 1, 1)` (1 simdgroup per query token!).
kernel void groova_dit_sdpa_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& batch_size [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& cond_free [[buffer(8)]],
    constant uint& cond_start [[buffer(9)]],
    constant uint& cond_end [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y;
    uint b = tgid.z;
    if (h >= num_heads || qi >= seq_len || b >= batch_size) return;

    ulong base_b = ulong(b) * ulong(seq_len) * ulong(num_heads) * ulong(head_dim);
    ulong q_off = base_b + (ulong(qi) * ulong(num_heads) + ulong(h)) * ulong(head_dim);
    device const bf16_t* q_row = q + q_off;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint d_iters = (head_dim + 31u) / 32u;
    for (uint i = 0; i < d_iters; ++i) {
        uint d = lane + i * 32u;
        if (d < head_dim) q_reg[i] = bf16_to_f32(q_row[d]) * scale;
    }

    bool q_is_non_hist = (cond_free != 0u) && (qi < cond_start || qi >= cond_end);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ki = 0u; ki < seq_len; ++ki) {
        if (q_is_non_hist && ki >= cond_start && ki < cond_end) {
            continue;
        }
        ulong kv_off = base_b + (ulong(ki) * ulong(num_heads) + ulong(h)) * ulong(head_dim);
        device const bf16_t* k_row = k + kv_off;
        device const bf16_t* v_row = v + kv_off;

        float dot_val = 0.0f;
        for (uint i = 0; i < d_iters; ++i) {
            uint d = lane + i * 32u;
            if (d < head_dim) dot_val = fma(q_reg[i], bf16_to_f32(k_row[d]), dot_val);
        }
        float score = simd_sum(dot_val);

        float m_new = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float p = exp(score - m_new);
        l_val = l_val * alpha + p;
        for (uint i = 0; i < d_iters; ++i) {
            uint d = lane + i * 32u;
            float vv = (d < head_dim) ? bf16_to_f32(v_row[d]) : 0.0f;
            acc[i] = fma(acc[i], alpha, p * vv);
        }
        m_val = m_new;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device bf16_t* o_row = out + q_off;
    for (uint i = 0; i < d_iters; ++i) {
        uint d = lane + i * 32u;
        if (d < head_dim) o_row[d] = f32_to_bf16(acc[i] * inv_l);
    }
}

/// Fused QKV-split + RoPE + SRAM-cached bidirectional MHA SDPA with inline `cond_free_layers` mask
/// for FlowHead DiT (`B=2, S=23, H=16, D=96`) and AudioFeatureEncoder (`B=1, S=5, H=16, D=64`).
/// Eliminates all intermediate Q/K/V global memory writes/reads and cuts K/V DRAM traffic by `S`x.
/// Requires `seq_len <= 32`, `head_dim <= 128`, `head_dim % 2 == 0`.
/// Grid: `(H, B, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 simdgroups sharing `sK` + `sV`).
kernel void groova_fused_rope_dit_sdpa_bf16(
    device const bf16_t* qkv [[buffer(0)]],
    device const float* cos_tbl [[buffer(1)]],
    device const float* sin_tbl [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& batch_size [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& cond_free [[buffer(8)]],
    constant uint& cond_start [[buffer(9)]],
    constant uint& cond_end [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= num_heads || b >= batch_size || seq_len > 32u || head_dim > 128u) return;

    uint half_d = head_dim >> 1;
    uint qkv_stride = 3u * num_heads * head_dim;
    ulong base_qkv_b = ulong(b) * ulong(seq_len) * ulong(qkv_stride);
    ulong k_head_off = ulong(num_heads + h) * ulong(head_dim);
    ulong v_head_off = ulong(2u * num_heads + h) * ulong(head_dim);
    ulong q_head_off = ulong(h) * ulong(head_dim);

    threadgroup bf16_t sK[32 * 128];
    threadgroup bf16_t sV[32 * 128];

    // Phase 1: Cooperatively load K (with RoPE) and V for all `seq_len` positions into 16 KB SRAM.
    for (uint ki = sgitg; ki < seq_len; ki += 4u) {
        device const bf16_t* row_ptr = qkv + base_qkv_b + ulong(ki) * ulong(qkv_stride);
        device const bf16_t* src_k = row_ptr + k_head_off;
        device const bf16_t* src_v = row_ptr + v_head_off;
        ulong r_base = ulong(ki) * ulong(half_d);
        uint s_base = ki * head_dim;
        for (uint d = lane; d < half_d; d += 32u) {
            float c0 = cos_tbl[r_base + d];
            float s0 = sin_tbl[r_base + d];
            float k0 = bf16_to_f32(src_k[d]);
            float k1 = bf16_to_f32(src_k[d + half_d]);
            sK[s_base + d] = f32_to_bf16(k0 * c0 - k1 * s0);
            sK[s_base + d + half_d] = f32_to_bf16(k1 * c0 + k0 * s0);
            sV[s_base + d] = src_v[d];
            sV[s_base + d + half_d] = src_v[d + half_d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: All 4 simdgroups compute queries in parallel directly against SRAM `sK` and `sV`.
    uint d_iters = (head_dim + 31u) / 32u;
    ulong base_out_b = ulong(b) * ulong(seq_len) * ulong(num_heads) * ulong(head_dim);

    for (uint qi = sgitg; qi < seq_len; qi += 4u) {
        device const bf16_t* src_q = qkv + base_qkv_b + ulong(qi) * ulong(qkv_stride) + q_head_off;
        ulong r_base = ulong(qi) * ulong(half_d);
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = 0u; i < d_iters; ++i) {
            uint d = lane + i * 32u;
            if (d < half_d) {
                float x0 = bf16_to_f32(src_q[d]);
                float x1 = bf16_to_f32(src_q[d + half_d]);
                float c0 = cos_tbl[r_base + d];
                float s0 = sin_tbl[r_base + d];
                q_reg[i] = (x0 * c0 - x1 * s0) * scale;
            } else if (d < head_dim) {
                uint d0 = d - half_d;
                float x0 = bf16_to_f32(src_q[d0]);
                float x1 = bf16_to_f32(src_q[d]);
                float c0 = cos_tbl[r_base + d0];
                float s0 = sin_tbl[r_base + d0];
                q_reg[i] = (x1 * c0 + x0 * s0) * scale;
            }
        }

        bool q_is_non_hist = (cond_free != 0u) && (qi < cond_start || qi >= cond_end);
        float m_val = -INFINITY;
        float l_val = 0.0f;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint ki = 0u; ki < seq_len; ++ki) {
            if (q_is_non_hist && ki >= cond_start && ki < cond_end) continue;
            uint s_base = ki * head_dim;
            float dot_val = 0.0f;
            for (uint i = 0u; i < d_iters; ++i) {
                uint d = lane + i * 32u;
                if (d < head_dim) dot_val = fma(q_reg[i], bf16_to_f32(sK[s_base + d]), dot_val);
            }
            float score = simd_sum(dot_val);
            float m_new = max(m_val, score);
            float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
            float p = exp(score - m_new);
            l_val = l_val * alpha + p;
            for (uint i = 0u; i < d_iters; ++i) {
                uint d = lane + i * 32u;
                float vv = (d < head_dim) ? bf16_to_f32(sV[s_base + d]) : 0.0f;
                acc[i] = fma(acc[i], alpha, p * vv);
            }
            m_val = m_new;
        }

        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        device bf16_t* o_row =
            out + base_out_b + (ulong(qi) * ulong(num_heads) + ulong(h)) * ulong(head_dim);
        for (uint i = 0u; i < d_iters; ++i) {
            uint d = lane + i * 32u;
            if (d < head_dim) o_row[d] = f32_to_bf16(acc[i] * inv_l);
        }
    }
}

// ============================================================================
// 4. Zero-Sync FlowHead Conditioning, Packing, and CFM/APG Euler Step
// ============================================================================

/// Applies time-dependent per-channel history noise conditioning in FP32 and writes BF16
/// `[cond_len, feat_dim]` ready for `cond_proj`.
/// Grid: `(cond_len * feat_dim)` threads.
kernel void groova_history_noise_bf16(
    device const float* cond_f32 [[buffer(0)]],
    device const float* noise_f32 [[buffer(1)]],
    device const uchar* cond_mask [[buffer(2)]],
    device const float* mean_f32 [[buffer(3)]],
    device const float* std_f32 [[buffer(4)]],
    device bf16_t* out_bf16 [[buffer(5)]],
    constant uint& cond_len [[buffer(6)]],
    constant uint& feat_dim [[buffer(7)]],
    constant float& t_val [[buffer(8)]],
    constant float& amax [[buffer(9)]],
    constant uint& enabled [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = cond_len * feat_dim;
    if (gid >= total) return;
    uint frame = gid / feat_dim;
    uint ch = gid % feat_dim;

    float c = cond_f32[gid];
    if (enabled == 0u) {
        out_bf16[gid] = f32_to_bf16(c);
        return;
    }
    if (cond_mask[frame] == 0u) {
        out_bf16[gid] = f32_to_bf16(0.0f);
        return;
    }
    float a = amax * clamp(t_val, 0.0f, 1.0f);
    float m = mean_f32[ch];
    float s = std_f32[ch];
    float coef = sqrt(max(0.0f, 1.0f - a * a)) - 1.0f;
    float noisy = c + coef * (c - m) + a * s * noise_f32[gid];
    out_bf16[gid] = f32_to_bf16(noisy);
}

/// Packs CFG batch (`B=2`, `seq_len = mu_tokens + 1 + cond_len + patch_size`) into
/// `dit_in[2, seq_len, hidden]` in a single pass:
/// - batch 0: `[mu_tokens..., t_emb[step], cond_proj..., x_proj...]`
/// - batch 1: `[0...,         t_emb[step], cond_proj..., x_proj...]`
/// Grid: `(2 * seq_len * hidden)` threads.
kernel void groova_pack_dit_cfg_bf16(
    device const bf16_t* mu [[buffer(0)]],
    device const bf16_t* t_emb_table [[buffer(1)]],
    device const bf16_t* cond_proj [[buffer(2)]],
    device const bf16_t* x_proj [[buffer(3)]],
    device bf16_t* dst [[buffer(4)]],
    constant uint& mu_tokens [[buffer(5)]],
    constant uint& cond_len [[buffer(6)]],
    constant uint& patch_size [[buffer(7)]],
    constant uint& hidden [[buffer(8)]],
    constant uint& step_idx [[buffer(9)]],
    constant uint& batch_size [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint seq_len = mu_tokens + 1u + cond_len + patch_size;
    uint total = batch_size * seq_len * hidden;
    if (gid >= total) return;

    uint d = gid % hidden;
    uint tmp = gid / hidden;
    uint pos = tmp % seq_len;
    uint b = tmp / seq_len;

    bf16_t val = f32_to_bf16(0.0f);
    if (pos < mu_tokens) {
        if (b == 0u) {
            val = mu[ulong(pos) * ulong(hidden) + ulong(d)];
        }
    } else if (pos == mu_tokens) {
        val = t_emb_table[ulong(step_idx) * ulong(hidden) + ulong(d)];
    } else if (pos < mu_tokens + 1u + cond_len) {
        uint ci = pos - (mu_tokens + 1u);
        val = cond_proj[ulong(ci) * ulong(hidden) + ulong(d)];
    } else {
        uint xi = pos - (mu_tokens + 1u + cond_len);
        val = x_proj[ulong(xi) * ulong(hidden) + ulong(d)];
    }
    dst[gid] = val;
}

/// Extracts the last `patch_size` tokens from both CFG branches `[2, seq_len, hidden]` ->
/// `[2 * patch_size, hidden]`.
/// Grid: `(2 * patch_size * hidden)` threads.
kernel void groova_slice_dit_tail_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& patch_size [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    constant uint& batch_size [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = batch_size * patch_size * hidden;
    if (gid >= total) return;
    uint d = gid % hidden;
    uint tmp = gid / hidden;
    uint p = tmp % patch_size;
    uint b = tmp / patch_size;
    uint src_pos = (seq_len - patch_size) + p;
    dst[gid] = src[(ulong(b) * ulong(seq_len) + ulong(src_pos)) * ulong(hidden) + ulong(d)];
}

/// Single-threadgroup on-device CFM ODE step fusing CFG-Zero*, APG (momentum + orthogonal
/// projection + optional norm threshold), Late-Step CFG-free (`mode == 3`), optional 2nd-order
/// Adams-Bashforth multistep (`ab2_coef > 0`), and BF16 cast for the next DiT call.
/// - `mode`: `0 = CFG-Zero*`, `1 = APG`, `2 = Standard CFG`, `3 = Cond-only (CFG-free)`
/// Grid: `(1, 1, 1)` threadgroup, Threadgroup: `(256, 1, 1)`.
kernel void groova_cfm_step_f32(
    device const bf16_t* pred_both [[buffer(0)]],
    device float* x_f32 [[buffer(1)]],
    device bf16_t* x_bf16 [[buffer(2)]],
    device float* apg_mom [[buffer(3)]],
    device float* prev_v [[buffer(4)]],
    constant uint& n_elem [[buffer(5)]],
    constant uint& mode [[buffer(6)]],
    constant float& dt [[buffer(7)]],
    constant float& cfg_scale [[buffer(8)]],
    constant float& apg_momentum [[buffer(9)]],
    constant float& apg_eta [[buffer(10)]],
    constant float& apg_norm_threshold [[buffer(11)]],
    constant float& ab2_coef [[buffer(12)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float red_a[8];
    threadgroup float red_b[8];
    threadgroup float red_c[8];

    if (mode == 0u) {
        // CFG-Zero*: st_star = dot(cond, uncond) / (||uncond||^2 + 1e-8)
        float dot_acc = 0.0f;
        float norm2_acc = 0.0f;
        for (uint i = tid; i < n_elem; i += 256u) {
            float c = bf16_to_f32(pred_both[i]);
            float u = bf16_to_f32(pred_both[n_elem + i]);
            dot_acc = fma(c, u, dot_acc);
            norm2_acc = fma(u, u, norm2_acc);
        }
        dot_acc = simd_sum(dot_acc);
        norm2_acc = simd_sum(norm2_acc);
        if (lane == 0u) {
            red_a[sgitg] = dot_acc;
            red_b[sgitg] = norm2_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_dot = 0.0f;
        float tot_norm2 = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            tot_dot += red_a[g];
            tot_norm2 += red_b[g];
        }
        float st_star = tot_dot / (tot_norm2 + 1e-8f);
        for (uint i = tid; i < n_elem; i += 256u) {
            float c = bf16_to_f32(pred_both[i]);
            float u = bf16_to_f32(pred_both[n_elem + i]) * st_star;
            float dphi = u + cfg_scale * (c - u);
            float v_eff = (ab2_coef > 0.0f) ? fma(1.0f + ab2_coef, dphi, -ab2_coef * prev_v[i]) : dphi;
            prev_v[i] = dphi;
            float xn = x_f32[i] - dt * v_eff;
            x_f32[i] = xn;
            x_bf16[i] = f32_to_bf16(xn);
        }
    } else if (mode == 1u) {
        // APG: update momentum, optional norm clip, orthogonal/parallel decomposition on cond
        float diff_norm2 = 0.0f;
        float cond_norm2 = 0.0f;
        for (uint i = tid; i < n_elem; i += 256u) {
            float c = bf16_to_f32(pred_both[i]);
            float u = bf16_to_f32(pred_both[n_elem + i]);
            float m_new = (c - u) + apg_momentum * apg_mom[i];
            apg_mom[i] = m_new;
            diff_norm2 = fma(m_new, m_new, diff_norm2);
            cond_norm2 = fma(c, c, cond_norm2);
        }
        diff_norm2 = simd_sum(diff_norm2);
        cond_norm2 = simd_sum(cond_norm2);
        if (lane == 0u) {
            red_a[sgitg] = diff_norm2;
            red_b[sgitg] = cond_norm2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_diff2 = 0.0f;
        float tot_cond2 = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            tot_diff2 += red_a[g];
            tot_cond2 += red_b[g];
        }
        float clip_scale = 1.0f;
        if (apg_norm_threshold > 0.0f) {
            clip_scale = min(1.0f, apg_norm_threshold / (sqrt(tot_diff2) + 1e-8f));
        }
        float inv_cond_norm = 1.0f / (sqrt(tot_cond2) + 1e-8f);

        // Compute dot(guidance, cond_dir)
        float proj_acc = 0.0f;
        for (uint i = tid; i < n_elem; i += 256u) {
            float g_val = apg_mom[i] * clip_scale;
            float c_dir = bf16_to_f32(pred_both[i]) * inv_cond_norm;
            proj_acc = fma(g_val, c_dir, proj_acc);
        }
        proj_acc = simd_sum(proj_acc);
        // Separate threadgroup array `red_c` avoids WAR race with simdgroups still reading `red_a`.
        if (lane == 0u) red_c[sgitg] = proj_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_proj = 0.0f;
        for (uint g = 0u; g < 8u; ++g) tot_proj += red_c[g];

        for (uint i = tid; i < n_elem; i += 256u) {
            float c = bf16_to_f32(pred_both[i]);
            float g_val = apg_mom[i] * clip_scale;
            float c_dir = c * inv_cond_norm;
            float g_par = tot_proj * c_dir;
            float g_orth = g_val - g_par;
            float upd = g_orth + apg_eta * g_par;
            float dphi = c + (cfg_scale - 1.0f) * upd;
            float v_eff = (ab2_coef > 0.0f) ? fma(1.0f + ab2_coef, dphi, -ab2_coef * prev_v[i]) : dphi;
            prev_v[i] = dphi;
            float xn = x_f32[i] - dt * v_eff;
            x_f32[i] = xn;
            x_bf16[i] = f32_to_bf16(xn);
        }
    } else if (mode == 2u) {
        // Standard CFG
        for (uint i = tid; i < n_elem; i += 256u) {
            float c = bf16_to_f32(pred_both[i]);
            float u = bf16_to_f32(pred_both[n_elem + i]);
            float dphi = u + cfg_scale * (c - u);
            float v_eff = (ab2_coef > 0.0f) ? fma(1.0f + ab2_coef, dphi, -ab2_coef * prev_v[i]) : dphi;
            prev_v[i] = dphi;
            float xn = x_f32[i] - dt * v_eff;
            x_f32[i] = xn;
            x_bf16[i] = f32_to_bf16(xn);
        }
    } else {
        // Late-Step CFG-free (`B = 1` conditional branch only)
        for (uint i = tid; i < n_elem; i += 256u) {
            float dphi = bf16_to_f32(pred_both[i]);
            float v_eff = (ab2_coef > 0.0f) ? fma(1.0f + ab2_coef, dphi, -ab2_coef * prev_v[i]) : dphi;
            prev_v[i] = dphi;
            float xn = x_f32[i] - dt * v_eff;
            x_f32[i] = xn;
            x_bf16[i] = f32_to_bf16(xn);
        }
    }
}

// ============================================================================
// 5. FSQ, Token Utilities, On-Device Pos & History Ring Update
// ============================================================================

/// Finite Scalar Quantization: `y = round(tanh(x) * scale) / scale` in-place.
kernel void groova_fsq_tanh_round_bf16(
    device bf16_t* data [[buffer(0)]],
    constant uint& n_elem [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_elem) return;
    float v = tanh(bf16_to_f32(data[gid]));
    float q = rint(v * scale) / scale;
    data[gid] = f32_to_bf16(q);
}

/// Concatenates `a[rows, d_a]` and `b[rows, d_b]` along the last dimension into `out[rows, d_a + d_b]`.
kernel void groova_concat_last_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& d_a [[buffer(4)]],
    constant uint& d_b [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint d_tot = d_a + d_b;
    uint total = rows * d_tot;
    if (gid >= total) return;
    uint r = gid / d_tot;
    uint c = gid % d_tot;
    if (c < d_a) {
        out[gid] = a[ulong(r) * ulong(d_a) + ulong(c)];
    } else {
        out[gid] = b[ulong(r) * ulong(d_b) + ulong(c - d_a)];
    }
}

/// Prepends `cls[1, hidden]` before `patch[patch_size, hidden]` -> `out[patch_size + 1, hidden]`.
kernel void groova_prepend_cls_bf16(
    device const bf16_t* cls_tok [[buffer(0)]],
    device const bf16_t* patch_emb [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& patch_size [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = (patch_size + 1u) * hidden;
    if (gid >= total) return;
    if (gid < hidden) {
        out[gid] = cls_tok[gid];
    } else {
        out[gid] = patch_emb[gid - hidden];
    }
}

/// Shifts sliding history buffer `cond_f32[N, P, D]` left by 1 patch, writes `new_patch[P, D]`
/// at slot `N - 1`, and shifts `cond_mask[N * P]` left by `P` setting the tail `P` entries to 1.
/// Grid: `(1, 1, 1)` threadgroup, Threadgroup: `(256, 1, 1)`.
kernel void groova_shift_history_f32(
    device float* cond_f32 [[buffer(0)]],
    device uchar* cond_mask [[buffer(1)]],
    device const float* new_patch [[buffer(2)]],
    constant uint& n_patches [[buffer(3)]],
    constant uint& patch_size [[buffer(4)]],
    constant uint& feat_dim [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint patch_elems = patch_size * feat_dim;
    for (uint p = 0u; p + 1u < n_patches; ++p) {
        for (uint i = tid; i < patch_elems; i += 256u) {
            cond_f32[p * patch_elems + i] = cond_f32[(p + 1u) * patch_elems + i];
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    uint last_off = (n_patches - 1u) * patch_elems;
    for (uint i = tid; i < patch_elems; i += 256u) {
        cond_f32[last_off + i] = new_patch[i];
    }
    if (tid == 0u) {
        uint total_frames = n_patches * patch_size;
        for (uint f = 0u; f + patch_size < total_frames; ++f) {
            cond_mask[f] = cond_mask[f + patch_size];
        }
        for (uint f = total_frames - patch_size; f < total_frames; ++f) {
            cond_mask[f] = 1u;
        }
    }
}

/// Increments on-device scalar position `dev_pos[0]` by `delta`.
kernel void groova_devpos_add_u32(
    device uint* dev_pos [[buffer(0)]],
    constant uint& delta [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) dev_pos[0] += delta;
}

/// Zero-fills an FP32 buffer of `n_elem` elements on-device.
kernel void groova_zero_f32(
    device float* dst [[buffer(0)]],
    constant uint& n_elem [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n_elem) dst[gid] = 0.0f;
}

// ============================================================================
// 6. BigVGAN v2 48 kHz Stereo MSVAE FP32 Kernels
// ============================================================================

/// 1D `im2col` (`[T_in, C_in] -> [T_out, K * C_in]`) with zero padding for accelerating heavy
/// BigVGAN `Conv1d` stages via `SharedF32Ops` Metal 4 NAX / `simdgroup_matrix` GEMM.
kernel void groova_im2col_1d_f32(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant uint& t_in [[buffer(2)]],
    constant uint& t_out [[buffer(3)]],
    constant uint& c_in [[buffer(4)]],
    constant uint& kernel_size [[buffer(5)]],
    constant uint& stride [[buffer(6)]],
    constant uint& dilation [[buffer(7)]],
    constant int& pad_left [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col_idx = gid.x;
    uint to = gid.y;
    uint k_c = kernel_size * c_in;
    if (col_idx >= k_c || to >= t_out) return;

    uint k = col_idx / c_in;
    uint c = col_idx % c_in;
    int ti = int(to * stride) + int(k * dilation) - pad_left;
    float v = (ti >= 0 && ti < int(t_in)) ? x[ulong(ti) * ulong(c_in) + ulong(c)] : 0.0f;
    col[ulong(to) * ulong(k_c) + ulong(col_idx)] = v;
}

/// Direct FP32 1D convolution (`[T_in, C_in] -> [T_out, C_out]`) for small-channel stages
/// (e.g. `C <= 48` and final `12 -> 2` stereo `conv_post`).
kernel void groova_conv1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_in [[buffer(4)]],
    constant uint& t_out [[buffer(5)]],
    constant uint& c_in [[buffer(6)]],
    constant uint& c_out [[buffer(7)]],
    constant uint& kernel_size [[buffer(8)]],
    constant uint& stride [[buffer(9)]],
    constant uint& dilation [[buffer(10)]],
    constant int& pad_left [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint to = gid.y;
    if (co >= c_out || to >= t_out) return;

    device const float* w_co = w + ulong(co) * ulong(kernel_size) * ulong(c_in);
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = int(to * stride) + int(k * dilation) - pad_left;
        if (ti < 0 || ti >= int(t_in)) continue;
        device const float* x_ti = x + ulong(ti) * ulong(c_in);
        device const float* w_k = w_co + ulong(k) * ulong(c_in);
        for (uint ci = 0u; ci < c_in; ++ci) {
            acc = fma(x_ti[ci], w_k[ci], acc);
        }
    }
    y[ulong(to) * ulong(c_out) + ulong(co)] = acc;
}

/// Phase-grouped 32x32x32 `simdgroup_float8x8` Implicit-GEMM FP32 `ConvTranspose1d`
/// (`x[T_in, C_in]`, `w[C_out, K, C_in]`, `y[T_out, C_out]`, integrated `left_skip`).
/// Grid: `(ceil(C_out / 32), ceil(num_q / 32), stride)`, Threadgroup: `(128, 1, 1)`.
kernel void groova_conv_transpose1d_tiled_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_in [[buffer(4)]],
    constant uint& t_out_len [[buffer(5)]],
    constant uint& left_skip [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint phase = tgid.z;
    uint co0 = tgid.x * BN;
    if (phase >= stride || co0 >= c_out) return;

    uint q_min = left_skip / stride;
    uint q_base = q_min + tgid.y * BM;
    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool x_vec = ((c_in & 3u) == 0u) && ((((ulong)x) & 15ul) == 0ul);
    bool w_vec = ((c_in & 3u) == 0u) && ((((ulong)w) & 15ul) == 0ul);

    for (uint k = phase; k < kernel_size; k += stride) {
        uint j = k / stride;
        for (uint ci0 = 0; ci0 < c_in; ci0 += BK) {
            bool full_ci = (ci0 + BK <= c_in);
            for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint q = q_base + r;
                uint t_raw = q * stride + phase;
                uint co = co0 + r;

                threadgroup float* dst_a = sA + r * BK_PAD + c;
                if (t_raw >= left_skip && (t_raw - left_skip) < t_out_len && q >= j && (q - j) < t_in) {
                    device const float* xp = x + ulong(q - j) * ulong(c_in) + ulong(ci0 + c);
                    if (full_ci && x_vec) {
                        *reinterpret_cast<threadgroup float4*>(dst_a) =
                            *reinterpret_cast<device const float4*>(xp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4u; ++i) {
                            uint gci = ci0 + c + i;
                            dst_a[i] = (gci < c_in) ? xp[i] : 0.0f;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
                }

                threadgroup float* dst_b = sB + r * BK_PAD + c;
                if (co < c_out) {
                    device const float* wp = w + (ulong(co) * ulong(kernel_size) + ulong(k)) * ulong(c_in) + ulong(ci0 + c);
                    if (full_ci && w_vec) {
                        *reinterpret_cast<threadgroup float4*>(dst_b) =
                            *reinterpret_cast<device const float4*>(wp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4u; ++i) {
                            uint gci = ci0 + c + i;
                            dst_b[i] = (gci < c_in) ? wp[i] : 0.0f;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < BK; kk += 8u) {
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
    }

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint t_raw = (q_base + r) * stride + phase;
        uint co = co0 + c;
        if (t_raw >= left_skip && (t_raw - left_skip) < t_out_len && co < c_out) {
            uint out_idx = t_raw - left_skip;
            float v = sA[idx];
            if (has_bias != 0u) v += bias[co];
            y[ulong(out_idx) * ulong(c_out) + ulong(co)] = v;
        }
    }
}

/// General FP32 `ConvTranspose1d` fallback for small channel stages (`c_in < 16 || c_out < 16`).
kernel void groova_conv_transpose1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_in [[buffer(4)]],
    constant uint& t_out_len [[buffer(5)]],
    constant uint& left_skip [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint out_idx = gid.y;
    if (co >= c_out || out_idx >= t_out_len) return;

    uint t_raw = left_skip + out_idx;
    device const float* w_co = w + ulong(co) * ulong(kernel_size) * ulong(c_in);
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    uint k_start = t_raw % stride;
    for (uint k = k_start; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        device const float* x_ti = x + ulong(ti) * ulong(c_in);
        device const float* w_k = w_co + ulong(k) * ulong(c_in);
        for (uint ci = 0u; ci < c_in; ++ci) {
            acc = fma(x_ti[ci], w_k[ci], acc);
        }
    }
    y[ulong(out_idx) * ulong(c_out) + ulong(co)] = acc;
}

/// Fully fused BigVGAN `Activation1d(SnakeBeta)`:
/// `EdgePad(3,3) + 6-tap 2x Kaiser-Sinc upsample + SnakeBeta + EdgePad(5,6) + 12-tap 2x downsample`
/// in threadgroup SRAM with zero `2*T*C` DRAM traffic.
/// Grid: `(ceil(C / 32), ceil(T / 32), 1)` threadgroups, Threadgroup: `(32, 8, 1)`.
kernel void groova_kaiser_act1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w_up_even [[buffer(1)]],
    device const float* w_up_odd [[buffer(2)]],
    device const float* w_dn [[buffer(3)]],
    device const float* exp_alpha [[buffer(4)]],
    device const float* inv_beta [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint& t_len [[buffer(7)]],
    constant uint& channels [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    constexpr uint BT = 32u;
    constexpr uint BC = 32u;
    constexpr uint NX = BT + 12u;
    constexpr uint NU = 2u * BT + 10u;

    uint c = tgid.x * BC + tid.x;
    uint t0 = tgid.y * BT;
    if (t0 >= t_len) return;

    bool valid_c = (c < channels);
    int max_x = int(t_len) - 1;
    int max_u = int(2u * t_len) - 1;
    int x_base = int(t0) - 6;
    int u_base = int(2u * t0) - 5;

    threadgroup float sX[NX][BC];
    threadgroup float sU[NU][BC];

    for (uint xi = tid.y; xi < NX; xi += 8u) {
        if (valid_c) {
            int ti = clamp(x_base + int(xi), 0, max_x);
            sX[xi][tid.x] = x[ulong(ti) * ulong(channels) + ulong(c)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ea = valid_c ? exp_alpha[c] : 0.0f;
    float ib = valid_c ? inv_beta[c] : 0.0f;
    float we[6];
    float wo[6];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 6; ++k) {
        we[k] = w_up_even[k];
        wo[k] = w_up_odd[k];
    }

    for (uint ui = tid.y; ui < NU; ui += 8u) {
        if (valid_c) {
            int u_clamped = clamp(u_base + int(ui), 0, max_u);
            int t_base = u_clamped >> 1;
            bool is_odd = (u_clamped & 1) != 0;
            int start = t_base + (is_odd ? -2 : -3);
            float v = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 6; ++k) {
                int ti = clamp(start + k, 0, max_x);
                int xi = ti - x_base;
                v = fma(sX[xi][tid.x], is_odd ? wo[k] : we[k], v);
            }
            float s = precise::sin(v * ea);
            sU[ui][tid.x] = fma(ib, s * s, v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float wd[12];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 12; ++k) {
        wd[k] = w_dn[k];
    }
    for (uint ti_local = tid.y; ti_local < BT; ti_local += 8u) {
        uint to = t0 + ti_local;
        if (valid_c && to < t_len) {
            uint u0 = 2u * ti_local;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 12u; ++k) {
                acc = fma(sU[u0 + k][tid.x], wd[k], acc);
            }
            y[ulong(to) * ulong(channels) + ulong(c)] = acc;
        }
    }
}

/// Elementwise FP32 residual accumulate `dst[i] = dst[i] + src[i] * scale`.
kernel void groova_add_scaled_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& n_elem [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n_elem) dst[gid] = fma(src[gid], scale, dst[gid]);
}

/// Elementwise FP32 output bounding (`use_tanh != 0 ? tanh(x) : clamp(x, -1, 1)`).
kernel void groova_final_bound_f32(
    device float* data [[buffer(0)]],
    constant uint& n_elem [[buffer(1)]],
    constant uint& use_tanh [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_elem) return;
    float v = data[gid];
    data[gid] = (use_tanh != 0u) ? tanh(v) : clamp(v, -1.0f, 1.0f);
}
