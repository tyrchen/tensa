#include <metal_stdlib>
using namespace metal;

typedef ushort bf16_t;

static inline float bf16_to_f32(bf16_t v) {
    return as_type<float>(uint(v) << 16);
}

static inline bf16_t f32_to_bf16(float v) {
    uint bits = as_type<uint>(v);
    uint lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return bf16_t(bits >> 16);
}

static inline float gelu_tanh_f32(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float k = 0.7978845608028654f;
    float inner = k * (x + 0.044715f * x * x * x);
    inner = clamp(inner, -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

/// LayerNorm over rows `[M, D]` with optional affine weight/bias (`has_affine`: 0 or 1).
/// Grid: (M, 1, 1), Threadgroup: (256, 1, 1).
kernel void wan_layernorm_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* weight [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& d_dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& has_affine [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];
    ulong base = ulong(row) * ulong(d_dim);

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]);
        local_sum += v;
        local_sq = fma(v, v, local_sq);
    }
    local_sum = simd_sum(local_sum);
    local_sq = simd_sum(local_sq);
    if (lane == 0u) {
        s_sum[sg] = local_sum;
        s_sq[sg] = local_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sm = (lane < 8u) ? s_sum[lane] : 0.0f;
        float sq = (lane < 8u) ? s_sq[lane] : 0.0f;
        sm = simd_sum(sm);
        sq = simd_sum(sq);
        if (lane == 0u) {
            s_sum[0] = sm;
            s_sq[0] = sq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_d = 1.0f / float(d_dim);
    float mean = s_sum[0] * inv_d;
    float var = max(s_sq[0] * inv_d - mean * mean, 0.0f);
    float inv_std = rsqrt(var + eps);

    for (uint c = tid; c < d_dim; c += 256u) {
        float v = (bf16_to_f32(x[base + c]) - mean) * inv_std;
        if (has_affine != 0u) {
            v = fma(v, bf16_to_f32(weight[c]), bf16_to_f32(bias[c]));
        }
        out[base + c] = f32_to_bf16(v);
    }
}

/// Fused AdaLN-Zero modulation: `out[r, c] = LayerNorm(x[r, c]) * (1 + scale[c]) + shift[c]`.
/// Grid: (M, 1, 1), Threadgroup: (256, 1, 1).
kernel void wan_adaln_modulate_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const float* shift [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& d_dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];
    ulong base = ulong(row) * ulong(d_dim);

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]);
        local_sum += v;
        local_sq = fma(v, v, local_sq);
    }
    local_sum = simd_sum(local_sum);
    local_sq = simd_sum(local_sq);
    if (lane == 0u) {
        s_sum[sg] = local_sum;
        s_sq[sg] = local_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sm = (lane < 8u) ? s_sum[lane] : 0.0f;
        float sq = (lane < 8u) ? s_sq[lane] : 0.0f;
        sm = simd_sum(sm);
        sq = simd_sum(sq);
        if (lane == 0u) {
            s_sum[0] = sm;
            s_sq[0] = sq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_d = 1.0f / float(d_dim);
    float mean = s_sum[0] * inv_d;
    float var = max(s_sq[0] * inv_d - mean * mean, 0.0f);
    float inv_std = rsqrt(var + eps);

    for (uint c = tid; c < d_dim; c += 256u) {
        float n = (bf16_to_f32(x[base + c]) - mean) * inv_std;
        float v = fma(n, 1.0f + scale[c], shift[c]);
        out[base + c] = f32_to_bf16(v);
    }
}

/// Fused gated residual (4 elems/thread): `x[r, c] += gate[c] * h[r, c]`.
kernel void wan_gate_residual_bf16(
    device bf16_t* x [[buffer(0)]],
    device const bf16_t* h [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    constant uint& d_dim [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx4 = gid * 4u;
    if (idx4 >= total) return;
    uint end = min(idx4 + 4u, total);
    for (uint i = idx4; i < end; ++i) {
        uint c = i % d_dim;
        float v = fma(gate[c], bf16_to_f32(h[i]), bf16_to_f32(x[i]));
        x[i] = f32_to_bf16(v);
    }
}

/// RMSNorm over rows `[M, D]` with BF16 weight `[D]` (Wan QK-norm across full dim & UMT5 norm).
/// Grid: (M, 1, 1), Threadgroup: (256, 1, 1).
kernel void wan_rmsnorm_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* weight [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& d_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sq[8];
    ulong base = ulong(row) * ulong(d_dim);

    float local_sq = 0.0f;
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]);
        local_sq = fma(v, v, local_sq);
    }
    local_sq = simd_sum(local_sq);
    if (lane == 0u) s_sq[sg] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sq = (lane < 8u) ? s_sq[lane] : 0.0f;
        sq = simd_sum(sq);
        if (lane == 0u) s_sq[0] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = rsqrt(s_sq[0] / float(d_dim) + eps);
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]) * inv_rms * bf16_to_f32(weight[c]);
        out[base + c] = f32_to_bf16(v);
    }
}

/// In-place Wan 3D Factorized RoPE on `[L, H, D_h]` using `(cos, sin)` of shape `[L, D_h / 2]`.
/// Grid: (L * H * (D_h / 2), 1, 1).
kernel void wan_rope_3d_bf16(
    device bf16_t* x [[buffer(0)]],
    device const float* cos_tbl [[buffer(1)]],
    device const float* sin_tbl [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    constant uint& total_pairs [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_pairs) return;
    uint half_d = head_dim >> 1;
    uint pair_idx = gid % half_d;
    uint rem = gid / half_d;
    uint tok = rem / num_heads;
    ulong tbl_idx = ulong(tok) * ulong(half_d) + ulong(pair_idx);
    float c = cos_tbl[tbl_idx];
    float s = sin_tbl[tbl_idx];
    ulong elem = ulong(gid) << 1;
    float x0 = bf16_to_f32(x[elem]);
    float x1 = bf16_to_f32(x[elem + 1u]);
    x[elem]      = f32_to_bf16(x0 * c - x1 * s);
    x[elem + 1u] = f32_to_bf16(x1 * c + x0 * s);
}

/// Tiled simdgroup_matrix FlashAttention-2 SDPA (`BQ=32, BK=32`, 4 simdgroups = 128 threads)
/// for Wan 2.2 DiT Self-Attention and Cross-Attention (`head_dim == 64` or `128`, unmasked).
/// Uses `half` threadgroup tiles (~24 KiB < 32 KiB Metal limit) with FP32 accumulators.
/// Grid: (num_heads, ceil(l_q / 32), 1), Threadgroup: (128, 1, 1).
kernel void wan_sdpa_fa2_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    constant uint& l_k [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D_PAD = 136u; // 128 + 8 half padding

    uint h = tgid.x;
    uint q_base = tgid.y * BQ;
    if (h >= num_heads || q_base >= l_q) return;

    ulong stride = ulong(num_heads) * ulong(head_dim);
    ulong h_off = ulong(h) * ulong(head_dim);
    uint d_chunks = head_dim >> 3; // 8 (D=64) or 16 (D=128)

    // Total threadgroup memory: 8704 + 8704 + 4096 + 2048 + 384 = 23,936 B (< 32,768 B limit).
    threadgroup half sQ[BQ * D_PAD];
    threadgroup half sK[BK * D_PAD];
    threadgroup float sS[BQ * BK];
    threadgroup half sP[BQ * BK];
    threadgroup float sMax[BQ];
    threadgroup float sSum[BQ];
    threadgroup float sAlpha[BQ];

    for (uint idx = tid; idx < BQ * head_dim; idx += 128u) {
        uint r = idx / head_dim;
        uint d = idx % head_dim;
        uint gq = q_base + r;
        float qv = (gq < l_q) ? bf16_to_f32(q[ulong(gq) * stride + h_off + d]) : 0.0f;
        sQ[r * D_PAD + d] = half(clamp(qv, -65000.0f, 65000.0f));
    }
    if (tid < BQ) {
        sMax[tid] = -INFINITY;
        sSum[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups each own 8 rows of Q (sg * 8 .. sg * 8 + 8) and all D columns.
    uint sg_q0 = sg * 8u;
    simdgroup_float8x8 o_acc[16];
    for (uint dc = 0u; dc < 16u; ++dc) {
        o_acc[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0u; k0 < l_k; k0 += BK) {
        uint k_lim = min(BK, l_k - k0);
        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            uint r = idx / head_dim;
            uint d = idx % head_dim;
            uint gk = k0 + r;
            float kv = (r < k_lim) ? bf16_to_f32(k[ulong(gk) * stride + h_off + d]) : 0.0f;
            sK[r * D_PAD + d] = half(clamp(kv, -65000.0f, 65000.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[8, 32] = Q[sg_q0..+8, D] @ K[0..32, D]^T (4 blocks of 8x8, FP32 accumulation)
        simdgroup_float8x8 s_mat[4];
        for (uint ni = 0u; ni < 4u; ++ni) {
            s_mat[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_half8x8 q_m;
            simdgroup_load(q_m, sQ + sg_q0 * D_PAD + d0, D_PAD);
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_half8x8 k_m;
                simdgroup_load(k_m, sK + (ni * 8u) * D_PAD + d0, D_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat[ni], q_m, k_m, s_mat[ni]);
            }
        }
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(s_mat[ni], sS + sg_q0 * BK + ni * 8u, BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax: each simdgroup processes its 8 rows (32 lanes = BK = 32)
        for (uint r = sg_q0; r < sg_q0 + 8u; ++r) {
            uint gq = q_base + r;
            bool valid = (gq < l_q) && (lane < k_lim);
            float sc = valid ? (sS[r * BK + lane] * scale) : -INFINITY;
            float rmax = simd_max(sc);
            float pmax = sMax[r];
            float nmax = max(pmax, rmax);
            float alpha = (pmax == -INFINITY || nmax == -INFINITY) ? 0.0f : exp(pmax - nmax);
            float p = (valid && nmax != -INFINITY) ? exp(sc - nmax) : 0.0f;
            float rsum = simd_sum(p);
            sP[r * BK + lane] = half(p);
            if (lane == 0u) {
                sMax[r] = nmax;
                sSum[r] = fma(sSum[r], alpha, rsum);
                sAlpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[BK, head_dim] into sK[r * D_PAD + d]
        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            uint r = idx / head_dim;
            uint d = idx % head_dim;
            uint gk = k0 + r;
            float vv = (r < k_lim) ? bf16_to_f32(v[ulong(gk) * stride + h_off + d]) : 0.0f;
            sK[r * D_PAD + d] = half(clamp(vv, -65000.0f, 65000.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale o_acc by sAlpha[sg_q0..+8] via sS scratch (each sg owns its 8 rows of sS)
        if (k0 > 0u) {
            for (uint dc = 0u; dc < d_chunks; ++dc) {
                simdgroup_store(o_acc[dc], sS + sg_q0 * BK, 8u);
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    uint lr = idx >> 3;
                    sS[sg_q0 * BK + idx] *= sAlpha[sg_q0 + lr];
                }
                simdgroup_load(o_acc[dc], sS + sg_q0 * BK, 8u);
            }
        }

        // O[8, D] += P[8, 32] @ V[32, D]
        for (uint ki = 0u; ki < 4u; ++ki) {
            simdgroup_half8x8 p_m;
            simdgroup_load(p_m, sP + sg_q0 * BK + ki * 8u, BK);
            for (uint dc = 0u; dc < d_chunks; ++dc) {
                simdgroup_half8x8 v_m;
                simdgroup_load(v_m, sK + (ki * 8u) * D_PAD + dc * 8u, D_PAD);
                simdgroup_multiply_accumulate(o_acc[dc], p_m, v_m, o_acc[dc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store normalized O[8, head_dim] directly via sS scratch (4 chunks of 8 cols at a time)
    for (uint dc = 0u; dc < d_chunks; ++dc) {
        simdgroup_store(o_acc[dc], sS + sg_q0 * BK, 8u);
        uint d0 = dc * 8u;
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint lr = idx >> 3;
            uint lc = idx & 7u;
            uint r = sg_q0 + lr;
            uint gq = q_base + r;
            if (gq < l_q) {
                float inv = (sSum[r] > 0.0f) ? (1.0f / sSum[r]) : 0.0f;
                out[ulong(gq) * stride + h_off + d0 + lc] = f32_to_bf16(sS[sg_q0 * BK + idx] * inv);
            }
        }
    }
}

/// Warp-parallel online-softmax SDPA for `[L_q, H, D_h]` x `[L_k, H, D_h]` (supports both Wan DiT
/// self/cross attention and UMT5 attention with optional `key_mask[L_k]` and `rel_bias[H, L_q, L_k]`).
/// Grid: (H, ceil(L_q / 4), 1), Threadgroup: (128, 1, 1) (4 simdgroups per threadgroup).
kernel void wan_sdpa_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device const float* key_mask [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device bf16_t* out [[buffer(5)]],
    constant uint& l_q [[buffer(6)]],
    constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& has_mask [[buffer(11)]],
    constant uint& has_rel_bias [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y * 4u + sgitg;
    if (h >= num_heads || qi >= l_q) return;

    ulong q_off = (ulong(qi) * ulong(num_heads) + ulong(h)) * ulong(head_dim);
    uint d0 = lane;
    uint d1 = lane + 32u;
    uint d2 = lane + 64u;
    uint d3 = lane + 96u;

    float q0 = (d0 < head_dim) ? bf16_to_f32(q[q_off + d0]) * scale : 0.0f;
    float q1 = (d1 < head_dim) ? bf16_to_f32(q[q_off + d1]) * scale : 0.0f;
    float q2 = (d2 < head_dim) ? bf16_to_f32(q[q_off + d2]) * scale : 0.0f;
    float q3 = (d3 < head_dim) ? bf16_to_f32(q[q_off + d3]) * scale : 0.0f;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    ulong rb_row = (ulong(h) * ulong(l_q) + ulong(qi)) * ulong(l_k);
    ulong kv_stride = ulong(num_heads) * ulong(head_dim);
    ulong kv_off = ulong(h) * ulong(head_dim);

    for (uint ki = 0u; ki < l_k; ++ki, kv_off += kv_stride) {
        if (has_mask != 0u && key_mask[ki] <= 0.0f) {
            continue;
        }
        float k0 = (d0 < head_dim) ? bf16_to_f32(k[kv_off + d0]) : 0.0f;
        float k1 = (d1 < head_dim) ? bf16_to_f32(k[kv_off + d1]) : 0.0f;
        float k2 = (d2 < head_dim) ? bf16_to_f32(k[kv_off + d2]) : 0.0f;
        float k3 = (d3 < head_dim) ? bf16_to_f32(k[kv_off + d3]) : 0.0f;

        float dot = fma(q0, k0, fma(q1, k1, fma(q2, k2, q3 * k3)));
        float score = simd_sum(dot);
        if (has_rel_bias != 0u) {
            score += rel_bias[rb_row + ki];
        }

        float m_new = max(m_i, score);
        float alpha = (m_i > -1e20f) ? exp(m_i - m_new) : 0.0f;
        float p = exp(score - m_new);

        float v0 = (d0 < head_dim) ? bf16_to_f32(v[kv_off + d0]) : 0.0f;
        float v1 = (d1 < head_dim) ? bf16_to_f32(v[kv_off + d1]) : 0.0f;
        float v2 = (d2 < head_dim) ? bf16_to_f32(v[kv_off + d2]) : 0.0f;
        float v3 = (d3 < head_dim) ? bf16_to_f32(v[kv_off + d3]) : 0.0f;

        acc0 = fma(p, v0, acc0 * alpha);
        acc1 = fma(p, v1, acc1 * alpha);
        acc2 = fma(p, v2, acc2 * alpha);
        acc3 = fma(p, v3, acc3 * alpha);
        l_i = fma(l_i, alpha, p);
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (d0 < head_dim) out[q_off + d0] = f32_to_bf16(acc0 * inv_l);
    if (d1 < head_dim) out[q_off + d1] = f32_to_bf16(acc1 * inv_l);
    if (d2 < head_dim) out[q_off + d2] = f32_to_bf16(acc2 * inv_l);
    if (d3 < head_dim) out[q_off + d3] = f32_to_bf16(acc3 * inv_l);
}

/// Elementwise GELU(tanh) in BF16 (4 elems/thread).
kernel void wan_gelu_tanh_bf16(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx4 = gid * 4u;
    if (idx4 >= count) return;
    uint end = min(idx4 + 4u, count);
    for (uint i = idx4; i < end; ++i) {
        out[i] = f32_to_bf16(gelu_tanh_f32(bf16_to_f32(x[i])));
    }
}

/// UMT5 gated GELU: `out[i] = GELU(tanh)(a[i]) * b[i]` in BF16 (4 elems/thread).
kernel void wan_gated_gelu_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx4 = gid * 4u;
    if (idx4 >= count) return;
    uint end = min(idx4 + 4u, count);
    for (uint i = idx4; i < end; ++i) {
        out[i] = f32_to_bf16(gelu_tanh_f32(bf16_to_f32(a[i])) * bf16_to_f32(b[i]));
    }
}

/// Elementwise BF16 add: `dst[i] = a[i] + b[i]` (4 elems/thread).
kernel void wan_add_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx4 = gid * 4u;
    if (idx4 >= count) return;
    uint end = min(idx4 + 4u, count);
    for (uint i = idx4; i < end; ++i) {
        dst[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
    }
}

/// Wan 3D VAE Channel RMSNorm over `[C, T*H*W]` FP32.
kernel void wan_vae_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& spatial_total [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (pos >= spatial_total) return;
    threadgroup float s_sq[8];
    float local_sq = 0.0f;
    for (uint c = tid; c < channels; c += 256u) {
        float v = x[ulong(c) * ulong(spatial_total) + ulong(pos)];
        local_sq = fma(v, v, local_sq);
    }
    local_sq = simd_sum(local_sq);
    if (lane == 0u) s_sq[sg] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sq = (lane < 8u) ? s_sq[lane] : 0.0f;
        sq = simd_sum(sq);
        if (lane == 0u) s_sq[0] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt(s_sq[0] / float(channels) + eps);
    for (uint c = tid; c < channels; c += 256u) {
        ulong idx = ulong(c) * ulong(spatial_total) + ulong(pos);
        out[idx] = x[idx] * inv_rms * gamma[c];
    }
}

/// Wan 3D VAE SiLU in FP32.
kernel void wan_vae_silu_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = x[gid];
    out[gid] = v / (1.0f + exp(-v));
}

/// Wan 3D VAE elementwise FP32 add.
kernel void wan_vae_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = a[gid] + b[gid];
}

/// Wan 3D VAE 2x spatial nearest-neighbor upsample `[C, T, H, W] -> [C, T, 2H, 2W]`.
kernel void wan_vae_upsample2d_nearest_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant uint& t_dim [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h_out = h_in * 2u;
    uint w_out = w_in * 2u;
    ulong total = ulong(channels) * ulong(t_dim) * ulong(h_out) * ulong(w_out);
    if (ulong(gid) >= total) return;
    uint ow = gid % w_out;
    uint rem = gid / w_out;
    uint oh = rem % h_out;
    rem /= h_out;
    uint ot = rem % t_dim;
    uint oc = rem / t_dim;
    ulong in_idx = (((ulong(oc) * t_dim + ot) * h_in + (oh >> 1)) * w_in) + (ow >> 1);
    out[gid] = x[in_idx];
}

struct WanConv3dParams {
    uint c_in;
    uint c_out;
    uint t_in;
    uint h_in;
    uint w_in;
    uint t_out;
    uint h_out;
    uint w_out;
    uint kt;
    uint kh;
    uint kw;
    uint st;
    uint sh;
    uint sw;
    uint pad_h;
    uint pad_w;
    uint pad_t_left;
    uint cache_t;
    uint has_bias;
};

kernel void wan_vae_conv3d_causal_f32(
    device const float* x [[buffer(0)]],
    device const float* cache [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant WanConv3dParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.c_out) * ulong(p.t_out) * ulong(p.h_out) * ulong(p.w_out);
    if (ulong(gid) >= total) return;

    uint ow = gid % p.w_out;
    uint rem = gid / p.w_out;
    uint oh = rem % p.h_out;
    rem /= p.h_out;
    uint ot = rem % p.t_out;
    uint oc = rem / p.t_out;

    float acc = (p.has_bias != 0u) ? bias[oc] : 0.0f;
    ulong w_oc_base = ulong(oc) * ulong(p.c_in) * ulong(p.kt * p.kh * p.kw);
    ulong in_hw = ulong(p.h_in) * ulong(p.w_in);
    ulong in_thw = ulong(p.t_in) * in_hw;
    ulong cache_thw = ulong(p.cache_t) * in_hw;

    int t_base = int(ot * p.st) - int(p.pad_t_left);
    int h_base = int(oh * p.sh) - int(p.pad_h);
    int w_base = int(ow * p.sw) - int(p.pad_w);

    for (uint ic = 0u; ic < p.c_in; ++ic) {
        ulong w_ic_base = w_oc_base + ulong(ic) * ulong(p.kt * p.kh * p.kw);
        ulong x_ic_base = ulong(ic) * in_thw;
        ulong c_ic_base = ulong(ic) * cache_thw;
        for (uint dt = 0u; dt < p.kt; ++dt) {
            int it = t_base + int(dt);
            bool from_cache = false;
            uint t_idx = 0u;
            if (it < 0) {
                int ci = int(p.cache_t) + it;
                if (ci < 0 || uint(ci) >= p.cache_t) continue;
                from_cache = true;
                t_idx = uint(ci);
            } else if (uint(it) >= p.t_in) {
                continue;
            } else {
                t_idx = uint(it);
            }
            for (uint dh = 0u; dh < p.kh; ++dh) {
                int ih = h_base + int(dh);
                if (ih < 0 || uint(ih) >= p.h_in) continue;
                for (uint dw = 0u; dw < p.kw; ++dw) {
                    int iw = w_base + int(dw);
                    if (iw < 0 || uint(iw) >= p.w_in) continue;
                    float xv = from_cache
                        ? cache[c_ic_base + ulong(t_idx) * in_hw + ulong(ih) * p.w_in + ulong(iw)]
                        : x[x_ic_base + ulong(t_idx) * in_hw + ulong(ih) * p.w_in + ulong(iw)];
                    ulong w_idx = w_ic_base + ulong((dt * p.kh + dh) * p.kw + dw);
                    acc = fma(xv, weight[w_idx], acc);
                }
            }
        }
    }
    out[gid] = acc;
}

struct WanIm2Col3dParams {
    uint c_in;
    uint t_in;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    uint t_out_start;
    uint h_out_start;
    uint strip_rows;
    uint kt;
    uint kh;
    uint kw;
    uint st;
    uint sh;
    uint sw;
    uint pad_t_left;
    uint pad_h_top;
    uint pad_w_left;
    uint cache_t;
};

/// Vectorized 128-bit (`uint4`, 8xBF16/thread) causal 3D im2col gather when `c_in % 8 == 0`.
kernel void wan_im2col_3d_vec8_bf16(
    device const uint4* x [[buffer(0)]],
    device const uint4* cache [[buffer(1)]],
    device uint4* cols [[buffer(2)]],
    constant WanIm2Col3dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c8 = p.c_in >> 3;
    uint k_taps = p.kt * p.kh * p.kw;
    ulong k_total8 = ulong(k_taps) * ulong(c8);
    ulong total8 = ulong(p.strip_rows) * k_total8;
    if (ulong(gid) >= total8) return;

    uint ic8 = uint(ulong(gid) % ulong(c8));
    ulong rem = ulong(gid) / ulong(c8);
    uint tap = uint(rem % ulong(k_taps));
    ulong row_local = rem / ulong(k_taps);

    uint dw = tap % p.kw;
    uint rem_t = tap / p.kw;
    uint dh = rem_t % p.kh;
    uint dt = rem_t / p.kh;

    ulong row_global = (ulong(p.t_out_start) * p.h_out + ulong(p.h_out_start)) * p.w_out + row_local;
    uint ow = uint(row_global % ulong(p.w_out));
    ulong row_hw = row_global / ulong(p.w_out);
    uint oh = uint(row_hw % ulong(p.h_out));
    uint ot = uint(row_hw / ulong(p.h_out));

    int it = int(ot * p.st) + int(dt) - int(p.pad_t_left);
    int ih = int(oh * p.sh) + int(dh) - int(p.pad_h_top);
    int iw = int(ow * p.sw) + int(dw) - int(p.pad_w_left);

    if (ih < 0 || uint(ih) >= p.h_in || iw < 0 || uint(iw) >= p.w_in) {
        cols[gid] = uint4(0u);
        return;
    }

    if (it < 0) {
        int ci = int(p.cache_t) + it;
        if (ci < 0 || uint(ci) >= p.cache_t) {
            cols[gid] = uint4(0u);
            return;
        }
        ulong idx8 = ((ulong(ci) * p.h_in + ulong(ih)) * p.w_in + ulong(iw)) * ulong(c8) + ic8;
        cols[gid] = cache[idx8];
    } else if (uint(it) >= p.t_in) {
        cols[gid] = uint4(0u);
    } else {
        ulong idx8 = ((ulong(it) * p.h_in + ulong(ih)) * p.w_in + ulong(iw)) * ulong(c8) + ic8;
        cols[gid] = x[idx8];
    }
}

kernel void wan_im2col_3d_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* cache [[buffer(1)]],
    device ushort* cols [[buffer(2)]],
    constant WanIm2Col3dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint k_taps = p.kt * p.kh * p.kw;
    ulong k_total = ulong(k_taps) * ulong(p.c_in);
    ulong total = ulong(p.strip_rows) * k_total;
    if (ulong(gid) >= total) return;

    uint ic = uint(ulong(gid) % ulong(p.c_in));
    ulong rem = ulong(gid) / ulong(p.c_in);
    uint tap = uint(rem % ulong(k_taps));
    ulong row_local = rem / ulong(k_taps);

    uint dw = tap % p.kw;
    uint rem_t = tap / p.kw;
    uint dh = rem_t % p.kh;
    uint dt = rem_t / p.kh;

    ulong row_global = (ulong(p.t_out_start) * p.h_out + ulong(p.h_out_start)) * p.w_out + row_local;
    uint ow = uint(row_global % ulong(p.w_out));
    ulong row_hw = row_global / ulong(p.w_out);
    uint oh = uint(row_hw % ulong(p.h_out));
    uint ot = uint(row_hw / ulong(p.h_out));

    int it = int(ot * p.st) + int(dt) - int(p.pad_t_left);
    int ih = int(oh * p.sh) + int(dh) - int(p.pad_h_top);
    int iw = int(ow * p.sw) + int(dw) - int(p.pad_w_left);

    if (ih < 0 || uint(ih) >= p.h_in || iw < 0 || uint(iw) >= p.w_in) {
        cols[gid] = 0u;
        return;
    }

    if (it < 0) {
        int ci = int(p.cache_t) + it;
        if (ci < 0 || uint(ci) >= p.cache_t) {
            cols[gid] = 0u;
            return;
        }
        ulong idx = ((ulong(ci) * p.h_in + ulong(ih)) * p.w_in + ulong(iw)) * p.c_in + ic;
        cols[gid] = cache[idx];
    } else if (uint(it) >= p.t_in) {
        cols[gid] = 0u;
    } else {
        ulong idx = ((ulong(it) * p.h_in + ulong(ih)) * p.w_in + ulong(iw)) * p.c_in + ic;
        cols[gid] = x[idx];
    }
}

/// Nearest-neighbor 2x spatial upsample in channel-last `[T, H, W, C]` BF16.
kernel void wan_upsample_2x_nhwc_bf16(
    device const ushort* x [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant uint& t_dim [[buffer(2)]],
    constant uint& h_in [[buffer(3)]],
    constant uint& w_in [[buffer(4)]],
    constant uint& c_dim [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h_out = h_in * 2u;
    uint w_out = w_in * 2u;
    ulong total = ulong(t_dim) * h_out * w_out * c_dim;
    if (ulong(gid) >= total) return;
    uint ic = uint(ulong(gid) % c_dim);
    ulong rem = ulong(gid) / c_dim;
    uint ow = uint(rem % w_out);
    rem /= w_out;
    uint oh = uint(rem % h_out);
    uint ot = uint(rem / h_out);
    ulong src = ((ulong(ot) * h_in + (oh >> 1)) * w_in + (ow >> 1)) * c_dim + ic;
    out[gid] = x[src];
}

/// Temporal 2x unshuffle `[T, H, W, 2*C] -> [2*T, H, W, C]` matching Wan `Resample::upsample3d`.
kernel void wan_time_unshuffle_2x_nhwc_bf16(
    device const ushort* x [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant uint& t_in [[buffer(2)]],
    constant uint& hw [[buffer(3)]],
    constant uint& c_dim [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(t_in) * 2u * hw * c_dim;
    if (ulong(gid) >= total) return;
    uint ic = uint(ulong(gid) % c_dim);
    ulong rem = ulong(gid) / c_dim;
    uint pos = uint(rem % hw);
    uint ot = uint(rem / hw);
    uint it = ot >> 1;
    uint half_sel = ot & 1u;
    ulong src = (ulong(it) * hw + pos) * (2u * c_dim) + ulong(half_sel) * c_dim + ic;
    out[gid] = x[src];
}

/// Warp-parallel single-head spatial self-attention for Wan 3D VAE middle block (`c <= 1024`).
/// 4 simdgroups/threadgroup = 4 queries/threadgroup, hardware `simd_sum`, ZERO threadgroup barriers!
/// Grid: (ceil(hw / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void wan_vae_attn_bf16(
    device const ushort* qkv [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant uint& hw [[buffer(2)]],
    constant uint& c_dim [[buffer(3)]],
    constant float& scale [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr float LOG2_E = 1.4426950408889634f;
    uint qi = tgid * 4u + sg;
    if (qi >= hw) return;

    ulong stride = ulong(3u * c_dim);
    device const ushort* q_row = qkv + ulong(qi) * stride;
    uint chunks = (c_dim + 31u) >> 5;
    float scale_log2 = scale * LOG2_E;

    float q_loc[32];
    float acc[32];
    for (uint k = 0u; k < chunks; ++k) {
        uint d = k * 32u + lane;
        q_loc[k] = (d < c_dim) ? (bf16_to_f32(q_row[d]) * scale_log2) : 0.0f;
        acc[k] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    device const ushort* k_ptr = qkv + c_dim;
    device const ushort* v_ptr = k_ptr + c_dim;
    for (uint ki = 0u; ki < hw; ++ki, k_ptr += stride, v_ptr += stride) {
        float dot = 0.0f;
        for (uint k = 0u; k < chunks; ++k) {
            uint d = k * 32u + lane;
            if (d < c_dim) {
                dot = fma(q_loc[k], bf16_to_f32(k_ptr[d]), dot);
            }
        }
        float score = simd_sum(dot);
        float new_m = max(m_val, score);
        float alpha = (m_val > -1e20f) ? exp2(m_val - new_m) : 0.0f;
        float w = exp2(score - new_m);
        l_val = fma(l_val, alpha, w);
        for (uint k = 0u; k < chunks; ++k) {
            uint d = k * 32u + lane;
            if (d < c_dim) {
                acc[k] = fma(w, bf16_to_f32(v_ptr[d]), acc[k] * alpha);
            }
        }
        m_val = new_m;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device ushort* o_row = out + ulong(qi) * ulong(c_dim);
    for (uint k = 0u; k < chunks; ++k) {
        uint d = k * 32u + lane;
        if (d < c_dim) {
            o_row[d] = f32_to_bf16(acc[k] * inv_l);
        }
    }
}

static inline float wan_fp8_e4m3_to_f32(uchar bits) {
    uint sign = (uint(bits) & 0x80u) << 24;
    uint exp  = (uint(bits) >> 3) & 0x0Fu;
    uint mant = uint(bits) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return as_type<float>(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        float mag = float(mant) * 0.001953125f;
        return as_type<float>(sign | as_type<uint>(mag));
    }
    return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
}

kernel void wan_fp8_add_bf16_inplace(
    device const uchar* base_fp8 [[buffer(0)]],
    device bf16_t* delta_bf16 [[buffer(1)]],
    constant float& base_scale [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx8 = gid * 8u;
    if (idx8 >= count) return;
    uint end = min(idx8 + 8u, count);
    for (uint i = idx8; i < end; ++i) {
        float v = fma(wan_fp8_e4m3_to_f32(base_fp8[i]), base_scale, bf16_to_f32(delta_bf16[i]));
        delta_bf16[i] = f32_to_bf16(v);
    }
}

/// Device-to-device BF16 / 16-bit slice copy (8 elements/thread).
kernel void wan_copy_u16(
    device const ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant ulong& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong idx8 = ulong(gid) * 8ul;
    if (idx8 >= count) return;
    ulong end = min(idx8 + 8ul, count);
    for (ulong i = idx8; i < end; ++i) {
        dst[i] = src[i];
    }
}
