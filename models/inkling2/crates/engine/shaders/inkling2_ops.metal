// Model-private Metal compute kernels for `tensa-inkling2` (`clade:DES-525`, `clade:RES-289`).
//
// Strictly matches `huggingface/transformers@96b513c3e707` (modeling_inkling2_loop.py) and
// `ggml-org/llama.cpp@cbe12fcefd4a` (inkling2.cpp / inkling2-loop.cpp):
//   - All numerical-sensitive paths (AttnRes, MessageGate, SConv, Router, online softmax,
//     residual accumulation, RMSNorm) run internally in FP32.
//   - Compiles cleanly on Metal 3.1 / 3.2 / 4.0 / 4.1 via `tensa_bf16_compat.h`.

#include "tensa_bf16_compat.h"

// ============================================================================
// Parameter Structs (100% ABI-matched with Rust `#[repr(C)]` & CUDA)
// ============================================================================

struct InkEmbedNormParams {
    uint num_tokens;
    uint hidden_dim;
    uint vocab_size;
    float eps;
};

struct InkRmsNormParams {
    uint num_rows;
    uint dim;
    float eps;
    uint pad;
};

struct InkLinearParams {
    uint M;
    uint N;
    uint K;
    uint pad;
};

struct InkAttnResParams {
    uint num_tokens;
    uint hidden_dim;
    uint num_blocks;     // M_blk committed blocks (total states = num_blocks + 1 with partial)
    uint num_queries;    // 1 (SWA/MLP/final), 3 (Full Q/K/V), or 4 (cross-pass MessageAttnRes)
    float eps;
    uint pad;
};

struct InkMsgGateParams {
    uint num_tokens;
    uint hidden_dim;
    float eps;
    uint pad;
};

struct InkStaticSConvParams {
    uint num_tokens;
    uint channels;
    uint kernel_size;    // K = 4
    float inv_scale;     // 1 / sqrt(K + 1)
};

struct InkDynamicSConvParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint kernel_size;    // K = 4
    float inv_scale;     // 1 / sqrt(2 * K + 1)
    uint pad;
};

struct InkKvAppendParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_seq_len;
    uint pad;
};

struct InkRelBiasAttnParams {
    uint q_len;
    uint kv_len;
    uint q_offset;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint swa_window;     // 0 for Full, >0 for SWA
    float scale;         // 1 / sqrt(head_dim)
};

struct InkMoeRouterParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint has_bias;
    float route_scale;
    float norm_eps;      // 1e-20
};

struct InkElemParams {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};

// ============================================================================
// 1. Embedding + Embed RMSNorm & Standalone RMSNorm (FP32 gamma multiply)
// ============================================================================

kernel void inkling2_embed_norm_bf16(
    const device uint* TokenIds [[buffer(0)]],
    const device bf16_t* Embed [[buffer(1)]],
    const device bf16_t* Gamma [[buffer(2)]],
    device bf16_t* Out [[buffer(3)]],
    constant InkEmbedNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.num_tokens) return;
    uint tok = TokenIds[t];
    if (tok >= p.vocab_size) tok = 0u;

    const device bf16_t* src = Embed + ulong(tok) * p.hidden_dim;
    device bf16_t* dst = Out + ulong(t) * p.hidden_dim;

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float v = bf16_to_f32(src[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.hidden_dim) + p.eps);
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float v = bf16_to_f32(src[d]) * inv_rms * bf16_to_f32(Gamma[d]);
        dst[d] = f32_to_bf16(v);
    }
}

kernel void inkling2_rmsnorm_f32_to_bf16(
    const device float* X [[buffer(0)]],
    const device bf16_t* Gamma [[buffer(1)]],
    device bf16_t* Y [[buffer(2)]],
    constant InkRmsNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid;
    if (r >= p.num_rows) return;
    const device float* xr = X + ulong(r) * p.dim;
    device bf16_t* yr = Y + ulong(r) * p.dim;

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = xr[d];
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        yr[d] = f32_to_bf16(xr[d] * inv_rms * bf16_to_f32(Gamma[d]));
    }
}

kernel void inkling2_unweighted_rmsnorm_bf16(
    const device bf16_t* X [[buffer(0)]],
    device bf16_t* Y [[buffer(1)]],
    constant InkRmsNormParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid;
    if (r >= p.num_rows) return;
    const device bf16_t* xr = X + ulong(r) * p.dim;
    device bf16_t* yr = Y + ulong(r) * p.dim;

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = bf16_to_f32(xr[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        yr[d] = f32_to_bf16(bf16_to_f32(xr[d]) * inv_rms);
    }
}

// ============================================================================
// 2. High-Bandwidth Vectorized Dense Linear Projections (FP32 accumulation)
//    Grid: (ceil(N / 8), ceil(M / 4), 1), TG: (128, 1, 1)
//    - 4 simdgroups x 2 output rows = 8 rows/TG
//    - 8-wide coalesced BF16x4 loads (128-bit)
//    - M=1 decode fast path shares X across 2 weight rows; M>1 prefill shares
//      W across up to 4 tokens simultaneously (4x less weight bandwidth).
// ============================================================================

template <bool OUT_F32>
inline void inkling2_emit_linear_row(
    device void* C_raw,
    uint m_idx,
    uint N,
    uint n0,
    uint n1,
    bool has_n1,
    uint lane,
    float a_val,
    float b_val
) {
    float s0 = simd_sum(a_val);
    float s1 = has_n1 ? simd_sum(b_val) : 0.0f;
    if (lane == 0u) {
        ulong out_base = ulong(m_idx) * N;
        if (OUT_F32) {
            device float* C = reinterpret_cast<device float*>(C_raw);
            C[out_base + n0] = s0;
            if (has_n1) C[out_base + n1] = s1;
        } else {
            device bf16_t* C = reinterpret_cast<device bf16_t*>(C_raw);
            C[out_base + n0] = f32_to_bf16(s0);
            if (has_n1) C[out_base + n1] = f32_to_bf16(s1);
        }
    }
}

template <bool OUT_F32>
inline void inkling2_bf16_linear_impl(
    const device bf16_t* A,
    const device bf16_t* W,
    device void* C_raw,
    constant InkLinearParams& p,
    uint2 tgid,
    uint sgitg,
    uint lane
) {
    uint n0 = (tgid.x * 4u + sgitg) * 2u;
    uint m0 = tgid.y * 4u;
    if (m0 >= p.M || n0 >= p.N) return;
    bool has_n1 = (n0 + 1u) < p.N;
    uint n1 = has_n1 ? (n0 + 1u) : n0;
    uint m_cnt = min(4u, p.M - m0);

    const device bf16_t* w0 = W + ulong(n0) * p.K;
    const device bf16_t* w1 = W + ulong(n1) * p.K;

    if (m_cnt == 1u) {
        const device bf16_t* a0 = A + ulong(m0) * p.K;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if ((p.K & 7u) == 0u) {
            uint k8 = p.K >> 3;
            for (uint i = lane; i < k8; i += 32u) {
                uint base = i << 3;
                float4 xa = bf16x4_to_f32x4(a0 + base);
                float4 xb = bf16x4_to_f32x4(a0 + base + 4u);
                float4 w0a = bf16x4_to_f32x4(w0 + base);
                float4 w0b = bf16x4_to_f32x4(w0 + base + 4u);
                acc0 += dot(xa, w0a) + dot(xb, w0b);
                if (has_n1) {
                    float4 w1a = bf16x4_to_f32x4(w1 + base);
                    float4 w1b = bf16x4_to_f32x4(w1 + base + 4u);
                    acc1 += dot(xa, w1a) + dot(xb, w1b);
                }
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                float av = bf16_to_f32(a0[k]);
                acc0 = fma(av, bf16_to_f32(w0[k]), acc0);
                if (has_n1) acc1 = fma(av, bf16_to_f32(w1[k]), acc1);
            }
        }
        float s0 = simd_sum(acc0);
        float s1 = has_n1 ? simd_sum(acc1) : 0.0f;
        if (lane == 0u) {
            ulong out_base = ulong(m0) * p.N;
            if (OUT_F32) {
                device float* C = reinterpret_cast<device float*>(C_raw);
                C[out_base + n0] = s0;
                if (has_n1) C[out_base + n1] = s1;
            } else {
                device bf16_t* C = reinterpret_cast<device bf16_t*>(C_raw);
                C[out_base + n0] = f32_to_bf16(s0);
                if (has_n1) C[out_base + n1] = f32_to_bf16(s1);
            }
        }
        return;
    }

    // Pure scalar-register 4-token M-tile (zero local-array stack spill on Apple Silicon!)
    const device bf16_t* a0 = A + ulong(m0) * p.K;
    const device bf16_t* a1 = (m_cnt > 1u) ? (A + ulong(m0 + 1u) * p.K) : a0;
    const device bf16_t* a2 = (m_cnt > 2u) ? (A + ulong(m0 + 2u) * p.K) : a0;
    const device bf16_t* a3 = (m_cnt > 3u) ? (A + ulong(m0 + 3u) * p.K) : a0;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    if ((p.K & 7u) == 0u) {
        uint k8 = p.K >> 3;
        for (uint i = lane; i < k8; i += 32u) {
            uint base = i << 3;
            float4 w0a = bf16x4_to_f32x4(w0 + base);
            float4 w0b = bf16x4_to_f32x4(w0 + base + 4u);
            float4 w1a = has_n1 ? bf16x4_to_f32x4(w1 + base) : float4(0.0f);
            float4 w1b = has_n1 ? bf16x4_to_f32x4(w1 + base + 4u) : float4(0.0f);

            float4 xa = bf16x4_to_f32x4(a0 + base);
            float4 xb = bf16x4_to_f32x4(a0 + base + 4u);
            c00 += dot(xa, w0a) + dot(xb, w0b);
            if (has_n1) c10 += dot(xa, w1a) + dot(xb, w1b);

            if (m_cnt > 1u) {
                float4 xa1 = bf16x4_to_f32x4(a1 + base);
                float4 xb1 = bf16x4_to_f32x4(a1 + base + 4u);
                c01 += dot(xa1, w0a) + dot(xb1, w0b);
                if (has_n1) c11 += dot(xa1, w1a) + dot(xb1, w1b);
            }
            if (m_cnt > 2u) {
                float4 xa2 = bf16x4_to_f32x4(a2 + base);
                float4 xb2 = bf16x4_to_f32x4(a2 + base + 4u);
                c02 += dot(xa2, w0a) + dot(xb2, w0b);
                if (has_n1) c12 += dot(xa2, w1a) + dot(xb2, w1b);
            }
            if (m_cnt > 3u) {
                float4 xa3 = bf16x4_to_f32x4(a3 + base);
                float4 xb3 = bf16x4_to_f32x4(a3 + base + 4u);
                c03 += dot(xa3, w0a) + dot(xb3, w0b);
                if (has_n1) c13 += dot(xa3, w1a) + dot(xb3, w1b);
            }
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            float w0v = bf16_to_f32(w0[k]);
            float w1v = has_n1 ? bf16_to_f32(w1[k]) : 0.0f;
            float v0 = bf16_to_f32(a0[k]);
            c00 = fma(v0, w0v, c00);
            if (has_n1) c10 = fma(v0, w1v, c10);
            if (m_cnt > 1u) {
                float v1 = bf16_to_f32(a1[k]);
                c01 = fma(v1, w0v, c01);
                if (has_n1) c11 = fma(v1, w1v, c11);
            }
            if (m_cnt > 2u) {
                float v2 = bf16_to_f32(a2[k]);
                c02 = fma(v2, w0v, c02);
                if (has_n1) c12 = fma(v2, w1v, c12);
            }
            if (m_cnt > 3u) {
                float v3 = bf16_to_f32(a3[k]);
                c03 = fma(v3, w0v, c03);
                if (has_n1) c13 = fma(v3, w1v, c13);
            }
        }
    }
    inkling2_emit_linear_row<OUT_F32>(C_raw, m0, p.N, n0, n1, has_n1, lane, c00, c10);
    if (m_cnt > 1u) {
        inkling2_emit_linear_row<OUT_F32>(C_raw, m0 + 1u, p.N, n0, n1, has_n1, lane, c01, c11);
    }
    if (m_cnt > 2u) {
        inkling2_emit_linear_row<OUT_F32>(C_raw, m0 + 2u, p.N, n0, n1, has_n1, lane, c02, c12);
    }
    if (m_cnt > 3u) {
        inkling2_emit_linear_row<OUT_F32>(C_raw, m0 + 3u, p.N, n0, n1, has_n1, lane, c03, c13);
    }
}

// Dedicated low-register M == 1 GEMV kernels (4 rows/TG -> 2x occupancy, zero M>1 register spill)
kernel void inkling2_bf16_gemv_f32(
    const device bf16_t* A [[buffer(0)]],
    const device bf16_t* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant InkLinearParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sgitg;
    if (row >= p.N) return;
    const device bf16_t* w_row = W + ulong(row) * p.K;
    float acc = 0.0f;
    if ((p.K & 7u) == 0u) {
        uint k8 = p.K >> 3;
        for (uint i = lane; i < k8; i += 32u) {
            uint base = i << 3;
            float4 xa = bf16x4_to_f32x4(A + base);
            float4 xb = bf16x4_to_f32x4(A + base + 4u);
            float4 wa = bf16x4_to_f32x4(w_row + base);
            float4 wb = bf16x4_to_f32x4(w_row + base + 4u);
            acc += dot(xa, wa) + dot(xb, wb);
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            acc = fma(bf16_to_f32(A[k]), bf16_to_f32(w_row[k]), acc);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0u) C[row] = s;
}

kernel void inkling2_f32_bf16w_gemv_f32(
    const device float* A [[buffer(0)]],
    const device bf16_t* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant InkLinearParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sgitg;
    if (row >= p.N) return;
    const device bf16_t* w_row = W + ulong(row) * p.K;
    float acc = 0.0f;
    if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32u) {
            uint base = i << 2;
            float4 av = float4(A[base], A[base + 1u], A[base + 2u], A[base + 3u]);
            acc += dot(av, bf16x4_to_f32x4(w_row + base));
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            acc = fma(A[k], bf16_to_f32(w_row[k]), acc);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0u) C[row] = s;
}

kernel void inkling2_bf16_linear_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device bf16_t* W [[buffer(1)]],
    device bf16_t* C [[buffer(2)]],
    constant InkLinearParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    inkling2_bf16_linear_impl<false>(A, W, C, p, tgid, sgitg, lane);
}

kernel void inkling2_bf16_linear_f32(
    const device bf16_t* A [[buffer(0)]],
    const device bf16_t* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant InkLinearParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    inkling2_bf16_linear_impl<true>(A, W, C, p, tgid, sgitg, lane);
}

kernel void inkling2_f32_bf16w_linear_f32(
    const device float* A [[buffer(0)]],
    const device bf16_t* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant InkLinearParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = (tgid.x * 4u + sgitg) * 2u;
    uint m0 = tgid.y * 4u;
    if (m0 >= p.M || n0 >= p.N) return;
    bool has_n1 = (n0 + 1u) < p.N;
    uint n1 = has_n1 ? (n0 + 1u) : n0;
    uint m_cnt = min(4u, p.M - m0);

    const device bf16_t* w0 = W + ulong(n0) * p.K;
    const device bf16_t* w1 = W + ulong(n1) * p.K;

    if (m_cnt == 1u) {
        const device float* a0 = A + ulong(m0) * p.K;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if ((p.K & 3u) == 0u) {
            uint k4 = p.K >> 2;
            for (uint i = lane; i < k4; i += 32u) {
                uint base = i << 2;
                float4 av = float4(a0[base], a0[base + 1u], a0[base + 2u], a0[base + 3u]);
                acc0 += dot(av, bf16x4_to_f32x4(w0 + base));
                if (has_n1) acc1 += dot(av, bf16x4_to_f32x4(w1 + base));
            }
        } else {
            for (uint k = lane; k < p.K; k += 32u) {
                float av = a0[k];
                acc0 = fma(av, bf16_to_f32(w0[k]), acc0);
                if (has_n1) acc1 = fma(av, bf16_to_f32(w1[k]), acc1);
            }
        }
        inkling2_emit_linear_row<true>(C, m0, p.N, n0, n1, has_n1, lane, acc0, acc1);
        return;
    }

    const device float* a0 = A + ulong(m0) * p.K;
    const device float* a1 = (m_cnt > 1u) ? (A + ulong(m0 + 1u) * p.K) : a0;
    const device float* a2 = (m_cnt > 2u) ? (A + ulong(m0 + 2u) * p.K) : a0;
    const device float* a3 = (m_cnt > 3u) ? (A + ulong(m0 + 3u) * p.K) : a0;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32u) {
            uint base = i << 2;
            float4 w0v = bf16x4_to_f32x4(w0 + base);
            float4 w1v = has_n1 ? bf16x4_to_f32x4(w1 + base) : float4(0.0f);

            float4 av0 = float4(a0[base], a0[base + 1u], a0[base + 2u], a0[base + 3u]);
            c00 += dot(av0, w0v);
            if (has_n1) c10 += dot(av0, w1v);

            if (m_cnt > 1u) {
                float4 av1 = float4(a1[base], a1[base + 1u], a1[base + 2u], a1[base + 3u]);
                c01 += dot(av1, w0v);
                if (has_n1) c11 += dot(av1, w1v);
            }
            if (m_cnt > 2u) {
                float4 av2 = float4(a2[base], a2[base + 1u], a2[base + 2u], a2[base + 3u]);
                c02 += dot(av2, w0v);
                if (has_n1) c12 += dot(av2, w1v);
            }
            if (m_cnt > 3u) {
                float4 av3 = float4(a3[base], a3[base + 1u], a3[base + 2u], a3[base + 3u]);
                c03 += dot(av3, w0v);
                if (has_n1) c13 += dot(av3, w1v);
            }
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            float w0v = bf16_to_f32(w0[k]);
            float w1v = has_n1 ? bf16_to_f32(w1[k]) : 0.0f;
            float v0 = a0[k];
            c00 = fma(v0, w0v, c00);
            if (has_n1) c10 = fma(v0, w1v, c10);
            if (m_cnt > 1u) {
                float v1 = a1[k];
                c01 = fma(v1, w0v, c01);
                if (has_n1) c11 = fma(v1, w1v, c11);
            }
            if (m_cnt > 2u) {
                float v2 = a2[k];
                c02 = fma(v2, w0v, c02);
                if (has_n1) c12 = fma(v2, w1v, c12);
            }
            if (m_cnt > 3u) {
                float v3 = a3[k];
                c03 = fma(v3, w0v, c03);
                if (has_n1) c13 = fma(v3, w1v, c13);
            }
        }
    }
    inkling2_emit_linear_row<true>(C, m0, p.N, n0, n1, has_n1, lane, c00, c10);
    if (m_cnt > 1u) {
        inkling2_emit_linear_row<true>(C, m0 + 1u, p.N, n0, n1, has_n1, lane, c01, c11);
    }
    if (m_cnt > 2u) {
        inkling2_emit_linear_row<true>(C, m0 + 2u, p.N, n0, n1, has_n1, lane, c02, c12);
    }
    if (m_cnt > 3u) {
        inkling2_emit_linear_row<true>(C, m0 + 3u, p.N, n0, n1, has_n1, lane, c03, c13);
    }
}

// ============================================================================
// 3. Block Attention Residual (AttnResMix) & Cross-Pass MessageAttnRes (FP32)
//    Inputs:
//      Blocks:  [num_blocks, num_tokens, D] FP32 (ignored when num_blocks == 0)
//      Partial: [num_tokens, D] FP32
//      Queries: [num_queries, D] FP32
//    Output:
//      Out:     [num_queries, num_tokens, D] FP32
//    Grid: (num_queries, num_tokens, 1), TG: (32, 1, 1) (1 simdgroup per (q, t))
// ============================================================================

kernel void inkling2_attn_res_mix_f32(
    const device float* Blocks [[buffer(0)]],
    const device float* Partial [[buffer(1)]],
    const device float* Queries [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant InkAttnResParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x;
    uint t = tgid.y;
    if (qi >= p.num_queries || t >= p.num_tokens) return;

    uint n_states = p.num_blocks + 1u;
    constexpr uint MAX_STATES = 32u;
    if (n_states > MAX_STATES) return;
    const device float* q_vec = Queries + ulong(qi) * p.hidden_dim;
    float scale = rsqrt(float(p.hidden_dim));

    // Max blocks in Inkling-2 is small (<= 16 even for very deep models).
    float inv_rms_s[MAX_STATES];
    float logits_s[MAX_STATES];

    float max_l = -INFINITY;
    for (uint s = 0u; s < n_states; ++s) {
        const device float* src = (s < p.num_blocks)
            ? (Blocks + (ulong(s) * p.num_tokens + t) * p.hidden_dim)
            : (Partial + ulong(t) * p.hidden_dim);
        float sq = 0.0f;
        float dq = 0.0f;
        for (uint d = lane; d < p.hidden_dim; d += 32u) {
            float v = src[d];
            sq = fma(v, v, sq);
            dq = fma(v, q_vec[d], dq);
        }
        float ir = rsqrt(simd_sum(sq) / float(p.hidden_dim) + p.eps);
        float score = simd_sum(dq) * ir * scale;
        inv_rms_s[s] = ir;
        logits_s[s] = score;
        max_l = max(max_l, score);
    }

    float denom = 0.0f;
    for (uint s = 0u; s < n_states; ++s) {
        float w = precise::exp(logits_s[s] - max_l);
        logits_s[s] = w;
        denom += w;
    }
    float inv_denom = 1.0f / denom;
    for (uint s = 0u; s < n_states; ++s) {
        logits_s[s] *= inv_denom * inv_rms_s[s];
    }

    device float* dst = Out + (ulong(qi) * p.num_tokens + t) * p.hidden_dim;
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0u; s < n_states; ++s) {
            const device float* src = (s < p.num_blocks)
                ? (Blocks + (ulong(s) * p.num_tokens + t) * p.hidden_dim)
                : (Partial + ulong(t) * p.hidden_dim);
            acc = fma(logits_s[s], src[d], acc);
        }
        dst[d] = acc;
    }
}

// ============================================================================
// 4. Cross-Pass MessageGate Prep & Apply (FP32)
// ============================================================================

// Concatenates [UnweightedRMSNorm(H) || UnweightedRMSNorm(M)] into [T, 2*D] BF16 for down_proj.
// Grid: (num_tokens, 1, 1), TG: (32, 1, 1)
kernel void inkling2_message_gate_prep_bf16(
    const device float* H [[buffer(0)]],
    const device float* M [[buffer(1)]],
    device bf16_t* OutCat [[buffer(2)]],
    constant InkMsgGateParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.num_tokens) return;
    const device float* hr = H + ulong(t) * p.hidden_dim;
    const device float* mr = M + ulong(t) * p.hidden_dim;
    device bf16_t* dst = OutCat + ulong(t) * (p.hidden_dim * 2u);

    float sq_h = 0.0f, sq_m = 0.0f;
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float vh = hr[d];
        float vm = mr[d];
        sq_h = fma(vh, vh, sq_h);
        sq_m = fma(vm, vm, sq_m);
    }
    float ir_h = rsqrt(simd_sum(sq_h) / float(p.hidden_dim) + p.eps);
    float ir_m = rsqrt(simd_sum(sq_m) / float(p.hidden_dim) + p.eps);
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        dst[d] = f32_to_bf16(hr[d] * ir_h);
        dst[p.hidden_dim + d] = f32_to_bf16(mr[d] * ir_m);
    }
}

// Out = (1 - tanh(ForgetRaw)) * H + tanh(GainRaw) * M (all FP32)
kernel void inkling2_message_gate_apply_f32(
    const device float* H [[buffer(0)]],
    const device float* M [[buffer(1)]],
    const device float* ForgetRaw [[buffer(2)]],
    const device float* GainRaw [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant InkElemParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float fg_in = clamp(ForgetRaw[gid], -20.0f, 20.0f);
    float mg_in = clamp(GainRaw[gid], -20.0f, 20.0f);
    float fg = tanh(fg_in);
    float mg = tanh(mg_in);
    Out[gid] = (1.0f - fg) * H[gid] + mg * M[gid];
}

// ============================================================================
// 5. Causal Short Convolutions (Static /sqrt(K+1) & Dynamic /sqrt(2K+1), FP32)
//    State layout: [kernel_size - 1, channels] FP32 (row 0 = oldest, row K-2 = most recent)
// ============================================================================

// Grid: (channels, 1, 1) -> each thread processes all T tokens for one channel in strict order.
kernel void inkling2_sconv_static_bf16(
    const device bf16_t* X [[buffer(0)]],        // [T, C]
    const device bf16_t* Weight [[buffer(1)]],   // [C, K] (PyTorch Conv1d order: idx K-1 = lag 0)
    device float* State [[buffer(2)]],           // [K - 1, C] FP32 rolling history
    device bf16_t* Y [[buffer(3)]],              // [T, C]
    constant InkStaticSConvParams& p [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.channels) return;
    uint K = p.kernel_size;
    if (K == 0u || K > 8u) return;
    uint Km1 = K - 1u;

    float w[8];
    for (uint j = 0u; j < K; ++j) {
        // w[lag] corresponds to Conv1d weight[K - 1 - lag]
        w[j] = bf16_to_f32(Weight[ulong(c) * K + (K - 1u - j)]);
    }

    float hist[8];
    for (uint j = 0u; j < Km1; ++j) {
        // hist[0] = most recent past (lag 1), hist[Km1-1] = oldest (lag K-1)
        hist[j] = State[ulong(Km1 - 1u - j) * p.channels + c];
    }

    for (uint t = 0u; t < p.num_tokens; ++t) {
        float x0 = bf16_to_f32(X[ulong(t) * p.channels + c]);
        float acc = w[0] * x0;
        for (uint lag = 1u; lag < K; ++lag) {
            acc = fma(w[lag], hist[lag - 1u], acc);
        }
        float out = (acc + x0) * p.inv_scale;
        Y[ulong(t) * p.channels + c] = f32_to_bf16(out);

        for (int j = int(Km1) - 1; j > 0; --j) {
            hist[j] = hist[j - 1];
        }
        if (Km1 > 0u) {
            hist[0] = x0;
        }
    }

    for (uint j = 0u; j < Km1; ++j) {
        State[ulong(Km1 - 1u - j) * p.channels + c] = hist[j];
    }
}

kernel void inkling2_sconv_static_f32_out(
    const device bf16_t* X [[buffer(0)]],
    const device bf16_t* Weight [[buffer(1)]],
    device float* State [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant InkStaticSConvParams& p [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.channels) return;
    uint K = p.kernel_size;
    if (K == 0u || K > 8u) return;
    uint Km1 = K - 1u;

    float w[8];
    for (uint j = 0u; j < K; ++j) {
        w[j] = bf16_to_f32(Weight[ulong(c) * K + (K - 1u - j)]);
    }
    float hist[8];
    for (uint j = 0u; j < Km1; ++j) {
        hist[j] = State[ulong(Km1 - 1u - j) * p.channels + c];
    }

    for (uint t = 0u; t < p.num_tokens; ++t) {
        float x0 = bf16_to_f32(X[ulong(t) * p.channels + c]);
        float acc = w[0] * x0;
        for (uint lag = 1u; lag < K; ++lag) {
            acc = fma(w[lag], hist[lag - 1u], acc);
        }
        Y[ulong(t) * p.channels + c] = (acc + x0) * p.inv_scale;

        for (int j = int(Km1) - 1; j > 0; --j) {
            hist[j] = hist[j - 1];
        }
        if (Km1 > 0u) {
            hist[0] = x0;
        }
    }

    for (uint j = 0u; j < Km1; ++j) {
        State[ulong(Km1 - 1u - j) * p.channels + c] = hist[j];
    }
}

// Dynamic SConv (Full layers L5, L11, L17, L23):
//   StaticW: [K, C] where StaticW[lag, c] weights token `lag` steps back (lag 0 = current)
//   DynW:    [T, n_kv_heads, K] FP32 (projected from normed input)
//   inv_scale = 1 / sqrt(2 * K + 1)
kernel void inkling2_sconv_dynamic_bf16(
    const device bf16_t* X [[buffer(0)]],        // [T, C]
    const device bf16_t* StaticW [[buffer(1)]],  // [K, C]
    const device float* DynW [[buffer(2)]],      // [T, n_kv_heads, K]
    device float* State [[buffer(3)]],           // [K - 1, C] FP32
    device bf16_t* Y [[buffer(4)]],              // [T, C]
    constant InkDynamicSConvParams& p [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    uint C = p.n_kv_heads * p.head_dim;
    if (c >= C || p.head_dim == 0u) return;
    uint kv_h = c / p.head_dim;
    uint K = p.kernel_size;
    if (K == 0u || K > 8u) return;
    uint Km1 = K - 1u;

    float sw[8];
    for (uint lag = 0u; lag < K; ++lag) {
        sw[lag] = bf16_to_f32(StaticW[ulong(lag) * C + c]);
    }
    float hist[8];
    for (uint j = 0u; j < Km1; ++j) {
        hist[j] = State[ulong(Km1 - 1u - j) * C + c];
    }

    for (uint t = 0u; t < p.num_tokens; ++t) {
        float x0 = bf16_to_f32(X[ulong(t) * C + c]);
        const device float* dw = DynW + (ulong(t) * p.n_kv_heads + kv_h) * K;
        float acc = (sw[0] + dw[0]) * x0;
        for (uint lag = 1u; lag < K; ++lag) {
            acc = fma(sw[lag] + dw[lag], hist[lag - 1u], acc);
        }
        float out = (acc + x0) * p.inv_scale;
        Y[ulong(t) * C + c] = f32_to_bf16(out);

        for (int j = int(Km1) - 1; j > 0; --j) {
            hist[j] = hist[j - 1];
        }
        if (Km1 > 0u) {
            hist[0] = x0;
        }
    }

    for (uint j = 0u; j < Km1; ++j) {
        State[ulong(Km1 - 1u - j) * C + c] = hist[j];
    }
}

// ============================================================================
// 6. KV Cache Append & Fused RelBias + 0-Sink + SWA/Full Attention
// ============================================================================

kernel void inkling2_kv_append_bf16(
    const device bf16_t* KIn [[buffer(0)]],
    const device bf16_t* VIn [[buffer(1)]],
    device bf16_t* KCache [[buffer(2)]],
    device bf16_t* VCache [[buffer(3)]],
    constant InkKvAppendParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint elem = gid.x;
    uint t = gid.y;
    uint stride = p.n_kv_heads * p.head_dim;
    if (elem >= stride || t >= p.num_tokens) return;
    uint dst_pos = p.start_pos + t;
    if (dst_pos >= p.max_seq_len) return;
    ulong src_off = ulong(t) * stride + elem;
    ulong dst_off = ulong(dst_pos) * stride + elem;
    KCache[dst_off] = KIn[src_off];
    VCache[dst_off] = VIn[src_off];
}

// Exact fused RelBias(d_rel, rel_extent) + 0-Sink + SWA/Full attention (zero [H, Q, KV] alloc).
// Grid: (n_heads, q_len, 1), TG: (32, 1, 1) (1 simdgroup per (head, query))
kernel void inkling2_relbias_attn_bf16(
    const device bf16_t* Q [[buffer(0)]],        // [q_len, n_heads, head_dim]
    const device bf16_t* KCache [[buffer(1)]],   // [max_seq, n_kv_heads, head_dim]
    const device bf16_t* VCache [[buffer(2)]],   // [max_seq, n_kv_heads, head_dim]
    const device bf16_t* R [[buffer(3)]],        // [q_len, n_heads, d_rel]
    const device bf16_t* PRelT [[buffer(4)]],    // [rel_extent, d_rel] (transposed on load!)
    const device float* Sink [[buffer(5)]],      // [q_len, n_heads] FP32
    device bf16_t* Out [[buffer(6)]],            // [q_len, n_heads, head_dim]
    constant InkRelBiasAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y;
    if (h >= p.n_heads || qi >= p.q_len || p.head_dim == 0u || p.head_dim > 256u
        || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads) return;
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.q_offset + qi;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window)
                        ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);

    const device bf16_t* q_ptr = Q + (ulong(qi) * p.n_heads + h) * p.head_dim;
    const device bf16_t* r_ptr = R + (ulong(qi) * p.n_heads + h) * p.d_rel;
    float sink_t = Sink[ulong(qi) * p.n_heads + h];

    // Online softmax seeded with fixed 0-sink (m = 0, l = 1) via score' = score + rel_b - sink_t.
    float m_max = 0.0f;
    float l_sum = 1.0f;

    // Support head_dim up to 256 (max 8 scalars per lane across 32 lanes).
    float o_acc[8];
    for (uint j = 0u; j < 8u; ++j) o_acc[j] = 0.0f;

    ulong kv_tok_stride = ulong(p.n_kv_heads) * p.head_dim;
    ulong kv_h_off = ulong(kv_h) * p.head_dim;

    for (uint kv = kv_start; kv < kv_end; ++kv) {
        const device bf16_t* k_ptr = KCache + ulong(kv) * kv_tok_stride + kv_h_off;
        float qk = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            qk = fma(bf16_to_f32(q_ptr[d]), bf16_to_f32(k_ptr[d]), qk);
        }
        float score = simd_sum(qk) * p.scale;

        uint dist = q_pos - kv;
        float rel_b = 0.0f;
        if (dist < p.rel_extent) {
            const device bf16_t* pr = PRelT + ulong(dist) * p.d_rel;
            float rb = 0.0f;
            for (uint rd = lane; rd < p.d_rel; rd += 32u) {
                rb = fma(bf16_to_f32(r_ptr[rd]), bf16_to_f32(pr[rd]), rb);
            }
            rel_b = simd_sum(rb);
        }
        score = score + rel_b - sink_t;

        float m_new = max(m_max, score);
        float alpha = precise::exp(m_max - m_new);
        float beta = precise::exp(score - m_new);

        const device bf16_t* v_ptr = VCache + ulong(kv) * kv_tok_stride + kv_h_off;
        uint slot = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            o_acc[slot] = o_acc[slot] * alpha + bf16_to_f32(v_ptr[d]) * beta;
            slot += 1u;
        }
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    device bf16_t* dst = Out + (ulong(qi) * p.n_heads + h) * p.head_dim;
    float inv_l = 1.0f / l_sum;
    uint slot = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        dst[d] = f32_to_bf16(o_acc[slot] * inv_l);
        slot += 1u;
    }
}

// ============================================================================
// 7. MoE Sigmoid + Bias Top-K Router (FP32) & Elementwise Glue Kernels
// ============================================================================

// Parallel 32-lane simdgroup router (supports num_experts <= 256, top_k <= 16).
// Grid: (num_tokens, 1, 1), TG: (32, 1, 1)
kernel void inkling2_moe_router_f32(
    const device float* Logits [[buffer(0)]],    // [T, E] FP32
    const device float* Bias [[buffer(1)]],      // [E] FP32 (ignored when has_bias == 0)
    device uint* TopKIdx [[buffer(2)]],          // [T, top_k]
    device float* TopKW [[buffer(3)]],           // [T, top_k]
    constant InkMoeRouterParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.num_tokens || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts) return;

    const device float* lr = Logits + ulong(t) * p.num_experts;
    float s_loc[8];
    float b_loc[8];
    bool used[8];
    uint n_slots = (p.num_experts + 31u) >> 5;
    for (uint sl = 0u; sl < n_slots; ++sl) {
        uint e = sl * 32u + lane;
        if (e < p.num_experts) {
            float x = lr[e];
            float s = (x >= -80.0f) ? (1.0f / (1.0f + precise::exp(-x))) : 0.0f;
            s_loc[sl] = s;
            b_loc[sl] = (p.has_bias != 0u) ? (s + Bias[e]) : s;
            used[sl] = false;
        } else {
            s_loc[sl] = 0.0f;
            b_loc[sl] = -INFINITY;
            used[sl] = true;
        }
    }

    uint sel_idx[16];
    float sel_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -INFINITY;
        uint best_e = 0xFFFFFFFFu;
        float best_s = 0.0f;
        for (uint sl = 0u; sl < n_slots; ++sl) {
            if (!used[sl]) {
                uint e = sl * 32u + lane;
                float v = b_loc[sl];
                if (best_e == 0xFFFFFFFFu || v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                    best_s = s_loc[sl];
                }
            }
        }
        // 5-step butterfly simdgroup argmax (deterministic tie-break on smaller expert ID)
        for (uint mask = 16u; mask > 0u; mask >>= 1u) {
            float ov = simd_shuffle_xor(best_v, mask);
            uint oe = simd_shuffle_xor(best_e, mask);
            float os = simd_shuffle_xor(best_s, mask);
            if (oe != 0xFFFFFFFFu && (best_e == 0xFFFFFFFFu || ov > best_v || (ov == best_v && oe < best_e))) {
                best_v = ov;
                best_e = oe;
                best_s = os;
            }
        }
        if ((best_e & 31u) == lane) {
            uint win_sl = best_e >> 5;
            if (win_sl < n_slots) used[win_sl] = true;
        }
        if (lane == 0u) {
            sel_idx[k] = best_e;
            sel_w[k] = best_s;
            w_sum += best_s;
        }
    }

    if (lane == 0u) {
        float inv_sum = p.route_scale / (w_sum + p.norm_eps);
        ulong out_base = ulong(t) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            TopKIdx[out_base + k] = sel_idx[k];
            TopKW[out_base + k] = sel_w[k] * inv_sum;
        }
    }
}

kernel void inkling2_sigmoid_gate_mul_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device bf16_t* Gate [[buffer(1)]],
    device bf16_t* Y [[buffer(2)]],
    constant InkElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float gx = bf16_to_f32(Gate[gid]);
    float sig = (gx >= -80.0f) ? (1.0f / (1.0f + precise::exp(-gx))) : 0.0f;
    Y[gid] = f32_to_bf16(bf16_to_f32(X[gid]) * sig);
}

kernel void inkling2_add_f32(
    const device float* A [[buffer(0)]],
    const device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant InkElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    C[gid] = A[gid] + B[gid];
}

// Fused `C = bf16_round(A + B)` replacing 3 dispatches (`add_f32` + `f32_to_bf16` + `bf16_to_f32`)
// at the end of every physical/logical decoder layer.
kernel void inkling2_add_bf16_round_f32(
    const device float* A [[buffer(0)]],
    const device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant InkElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    C[gid] = bf16_to_f32(f32_to_bf16(A[gid] + B[gid]));
}

kernel void inkling2_bf16_to_f32(
    const device bf16_t* Src [[buffer(0)]],
    device float* Dst [[buffer(1)]],
    constant InkElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    Dst[gid] = bf16_to_f32(Src[gid]);
}

kernel void inkling2_f32_to_bf16(
    const device float* Src [[buffer(0)]],
    device bf16_t* Dst [[buffer(1)]],
    constant InkElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    Dst[gid] = f32_to_bf16(Src[gid]);
}

kernel void inkling2_copy_f32(
    const device float* Src [[buffer(0)]],
    device float* Dst [[buffer(1)]],
    constant InkElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    Dst[gid] = Src[gid];
}

// ============================================================================
// Vision Tower Fused Kernels (single-batch ViT execution, clade:PLAN-121 M3)
// ============================================================================

struct InkVisionAxialRopeParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint pad0;
};

struct InkVisionRowParams {
    uint seq_len;
    uint hidden_dim;
    uint pad0;
    uint pad1;
};

struct InkVisionMergeParams {
    uint grid_h;
    uint grid_w;
    uint merge_size;
    uint hidden_dim;
};

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7 in FP32).
inline float ink_erf_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                  - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * precise::exp(-ax * ax);
    return sign * y;
}

kernel void inkling2_vision_assemble_embed_f32(
    const device float* PatchProj [[buffer(0)]],
    const device float* ClsAndPos [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant InkVisionRowParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.seq_len * p.hidden_dim;
    if (gid >= total) return;
    if (gid < p.hidden_dim) {
        Out[gid] = ClsAndPos[gid];
    } else {
        Out[gid] = PatchProj[gid - p.hidden_dim] + ClsAndPos[gid];
    }
}

kernel void inkling2_vision_axial_rope_2d_f32(
    device float* X [[buffer(0)]],
    const device float* CosSin [[buffer(1)]],
    constant InkVisionAxialRopeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_hd = p.head_dim >> 1u;
    uint total_pairs = p.seq_len * p.num_heads * half_hd;
    if (gid >= total_pairs) return;
    uint pair = gid % half_hd;
    uint ht = gid / half_hd;
    uint tok = ht / p.num_heads;
    uint x_base = ht * p.head_dim + (pair << 1u);
    uint cs_base = (tok * half_hd + pair) << 1u;
    float c = CosSin[cs_base];
    float s = CosSin[cs_base + 1u];
    float x0 = X[x_base];
    float x1 = X[x_base + 1u];
    X[x_base] = x0 * c - x1 * s;
    X[x_base + 1u] = x1 * c + x0 * s;
}

kernel void inkling2_vision_layerscale_add_f32(
    device float* H [[buffer(0)]],
    const device float* Delta [[buffer(1)]],
    const device float* Gamma [[buffer(2)]],
    constant InkVisionRowParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.seq_len * p.hidden_dim;
    if (gid >= total) return;
    uint col = gid % p.hidden_dim;
    H[gid] += Delta[gid] * Gamma[col];
}

kernel void inkling2_vision_gelu_erf_f32(
    device float* X [[buffer(0)]],
    constant InkElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float v = X[gid];
    X[gid] = 0.5f * v * (1.0f + ink_erf_f32(v * 0.7071067811865475f));
}

kernel void inkling2_vision_merge_spatial_f32(
    const device float* H [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant InkVisionMergeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint out_h = p.grid_h / p.merge_size;
    uint out_w = p.grid_w / p.merge_size;
    uint sub_n = p.merge_size * p.merge_size;
    uint total = out_h * out_w * sub_n * p.hidden_dim;
    if (gid >= total) return;
    uint col = gid % p.hidden_dim;
    uint rem = gid / p.hidden_dim;
    uint sub = rem % sub_n;
    uint tok = rem / sub_n;
    uint oy = tok / out_w;
    uint ox = tok % out_w;
    uint dy = sub / p.merge_size;
    uint dx = sub % p.merge_size;
    uint py = oy * p.merge_size + dy;
    uint px = ox * p.merge_size + dx;
    uint src_idx = (1u + py * p.grid_w + px) * p.hidden_dim + col;
    Out[gid] = H[src_idx];
}

// ============================================================================
// Official Inkling-2 MTP (DFlare 3-Layer Bidirectional + Markov RNN-Hidden)
// Exact parity with `thinkingmachines/Inkling-2-Mini` (`mtp.safetensors`).
// ============================================================================

struct InkMtpMixParams {
    uint rows;
    uint tap_stride;
    uint row_offset;
    uint hidden_dim;
    float alpha0;
    float alpha1;
    float alpha2;
    float alpha3;
    float eps;
    uint pad;
};

struct InkMtpRopeParams {
    uint rows;
    uint n_heads;
    uint head_dim;
    uint pos_offset;
    float eps;
    float rope_theta;
};

struct InkMtpCtxAppendParams {
    uint rows;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint ring_cap;
    uint max_cap;
};

struct InkMtpBidirAttnParams {
    uint block_len;
    uint ctx_len;
    uint ctx_start_pos;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
};

struct InkMtpMarkovParams {
    uint step;
    uint vocab_size;
    uint rank;
    uint num_tgs;
};

kernel void inkling2_mtp_dflare_mix_norm_bf16(
    const device bf16_t* AllTaps [[buffer(0)]],   // [4, tap_stride, D]
    const device bf16_t* Gamma [[buffer(1)]],     // [D]
    device bf16_t* Out [[buffer(2)]],             // [rows, D]
    constant InkMtpMixParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid;
    if (r >= p.rows) return;
    ulong plane = ulong(p.tap_stride) * ulong(p.hidden_dim);
    ulong row_off = ulong(p.row_offset + r) * ulong(p.hidden_dim);
    const device bf16_t* t0 = AllTaps + row_off;
    const device bf16_t* t1 = AllTaps + plane + row_off;
    const device bf16_t* t2 = AllTaps + 2ul * plane + row_off;
    const device bf16_t* t3 = AllTaps + 3ul * plane + row_off;
    device bf16_t* dst = Out + ulong(r) * ulong(p.hidden_dim);

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float v = bf16_to_f32(t0[d]) * p.alpha0;
        v = fma(bf16_to_f32(t1[d]), p.alpha1, v);
        v = fma(bf16_to_f32(t2[d]), p.alpha2, v);
        v = fma(bf16_to_f32(t3[d]), p.alpha3, v);
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.hidden_dim) + p.eps);
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float v = bf16_to_f32(t0[d]) * p.alpha0;
        v = fma(bf16_to_f32(t1[d]), p.alpha1, v);
        v = fma(bf16_to_f32(t2[d]), p.alpha2, v);
        v = fma(bf16_to_f32(t3[d]), p.alpha3, v);
        dst[d] = f32_to_bf16(v * inv_rms * bf16_to_f32(Gamma[d]));
    }
}

kernel void inkling2_mtp_head_norm_rope_bf16(
    const device bf16_t* X [[buffer(0)]],         // [rows, n_heads, head_dim]
    const device bf16_t* Gamma [[buffer(1)]],     // [head_dim]
    device bf16_t* Out [[buffer(2)]],             // [rows, n_heads, head_dim]
    constant InkMtpRopeParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint r = tgid.y;
    if (h >= p.n_heads || r >= p.rows) return;
    ulong base = (ulong(r) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    const device bf16_t* src = X + base;
    device bf16_t* dst = Out + base;

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(src[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.eps);
    uint half_hd = p.head_dim >> 1u;
    float pos = float(p.pos_offset + r);
    for (uint i = lane; i < half_hd; i += 32u) {
        float x0 = bf16_to_f32(src[i]) * inv_rms * bf16_to_f32(Gamma[i]);
        float x1 = bf16_to_f32(src[i + half_hd]) * inv_rms * bf16_to_f32(Gamma[i + half_hd]);
        float inv_freq = pow(p.rope_theta, -2.0f * float(i) / float(p.head_dim));
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        dst[i] = f32_to_bf16(x0 * c - x1 * s);
        dst[i + half_hd] = f32_to_bf16(x1 * c + x0 * s);
    }
}

kernel void inkling2_mtp_ctx_append_bf16(
    const device bf16_t* KIn [[buffer(0)]],
    const device bf16_t* VIn [[buffer(1)]],
    device bf16_t* KCache [[buffer(2)]],
    device bf16_t* VCache [[buffer(3)]],
    constant InkMtpCtxAppendParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint row_elems = p.n_kv_heads * p.head_dim;
    uint total = p.rows * row_elems;
    if (gid >= total) return;
    uint r = gid / row_elems;
    uint col = gid % row_elems;
    uint pos = p.start_pos + r;
    uint dst_row = (p.ring_cap > 0u) ? (pos % p.ring_cap) : pos;
    if (dst_row >= p.max_cap) return;
    ulong dst_idx = ulong(dst_row) * ulong(row_elems) + ulong(col);
    KCache[dst_idx] = KIn[gid];
    VCache[dst_idx] = VIn[gid];
}

kernel void inkling2_mtp_bidir_gqa_bf16(
    const device bf16_t* Q [[buffer(0)]],         // [block_len, n_heads, head_dim]
    const device bf16_t* KCtx [[buffer(1)]],      // [cap, n_kv_heads, head_dim]
    const device bf16_t* VCtx [[buffer(2)]],      // [cap, n_kv_heads, head_dim]
    const device bf16_t* KBlk [[buffer(3)]],      // [block_len, n_kv_heads, head_dim]
    const device bf16_t* VBlk [[buffer(4)]],      // [block_len, n_kv_heads, head_dim]
    device bf16_t* Out [[buffer(5)]],             // [block_len, n_heads, head_dim]
    constant InkMtpBidirAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y;
    if (h >= p.n_heads || qi >= p.block_len) return;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa;
    ulong kv_stride = ulong(p.n_kv_heads) * ulong(p.head_dim);
    ulong kvh_off = ulong(kvh) * ulong(p.head_dim);
    const device bf16_t* q_ptr = Q + (ulong(qi) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    device bf16_t* o_ptr = Out + (ulong(qi) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);

    uint total_kv = p.ctx_len + p.block_len;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    if (p.head_dim == 128u) {
        uint d4 = lane << 2u;
        float4 qv = bf16x4_to_f32x4(q_ptr + d4);
        float4 ov = float4(0.0f);
        for (uint t = 0u; t < total_kv; ++t) {
            const device bf16_t* kp;
            const device bf16_t* vp;
            if (t < p.ctx_len) {
                uint pos = p.ctx_start_pos + t;
                uint row = (p.ring_cap > 0u) ? (pos % p.ring_cap) : pos;
                ulong off = ulong(row) * kv_stride + kvh_off;
                kp = KCtx + off;
                vp = VCtx + off;
            } else {
                ulong off = ulong(t - p.ctx_len) * kv_stride + kvh_off;
                kp = KBlk + off;
                vp = VBlk + off;
            }
            float score = simd_sum(dot(qv, bf16x4_to_f32x4(kp + d4))) * p.scale;
            float new_m = max(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : precise::exp(m_max - new_m);
            float w = precise::exp(score - new_m);
            ov = ov * alpha + bf16x4_to_f32x4(vp + d4) * w;
            l_sum = l_sum * alpha + w;
            m_max = new_m;
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float4 res = ov * inv_l;
        o_ptr[d4] = f32_to_bf16(res.x);
        o_ptr[d4 + 1u] = f32_to_bf16(res.y);
        o_ptr[d4 + 2u] = f32_to_bf16(res.z);
        o_ptr[d4 + 3u] = f32_to_bf16(res.w);
        return;
    }

    float o_acc[8];
    for (uint i = 0u; i < 8u; ++i) o_acc[i] = 0.0f;
    for (uint t = 0u; t < total_kv; ++t) {
        const device bf16_t* kp;
        const device bf16_t* vp;
        if (t < p.ctx_len) {
            uint pos = p.ctx_start_pos + t;
            uint row = (p.ring_cap > 0u) ? (pos % p.ring_cap) : pos;
            ulong off = ulong(row) * kv_stride + kvh_off;
            kp = KCtx + off;
            vp = VCtx + off;
        } else {
            ulong off = ulong(t - p.ctx_len) * kv_stride + kvh_off;
            kp = KBlk + off;
            vp = VBlk + off;
        }
        float acc = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            acc = fma(bf16_to_f32(q_ptr[d]), bf16_to_f32(kp[d]), acc);
        }
        float score = simd_sum(acc) * p.scale;
        float new_m = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : precise::exp(m_max - new_m);
        float w = precise::exp(score - new_m);
        for (uint d = lane, idx = 0u; d < p.head_dim; d += 32u, ++idx) {
            o_acc[idx] = fma(bf16_to_f32(vp[d]), w, o_acc[idx] * alpha);
        }
        l_sum = l_sum * alpha + w;
        m_max = new_m;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint d = lane, idx = 0u; d < p.head_dim; d += 32u, ++idx) {
        o_ptr[d] = f32_to_bf16(o_acc[idx] * inv_l);
    }
}

struct InkMtpBidirSplitParams {
    uint block_len;
    uint ctx_len;
    uint ctx_start_pos;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint num_splits;
    float scale;
    uint pad;
};

// DFlare GQA 3:1 lockstep L1-sharing + Split-KV bidirectional attention Stage 1.
// Grid: (n_kv_heads, block_len, num_splits), TG: (96, 1, 1) (3 simdgroups/TG share K/V in L1!).
kernel void inkling2_mtp_bidir_gqa3_split_bf16(
    const device bf16_t* Q [[buffer(0)]],         // [block_len, n_heads, 128]
    const device bf16_t* KCtx [[buffer(1)]],      // [cap, n_kv_heads, 128]
    const device bf16_t* VCtx [[buffer(2)]],      // [cap, n_kv_heads, 128]
    const device bf16_t* KBlk [[buffer(3)]],      // [block_len, n_kv_heads, 128]
    const device bf16_t* VBlk [[buffer(4)]],      // [block_len, n_kv_heads, 128]
    device float* PartialO [[buffer(5)]],         // [block_len, n_heads, num_splits, 128]
    device float* PartialM [[buffer(6)]],         // [block_len, n_heads, num_splits]
    device float* PartialL [[buffer(7)]],         // [block_len, n_heads, num_splits]
    constant InkMtpBidirSplitParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x;
    uint qi = tgid.y;
    uint sp = tgid.z;
    if (kvh >= p.n_kv_heads || qi >= p.block_len || sp >= p.num_splits || sgitg >= 3u) return;

    uint h = kvh * 3u + sgitg;
    uint total_kv = p.ctx_len + p.block_len;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint t_start = sp * chunk;
    uint t_end = min(t_start + chunk, total_kv);

    ulong kv_stride = ulong(p.n_kv_heads) * 128ul;
    ulong kvh_off = ulong(kvh) * 128ul;
    const device bf16_t* q_ptr = Q + (ulong(qi) * ulong(p.n_heads) + ulong(h)) * 128ul;

    uint d4 = lane << 2u;
    float4 qv = bf16x4_to_f32x4(q_ptr + d4);
    float4 ov = float4(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        const device bf16_t* kp;
        const device bf16_t* vp;
        if (t < p.ctx_len) {
            uint pos = p.ctx_start_pos + t;
            uint row = (p.ring_cap > 0u) ? (pos % p.ring_cap) : pos;
            ulong off = ulong(row) * kv_stride + kvh_off;
            kp = KCtx + off;
            vp = VCtx + off;
        } else {
            ulong off = ulong(t - p.ctx_len) * kv_stride + kvh_off;
            kp = KBlk + off;
            vp = VBlk + off;
        }
        float score = simd_sum(dot(qv, bf16x4_to_f32x4(kp + d4))) * p.scale;
        float new_m = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : precise::exp(m_max - new_m);
        float w = precise::exp(score - new_m);
        ov = ov * alpha + bf16x4_to_f32x4(vp + d4) * w;
        l_sum = l_sum * alpha + w;
        m_max = new_m;
    }

    ulong slot = (ulong(qi) * ulong(p.n_heads) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
    device float* po = PartialO + slot * 128ul;
    po[d4] = ov.x;
    po[d4 + 1u] = ov.y;
    po[d4 + 2u] = ov.z;
    po[d4 + 3u] = ov.w;
    if (lane == 0u) {
        PartialM[slot] = m_max;
        PartialL[slot] = l_sum;
    }
}

// DFlare Split-KV bidirectional attention Stage 2 reduction.
// Grid: (n_heads, block_len, 1), TG: (32, 1, 1)
kernel void inkling2_mtp_bidir_gqa_reduce_bf16(
    const device float* PartialO [[buffer(0)]],   // [block_len, n_heads, num_splits, 128]
    const device float* PartialM [[buffer(1)]],   // [block_len, n_heads, num_splits]
    const device float* PartialL [[buffer(2)]],   // [block_len, n_heads, num_splits]
    device bf16_t* Out [[buffer(3)]],             // [block_len, n_heads, 128]
    constant InkMtpBidirSplitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y;
    if (h >= p.n_heads || qi >= p.block_len) return;

    ulong base_slot = (ulong(qi) * ulong(p.n_heads) + ulong(h)) * ulong(p.num_splits);
    float global_m = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        global_m = max(global_m, PartialM[base_slot + sp]);
    }

    uint d4 = lane << 2u;
    float4 ov = float4(0.0f);
    float total_l = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float m_sp = PartialM[base_slot + sp];
        if (m_sp == -INFINITY) continue;
        float w = precise::exp(m_sp - global_m);
        total_l += PartialL[base_slot + sp] * w;
        const device float* po = PartialO + (base_slot + sp) * 128ul + d4;
        ov += float4(po[0], po[1], po[2], po[3]) * w;
    }

    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    float4 res = ov * inv_l;
    device bf16_t* o_ptr = Out + (ulong(qi) * ulong(p.n_heads) + ulong(h)) * 128ul;
    o_ptr[d4] = f32_to_bf16(res.x);
    o_ptr[d4 + 1u] = f32_to_bf16(res.y);
    o_ptr[d4 + 2u] = f32_to_bf16(res.z);
    o_ptr[d4 + 3u] = f32_to_bf16(res.w);
}

// Fuses `summed = bf16(x) + bf16(res)` (unrounded FP32), `carried = bf16(summed)`, and
// `normed = rmsnorm(summed, Gamma)` -> BF16 (exact `draft.rs:215-218` semantics!).
kernel void inkling2_mtp_add_norm_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device bf16_t* Res [[buffer(1)]],
    const device bf16_t* Gamma [[buffer(2)]],
    device bf16_t* Carried [[buffer(3)]],
    device bf16_t* Normed [[buffer(4)]],
    constant InkRmsNormParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid;
    if (r >= p.num_rows) return;
    ulong base = ulong(r) * ulong(p.dim);
    const device bf16_t* xr = X + base;
    const device bf16_t* rr = Res + base;
    device bf16_t* cr = Carried + base;
    device bf16_t* nr = Normed + base;
    bool has_res = (p.pad != 0u);

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = bf16_to_f32(xr[d]) + (has_res ? bf16_to_f32(rr[d]) : 0.0f);
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = bf16_to_f32(xr[d]) + (has_res ? bf16_to_f32(rr[d]) : 0.0f);
        cr[d] = f32_to_bf16(v);
        nr[d] = f32_to_bf16(v * inv_rms * bf16_to_f32(Gamma[d]));
    }
}

kernel void inkling2_mtp_swiglu_bf16(
    const device bf16_t* Gate [[buffer(0)]],
    const device bf16_t* Up [[buffer(1)]],
    device bf16_t* Out [[buffer(2)]],
    constant InkElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float g = bf16_to_f32(Gate[gid]);
    float u = bf16_to_f32(Up[gid]);
    float sig = (g >= -80.0f) ? (1.0f / (1.0f + precise::exp(-g))) : 0.0f;
    Out[gid] = f32_to_bf16((g * sig) * u);
}

kernel void inkling2_mtp_concat_ctx_bf16(
    const device bf16_t* X [[buffer(0)]],         // [count, D]
    const device bf16_t* Newest [[buffer(1)]],    // [D]
    device bf16_t* Out [[buffer(2)]],             // [count, 2*D]
    constant InkVisionRowParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint row_w = p.hidden_dim * 2u;
    uint total = p.seq_len * row_w;
    if (gid >= total) return;
    uint r = gid / row_w;
    uint col = gid % row_w;
    if (col < p.hidden_dim) {
        Out[gid] = X[ulong(r) * ulong(p.hidden_dim) + ulong(col)];
    } else {
        Out[gid] = Newest[col - p.hidden_dim];
    }
}

kernel void inkling2_mtp_add_bias_f32(
    device float* X [[buffer(0)]],                // [rows, dim]
    const device float* Bias [[buffer(1)]],       // [dim]
    constant InkVisionRowParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.seq_len * p.hidden_dim;
    if (gid >= total) return;
    X[gid] += Bias[gid % p.hidden_dim];
}

// Single-TG Markov-RNN step (100% GPU, zero CPU roundtrip between draft steps!):
//   raw[0..3*R] = bf16([state(R), markov_w1[prev_tok](R)] @ rnn_state_w^T + hidden[step])
//   gate = bf16(sigmoid(raw[0..R])), cand = bf16(tanh(raw[R..2R])), latent = bf16(tanh(raw[2R..3R]))
//   state = bf16(gate * state + (1 - gate) * cand)
// Grid: (1, 1, 1), TG: (256, 1, 1) (rank <= 256)
kernel void inkling2_mtp_rnn_step_bf16(
    const device uint* PrevTok [[buffer(0)]],     // [1]
    const device bf16_t* MarkovW1 [[buffer(1)]],  // [vocab, rank]
    const device bf16_t* RnnStateW [[buffer(2)]], // [3*rank, 2*rank]
    const device float* Hidden [[buffer(3)]],     // [count, 3*rank]
    device bf16_t* State [[buffer(4)]],           // [rank] (in/out)
    device bf16_t* Latent [[buffer(5)]],          // [rank] (out)
    constant InkMtpMarkovParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_in[512];
    uint r = p.rank;
    uint tok = PrevTok[0];
    if (tok >= p.vocab_size) tok = 0u;
    if (tid < r) {
        tg_in[tid] = bf16_to_f32(State[tid]);
        tg_in[r + tid] = bf16_to_f32(MarkovW1[ulong(tok) * ulong(r) + ulong(tid)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < r) {
        uint in_dim = r * 2u;
        const device bf16_t* wg = RnnStateW + ulong(tid) * ulong(in_dim);
        const device bf16_t* wc = RnnStateW + ulong(r + tid) * ulong(in_dim);
        const device bf16_t* wo = RnnStateW + ulong(2u * r + tid) * ulong(in_dim);
        const device float* h_row = Hidden + ulong(p.step) * ulong(3u * r);

        float ag = 0.0f;
        float ac = 0.0f;
        float ao = 0.0f;
        for (uint k = 0u; k < in_dim; ++k) {
            float xv = tg_in[k];
            ag = fma(xv, bf16_to_f32(wg[k]), ag);
            ac = fma(xv, bf16_to_f32(wc[k]), ac);
            ao = fma(xv, bf16_to_f32(wo[k]), ao);
        }
        float g_raw = bf16_to_f32(f32_to_bf16(ag + h_row[tid]));
        float c_raw = bf16_to_f32(f32_to_bf16(ac + h_row[r + tid]));
        float o_raw = bf16_to_f32(f32_to_bf16(ao + h_row[2u * r + tid]));

        float g_sig = (g_raw >= -80.0f) ? (1.0f / (1.0f + precise::exp(-g_raw))) : 0.0f;
        float g_bf = bf16_to_f32(f32_to_bf16(g_sig));
        float c_bf = bf16_to_f32(f32_to_bf16(tanh(c_raw)));
        float s_prev = tg_in[tid];
        float s_new = fma(g_bf, s_prev, (1.0f - g_bf) * c_bf);
        State[tid] = f32_to_bf16(s_new);
        Latent[tid] = f32_to_bf16(tanh(o_raw));
    }
}

// Fused Markov-head logits + parallel GPU argmax Stage 1 (8 lanes/row = 16 vocab rows/TG):
//   val[v] = base[step, v] + fold_bias[v] + dot(latent[0..rank], fold_weight[v, 0..rank])
// Softcap(val, 30.0) is strictly monotonic, so argmax(val) == argmax(softcap(val, 30.0)).
// Grid: (num_tgs, 1, 1), TG: (128, 1, 1) (16 sub-groups of 8 lanes -> 3 shuffles, ~250 GB/s!)
kernel void inkling2_mtp_markov_argmax_stage1_bf16(
    const device bf16_t* Base [[buffer(0)]],       // [count, vocab_size]
    const device bf16_t* FoldBias [[buffer(1)]],   // [vocab_size]
    const device bf16_t* FoldWeight [[buffer(2)]], // [vocab_size, rank]
    const device bf16_t* Latent [[buffer(3)]],     // [rank]
    device float* PartialVal [[buffer(4)]],        // [num_tgs]
    device uint* PartialIdx [[buffer(5)]],         // [num_tgs]
    constant InkMtpMarkovParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_lat[256];
    threadgroup float sub_val[16];
    threadgroup uint sub_idx[16];

    uint tid = sgitg * 32u + lane;
    for (uint i = tid; i < p.rank; i += 128u) {
        tg_lat[i] = bf16_to_f32(Latent[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint chunk = (p.vocab_size + p.num_tgs - 1u) / p.num_tgs;
    uint v_start = tgid * chunk;
    uint v_end = min(v_start + chunk, p.vocab_size);
    const device bf16_t* base_row = Base + ulong(p.step) * ulong(p.vocab_size);

    uint sub_id = tid >> 3u;     // 0..15
    uint sub_lane = tid & 7u;    // 0..7
    float best_v = -INFINITY;
    uint best_i = 0u;
    uint r4 = p.rank >> 2u;
    for (uint v = v_start + sub_id; v < v_end; v += 16u) {
        const device bf16_t* w_row = FoldWeight + ulong(v) * ulong(p.rank);
        float acc = 0.0f;
        for (uint i = sub_lane; i < r4; i += 8u) {
            uint k0 = i << 2u;
            float4 lv = float4(tg_lat[k0], tg_lat[k0 + 1u], tg_lat[k0 + 2u], tg_lat[k0 + 3u]);
            acc += dot(lv, bf16x4_to_f32x4(w_row + k0));
        }
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (sub_lane == 0u) {
            float val = bf16_to_f32(base_row[v]) + bf16_to_f32(FoldBias[v]) + acc;
            if (val > best_v) {
                best_v = val;
                best_i = v;
            }
        }
    }
    if (sub_lane == 0u) {
        sub_val[sub_id] = best_v;
        sub_idx[sub_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sub_val[0];
        uint bi = sub_idx[0];
        for (uint s = 1u; s < 16u; ++s) {
            if (sub_val[s] > bv) {
                bv = sub_val[s];
                bi = sub_idx[s];
            }
        }
        PartialVal[tgid] = bv;
        PartialIdx[tgid] = bi;
    }
}

kernel void inkling2_mtp_markov_argmax_stage2_u32(
    const device float* PartialVal [[buffer(0)]],
    const device uint* PartialIdx [[buffer(1)]],
    device uint* PrevTok [[buffer(2)]],
    device uint* OutTokens [[buffer(3)]],
    constant InkMtpMarkovParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_v[256];
    threadgroup uint tg_i[256];
    float bv = -INFINITY;
    uint bi = 0u;
    for (uint i = tid; i < p.num_tgs; i += 256u) {
        float v = PartialVal[i];
        if (v > bv) {
            bv = v;
            bi = PartialIdx[i];
        }
    }
    tg_v[tid] = bv;
    tg_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && tg_v[tid + stride] > tg_v[tid]) {
            tg_v[tid] = tg_v[tid + stride];
            tg_i[tid] = tg_i[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        PrevTok[0] = tg_i[0];
        OutTokens[p.step] = tg_i[0];
    }
}

struct InkSconvRestoreParams {
    uint num_slots;
    uint kv_dim;
    uint hidden_dim;
    uint hist;
    uint max_verify;
    uint accepted;
};

// Reconstructs exact `[hist, C]` FP32 SConv rolling state at `L + accepted` from pre-verify
// `Checkpoint` (`L`) + recorded verify inputs `Trace` (`[max_verify, C]` BF16) in 1 GPU dispatch
// — eliminates the full 48-layer replay on partial MTP acceptance!
kernel void inkling2_sconv_restore_prefix_f32(
    const device float* Checkpoint [[buffer(0)]],
    const device bf16_t* Trace [[buffer(1)]],
    device float* Active [[buffer(2)]],
    constant InkSconvRestoreParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint slot_ch = 2u * p.kv_dim + 2u * p.hidden_dim;
    uint total = p.num_slots * slot_ch;
    if (gid >= total) return;
    uint slot = gid / slot_ch;
    uint ch = gid % slot_ch;

    uint sub_off_ch;
    uint c_dim;
    uint c;
    if (ch < p.kv_dim) {
        sub_off_ch = 0u;
        c_dim = p.kv_dim;
        c = ch;
    } else if (ch < 2u * p.kv_dim) {
        sub_off_ch = p.kv_dim;
        c_dim = p.kv_dim;
        c = ch - p.kv_dim;
    } else if (ch < 2u * p.kv_dim + p.hidden_dim) {
        sub_off_ch = 2u * p.kv_dim;
        c_dim = p.hidden_dim;
        c = ch - 2u * p.kv_dim;
    } else {
        sub_off_ch = 2u * p.kv_dim + p.hidden_dim;
        c_dim = p.hidden_dim;
        c = ch - (2u * p.kv_dim + p.hidden_dim);
    }

    ulong ck_base = (ulong(slot) * ulong(slot_ch) + ulong(sub_off_ch)) * ulong(p.hist);
    ulong tr_base = (ulong(slot) * ulong(slot_ch) + ulong(sub_off_ch)) * ulong(p.max_verify);

    for (uint h = 0u; h < p.hist; ++h) {
        int rel = int(p.accepted) - int(p.hist - h);
        float val;
        if (rel < 0) {
            uint ck_h = uint(int(p.hist) + rel);
            val = Checkpoint[ck_base + ulong(ck_h) * ulong(c_dim) + ulong(c)];
        } else {
            val = bf16_to_f32(Trace[tr_base + ulong(rel) * ulong(c_dim) + ulong(c)]);
        }
        Active[ck_base + ulong(h) * ulong(c_dim) + ulong(c)] = val;
    }
}
