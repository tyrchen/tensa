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
