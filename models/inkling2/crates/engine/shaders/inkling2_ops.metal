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
// 2. Dense Linear Projections (exact FP32 accumulation; BF16/F32 variants)
//    Grid: (ceil(N / 4), M, 1), TG: (128, 1, 1) (4 simdgroups = 4 output rows/TG)
// ============================================================================

kernel void inkling2_bf16_linear_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device bf16_t* W [[buffer(1)]],
    device bf16_t* C [[buffer(2)]],
    constant InkLinearParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;
    const device bf16_t* a_row = A + ulong(m) * p.K;
    const device bf16_t* w_row = W + ulong(n) * p.K;
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(bf16_to_f32(a_row[k]), bf16_to_f32(w_row[k]), acc);
    }
    float tot = simd_sum(acc);
    if (lane == 0u) {
        C[ulong(m) * p.N + n] = f32_to_bf16(tot);
    }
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
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;
    const device bf16_t* a_row = A + ulong(m) * p.K;
    const device bf16_t* w_row = W + ulong(n) * p.K;
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(bf16_to_f32(a_row[k]), bf16_to_f32(w_row[k]), acc);
    }
    float tot = simd_sum(acc);
    if (lane == 0u) {
        C[ulong(m) * p.N + n] = tot;
    }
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
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;
    const device float* a_row = A + ulong(m) * p.K;
    const device bf16_t* w_row = W + ulong(n) * p.K;
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(a_row[k], bf16_to_f32(w_row[k]), acc);
    }
    float tot = simd_sum(acc);
    if (lane == 0u) {
        C[ulong(m) * p.N + n] = tot;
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

// Grid: (num_tokens, 1, 1), TG: (32, 1, 1) (supports num_experts <= 256, top_k <= 16)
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
    if (t >= p.num_tokens || lane != 0u || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts) return;

    const device float* lr = Logits + ulong(t) * p.num_experts;
    float scores[256];
    float biased[256];
    bool picked[256];
    for (uint e = 0u; e < p.num_experts; ++e) {
        float x = lr[e];
        float s = (x >= -80.0f) ? (1.0f / (1.0f + precise::exp(-x))) : 0.0f;
        scores[e] = s;
        biased[e] = (p.has_bias != 0u) ? (s + Bias[e]) : s;
        picked[e] = false;
    }

    uint sel_idx[16];
    float sel_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint best_e = 0u;
        bool found = false;
        float best_v = -INFINITY;
        for (uint e = 0u; e < p.num_experts; ++e) {
            if (picked[e]) continue;
            if (!found || biased[e] > best_v) {
                best_v = biased[e];
                best_e = e;
                found = true;
            }
        }
        picked[best_e] = true;
        sel_idx[k] = best_e;
        sel_w[k] = scores[best_e];
        w_sum += scores[best_e];
    }

    float inv_sum = p.route_scale / (w_sum + p.norm_eps);
    ulong out_base = ulong(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        TopKIdx[out_base + k] = sel_idx[k];
        TopKW[out_base + k] = sel_w[k] * inv_sum;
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
