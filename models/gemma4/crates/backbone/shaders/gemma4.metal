// Native Metal 3 / Metal 4 NAX compute kernels for Gemma 4 Strands Decider v2
// (E2B / E4B / 12B / 31B, `clade:RFC-135`).
//
// Dense BF16 GEMM/GEMV is delegated directly to `tensa-ops` (`TENSA_OPS_METALLIB`, Metal 4 NAX
// multi-tile + Split-K + vectorized `bf16_gemv`). This shader provides:
// - Metal 4 NAX `matmul2d` FlashAttention-2 bidirectional SDPA for Gemma 4 Vision Tower (`D=64`)
// - Fused Vision Tower QKV clamp+norm+2D-RoPE+split, clamped split-GeGLU, and clamped RMSNorm
// - Zero-barrier L1-cached GQA-native `prefix_bidir` & `shared_prefix` text SDPA
// - Fused text QKV norm+RoPE+split, fused residual_add+RMSNorm, fused PLE combine, and row ops

#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

struct RmsNormParams {
    uint s;
    uint d;
    uint has_weight;
    float eps;
};

struct ResidualAddRmsNormParams {
    uint s;
    uint d;
    float eps;
    float scalar;
    float out_lo;
    float out_hi;
    uint _pad0;
    uint _pad1;
};

struct EmbedGatherParams {
    uint s;
    uint d;
    uint vocab;
    float scale;
};

struct PleCombineParams {
    uint s;
    uint num_layers;
    uint ple_dim;
    float eps;
    float ctx_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct RopeParamsGpu {
    uint s;
    uint heads;
    uint head_dim;
    uint _pad;
};

struct QkvNormRopeSplitParams {
    uint s;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint k_eq_v;
    float eps;
    uint _pad0;
    uint _pad1;
};

struct PrefixBidirSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint split;
    float scale;
    uint _pad;
};

struct BidirWindowSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint sliding_window;
    float scale;
    uint _pad;
};

struct SharedPrefixSdpaParams {
    uint total_q_tokens;
    uint state_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    float scale;
    uint _pad0;
    uint _pad1;
};

struct ElemParams {
    uint count;
    float scalar;
    uint _pad0;
    uint _pad1;
};

struct GegluSplitParams {
    uint m;
    uint inter;
    uint _pad0;
    uint _pad1;
};

struct ClampParams {
    uint count;
    float lo;
    float hi;
    uint _pad;
};

struct GatherRowsParams {
    uint num_rows;
    uint width;
    uint src_layer_stride;
    uint dst_layer_stride;
};

struct ScatterRowsParams {
    uint num_rows;
    uint width;
    uint dst_row_offset;
    uint _pad;
};

struct VisionPosAddParams {
    uint patch_w;
    uint patch_h;
    uint hidden_size;
    uint pos_table_len;
};

struct VisionRope2dParams {
    uint patch_w;
    uint patch_h;
    uint heads;
    uint head_dim;
};

struct VisionSdpaParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    float scale;
};

struct RmsNormClampedParams {
    uint s;
    uint d;
    float eps;
    float in_lo;
    float in_hi;
    float out_lo;
    float out_hi;
    uint _pad;
};

struct VisionQkvSplitParams {
    uint patch_w;
    uint patch_h;
    uint heads;
    uint head_dim;
    float eps;
    float q_lo;
    float q_hi;
    float k_lo;
    float k_hi;
    float v_lo;
    float v_hi;
    uint _pad;
};

struct VisionGegluSplitParams {
    uint m;
    uint inter;
    float gate_lo;
    float gate_hi;
    float up_lo;
    float up_hi;
    float out_lo;
    float out_hi;
};

struct VisionPoolParams {
    uint patch_w;
    uint patch_h;
    uint kernel_sz;
    uint hidden_size;
    float root_hidden;
    uint standardize;
    uint _pad0;
    uint _pad1;
};

inline float gelu_pytorch_tanh(float x) {
    float x3 = x * x * x;
    float inner = fma(0.044715f, x3, x) * 0.7978845608028654f;
    inner = clamp(inner, -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

// ---------------------------------------------------------------------------
// 0. Native Hardware `bfloat4` NR=2 GEMV (`M == 1`) for Apple M5 Pro Bandwidth Saturation
//    Reads `x` ONCE across 2 output rows per simdgroup (8 rows/TG, 2x less `x` bandwidth,
//    native hardware `bfloat4` conversion instead of software bit-shifts).
//    Threadgroup: (128, 1, 1), Grid (threadgroups): (ceil(N / 8), 1, 1)
// ---------------------------------------------------------------------------

kernel void bf16_gemv_nr2(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& k_dim [[buffer(3)]],
    constant uint& n_dim [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) {
        return;
    }
    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);

    const device bfloat* w0 = w + size_t(r0) * size_t(k_dim);
    const device bfloat* w1 = w + size_t(r1) * size_t(k_dim);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if ((k_dim & 7u) == 0u) {
        uint k8 = k_dim >> 3;
        const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);
        const device bfloat4* w0_4 = reinterpret_cast<const device bfloat4*>(w0);
        const device bfloat4* w1_4 = reinterpret_cast<const device bfloat4*>(w1);
        for (uint i = lane; i < k8; i += 32u) {
            uint j = i << 1;
            float4 xa = float4(x4[j]);
            float4 xb = float4(x4[j + 1u]);
            acc0 += dot(xa, float4(w0_4[j])) + dot(xb, float4(w0_4[j + 1u]));
            acc1 += dot(xa, float4(w1_4[j])) + dot(xb, float4(w1_4[j + 1u]));
        }
    } else {
        for (uint i = lane; i < k_dim; i += 32u) {
            float xv = float(x[i]);
            acc0 = fma(xv, float(w0[i]), acc0);
            acc1 = fma(xv, float(w1[i]), acc1);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        y[r0] = bfloat(acc0);
        if (row0 + 1u < n_dim) {
            y[r1] = bfloat(acc1);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Gemma 4 RMSNorm (weighted or parameter-free `v_norm`) + Clamped Variant
// ---------------------------------------------------------------------------

kernel void rmsnorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);

    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(x[base + i]);
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(x[base + i]) * ir;
        if (p.has_weight != 0u) {
            v *= float(w[i]);
        }
        out[base + i] = bfloat(v);
    }
}

kernel void rmsnorm_clamped_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormClampedParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);

    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = clamp(float(x[base + i]), p.in_lo, p.in_hi);
        v = float(bfloat(v));
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    for (uint i = tid; i < p.d; i += 256u) {
        float xc = float(bfloat(clamp(float(x[base + i]), p.in_lo, p.in_hi)));
        float v = float(bfloat(xc * ir * float(w[i])));
        out[base + i] = bfloat(clamp(v, p.out_lo, p.out_hi));
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Residual Add + RMSNorm (+ optional post-norm clamp)
// ---------------------------------------------------------------------------

kernel void residual_add_rmsnorm_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant ResidualAddRmsNormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);

    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        bfloat h_new = bfloat((float(hidden[base + i]) + float(delta[base + i])) * p.scalar);
        hidden[base + i] = h_new;
        float v = float(h_new);
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(bfloat(float(hidden[base + i]) * ir * float(w[i])));
        out[base + i] = bfloat(clamp(v, p.out_lo, p.out_hi));
    }
}

// ---------------------------------------------------------------------------
// 3. Scaled BF16 Embedding Gather (64-bit indexing for 4.4 GiB PLE tables)
// ---------------------------------------------------------------------------

kernel void embed_gather_scaled_bf16(
    const device uint* token_ids [[buffer(0)]],
    const device bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant EmbedGatherParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint tok = token_ids[s];
    float v = (tok < p.vocab) ? (float(table[size_t(tok) * size_t(p.d) + size_t(d)]) * p.scale) : 0.0f;
    out[size_t(s) * size_t(p.d) + size_t(d)] = bfloat(v);
}

// ---------------------------------------------------------------------------
// 4. Fused PLE Scale + RMSNorm + Combine + Layer-Major [L, S, P] Transpose
// ---------------------------------------------------------------------------

kernel void ple_combine_bf16(
    const device bfloat* ctx_ple [[buffer(0)]],
    const device bfloat* tok_ple [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    device bfloat* out_layer_major [[buffer(3)]],
    constant PleCombineParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint l = tgid.y;
    uint s = tgid.z;
    if (l >= p.num_layers || s >= p.s) {
        return;
    }
    size_t in_base = (size_t(s) * size_t(p.num_layers) + size_t(l)) * size_t(p.ple_dim);
    size_t out_base = (size_t(l) * size_t(p.s) + size_t(s)) * size_t(p.ple_dim);

    float sq = 0.0f;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        float c = float(bfloat(float(ctx_ple[in_base + i]) * p.ctx_scale));
        sq = fma(c, c, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(p.ple_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float INV_SQRT2 = 0.7071067811865476f;
    float ir = inv_rms;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        float c = float(bfloat(float(ctx_ple[in_base + i]) * p.ctx_scale));
        bfloat normed = bfloat(c * ir * float(norm_w[i]));
        float combined = (float(normed) + float(tok_ple[in_base + i])) * INV_SQRT2;
        out_layer_major[out_base + i] = bfloat(combined);
    }
}

// Projection-only PLE (`clade:DES-512`, EmbeddingGemma 2): scales ctx_ple by ctx_scale,
// applies RMSNorm(norm_w), and transposes `[S, L, P]` -> `[L, S, P]`.
kernel void ple_proj_only_bf16(
    const device bfloat* ctx_ple [[buffer(0)]],
    const device bfloat* norm_w [[buffer(1)]],
    device bfloat* out_layer_major [[buffer(2)]],
    constant PleCombineParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint l = tgid.y;
    uint s = tgid.z;
    if (l >= p.num_layers || s >= p.s) {
        return;
    }
    size_t in_base = (size_t(s) * size_t(p.num_layers) + size_t(l)) * size_t(p.ple_dim);
    size_t out_base = (size_t(l) * size_t(p.s) + size_t(s)) * size_t(p.ple_dim);

    float sq = 0.0f;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        float c = float(bfloat(float(ctx_ple[in_base + i]) * p.ctx_scale));
        sq = fma(c, c, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(p.ple_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        float c = float(bfloat(float(ctx_ple[in_base + i]) * p.ctx_scale));
        out_layer_major[out_base + i] = bfloat(c * ir * float(norm_w[i]));
    }
}

// ---------------------------------------------------------------------------
// 5. In-Place Half-Rotated RoPE on [S, H, D]
// ---------------------------------------------------------------------------

kernel void rope_half_bf16(
    device bfloat* x [[buffer(0)]],
    const device uint* pos_ids [[buffer(1)]],
    const device float* cos_tbl [[buffer(2)]],
    const device float* sin_tbl [[buffer(3)]],
    constant RopeParamsGpu& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint i = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    if (i >= half_d || h >= p.heads || s >= p.s) {
        return;
    }
    uint pos = pos_ids[s];
    float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    size_t base = (size_t(s) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    float x0 = float(x[base + i]);
    float x1 = float(x[base + half_d + i]);
    x[base + i] = bfloat(x0 * c - x1 * sn);
    x[base + half_d + i] = bfloat(x1 * c + x0 * sn);
}

// ---------------------------------------------------------------------------
// 6. Fused Text QKV Split + Per-Head Norm (`q_norm` / `k_norm` / `v_norm`) + RoPE
// ---------------------------------------------------------------------------

kernel void qkv_norm_rope_split_bf16(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]],
    const device uint* pos_ids [[buffer(3)]],
    const device float* cos_tbl [[buffer(4)]],
    const device float* sin_tbl [[buffer(5)]],
    device bfloat* q_out [[buffer(6)]],
    device bfloat* k_out [[buffer(7)]],
    device bfloat* v_out [[buffer(8)]],
    constant QkvNormRopeSplitParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint h_slot = tgid.x;
    uint s = tgid.y;
    uint total_heads = p.n_heads + ((p.k_eq_v != 0u) ? p.kv_heads : (2u * p.kv_heads));
    if (h_slot >= total_heads || s >= p.s) {
        return;
    }

    uint hd = p.head_dim;
    uint half_d = hd >> 1;
    size_t in_base = (size_t(s) * size_t(total_heads) + size_t(h_slot)) * size_t(hd);

    threadgroup float vec[512];
    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = float(qkv[in_base + i]);
        vec[i] = v;
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrt(tot / float(hd) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    if (h_slot < p.n_heads) {
        uint pos = pos_ids[s];
        size_t out_base = (size_t(s) * size_t(p.n_heads) + size_t(h_slot)) * size_t(hd);
        for (uint i = tid; i < half_d; i += 256u) {
            float x0 = float(bfloat(vec[i] * ir * float(q_norm_w[i])));
            float x1 = float(bfloat(vec[half_d + i] * ir * float(q_norm_w[half_d + i])));
            float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            q_out[out_base + i] = bfloat(x0 * c - x1 * sn);
            q_out[out_base + half_d + i] = bfloat(x1 * c + x0 * sn);
        }
    } else if (h_slot < p.n_heads + p.kv_heads) {
        uint kvh = h_slot - p.n_heads;
        uint pos = pos_ids[s];
        size_t out_base = (size_t(s) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        for (uint i = tid; i < half_d; i += 256u) {
            float r0 = vec[i];
            float r1 = vec[half_d + i];
            float x0 = float(bfloat(r0 * ir * float(k_norm_w[i])));
            float x1 = float(bfloat(r1 * ir * float(k_norm_w[half_d + i])));
            float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            k_out[out_base + i] = bfloat(x0 * c - x1 * sn);
            k_out[out_base + half_d + i] = bfloat(x1 * c + x0 * sn);
            if (p.k_eq_v != 0u) {
                v_out[out_base + i] = bfloat(r0 * ir);
                v_out[out_base + half_d + i] = bfloat(r1 * ir);
            }
        }
    } else {
        uint kvh = h_slot - p.n_heads - p.kv_heads;
        size_t out_base = (size_t(s) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        for (uint i = tid; i < hd; i += 256u) {
            v_out[out_base + i] = bfloat(vec[i] * ir);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Elementwise GeGLU, Split-GeGLU, Clamp, Residual Add, Scale
// ---------------------------------------------------------------------------

kernel void geglu_mul_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    float g = float(gate[gid]);
    float u = float(up[gid]);
    out[gid] = bfloat(gelu_pytorch_tanh(g) * u);
}

kernel void geglu_split_bf16(
    const device bfloat* gate_up [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant GegluSplitParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.m) {
        return;
    }
    size_t row2 = size_t(m) * size_t(p.inter) * 2u;
    float g = float(gate_up[row2 + size_t(i)]);
    float u = float(gate_up[row2 + size_t(p.inter) + size_t(i)]);
    out[size_t(m) * size_t(p.inter) + size_t(i)] = bfloat(gelu_pytorch_tanh(g) * u);
}

kernel void clamp_bf16(
    const device bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant ClampParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    out[gid] = bfloat(clamp(float(x[gid]), p.lo, p.hi));
}

kernel void residual_add_scaled_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    hidden[gid] = bfloat((float(hidden[gid]) + float(delta[gid])) * p.scalar);
}

kernel void scale_inplace_bf16(
    device bfloat* x [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    x[gid] = bfloat(float(x[gid]) * p.scalar);
}

// ---------------------------------------------------------------------------
// 8. Row Gather & Row Scatter
// ---------------------------------------------------------------------------

kernel void gather_rows_bf16(
    const device bfloat* src [[buffer(0)]],
    const device uint* row_indices [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant GatherRowsParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint r = gid.y;
    uint slice = gid.z;
    if (col >= p.width || r >= p.num_rows) {
        return;
    }
    uint src_row = row_indices[r];
    size_t src_idx = size_t(slice) * size_t(p.src_layer_stride) + size_t(src_row) * size_t(p.width) + size_t(col);
    size_t dst_idx = size_t(slice) * size_t(p.dst_layer_stride) + size_t(r) * size_t(p.width) + size_t(col);
    dst[dst_idx] = src[src_idx];
}

kernel void scatter_rows_bf16(
    const device bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant ScatterRowsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint r = gid.y;
    if (col >= p.width || r >= p.num_rows) {
        return;
    }
    dst[size_t(p.dst_row_offset + r) * size_t(p.width) + size_t(col)] =
        src[size_t(r) * size_t(p.width) + size_t(col)];
}

// ---------------------------------------------------------------------------
// 9. Zero-Barrier L1-Cached GQA-Native `prefix_bidir` SDPA (D=256/512)
//    Threadgroup: (32, 4, 1), Grid (threadgroups): (1, ceil(q_len / 4), n_heads)
// ---------------------------------------------------------------------------

kernel void prefix_bidir_sdpa_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant PrefixBidirSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_idx = tgid.y * 4u + sg_id;
    uint h = tgid.z;
    if (q_idx >= p.q_len || h >= p.n_heads) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;

    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    float4 q_reg[4];
    float4 acc[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    uint k_end = (p.split > 0u && q_idx < p.split) ? p.split : p.kv_len;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint ki = 0u; ki < k_end; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = (ki == 0u) ? score : max(m_max, score);
        float alpha = (ki == 0u) ? 0.0f : exp(m_max - m_new);
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = bfloat4(acc[j] * inv_l);
    }
}

// Bidirectional sliding-window or full SDPA (`clade:DES-512`, EmbeddingGemma 2).
// Threadgroup: (32, 4, 1), Grid (threadgroups): (1, ceil(q_len / 4), n_heads).
kernel void bidir_window_sdpa_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant BidirWindowSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_idx = tgid.y * 4u + sg_id;
    uint h = tgid.z;
    if (q_idx >= p.q_len || h >= p.n_heads) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;

    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    float4 q_reg[4];
    float4 acc[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    uint k_start = (p.sliding_window > 0u && q_idx > p.sliding_window)
        ? (q_idx - p.sliding_window)
        : 0u;
    uint k_end = (p.sliding_window > 0u)
        ? min(p.kv_len, q_idx + p.sliding_window + 1u)
        : p.kv_len;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint ki = k_start; ki < k_end; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        bool first = (ki == k_start);
        float m_new = first ? score : max(m_max, score);
        float alpha = first ? 0.0f : exp(m_max - m_new);
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = bfloat4(acc[j] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 10. Zero-Barrier L1-Cached Multi-Question Shared-Prefix Bidirectional SDPA
//     Threadgroup: (32, 4, 1), Grid (threadgroups): (1, ceil(total_q_tokens / 4), n_heads)
// ---------------------------------------------------------------------------

kernel void shared_prefix_sdpa_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_state [[buffer(1)]],
    const device bfloat* v_state [[buffer(2)]],
    const device bfloat* k_q [[buffer(3)]],
    const device bfloat* v_q [[buffer(4)]],
    const device uint* q_owner [[buffer(5)]],
    const device uint* q_starts [[buffer(6)]],
    const device uint* q_lens [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant SharedPrefixSdpaParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_idx = tgid.y * 4u + sg_id;
    uint h = tgid.z;
    if (q_idx >= p.total_q_tokens || h >= p.n_heads) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;

    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    float4 q_reg[4];
    float4 acc[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    bool has_any = false;

    for (uint ki = 0u; ki < p.state_len; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_state + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_state + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = has_any ? max(m_max, score) : score;
        float alpha = has_any ? exp(m_max - m_new) : 0.0f;
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;
        has_any = true;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    uint owner = q_owner[q_idx];
    uint q_start = q_starts[owner];
    uint q_end = q_start + q_lens[owner];
    for (uint ki = q_start; ki < q_end; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_q + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_q + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = has_any ? max(m_max, score) : score;
        float alpha = has_any ? exp(m_max - m_new) : 0.0f;
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;
        has_any = true;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = bfloat4(acc[j] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 11. Gemma 4 Vision Tower Fused Kernels + Metal 4 NAX FlashAttention-2
// ---------------------------------------------------------------------------

kernel void vision_patch_pos_add_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* pos_table [[buffer(1)]],
    constant VisionPosAddParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint patch = gid.y;
    uint num_patches = p.patch_w * p.patch_h;
    if (d >= p.hidden_size || patch >= num_patches) {
        return;
    }
    uint px = patch % p.patch_w;
    uint py = patch / p.patch_w;
    size_t axis_stride = size_t(p.pos_table_len) * size_t(p.hidden_size);
    float ex = float(pos_table[size_t(px) * size_t(p.hidden_size) + size_t(d)]);
    float ey = float(pos_table[axis_stride + size_t(py) * size_t(p.hidden_size) + size_t(d)]);
    size_t h_idx = size_t(patch) * size_t(p.hidden_size) + size_t(d);
    hidden[h_idx] = bfloat(float(hidden[h_idx]) + float(bfloat(ex + ey)));
}

// Fused Vision QKV output-clamp + per-head RMSNorm + 2D Axial RoPE + Split!
// Replaces 10 dispatches per ViT layer with 1 kernel!
// Threadgroup: (32, 3, 1) -> 3 simdgroups (Q, K, V) for one `(head, patch)`!
// Grid (threadgroups): (heads, patch_w * patch_h, 1)
kernel void vision_qkv_clamp_norm_rope_split_bf16(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]],
    const device float* inv_freq [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]],
    device bfloat* k_out [[buffer(5)]],
    device bfloat* v_out [[buffer(6)]],
    constant VisionQkvSplitParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x;
    uint patch = tgid.y;
    uint num_patches = p.patch_w * p.patch_h;
    if (h >= p.heads || patch >= num_patches || sg_id >= 3u) {
        return;
    }

    uint hd = p.head_dim;
    uint total_heads = p.heads * 3u;
    uint h_slot = sg_id * p.heads + h;
    size_t in_base = (size_t(patch) * size_t(total_heads) + size_t(h_slot)) * size_t(hd);
    // Head-major layout `[H, N, hd]` so every attention head is 100% contiguous for NAX / FlashAttn!
    size_t out_base = (size_t(h) * size_t(num_patches) + size_t(patch)) * size_t(hd);

    float lo = (sg_id == 0u) ? p.q_lo : ((sg_id == 1u) ? p.k_lo : p.v_lo);
    float hi = (sg_id == 0u) ? p.q_hi : ((sg_id == 1u) ? p.k_hi : p.v_hi);

    // Load clamped values into registers (up to 128 dims = 4 floats/lane)
    float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        uint c = lane + j * 32u;
        if (c < hd) {
            float v = float(bfloat(clamp(float(qkv[in_base + c]), lo, hi)));
            vals[j] = v;
            sq = fma(v, v, sq);
        }
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(hd) + p.eps);

    if (sg_id == 2u) {
        // V head: parameter-free v_norm only
        for (uint j = 0u; j < 4u; ++j) {
            uint c = lane + j * 32u;
            if (c < hd) {
                v_out[out_base + c] = bfloat(vals[j] * inv_rms);
            }
        }
        return;
    }

    // Q or K head: weighted norm + 2D Axial RoPE via tiny per-sg threadgroup scratch
    threadgroup float buf[3][128];
    const device bfloat* nw = (sg_id == 0u) ? q_norm_w : k_norm_w;
    for (uint j = 0u; j < 4u; ++j) {
        uint c = lane + j * 32u;
        if (c < hd) {
            buf[sg_id][c] = float(bfloat(vals[j] * inv_rms * float(nw[c])));
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint spatial_dim = hd >> 1;
    uint quarter = spatial_dim >> 1;
    uint px = patch % p.patch_w;
    uint py = patch / p.patch_w;
    device bfloat* dst = (sg_id == 0u) ? q_out : k_out;
    if (lane < quarter) {
        float freq = inv_freq[lane];
        float ax = float(px) * freq;
        float ay = float(py) * freq;
        float cx = cos(ax), sx = sin(ax);
        float cy = cos(ay), sy = sin(ay);

        float x0 = buf[sg_id][lane];
        float x1 = buf[sg_id][quarter + lane];
        dst[out_base + lane] = bfloat(x0 * cx - x1 * sx);
        dst[out_base + quarter + lane] = bfloat(x1 * cx + x0 * sx);

        float y0 = buf[sg_id][spatial_dim + lane];
        float y1 = buf[sg_id][spatial_dim + quarter + lane];
        dst[out_base + spatial_dim + lane] = bfloat(y0 * cy - y1 * sy);
        dst[out_base + spatial_dim + quarter + lane] = bfloat(y1 * cy + y0 * sy);
    }
}

// Fused Vision Split-GeGLU with gate/up output clamps + down_proj input clamp!
// Grid (threads): (inter, M, 1)
kernel void vision_geglu_clamped_split_bf16(
    const device bfloat* gate_up [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant VisionGegluSplitParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.m) {
        return;
    }
    size_t row2 = size_t(m) * size_t(p.inter) * 2u;
    float g = float(bfloat(clamp(float(gate_up[row2 + size_t(i)]), p.gate_lo, p.gate_hi)));
    float u = float(bfloat(clamp(float(gate_up[row2 + size_t(p.inter) + size_t(i)]), p.up_lo, p.up_hi)));
    float act = float(bfloat(gelu_pytorch_tanh(g) * u));
    out[size_t(m) * size_t(p.inter) + size_t(i)] = bfloat(clamp(act, p.out_lo, p.out_hi));
}

kernel void vision_rope_2d_bf16(
    device bfloat* x [[buffer(0)]],
    const device float* inv_freq [[buffer(1)]],
    constant VisionRope2dParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint spatial_dim = p.head_dim >> 1;
    uint quarter = spatial_dim >> 1;
    uint j = gid.x;
    uint h = gid.y;
    uint patch = gid.z;
    uint num_patches = p.patch_w * p.patch_h;
    if (j >= quarter || h >= p.heads || patch >= num_patches) {
        return;
    }
    uint px = patch % p.patch_w;
    uint py = patch / p.patch_w;
    float freq = inv_freq[j];
    float ax = float(px) * freq;
    float ay = float(py) * freq;
    float cx = cos(ax), sx = sin(ax);
    float cy = cos(ay), sy = sin(ay);

    size_t base = (size_t(patch) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    float x0 = float(x[base + j]);
    float x1 = float(x[base + quarter + j]);
    x[base + j] = bfloat(x0 * cx - x1 * sx);
    x[base + quarter + j] = bfloat(x1 * cx + x0 * sx);

    float y0 = float(x[base + spatial_dim + j]);
    float y1 = float(x[base + spatial_dim + quarter + j]);
    x[base + spatial_dim + j] = bfloat(y0 * cy - y1 * sy);
    x[base + spatial_dim + quarter + j] = bfloat(y1 * cy + y0 * sy);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Metal 4 NAX Direct-Device FlashAttention-2 Bidirectional ViT SDPA (`head_dim == 64`):
// Reads head-major contiguous `Q, K, V [H, N, 64]` DIRECTLY from device memory into NAX units
// (`BQ = 32, BK = 64, D = 64`) — ZERO `sQ/sK/sV` threadgroup staging, 2x fewer tiles, 3x fewer
// barriers, and writes `[N, H, 64]` directly to `out`!
// Threadgroup: (128, 1, 1) (4 simdgroups), Grid (threadgroups): (1, ceil(seq_len / 32), n_heads)
kernel void vision_bidir_sdpa_d64_nax_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 64u;
    constexpr uint D = 64u;
    uint h = tgid.z;
    uint q0 = tgid.y * BQ;
    if (h >= p.n_heads || q0 >= p.seq_len) {
        return;
    }

    uint tid = sg_id * 32u + lane;
    size_t head_stride = size_t(p.seq_len) * size_t(D);
    device bfloat* q_head = const_cast<device bfloat*>(q) + size_t(h) * head_stride;
    device bfloat* k_head = const_cast<device bfloat*>(k) + size_t(h) * head_stride;
    device bfloat* v_head = const_cast<device bfloat*>(v) + size_t(h) * head_stride;

    // 4 + 8 + 0.125 = 12.125 KiB SMEM (register-resident cO_acc, ZERO sQ/sK/sV/sO!)
    threadgroup bfloat sP[BQ * BK];
    threadgroup float sTmp[BQ * BK];
    threadgroup float sAlpha[BQ];

    float m_row[8];
    float l_row[8];
    for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -1e30f;
        l_row[r] = 0.0f;
    }

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(D),
        false, true, true,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(D), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto cO_acc = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO_acc.get_capacity(); ++i) {
        if (cO_acc.is_valid_element(i)) {
            cO_acc[i] = 0.0f;
        }
    }

    int q_rem = int(min(BQ, p.seq_len - q0));
    auto tQ = DevBf16Tensor(
        q_head + size_t(q0) * size_t(D),
        dextents<int, 2>(int(D), q_rem),
        array<int, 2>{1, int(D)}
    );
    auto tS = TgF32Tensor(
        sTmp,
        dextents<int, 2>(int(BK), int(BQ)),
        array<int, 2>{1, int(BK)}
    );
    auto tP = TgBf16Tensor(
        sP,
        dextents<int, 2>(int(BK), int(BQ)),
        array<int, 2>{1, int(BK)}
    );

    for (uint k0 = 0u; k0 < p.seq_len; k0 += BK) {
        int k_rem = int(min(BK, p.seq_len - k0));
        auto tK = DevBf16Tensor(
            k_head + size_t(k0) * size_t(D),
            dextents<int, 2>(int(D), k_rem),
            array<int, 2>{1, int(D)}
        );
        auto tV = DevBf16Tensor(
            v_head + size_t(k0) * size_t(D),
            dextents<int, 2>(int(D), k_rem),
            array<int, 2>{1, int(D)}
        );

        // 1. Direct-device NAX matmul: S[32, 64] = Q[32, 64] @ K[64, 64]^T
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        mm_qk.run(tQ, tK, cS);
        cS.store(tS);
        // Barrier A: finishes cS.store(tS) AND previous iteration's mm_pv reads of sP/sAlpha
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online row-wise softmax over 64 columns (2 cols/lane: `lane` and `lane + 32`)
        bool v0 = (k0 + lane) < p.seq_len;
        bool v1 = (k0 + 32u + lane) < p.seq_len;
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            float sc0 = v0 ? (sTmp[row * BK + lane] * p.scale) : -1e30f;
            float sc1 = v1 ? (sTmp[row * BK + 32u + lane] * p.scale) : -1e30f;
            float tile_max = simd_max(max(sc0, sc1));
            float m_new = (k0 == 0u) ? tile_max : max(m_row[r], tile_max);
            float alpha = (k0 == 0u) ? 0.0f : exp(m_row[r] - m_new);
            float pv0 = v0 ? exp(sc0 - m_new) : 0.0f;
            float pv1 = v1 ? exp(sc1 - m_new) : 0.0f;
            float tile_sum = simd_sum(pv0 + pv1);
            l_row[r] = fma(l_row[r], alpha, tile_sum);
            m_row[r] = m_new;
            sP[row * BK + lane] = bfloat(pv0);
            sP[row * BK + 32u + lane] = bfloat(pv1);
            if (lane == 0u) {
                sAlpha[row] = alpha;
            }
        }
        // Barrier B: finishes sTmp reads AND sP/sAlpha writes
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale register-resident cO_acc in place and accumulate cO_acc += P @ V
        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cO_acc.get_capacity(); ++i) {
                if (cO_acc.is_valid_element(i)) {
                    auto coord = cO_acc.get_multidimensional_index(i);
                    cO_acc[i] *= sAlpha[uint(coord[1])];
                }
            }
        }
        mm_pv.run(tP, tV, cO_acc);
    }

    // Need one barrier before writing inv_l into sAlpha so all simdgroups finish reading sAlpha above
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 8u; ++r) {
        if (lane == 0u) {
            sAlpha[sg_id * 8u + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Direct register-to-device scatter write of [N, H, 64]
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO_acc.get_capacity(); ++i) {
        if (cO_acc.is_valid_element(i)) {
            auto coord = cO_acc.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            uint gq = q0 + row;
            if (gq < p.seq_len && col < D) {
                float ov = cO_acc[i] * sAlpha[row];
                size_t o_off = (size_t(gq) * size_t(p.n_heads) + size_t(h)) * D + size_t(col);
                out[o_off] = bfloat(ov);
            }
        }
    }
    (void)tid;
}
#endif

// Portable Metal 3 Tiled Bidirectional ViT SDPA (`head_dim == 64`, head-major Q/K/V `[H, N, 64]`)
kernel void vision_bidir_sdpa_d64_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BK = 32u;
    constexpr uint Q_PER_SG = 4u;
    uint h = tgid.z;
    if (h >= p.n_heads) {
        return;
    }

    size_t head_stride = size_t(p.seq_len) * 64u;
    const device bfloat* q_head = q + size_t(h) * head_stride;
    const device bfloat* k_head = k + size_t(h) * head_stride;
    const device bfloat* v_head = v + size_t(h) * head_stride;

    uint q_base = tgid.y * 32u + sg_id * Q_PER_SG;
    float2 q_reg[Q_PER_SG];
    float2 acc[Q_PER_SG];
    float m_max[Q_PER_SG];
    float l_sum[Q_PER_SG];
    bool valid[Q_PER_SG];

    for (uint r = 0u; r < Q_PER_SG; ++r) {
        uint qi = q_base + r;
        valid[r] = (qi < p.seq_len);
        acc[r] = float2(0.0f);
        m_max[r] = -1e30f;
        l_sum[r] = 0.0f;
        if (valid[r]) {
            size_t q_off = size_t(qi) * 64u;
            q_reg[r] = float2(float(q_head[q_off + lane]), float(q_head[q_off + 32u + lane]));
        } else {
            q_reg[r] = float2(0.0f);
        }
    }

    threadgroup bfloat sK[BK * 64u];
    threadgroup bfloat sV[BK * 64u];
    uint tid = sg_id * 32u + lane;
    bool has_any = false;

    for (uint k0 = 0u; k0 < p.seq_len; k0 += BK) {
        uint tile_len = min(BK, p.seq_len - k0);
        for (uint idx = tid; idx < BK * 16u; idx += 256u) {
            uint row = idx >> 4;
            uint col4 = (idx & 15u) << 2;
            if (row < tile_len) {
                size_t kv_off = size_t(k0 + row) * 64u + size_t(col4);
                *reinterpret_cast<threadgroup bfloat4*>(sK + row * 64u + col4) =
                    *reinterpret_cast<const device bfloat4*>(k_head + kv_off);
                *reinterpret_cast<threadgroup bfloat4*>(sV + row * 64u + col4) =
                    *reinterpret_cast<const device bfloat4*>(v_head + kv_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = 0u; ki < tile_len; ++ki) {
            uint row_off = ki * 64u;
            float2 kv = float2(float(sK[row_off + lane]), float(sK[row_off + 32u + lane]));
            float2 vv = float2(float(sV[row_off + lane]), float(sV[row_off + 32u + lane]));
            for (uint r = 0u; r < Q_PER_SG; ++r) {
                float dot_val = fma(q_reg[r].x, kv.x, q_reg[r].y * kv.y);
                float score = simd_sum(dot_val) * p.scale;
                float m_new = has_any ? max(m_max[r], score) : score;
                float alpha = has_any ? exp(m_max[r] - m_new) : 0.0f;
                float w = exp(score - m_new);
                l_sum[r] = fma(l_sum[r], alpha, w);
                m_max[r] = m_new;
                acc[r] = fma(acc[r], alpha, w * vv);
            }
            has_any = true;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < Q_PER_SG; ++r) {
        if (valid[r]) {
            float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
            size_t o_off = (size_t(q_base + r) * size_t(p.n_heads) + size_t(h)) * 64u;
            out[o_off + lane] = bfloat(acc[r].x * inv_l);
            out[o_off + 32u + lane] = bfloat(acc[r].y * inv_l);
        }
    }
}

kernel void vision_bidir_sdpa_general_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BK = 32u;
    uint h = tgid.z;
    if (h >= p.n_heads) {
        return;
    }
    uint q_idx = tgid.y * 8u + sg_id;
    bool active = (q_idx < p.seq_len);
    uint hd = p.head_dim;
    size_t head_stride = size_t(p.seq_len) * size_t(hd);
    const device bfloat* q_head = q + size_t(h) * head_stride;
    const device bfloat* k_head = k + size_t(h) * head_stride;
    const device bfloat* v_head = v + size_t(h) * head_stride;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        size_t q_off = size_t(q_idx) * size_t(hd);
        for (uint j = 0u; j < 4u; ++j) {
            uint c = lane + j * 32u;
            if (c < hd) {
                q_reg[j] = float(q_head[q_off + c]);
            }
        }
    }

    threadgroup bfloat sK[BK * 128u];
    threadgroup bfloat sV[BK * 128u];
    uint tid = sg_id * 32u + lane;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    bool has_any = false;

    for (uint k0 = 0u; k0 < p.seq_len; k0 += BK) {
        uint tile_len = min(BK, p.seq_len - k0);
        for (uint idx = tid; idx < tile_len * hd; idx += 256u) {
            uint row = idx / hd;
            uint col = idx % hd;
            size_t kv_off = size_t(k0 + row) * size_t(hd) + size_t(col);
            sK[row * hd + col] = k_head[kv_off];
            sV[row * hd + col] = v_head[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint ki = 0u; ki < tile_len; ++ki) {
                uint row_off = ki * hd;
                float dot_val = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uint c = lane + j * 32u;
                    if (c < hd) {
                        dot_val = fma(q_reg[j], float(sK[row_off + c]), dot_val);
                    }
                }
                float score = simd_sum(dot_val) * p.scale;
                float m_new = has_any ? max(m_max, score) : score;
                float alpha = has_any ? exp(m_max - m_new) : 0.0f;
                float w = exp(score - m_new);
                l_sum = fma(l_sum, alpha, w);
                m_max = m_new;
                has_any = true;
                for (uint j = 0u; j < 4u; ++j) {
                    uint c = lane + j * 32u;
                    if (c < hd) {
                        acc[j] = fma(acc[j], alpha, w * float(sV[row_off + c]));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        size_t o_off = (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(hd);
        for (uint j = 0u; j < 4u; ++j) {
            uint c = lane + j * 32u;
            if (c < hd) {
                out[o_off + c] = bfloat(acc[j] * inv_l);
            }
        }
    }
}

kernel void vision_pool_scale_bf16(
    const device bfloat* hidden [[buffer(0)]],
    const device float* std_bias [[buffer(1)]],
    const device float* std_scale [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionPoolParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint soft_idx = gid.y;
    uint soft_w = p.patch_w / p.kernel_sz;
    uint soft_h = p.patch_h / p.kernel_sz;
    uint num_soft = soft_w * soft_h;
    if (d >= p.hidden_size || soft_idx >= num_soft) {
        return;
    }
    uint sx = soft_idx % soft_w;
    uint sy = soft_idx / soft_w;
    uint py0 = sy * p.kernel_sz;
    uint px0 = sx * p.kernel_sz;

    float sum = 0.0f;
    for (uint dy = 0u; dy < p.kernel_sz; ++dy) {
        for (uint dx = 0u; dx < p.kernel_sz; ++dx) {
            uint patch = (py0 + dy) * p.patch_w + (px0 + dx);
            sum += float(hidden[size_t(patch) * size_t(p.hidden_size) + size_t(d)]);
        }
    }
    float k2 = float(p.kernel_sz * p.kernel_sz);
    float pooled = float(bfloat(sum / k2)) * p.root_hidden;
    if (p.standardize != 0u) {
        pooled = (pooled - std_bias[d]) * std_scale[d];
    }
    out[size_t(soft_idx) * size_t(p.hidden_size) + size_t(d)] = bfloat(pooled);
}

// ---------------------------------------------------------------------------
// 13. Training Backward Helpers (Static LoRA Engine, `clade:DES-466` Phase 2)
// ---------------------------------------------------------------------------

struct ColSliceParams {
    uint rows;
    uint full_cols;
    uint sub_cols;
    uint col_offset;
    float alpha;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ScatterSingleRowParams {
    uint s;
    uint d;
    uint target_row;
    uint _pad;
};

kernel void add_cols_bf16(
    device bfloat* dst [[buffer(0)]],
    const device bfloat* src [[buffer(1)]],
    constant ColSliceParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.sub_cols || r >= p.rows) {
        return;
    }
    size_t dst_idx = size_t(r) * size_t(p.full_cols) + size_t(p.col_offset + c);
    size_t src_idx = size_t(r) * size_t(p.sub_cols) + size_t(c);
    dst[dst_idx] = bfloat(fma(p.alpha, float(src[src_idx]), float(dst[dst_idx])));
}

kernel void extract_cols_bf16(
    const device bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant ColSliceParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.sub_cols || r >= p.rows) {
        return;
    }
    size_t src_idx = size_t(r) * size_t(p.full_cols) + size_t(p.col_offset + c);
    size_t dst_idx = size_t(r) * size_t(p.sub_cols) + size_t(c);
    dst[dst_idx] = src[src_idx];
}

kernel void qkv_norm_rope_split_bwd_bf16(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]],
    const device uint* pos_ids [[buffer(3)]],
    const device float* cos_tbl [[buffer(4)]],
    const device float* sin_tbl [[buffer(5)]],
    const device bfloat* dq_rope [[buffer(6)]],
    const device float* dk_rope_f32 [[buffer(7)]],
    const device float* dv_norm_f32 [[buffer(8)]],
    device bfloat* d_qkv [[buffer(9)]],
    constant QkvNormRopeSplitParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint h_slot = tgid.x;
    uint s = tgid.y;
    uint total_heads = p.n_heads + ((p.k_eq_v != 0u) ? p.kv_heads : (2u * p.kv_heads));
    if (h_slot >= total_heads || s >= p.s) {
        return;
    }

    uint hd = p.head_dim;
    uint half_d = hd >> 1;
    size_t in_base = (size_t(s) * size_t(total_heads) + size_t(h_slot)) * size_t(hd);

    threadgroup float vec[512];
    threadgroup float dy_buf[512];
    threadgroup float sg_a[8];
    threadgroup float sg_b[8];
    threadgroup float inv_rms_s;
    threadgroup float coeff_a_s;
    threadgroup float coeff_b_s;

    uint lane = tid & 31u;
    uint sg = tid >> 5;

    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = float(qkv[in_base + i]);
        vec[i] = v;
        sq = fma(v, v, sq);
    }
    float s_sq = simd_sum(sq);
    if (lane == 0u) {
        sg_a[sg] = s_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_a[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms_s = rsqrt(tot / float(hd) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ir = inv_rms_s;

    if (h_slot < p.n_heads) {
        uint pos = pos_ids[s];
        size_t q_base = (size_t(s) * size_t(p.n_heads) + size_t(h_slot)) * size_t(hd);
        for (uint i = tid; i < half_d; i += 256u) {
            float d0 = float(dq_rope[q_base + i]);
            float d1 = float(dq_rope[q_base + half_d + i]);
            float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            dy_buf[i] = fma(d0, c, d1 * sn);
            dy_buf[half_d + i] = fma(d1, c, -d0 * sn);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_q = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_q = fma(dy_buf[i] * float(q_norm_w[i]), vec[i], dot_q);
        }
        float s_dot = simd_sum(dot_q);
        if (lane == 0u) {
            sg_a[sg] = s_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sg_a[lane] : 0.0f);
            if (lane == 0u) {
                coeff_a_s = (tot / float(hd)) * ir * ir;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ca = coeff_a_s;
        for (uint i = tid; i < hd; i += 256u) {
            float out = ir * (dy_buf[i] * float(q_norm_w[i]) - ca * vec[i]);
            d_qkv[in_base + i] = bfloat(out);
        }
    } else if (h_slot < p.n_heads + p.kv_heads) {
        uint kvh = h_slot - p.n_heads;
        uint pos = pos_ids[s];
        size_t kv_base = (size_t(s) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        for (uint i = tid; i < half_d; i += 256u) {
            float d0 = dk_rope_f32[kv_base + i];
            float d1 = dk_rope_f32[kv_base + half_d + i];
            float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            dy_buf[i] = fma(d0, c, d1 * sn);
            dy_buf[half_d + i] = fma(d1, c, -d0 * sn);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_k = 0.0f;
        float dot_v = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_k = fma(dy_buf[i] * float(k_norm_w[i]), vec[i], dot_k);
            if (p.k_eq_v != 0u) {
                dot_v = fma(dv_norm_f32[kv_base + i], vec[i], dot_v);
            }
        }
        float sk = simd_sum(dot_k);
        float sv = simd_sum(dot_v);
        if (lane == 0u) {
            sg_a[sg] = sk;
            sg_b[sg] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tk = simd_sum((lane < 8u) ? sg_a[lane] : 0.0f);
            float tv = simd_sum((lane < 8u) ? sg_b[lane] : 0.0f);
            if (lane == 0u) {
                coeff_a_s = (tk / float(hd)) * ir * ir;
                coeff_b_s = (tv / float(hd)) * ir * ir;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ck = coeff_a_s;
        float cv = coeff_b_s;
        for (uint i = tid; i < hd; i += 256u) {
            float out = ir * (dy_buf[i] * float(k_norm_w[i]) - ck * vec[i]);
            if (p.k_eq_v != 0u) {
                out += ir * (dv_norm_f32[kv_base + i] - cv * vec[i]);
            }
            d_qkv[in_base + i] = bfloat(out);
        }
    } else {
        uint kvh = h_slot - p.n_heads - p.kv_heads;
        size_t kv_base = (size_t(s) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        float dot_v = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_v = fma(dv_norm_f32[kv_base + i], vec[i], dot_v);
        }
        float sv = simd_sum(dot_v);
        if (lane == 0u) {
            sg_a[sg] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tv = simd_sum((lane < 8u) ? sg_a[lane] : 0.0f);
            if (lane == 0u) {
                coeff_a_s = (tv / float(hd)) * ir * ir;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float cv = coeff_a_s;
        for (uint i = tid; i < hd; i += 256u) {
            float out = ir * (dv_norm_f32[kv_base + i] - cv * vec[i]);
            d_qkv[in_base + i] = bfloat(out);
        }
    }
}

kernel void ple_gate_bwd_bf16(
    const device bfloat* pg_raw [[buffer(0)]],
    const device bfloat* ple_in [[buffer(1)]],
    const device bfloat* d_pg_act [[buffer(2)]],
    device bfloat* d_pg_raw [[buffer(3)]],
    constant ElemParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    float g = float(pg_raw[gid]);
    float u = float(ple_in[gid]);
    float dy = float(d_pg_act[gid]);

    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K = 0.044715f;
    float g2 = g * g;
    float inner_raw = fma(K, g2 * g, g) * SQRT_2_OVER_PI;
    float inner = clamp(inner_raw, -15.0f, 15.0f);
    float t = tanh(inner);
    float sech2 = (inner_raw > -15.0f && inner_raw < 15.0f) ? (1.0f - t * t) : 0.0f;
    float d_inner = SQRT_2_OVER_PI * fma(3.0f * K, g2, 1.0f);
    float gelu_grad = 0.5f * (1.0f + t) + 0.5f * g * sech2 * d_inner;

    d_pg_raw[gid] = bfloat(dy * u * gelu_grad);
}

kernel void zero_u32(
    device uint* buf [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    buf[gid] = 0u;
}

kernel void scatter_single_row_zero_bf16(
    const device bfloat* src_row [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant ScatterSingleRowParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.d || row >= p.s) {
        return;
    }
    dst[size_t(row) * size_t(p.d) + size_t(col)] =
        (row == p.target_row) ? src_row[col] : bfloat(0.0f);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// ---------------------------------------------------------------------------
// 14. Metal 4 NAX FlashAttention-2 `prefix_bidir` SDPA (`head_dim in {128, 256, 512}`)
//     Grid (threadgroups): (ceil(head_dim / 256), ceil(q_len / 32), n_heads),
//     Threadgroup: (128, 1, 1) (4 simdgroups).
//     Uses direct-device `matmul2d` tensor ops (`BQ=32, BK=64, BD=64`) with zero-copy GQA
//     striding and 256-col output slicing (<= 64 floats/thread -> zero register spills).
// ---------------------------------------------------------------------------
kernel void prefix_bidir_sdpa_nax_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant PrefixBidirSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 64u;
    constexpr uint BD = 64u;

    uint d_chunk_base = tgid.x * 256u;
    uint q0 = tgid.y * BQ;
    uint h = tgid.z;
    if (d_chunk_base >= p.head_dim || q0 >= p.q_len || h >= p.n_heads) {
        return;
    }

    uint hd = p.head_dim;
    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    size_t q_stride = size_t(p.n_heads) * size_t(hd);
    size_t kv_stride = size_t(p.kv_heads) * size_t(hd);
    uint d_out_chunks = min(4u, (hd - d_chunk_base) / BD);

    int q_rem = int(min(BQ, p.q_len - q0));
    // Early-stop k_limit when the entire BQ tile lies inside the prefix `< split`.
    uint k_limit = (p.split > 0u && (q0 + BQ) <= p.split) ? min(p.split, p.kv_len) : p.kv_len;

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(BD),
        false, // Q: [BQ, 64]
        true,  // K^T: K is [BK, 64]
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(BD), int(BK),
        false, // P: [BQ, BK]
        false, // V: [BK, 64]
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    threadgroup float sTmp[BQ * BK];
    threadgroup bfloat sP[BQ * BK];
    threadgroup float sAlpha[BQ];

    auto tS = TgF32Tensor(sTmp, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tP = TgBf16Tensor(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    auto cO0 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO1 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO2 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO3 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            cO0[i] = 0.0f;
            cO1[i] = 0.0f;
            cO2[i] = 0.0f;
            cO3[i] = 0.0f;
        }
    }

    float m_row[8];
    float l_row[8];
    for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -1e30f;
        l_row[r] = 0.0f;
    }

    device bfloat* q_base = const_cast<device bfloat*>(q) + size_t(q0) * q_stride + size_t(h) * size_t(hd);
    device bfloat* k_head = const_cast<device bfloat*>(k) + size_t(kvh) * size_t(hd);
    device bfloat* v_head = const_cast<device bfloat*>(v) + size_t(kvh) * size_t(hd);

    for (uint k0 = 0u; k0 < k_limit; k0 += BK) {
        int k_rem = int(min(BK, k_limit - k0));
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }

        device bfloat* k_tile = k_head + size_t(k0) * kv_stride;
        for (uint d0 = 0u; d0 < hd; d0 += BD) {
            auto tQ = DevBf16Tensor(q_base + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
            auto tK = DevBf16Tensor(k_tile + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_qk.run(tQ, tK, cS);
        }
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 64 keys (2 cols/lane) with exact `prefix_bidir` mask
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            uint gq = q0 + row;
            uint row_k_end = (p.split > 0u && gq < p.split) ? min(p.split, p.kv_len) : p.kv_len;
            bool v0 = (gq < p.q_len) && ((k0 + lane) < row_k_end);
            bool v1 = (gq < p.q_len) && ((k0 + 32u + lane) < row_k_end);
            float sc0 = v0 ? (sTmp[row * BK + lane] * p.scale) : -1e30f;
            float sc1 = v1 ? (sTmp[row * BK + 32u + lane] * p.scale) : -1e30f;
            float tile_max = simd_max(max(sc0, sc1));
            float m_new = (k0 == 0u) ? tile_max : max(m_row[r], tile_max);
            float alpha = (k0 == 0u) ? 0.0f : ((m_row[r] > -1e29f) ? exp(m_row[r] - m_new) : 0.0f);
            float pv0 = v0 ? exp(sc0 - m_new) : 0.0f;
            float pv1 = v1 ? exp(sc1 - m_new) : 0.0f;
            float tile_sum = simd_sum(pv0 + pv1);
            l_row[r] = fma(l_row[r], alpha, tile_sum);
            m_row[r] = m_new;
            sP[row * BK + lane] = bfloat(pv0);
            sP[row * BK + 32u + lane] = bfloat(pv1);
            if (lane == 0u) {
                sAlpha[row] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    uint row = uint(cO0.get_multidimensional_index(i)[1]);
                    float a = sAlpha[row];
                    cO0[i] *= a;
                    if (d_out_chunks > 1u) cO1[i] *= a;
                    if (d_out_chunks > 2u) cO2[i] *= a;
                    if (d_out_chunks > 3u) cO3[i] *= a;
                }
            }
        }

        device bfloat* v_tile = v_head + size_t(k0) * kv_stride + d_chunk_base;
        {
            auto tV0 = DevBf16Tensor(v_tile, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_pv.run(tP, tV0, cO0);
        }
        if (d_out_chunks > 1u) {
            auto tV1 = DevBf16Tensor(v_tile + BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_pv.run(tP, tV1, cO1);
        }
        if (d_out_chunks > 2u) {
            auto tV2 = DevBf16Tensor(v_tile + 2u * BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_pv.run(tP, tV2, cO2);
        }
        if (d_out_chunks > 3u) {
            auto tV3 = DevBf16Tensor(v_tile + 3u * BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_pv.run(tP, tV3, cO3);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 8u; ++r) {
        if (lane == 0u) {
            sAlpha[sg_id * 8u + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* o_base = out + size_t(q0) * q_stride + size_t(h) * size_t(hd) + d_chunk_base;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto coord = cO0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (q0 + row < p.q_len) {
                float inv_l = sAlpha[row];
                size_t roff = size_t(row) * q_stride + size_t(col);
                o_base[roff] = bfloat(cO0[i] * inv_l);
                if (d_out_chunks > 1u) o_base[roff + BD] = bfloat(cO1[i] * inv_l);
                if (d_out_chunks > 2u) o_base[roff + 2u * BD] = bfloat(cO2[i] * inv_l);
                if (d_out_chunks > 3u) o_base[roff + 3u * BD] = bfloat(cO3[i] * inv_l);
            }
        }
    }
}
#endif

// ===========================================================================
// Causal Ring-KV Backbone & GPU Histogram Sampling Kernels (`clade:DES-479`)
// ===========================================================================

struct RmsNormResidualAddRmsNormParams {
    uint s;
    uint d;
    float eps;
    float scalar;
};

struct RmsNormResidualAddScaledParams {
    uint s;
    uint d;
    float eps;
    float scalar;
};

struct QNormRopeParams {
    uint s;
    uint n_heads;
    uint head_dim;
    uint start_pos;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct QkvWriteKvParams {
    uint s;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint k_eq_v;
    uint start_pos;
    uint ring_capacity;
    float eps;
};

struct CausalRingSdpaParams {
    uint q_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint query_start_pos;
    uint sliding_window;
    uint ring_capacity;
    float scale;
};

struct CausalRingSdpaSplitParams {
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint q_pos;
    uint sliding_window;
    uint ring_capacity;
    uint num_splits;
    float scale;
};

struct GemmaSampleParams {
    uint vocab;
    uint top_k;
    float softcap;
    float inv_temp;
    float top_p;
    float draw;
    uint _pad0;
    uint _pad1;
};

/// Fused post-subblock RMSNorm(delta, post_w) + residual add + pre-next-subblock RMSNorm.
kernel void rmsnorm_residual_add_rmsnorm_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* post_w [[buffer(2)]],
    const device bfloat* pre_w [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant RmsNormResidualAddRmsNormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) return;
    size_t base = size_t(s) * size_t(p.d);

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;

    float sq_delta = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(delta[base + i]);
        sq_delta = fma(v, v, sq_delta);
    }
    float ssum_d = simd_sum(sq_delta);
    if (lane == 0u) sg_sums[sg] = ssum_d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_delta;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) inv_delta = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float id = inv_delta;
    float sq_h = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        bfloat nd = bfloat(float(delta[base + i]) * id * float(post_w[i]));
        bfloat hn = bfloat((float(hidden[base + i]) + float(nd)) * p.scalar);
        hidden[base + i] = hn;
        float hf = float(hn);
        sq_h = fma(hf, hf, sq_h);
    }
    float ssum_h = simd_sum(sq_h);
    if (lane == 0u) sg_sums[sg] = ssum_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_h;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) inv_h = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ih = inv_h;
    for (uint i = tid; i < p.d; i += 256u) {
        out[base + i] = bfloat(float(hidden[base + i]) * ih * float(pre_w[i]));
    }
}

/// Fused post-subblock RMSNorm(delta, post_w) + residual add + layer scalar.
kernel void rmsnorm_residual_add_scaled_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* post_w [[buffer(2)]],
    constant RmsNormResidualAddScaledParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) return;
    size_t base = size_t(s) * size_t(p.d);

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;

    float sq_delta = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(delta[base + i]);
        sq_delta = fma(v, v, sq_delta);
    }
    float ssum_d = simd_sum(sq_delta);
    if (lane == 0u) sg_sums[sg] = ssum_d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_delta;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) inv_delta = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float id = inv_delta;
    for (uint i = tid; i < p.d; i += 256u) {
        bfloat nd = bfloat(float(delta[base + i]) * id * float(post_w[i]));
        hidden[base + i] = bfloat((float(hidden[base + i]) + float(nd)) * p.scalar);
    }
}

/// Fused per-head Q-norm + RoPE for KV-shared layers (`pos = start_pos + s`).
kernel void q_norm_rope_bf16(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    const device float* cos_tbl [[buffer(2)]],
    const device float* sin_tbl [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]],
    constant QNormRopeParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x;
    uint s = tgid.y;
    if (h >= p.n_heads || s >= p.s) return;

    uint hd = p.head_dim;
    uint half_d = hd >> 1;
    size_t base = (size_t(s) * size_t(p.n_heads) + size_t(h)) * size_t(hd);

    threadgroup float vec[512];
    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = float(q_in[base + i]);
        vec[i] = v;
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) sg_sums[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) inv_rms = rsqrt(tot / float(hd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    uint pos = p.start_pos + s;
    for (uint i = tid; i < half_d; i += 256u) {
        float x0 = float(bfloat(vec[i] * ir * float(q_norm_w[i])));
        float x1 = float(bfloat(vec[half_d + i] * ir * float(q_norm_w[half_d + i])));
        float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
        float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
        q_out[base + i] = bfloat(x0 * c - x1 * sn);
        q_out[base + half_d + i] = bfloat(x1 * c + x0 * sn);
    }
}

/// Fused QKV split + per-head RMSNorm + RoPE + direct write into ring/linear KV cache.
kernel void qkv_norm_rope_write_kv_bf16(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]],
    const device float* cos_tbl [[buffer(3)]],
    const device float* sin_tbl [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* k_cache [[buffer(6)]],
    device bfloat* v_cache [[buffer(7)]],
    constant QkvWriteKvParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint h_slot = tgid.x;
    uint s = tgid.y;
    uint total_heads = p.n_heads + ((p.k_eq_v != 0u) ? p.kv_heads : (2u * p.kv_heads));
    if (h_slot >= total_heads || s >= p.s) return;

    uint hd = p.head_dim;
    uint half_d = hd >> 1;
    size_t in_base = (size_t(s) * size_t(total_heads) + size_t(h_slot)) * size_t(hd);

    threadgroup float vec[512];
    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = float(qkv[in_base + i]);
        vec[i] = v;
        sq = fma(v, v, sq);
    }

    threadgroup float sg_sums[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(sq);
    if (lane == 0u) sg_sums[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_rms;
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) inv_rms = rsqrt(tot / float(hd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms;
    uint pos = p.start_pos + s;
    uint phys_row = (p.ring_capacity > 0u) ? (pos % p.ring_capacity) : pos;

    if (h_slot < p.n_heads) {
        size_t out_base = (size_t(s) * size_t(p.n_heads) + size_t(h_slot)) * size_t(hd);
        for (uint i = tid; i < half_d; i += 256u) {
            float x0 = float(bfloat(vec[i] * ir * float(q_norm_w[i])));
            float x1 = float(bfloat(vec[half_d + i] * ir * float(q_norm_w[half_d + i])));
            float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            q_out[out_base + i] = bfloat(x0 * c - x1 * sn);
            q_out[out_base + half_d + i] = bfloat(x1 * c + x0 * sn);
        }
    } else if (h_slot < p.n_heads + p.kv_heads) {
        uint kvh = h_slot - p.n_heads;
        size_t out_base = (size_t(phys_row) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        for (uint i = tid; i < half_d; i += 256u) {
            float r0 = vec[i];
            float r1 = vec[half_d + i];
            float x0 = float(bfloat(r0 * ir * float(k_norm_w[i])));
            float x1 = float(bfloat(r1 * ir * float(k_norm_w[half_d + i])));
            float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
            k_cache[out_base + i] = bfloat(x0 * c - x1 * sn);
            k_cache[out_base + half_d + i] = bfloat(x1 * c + x0 * sn);
            if (p.k_eq_v != 0u) {
                v_cache[out_base + i] = bfloat(r0 * ir);
                v_cache[out_base + half_d + i] = bfloat(r1 * ir);
            }
        }
    } else {
        uint kvh = h_slot - p.n_heads - p.kv_heads;
        size_t out_base = (size_t(phys_row) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        for (uint i = tid; i < hd; i += 256u) {
            v_cache[out_base + i] = bfloat(vec[i] * ir);
        }
    }
}

/// Zero-copy causal ring-buffered SDPA for both chunked prefill and decode.
/// Threadgroup: (32, 4, 1), Grid: (1, ceil(q_len / 4), n_heads).
kernel void causal_ring_sdpa_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant CausalRingSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_idx = tgid.y * 4u + sg_id;
    uint h = tgid.z;
    if (q_idx >= p.q_len || h >= p.n_heads) return;

    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;

    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    float4 q_reg[4];
    float4 acc[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    uint k_end = p.query_start_pos + q_idx + 1u;
    uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window)
        ? (k_end - p.sliding_window)
        : 0u;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint ki = k_start; ki < k_end; ++ki) {
        uint phys = (p.ring_capacity > 0u) ? (ki % p.ring_capacity) : ki;
        size_t kv_off = (size_t(phys) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_cache + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_cache + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = (ki == k_start) ? score : max(m_max, score);
        float alpha = (ki == k_start) ? 0.0f : exp(m_max - m_new);
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = bfloat4(acc[j] * inv_l);
    }
}

/// Pass 1 of 2-pass GQA-grouped Split-KV FlashDecoding (`q_len == 1`) over ring/linear KV cache.
/// Partial layout per `(head, split)`: `[m_max_log2, l_sum, 0, 0, acc[0..head_dim]]` (`head_dim + 4` f32s).
/// Threadgroup: `(32, min(gqa_ratio, 8), 1)`, Grid: `(num_splits, kv_heads, 1)` so all Q heads
/// sharing `kvh` execute in lockstep on the same GPU core and read K/V from DRAM once.
kernel void causal_ring_sdpa_split_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    device float* partials [[buffer(3)]],
    constant CausalRingSdpaSplitParams& p [[buffer(4)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tg_dim [[threads_per_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint lane = tid.x;
    uint split = tgid.x;
    uint kvh = tgid.y;
    if (split >= p.num_splits || kvh >= p.kv_heads) return;

    uint k_end = p.q_pos + 1u;
    uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window)
        ? (k_end - p.sliding_window)
        : 0u;
    uint total = k_end - k_start;
    uint per_split = (total + p.num_splits - 1u) / p.num_splits;
    uint s_begin = k_start + split * per_split;
    uint s_end = min(s_begin + per_split, k_end);

    uint gqa_ratio = p.n_heads / p.kv_heads;
    size_t stride = size_t(p.head_dim + 4u);
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;
    float scale_log2 = p.scale * LOG2E;

    for (uint gh = tid.y; gh < gqa_ratio; gh += tg_dim.y) {
        uint h = kvh * gqa_ratio + gh;
        device float* p_out = partials + (size_t(h) * size_t(p.num_splits) + size_t(split)) * stride;

        if (s_begin >= s_end) {
            if (lane == 0u) {
                p_out[0] = -1e30f;
                p_out[1] = 0.0f;
                p_out[2] = 0.0f;
                p_out[3] = 0.0f;
            }
            continue;
        }

        const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
            q + size_t(h) * size_t(p.head_dim)
        );
        uint phys = (p.ring_capacity > 0u) ? (s_begin % p.ring_capacity) : s_begin;
        float m_max = -1e30f;
        float l_sum = 0.0f;
        device float4* acc_out = reinterpret_cast<device float4*>(p_out + 4u);

        if (v4_per_lane == 2u) {
            // Unrolled register-resident path for head_dim == 256 (all Gemma 4 sliding layers): zero spills!
            float4 q0 = float4(q_ptr[lane]);
            float4 q1 = float4(q_ptr[lane + 32u]);
            float4 a0 = float4(0.0f);
            float4 a1 = float4(0.0f);
            for (uint ki = s_begin; ki < s_end; ++ki) {
                size_t kv_off = (size_t(phys) * size_t(p.kv_heads) + size_t(kvh)) * 256ul;
                const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_cache + kv_off);
                const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_cache + kv_off);
                float4 k0 = float4(k_ptr[lane]);
                float4 k1 = float4(k_ptr[lane + 32u]);
                float dot_val = dot(q0, k0) + dot(q1, k1);
                float score = simd_sum(dot_val) * scale_log2;

                float m_new = (ki == s_begin) ? score : max(m_max, score);
                float alpha = (ki == s_begin) ? 0.0f : fast::exp2(m_max - m_new);
                float w = fast::exp2(score - m_new);
                l_sum = fma(l_sum, alpha, w);
                m_max = m_new;

                a0 = fma(a0, alpha, w * float4(v_ptr[lane]));
                a1 = fma(a1, alpha, w * float4(v_ptr[lane + 32u]));

                phys += 1u;
                if (p.ring_capacity > 0u && phys == p.ring_capacity) phys = 0u;
            }
            acc_out[lane] = a0;
            acc_out[lane + 32u] = a1;
        } else if (v4_per_lane == 4u) {
            // Unrolled register-resident path for head_dim == 512 (all Gemma 4 full layers): zero spills!
            float4 q0 = float4(q_ptr[lane]);
            float4 q1 = float4(q_ptr[lane + 32u]);
            float4 q2 = float4(q_ptr[lane + 64u]);
            float4 q3 = float4(q_ptr[lane + 96u]);
            float4 a0 = float4(0.0f);
            float4 a1 = float4(0.0f);
            float4 a2 = float4(0.0f);
            float4 a3 = float4(0.0f);
            for (uint ki = s_begin; ki < s_end; ++ki) {
                size_t kv_off = (size_t(phys) * size_t(p.kv_heads) + size_t(kvh)) * 512ul;
                const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_cache + kv_off);
                const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_cache + kv_off);
                float dot_val = (dot(q0, float4(k_ptr[lane])) + dot(q1, float4(k_ptr[lane + 32u])))
                              + (dot(q2, float4(k_ptr[lane + 64u])) + dot(q3, float4(k_ptr[lane + 96u])));
                float score = simd_sum(dot_val) * scale_log2;

                float m_new = (ki == s_begin) ? score : max(m_max, score);
                float alpha = (ki == s_begin) ? 0.0f : fast::exp2(m_max - m_new);
                float w = fast::exp2(score - m_new);
                l_sum = fma(l_sum, alpha, w);
                m_max = m_new;

                a0 = fma(a0, alpha, w * float4(v_ptr[lane]));
                a1 = fma(a1, alpha, w * float4(v_ptr[lane + 32u]));
                a2 = fma(a2, alpha, w * float4(v_ptr[lane + 64u]));
                a3 = fma(a3, alpha, w * float4(v_ptr[lane + 96u]));

                phys += 1u;
                if (p.ring_capacity > 0u && phys == p.ring_capacity) phys = 0u;
            }
            acc_out[lane] = a0;
            acc_out[lane + 32u] = a1;
            acc_out[lane + 64u] = a2;
            acc_out[lane + 96u] = a3;
        } else {
            float4 q0 = float4(q_ptr[lane]);
            float4 a0 = float4(0.0f);
            for (uint ki = s_begin; ki < s_end; ++ki) {
                size_t kv_off = (size_t(phys) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
                const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_cache + kv_off);
                const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_cache + kv_off);
                float score = simd_sum(dot(q0, float4(k_ptr[lane]))) * scale_log2;

                float m_new = (ki == s_begin) ? score : max(m_max, score);
                float alpha = (ki == s_begin) ? 0.0f : fast::exp2(m_max - m_new);
                float w = fast::exp2(score - m_new);
                l_sum = fma(l_sum, alpha, w);
                m_max = m_new;

                a0 = fma(a0, alpha, w * float4(v_ptr[lane]));

                phys += 1u;
                if (p.ring_capacity > 0u && phys == p.ring_capacity) phys = 0u;
            }
            acc_out[lane] = a0;
        }

        if (lane == 0u) {
            p_out[0] = m_max;
            p_out[1] = l_sum;
            p_out[2] = 0.0f;
            p_out[3] = 0.0f;
        }
    }
}

/// Pass 2 of 2-pass Split-KV FlashDecoding: merges `num_splits` partials per head (`m_max` in log2).
/// Threadgroup: (32, 1, 1), Grid: (1, n_heads, 1).
kernel void causal_ring_sdpa_split_reduce_bf16(
    const device float* partials [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant CausalRingSdpaSplitParams& p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.y;
    if (h >= p.n_heads) return;

    size_t stride = size_t(p.head_dim + 4u);
    const device float* h_base = partials + size_t(h) * size_t(p.num_splits) * stride;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + size_t(h) * size_t(p.head_dim)
    );

    if (v4_per_lane == 2u) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            const device float* p_in = h_base + size_t(sp) * stride;
            float ls = p_in[1];
            if (ls <= 0.0f) continue;
            float ms = p_in[0];
            float m_new = (l_sum == 0.0f) ? ms : max(m_max, ms);
            float a_prev = (l_sum == 0.0f) ? 0.0f : fast::exp2(m_max - m_new);
            float a_cur = fast::exp2(ms - m_new);
            l_sum = fma(l_sum, a_prev, ls * a_cur);
            m_max = m_new;
            const device float4* src_v = reinterpret_cast<const device float4*>(p_in + 4u);
            a0 = fma(a0, a_prev, src_v[lane] * a_cur);
            a1 = fma(a1, a_prev, src_v[lane + 32u] * a_cur);
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        o_ptr[lane] = bfloat4(a0 * inv_l);
        o_ptr[lane + 32u] = bfloat4(a1 * inv_l);
    } else if (v4_per_lane == 4u) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            const device float* p_in = h_base + size_t(sp) * stride;
            float ls = p_in[1];
            if (ls <= 0.0f) continue;
            float ms = p_in[0];
            float m_new = (l_sum == 0.0f) ? ms : max(m_max, ms);
            float a_prev = (l_sum == 0.0f) ? 0.0f : fast::exp2(m_max - m_new);
            float a_cur = fast::exp2(ms - m_new);
            l_sum = fma(l_sum, a_prev, ls * a_cur);
            m_max = m_new;
            const device float4* src_v = reinterpret_cast<const device float4*>(p_in + 4u);
            a0 = fma(a0, a_prev, src_v[lane] * a_cur);
            a1 = fma(a1, a_prev, src_v[lane + 32u] * a_cur);
            a2 = fma(a2, a_prev, src_v[lane + 64u] * a_cur);
            a3 = fma(a3, a_prev, src_v[lane + 96u] * a_cur);
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        o_ptr[lane] = bfloat4(a0 * inv_l);
        o_ptr[lane + 32u] = bfloat4(a1 * inv_l);
        o_ptr[lane + 64u] = bfloat4(a2 * inv_l);
        o_ptr[lane + 96u] = bfloat4(a3 * inv_l);
    } else {
        float4 a0 = float4(0.0f);
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            const device float* p_in = h_base + size_t(sp) * stride;
            float ls = p_in[1];
            if (ls <= 0.0f) continue;
            float ms = p_in[0];
            float m_new = (l_sum == 0.0f) ? ms : max(m_max, ms);
            float a_prev = (l_sum == 0.0f) ? 0.0f : fast::exp2(m_max - m_new);
            float a_cur = fast::exp2(ms - m_new);
            l_sum = fma(l_sum, a_prev, ls * a_cur);
            m_max = m_new;
            const device float4* src_v = reinterpret_cast<const device float4*>(p_in + 4u);
            a0 = fma(a0, a_prev, src_v[lane] * a_cur);
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        o_ptr[lane] = bfloat4(a0 * inv_l);
    }
}

// ---------------------------------------------------------------------------
// GPU 65,536-Bin BF16 Histogram Top-K / Top-P Nucleus Sampler (`clade:DES-479`)
// ---------------------------------------------------------------------------

inline uint bf16_bits_to_order_key(ushort raw) {
    return ((raw & 0x8000u) != 0u) ? (uint((~raw) & 0xFFFFu)) : (uint(raw | 0x8000u));
}

inline ushort order_key_to_bf16_bits(uint key) {
    return ((key & 0x8000u) != 0u) ? ushort(key & 0x7FFFu) : ushort((~key) & 0xFFFFu);
}

inline float order_key_to_bf16_f32(uint key) {
    return as_type<float>(uint(order_key_to_bf16_bits(key)) << 16);
}

inline float apply_softcap_f32(float v, float cap) {
    if (cap > 0.0f) {
        float x = clamp(v / cap, -15.0f, 15.0f);
        return cap * tanh(x);
    }
    return v;
}

inline uint compute_hist_cutoff_key(uint max_key, float softcap, float inv_temp) {
    if (max_key == 0u) return 0u;
    float max_v = order_key_to_bf16_f32(max_key);
    if (!isfinite(max_v)) return max_key;
    float max_sc = apply_softcap_f32(max_v, softcap);
    float cut_sc = max_sc - 24.0f / max(inv_temp, 1e-6f);
    float cut_raw;
    if (softcap > 0.0f) {
        if (cut_sc <= -softcap * 0.9999f) return 0u;
        cut_raw = softcap * atanh(clamp(cut_sc / softcap, -0.9999f, 0.9999f));
    } else {
        cut_raw = cut_sc;
    }
    if (!isfinite(cut_raw)) return 0u;
    ushort cut_bits = as_type<ushort>(bfloat(cut_raw));
    uint k = bf16_bits_to_order_key(cut_bits);
    return (k > 2u) ? (k - 2u) : 0u;
}

// The histogram skips BF16 NaN bits before every reduction. Negative infinity
// would become a finite candidate under softcapping.
kernel void gemma_mask_logits(
    device ushort* logits [[buffer(0)]],
    const device uint* mask [[buffer(1)]],
    constant GemmaSampleParams& p [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= p.vocab) return;
    float score = apply_softcap_f32(as_type<float>(uint(logits[id]) << 16), p.softcap);
    logits[id] = (mask[id >> 5] & (1u << (id & 31u))) ? as_type<ushort>(bfloat(score)) : 0x7fc0u;
}

/// Zeroes the 65,536-bin `uint` histogram + `hist[65536]` max-key slot.
/// Grid: `(257, 1, 1)`, TG: `(256, 1, 1)`.
kernel void gemma_hist_clear(
    device uint* hist [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid <= 65536u) {
        hist[gid] = 0u;
    }
}

/// Parallel vectorized `ushort4` max-order-key finder writing `global_max_key` to `hist[65536]`.
/// Grid: `(64, 1, 1)`, TG: `(256, 1, 1)`.
kernel void gemma_hist_max(
    const device ushort* logits [[buffer(0)]],
    device atomic_uint* hist [[buffer(1)]],
    constant GemmaSampleParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint local_max = 0u;
    uint v4 = p.vocab & ~3u;
    uint stride = 64u * 256u * 4u;
    uint start = (tgid * 256u + tid) * 4u;
    for (uint i = start; i < v4; i += stride) {
        ushort4 r = *reinterpret_cast<const device ushort4*>(logits + i);
        if (!(((r.x & 0x7F80u) == 0x7F80u) && ((r.x & 0x007Fu) != 0u)))
            local_max = max(local_max, bf16_bits_to_order_key(r.x));
        if (!(((r.y & 0x7F80u) == 0x7F80u) && ((r.y & 0x007Fu) != 0u)))
            local_max = max(local_max, bf16_bits_to_order_key(r.y));
        if (!(((r.z & 0x7F80u) == 0x7F80u) && ((r.z & 0x007Fu) != 0u)))
            local_max = max(local_max, bf16_bits_to_order_key(r.z));
        if (!(((r.w & 0x7F80u) == 0x7F80u) && ((r.w & 0x007Fu) != 0u)))
            local_max = max(local_max, bf16_bits_to_order_key(r.w));
    }
    if (tgid == 0u && v4 + tid < p.vocab) {
        ushort r = logits[v4 + tid];
        if (!(((r & 0x7F80u) == 0x7F80u) && ((r & 0x007Fu) != 0u)))
            local_max = max(local_max, bf16_bits_to_order_key(r));
    }
    threadgroup uint sg_max[8];
    uint sm = simd_max(local_max);
    if (lane == 0u) sg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint gm = simd_max((lane < 8u) ? sg_max[lane] : 0u);
        if (lane == 0u && gm > 0u) {
            atomic_fetch_max_explicit(&hist[65536], gm, memory_order_relaxed);
        }
    }
}

/// Accumulates top-mass finite BF16 logits into the 65,536-bin order-preserving histogram,
/// skipping tail logits > 24 nats below max (`< 4e-11` prob) to eliminate 99.5% of L2 atomics.
/// Grid: `(ceil(ceil(vocab / 4) / 256), 1, 1)`, TG: `(256, 1, 1)`.
kernel void gemma_hist_count(
    const device ushort* logits [[buffer(0)]],
    device atomic_uint* hist [[buffer(1)]],
    constant GemmaSampleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base >= p.vocab) return;
    uint max_key = atomic_load_explicit(&hist[65536], memory_order_relaxed);
    uint cutoff = compute_hist_cutoff_key(max_key, p.softcap, p.inv_temp);
    if (base + 4u <= p.vocab) {
        ushort4 r = *reinterpret_cast<const device ushort4*>(logits + base);
        if (!(((r.x & 0x7F80u) == 0x7F80u) && ((r.x & 0x007Fu) != 0u))) {
            uint k = bf16_bits_to_order_key(r.x);
            if (k >= cutoff) atomic_fetch_add_explicit(&hist[k], 1u, memory_order_relaxed);
        }
        if (!(((r.y & 0x7F80u) == 0x7F80u) && ((r.y & 0x007Fu) != 0u))) {
            uint k = bf16_bits_to_order_key(r.y);
            if (k >= cutoff) atomic_fetch_add_explicit(&hist[k], 1u, memory_order_relaxed);
        }
        if (!(((r.z & 0x7F80u) == 0x7F80u) && ((r.z & 0x007Fu) != 0u))) {
            uint k = bf16_bits_to_order_key(r.z);
            if (k >= cutoff) atomic_fetch_add_explicit(&hist[k], 1u, memory_order_relaxed);
        }
        if (!(((r.w & 0x7F80u) == 0x7F80u) && ((r.w & 0x007Fu) != 0u))) {
            uint k = bf16_bits_to_order_key(r.w);
            if (k >= cutoff) atomic_fetch_add_explicit(&hist[k], 1u, memory_order_relaxed);
        }
    } else {
        for (uint idx = base; idx < p.vocab; ++idx) {
            ushort raw = logits[idx];
            if (((raw & 0x7F80u) == 0x7F80u) && ((raw & 0x007Fu) != 0u)) continue;
            uint k = bf16_bits_to_order_key(raw);
            if (k >= cutoff) atomic_fetch_add_explicit(&hist[k], 1u, memory_order_relaxed);
        }
    }
}

/// Deterministic single-TG top-k + top-p sampling from the 65,536-bin histogram.
/// Grid: `(1, 1, 1)`, TG: `(256, 1, 1)`.
kernel void gemma_hist_sample(
    const device ushort* logits [[buffer(0)]],
    const device uint* hist [[buffer(1)]],
    device uint* out_token [[buffer(2)]],
    constant GemmaSampleParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint block_sum[256];
    threadgroup uint chosen_bin;
    threadgroup uint rank_in_bin;
    threadgroup uint chunk_counts[256];

    // Each thread summarizes 256 contiguous bins: block b covers [b*256 .. b*256+255].
    uint bsum = 0u;
    uint base_bin = tid * 256u;
    for (uint i = 0u; i < 256u; ++i) {
        bsum += hist[base_bin + i];
    }
    block_sum[tid] = bsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint k_limit = (p.top_k == 0u || p.top_k > p.vocab) ? p.vocab : p.top_k;
        uint max_bin = 0u;
        bool has_any = false;
        uint k_bin = 0u;
        uint k_bin_take = 0u;
        uint acc_k = 0u;

        // Walk blocks descending from 255 down to 0 to locate max_bin and exact top-k cutoff.
        for (int blk = 255; blk >= 0; --blk) {
            uint bs = block_sum[blk];
            if (bs == 0u) continue;
            uint hi = uint(blk) * 256u + 255u;
            uint lo = uint(blk) * 256u;
            for (int b = int(hi); b >= int(lo); --b) {
                uint c = hist[uint(b)];
                if (c == 0u) continue;
                if (!has_any) {
                    max_bin = uint(b);
                    has_any = true;
                }
                uint remain = k_limit - acc_k;
                if (c >= remain) {
                    k_bin = uint(b);
                    k_bin_take = remain;
                    acc_k = k_limit;
                    blk = -1;
                    break;
                }
                acc_k += c;
                k_bin = uint(b);
                k_bin_take = c;
            }
        }

        if (!has_any) {
            chosen_bin = 0u;
            rank_in_bin = 0u;
        } else {
            float max_sc = apply_softcap_f32(order_key_to_bf16_f32(max_bin), p.softcap);
            if (!isfinite(max_sc)) {
                uint take = (max_bin == k_bin) ? k_bin_take : hist[max_bin];
                uint r = uint(floor(clamp(p.draw, 0.0f, 0.9999999f) * float(max(take, 1u))));
                chosen_bin = max_bin;
                rank_in_bin = (take > 0u) ? min(r, take - 1u) : 0u;
            } else {
            float total_w = 0.0f;
            for (int blk = int(max_bin >> 8); blk >= int(k_bin >> 8); --blk) {
                if (block_sum[blk] == 0u) continue;
                uint hi = min(max_bin, uint(blk) * 256u + 255u);
                uint lo = max(k_bin, uint(blk) * 256u);
                for (int b = int(hi); b >= int(lo); --b) {
                    uint c = hist[uint(b)];
                    if (c == 0u) continue;
                    uint take = (uint(b) == k_bin) ? k_bin_take : c;
                    float sc = apply_softcap_f32(order_key_to_bf16_f32(uint(b)), p.softcap);
                    float w = exp((sc - max_sc) * p.inv_temp);
                    total_w += w * float(take);
                }
            }

            float p_cut = clamp(p.top_p, 0.0f, 1.0f);
            float nucleus_target = (p_cut > 0.0f && p_cut < 1.0f) ? (total_w * p_cut) : total_w;
            float eff_w = 0.0f;
            uint p_bin = k_bin;
            uint p_bin_take = k_bin_take;
            for (int blk = int(max_bin >> 8); blk >= int(k_bin >> 8); --blk) {
                if (block_sum[blk] == 0u) continue;
                uint hi = min(max_bin, uint(blk) * 256u + 255u);
                uint lo = max(k_bin, uint(blk) * 256u);
                for (int b = int(hi); b >= int(lo); --b) {
                    uint c = hist[uint(b)];
                    if (c == 0u) continue;
                    uint take = (uint(b) == k_bin) ? k_bin_take : c;
                    float sc = apply_softcap_f32(order_key_to_bf16_f32(uint(b)), p.softcap);
                    float w = exp((sc - max_sc) * p.inv_temp);
                    float bw = w * float(take);
                    if (eff_w + bw >= nucleus_target) {
                        float need = max(nucleus_target - eff_w, 0.0f);
                        uint need_cnt = (w > 0.0f) ? uint(ceil(need / w)) : 1u;
                        need_cnt = clamp(need_cnt, 1u, take);
                        eff_w += w * float(need_cnt);
                        p_bin = uint(b);
                        p_bin_take = need_cnt;
                        blk = -1;
                        break;
                    }
                    eff_w += bw;
                    p_bin = uint(b);
                    p_bin_take = take;
                }
            }

            float target = clamp(p.draw, 0.0f, 0.9999999f) * eff_w;
            float run_w = 0.0f;
            chosen_bin = max_bin;
            rank_in_bin = 0u;
            for (int blk = int(max_bin >> 8); blk >= int(p_bin >> 8); --blk) {
                if (block_sum[blk] == 0u) continue;
                uint hi = min(max_bin, uint(blk) * 256u + 255u);
                uint lo = max(p_bin, uint(blk) * 256u);
                for (int b = int(hi); b >= int(lo); --b) {
                    uint c = hist[uint(b)];
                    if (c == 0u) continue;
                    uint take = (uint(b) == p_bin) ? p_bin_take : c;
                    float sc = apply_softcap_f32(order_key_to_bf16_f32(uint(b)), p.softcap);
                    float w = exp((sc - max_sc) * p.inv_temp);
                    float bw = w * float(take);
                    if (run_w + bw > target || uint(b) == p_bin) {
                        uint r = (w > 0.0f) ? uint(floor(max(target - run_w, 0.0f) / w)) : 0u;
                        chosen_bin = uint(b);
                        rank_in_bin = min(r, take - 1u);
                        blk = -1;
                        break;
                    }
                    run_w += bw;
                }
            }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel deterministic lookup of the `rank_in_bin`-th token matching `chosen_bin`
    // using vectorized `ushort4` comparisons directly against `target_raw`.
    uint target_bin = chosen_bin;
    ushort target_raw = order_key_to_bf16_bits(target_bin);
    uint target_rank = rank_in_bin;
    uint chunk = (((p.vocab + 255u) / 256u) + 3u) & ~3u;
    uint start = min(tid * chunk, p.vocab);
    uint end = min(start + chunk, p.vocab);
    uint end4 = start + ((end - start) & ~3u);

    uint local_cnt = 0u;
    for (uint idx = start; idx < end4; idx += 4u) {
        ushort4 r = *reinterpret_cast<const device ushort4*>(logits + idx);
        local_cnt += uint(r.x == target_raw) + uint(r.y == target_raw)
                   + uint(r.z == target_raw) + uint(r.w == target_raw);
    }
    for (uint idx = end4; idx < end; ++idx) {
        local_cnt += uint(logits[idx] == target_raw);
    }
    chunk_counts[tid] = local_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute exclusive prefix sum for this thread.
    uint before = 0u;
    for (uint i = 0u; i < tid; ++i) {
        before += chunk_counts[i];
    }
    if (target_rank >= before && target_rank < before + local_cnt) {
        uint seen = before;
        for (uint idx = start; idx < end; ++idx) {
            if (logits[idx] == target_raw) {
                if (seen == target_rank) {
                    out_token[0] = idx;
                    return;
                }
                seen += 1u;
            }
        }
    } else if (tid == 0u && before + local_cnt == 0u) {
        // Fallback when all chunks have 0 matches (only possible on all-NaN logits).
        uint total = 0u;
        for (uint i = 0u; i < 256u; ++i) total += chunk_counts[i];
        if (total == 0u) out_token[0] = 0u;
    }
}
