// MovieRoll MMDiT, Qwen2.5-VL-7B, and HunyuanVideo-1.5 32ch Causal 3D VAE Metal kernels
// (`clade:RFC-170`, `clade:DES-578`).
#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

typedef ushort bf16_t;

static inline float mr_bf16_to_f32(bf16_t v) {
    return as_type<float>(uint(v) << 16);
}

static inline float4 mr_bf16x4_to_f32x4(device const bf16_t* p) {
    ushort4 u = *reinterpret_cast<device const ushort4*>(p);
    return as_type<float4>(uint4(u) << 16);
}

static inline bf16_t mr_f32_to_bf16(float v) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return bf16_t((bits >> 16) | 0x0040u);
    }
    uint lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return bf16_t(bits >> 16);
}

static inline uint4 mr_pack_bf16x8_f32(
    float a0, float a1, float a2, float a3,
    float a4, float a5, float a6, float a7
) {
    return uint4(
        uint(mr_f32_to_bf16(a0)) | (uint(mr_f32_to_bf16(a1)) << 16),
        uint(mr_f32_to_bf16(a2)) | (uint(mr_f32_to_bf16(a3)) << 16),
        uint(mr_f32_to_bf16(a4)) | (uint(mr_f32_to_bf16(a5)) << 16),
        uint(mr_f32_to_bf16(a6)) | (uint(mr_f32_to_bf16(a7)) << 16)
    );
}

static inline void mr_unpack_bf16x8(uint4 v, thread float (&out)[8]) {
    out[0] = mr_bf16_to_f32(bf16_t(v.x & 0xFFFFu));
    out[1] = mr_bf16_to_f32(bf16_t(v.x >> 16));
    out[2] = mr_bf16_to_f32(bf16_t(v.y & 0xFFFFu));
    out[3] = mr_bf16_to_f32(bf16_t(v.y >> 16));
    out[4] = mr_bf16_to_f32(bf16_t(v.z & 0xFFFFu));
    out[5] = mr_bf16_to_f32(bf16_t(v.z >> 16));
    out[6] = mr_bf16_to_f32(bf16_t(v.w & 0xFFFFu));
    out[7] = mr_bf16_to_f32(bf16_t(v.w >> 16));
}

static inline float mr_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float mr_gelu_tanh(float x) {
    const float k = 0.7978845608028654f;
    float inner = clamp(k * (x + 0.044715f * x * x * x), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

/// Per-frame fused AdaLN modulation: `LayerNorm(x[row]) * (1 + scale[frame]) + shift[frame]`.
/// Grid: `(rows, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void mr_adaln_modulate_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* shift [[buffer(1)]],
    device const bf16_t* scale [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& tpf [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& mod_stride [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];
    ulong base = ulong(row) * ulong(dim);
    uint frame = row / tpf;
    ulong fbase = ulong(frame) * ulong(mod_stride);

    float lsum = 0.0f;
    float lsq = 0.0f;
    for (uint c = tid; c < dim; c += 256u) {
        float v = mr_bf16_to_f32(x[base + c]);
        lsum += v;
        lsq = fma(v, v, lsq);
    }
    lsum = simd_sum(lsum);
    lsq = simd_sum(lsq);
    if (lane == 0u) {
        s_sum[sg] = lsum;
        s_sq[sg] = lsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = 0.0f;
    float sq = 0.0f;
    if (tid == 0u) {
        for (uint i = 0u; i < 8u; ++i) {
            mean += s_sum[i];
            sq += s_sq[i];
        }
        mean /= float(dim);
        float var = max(sq / float(dim) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0] = rsqrt(var + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mean = s_sum[0];
    float inv_std = s_sq[0];
    for (uint c = tid; c < dim; c += 256u) {
        float n = (mr_bf16_to_f32(x[base + c]) - mean) * inv_std;
        float sc = mr_bf16_to_f32(scale[fbase + c]);
        float sh = mr_bf16_to_f32(shift[fbase + c]);
        out[base + c] = mr_f32_to_bf16(fma(n, 1.0f + sc, sh));
    }
}

/// Per-frame gated residual addition: `out[row, c] = res[row, c] + upd[row, c] * gate[frame, c]`.
/// Grid: `(ceil(rows * dim / 256), 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void mr_gate_residual_bf16(
    device const bf16_t* res [[buffer(0)]],
    device const bf16_t* upd [[buffer(1)]],
    device const bf16_t* gate [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& tpf [[buffer(6)]],
    constant uint& mod_stride [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint row = gid / dim;
    uint col = gid - row * dim;
    uint frame = row / tpf;
    float r = mr_bf16_to_f32(res[gid]);
    float u = mr_bf16_to_f32(upd[gid]);
    float g = mr_bf16_to_f32(gate[ulong(frame) * ulong(mod_stride) + col]);
    out[gid] = mr_f32_to_bf16(fma(u, g, r));
}

/// Per-head RMSNorm over `[rows, head_dim]` in FP32 accumulation (1 warp per head, zero barrier).
/// Grid: `(ceil(rows / 4), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_rmsnorm_head_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* weight [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= rows) return;
    ulong base = ulong(row) * ulong(head_dim);
    float lsq = 0.0f;
    for (uint c = lane; c < head_dim; c += 32u) {
        float v = mr_bf16_to_f32(x[base + c]);
        lsq = fma(v, v, lsq);
    }
    float inv_rms = rsqrt(simd_sum(lsq) / float(head_dim) + eps);
    for (uint c = lane; c < head_dim; c += 32u) {
        float v = mr_bf16_to_f32(x[base + c]);
        float w = mr_bf16_to_f32(weight[c]);
        out[base + c] = mr_f32_to_bf16(v * inv_rms * w);
    }
}

/// Fused Split-QKV + per-head QK-RMSNorm from `[tokens, 3*H]` into `(Q, K, V)` `[tokens, H]`.
/// Grid: `(ceil(tokens * heads_num / 4), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_split_qkv_qk_norm_bf16(
    device const bf16_t* qkv [[buffer(0)]],
    device const bf16_t* q_norm [[buffer(1)]],
    device const bf16_t* k_norm [[buffer(2)]],
    device bf16_t* q_out [[buffer(3)]],
    device bf16_t* k_out [[buffer(4)]],
    device bf16_t* v_out [[buffer(5)]],
    constant uint& tokens [[buffer(6)]],
    constant uint& heads_num [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint th = tgid * 4u + sg;
    if (th >= tokens * heads_num) return;
    uint tok = th / heads_num;
    uint h = th - tok * heads_num;
    ulong hidden = ulong(heads_num) * ulong(head_dim);
    ulong in_tok = ulong(tok) * (3ul * hidden);
    ulong h_off = ulong(h) * ulong(head_dim);
    ulong out_base = ulong(tok) * hidden + h_off;
    device const bf16_t* q_src = qkv + in_tok + h_off;
    device const bf16_t* k_src = qkv + in_tok + hidden + h_off;
    device const bf16_t* v_src = qkv + in_tok + 2ul * hidden + h_off;

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        float qf = mr_bf16_to_f32(q_src[d]);
        float kf = mr_bf16_to_f32(k_src[d]);
        q_sq = fma(qf, qf, q_sq);
        k_sq = fma(kf, kf, k_sq);
    }
    float q_inv = rsqrt(simd_sum(q_sq) / float(head_dim) + eps);
    float k_inv = rsqrt(simd_sum(k_sq) / float(head_dim) + eps);
    for (uint d = lane; d < head_dim; d += 32u) {
        q_out[out_base + d] = mr_f32_to_bf16(mr_bf16_to_f32(q_src[d]) * q_inv * mr_bf16_to_f32(q_norm[d]));
        k_out[out_base + d] = mr_f32_to_bf16(mr_bf16_to_f32(k_src[d]) * k_inv * mr_bf16_to_f32(k_norm[d]));
        v_out[out_base + d] = v_src[d];
    }
}

/// 3D interleaved axial RoPE over NHD `[num_tokens, heads_num, head_dim]`.
/// `cos_tbl` and `sin_tbl` have shape `[num_tokens, head_dim / 2]` in FP32.
/// Grid: `(ceil(num_tokens * heads_num * (head_dim/2) / 256), 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void mr_rope_3d_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const float* cos_tbl [[buffer(1)]],
    device const float* sin_tbl [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& num_tokens [[buffer(4)]],
    constant uint& heads_num [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint total = num_tokens * heads_num * half_d;
    if (gid >= total) return;
    uint d = gid % half_d;
    uint rem = gid / half_d;
    uint h = rem % heads_num;
    uint t = rem / heads_num;

    ulong elem = (ulong(t) * ulong(heads_num) + ulong(h)) * ulong(head_dim) + ulong(d * 2u);
    float x0 = mr_bf16_to_f32(x[elem]);
    float x1 = mr_bf16_to_f32(x[elem + 1u]);
    ulong r_idx = ulong(t) * ulong(half_d) + ulong(d);
    float c = cos_tbl[r_idx];
    float s = sin_tbl[r_idx];
    out[elem] = mr_f32_to_bf16(x0 * c - x1 * s);
    out[elem + 1u] = mr_f32_to_bf16(x0 * s + x1 * c);
}

/// Element-wise GELU-tanh in BF16.
kernel void mr_gelu_tanh_bf16(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* out [[buffer(1)]],
    constant uint& total [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    out[gid] = mr_f32_to_bf16(mr_gelu_tanh(mr_bf16_to_f32(x[gid])));
}

/// Dequantizes rowwise symmetric INT8 weights `[rows, cols]` + `scales [rows]` into BF16.
kernel void mr_dequant_i8_rowwise_bf16(
    device const char* w_i8 [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device bf16_t* out_bf16 [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(rows) * ulong(cols);
    if (ulong(gid) >= total) return;
    uint r = uint(ulong(gid) / ulong(cols));
    float val = float(w_i8[gid]) * scales[r];
    out_bf16[gid] = mr_f32_to_bf16(val);
}

/// Online-softmax multi-head SDPA over NHD BF16 `[q_len, H, D]` x `[k_len, H, D]`.
/// Grid: `(q_len, heads_num, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_sdpa_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& q_len [[buffer(4)]],
    constant uint& k_len [[buffer(5)]],
    constant uint& heads_num [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x;
    uint h = tgid.y;
    if (qi >= q_len || h >= heads_num) return;

    ulong hidden = ulong(heads_num) * ulong(head_dim);
    ulong q_base = ulong(qi) * hidden + ulong(h) * ulong(head_dim);
    threadgroup float s_q[128];
    threadgroup float s_dot[4];
    if (tid < head_dim) {
        s_q[tid] = mr_bf16_to_f32(q[q_base + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (uint ki = 0u; ki < k_len; ++ki) {
        ulong kv_base = ulong(ki) * hidden + ulong(h) * ulong(head_dim);
        float prod = (tid < head_dim) ? (s_q[tid] * mr_bf16_to_f32(k[kv_base + tid])) : 0.0f;
        float sg_sum = simd_sum(prod);
        if (lane == 0u) s_dot[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = fma(l_i, alpha, p);
        float v_val = (tid < head_dim) ? mr_bf16_to_f32(v[kv_base + tid]) : 0.0f;
        acc = fma(acc, alpha, p * v_val);
        m_i = m_new;
    }

    if (tid < head_dim) {
        out[q_base + tid] = mr_f32_to_bf16(acc / max(l_i, 1e-20f));
    }
}

/// 1D RoPE (half-rotated Qwen2 convention) + Causal GQA SDPA for Qwen2.5-VL-7B text prefill.
/// `q: [seq, q_heads, head_dim]`, `k,v: [seq, kv_heads, head_dim]` (already RoPE-rotated for k/q
/// by `mr_rope_1d_qwen_bf16`).
/// Grid: `(seq, q_heads, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_rope_1d_qwen_bf16(
    device bf16_t* x [[buffer(0)]],
    constant uint& seq_len [[buffer(1)]],
    constant uint& heads [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant float& rope_theta [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint total = seq_len * heads * half_d;
    if (gid >= total) return;
    uint d = gid % half_d;
    uint rem = gid / half_d;
    uint h = rem % heads;
    uint pos = rem / heads;

    float inv_freq = pow(rope_theta, -float(2u * d) / float(head_dim));
    float angle = float(pos) * inv_freq;
    float c = cos(angle);
    float s = sin(angle);

    ulong base = (ulong(pos) * ulong(heads) + ulong(h)) * ulong(head_dim);
    float x0 = mr_bf16_to_f32(x[base + d]);
    float x1 = mr_bf16_to_f32(x[base + d + half_d]);
    x[base + d] = mr_f32_to_bf16(x0 * c - x1 * s);
    x[base + d + half_d] = mr_f32_to_bf16(x0 * s + x1 * c);
}

/// Causal GQA attention over `[seq_len, q_heads, head_dim]` x `[seq_len, kv_heads, head_dim]`.
/// Grid: `(seq_len, q_heads, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_causal_gqa_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& q_heads [[buffer(5)]],
    constant uint& kv_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x;
    uint qh = tgid.y;
    if (qi >= seq_len || qh >= q_heads) return;
    uint gqa_ratio = q_heads / kv_heads;
    uint kvh = qh / gqa_ratio;

    ulong q_hidden = ulong(q_heads) * ulong(head_dim);
    ulong kv_hidden = ulong(kv_heads) * ulong(head_dim);
    ulong q_base = ulong(qi) * q_hidden + ulong(qh) * ulong(head_dim);

    threadgroup float s_q[128];
    threadgroup float s_dot[4];
    if (tid < head_dim) {
        s_q[tid] = mr_bf16_to_f32(q[q_base + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (uint ki = 0u; ki <= qi; ++ki) {
        ulong kv_base = ulong(ki) * kv_hidden + ulong(kvh) * ulong(head_dim);
        float prod = (tid < head_dim) ? (s_q[tid] * mr_bf16_to_f32(k[kv_base + tid])) : 0.0f;
        float sg_sum = simd_sum(prod);
        if (lane == 0u) s_dot[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = fma(l_i, alpha, p);
        float v_val = (tid < head_dim) ? mr_bf16_to_f32(v[kv_base + tid]) : 0.0f;
        acc = fma(acc, alpha, p * v_val);
        m_i = m_new;
    }

    if (tid < head_dim) {
        out[q_base + tid] = mr_f32_to_bf16(acc / max(l_i, 1e-20f));
    }
}

/// HunyuanVideo-1.5 VAE channel-last `RMS_norm`: `F.normalize(x) * sqrt(C) * gamma` (+ optional swish).
/// Grid: `(rows, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void mr_vae_rmsnorm_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* gamma [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& c_dim [[buffer(3)]],
    constant uint& apply_swish [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sq[8];
    ulong base = ulong(row) * ulong(c_dim);
    float lsq = 0.0f;
    for (uint c = tid; c < c_dim; c += 256u) {
        float v = mr_bf16_to_f32(x[base + c]);
        lsq = fma(v, v, lsq);
    }
    lsq = simd_sum(lsq);
    if (lane == 0u) s_sq[sg] = lsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += s_sq[i];
        // F.normalize(x) * sqrt(C) == x * rsqrt(max(mean(x^2), 1e-12))
        s_sq[0] = rsqrt(max(tot / float(c_dim), 1e-12f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_sq[0];
    for (uint c = tid; c < c_dim; c += 256u) {
        float v = mr_bf16_to_f32(x[base + c]) * inv_rms * mr_bf16_to_f32(gamma[c]);
        if (apply_swish != 0u) v = mr_silu(v);
        out[base + c] = mr_f32_to_bf16(v);
    }
}

/// Tiled replicate-padded causal 3x3x3 im2col over channel-last `[T, H, W, C]` BF16 with `cache_t`
/// history frames (`[cache_t, H, W, C]`), producing `[tile_rows, 27 * C]` starting at `row_start`.
kernel void mr_vae_im2col_causal_3d_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* cache [[buffer(1)]],
    device bf16_t* cols [[buffer(2)]],
    constant uint& t_in [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    constant uint& c_in [[buffer(6)]],
    constant uint& cache_t [[buffer(7)]],
    constant uint& row_start [[buffer(8)]],
    constant uint& tile_rows [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong row_stride = ulong(27u) * ulong(c_in);
    ulong total = ulong(tile_rows) * row_stride;
    if (ulong(gid) >= total) return;

    ulong local_row = ulong(gid) / row_stride;
    ulong out_row = ulong(row_start) + local_row;
    uint col_idx = uint(ulong(gid) - local_row * row_stride);
    uint c = col_idx % c_in;
    uint k_idx = col_idx / c_in; // 0..27 -> (kt, kh, kw)
    uint kw = k_idx % 3u;
    uint kh = (k_idx / 3u) % 3u;
    uint kt = k_idx / 9u;

    uint ow = uint(out_row % ulong(w_in));
    ulong rem = out_row / ulong(w_in);
    uint oh = uint(rem % ulong(h_in));
    uint ot = uint(rem / ulong(h_in));

    // Replicate padding on H, W (`pad = 1`) and causal left replicate padding on T (`pad_t_left = 2`).
    int ih = clamp(int(oh) + int(kh) - 1, 0, int(h_in) - 1);
    int iw = clamp(int(ow) + int(kw) - 1, 0, int(w_in) - 1);
    int it = int(ot) + int(kt) - 2; // relative to x[0]

    bf16_t val;
    if (it < 0) {
        if (cache_t > 0u) {
            int ct = clamp(int(cache_t) + it, 0, int(cache_t) - 1);
            ulong idx = ((ulong(ct) * ulong(h_in) + ulong(ih)) * ulong(w_in) + ulong(iw)) * ulong(c_in) + ulong(c);
            val = cache[idx];
        } else {
            ulong idx = (ulong(ih) * ulong(w_in) + ulong(iw)) * ulong(c_in) + ulong(c);
            val = x[idx];
        }
    } else {
        uint ut = min(uint(it), t_in - 1u);
        ulong idx = ((ulong(ut) * ulong(h_in) + ulong(ih)) * ulong(w_in) + ulong(iw)) * ulong(c_in) + ulong(c);
        val = x[idx];
    }
    cols[gid] = val;
}

/// Online-softmax multi-head SDPA with additive `[heads, q_len, k_len]` f32 bias (ByT5 relative
/// position bias & masked attention). Grid: `(q_len, heads_num, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_sdpa_bias_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device bf16_t* out [[buffer(4)]],
    constant uint& q_len [[buffer(5)]],
    constant uint& k_len [[buffer(6)]],
    constant uint& heads_num [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x;
    uint h = tgid.y;
    if (qi >= q_len || h >= heads_num) return;

    ulong hidden = ulong(heads_num) * ulong(head_dim);
    ulong q_base = ulong(qi) * hidden + ulong(h) * ulong(head_dim);
    ulong bias_row = (ulong(h) * ulong(q_len) + ulong(qi)) * ulong(k_len);

    threadgroup float s_q[128];
    threadgroup float s_dot[4];
    if (tid < head_dim) s_q[tid] = mr_bf16_to_f32(q[q_base + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (uint ki = 0u; ki < k_len; ++ki) {
        ulong kv_base = ulong(ki) * hidden + ulong(h) * ulong(head_dim);
        float prod = (tid < head_dim) ? (s_q[tid] * mr_bf16_to_f32(k[kv_base + tid])) : 0.0f;
        float sg_sum = simd_sum(prod);
        if (lane == 0u) s_dot[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale + bias[bias_row + ki];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (isinf(score) && score < 0.0f) continue;
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = fma(l_i, alpha, p);
        float v_val = (tid < head_dim) ? mr_bf16_to_f32(v[kv_base + tid]) : 0.0f;
        acc = fma(acc, alpha, p * v_val);
        m_i = m_new;
    }
    if (tid < head_dim) out[q_base + tid] = mr_f32_to_bf16(acc / max(l_i, 1e-20f));
}

/// Elementwise GEGLU `out[i] = gelu_tanh(gate[i]) * up[i]` for ByT5 FFN.
kernel void mr_geglu_bf16(
    device const bf16_t* gate [[buffer(0)]],
    device const bf16_t* up [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    out[gid] = mr_f32_to_bf16(mr_gelu_tanh(mr_bf16_to_f32(gate[gid])) * mr_bf16_to_f32(up[gid]));
}

/// Elementwise BF16 add `out[i] = a[i] + b[i]`.
kernel void mr_add_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    out[gid] = mr_f32_to_bf16(mr_bf16_to_f32(a[gid]) + mr_bf16_to_f32(b[gid]));
}

/// Elementwise BF16 copy `dst[i] = src[i]` (supports arbitrary `BufferSlice` offsets).
kernel void mr_copy_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& total [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    dst[gid] = src[gid];
}

/// Adds channel-repeated residual shortcut `out[row, c] = conv_out[row, c] + x_in[row, c / rep]`.
kernel void mr_vae_repeat_add_bf16(
    device const bf16_t* conv_out [[buffer(0)]],
    device const bf16_t* x_in [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& total_out [[buffer(3)]],
    constant uint& c_out [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_out) return;
    uint row = gid / c_out;
    uint c = gid - row * c_out;
    uint rep = max(c_out / max(c_in, 1u), 1u);
    uint src_c = min(c / rep, c_in - 1u);
    float v = mr_bf16_to_f32(conv_out[gid]) + mr_bf16_to_f32(x_in[ulong(row) * ulong(c_in) + src_c]);
    out[gid] = mr_f32_to_bf16(v);
}

/// Fused HunyuanVideo-1.5 `UpsampleDCAE` `(r1, r2, r3, c)` channel-unshuffle + exact
/// `repeat_interleave` residual shortcut matching `HunyuanVideo15Upsample`.
/// Input `conv_out`: `[t_in, h_in, w_in, (ft * 4) * c_out]`, `x_in`: `[t_in, h_in, w_in, c_in]`.
/// Output `out`: `[t_out, h_in * 2, w_in * 2, c_out]`, where `t_out = t_in * ft - drop_first`.
kernel void mr_vae_upsample_dcae_bf16(
    device const bf16_t* conv_out [[buffer(0)]],
    device const bf16_t* x_in [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& t_in [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    constant uint& c_in [[buffer(6)]],
    constant uint& c_out [[buffer(7)]],
    constant uint& ft [[buffer(8)]],
    constant uint& drop_first [[buffer(9)]],
    constant uint& add_shortcut [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint t_out = t_in * ft - drop_first;
    uint h_out = h_in * 2u;
    uint w_out = w_in * 2u;
    ulong total = ulong(t_out) * ulong(h_out) * ulong(w_out) * ulong(c_out);
    if (ulong(gid) >= total) return;

    uint oc = uint(ulong(gid) % ulong(c_out));
    ulong rem = ulong(gid) / ulong(c_out);
    uint ow = uint(rem % ulong(w_out));
    rem /= ulong(w_out);
    uint oh = uint(rem % ulong(h_out));
    uint ot = uint(rem / ulong(h_out));

    uint it;
    uint pt;
    bool first_frame_special = (drop_first != 0u) && (ot == 0u);
    if (first_frame_special) {
        it = 0u;
        pt = 0u;
    } else {
        uint raw_t = ot + drop_first;
        it = raw_t / ft;
        pt = raw_t % ft;
    }
    uint ih = oh >> 1;
    uint ph = oh & 1u;
    uint iw = ow >> 1;
    uint pw = ow & 1u;

    uint conv_ch = c_out * ft * 4u;
    uint flat_c = ((pt * 2u + ph) * 2u + pw) * c_out + oc;
    ulong in_pos = (ulong(it) * ulong(h_in) + ulong(ih)) * ulong(w_in) + ulong(iw);
    float val = mr_bf16_to_f32(conv_out[in_pos * ulong(conv_ch) + ulong(flat_c)]);
    if (add_shortcut != 0u) {
        uint eff_ft = first_frame_special ? 1u : ft;
        uint factor = eff_ft * 4u;
        uint sub_c = max(c_in / factor, 1u);
        uint rep = max(c_out / sub_c, 1u);
        uint sub_idx = (pt * 2u + ph) * 2u + pw;
        uint src_c = min(sub_idx * sub_c + (oc / rep), c_in - 1u);
        val += mr_bf16_to_f32(x_in[in_pos * ulong(c_in) + ulong(src_c)]);
    }
    out[gid] = mr_f32_to_bf16(val);
}

/// Fused HunyuanVideo-1.5 single-frame `DownsampleDCAE` (`t_in == 1`):
/// rearranges stride-1 `conv_out[h_in, w_in, conv_c]` via `(r2, r3, c)` spatial pixel-unshuffle
/// (repeating twice along channels when `c_out == 8 * conv_c` for temporal downsample on `t=1`)
/// and adds the `(r2, r3, c)` group-mean residual shortcut from `x_in[h_in, w_in, c_in]`.
kernel void mr_vae_downsample_2d_shortcut_bf16(
    device const bf16_t* conv_out [[buffer(0)]],
    device const bf16_t* x_in [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& h_in [[buffer(3)]],
    constant uint& w_in [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& conv_c [[buffer(6)]],
    constant uint& c_out [[buffer(7)]],
    constant uint& add_shortcut [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h_out = h_in / 2u;
    uint w_out = w_in / 2u;
    ulong total = ulong(h_out) * ulong(w_out) * ulong(c_out);
    if (ulong(gid) >= total) return;

    uint oc = uint(ulong(gid) % ulong(c_out));
    ulong rem = ulong(gid) / ulong(c_out);
    uint ow = uint(rem % ulong(w_out));
    uint oh = uint(rem / ulong(w_out));

    uint spatial_c = 4u * conv_c;
    uint sc_oc = oc % max(spatial_c, 1u);
    uint sub = sc_oc / max(conv_c, 1u);
    uint cc = sc_oc - sub * conv_c;
    uint ph = sub >> 1;
    uint pw = sub & 1u;
    ulong conv_pos = (ulong(oh * 2u + ph) * ulong(w_in) + ulong(ow * 2u + pw)) * ulong(conv_c) + ulong(cc);
    float val = mr_bf16_to_f32(conv_out[conv_pos]);

    if (add_shortcut != 0u) {
        uint unshuf_ch = c_in * 4u;
        uint group_sz = max(unshuf_ch / max(c_out, 1u), 1u);
        float acc = 0.0f;
        for (uint g = 0u; g < group_sz; ++g) {
            uint flat = oc * group_sz + g;
            uint x_sub = flat / max(c_in, 1u);
            uint ci = flat - x_sub * c_in;
            uint xph = (x_sub >> 1) & 1u;
            uint xpw = x_sub & 1u;
            ulong idx = (ulong(oh * 2u + xph) * ulong(w_in) + ulong(ow * 2u + xpw)) * ulong(c_in) + ulong(ci);
            acc += mr_bf16_to_f32(x_in[idx]);
        }
        val += acc / float(group_sz);
    }
    out[gid] = mr_f32_to_bf16(val);
}

/// HunyuanVideo-1.5 VAE mid-block single-head causal 3D attention over channel-last `[T*HW, C]`.
/// Query at `(tq, s)` attends to all keys `(tk, ks)` with `tk <= hist_t + tq`.
/// Grid: `(t_q * hw, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void mr_vae_causal_attn_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& t_q [[buffer(4)]],
    constant uint& t_k [[buffer(5)]],
    constant uint& hw [[buffer(6)]],
    constant uint& c_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tq = row / hw;
    if (tq >= t_q) return;
    uint hist_t = (t_k >= t_q) ? (t_k - t_q) : 0u;
    uint max_k_rows = min((hist_t + tq + 1u) * hw, t_k * hw);

    threadgroup float s_dot[8];
    ulong q_base = ulong(row) * ulong(c_dim);

    // Each thread accumulates channels `tid, tid+256, tid+512, tid+768` (supports up to C=1024).
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint r = 0u; r < 4u; ++r) {
        uint c = tid + r * 256u;
        if (c < c_dim) q_reg[r] = mr_bf16_to_f32(q[q_base + c]);
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    for (uint kr = 0u; kr < max_k_rows; ++kr) {
        ulong kv_base = ulong(kr) * ulong(c_dim);
        float prod = 0.0f;
        for (uint r = 0u; r < 4u; ++r) {
            uint c = tid + r * 256u;
            if (c < c_dim) prod = fma(q_reg[r], mr_bf16_to_f32(k[kv_base + c]), prod);
        }
        float sg_sum = simd_sum(prod);
        if (lane == 0u) s_dot[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) dot += s_dot[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = dot * scale;
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = fma(l_i, alpha, p);
        for (uint r = 0u; r < 4u; ++r) {
            uint c = tid + r * 256u;
            if (c < c_dim) {
                acc[r] = fma(acc[r], alpha, p * mr_bf16_to_f32(v[kv_base + c]));
            }
        }
        m_i = m_new;
    }

    float inv_l = 1.0f / max(l_i, 1e-20f);
    for (uint r = 0u; r < 4u; ++r) {
        uint c = tid + r * 256u;
        if (c < c_dim) out[q_base + c] = mr_f32_to_bf16(acc[r] * inv_l);
    }
}

// ============================================================================
// Apple Silicon Extreme Optimizations:
// 1. Fused on-the-fly INT8 rowwise GEMV / Metal 3 simdgroup_matrix / Metal 4 NAX
// 2. Tiled simdgroup_matrix FlashAttention-2 (full SDPA + causal GQA)
// 3. 128-bit uint4 (8xBF16/thread) causal 3D VAE im2col
// 4. GPU LayerNorm affine + row-bias broadcast for SingleTokenRefiner & ByT5Mapper
// ============================================================================

/// Fused rowwise INT8 GEMV for small-M (`M <= 4`): `Y[m, n] = dot(X[m], W_i8[n]) * scales[n] + bias[n]`.
/// Zero scratch memory, 1 byte/weight bandwidth, single scale multiply per output element.
/// Grid: `(ceil(N / 4), M, 1)`, Threadgroup: `(128, 1, 1)` (4 simdgroups = 4 output rows/TG).
kernel void mr_qmv_i8_rowwise_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const bf16_t* bias [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + sgitg;
    uint m_idx = tgid.y;
    if (row >= n_dim || m_idx >= m_dim) return;

    device const bf16_t* x_row = x + ulong(m_idx) * ulong(k_dim);
    device const char* w_row = w_i8 + ulong(row) * ulong(k_dim);
    float acc = 0.0f;

    bool vec4_ok = ((k_dim & 3u) == 0u) && ((((ulong)x_row) & 7ul) == 0ul) && ((((ulong)w_row) & 3ul) == 0ul);
    if (vec4_ok) {
        uint k4 = k_dim >> 2;
        for (uint i = lane; i < k4; i += 32u) {
            uint base = i << 2;
            float4 xv = mr_bf16x4_to_f32x4(x_row + base);
            float4 wv = float4(*reinterpret_cast<device const char4*>(w_row + base));
            acc += dot(xv, wv);
        }
    } else {
        for (uint i = lane; i < k_dim; i += 32u) {
            acc = fma(mr_bf16_to_f32(x_row[i]), float(w_row[i]), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        float v = acc * scales[row];
        if (has_bias != 0u) v += mr_bf16_to_f32(bias[row]);
        y[ulong(m_idx) * ulong(n_dim) + ulong(row)] = mr_f32_to_bf16(v);
    }
}

/// Fused Metal 2.4 / Metal 3 `simdgroup_float8x8` rowwise INT8 GEMM (32x32x32 tiles).
/// Accumulates `X @ float(W_i8)^T` in FP32 and multiplies `scales[n]` once at epilogue store.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_qmm_i8_rowwise_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const bf16_t* bias [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 36u;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul);
    bool w_aligned = ((k_dim & 3u) == 0u) && ((((ulong)w_i8) & 3ul) == 0ul);

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                device const bf16_t* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = mr_bf16x4_to_f32x4(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < k_dim) ? mr_bf16_to_f32(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                device const char* wp = w_i8 + ulong(gc) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && w_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_b) =
                        float4(*reinterpret_cast<device const char4*>(wp));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c + i;
                        dst_b[i] = (gk < k_dim) ? float(wp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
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
        if (gr < m_dim && gc < n_dim) {
            float v = sA[idx] * scales[gc];
            if (has_bias != 0u) v += mr_bf16_to_f32(bias[gc]);
            y[ulong(gr) * ulong(n_dim) + ulong(gc)] = mr_f32_to_bf16(v);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX fused rowwise INT8 GEMM (`BM x BN x BK`):
/// - Reads `X` directly from device memory via `DevBf16Tensor` (zero threadgroup copy for X).
/// - Stages `W_i8` into threadgroup `bfloat` tile (`int8 [-127, 127]` is bit-exact in `bfloat`).
/// - Applies `scales[n]` once in FP32 epilogue with zero `sC` threadgroup memory.
template <uint BM, uint BN, uint BK>
static inline void mr_qmm_i8_rowwise_nax_impl(
    device const bfloat* x,
    device const char* w_i8,
    device const float* scales,
    device const bfloat* bias,
    device bfloat* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint2 tgid,
    uint sgitg,
    uint lane,
    threadgroup bfloat* sB
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    uint tid = sgitg * 32u + lane;

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // transpose_left
        true,  // transpose_right: sB is [BN, BK] row-major
        true,  // relaxed_precision for full-rate M5 NAX throughput
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, TgBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);
    bool full_n = (col0 + BN <= n_dim);
    bool w_aligned = ((k_dim & 3u) == 0u) && ((((ulong)w_i8) & 3ul) == 0ul);

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        uint k_lim = min(BK, k_dim - k0);
        bool full_k = (k_lim == BK);
        for (uint idx = tid * 4u; idx < BN * BK; idx += 128u * 4u) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gc = col0 + r;
            if (full_n || gc < n_dim) {
                if (full_k && w_aligned) {
                    char4 qv = *reinterpret_cast<device const char4*>(
                        w_i8 + ulong(gc) * ulong(k_dim) + ulong(k0 + c)
                    );
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(float4(qv));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c + i;
                        sB[idx + i] = (gk < k_dim)
                            ? bfloat(float(w_i8[ulong(gc) * ulong(k_dim) + ulong(gk)]))
                            : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = DevBf16Tensor(x_base + k0, dextents<int, 2>(int(k_lim), m_rem), array<int, 2>{1, int(k_dim)});
        auto tB = TgBf16Tensor(sB, dextents<int, 2>(int(BK), int(BN)));
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < m_dim && gn < n_dim) {
                float v = cT[i] * scales[gn];
                if (has_bias != 0u) v += float(bias[gn]);
                y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(v);
            }
        }
    }
}

/// Metal 4 NAX fused INT8 rowwise GEMM (32x64x64) for medium-M projections.
/// Grid: `(ceil(N / 64), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_qmm_i8_rowwise_nax_bf16(
    device const bfloat* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sB[64u * 64u];
    mr_qmm_i8_rowwise_nax_impl<32u, 64u, 64u>(
        x, w_i8, scales, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, sB
    );
}

/// Metal 4 NAX fused INT8 rowwise GEMM (64x64x64) for large-M DiT / Encoder projections (`M >= 64`).
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_qmm_i8_rowwise_nax_bm64_bf16(
    device const bfloat* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sB[64u * 64u];
    mr_qmm_i8_rowwise_nax_impl<64u, 64u, 64u>(
        x, w_i8, scales, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, sB
    );
}

/// Metal 4 NAX Native BF16 FlashAttention-2 (`BQ=64, BK=32, BD=64`, 12.5 KiB SRAM for 2x TG
/// occupancy on Apple GPU, direct device Q/K/V, native `exp2` online softmax, 2 barriers/tile,
/// pure-register cooperative-tensor rescaling with lazy skip). Supports `head_dim <= 128`,
/// causal masking (`CAUSAL`), and SpargeAttn 64-token block-sparse K-block lists (`SPARSE`,
/// emitting 2 contiguous `BK=32` sub-tiles per selected 64-token Sparge block).
/// Grid: `(heads_num, ceil(q_len / 64), 1)`, Threadgroup: `(128, 1, 1)`.
template <bool CAUSAL, bool SPARSE>
static inline void mr_fa2_nax_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device const ushort* active_k_blocks,
    device const ushort* active_k_counts,
    device bfloat* out,
    uint q_len,
    uint k_len,
    uint q_heads,
    uint kv_heads,
    uint head_dim,
    uint max_k,
    float scale,
    uint2 tgid,
    uint sg_id,
    uint lane,
    threadgroup float* sS,
    threadgroup bfloat* sP,
    threadgroup float* sAlpha,
    threadgroup float* sInvL,
    threadgroup uint* sNeedRescale
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 32u;
    constexpr uint BD = 64u;

    uint qh = tgid.x;
    uint qb = tgid.y;
    uint q0 = qb * BQ;
    if (qh >= q_heads || q0 >= q_len) return;

    uint n_qb = (q_len + BQ - 1u) / BQ;
    uint kvh = (q_heads == kv_heads) ? qh : (qh / (q_heads / kv_heads));
    size_t q_stride = size_t(q_heads) * size_t(head_dim);
    size_t kv_stride = size_t(kv_heads) * size_t(head_dim);
    int q_rem = int(min(BQ, q_len - q0));
    uint k_end = CAUSAL ? min(k_len, q0 + BQ) : k_len;
    float scale_log2 = scale * 1.4426950408889634f;

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(BD),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(BD), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto tS = TgF32Tensor(sS, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tP = TgBf16Tensor(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    auto cO0 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO1 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            cO0[i] = 0.0f;
            cO1[i] = 0.0f;
        }
    }

    float m_row[16];
    float l_row[16];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    device bfloat* q_base = const_cast<device bfloat*>(q) + size_t(q0) * q_stride + size_t(qh) * size_t(head_dim);
    device bfloat* k_head = const_cast<device bfloat*>(k) + size_t(kvh) * size_t(head_dim);
    device bfloat* v_head = const_cast<device bfloat*>(v) + size_t(kvh) * size_t(head_dim);
    bool has_d1 = (head_dim > BD);
    int d0_rem = int(min(BD, head_dim));
    int d1_rem = has_d1 ? int(min(BD, head_dim - BD)) : 0;

    uint n_iters = SPARSE
        ? (uint(active_k_counts[size_t(qh) * size_t(n_qb) + size_t(qb)]) * 2u)
        : ((k_end + BK - 1u) / BK);
    size_t list_off = SPARSE ? ((size_t(qh) * size_t(n_qb) + size_t(qb)) * size_t(max_k)) : 0ul;
    bool has_prev = false;

    for (uint it = 0u; it < n_iters; ++it) {
        uint k0 = SPARSE
            ? (uint(active_k_blocks[list_off + size_t(it >> 1)]) * 64u + ((it & 1u) * BK))
            : (it * BK);
        if (k0 >= k_end) continue;
        int k_rem = int(min(BK, k_end - k0));

        auto cS = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        device bfloat* k_tile = k_head + size_t(k0) * kv_stride;
        {
            auto tQ0 = DevBf16Tensor(q_base, dextents<int, 2>(d0_rem, q_rem), array<int, 2>{1, int(q_stride)});
            auto tK0 = DevBf16Tensor(k_tile, dextents<int, 2>(d0_rem, k_rem), array<int, 2>{1, int(kv_stride)});
            mm_qk.run(tQ0, tK0, cS);
        }
        if (has_d1) {
            auto tQ1 = DevBf16Tensor(q_base + BD, dextents<int, 2>(d1_rem, q_rem), array<int, 2>{1, int(q_stride)});
            auto tK1 = DevBf16Tensor(k_tile + BD, dextents<int, 2>(d1_rem, k_rem), array<int, 2>{1, int(kv_stride)});
            mm_qk.run(tQ1, tK1, cS);
        }
        cS.store(tS);
        // Barrier #1: ensures `sS` store is visible AND previous iteration's `mm_pv` finished reading `sP`.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_need = 0u;
        for (uint r = 0u; r < 16u; ++r) {
            uint row = sg_id * 16u + r;
            uint gq = q0 + row;
            if (gq < q_len) {
                uint gk = k0 + lane;
                bool valid = (lane < uint(k_rem)) && (!CAUSAL || gk <= gq);
                float sc = valid ? (sS[row * BK + lane] * scale_log2) : -INFINITY;
                float tile_max = simd_max(sc);
                float pmax = m_row[r];
                float nmax = max(pmax, tile_max);
                float alpha = (pmax > -INFINITY && nmax > -INFINITY) ? exp2(pmax - nmax) : 0.0f;
                float pv = (valid && nmax > -INFINITY) ? exp2(sc - nmax) : 0.0f;
                sP[row * BK + lane] = bfloat(pv);
                l_row[r] = fma(l_row[r], alpha, simd_sum(pv));
                m_row[r] = nmax;
                if (lane == 0u) {
                    sAlpha[row] = alpha;
                    if (alpha < 1.0f) local_need = 1u;
                }
            } else {
                sP[row * BK + lane] = bfloat(0.0f);
                if (lane == 0u) sAlpha[row] = 1.0f;
            }
        }
        if (lane == 0u) sNeedRescale[sg_id] = local_need;
        // Barrier #2: ensures `sP`, `sAlpha`, `sNeedRescale` are visible before rescale & `mm_pv`.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_prev && ((sNeedRescale[0] | sNeedRescale[1] | sNeedRescale[2] | sNeedRescale[3]) != 0u)) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    uint row = uint(cO0.get_multidimensional_index(i)[1]);
                    float a = sAlpha[row];
                    cO0[i] *= a;
                    if (has_d1) cO1[i] *= a;
                }
            }
        }

        device bfloat* v_tile = v_head + size_t(k0) * kv_stride;
        {
            auto tV0 = DevBf16Tensor(v_tile, dextents<int, 2>(d0_rem, k_rem), array<int, 2>{1, int(kv_stride)});
            mm_pv.run(tP, tV0, cO0);
        }
        if (has_d1) {
            auto tV1 = DevBf16Tensor(v_tile + BD, dextents<int, 2>(d1_rem, k_rem), array<int, 2>{1, int(kv_stride)});
            mm_pv.run(tP, tV1, cO1);
        }
        has_prev = true;
    }

    if (lane == 0u) {
        for (uint r = 0u; r < 16u; ++r) {
            uint row = sg_id * 16u + r;
            sInvL[row] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* o_base = out + size_t(q0) * q_stride + size_t(qh) * size_t(head_dim);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto coord = cO0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (q0 + row < q_len) {
                float inv = sInvL[row];
                size_t roff = size_t(row) * q_stride;
                if (col < head_dim) o_base[roff + size_t(col)] = bfloat(cO0[i] * inv);
                if (has_d1 && (BD + col) < head_dim) o_base[roff + size_t(BD + col)] = bfloat(cO1[i] * inv);
            }
        }
    }
}

/// Metal 4 NAX full SDPA FlashAttention-2 (`BQ=64, BK=32, BD=64`, `head_dim <= 128`).
/// Grid: `(heads_num, ceil(q_len / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_sdpa_fa2_nax_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& q_len [[buffer(4)]],
    constant uint& k_len [[buffer(5)]],
    constant uint& heads_num [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup bfloat sP[64u * 32u];
    threadgroup float sAlpha[64u];
    threadgroup float sInvL[64u];
    threadgroup uint sNeedRescale[4u];
    mr_fa2_nax_impl<false, false>(
        q, k, v, nullptr, nullptr, out, q_len, k_len, heads_num, heads_num, head_dim, 0u, scale,
        tgid, sg_id, lane, sS, sP, sAlpha, sInvL, sNeedRescale
    );
}

/// Metal 4 NAX SpargeAttn Block-Sparse FlashAttention-2 (`BQ=64, BK=32, BD=64`, `head_dim <= 128`).
/// Iterates only over the per-(head, Q-block) selected 64-token `active_k_blocks`.
/// Grid: `(heads_num, ceil(q_len / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_sdpa_sparge_nax_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const ushort* active_k_blocks [[buffer(3)]],
    device const ushort* active_k_counts [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant uint& q_len [[buffer(6)]],
    constant uint& k_len [[buffer(7)]],
    constant uint& heads_num [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant uint& max_k [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup bfloat sP[64u * 32u];
    threadgroup float sAlpha[64u];
    threadgroup float sInvL[64u];
    threadgroup uint sNeedRescale[4u];
    mr_fa2_nax_impl<false, true>(
        q, k, v, active_k_blocks, active_k_counts, out, q_len, k_len, heads_num, heads_num,
        head_dim, max_k, scale, tgid, sg_id, lane, sS, sP, sAlpha, sInvL, sNeedRescale
    );
}

/// Metal 4 NAX causal GQA FlashAttention-2 (`BQ=64, BK=32, BD=64`, `head_dim <= 128`).
/// Grid: `(q_heads, ceil(seq_len / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_causal_gqa_fa2_nax_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& q_heads [[buffer(5)]],
    constant uint& kv_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup bfloat sP[64u * 32u];
    threadgroup float sAlpha[64u];
    threadgroup float sInvL[64u];
    threadgroup uint sNeedRescale[4u];
    mr_fa2_nax_impl<true, false>(
        q, k, v, nullptr, nullptr, out, seq_len, seq_len, q_heads, kv_heads, head_dim, 0u, scale,
        tgid, sg_id, lane, sS, sP, sAlpha, sInvL, sNeedRescale
    );
}

/// Metal 4 NAX Direct-Device NN BF16 GEMM (`Y[M, N] = A[M, K] @ B[K, N]`, `64x64x64`, zero
/// barriers, zero transpose) for VAE `mid.attn_1` `P @ V`.
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_gemm_nn_bf16_nax(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& m_dim [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_dim [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    int n_rem = int(min(BN, n_dim - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // transpose_left
        false, // transpose_right: B is [K, N] row-major
        true,  // relaxed_precision for full-rate M5 NAX throughput
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* a_base = const_cast<device bfloat*>(a) + size_t(row0) * size_t(k_dim);
    device bfloat* b_base = const_cast<device bfloat*>(b) + size_t(col0);

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        int k_rem = int(min(BK, k_dim - k0));
        auto tA = DevBf16Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(k_dim)});
        auto tB = DevBf16Tensor(
            b_base + size_t(k0) * size_t(n_dim),
            dextents<int, 2>(n_rem, k_rem),
            array<int, 2>{1, int(n_dim)}
        );
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < m_dim && gn < n_dim) {
                y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(cT[i]);
            }
        }
    }
}

/// Metal 4 NAX Direct Implicit-GEMM 3x3x3 Causal Conv3D (`4x16=64` spatial tile, `BN=64, BK=64`)
/// with 6x18 spatial halo reuse across all 9 `(kh, kw)` taps, direct-device weights (zero W
/// staging), and fused bias + optional residual add. Eliminates global `im2col` HBM traffic.
/// Requires `c_in % 64 == 0` and 16-byte aligned `x`/`cache`/`out`/`residual`.
/// Grid: `(ceil(w_in / 16), ceil(h_in / 4), t_in * ceil(c_out / 64))`, Threadgroup: `(128, 1, 1)`.
kernel void mr_vae_conv3d_nax_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* cache [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device const bfloat* residual [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant uint& t_in [[buffer(6)]],
    constant uint& h_in [[buffer(7)]],
    constant uint& w_in [[buffer(8)]],
    constant uint& c_in [[buffer(9)]],
    constant uint& c_out [[buffer(10)]],
    constant uint& cache_t [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    constant uint& has_res [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TH = 4u;
    constexpr uint TW = 16u;
    constexpr uint HH = TH + 2u;  // 6
    constexpr uint HW = TW + 2u;  // 18
    constexpr uint BM = TH * TW;  // 64
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    uint n_tiles = (c_out + BN - 1u) / BN;
    uint ot = tgid.z / n_tiles;
    uint n_tile = tgid.z - ot * n_tiles;
    uint ow0 = tgid.x * TW;
    uint oh0 = tgid.y * TH;
    uint oc0 = n_tile * BN;
    if (ot >= t_in || oh0 >= h_in || ow0 >= w_in || oc0 >= c_out) return;

    int oc_rem = int(min(BN, c_out - oc0));
    uint w_row_stride = 27u * c_in;
    device bfloat* w_base = const_cast<device bfloat*>(weight) + size_t(oc0) * size_t(w_row_stride);

    threadgroup bfloat sHalo[HH * HW * BK]; // 6 * 18 * 64 * 2 = 13,824 B
    threadgroup bfloat sA[BM * BK];         // 64 * 64 * 2     =  8,192 B

    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // transpose_left
        true,  // transpose_right: weight is [c_out, 27 * c_in]
        true,  // relaxed_precision for full-rate M5 NAX throughput
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    auto tA = TgBf16Tensor(sA, dextents<int, 2>(int(BK), int(BM)));
    threadgroup uint4* sHalo8 = reinterpret_cast<threadgroup uint4*>(sHalo);
    threadgroup uint4* sA8 = reinterpret_cast<threadgroup uint4*>(sA);
    uint c_in8 = c_in >> 3;
    constexpr uint BK8 = BK >> 3; // 8 uint4s per pixel

    for (uint kt = 0u; kt < 3u; ++kt) {
        int it = int(ot) + int(kt) - 2;
        device const uint4* frame_src8;
        if (it < 0) {
            if (cache_t > 0u) {
                int ct = clamp(int(cache_t) + it, 0, int(cache_t) - 1);
                frame_src8 = reinterpret_cast<device const uint4*>(
                    cache + ((size_t(ct) * size_t(h_in)) * size_t(w_in)) * size_t(c_in)
                );
            } else {
                frame_src8 = reinterpret_cast<device const uint4*>(x);
            }
        } else {
            uint ut = min(uint(it), t_in - 1u);
            frame_src8 = reinterpret_cast<device const uint4*>(
                x + ((size_t(ut) * size_t(h_in)) * size_t(w_in)) * size_t(c_in)
            );
        }

        for (uint ci0 = 0u; ci0 < c_in; ci0 += BK) {
            uint ci8_base = ci0 >> 3;
            // Load 6x18 halo * 64 ch = 864 uint4 vectors (coalesced 128-bit reads).
            for (uint v = tid; v < HH * HW * BK8; v += 128u) {
                uint px = v >> 3;
                uint c8 = v & 7u;
                uint hy = px / HW;
                uint hx = px - hy * HW;
                int ih = clamp(int(oh0) + int(hy) - 1, 0, int(h_in) - 1);
                int iw = clamp(int(ow0) + int(hx) - 1, 0, int(w_in) - 1);
                size_t src_idx = (size_t(ih) * size_t(w_in) + size_t(iw)) * size_t(c_in8) + size_t(ci8_base + c8);
                sHalo8[v] = frame_src8[src_idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kh = 0u; kh < 3u; ++kh) {
                for (uint kw = 0u; kw < 3u; ++kw) {
                    // Gather 64x64 tile from sHalo (512 uint4s = 4 uint4s/thread in SRAM).
                    #pragma clang loop unroll(full)
                    for (uint s = 0u; s < 4u; ++s) {
                        uint v = tid + s * 128u;
                        uint m = v >> 3;
                        uint c8 = v & 7u;
                        uint dy = m >> 4;
                        uint dx = m & 15u;
                        uint halo_px = (dy + kh) * HW + (dx + kw);
                        sA8[v] = sHalo8[(halo_px << 3) + c8];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint k_idx = (kt * 3u + kh) * 3u + kw;
                    auto tB = DevBf16Tensor(
                        w_base + size_t(k_idx) * size_t(c_in) + size_t(ci0),
                        dextents<int, 2>(int(BK), oc_rem),
                        array<int, 2>{1, int(w_row_stride)}
                    );
                    mm.run(tA, tB, cT);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    size_t frame_out_base = (size_t(ot) * size_t(h_in)) * size_t(w_in);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint m = uint(coord[1]);
            uint gn = oc0 + uint(coord[0]);
            uint oh = oh0 + (m >> 4);
            uint ow = ow0 + (m & 15u);
            if (oh < h_in && ow < w_in && gn < c_out) {
                size_t out_idx = (frame_out_base + size_t(oh) * size_t(w_in) + size_t(ow)) * size_t(c_out) + size_t(gn);
                float v = cT[i];
                if (has_bias != 0u) v += float(bias[gn]);
                if (has_res != 0u) v += float(residual[out_idx]);
                out[out_idx] = bfloat(v);
            }
        }
    }
}
#endif

/// Tiled `simdgroup_matrix` FlashAttention-2 for NHD BF16 `[q_len, H, D]` x `[k_len, H, D]`
/// (`D == 64 || D == 128`). Uses `half` threadgroup tiles (`23,936 B < 32 KiB`) and FP32
/// accumulators & online softmax.
/// Grid: `(heads_num, ceil(q_len / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_sdpa_fa2_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& q_len [[buffer(4)]],
    constant uint& k_len [[buffer(5)]],
    constant uint& heads_num [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D_PAD = 136u;

    uint h = tgid.x;
    uint q_base = tgid.y * BQ;
    if (h >= heads_num || q_base >= q_len) return;

    ulong stride = ulong(heads_num) * ulong(head_dim);
    ulong h_off = ulong(h) * ulong(head_dim);
    uint d_chunks = head_dim >> 3;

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
        float qv = (gq < q_len) ? mr_bf16_to_f32(q[ulong(gq) * stride + h_off + d]) : 0.0f;
        sQ[r * D_PAD + d] = half(clamp(qv, -65000.0f, 65000.0f));
    }
    if (tid < BQ) {
        sMax[tid] = -INFINITY;
        sSum[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_q0 = sg * 8u;
    simdgroup_float8x8 o_acc[16];
    for (uint dc = 0u; dc < 16u; ++dc) {
        o_acc[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0u; k0 < k_len; k0 += BK) {
        uint k_lim = min(BK, k_len - k0);
        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            uint r = idx / head_dim;
            uint d = idx % head_dim;
            uint gk = k0 + r;
            float kv = (r < k_lim) ? mr_bf16_to_f32(k[ulong(gk) * stride + h_off + d]) : 0.0f;
            sK[r * D_PAD + d] = half(clamp(kv, -65000.0f, 65000.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

        for (uint r = sg_q0; r < sg_q0 + 8u; ++r) {
            uint gq = q_base + r;
            bool valid = (gq < q_len) && (lane < k_lim);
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

        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            uint r = idx / head_dim;
            uint d = idx % head_dim;
            uint gk = k0 + r;
            float vv = (r < k_lim) ? mr_bf16_to_f32(v[ulong(gk) * stride + h_off + d]) : 0.0f;
            sK[r * D_PAD + d] = half(clamp(vv, -65000.0f, 65000.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

    for (uint dc = 0u; dc < d_chunks; ++dc) {
        simdgroup_store(o_acc[dc], sS + sg_q0 * BK, 8u);
        uint d0 = dc * 8u;
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint lr = idx >> 3;
            uint lc = idx & 7u;
            uint r = sg_q0 + lr;
            uint gq = q_base + r;
            if (gq < q_len) {
                float inv = (sSum[r] > 0.0f) ? (1.0f / sSum[r]) : 0.0f;
                out[ulong(gq) * stride + h_off + d0 + lc] = mr_f32_to_bf16(sS[sg_q0 * BK + idx] * inv);
            }
        }
    }
}

/// Tiled `simdgroup_matrix` Causal GQA FlashAttention-2 for `Qwen2.5-VL-7B` prefill
/// (`D == 64 || D == 128`). Skips all upper-triangle K tiles (`k0 >= q_base + BQ`).
/// Grid: `(q_heads, ceil(seq_len / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_causal_gqa_fa2_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& q_heads [[buffer(5)]],
    constant uint& kv_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D_PAD = 136u;

    uint qh = tgid.x;
    uint q_base = tgid.y * BQ;
    if (qh >= q_heads || q_base >= seq_len) return;

    uint kvh = qh / (q_heads / kv_heads);
    ulong q_stride = ulong(q_heads) * ulong(head_dim);
    ulong kv_stride = ulong(kv_heads) * ulong(head_dim);
    ulong qh_off = ulong(qh) * ulong(head_dim);
    ulong kvh_off = ulong(kvh) * ulong(head_dim);
    uint d_chunks = head_dim >> 3;
    uint k_end = min(seq_len, q_base + BQ);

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
        float qv = (gq < seq_len) ? mr_bf16_to_f32(q[ulong(gq) * q_stride + qh_off + d]) : 0.0f;
        sQ[r * D_PAD + d] = half(clamp(qv, -65000.0f, 65000.0f));
    }
    if (tid < BQ) {
        sMax[tid] = -INFINITY;
        sSum[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_q0 = sg * 8u;
    simdgroup_float8x8 o_acc[16];
    for (uint dc = 0u; dc < 16u; ++dc) {
        o_acc[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0u; k0 < k_end; k0 += BK) {
        uint k_lim = min(BK, k_end - k0);
        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            uint r = idx / head_dim;
            uint d = idx % head_dim;
            uint gk = k0 + r;
            float kv = (r < k_lim) ? mr_bf16_to_f32(k[ulong(gk) * kv_stride + kvh_off + d]) : 0.0f;
            sK[r * D_PAD + d] = half(clamp(kv, -65000.0f, 65000.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

        for (uint r = sg_q0; r < sg_q0 + 8u; ++r) {
            uint gq = q_base + r;
            uint gk = k0 + lane;
            bool valid = (gq < seq_len) && (lane < k_lim) && (gk <= gq);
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

        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            uint r = idx / head_dim;
            uint d = idx % head_dim;
            uint gk = k0 + r;
            float vv = (r < k_lim) ? mr_bf16_to_f32(v[ulong(gk) * kv_stride + kvh_off + d]) : 0.0f;
            sK[r * D_PAD + d] = half(clamp(vv, -65000.0f, 65000.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

    for (uint dc = 0u; dc < d_chunks; ++dc) {
        simdgroup_store(o_acc[dc], sS + sg_q0 * BK, 8u);
        uint d0 = dc * 8u;
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint lr = idx >> 3;
            uint lc = idx & 7u;
            uint r = sg_q0 + lr;
            uint gq = q_base + r;
            if (gq < seq_len) {
                float inv = (sSum[r] > 0.0f) ? (1.0f / sSum[r]) : 0.0f;
                out[ulong(gq) * q_stride + qh_off + d0 + lc] = mr_f32_to_bf16(sS[sg_q0 * BK + idx] * inv);
            }
        }
    }
}

/// Vectorized 128-bit (`uint4`, 8xBF16/thread) replicate-padded causal 3x3x3 im2col when `c_in % 8 == 0`.
kernel void mr_vae_im2col_causal_3d_vec8_bf16(
    device const uint4* x [[buffer(0)]],
    device const uint4* cache [[buffer(1)]],
    device uint4* cols [[buffer(2)]],
    constant uint& t_in [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    constant uint& c_in [[buffer(6)]],
    constant uint& cache_t [[buffer(7)]],
    constant uint& row_start [[buffer(8)]],
    constant uint& tile_rows [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c8 = c_in >> 3;
    ulong row_stride8 = ulong(27u) * ulong(c8);
    ulong total8 = ulong(tile_rows) * row_stride8;
    if (ulong(gid) >= total8) return;

    ulong local_row = ulong(gid) / row_stride8;
    ulong out_row = ulong(row_start) + local_row;
    uint col8 = uint(ulong(gid) - local_row * row_stride8);
    uint c = col8 % c8;
    uint k_idx = col8 / c8;
    uint kw = k_idx % 3u;
    uint kh = (k_idx / 3u) % 3u;
    uint kt = k_idx / 9u;

    uint ow = uint(out_row % ulong(w_in));
    ulong rem = out_row / ulong(w_in);
    uint oh = uint(rem % ulong(h_in));
    uint ot = uint(rem / ulong(h_in));

    int ih = clamp(int(oh) + int(kh) - 1, 0, int(h_in) - 1);
    int iw = clamp(int(ow) + int(kw) - 1, 0, int(w_in) - 1);
    int it = int(ot) + int(kt) - 2;

    if (it < 0) {
        if (cache_t > 0u) {
            int ct = clamp(int(cache_t) + it, 0, int(cache_t) - 1);
            ulong idx8 = ((ulong(ct) * ulong(h_in) + ulong(ih)) * ulong(w_in) + ulong(iw)) * ulong(c8) + ulong(c);
            cols[gid] = cache[idx8];
        } else {
            ulong idx8 = (ulong(ih) * ulong(w_in) + ulong(iw)) * ulong(c8) + ulong(c);
            cols[gid] = x[idx8];
        }
    } else {
        uint ut = min(uint(it), t_in - 1u);
        ulong idx8 = ((ulong(ut) * ulong(h_in) + ulong(ih)) * ulong(w_in) + ulong(iw)) * ulong(c8) + ulong(c);
        cols[gid] = x[idx8];
    }
}

/// Affine LayerNorm over `[rows, dim]` BF16 (`(x - mean) * rsqrt(var + eps) * weight + bias`).
/// Grid: `(rows, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void mr_layernorm_affine_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* weight [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];
    ulong base = ulong(row) * ulong(dim);

    float lsum = 0.0f;
    float lsq = 0.0f;
    for (uint c = tid; c < dim; c += 256u) {
        float v = mr_bf16_to_f32(x[base + c]);
        lsum += v;
        lsq = fma(v, v, lsq);
    }
    lsum = simd_sum(lsum);
    lsq = simd_sum(lsq);
    if (lane == 0u) {
        s_sum[sg] = lsum;
        s_sq[sg] = lsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mean = 0.0f;
        float sq = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            mean += s_sum[i];
            sq += s_sq[i];
        }
        mean /= float(dim);
        float var = max(sq / float(dim) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0] = rsqrt(var + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    for (uint c = tid; c < dim; c += 256u) {
        float n = (mr_bf16_to_f32(x[base + c]) - mean) * inv_std;
        float w = mr_bf16_to_f32(weight[c]);
        float b = mr_bf16_to_f32(bias[c]);
        out[base + c] = mr_f32_to_bf16(fma(n, w, b));
    }
}

/// Broadcast row-bias add `out[row, col] = x[row, col] + row_bias[col]` over `[rows, dim]` BF16.
kernel void mr_add_row_bias_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* row_bias [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint col = gid % dim;
    out[gid] = mr_f32_to_bf16(mr_bf16_to_f32(x[gid]) + mr_bf16_to_f32(row_bias[col]));
}

/// On-device BF16 `[-1, 1]` -> RGB24 `u8 [0, 255]` conversion.
kernel void mr_bf16_to_rgb24_u8(
    device const bf16_t* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant uint& total [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    float v = clamp(mr_bf16_to_f32(src[gid]), -1.0f, 1.0f);
    int u = int(rint((v * 0.5f + 0.5f) * 255.0f));
    dst[gid] = uchar(clamp(u, 0, 255));
}

// ============================================================================
// Apple Silicon Speedup Kernels (Metal 2.4 / 3.1 / 4.0 portable):
// - Vectorized 128-bit `vec8` elementwise & INT8 `vec4` dequantization
// - Warp-per-row VAE RMSNorm & in-place `exp2` row-softmax for VAE `mid.attn_1`
// - Direct fused `conv_out (c_in -> 3)` -> RGB24 `u8`
// - SpargeAttn BF16 block pooling (`BQ=64, BK=64`) & protected K-block selector
// ============================================================================

/// Vectorized 4-element (`char4` -> `ushort4`) rowwise symmetric INT8 -> BF16 dequantizer.
/// Requires `cols % 4 == 0`. Grid: `(ceil(rows * (cols/4) / 256), 1, 1)`, TG: `(256, 1, 1)`.
kernel void mr_dequant_i8_rowwise_vec4_bf16(
    device const char4* w_i8 [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device ushort4* out_bf16 [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols4 [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total4 = ulong(rows) * ulong(cols4);
    if (ulong(gid) >= total4) return;
    uint r = uint(ulong(gid) / ulong(cols4));
    float sc = scales[r];
    char4 qv = w_i8[gid];
    out_bf16[gid] = ushort4(
        mr_f32_to_bf16(float(qv.x) * sc),
        mr_f32_to_bf16(float(qv.y) * sc),
        mr_f32_to_bf16(float(qv.z) * sc),
        mr_f32_to_bf16(float(qv.w) * sc)
    );
}

/// 128-bit vectorized BF16 add `out = a + b` (`total % 8 == 0`, 16-byte aligned).
kernel void mr_add_vec8_bf16(
    device const uint4* a [[buffer(0)]],
    device const uint4* b [[buffer(1)]],
    device uint4* out [[buffer(2)]],
    constant uint& total8 [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total8) return;
    float av[8], bv[8];
    mr_unpack_bf16x8(a[gid], av);
    mr_unpack_bf16x8(b[gid], bv);
    out[gid] = mr_pack_bf16x8_f32(
        av[0] + bv[0], av[1] + bv[1], av[2] + bv[2], av[3] + bv[3],
        av[4] + bv[4], av[5] + bv[5], av[6] + bv[6], av[7] + bv[7]
    );
}

/// 128-bit vectorized BF16 copy (`total % 8 == 0`, 16-byte aligned).
kernel void mr_copy_vec8_bf16(
    device const uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant uint& total8 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total8) return;
    dst[gid] = src[gid];
}

/// 128-bit vectorized BF16 GELU-tanh (`total % 8 == 0`, 16-byte aligned).
kernel void mr_gelu_tanh_vec8_bf16(
    device const uint4* x [[buffer(0)]],
    device uint4* out [[buffer(1)]],
    constant uint& total8 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total8) return;
    float v[8];
    mr_unpack_bf16x8(x[gid], v);
    out[gid] = mr_pack_bf16x8_f32(
        mr_gelu_tanh(v[0]), mr_gelu_tanh(v[1]), mr_gelu_tanh(v[2]), mr_gelu_tanh(v[3]),
        mr_gelu_tanh(v[4]), mr_gelu_tanh(v[5]), mr_gelu_tanh(v[6]), mr_gelu_tanh(v[7])
    );
}

/// 128-bit vectorized per-frame gated residual `out = res + upd * gate[frame]`
/// (`dim % 8 == 0`, `mod_stride % 8 == 0`, 16-byte aligned).
/// Grid: `(ceil(dim8 / 256), rows, 1)`, TG: `(256, 1, 1)`.
kernel void mr_gate_residual_vec8_bf16(
    device const uint4* res [[buffer(0)]],
    device const uint4* upd [[buffer(1)]],
    device const uint4* gate [[buffer(2)]],
    device uint4* out [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& dim8 [[buffer(5)]],
    constant uint& tpf [[buffer(6)]],
    constant uint& mod_stride8 [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col8 = gid.x;
    uint row = gid.y;
    if (col8 >= dim8 || row >= rows) return;
    uint frame = row / tpf;
    ulong idx = ulong(row) * ulong(dim8) + ulong(col8);
    ulong gidx = ulong(frame) * ulong(mod_stride8) + ulong(col8);
    float rv[8], uv[8], gv[8];
    mr_unpack_bf16x8(res[idx], rv);
    mr_unpack_bf16x8(upd[idx], uv);
    mr_unpack_bf16x8(gate[gidx], gv);
    out[idx] = mr_pack_bf16x8_f32(
        fma(uv[0], gv[0], rv[0]), fma(uv[1], gv[1], rv[1]),
        fma(uv[2], gv[2], rv[2]), fma(uv[3], gv[3], rv[3]),
        fma(uv[4], gv[4], rv[4]), fma(uv[5], gv[5], rv[5]),
        fma(uv[6], gv[6], rv[6]), fma(uv[7], gv[7], rv[7])
    );
}

/// Warp-per-row 128-bit vectorized VAE `RMS_norm` (+ optional Swish), zero threadgroup barriers.
/// Supports `c_dim in {128, 256, 512, 1024}`. Grid: `(ceil(rows / 8), 1, 1)`, TG: `(256, 1, 1)`.
kernel void mr_vae_rmsnorm_warp_bf16(
    device const uint4* x [[buffer(0)]],
    device const uint4* gamma [[buffer(1)]],
    device uint4* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& c_dim [[buffer(4)]],
    constant uint& apply_swish [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 8u + sg;
    if (row >= rows) return;
    uint c8 = c_dim >> 3;
    ulong base8 = ulong(row) * ulong(c8);
    float lsq = 0.0f;
    for (uint i = lane; i < c8; i += 32u) {
        float v[8];
        mr_unpack_bf16x8(x[base8 + i], v);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) lsq = fma(v[k], v[k], lsq);
    }
    float inv_rms = rsqrt(max(simd_sum(lsq) / float(c_dim), 1e-12f));
    for (uint i = lane; i < c8; i += 32u) {
        float v[8], g[8];
        mr_unpack_bf16x8(x[base8 + i], v);
        mr_unpack_bf16x8(gamma[i], g);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            float y = v[k] * inv_rms * g[k];
            if (apply_swish != 0u) y = mr_silu(y);
            v[k] = y;
        }
        out[base8 + i] = mr_pack_bf16x8_f32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    }
}

/// 128-bit vectorized `UpsampleDCAE` unshuffle + residual shortcut (`c_out % 8 == 0`).
kernel void mr_vae_upsample_dcae_vec8_bf16(
    device const uint4* conv_out [[buffer(0)]],
    device const bf16_t* x_in [[buffer(1)]],
    device uint4* out [[buffer(2)]],
    constant uint& t_in [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    constant uint& c_in [[buffer(6)]],
    constant uint& c_out [[buffer(7)]],
    constant uint& ft [[buffer(8)]],
    constant uint& drop_first [[buffer(9)]],
    constant uint& add_shortcut [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint t_out = t_in * ft - drop_first;
    uint h_out = h_in * 2u;
    uint w_out = w_in * 2u;
    uint co8 = c_out >> 3;
    ulong total8 = ulong(t_out) * ulong(h_out) * ulong(w_out) * ulong(co8);
    if (ulong(gid) >= total8) return;

    uint oc8 = uint(ulong(gid) % ulong(co8));
    ulong rem = ulong(gid) / ulong(co8);
    uint ow = uint(rem % ulong(w_out));
    rem /= ulong(w_out);
    uint oh = uint(rem % ulong(h_out));
    uint ot = uint(rem / ulong(h_out));

    uint it;
    uint pt;
    bool first_frame_special = (drop_first != 0u) && (ot == 0u);
    if (first_frame_special) {
        it = 0u;
        pt = 0u;
    } else {
        uint raw_t = ot + drop_first;
        it = raw_t / ft;
        pt = raw_t % ft;
    }
    uint ih = oh >> 1;
    uint ph = oh & 1u;
    uint iw = ow >> 1;
    uint pw = ow & 1u;

    uint sub_idx = (pt * 2u + ph) * 2u + pw;
    uint conv_ch8 = co8 * ft * 4u;
    ulong in_pos = (ulong(it) * ulong(h_in) + ulong(ih)) * ulong(w_in) + ulong(iw);
    uint4 cv = conv_out[in_pos * ulong(conv_ch8) + ulong(sub_idx * co8 + oc8)];
    if (add_shortcut == 0u) {
        out[gid] = cv;
        return;
    }

    float v[8];
    mr_unpack_bf16x8(cv, v);
    uint eff_ft = first_frame_special ? 1u : ft;
    uint factor = eff_ft * 4u;
    uint sub_c = max(c_in / factor, 1u);
    uint rep = max(c_out / sub_c, 1u);
    uint oc0 = oc8 << 3;
    ulong x_base = in_pos * ulong(c_in);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        uint src_c = min(sub_idx * sub_c + ((oc0 + k) / rep), c_in - 1u);
        v[k] += mr_bf16_to_f32(x_in[x_base + ulong(src_c)]);
    }
    out[gid] = mr_pack_bf16x8_f32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
}

/// In-place scaled row softmax on `[rows, stride_cols]` BF16 with causal valid column mask
/// `valid_cols` (zeros out `c >= valid_cols`), using native `exp2`.
/// Grid: `(rows, 1, 1)`, TG: `(256, 1, 1)`.
kernel void mr_row_softmax_scale_bf16(
    device bf16_t* x [[buffer(0)]],
    constant uint& rows [[buffer(1)]],
    constant uint& stride_cols [[buffer(2)]],
    constant uint& valid_cols [[buffer(3)]],
    constant float& scale [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= rows) return;
    threadgroup float s_red[8];
    ulong base = ulong(row) * ulong(stride_cols);
    float scale_log2 = scale * 1.4426950408889634f;

    float lmax = -INFINITY;
    for (uint c = tid; c < valid_cols; c += 256u) {
        lmax = max(lmax, mr_bf16_to_f32(x[base + c]) * scale_log2);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) s_red[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = -INFINITY;
        for (uint i = 0u; i < 8u; ++i) m = max(m, s_red[i]);
        s_red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = s_red[0];

    float lsum = 0.0f;
    for (uint c = tid; c < valid_cols; c += 256u) {
        lsum += exp2(mr_bf16_to_f32(x[base + c]) * scale_log2 - row_max);
    }
    lsum = simd_sum(lsum);
    if (lane == 0u) s_red[sg] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += s_red[i];
        s_red[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = s_red[0];

    for (uint c = tid; c < stride_cols; c += 256u) {
        if (c < valid_cols) {
            float p = exp2(mr_bf16_to_f32(x[base + c]) * scale_log2 - row_max) * inv_sum;
            x[base + c] = mr_f32_to_bf16(p);
        } else {
            x[base + c] = 0u;
        }
    }
}

/// Direct fused `conv_out (c_in -> 3)` + RGB24 `u8` conversion, eliminating 100% of final-stage
/// 480p `im2col` HBM traffic (up to ~91 GiB/chunk). Supports `c_in <= 128 && c_in % 8 == 0`.
/// Grid: `(ceil(w_in / 16), ceil(h_in / 4), t_in)`, TG: `(256, 1, 1)`.
kernel void mr_vae_conv3d_out3_rgb24_u8(
    device const uint4* x [[buffer(0)]],
    device const uint4* cache [[buffer(1)]],
    device const uint4* weight [[buffer(2)]],
    device const bf16_t* bias [[buffer(3)]],
    device uchar* rgb_u8 [[buffer(4)]],
    constant uint& t_in [[buffer(5)]],
    constant uint& h_in [[buffer(6)]],
    constant uint& w_in [[buffer(7)]],
    constant uint& c_in [[buffer(8)]],
    constant uint& cache_t [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TH = 4u;
    constexpr uint TW = 16u;
    constexpr uint HH = TH + 2u; // 6
    constexpr uint HW = TW + 2u; // 18
    constexpr uint MAX_C8 = 16u; // up to c_in = 128

    uint ow0 = tgid.x * TW;
    uint oh0 = tgid.y * TH;
    uint ot = tgid.z;
    if (ot >= t_in || oh0 >= h_in || ow0 >= w_in || c_in > 128u) return;

    uint c8 = c_in >> 3;
    threadgroup uint4 s_halo[HH * HW * MAX_C8]; // 6 * 18 * 16 * 16 B = 27,648 B (< 32 KiB)

    uint pix = tid >> 2;  // 0..63
    uint sub = tid & 3u;  // 4 threads collaborate per pixel across c8
    uint dy = pix >> 4;
    uint dx = pix & 15u;
    uint oh = oh0 + dy;
    uint ow = ow0 + dx;
    bool valid_pix = (oh < h_in) && (ow < w_in);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    ulong w_stride8 = ulong(27u) * ulong(c8);

    for (uint kt = 0u; kt < 3u; ++kt) {
        int it = int(ot) + int(kt) - 2;
        device const uint4* frame_src;
        if (it < 0) {
            if (cache_t > 0u) {
                int ct = clamp(int(cache_t) + it, 0, int(cache_t) - 1);
                frame_src = cache + ((ulong(ct) * ulong(h_in)) * ulong(w_in)) * ulong(c8);
            } else {
                frame_src = x;
            }
        } else {
            uint ut = min(uint(it), t_in - 1u);
            frame_src = x + ((ulong(ut) * ulong(h_in)) * ulong(w_in)) * ulong(c8);
        }

        uint halo_vecs = HH * HW * c8;
        for (uint v = tid; v < halo_vecs; v += 256u) {
            uint hpx = v / c8;
            uint cc = v - hpx * c8;
            uint hy = hpx / HW;
            uint hx = hpx - hy * HW;
            int ih = clamp(int(oh0) + int(hy) - 1, 0, int(h_in) - 1);
            int iw = clamp(int(ow0) + int(hx) - 1, 0, int(w_in) - 1);
            s_halo[hpx * MAX_C8 + cc] = frame_src[(ulong(ih) * ulong(w_in) + ulong(iw)) * ulong(c8) + ulong(cc)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_pix) {
            for (uint kh = 0u; kh < 3u; ++kh) {
                for (uint kw = 0u; kw < 3u; ++kw) {
                    uint k_idx = (kt * 3u + kh) * 3u + kw;
                    uint hpx = (dy + kh) * HW + (dx + kw);
                    ulong w_off = ulong(k_idx) * ulong(c8);
                    for (uint cc = sub; cc < c8; cc += 4u) {
                        float xv[8], w0[8], w1[8], w2[8];
                        mr_unpack_bf16x8(s_halo[hpx * MAX_C8 + cc], xv);
                        mr_unpack_bf16x8(weight[0ul * w_stride8 + w_off + cc], w0);
                        mr_unpack_bf16x8(weight[1ul * w_stride8 + w_off + cc], w1);
                        mr_unpack_bf16x8(weight[2ul * w_stride8 + w_off + cc], w2);
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 8u; ++i) {
                            acc0 = fma(xv[i], w0[i], acc0);
                            acc1 = fma(xv[i], w1[i], acc1);
                            acc2 = fma(xv[i], w2[i], acc2);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce the 4 collaborating lanes per pixel via simd_shuffle_xor (within same 32-lane SIMD).
    acc0 += simd_shuffle_xor(acc0, 1u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    acc1 += simd_shuffle_xor(acc1, 2u);
    acc2 += simd_shuffle_xor(acc2, 1u);
    acc2 += simd_shuffle_xor(acc2, 2u);

    if (sub == 0u && valid_pix) {
        if (has_bias != 0u) {
            acc0 += mr_bf16_to_f32(bias[0]);
            acc1 += mr_bf16_to_f32(bias[1]);
            acc2 += mr_bf16_to_f32(bias[2]);
        }
        ulong dst_base = (((ulong(ot) * ulong(h_in) + ulong(oh)) * ulong(w_in) + ulong(ow)) * 3ul);
        float c0 = clamp(acc0, -1.0f, 1.0f);
        float c1 = clamp(acc1, -1.0f, 1.0f);
        float c2 = clamp(acc2, -1.0f, 1.0f);
        rgb_u8[dst_base + 0ul] = uchar(clamp(int(rint((c0 * 0.5f + 0.5f) * 255.0f)), 0, 255));
        rgb_u8[dst_base + 1ul] = uchar(clamp(int(rint((c1 * 0.5f + 0.5f) * 255.0f)), 0, 255));
        rgb_u8[dst_base + 2ul] = uchar(clamp(int(rint((c2 * 0.5f + 0.5f) * 255.0f)), 0, 255));
    }
}

/// Mean-pools NHD BF16 `[seq_len, heads_num, 128]` into head-major block means
/// `[heads_num, ceil(seq_len / 64), 128]` FP32 for SpargeAttn (`BQ=64` or `BK=64`).
/// Grid: `(heads_num, ceil(seq_len / 64), 1)`, TG: `(128, 1, 1)`.
kernel void mr_sparge_pool_bf16(
    device const bf16_t* x [[buffer(0)]],
    device float* x_mean_hm [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& heads_num [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint blk = tgid.y;
    uint n_blk = (seq_len + 63u) >> 6;
    if (h >= heads_num || blk >= n_blk) return;

    threadgroup float s_mean[4][128];
    uint d0 = lane * 4u;
    ulong hidden = ulong(heads_num) * 128ul;
    ulong h_off = ulong(h) * 128ul + ulong(d0);
    uint base_row = blk * 64u;
    uint valid_cnt = min(64u, seq_len - base_row);

    float4 acc = float4(0.0f);
    for (uint sub = 0u; sub < 16u; ++sub) {
        uint gr = base_row + sg * 16u + sub;
        if (gr < seq_len) {
            acc += mr_bf16x4_to_f32x4(x + ulong(gr) * hidden + h_off);
        }
    }
    s_mean[sg][d0 + 0u] = acc.x;
    s_mean[sg][d0 + 1u] = acc.y;
    s_mean[sg][d0 + 2u] = acc.z;
    s_mean[sg][d0 + 3u] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_n = (valid_cnt > 0u) ? (1.0f / float(valid_cnt)) : 0.0f;
    float tot = (s_mean[0][tid] + s_mean[1][tid]) + (s_mean[2][tid] + s_mean[3][tid]);
    x_mean_hm[(ulong(h) * ulong(n_blk) + ulong(blk)) * 128ul + ulong(tid)] = tot * inv_n;
}

/// SpargeAttn Protected Block Selector on Metal: computes `Q_mean[h, qb] @ K_mean[h, kb]^T`,
/// preserves mandatory text + sink anchor + current-frame diagonal blocks, and selects Top-K
/// remaining K-blocks via 7-iteration binary search + 4-simdgroup ascending compact emit.
/// Supports `n_kb <= 2048` (up to 131,072 KV tokens). Grid: `(heads_num, n_qb, 1)`, TG: `(128, 1, 1)`.
kernel void mr_sparge_select_kblocks(
    device const float* q_mean_hm [[buffer(0)]],
    device const float* k_mean_hm [[buffer(1)]],
    device ushort* active_k_blocks [[buffer(2)]],
    device ushort* active_k_counts [[buffer(3)]],
    constant uint& n_qb [[buffer(4)]],
    constant uint& n_kb [[buffer(5)]],
    constant uint& max_k [[buffer(6)]],
    constant uint& target_k [[buffer(7)]],
    constant uint& img_k_blocks [[buffer(8)]],
    constant uint& sink_protect_blocks [[buffer(9)]],
    constant uint& past_tokens [[buffer(10)]],
    constant uint& tpf [[buffer(11)]],
    constant uint& heads_num [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_q[128];
    threadgroup float s_scores[2048];
    threadgroup uchar s_mand[2048];
    threadgroup float s_rmin[4];
    threadgroup float s_rmax[4];
    threadgroup uint s_rcnt[4];
    threadgroup uint s_wbase[4];

    uint h = tgid.x;
    uint qb = tgid.y;
    if (h >= heads_num || qb >= n_qb || n_kb > 2048u) return;

    s_q[tid] = q_mean_hm[(ulong(h) * ulong(n_qb) + ulong(qb)) * 128ul + ulong(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint qf = (tpf > 0u) ? ((qb * 64u) / tpf) : 0u;
    uint f_lo = (past_tokens + qf * tpf) >> 6;
    uint f_hi = (tpf > 0u) ? ((past_tokens + (qf + 1u) * tpf - 1u) >> 6) : f_lo;
    ulong km_head = ulong(h) * ulong(n_kb) * 128ul;

    for (uint kb = sg; kb < n_kb; kb += 4u) {
        device const float* km = k_mean_hm + km_head + ulong(kb) * 128ul;
        uint d = lane * 4u;
        float dot = fma(s_q[d + 0u], km[d + 0u],
                    fma(s_q[d + 1u], km[d + 1u],
                    fma(s_q[d + 2u], km[d + 2u],
                        s_q[d + 3u] * km[d + 3u])));
        dot = simd_sum(dot);
        if (lane == 0u) {
            s_scores[kb] = dot;
            bool mand = (kb >= img_k_blocks)
                     || (kb < sink_protect_blocks)
                     || (kb >= f_lo && kb <= f_hi);
            s_mand[kb] = mand ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lmin = INFINITY;
    float lmax = -INFINITY;
    uint lmand = 0u;
    for (uint kb = tid; kb < n_kb; kb += 128u) {
        if (s_mand[kb] != 0u) {
            lmand += 1u;
        } else {
            float v = s_scores[kb];
            lmin = min(lmin, v);
            lmax = max(lmax, v);
        }
    }
    lmin = simd_min(lmin);
    lmax = simd_max(lmax);
    lmand = simd_sum(lmand);
    if (lane == 0u) {
        s_rmin[sg] = lmin;
        s_rmax[sg] = lmax;
        s_rcnt[sg] = lmand;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mand_cnt = (s_rcnt[0] + s_rcnt[1]) + (s_rcnt[2] + s_rcnt[3]);
    uint eff_target = min(min(target_k, n_kb), max_k);
    ulong list_off = (ulong(h) * ulong(n_qb) + ulong(qb)) * ulong(max_k);
    device ushort* dst_list = active_k_blocks + list_off;

    if (eff_target >= n_kb) {
        for (uint kb = tid; kb < n_kb; kb += 128u) {
            dst_list[kb] = ushort(kb);
        }
        if (tid == 0u) {
            active_k_counts[ulong(h) * ulong(n_qb) + ulong(qb)] = ushort(n_kb);
        }
        return;
    }

    float lo = min(min(s_rmin[0], s_rmin[1]), min(s_rmin[2], s_rmin[3]));
    float hi = max(max(s_rmax[0], s_rmax[1]), max(s_rmax[2], s_rmax[3]));
    uint rem_budget = (eff_target > mand_cnt) ? (eff_target - mand_cnt) : 0u;

    if (rem_budget > 0u && hi > lo) {
        for (uint iter = 0u; iter < 7u; ++iter) {
            float mid = 0.5f * (lo + hi);
            uint cnt = 0u;
            for (uint kb = tid; kb < n_kb; kb += 128u) {
                if (s_mand[kb] == 0u && s_scores[kb] >= mid) cnt += 1u;
            }
            cnt = simd_sum(cnt);
            if (lane == 0u) s_rcnt[sg] = cnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tot = (s_rcnt[0] + s_rcnt[1]) + (s_rcnt[2] + s_rcnt[3]);
            if (tot >= rem_budget) {
                lo = mid;
            } else {
                hi = mid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Two-class threshold: strictly above `strict_thresh` always kept; boundary ties `[lo, strict_thresh)`
    // capped strictly to `tie_budget` so clustered or constant scores never overshoot `eff_target`.
    float strict_thresh = (rem_budget > 0u && hi > lo) ? hi : INFINITY;
    float tie_lo = (rem_budget > 0u) ? lo : INFINITY;

    uint strict_cnt = 0u;
    for (uint kb = tid; kb < n_kb; kb += 128u) {
        if (s_mand[kb] == 0u && s_scores[kb] >= strict_thresh) strict_cnt += 1u;
    }
    strict_cnt = simd_sum(strict_cnt);
    if (lane == 0u) s_rcnt[sg] = strict_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot_strict = (s_rcnt[0] + s_rcnt[1]) + (s_rcnt[2] + s_rcnt[3]);
    uint tie_budget = (rem_budget > tot_strict) ? (rem_budget - tot_strict) : 0u;

    // Assign per-warp tie quotas cleanly so total emitted non-mandatory blocks <= `rem_budget`.
    uint chunk = (n_kb + 3u) >> 2;
    uint w_start = sg * chunk;
    uint w_end = min(w_start + chunk, n_kb);

    uint w_tie_avail = 0u;
    for (uint base = w_start; base < w_end; base += 32u) {
        uint kb = base + lane;
        bool is_tie = (kb < w_end) && (s_mand[kb] == 0u)
            && (s_scores[kb] >= tie_lo) && (s_scores[kb] < strict_thresh);
        w_tie_avail += popcount(simd_or(is_tie ? (1u << lane) : 0u));
    }
    if (lane == 0u) s_rcnt[sg] = w_tie_avail;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint rem_t = tie_budget;
        for (uint w = 0u; w < 4u; ++w) {
            uint take = min(s_rcnt[w], rem_t);
            s_wbase[w] = take;
            rem_t -= take;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint w_tie_quota = s_wbase[sg];

    uint w_cnt = 0u;
    uint tie_used = 0u;
    for (uint base = w_start; base < w_end; base += 32u) {
        uint kb = base + lane;
        bool base_keep = (kb < w_end) && (s_mand[kb] != 0u || s_scores[kb] >= strict_thresh);
        bool is_tie = (kb < w_end) && (s_mand[kb] == 0u)
            && (s_scores[kb] >= tie_lo) && (s_scores[kb] < strict_thresh);
        uint tie_mask = simd_or(is_tie ? (1u << lane) : 0u);
        uint tie_rank = popcount(tie_mask & ((1u << lane) - 1u));
        bool keep = base_keep || (is_tie && (tie_used + tie_rank < w_tie_quota));
        tie_used += popcount(tie_mask);
        w_cnt += popcount(simd_or(keep ? (1u << lane) : 0u));
    }
    if (lane == 0u) s_rcnt[sg] = w_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint w = 0u; w < 4u; ++w) {
            s_wbase[w] = acc;
            acc += s_rcnt[w];
        }
        active_k_counts[ulong(h) * ulong(n_qb) + ulong(qb)] = ushort(min(acc, max_k));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cursor = s_wbase[sg];
    tie_used = 0u;
    for (uint base = w_start; base < w_end; base += 32u) {
        uint kb = base + lane;
        bool base_keep = (kb < w_end) && (s_mand[kb] != 0u || s_scores[kb] >= strict_thresh);
        bool is_tie = (kb < w_end) && (s_mand[kb] == 0u)
            && (s_scores[kb] >= tie_lo) && (s_scores[kb] < strict_thresh);
        uint tie_mask = simd_or(is_tie ? (1u << lane) : 0u);
        uint tie_rank = popcount(tie_mask & ((1u << lane) - 1u));
        bool keep = base_keep || (is_tie && (tie_used + tie_rank < w_tie_quota));
        tie_used += popcount(tie_mask);
        uint mask = simd_or(keep ? (1u << lane) : 0u);
        if (keep) {
            uint rank = popcount(mask & ((1u << lane) - 1u));
            uint pos = cursor + rank;
            if (pos < max_k) {
                dst_list[pos] = ushort(kb);
            }
        }
        cursor += popcount(mask);
    }
}
