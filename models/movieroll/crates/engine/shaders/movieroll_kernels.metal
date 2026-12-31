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

/// Metal 4 NAX Native BF16 FlashAttention-2 (`BQ=64, BK=32, BD=64`, direct device Q/K/V,
/// pure-register cooperative-tensor rescaling with lazy skip). Supports `head_dim <= 128`.
/// Grid: `(heads_num, ceil(q_len / 64), 1)`, Threadgroup: `(128, 1, 1)`.
template <bool CAUSAL>
static inline void mr_fa2_nax_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device bfloat* out,
    uint q_len,
    uint k_len,
    uint q_heads,
    uint kv_heads,
    uint head_dim,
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
    uint q0 = tgid.y * BQ;
    if (qh >= q_heads || q0 >= q_len) return;

    uint kvh = (q_heads == kv_heads) ? qh : (qh / (q_heads / kv_heads));
    size_t q_stride = size_t(q_heads) * size_t(head_dim);
    size_t kv_stride = size_t(kv_heads) * size_t(head_dim);
    int q_rem = int(min(BQ, q_len - q0));
    uint k_end = CAUSAL ? min(k_len, q0 + BQ) : k_len;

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

    for (uint k0 = 0u; k0 < k_end; k0 += BK) {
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
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_need = 0u;
        for (uint r = 0u; r < 16u; ++r) {
            uint row = sg_id * 16u + r;
            uint gq = q0 + row;
            if (gq < q_len) {
                uint gk = k0 + lane;
                bool valid = (lane < uint(k_rem)) && (!CAUSAL || gk <= gq);
                float sc = valid ? (sS[row * BK + lane] * scale) : -INFINITY;
                float tile_max = simd_max(sc);
                float pmax = m_row[r];
                float nmax = max(pmax, tile_max);
                float alpha = (pmax > -INFINITY && nmax > -INFINITY) ? exp(pmax - nmax) : 0.0f;
                float pv = (valid && nmax > -INFINITY) ? exp(sc - nmax) : 0.0f;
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
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u && ((sNeedRescale[0] | sNeedRescale[1] | sNeedRescale[2] | sNeedRescale[3]) != 0u)) {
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    mr_fa2_nax_impl<false>(
        q, k, v, out, q_len, k_len, heads_num, heads_num, head_dim, scale,
        tgid, sg_id, lane, sS, sP, sAlpha, sInvL, sNeedRescale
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
    mr_fa2_nax_impl<true>(
        q, k, v, out, seq_len, seq_len, q_heads, kv_heads, head_dim, scale,
        tgid, sg_id, lane, sS, sP, sAlpha, sInvL, sNeedRescale
    );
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
