// MovieRoll MMDiT, Qwen2.5-VL-7B, and HunyuanVideo-1.5 32ch Causal 3D VAE Metal kernels
// (`clade:RFC-170`, `clade:DES-578`).
#include <metal_stdlib>
using namespace metal;

typedef ushort bf16_t;

static inline float mr_bf16_to_f32(bf16_t v) {
    return as_type<float>(uint(v) << 16);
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
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];
    ulong base = ulong(row) * ulong(dim);
    uint frame = row / tpf;
    ulong fbase = ulong(frame) * ulong(dim);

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
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint row = gid / dim;
    uint col = gid - row * dim;
    uint frame = row / tpf;
    float r = mr_bf16_to_f32(res[gid]);
    float u = mr_bf16_to_f32(upd[gid]);
    float g = mr_bf16_to_f32(gate[ulong(frame) * ulong(dim) + col]);
    out[gid] = mr_f32_to_bf16(fma(u, g, r));
}

/// Per-head RMSNorm over `[rows, head_dim]` in FP32 accumulation.
/// Grid: `(rows, 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void mr_rmsnorm_head_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* weight [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sq[4];
    ulong base = ulong(row) * ulong(head_dim);
    float lsq = 0.0f;
    for (uint c = tid; c < head_dim; c += 128u) {
        float v = mr_bf16_to_f32(x[base + c]);
        lsq = fma(v, v, lsq);
    }
    lsq = simd_sum(lsq);
    if (lane == 0u) s_sq[sg] = lsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        s_sq[0] = rsqrt(tot / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_sq[0];
    for (uint c = tid; c < head_dim; c += 128u) {
        float v = mr_bf16_to_f32(x[base + c]);
        float w = mr_bf16_to_f32(weight[c]);
        out[base + c] = mr_f32_to_bf16(v * inv_rms * w);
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
