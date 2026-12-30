// MovieRoll MMDiT, Qwen2.5-VL-7B, and HunyuanVideo-1.5 32ch Causal 3D VAE CUDA kernels
// (`clade:RFC-170`, `clade:DES-578`).

__device__ __forceinline__ float mr_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float mr_gelu_tanh_f32(float x) {
    const float k = 0.7978845608028654f;
    float inner = k * (x + 0.044715f * x * x * x);
    if (inner > 10.0f) inner = 10.0f;
    if (inner < -10.0f) inner = -10.0f;
    return 0.5f * x * (1.0f + tanhf(inner));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_adaln_modulate_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* shift,
    const bf16_t* scale,
    bf16_t* out,
    uint dim,
    uint tpf,
    float eps
) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(dim);
    const ulong fbase = static_cast<ulong>(row / tpf) * static_cast<ulong>(dim);

    float lsum = 0.0f;
    float lsq = 0.0f;
    for (uint c = tid; c < dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]);
        lsum += v;
        lsq = fmaf(v, v, lsq);
    }
    lsum = simd_sum(lsum);
    lsq = simd_sum(lsq);
    if (lane == 0u) {
        s_sum[warp] = lsum;
        s_sq[warp] = lsq;
    }
    __syncthreads();
    if (tid == 0u) {
        float mean = 0.0f;
        float sq = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            mean += s_sum[i];
            sq += s_sq[i];
        }
        mean /= static_cast<float>(dim);
        float var = fmaxf(sq / static_cast<float>(dim) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float inv_std = s_sq[0];
    for (uint c = tid; c < dim; c += 256u) {
        float n = (bf16_to_f32(x[base + c]) - mean) * inv_std;
        float sc = bf16_to_f32(scale[fbase + c]);
        float sh = bf16_to_f32(shift[fbase + c]);
        out[base + c] = f32_to_bf16(fmaf(n, 1.0f + sc, sh));
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_gate_residual_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* res,
    const bf16_t* upd,
    const bf16_t* gate,
    bf16_t* out,
    uint total,
    uint dim,
    uint tpf
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint row = gid / dim;
    const uint col = gid - row * dim;
    const uint frame = row / tpf;
    float r = bf16_to_f32(res[gid]);
    float u = bf16_to_f32(upd[gid]);
    float g = bf16_to_f32(gate[static_cast<ulong>(frame) * static_cast<ulong>(dim) + col]);
    out[gid] = f32_to_bf16(fmaf(u, g, r));
}

TENSA_KERNEL_BOUNDS(128, 4) mr_rmsnorm_head_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* out,
    uint head_dim,
    float eps
) {
    __shared__ float s_sq[4];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(head_dim);

    float lsq = 0.0f;
    for (uint c = tid; c < head_dim; c += 128u) {
        float v = bf16_to_f32(x[base + c]);
        lsq = fmaf(v, v, lsq);
    }
    lsq = simd_sum(lsq);
    if (lane == 0u) s_sq[warp] = lsq;
    __syncthreads();
    if (tid == 0u) {
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        s_sq[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sq[0];
    for (uint c = tid; c < head_dim; c += 128u) {
        float v = bf16_to_f32(x[base + c]);
        float w = bf16_to_f32(weight[c]);
        out[base + c] = f32_to_bf16(v * inv_rms * w);
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_rope_3d_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* cos_tbl,
    const float* sin_tbl,
    bf16_t* out,
    uint num_tokens,
    uint heads_num,
    uint head_dim
) {
    const uint half_d = head_dim >> 1;
    const uint total = num_tokens * heads_num * half_d;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint d = gid % half_d;
    const uint rem = gid / half_d;
    const uint h = rem % heads_num;
    const uint t = rem / heads_num;

    const ulong elem = (static_cast<ulong>(t) * heads_num + h) * head_dim + static_cast<ulong>(d * 2u);
    float x0 = bf16_to_f32(x[elem]);
    float x1 = bf16_to_f32(x[elem + 1u]);
    const ulong r_idx = static_cast<ulong>(t) * half_d + d;
    float c = cos_tbl[r_idx];
    float s = sin_tbl[r_idx];
    out[elem] = f32_to_bf16(x0 * c - x1 * s);
    out[elem + 1u] = f32_to_bf16(x0 * s + x1 * c);
}

TENSA_KERNEL_BOUNDS(256, 4) mr_gelu_tanh_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* out,
    uint total
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    out[gid] = f32_to_bf16(mr_gelu_tanh_f32(bf16_to_f32(x[gid])));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_i8_rowwise_bf16(
    TENSA_GRID_PARAM,
    const signed char* w_i8,
    const float* scales,
    bf16_t* out_bf16,
    uint rows,
    uint cols
) {
    const ulong total = static_cast<ulong>(rows) * static_cast<ulong>(cols);
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / cols);
    out_bf16[gid] = f32_to_bf16(static_cast<float>(w_i8[gid]) * scales[r]);
}

TENSA_KERNEL_BOUNDS(256, 4) mr_quantize_rowwise_i8(
    TENSA_GRID_PARAM,
    const bf16_t* x_bf16,
    signed char* out_i8,
    float* out_scales,
    uint cols
) {
    __shared__ float s_max[8];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * cols;

    float lmax = 0.0f;
    for (uint c = tid; c < cols; c += 256u) {
        float v = fabsf(bf16_to_f32(x_bf16[base + c]));
        if (v > lmax) lmax = v;
    }
    lmax = simd_max(lmax);
    if (lane == 0u) s_max[warp] = lmax;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            if (s_max[i] > m) m = s_max[i];
        }
        s_max[0] = (m <= 1e-12f) ? 0.0f : (m / 127.0f);
        out_scales[row] = s_max[0];
    }
    __syncthreads();
    const float sc = s_max[0];
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (uint c = tid; c < cols; c += 256u) {
        float q = rintf(bf16_to_f32(x_bf16[base + c]) * inv);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        out_i8[base + c] = static_cast<signed char>(static_cast<int>(q));
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_i32_to_bf16_epilogue(
    TENSA_GRID_PARAM,
    const int* acc_i32,
    const float* x_scales,
    const float* w_scales,
    const bf16_t* bias,
    bf16_t* out_bf16,
    uint rows,
    uint cols,
    uint has_bias
) {
    const ulong total = static_cast<ulong>(rows) * cols;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / cols);
    const uint c = static_cast<uint>(gid - static_cast<ulong>(r) * cols);
    float val = static_cast<float>(acc_i32[gid]) * (x_scales[r] * w_scales[c]);
    if (has_bias != 0u) val += bf16_to_f32(bias[c]);
    out_bf16[gid] = f32_to_bf16(val);
}

TENSA_KERNEL_BOUNDS(128, 4) mr_sdpa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    uint q_len,
    uint k_len,
    uint heads_num,
    uint head_dim,
    float scale
) {
    const uint qi = threadgroup_position_in_grid().x;
    const uint h = threadgroup_position_in_grid().y;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    if (qi >= q_len || h >= heads_num) return;

    const ulong hidden = static_cast<ulong>(heads_num) * head_dim;
    const ulong q_base = static_cast<ulong>(qi) * hidden + static_cast<ulong>(h) * head_dim;
    __shared__ float s_q[128];
    __shared__ float s_dot[4];
    if (tid < head_dim) s_q[tid] = bf16_to_f32(q[q_base + tid]);
    __syncthreads();

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (uint ki = 0u; ki < k_len; ++ki) {
        const ulong kv_base = static_cast<ulong>(ki) * hidden + static_cast<ulong>(h) * head_dim;
        float prod = (tid < head_dim) ? (s_q[tid] * bf16_to_f32(k[kv_base + tid])) : 0.0f;
        float wsum = simd_sum(prod);
        if (lane == 0u) s_dot[warp] = wsum;
        __syncthreads();
        float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        __syncthreads();
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        float vv = (tid < head_dim) ? bf16_to_f32(v[kv_base + tid]) : 0.0f;
        acc = fmaf(acc, alpha, p * vv);
        m_i = m_new;
    }
    if (tid < head_dim) out[q_base + tid] = f32_to_bf16(acc / fmaxf(l_i, 1e-20f));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_rope_1d_qwen_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    uint seq_len,
    uint heads,
    uint head_dim,
    float rope_theta
) {
    const uint half_d = head_dim >> 1;
    const uint total = seq_len * heads * half_d;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint d = gid % half_d;
    const uint rem = gid / half_d;
    const uint h = rem % heads;
    const uint pos = rem / heads;

    float inv_freq = powf(rope_theta, -static_cast<float>(2u * d) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * inv_freq;
    float c = cosf(angle);
    float s = sinf(angle);
    const ulong base = (static_cast<ulong>(pos) * heads + h) * head_dim;
    float x0 = bf16_to_f32(x[base + d]);
    float x1 = bf16_to_f32(x[base + d + half_d]);
    x[base + d] = f32_to_bf16(x0 * c - x1 * s);
    x[base + d + half_d] = f32_to_bf16(x0 * s + x1 * c);
}

TENSA_KERNEL_BOUNDS(128, 4) mr_causal_gqa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    uint seq_len,
    uint q_heads,
    uint kv_heads,
    uint head_dim,
    float scale
) {
    const uint qi = threadgroup_position_in_grid().x;
    const uint qh = threadgroup_position_in_grid().y;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    if (qi >= seq_len || qh >= q_heads) return;
    const uint kvh = qh / (q_heads / kv_heads);

    const ulong q_hidden = static_cast<ulong>(q_heads) * head_dim;
    const ulong kv_hidden = static_cast<ulong>(kv_heads) * head_dim;
    const ulong q_base = static_cast<ulong>(qi) * q_hidden + static_cast<ulong>(qh) * head_dim;
    __shared__ float s_q[128];
    __shared__ float s_dot[4];
    if (tid < head_dim) s_q[tid] = bf16_to_f32(q[q_base + tid]);
    __syncthreads();

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (uint ki = 0u; ki <= qi; ++ki) {
        const ulong kv_base = static_cast<ulong>(ki) * kv_hidden + static_cast<ulong>(kvh) * head_dim;
        float prod = (tid < head_dim) ? (s_q[tid] * bf16_to_f32(k[kv_base + tid])) : 0.0f;
        float wsum = simd_sum(prod);
        if (lane == 0u) s_dot[warp] = wsum;
        __syncthreads();
        float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        __syncthreads();
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        float vv = (tid < head_dim) ? bf16_to_f32(v[kv_base + tid]) : 0.0f;
        acc = fmaf(acc, alpha, p * vv);
        m_i = m_new;
    }
    if (tid < head_dim) out[q_base + tid] = f32_to_bf16(acc / fmaxf(l_i, 1e-20f));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* gamma,
    bf16_t* out,
    uint c_dim,
    uint apply_swish
) {
    __shared__ float s_sq[8];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * c_dim;

    float lsq = 0.0f;
    for (uint c = tid; c < c_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]);
        lsq = fmaf(v, v, lsq);
    }
    lsq = simd_sum(lsq);
    if (lane == 0u) s_sq[warp] = lsq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += s_sq[i];
        s_sq[0] = rsqrtf(fmaxf(tot / static_cast<float>(c_dim), 1e-12f));
    }
    __syncthreads();
    const float inv_rms = s_sq[0];
    for (uint c = tid; c < c_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]) * inv_rms * bf16_to_f32(gamma[c]);
        if (apply_swish != 0u) v = mr_silu_f32(v);
        out[base + c] = f32_to_bf16(v);
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_im2col_causal_3d_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* cache,
    bf16_t* cols,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint cache_t,
    uint row_start,
    uint tile_rows
) {
    const ulong row_stride = static_cast<ulong>(27u) * c_in;
    const ulong total = static_cast<ulong>(tile_rows) * row_stride;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;

    const ulong local_row = gid / row_stride;
    const ulong out_row = static_cast<ulong>(row_start) + local_row;
    const uint col_idx = static_cast<uint>(gid - local_row * row_stride);
    const uint c = col_idx % c_in;
    const uint k_idx = col_idx / c_in;
    const uint kw = k_idx % 3u;
    const uint kh = (k_idx / 3u) % 3u;
    const uint kt = k_idx / 9u;

    const uint ow = static_cast<uint>(out_row % w_in);
    const ulong rem = out_row / w_in;
    const uint oh = static_cast<uint>(rem % h_in);
    const uint ot = static_cast<uint>(rem / h_in);

    int ih = static_cast<int>(oh) + static_cast<int>(kh) - 1;
    if (ih < 0) ih = 0;
    if (ih >= static_cast<int>(h_in)) ih = static_cast<int>(h_in) - 1;
    int iw = static_cast<int>(ow) + static_cast<int>(kw) - 1;
    if (iw < 0) iw = 0;
    if (iw >= static_cast<int>(w_in)) iw = static_cast<int>(w_in) - 1;
    const int it = static_cast<int>(ot) + static_cast<int>(kt) - 2;

    bf16_t val;
    if (it < 0) {
        if (cache_t > 0u) {
            int ct = static_cast<int>(cache_t) + it;
            if (ct < 0) ct = 0;
            if (ct >= static_cast<int>(cache_t)) ct = static_cast<int>(cache_t) - 1;
            const ulong idx = ((static_cast<ulong>(ct) * h_in + ih) * w_in + iw) * c_in + c;
            val = cache[idx];
        } else {
            const ulong idx = (static_cast<ulong>(ih) * w_in + iw) * c_in + c;
            val = x[idx];
        }
    } else {
        const uint ut = (static_cast<uint>(it) < t_in) ? static_cast<uint>(it) : (t_in - 1u);
        const ulong idx = ((static_cast<ulong>(ut) * h_in + ih) * w_in + iw) * c_in + c;
        val = x[idx];
    }
    cols[gid] = val;
}

TENSA_KERNEL_BOUNDS(128, 4) mr_sdpa_bias_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const float* bias,
    bf16_t* out,
    uint q_len,
    uint k_len,
    uint heads_num,
    uint head_dim,
    float scale
) {
    const uint qi = threadgroup_position_in_grid().x;
    const uint h = threadgroup_position_in_grid().y;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    if (qi >= q_len || h >= heads_num) return;

    const ulong hidden = static_cast<ulong>(heads_num) * head_dim;
    const ulong q_base = static_cast<ulong>(qi) * hidden + static_cast<ulong>(h) * head_dim;
    const ulong bias_row = (static_cast<ulong>(h) * q_len + qi) * k_len;
    __shared__ float s_q[128];
    __shared__ float s_dot[4];
    if (tid < head_dim) s_q[tid] = bf16_to_f32(q[q_base + tid]);
    __syncthreads();

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (uint ki = 0u; ki < k_len; ++ki) {
        const ulong kv_base = static_cast<ulong>(ki) * hidden + static_cast<ulong>(h) * head_dim;
        float prod = (tid < head_dim) ? (s_q[tid] * bf16_to_f32(k[kv_base + tid])) : 0.0f;
        float wsum = simd_sum(prod);
        if (lane == 0u) s_dot[warp] = wsum;
        __syncthreads();
        float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale + bias[bias_row + ki];
        __syncthreads();
        if (isinf(score) && score < 0.0f) continue;
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        float vv = (tid < head_dim) ? bf16_to_f32(v[kv_base + tid]) : 0.0f;
        acc = fmaf(acc, alpha, p * vv);
        m_i = m_new;
    }
    if (tid < head_dim) out[q_base + tid] = f32_to_bf16(acc / fmaxf(l_i, 1e-20f));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_geglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    uint total
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    out[gid] = f32_to_bf16(mr_gelu_tanh_f32(bf16_to_f32(gate[gid])) * bf16_to_f32(up[gid]));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_add_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* out,
    uint total
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    out[gid] = f32_to_bf16(bf16_to_f32(a[gid]) + bf16_to_f32(b[gid]));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_copy_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint total
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    dst[gid] = src[gid];
}

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_repeat_add_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* conv_out,
    const bf16_t* x_in,
    bf16_t* out,
    uint total_out,
    uint c_out,
    uint c_in
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_out) return;
    const uint row = gid / c_out;
    const uint c = gid - row * c_out;
    const uint rep = (c_in > 0u && c_out >= c_in) ? (c_out / c_in) : 1u;
    uint src_c = c / rep;
    if (src_c >= c_in) src_c = c_in - 1u;
    float v = bf16_to_f32(conv_out[gid]) + bf16_to_f32(x_in[static_cast<ulong>(row) * c_in + src_c]);
    out[gid] = f32_to_bf16(v);
}

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_upsample_dcae_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* conv_out,
    const bf16_t* x_in,
    bf16_t* out,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint c_out,
    uint ft,
    uint drop_first,
    uint add_shortcut
) {
    const uint t_out = t_in * ft - drop_first;
    const uint h_out = h_in * 2u;
    const uint w_out = w_in * 2u;
    const ulong total = static_cast<ulong>(t_out) * h_out * w_out * c_out;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;

    const uint oc = static_cast<uint>(gid % c_out);
    ulong rem = gid / c_out;
    const uint ow = static_cast<uint>(rem % w_out);
    rem /= w_out;
    const uint oh = static_cast<uint>(rem % h_out);
    const uint ot = static_cast<uint>(rem / h_out);

    uint it;
    uint pt;
    const bool first_frame_special = (drop_first != 0u) && (ot == 0u);
    if (first_frame_special) {
        it = 0u;
        pt = 0u;
    } else {
        const uint raw_t = ot + drop_first;
        it = raw_t / ft;
        pt = raw_t % ft;
    }
    const uint ih = oh >> 1;
    const uint ph = oh & 1u;
    const uint iw = ow >> 1;
    const uint pw = ow & 1u;

    const uint conv_ch = c_out * ft * 4u;
    const uint flat_c = ((pt * 2u + ph) * 2u + pw) * c_out + oc;
    const ulong in_pos = (static_cast<ulong>(it) * h_in + ih) * w_in + iw;
    float val = bf16_to_f32(conv_out[in_pos * conv_ch + flat_c]);
    if (add_shortcut != 0u) {
        const uint eff_ft = first_frame_special ? 1u : ft;
        const uint factor = eff_ft * 4u;
        const uint sub_c = (c_in >= factor) ? (c_in / factor) : 1u;
        const uint rep = (c_out >= sub_c) ? (c_out / sub_c) : 1u;
        const uint sub_idx = (pt * 2u + ph) * 2u + pw;
        uint src_c = sub_idx * sub_c + (oc / rep);
        if (src_c >= c_in) src_c = c_in - 1u;
        val += bf16_to_f32(x_in[in_pos * c_in + src_c]);
    }
    out[gid] = f32_to_bf16(val);
}

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_downsample_2d_shortcut_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* conv_out,
    const bf16_t* x_in,
    bf16_t* out,
    uint h_in,
    uint w_in,
    uint c_in,
    uint conv_c,
    uint c_out,
    uint add_shortcut
) {
    const uint h_out = h_in / 2u;
    const uint w_out = w_in / 2u;
    const ulong total = static_cast<ulong>(h_out) * w_out * c_out;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;

    const uint oc = static_cast<uint>(gid % c_out);
    ulong rem = gid / c_out;
    const uint ow = static_cast<uint>(rem % w_out);
    const uint oh = static_cast<uint>(rem / w_out);

    const uint spatial_c = 4u * conv_c;
    const uint sc_oc = (spatial_c > 0u) ? (oc % spatial_c) : 0u;
    const uint sub = (conv_c > 0u) ? (sc_oc / conv_c) : 0u;
    const uint cc = sc_oc - sub * conv_c;
    const uint ph = sub >> 1;
    const uint pw = sub & 1u;
    const ulong conv_pos =
        (static_cast<ulong>(oh * 2u + ph) * w_in + (ow * 2u + pw)) * conv_c + cc;
    float val = bf16_to_f32(conv_out[conv_pos]);

    if (add_shortcut != 0u) {
        const uint unshuf_ch = c_in * 4u;
        const uint group_sz = (c_out > 0u && unshuf_ch >= c_out) ? (unshuf_ch / c_out) : 1u;
        float acc = 0.0f;
        for (uint g = 0u; g < group_sz; ++g) {
            const uint flat = oc * group_sz + g;
            const uint x_sub = (c_in > 0u) ? (flat / c_in) : 0u;
            const uint ci = flat - x_sub * c_in;
            const uint xph = (x_sub >> 1) & 1u;
            const uint xpw = x_sub & 1u;
            const ulong idx =
                (static_cast<ulong>(oh * 2u + xph) * w_in + (ow * 2u + xpw)) * c_in + ci;
            acc += bf16_to_f32(x_in[idx]);
        }
        val += acc / static_cast<float>(group_sz);
    }
    out[gid] = f32_to_bf16(val);
}

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_causal_attn_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    uint t_q,
    uint t_k,
    uint hw,
    uint c_dim,
    float scale
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const uint tq = row / hw;
    if (tq >= t_q) return;
    const uint hist_t = (t_k >= t_q) ? (t_k - t_q) : 0u;
    uint max_k_rows = (hist_t + tq + 1u) * hw;
    if (max_k_rows > t_k * hw) max_k_rows = t_k * hw;

    __shared__ float s_dot[8];
    const ulong q_base = static_cast<ulong>(row) * c_dim;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint r = 0u; r < 4u; ++r) {
        const uint c = tid + r * 256u;
        if (c < c_dim) q_reg[r] = bf16_to_f32(q[q_base + c]);
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    for (uint kr = 0u; kr < max_k_rows; ++kr) {
        const ulong kv_base = static_cast<ulong>(kr) * c_dim;
        float prod = 0.0f;
        for (uint r = 0u; r < 4u; ++r) {
            const uint c = tid + r * 256u;
            if (c < c_dim) prod = fmaf(q_reg[r], bf16_to_f32(k[kv_base + c]), prod);
        }
        float wsum = simd_sum(prod);
        if (lane == 0u) s_dot[warp] = wsum;
        __syncthreads();
        float dot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) dot += s_dot[i];
        __syncthreads();
        float score = dot * scale;
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        for (uint r = 0u; r < 4u; ++r) {
            const uint c = tid + r * 256u;
            if (c < c_dim) {
                acc[r] = fmaf(acc[r], alpha, p * bf16_to_f32(v[kv_base + c]));
            }
        }
        m_i = m_new;
    }

    const float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
    for (uint r = 0u; r < 4u; ++r) {
        const uint c = tid + r * 256u;
        if (c < c_dim) out[q_base + c] = f32_to_bf16(acc[r] * inv_l);
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_im2col_causal_3d_vec8_bf16(
    TENSA_GRID_PARAM,
    const uint4* x,
    const uint4* cache,
    uint4* cols,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint cache_t,
    uint row_start,
    uint tile_rows
) {
    const uint c8 = c_in >> 3;
    const ulong row_stride8 = static_cast<ulong>(27u) * c8;
    const ulong total8 = static_cast<ulong>(tile_rows) * row_stride8;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total8) return;

    const ulong local_row = gid / row_stride8;
    const ulong out_row = static_cast<ulong>(row_start) + local_row;
    const uint col8 = static_cast<uint>(gid - local_row * row_stride8);
    const uint c = col8 % c8;
    const uint k_idx = col8 / c8;
    const uint kw = k_idx % 3u;
    const uint kh = (k_idx / 3u) % 3u;
    const uint kt = k_idx / 9u;

    const uint ow = static_cast<uint>(out_row % w_in);
    const ulong rem = out_row / w_in;
    const uint oh = static_cast<uint>(rem % h_in);
    const uint ot = static_cast<uint>(rem / h_in);

    int ih = static_cast<int>(oh) + static_cast<int>(kh) - 1;
    if (ih < 0) ih = 0;
    if (ih >= static_cast<int>(h_in)) ih = static_cast<int>(h_in) - 1;
    int iw = static_cast<int>(ow) + static_cast<int>(kw) - 1;
    if (iw < 0) iw = 0;
    if (iw >= static_cast<int>(w_in)) iw = static_cast<int>(w_in) - 1;
    const int it = static_cast<int>(ot) + static_cast<int>(kt) - 2;

    if (it < 0) {
        if (cache_t > 0u) {
            int ct = static_cast<int>(cache_t) + it;
            if (ct < 0) ct = 0;
            if (ct >= static_cast<int>(cache_t)) ct = static_cast<int>(cache_t) - 1;
            const ulong idx8 = ((static_cast<ulong>(ct) * h_in + ih) * w_in + iw) * c8 + c;
            cols[gid] = cache[idx8];
        } else {
            const ulong idx8 = (static_cast<ulong>(ih) * w_in + iw) * c8 + c;
            cols[gid] = x[idx8];
        }
    } else {
        const uint ut = (static_cast<uint>(it) < t_in) ? static_cast<uint>(it) : (t_in - 1u);
        const ulong idx8 = ((static_cast<ulong>(ut) * h_in + ih) * w_in + iw) * c8 + c;
        cols[gid] = x[idx8];
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_layernorm_affine_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* out,
    uint dim,
    float eps
) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * dim;

    float lsum = 0.0f;
    float lsq = 0.0f;
    for (uint c = tid; c < dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]);
        lsum += v;
        lsq = fmaf(v, v, lsq);
    }
    lsum = simd_sum(lsum);
    lsq = simd_sum(lsq);
    if (lane == 0u) {
        s_sum[warp] = lsum;
        s_sq[warp] = lsq;
    }
    __syncthreads();
    if (tid == 0u) {
        float mean = 0.0f;
        float sq = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            mean += s_sum[i];
            sq += s_sq[i];
        }
        mean /= static_cast<float>(dim);
        const float var = fmaxf(sq / static_cast<float>(dim) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float inv_std = s_sq[0];
    for (uint c = tid; c < dim; c += 256u) {
        const float n = (bf16_to_f32(x[base + c]) - mean) * inv_std;
        const float w = bf16_to_f32(weight[c]);
        const float b = bf16_to_f32(bias[c]);
        out[base + c] = f32_to_bf16(fmaf(n, w, b));
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_add_row_bias_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* row_bias,
    bf16_t* out,
    uint total,
    uint dim
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint col = gid % dim;
    out[gid] = f32_to_bf16(bf16_to_f32(x[gid]) + bf16_to_f32(row_bias[col]));
}
