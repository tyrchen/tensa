// MovieRoll MMDiT, Qwen2.5-VL-7B, and HunyuanVideo-1.5 32ch Causal 3D VAE CUDA kernels
// (`clade:RFC-170`, `clade:DES-578`).
//
// SM80+ (Ampere/Ada/Hopper/Blackwell SM120) extreme optimization suite:
// - Tensor Core BF16 FlashAttention-2 (`mma.sync.aligned.m16n8k16`, Swizzle<3,3,3> 48 KiB SMEM,
//   double-buffered sV[2], 128-bit cp.async DMA overlap, FA4 Blackwell FMA exp2 + conditional
//   rescaling) for both bidirectional MMDiT SDPA and causal GQA-packed Qwen2.5-VL attention.
// - 128-bit `uint4` single-pass register-cached AdaLN, VAE RMSNorm, and INT8 activation quantizer.
// - Warp-per-head zero-barrier fused Split-QKV + QK-RMSNorm (`mr_split_qkv_qk_norm_bf16`).
// - Vectorized 128-bit `int4`/`float4`/`uint4` INT8 epilogue, gate-residual, GELU, add, copy, and
//   per-row VAE attention softmax for cuBLASLt Tensor Core `mid.attn_1`.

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

__device__ __forceinline__ uint mr_pack_bf16x2_f32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return tensa_f32x2_to_bf16x2(lo, hi);
#else
    return tensa_pack_bf16x2(f32_to_bf16(lo), f32_to_bf16(hi));
#endif
}

__device__ __forceinline__ uint4 mr_pack_bf16x8_f32(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7
) {
    return make_uint4(
        mr_pack_bf16x2_f32(f0, f1),
        mr_pack_bf16x2_f32(f2, f3),
        mr_pack_bf16x2_f32(f4, f5),
        mr_pack_bf16x2_f32(f6, f7)
    );
}

__device__ __forceinline__ void mr_unpack_bf16x8(uint4 v, float (&out)[8]) {
    out[0] = bf16_to_f32(static_cast<ushort>(v.x & 0xFFFFu));
    out[1] = bf16_to_f32(static_cast<ushort>(v.x >> 16));
    out[2] = bf16_to_f32(static_cast<ushort>(v.y & 0xFFFFu));
    out[3] = bf16_to_f32(static_cast<ushort>(v.y >> 16));
    out[4] = bf16_to_f32(static_cast<ushort>(v.z & 0xFFFFu));
    out[5] = bf16_to_f32(static_cast<ushort>(v.z >> 16));
    out[6] = bf16_to_f32(static_cast<ushort>(v.w & 0xFFFFu));
    out[7] = bf16_to_f32(static_cast<ushort>(v.w >> 16));
}

__device__ __forceinline__ void mr_unpack_bf16x4(uint2 v, float& a0, float& a1, float& a2, float& a3) {
    a0 = bf16_to_f32(static_cast<ushort>(v.x & 0xFFFFu));
    a1 = bf16_to_f32(static_cast<ushort>(v.x >> 16));
    a2 = bf16_to_f32(static_cast<ushort>(v.y & 0xFFFFu));
    a3 = bf16_to_f32(static_cast<ushort>(v.y >> 16));
}

__device__ __forceinline__ float mr_block_sum_f32(float v, float* s_red, uint warp, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) s_red[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        const float tot = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = tot;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float mr_block_max_f32(float v, float* s_red, uint warp, uint lane) {
    v = simd_max_f32(v);
    if (lane == 0u) s_red[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        const float m = simd_max_f32((lane < 8u) ? s_red[lane] : -INFINITY);
        if (lane == 0u) s_red[0] = m;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float mr_block_quant_inv_scale(
    float lmax, float inv_qmax, float* s_max, float* out_scales, uint row, uint warp, uint lane
) {
    lmax = simd_max_f32(lmax);
    if (lane == 0u) s_max[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
        const float m = simd_max_f32((lane < 8u) ? s_max[lane] : 0.0f);
        if (lane == 0u) {
            const float sc = (m <= 1e-12f) ? 0.0f : (m * inv_qmax);
            s_max[0] = sc;
            out_scales[row] = sc;
        }
    }
    __syncthreads();
    const float sc = s_max[0];
    return (sc > 0.0f) ? (1.0f / sc) : 0.0f;
}

__device__ __forceinline__ void mr_block_adaln_stats(
    float lsum, float lsq, uint dim, float eps, float* s_sum, float* s_sq, uint warp, uint lane
) {
    lsum = simd_sum(lsum);
    lsq = simd_sum(lsq);
    if (lane == 0u) {
        s_sum[warp] = lsum;
        s_sq[warp] = lsq;
    }
    __syncthreads();
    if (warp == 0u) {
        const float m_tot = simd_sum((lane < 8u) ? s_sum[lane] : 0.0f);
        const float sq_tot = simd_sum((lane < 8u) ? s_sq[lane] : 0.0f);
        if (lane == 0u) {
            const float inv_d = 1.0f / static_cast<float>(dim);
            const float mean = m_tot * inv_d;
            const float var = fmaxf(sq_tot * inv_d - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
}

template <typename T>
__device__ __forceinline__ const T* mr_vae_select_frame(
    const T* x, const T* cache, uint ot, uint kt, uint t_in, uint cache_t, ulong frame_stride
) {
    const int it = static_cast<int>(ot) + static_cast<int>(kt) - 2;
    if (it < 0) {
        if (cache_t > 0u) {
            int ct = static_cast<int>(cache_t) + it;
            if (ct < 0) ct = 0;
            if (ct >= static_cast<int>(cache_t)) ct = static_cast<int>(cache_t) - 1;
            return cache + static_cast<ulong>(ct) * frame_stride;
        }
        return x;
    }
    const uint ut = (static_cast<uint>(it) < t_in) ? static_cast<uint>(it) : (t_in - 1u);
    return x + static_cast<ulong>(ut) * frame_stride;
}

// ============================================================================
// 1. AdaLN Modulation & Gated Residual (128-bit single-pass + strided Mod6)
// ============================================================================

TENSA_KERNEL_BOUNDS(256, 4) mr_adaln_modulate_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ shift,
    const bf16_t* __restrict__ scale,
    bf16_t* __restrict__ out,
    uint dim,
    uint tpf,
    float eps,
    uint mod_stride
) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(dim);
    const ulong fbase = static_cast<ulong>(row / tpf) * static_cast<ulong>(mod_stride);

    const uint d8 = dim >> 3;
    const bool vec8 = ((dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x + base) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(shift + fbase) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(scale + fbase) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(out + base) & 15u) == 0u);

    // Single-pass 128-bit register-cached fast path for `dim <= 2048` (covers MovieRoll H=2048
    // with ZERO second HBM read of `x`!).
    if (vec8 && d8 <= 256u) {
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float lsum = 0.0f;
        float lsq = 0.0f;
        if (tid < d8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + base) + tid);
            mr_unpack_bf16x8(raw, xv);
            lsum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
            lsq = fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], fmaf(xv[3], xv[3],
                  fmaf(xv[4], xv[4], fmaf(xv[5], xv[5], fmaf(xv[6], xv[6], xv[7] * xv[7])))))));
        }
        mr_block_adaln_stats(lsum, lsq, dim, eps, s_sum, s_sq, warp, lane);
        if (tid < d8) {
            const float mean = s_sum[0];
            const float inv_std = s_sq[0];
            float sc[8];
            float sh[8];
            mr_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(scale + fbase) + tid), sc);
            mr_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(shift + fbase) + tid), sh);
            float o[8];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                o[i] = fmaf((xv[i] - mean) * inv_std, 1.0f + sc[i], sh[i]);
            }
            reinterpret_cast<uint4*>(out + base)[tid] =
                mr_pack_bf16x8_f32(o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
        }
        return;
    }

    float lsum = 0.0f;
    float lsq = 0.0f;
    for (uint c = tid; c < dim; c += 256u) {
        float v = bf16_to_f32(__ldg(x + base + c));
        lsum += v;
        lsq = fmaf(v, v, lsq);
    }
    mr_block_adaln_stats(lsum, lsq, dim, eps, s_sum, s_sq, warp, lane);
    const float mean = s_sum[0];
    const float inv_std = s_sq[0];
    for (uint c = tid; c < dim; c += 256u) {
        float n = (bf16_to_f32(__ldg(x + base + c)) - mean) * inv_std;
        float sc = bf16_to_f32(__ldg(scale + fbase + c));
        float sh = bf16_to_f32(__ldg(shift + fbase + c));
        out[base + c] = f32_to_bf16(fmaf(n, 1.0f + sc, sh));
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_gate_residual_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ res,
    const bf16_t* __restrict__ upd,
    const bf16_t* __restrict__ gate,
    bf16_t* __restrict__ out,
    uint total,
    uint dim,
    uint tpf,
    uint mod_stride
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint row = gid / dim;
    const uint col = gid - row * dim;
    const uint frame = row / tpf;
    float r = bf16_to_f32(__ldg(res + gid));
    float u = bf16_to_f32(__ldg(upd + gid));
    float g = bf16_to_f32(__ldg(gate + static_cast<ulong>(frame) * static_cast<ulong>(mod_stride) + col));
    out[gid] = f32_to_bf16(fmaf(u, g, r));
}

// 128-bit vectorized gated residual: grid `(ceil(dim/8 / 256), rows, 1)`, zero integer division.
TENSA_KERNEL_BOUNDS(256, 4) mr_gate_residual_vec8_bf16(
    TENSA_GRID_PARAM,
    const uint4* __restrict__ res,
    const uint4* __restrict__ upd,
    const uint4* __restrict__ gate,
    uint4* __restrict__ out,
    uint rows,
    uint dim8,
    uint tpf,
    uint mod_stride8
) {
    const uint col8 = thread_position_in_grid().x;
    const uint row = threadgroup_position_in_grid().y;
    if (row >= rows || col8 >= dim8) return;
    const ulong idx = static_cast<ulong>(row) * dim8 + col8;
    const ulong gidx = static_cast<ulong>(row / tpf) * mod_stride8 + col8;
    float rv[8], uv[8], gv[8];
    mr_unpack_bf16x8(__ldg(res + idx), rv);
    mr_unpack_bf16x8(__ldg(upd + idx), uv);
    mr_unpack_bf16x8(__ldg(gate + gidx), gv);
    out[idx] = mr_pack_bf16x8_f32(
        fmaf(uv[0], gv[0], rv[0]), fmaf(uv[1], gv[1], rv[1]),
        fmaf(uv[2], gv[2], rv[2]), fmaf(uv[3], gv[3], rv[3]),
        fmaf(uv[4], gv[4], rv[4]), fmaf(uv[5], gv[5], rv[5]),
        fmaf(uv[6], gv[6], rv[6]), fmaf(uv[7], gv[7], rv[7])
    );
}

// ============================================================================
// 2. Warp-per-Head Fused Split-QKV + QK-RMSNorm (zero barrier!)
// ============================================================================

// Fused Split-QKV + per-head QK-RMSNorm from `[tokens, 3*H]` into `(Q, K, V)` `[tokens, H]`.
// 1 warp (32 threads) per `(token, head)`, 4 heads per 128-thread CTA, zero `__syncthreads()`.
TENSA_KERNEL_BOUNDS(128, 4) mr_split_qkv_qk_norm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ q_norm,
    const bf16_t* __restrict__ k_norm,
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_out,
    bf16_t* __restrict__ v_out,
    uint tokens,
    uint heads_num,
    uint head_dim,
    float eps
) {
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const uint th = threadgroup_position_in_grid().x * 4u + warp;
    const uint total_heads = tokens * heads_num;
    if (th >= total_heads) return;

    const uint tok = th / heads_num;
    const uint h = th - tok * heads_num;
    const ulong hidden = static_cast<ulong>(heads_num) * head_dim;
    const ulong in_tok = static_cast<ulong>(tok) * (3ull * hidden);
    const ulong h_off = static_cast<ulong>(h) * head_dim;
    const ulong out_base = static_cast<ulong>(tok) * hidden + h_off;

    const bf16_t* q_src = qkv + in_tok + h_off;
    const bf16_t* k_src = qkv + in_tok + hidden + h_off;
    const bf16_t* v_src = qkv + in_tok + 2ull * hidden + h_off;

    if (head_dim == 128u
        && ((reinterpret_cast<size_t>(q_src) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(k_src) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(v_src) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(q_out + out_base) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(k_out + out_base) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(v_out + out_base) & 7u) == 0u)) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_src) + lane);
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_src) + lane);
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_src) + lane);
        const uint2 qw = __ldg(reinterpret_cast<const uint2*>(q_norm) + lane);
        const uint2 kw = __ldg(reinterpret_cast<const uint2*>(k_norm) + lane);

        float q0, q1, q2, q3, k0, k1, k2, k3, qw0, qw1, qw2, qw3, kw0, kw1, kw2, kw3;
        mr_unpack_bf16x4(qv, q0, q1, q2, q3);
        mr_unpack_bf16x4(kv, k0, k1, k2, k3);
        mr_unpack_bf16x4(qw, qw0, qw1, qw2, qw3);
        mr_unpack_bf16x4(kw, kw0, kw1, kw2, kw3);
        const float q_inv = rsqrtf(simd_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)))) * (1.0f / 128.0f) + eps);
        const float k_inv = rsqrtf(simd_sum(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)))) * (1.0f / 128.0f) + eps);

        reinterpret_cast<uint2*>(q_out + out_base)[lane] = make_uint2(
            mr_pack_bf16x2_f32(q0 * q_inv * qw0, q1 * q_inv * qw1),
            mr_pack_bf16x2_f32(q2 * q_inv * qw2, q3 * q_inv * qw3)
        );
        reinterpret_cast<uint2*>(k_out + out_base)[lane] = make_uint2(
            mr_pack_bf16x2_f32(k0 * k_inv * kw0, k1 * k_inv * kw1),
            mr_pack_bf16x2_f32(k2 * k_inv * kw2, k3 * k_inv * kw3)
        );
        reinterpret_cast<uint2*>(v_out + out_base)[lane] = vv;
        return;
    }

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        const float qf = bf16_to_f32(__ldg(q_src + d));
        const float kf = bf16_to_f32(__ldg(k_src + d));
        q_sq = fmaf(qf, qf, q_sq);
        k_sq = fmaf(kf, kf, k_sq);
    }
    const float q_inv = rsqrtf(simd_sum(q_sq) / static_cast<float>(head_dim) + eps);
    const float k_inv = rsqrtf(simd_sum(k_sq) / static_cast<float>(head_dim) + eps);
    for (uint d = lane; d < head_dim; d += 32u) {
        q_out[out_base + d] = f32_to_bf16(bf16_to_f32(__ldg(q_src + d)) * q_inv * bf16_to_f32(__ldg(q_norm + d)));
        k_out[out_base + d] = f32_to_bf16(bf16_to_f32(__ldg(k_src + d)) * k_inv * bf16_to_f32(__ldg(k_norm + d)));
        v_out[out_base + d] = __ldg(v_src + d);
    }
}

// ============================================================================
// 3. 3D Axial RoPE, GELU, INT8 Dynamic Quantize & Vectorized i32 Epilogue
// ============================================================================

TENSA_KERNEL_BOUNDS(256, 4) mr_rope_3d_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ out,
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

    const ulong pair_idx = (static_cast<ulong>(t) * heads_num + h) * half_d + d;
    const uint raw = __ldg(reinterpret_cast<const uint*>(x) + pair_idx);
    const float x0 = bf16_to_f32(static_cast<ushort>(raw & 0xFFFFu));
    const float x1 = bf16_to_f32(static_cast<ushort>(raw >> 16));
    const ulong r_idx = static_cast<ulong>(t) * half_d + d;
    const float c = __ldg(cos_tbl + r_idx);
    const float s = __ldg(sin_tbl + r_idx);
    reinterpret_cast<uint*>(out)[pair_idx] =
        mr_pack_bf16x2_f32(fmaf(x0, c, -x1 * s), fmaf(x0, s, x1 * c));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_gelu_tanh_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    bf16_t* __restrict__ out,
    uint total
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    out[gid] = f32_to_bf16(mr_gelu_tanh_f32(bf16_to_f32(__ldg(x + gid))));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_gelu_tanh_vec8_bf16(
    TENSA_GRID_PARAM,
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    uint total8
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total8) return;
    float v[8];
    mr_unpack_bf16x8(__ldg(x + gid), v);
    out[gid] = mr_pack_bf16x8_f32(
        mr_gelu_tanh_f32(v[0]), mr_gelu_tanh_f32(v[1]),
        mr_gelu_tanh_f32(v[2]), mr_gelu_tanh_f32(v[3]),
        mr_gelu_tanh_f32(v[4]), mr_gelu_tanh_f32(v[5]),
        mr_gelu_tanh_f32(v[6]), mr_gelu_tanh_f32(v[7])
    );
}

TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_i8_rowwise_bf16(
    TENSA_GRID_PARAM,
    const signed char* __restrict__ w_i8,
    const float* __restrict__ scales,
    bf16_t* __restrict__ out_bf16,
    uint rows,
    uint cols
) {
    const ulong total = static_cast<ulong>(rows) * static_cast<ulong>(cols);
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / cols);
    out_bf16[gid] = f32_to_bf16(static_cast<float>(__ldg(w_i8 + gid)) * __ldg(scales + r));
}

__device__ __forceinline__ uchar mr_quant_f32_to_i8_byte(float v, float inv) {
    float q = rintf(v * inv);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return static_cast<uchar>(static_cast<signed char>(static_cast<int>(q)));
}

__device__ __forceinline__ uint2 mr_pack_i8x8(const float (&v)[8], float inv) {
    const uint lo = static_cast<uint>(mr_quant_f32_to_i8_byte(v[0], inv))
                  | (static_cast<uint>(mr_quant_f32_to_i8_byte(v[1], inv)) << 8)
                  | (static_cast<uint>(mr_quant_f32_to_i8_byte(v[2], inv)) << 16)
                  | (static_cast<uint>(mr_quant_f32_to_i8_byte(v[3], inv)) << 24);
    const uint hi = static_cast<uint>(mr_quant_f32_to_i8_byte(v[4], inv))
                  | (static_cast<uint>(mr_quant_f32_to_i8_byte(v[5], inv)) << 8)
                  | (static_cast<uint>(mr_quant_f32_to_i8_byte(v[6], inv)) << 16)
                  | (static_cast<uint>(mr_quant_f32_to_i8_byte(v[7], inv)) << 24);
    return make_uint2(lo, hi);
}

TENSA_KERNEL_BOUNDS(256, 4) mr_quantize_rowwise_i8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x_bf16,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint cols
) {
    __shared__ float s_max[8];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * cols;

    const uint c8 = cols >> 3;
    const bool vec8 = ((cols & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x_bf16 + base) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(out_i8 + base) & 7u) == 0u);

    // Single-pass 128-bit register-cached fast path for `cols <= 2048` (QKV, proj, fc1: 0 2nd read!).
    if (vec8 && c8 <= 256u) {
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float lmax = 0.0f;
        if (tid < c8) {
            mr_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(x_bf16 + base) + tid), xv);
            lmax = fmaxf(
                fmaxf(fmaxf(fabsf(xv[0]), fabsf(xv[1])), fmaxf(fabsf(xv[2]), fabsf(xv[3]))),
                fmaxf(fmaxf(fabsf(xv[4]), fabsf(xv[5])), fmaxf(fabsf(xv[6]), fabsf(xv[7])))
            );
        }
        const float inv = mr_block_quant_inv_scale(lmax, 1.0f / 127.0f, s_max, out_scales, row, warp, lane);
        if (tid < c8) reinterpret_cast<uint2*>(out_i8 + base)[tid] = mr_pack_i8x8(xv, inv);
        return;
    }

    if (vec8) {
        const uint4* src4 = reinterpret_cast<const uint4*>(x_bf16 + base);
        uint2* dst2 = reinterpret_cast<uint2*>(out_i8 + base);
        float lmax = 0.0f;
        for (uint i = tid; i < c8; i += 256u) {
            float xv[8];
            mr_unpack_bf16x8(__ldg(src4 + i), xv);
            lmax = fmaxf(lmax, fmaxf(
                fmaxf(fmaxf(fabsf(xv[0]), fabsf(xv[1])), fmaxf(fabsf(xv[2]), fabsf(xv[3]))),
                fmaxf(fmaxf(fabsf(xv[4]), fabsf(xv[5])), fmaxf(fabsf(xv[6]), fabsf(xv[7])))
            ));
        }
        const float inv = mr_block_quant_inv_scale(lmax, 1.0f / 127.0f, s_max, out_scales, row, warp, lane);
        for (uint i = tid; i < c8; i += 256u) {
            float xv[8];
            mr_unpack_bf16x8(__ldg(src4 + i), xv);
            dst2[i] = mr_pack_i8x8(xv, inv);
        }
        return;
    }

    float lmax = 0.0f;
    for (uint c = tid; c < cols; c += 256u) {
        lmax = fmaxf(lmax, fabsf(bf16_to_f32(__ldg(x_bf16 + base + c))));
    }
    const float inv = mr_block_quant_inv_scale(lmax, 1.0f / 127.0f, s_max, out_scales, row, warp, lane);
    for (uint c = tid; c < cols; c += 256u) {
        out_i8[base + c] = static_cast<signed char>(mr_quant_f32_to_i8_byte(bf16_to_f32(__ldg(x_bf16 + base + c)), inv));
    }
}

template <typename Acc4T>
__device__ __forceinline__ void mr_unpack_acc4_scaled(
    Acc4T acc, float xs, float4 ws, float& v0, float& v1, float& v2, float& v3
);

template <>
__device__ __forceinline__ void mr_unpack_acc4_scaled<int4>(
    int4 acc, float xs, float4 ws, float& v0, float& v1, float& v2, float& v3
) {
    v0 = static_cast<float>(acc.x) * (xs * ws.x);
    v1 = static_cast<float>(acc.y) * (xs * ws.y);
    v2 = static_cast<float>(acc.z) * (xs * ws.z);
    v3 = static_cast<float>(acc.w) * (xs * ws.w);
}

template <>
__device__ __forceinline__ void mr_unpack_acc4_scaled<uint2>(
    uint2 acc, float xs, float4 ws, float& v0, float& v1, float& v2, float& v3
) {
    mr_unpack_bf16x4(acc, v0, v1, v2, v3);
    v0 *= xs * ws.x;
    v1 *= xs * ws.y;
    v2 *= xs * ws.z;
    v3 *= xs * ws.w;
}

template <typename Acc4T>
static __device__ __forceinline__ void mr_dequant_vec4_epilogue_impl(
    const Acc4T* __restrict__ acc_buf,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    uint2* __restrict__ out_bf16,
    uint rows,
    uint cols4,
    uint has_bias,
    uint c4,
    uint r
) {
    if (r >= rows || c4 >= cols4) return;
    const ulong idx = static_cast<ulong>(r) * cols4 + c4;
    float v0, v1, v2, v3;
    mr_unpack_acc4_scaled<Acc4T>(__ldg(acc_buf + idx), __ldg(x_scales + r), __ldg(w_scales + c4), v0, v1, v2, v3);
    if (has_bias != 0u) {
        float b0, b1, b2, b3;
        mr_unpack_bf16x4(__ldg(bias + c4), b0, b1, b2, b3);
        v0 += b0; v1 += b1; v2 += b2; v3 += b3;
    }
    out_bf16[idx] = make_uint2(mr_pack_bf16x2_f32(v0, v1), mr_pack_bf16x2_f32(v2, v3));
}

TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_i32_to_bf16_epilogue(
    TENSA_GRID_PARAM,
    const int* __restrict__ acc_i32,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    const bf16_t* __restrict__ bias,
    bf16_t* __restrict__ out_bf16,
    uint rows,
    uint cols,
    uint has_bias
) {
    const ulong total = static_cast<ulong>(rows) * cols;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / cols);
    const uint c = static_cast<uint>(gid - static_cast<ulong>(r) * cols);
    float val = static_cast<float>(__ldg(acc_i32 + gid)) * (__ldg(x_scales + r) * __ldg(w_scales + c));
    if (has_bias != 0u) val += bf16_to_f32(__ldg(bias + c));
    out_bf16[gid] = f32_to_bf16(val);
}

// 128-bit `int4`/`float4` -> `uint2` (`bf16x4`) epilogue: 2D grid `(ceil(cols/4 / 256), rows, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_i32_to_bf16_vec4_epilogue(
    TENSA_GRID_PARAM,
    const int4* __restrict__ acc_i32,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    uint2* __restrict__ out_bf16,
    uint rows,
    uint cols4,
    uint has_bias
) {
    mr_dequant_vec4_epilogue_impl<int4>(
        acc_i32, x_scales, w_scales, bias, out_bf16, rows, cols4, has_bias,
        thread_position_in_grid().x, threadgroup_position_in_grid().y
    );
}

// ============================================================================
// 4. SM80+ / Blackwell SM120 Tensor Core BF16 FlashAttention-2
//    - Swizzle<3,3,3> 48 KiB SMEM + double-buffered `sV[2]` (2 barriers/K-tile)
//    - 128-bit `cp.async.cg.shared.global` DMA overlapped with `P @ V` MMA
//    - FA4 Blackwell SM120 software FMA `exp2` + conditional rescaling (TAU=4.0)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ float mr_fa4_exp2f(float x) {
#if __CUDA_ARCH__ >= 1000
    if (isnan(x)) return x;
    if (x <= -126.0f) return 0.0f;
    if (isinf(x)) return x;
    const float xc = fminf(x, 127.0f);
    const float nf = floorf(xc);
    const int n = static_cast<int>(nf);
    const float f = xc - nf;
    const float poly = fmaf(fmaf(fmaf(0.07826797f, f, 0.22630768f), f, 0.69542432f), f, 1.0f);
    const float scale = __int_as_float((n + 127) << 23);
    return scale * poly;
#else
    return tensa_exp2f(x);
#endif
}

template <uint MAX_D>
static __device__ __forceinline__ uint mr_swz_d(uint r, uint c) {
    if constexpr (MAX_D == 128u) {
        return (r << 7) | (((c >> 3) ^ (r & 7u)) << 3) | (c & 7u);
    } else {
        return (r << 6) | (((c >> 3) ^ (r & 7u)) << 3) | (c & 7u);
    }
}

template <uint ROWS, uint MAX_D, uint THREADS>
static __device__ __forceinline__ void mr_fa2_load_swz_async(
    ushort* smem,
    const bf16_t* gmem_base,
    uint row_start,
    uint row_limit,
    uint hd,
    ulong inner_dim,
    uint tid,
    bool vec8_ok
) {
    constexpr uint D8 = MAX_D >> 3;
    if (vec8_ok) {
        const uint hd8 = hd >> 3;
        for (uint idx = tid; idx < ROWS * D8; idx += THREADS) {
            const uint r = idx / D8;
            const uint c8 = idx - r * D8;
            ushort* dst = smem + mr_swz_d<MAX_D>(r, c8 << 3);
            const uint gr = row_start + r;
            if (gr < row_limit && c8 < hd8) {
                tensa_cp_async_16(dst, gmem_base + static_cast<ulong>(gr) * inner_dim + (c8 << 3));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        for (uint idx = tid; idx < ROWS * D8; idx += THREADS) {
            const uint r = idx / D8;
            const uint c8 = idx - r * D8;
            const uint c0 = c8 << 3;
            const uint gr = row_start + r;
            ushort* dst = smem + mr_swz_d<MAX_D>(r, c0);
            if (gr < row_limit) {
                const bf16_t* row = gmem_base + static_cast<ulong>(gr) * inner_dim;
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    dst[j] = (c0 + j < hd) ? __ldg(row + c0 + j) : 0u;
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

// Unified SM80+/SM120 Tensor Core BF16 FlashAttention-2 (`BQ=64, BK=64`) supporting both
// bidirectional MMDiT SDPA (`CAUSAL=false`) and reverse-scheduled causal GQA (`CAUSAL=true`).
template <bool CAUSAL, uint MAX_D, uint BK>
static __device__ __forceinline__ void mr_fa2_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    uint q_len,
    uint k_len,
    uint q_heads,
    uint kv_heads,
    uint hd,
    float scale,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint THREADS = 128u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float FA4_RESCALE_TAU = 4.0f;

    const uint qh = tgid.x;
    const uint num_q_blocks = (q_len + BQ - 1u) / BQ;
    if (qh >= q_heads || tgid.y >= num_q_blocks || k_len == 0u) return;
    const uint q_start = (CAUSAL ? (num_q_blocks - 1u - tgid.y) : tgid.y) * BQ;
    if (q_start >= q_len) return;

    const uint kvh = CAUSAL ? (qh / (q_heads / kv_heads)) : qh;
    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint ldm_b_col = ((lane >> 3) & 1u) * 8u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const ulong q_inner = static_cast<ulong>(q_heads) * hd;
    const ulong kv_inner = static_cast<ulong>(kv_heads) * hd;
    const ulong q_head_off = static_cast<ulong>(qh) * hd;
    const ulong kv_head_off = static_cast<ulong>(kvh) * hd;
    const float scale_log2e = scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= q_len) return 0u;
        const bf16_t* row = q + static_cast<ulong>(gr) * q_inner + q_head_off;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    __shared__ __align__(16) ushort sK[BK * MAX_D];
    __shared__ __align__(16) ushort sV[2][BK * MAX_D];

    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((kv_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_head_off) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_head_off) & 15u) == 0u);

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const uint k_end = CAUSAL ? min(k_len, q_start + BQ) : k_len;
    const uint n_k_blocks = (k_end + BK - 1u) / BK;
    const uint k_lim0 = CAUSAL ? min(k_len, gr0 + 1u) : k_len;
    const uint k_lim1 = CAUSAL ? min(k_len, gr1 + 1u) : k_len;

    if (n_k_blocks > 0u) {
        const uint first_kb = CAUSAL ? (n_k_blocks - 1u) : 0u;
        mr_fa2_load_swz_async<BK, MAX_D, THREADS>(
            sK, k + kv_head_off, first_kb * BK, k_end, hd, kv_inner, tid, vec8_kv);
        tensa_cp_async_commit();
    }

    for (uint step = 0u; step < n_k_blocks; ++step) {
        const uint kb = CAUSAL ? (n_k_blocks - 1u - step) : step;
        const uint k0 = kb * BK;
        const uint cur_v = step & 1u;
        mr_fa2_load_swz_async<BK, MAX_D, THREADS>(
            sV[cur_v], v + kv_head_off, k0, k_end, hd, kv_inner, tid, vec8_kv);
        tensa_cp_async_commit();
        tensa_cp_async_wait<1>();
        __syncthreads();

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_b_col;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ni += 2u) {
                uint bf4[4];
                tensa_ldmatrix_x4(bf4, sK + mr_swz_d<MAX_D>(ni * 8u + ldm_b_row, k_col));
                const uint b0[2] = {bf4[0], bf4[1]};
                const uint b1[2] = {bf4[2], bf4[3]};
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], b0, s_acc[ni]);
                tensa_mma_m16n8k16_bf16(s_acc[ni + 1u], q_frag[dk], b1, s_acc[ni + 1u]);
            }
        }

        const bool full_valid = (k0 + BK <= k_lim0) && (k0 + BK <= k_lim1);
        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            if (full_valid) {
                s_acc[ni][0] *= scale_log2e;
                s_acc[ni][1] *= scale_log2e;
                s_acc[ni][2] *= scale_log2e;
                s_acc[ni][3] *= scale_log2e;
            } else {
                const uint c0 = k0 + ni * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                s_acc[ni][0] = (c0 < k_lim0) ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
                s_acc[ni][1] = (c1 < k_lim0) ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
                s_acc[ni][2] = (c0 < k_lim1) ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
                s_acc[ni][3] = (c1 < k_lim1) ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
            }
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        const bool rescale0 = (m0_blk > -INFINITY) && (m0 == -INFINITY || m0_blk > m0 + FA4_RESCALE_TAU);
        const bool rescale1 = (m1_blk > -INFINITY) && (m1 == -INFINITY || m1_blk > m1 + FA4_RESCALE_TAU);
        const float m0_new = rescale0 ? fmaxf(m0, m0_blk) : m0;
        const float m1_new = rescale1 ? fmaxf(m1, m1_blk) : m1;
        const float alpha0 =
            (rescale0 && m0 > -INFINITY && m0_new > -INFINITY) ? mr_fa4_exp2f(m0 - m0_new) : 1.0f;
        const float alpha1 =
            (rescale1 && m1 > -INFINITY && m1_new > -INFINITY) ? mr_fa4_exp2f(m1 - m1_new) : 1.0f;
        if (step > 0u && ((rescale0 && alpha0 < 1.0f) || (rescale1 && alpha1 < 1.0f))) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        if (rescale0 && m0 > -INFINITY) l0 *= alpha0;
        if (rescale1 && m1 > -INFINITY) l1 *= alpha1;

        const float m0_safe = (m0_new > -INFINITY) ? m0_new : 0.0f;
        const float m1_safe = (m1_new > -INFINITY) ? m1_new : 0.0f;
        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = mr_fa4_exp2f(s_acc[n0][0] - m0_safe);
            const float p01 = mr_fa4_exp2f(s_acc[n0][1] - m0_safe);
            const float p10 = mr_fa4_exp2f(s_acc[n0][2] - m1_safe);
            const float p11 = mr_fa4_exp2f(s_acc[n0][3] - m1_safe);
            const float q00 = mr_fa4_exp2f(s_acc[n1][0] - m0_safe);
            const float q01 = mr_fa4_exp2f(s_acc[n1][1] - m0_safe);
            const float q10 = mr_fa4_exp2f(s_acc[n1][2] - m1_safe);
            const float q11 = mr_fa4_exp2f(s_acc[n1][3] - m1_safe);
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

        tensa_cp_async_wait<0>();
        __syncthreads();

        if (step + 1u < n_k_blocks) {
            const uint next_kb = CAUSAL ? (kb - 1u) : (kb + 1u);
            mr_fa2_load_swz_async<BK, MAX_D, THREADS>(
                sK, k + kv_head_off, next_kb * BK, k_end, hd, kv_inner, tid, vec8_kv);
            tensa_cp_async_commit();
        }

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; nt += 2u) {
                uint bf4[4];
                tensa_ldmatrix_x4_trans(bf4, sV[cur_v] + mr_swz_d<MAX_D>(v_row, nt * 8u + ldm4_c8));
                const uint b0[2] = {bf4[0], bf4[1]};
                const uint b1[2] = {bf4[2], bf4[3]};
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], b0, o_acc[nt]);
                tensa_mma_m16n8k16_bf16(o_acc[nt + 1u], p_frag[kt], b1, o_acc[nt + 1u]);
            }
        }
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < q_len) {
            bf16_t* dst = out + static_cast<ulong>(gr0) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][0] * inv0);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][1] * inv0);
            }
        }
        if (gr1 < q_len) {
            bf16_t* dst = out + static_cast<ulong>(gr1) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][2] * inv1);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][3] * inv1);
            }
        }
    }
}
#endif

TENSA_KERNEL_BOUNDS(128, 2) mr_sdpa_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    uint q_len,
    uint k_len,
    uint heads_num,
    uint head_dim,
    float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mr_fa2_impl<false, 128u, 64u>(
        q, k, v, out, q_len, k_len, heads_num, heads_num, head_dim, scale, threadgroup_position_in_grid());
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) mr_sdpa_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    uint q_len,
    uint k_len,
    uint heads_num,
    uint head_dim,
    float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mr_fa2_impl<false, 64u, 64u>(
        q, k, v, out, q_len, k_len, heads_num, heads_num, head_dim, scale, threadgroup_position_in_grid());
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) mr_causal_gqa_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    uint seq_len,
    uint q_heads,
    uint kv_heads,
    uint head_dim,
    float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mr_fa2_impl<true, 128u, 64u>(
        q, k, v, out, seq_len, seq_len, q_heads, kv_heads, head_dim, scale, threadgroup_position_in_grid());
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) mr_causal_gqa_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    uint seq_len,
    uint q_heads,
    uint kv_heads,
    uint head_dim,
    float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mr_fa2_impl<true, 64u, 64u>(
        q, k, v, out, seq_len, seq_len, q_heads, kv_heads, head_dim, scale, threadgroup_position_in_grid());
#endif
}

// ============================================================================
// 5. Fallback Scalar SDPA / Qwen RoPE / Causal GQA / Biased SDPA
// ============================================================================

template <bool CAUSAL, bool HAS_BIAS>
static __device__ __forceinline__ void mr_sdpa_scalar_impl(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const float* bias,
    bf16_t* out,
    uint q_len,
    uint k_len,
    uint q_heads,
    uint kv_heads,
    uint head_dim,
    float scale,
    uint3 tgid
) {
    const uint qi = tgid.x;
    const uint qh = tgid.y;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    if (qi >= q_len || qh >= q_heads) return;
    const uint kvh = CAUSAL ? (qh / (q_heads / kv_heads)) : qh;

    const ulong q_hidden = static_cast<ulong>(q_heads) * head_dim;
    const ulong kv_hidden = static_cast<ulong>(kv_heads) * head_dim;
    const ulong q_base = static_cast<ulong>(qi) * q_hidden + static_cast<ulong>(qh) * head_dim;
    const ulong bias_row = HAS_BIAS ? ((static_cast<ulong>(qh) * q_len + qi) * k_len) : 0ull;
    __shared__ float s_q[128];
    __shared__ float s_dot[4];
    if (tid < head_dim) s_q[tid] = bf16_to_f32(q[q_base + tid]);
    __syncthreads();

    const uint k_lim = CAUSAL ? (qi + 1u) : k_len;
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (uint ki = 0u; ki < k_lim; ++ki) {
        const ulong kv_base = static_cast<ulong>(ki) * kv_hidden + static_cast<ulong>(kvh) * head_dim;
        float prod = (tid < head_dim) ? (s_q[tid] * bf16_to_f32(k[kv_base + tid])) : 0.0f;
        float wsum = simd_sum(prod);
        if (lane == 0u) s_dot[warp] = wsum;
        __syncthreads();
        float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        if constexpr (HAS_BIAS) score += bias[bias_row + ki];
        __syncthreads();
        if constexpr (HAS_BIAS) {
            if (isinf(score) && score < 0.0f) continue;
        }
        float m_new = fmaxf(m_i, score);
        float alpha = (HAS_BIAS && m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        float vv = (tid < head_dim) ? bf16_to_f32(v[kv_base + tid]) : 0.0f;
        acc = fmaf(acc, alpha, p * vv);
        m_i = m_new;
    }
    if (tid < head_dim) out[q_base + tid] = f32_to_bf16(acc / fmaxf(l_i, 1e-20f));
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
    mr_sdpa_scalar_impl<false, false>(
        q, k, v, nullptr, out, q_len, k_len, heads_num, heads_num, head_dim, scale,
        threadgroup_position_in_grid()
    );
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
    mr_sdpa_scalar_impl<true, false>(
        q, k, v, nullptr, out, seq_len, seq_len, q_heads, kv_heads, head_dim, scale,
        threadgroup_position_in_grid()
    );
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
    mr_sdpa_scalar_impl<false, true>(
        q, k, v, bias, out, q_len, k_len, heads_num, heads_num, head_dim, scale,
        threadgroup_position_in_grid()
    );
}

// ============================================================================
// 6. 3D Causal VAE & Auxiliary Elementwise Kernels (128-bit Vectorized)
// ============================================================================

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ gamma,
    bf16_t* __restrict__ out,
    uint c_dim,
    uint apply_swish
) {
    __shared__ float s_sq[8];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * c_dim;

    const uint c8 = c_dim >> 3;
    const bool vec8 = ((c_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x + base) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(gamma) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(out + base) & 15u) == 0u);

    // Single-pass 128-bit register-cached fast path (covers 100% of VAE dims: 128, 256, 512, 1024!).
    if (vec8 && c8 <= 256u) {
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float lsq = 0.0f;
        if (tid < c8) {
            mr_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(x + base) + tid), xv);
            lsq = fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], fmaf(xv[3], xv[3],
                  fmaf(xv[4], xv[4], fmaf(xv[5], xv[5], fmaf(xv[6], xv[6], xv[7] * xv[7])))))));
        }
        const float inv_rms = rsqrtf(fmaxf(mr_block_sum_f32(lsq, s_sq, warp, lane) / static_cast<float>(c_dim), 1e-12f));
        if (tid < c8) {
            float gv[8];
            mr_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(gamma) + tid), gv);
            float o[8];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float v = xv[i] * inv_rms * gv[i];
                if (apply_swish != 0u) v = mr_silu_f32(v);
                o[i] = v;
            }
            reinterpret_cast<uint4*>(out + base)[tid] =
                mr_pack_bf16x8_f32(o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
        }
        return;
    }

    float lsq = 0.0f;
    for (uint c = tid; c < c_dim; c += 256u) {
        float v = bf16_to_f32(__ldg(x + base + c));
        lsq = fmaf(v, v, lsq);
    }
    const float inv_rms = rsqrtf(fmaxf(mr_block_sum_f32(lsq, s_sq, warp, lane) / static_cast<float>(c_dim), 1e-12f));
    for (uint c = tid; c < c_dim; c += 256u) {
        float v = bf16_to_f32(__ldg(x + base + c)) * inv_rms * bf16_to_f32(__ldg(gamma + c));
        if (apply_swish != 0u) v = mr_silu_f32(v);
        out[base + c] = f32_to_bf16(v);
    }
}

// Per-row scaled softmax in-place on BF16 `[rows, stride_cols]` (masking `c >= valid_cols` to 0)
// for cuBLASLt Tensor Core VAE `mid.attn_1`. Grid: `(rows, 1, 1)`, Block: `(256, 1, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) mr_row_softmax_scale_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ x,
    uint rows,
    uint stride_cols,
    uint valid_cols,
    float scale
) {
    __shared__ float s_red[8];
    const uint row = threadgroup_position_in_grid().x;
    if (row >= rows) return;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * stride_cols;

    float lmax = -INFINITY;
    for (uint c = tid; c < valid_cols; c += 256u) {
        lmax = fmaxf(lmax, bf16_to_f32(x[base + c]) * scale);
    }
    const float row_max = mr_block_max_f32(lmax, s_red, warp, lane);

    float lsum = 0.0f;
    for (uint c = tid; c < valid_cols; c += 256u) {
        lsum += expf(bf16_to_f32(x[base + c]) * scale - row_max);
    }
    const float tot = mr_block_sum_f32(lsum, s_red, warp, lane);
    const float inv_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    for (uint c = tid; c < stride_cols; c += 256u) {
        if (c < valid_cols) {
            const float p = expf(bf16_to_f32(x[base + c]) * scale - row_max) * inv_sum;
            x[base + c] = f32_to_bf16(p);
        } else {
            x[base + c] = 0u;
        }
    }
}

template <typename ElemT, uint SHIFT>
static __device__ __forceinline__ void mr_vae_im2col_causal_3d_impl(
    const ElemT* __restrict__ x,
    const ElemT* __restrict__ cache,
    ElemT* __restrict__ cols,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint cache_t,
    uint row_start,
    uint tile_rows,
    ulong gid
) {
    const uint c_vec = c_in >> SHIFT;
    const ulong row_stride = static_cast<ulong>(27u) * c_vec;
    const ulong total = static_cast<ulong>(tile_rows) * row_stride;
    if (gid >= total) return;

    const ulong local_row = gid / row_stride;
    const ulong out_row = static_cast<ulong>(row_start) + local_row;
    const uint col_idx = static_cast<uint>(gid - local_row * row_stride);
    const uint c = col_idx % c_vec;
    const uint k_idx = col_idx / c_vec;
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
    const ulong frame_stride = static_cast<ulong>(h_in) * w_in * c_vec;
    const ElemT* frame_ptr = mr_vae_select_frame(x, cache, ot, kt, t_in, cache_t, frame_stride);
    cols[gid] = __ldg(frame_ptr + (static_cast<ulong>(ih) * w_in + iw) * c_vec + c);
}

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_im2col_causal_3d_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ cache,
    bf16_t* __restrict__ cols,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint cache_t,
    uint row_start,
    uint tile_rows
) {
    mr_vae_im2col_causal_3d_impl<bf16_t, 0u>(
        x, cache, cols, t_in, h_in, w_in, c_in, cache_t, row_start, tile_rows,
        static_cast<ulong>(thread_position_in_grid().x)
    );
}

TENSA_KERNEL_BOUNDS(256, 4) mr_vae_im2col_causal_3d_vec8_bf16(
    TENSA_GRID_PARAM,
    const uint4* __restrict__ x,
    const uint4* __restrict__ cache,
    uint4* __restrict__ cols,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint cache_t,
    uint row_start,
    uint tile_rows
) {
    mr_vae_im2col_causal_3d_impl<uint4, 3u>(
        x, cache, cols, t_in, h_in, w_in, c_in, cache_t, row_start, tile_rows,
        static_cast<ulong>(thread_position_in_grid().x)
    );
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

struct MrUpsampleDcaeCoords {
    ulong in_pos;
    uint sub_idx;
    uint oc;
    uint sub_c;
    uint rep;
};

static __device__ __forceinline__ bool mr_upsample_dcae_coords(
    ulong gid,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint c_out,
    uint c_units,
    uint ft,
    uint drop_first,
    MrUpsampleDcaeCoords& out
) {
    const uint t_out = t_in * ft - drop_first;
    const uint h_out = h_in * 2u;
    const uint w_out = w_in * 2u;
    if (gid >= static_cast<ulong>(t_out) * h_out * w_out * c_units) return false;
    out.oc = static_cast<uint>(gid % c_units);
    ulong rem = gid / c_units;
    const uint ow = static_cast<uint>(rem % w_out);
    rem /= w_out;
    const uint oh = static_cast<uint>(rem % h_out);
    const uint ot = static_cast<uint>(rem / h_out);
    const bool first_frame_special = (drop_first != 0u) && (ot == 0u);
    const uint it = first_frame_special ? 0u : ((ot + drop_first) / ft);
    const uint pt = first_frame_special ? 0u : ((ot + drop_first) % ft);
    out.in_pos = (static_cast<ulong>(it) * h_in + (oh >> 1)) * w_in + (ow >> 1);
    out.sub_idx = (pt * 2u + (oh & 1u)) * 2u + (ow & 1u);
    const uint factor = (first_frame_special ? 1u : ft) * 4u;
    out.sub_c = (c_in >= factor) ? (c_in / factor) : 1u;
    out.rep = (c_out >= out.sub_c) ? (c_out / out.sub_c) : 1u;
    return true;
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
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    MrUpsampleDcaeCoords m;
    if (!mr_upsample_dcae_coords(gid, t_in, h_in, w_in, c_in, c_out, c_out, ft, drop_first, m)) return;
    const uint conv_ch = c_out * ft * 4u;
    float val = bf16_to_f32(conv_out[m.in_pos * conv_ch + m.sub_idx * c_out + m.oc]);
    if (add_shortcut != 0u) {
        uint src_c = m.sub_idx * m.sub_c + (m.oc / m.rep);
        if (src_c >= c_in) src_c = c_in - 1u;
        val += bf16_to_f32(x_in[m.in_pos * c_in + src_c]);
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

// ============================================================================
// 7. Ultra-Fused CUDA Kernels: AdaLN+Quant, GELU+Quant, UpsampleVec8, RGB24
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
static __device__ __forceinline__ ushort mr_f32x2_to_e4m3x2(float lo, float hi) {
    ushort out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
}
#endif

// Single-pass 128-bit register-cached AdaLN + dynamic rowwise INT8 / FP8 quantization
// (`dim <= 2048`, `dim % 8 == 0`, 16B-aligned).
template <bool IS_FP8>
static __device__ __forceinline__ void mr_adaln_modulate_quantize_impl(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ shift,
    const bf16_t* __restrict__ scale,
    void* __restrict__ out_q,
    float* __restrict__ out_scales,
    uint valid_rows,
    uint dim,
    uint tpf,
    float eps,
    uint mod_stride,
    uint row
) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const uint tid = threadIdx.x;
    const uint d8 = dim >> 3;
    const ulong base = static_cast<ulong>(row) * dim;

    if constexpr (IS_FP8) {
        if (row >= valid_rows) {
            if (tid < d8) {
                reinterpret_cast<uint2*>(static_cast<uchar*>(out_q) + base)[tid] = make_uint2(0u, 0u);
            }
            return;
        }
    }

    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong fbase = static_cast<ulong>(row / tpf) * mod_stride;

    float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float lsum = 0.0f;
    float lsq = 0.0f;
    if (tid < d8) {
        mr_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(x + base) + tid), xv);
        lsum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
        lsq = fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], fmaf(xv[3], xv[3],
              fmaf(xv[4], xv[4], fmaf(xv[5], xv[5], fmaf(xv[6], xv[6], xv[7] * xv[7])))))));
    }
    mr_block_adaln_stats(lsum, lsq, dim, eps, s_sum, s_sq, warp, lane);

    float yv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float lmax = 0.0f;
    if (tid < d8) {
        const float mean = s_sum[0];
        const float inv_std = s_sq[0];
        float sc[8];
        float sh[8];
        mr_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(scale + fbase) + tid), sc);
        mr_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(shift + fbase) + tid), sh);
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float v = fmaf((xv[i] - mean) * inv_std, 1.0f + sc[i], sh[i]);
            yv[i] = v;
            lmax = fmaxf(lmax, fabsf(v));
        }
    }
    const float inv = mr_block_quant_inv_scale(
        lmax, IS_FP8 ? (1.0f / 448.0f) : (1.0f / 127.0f), s_sum, out_scales, row, warp, lane
    );
    if (tid < d8) {
        if constexpr (IS_FP8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint p0 = static_cast<uint>(mr_f32x2_to_e4m3x2(yv[0] * inv, yv[1] * inv))
                          | (static_cast<uint>(mr_f32x2_to_e4m3x2(yv[2] * inv, yv[3] * inv)) << 16);
            const uint p1 = static_cast<uint>(mr_f32x2_to_e4m3x2(yv[4] * inv, yv[5] * inv))
                          | (static_cast<uint>(mr_f32x2_to_e4m3x2(yv[6] * inv, yv[7] * inv)) << 16);
            reinterpret_cast<uint2*>(static_cast<uchar*>(out_q) + base)[tid] = make_uint2(p0, p1);
#endif
        } else {
            reinterpret_cast<uint2*>(static_cast<signed char*>(out_q) + base)[tid] = mr_pack_i8x8(yv, inv);
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_adaln_modulate_quantize_i8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ shift,
    const bf16_t* __restrict__ scale,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint dim,
    uint tpf,
    float eps,
    uint mod_stride
) {
    mr_adaln_modulate_quantize_impl<false>(
        x, shift, scale, out_i8, out_scales, 0u, dim, tpf, eps, mod_stride,
        threadgroup_position_in_grid().x
    );
}

// Single-pass 128-bit register-cached `gelu_tanh(x) -> (out_i8, out_scales)` for MLP `fc2`.
TENSA_KERNEL_BOUNDS(256, 2) mr_gelu_tanh_quantize_i8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint cols
) {
    __shared__ float s_max[8];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * cols;
    const uint c8 = cols >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(x + base);
    uint2* dst2 = reinterpret_cast<uint2*>(out_i8 + base);

    if (c8 <= 1024u) {
        float gv[4][8];
        float lmax = 0.0f;
#pragma unroll
        for (uint it = 0u; it < 4u; ++it) {
            const uint i = tid + it * 256u;
            if (i < c8) {
                float xv[8];
                mr_unpack_bf16x8(__ldg(src4 + i), xv);
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float g = mr_gelu_tanh_f32(xv[j]);
                    gv[it][j] = g;
                    lmax = fmaxf(lmax, fabsf(g));
                }
            }
        }
        const float inv = mr_block_quant_inv_scale(lmax, 1.0f / 127.0f, s_max, out_scales, row, warp, lane);
#pragma unroll
        for (uint it = 0u; it < 4u; ++it) {
            const uint i = tid + it * 256u;
            if (i < c8) dst2[i] = mr_pack_i8x8(gv[it], inv);
        }
        return;
    }

    float lmax = 0.0f;
    for (uint i = tid; i < c8; i += 256u) {
        float xv[8];
        mr_unpack_bf16x8(__ldg(src4 + i), xv);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) lmax = fmaxf(lmax, fabsf(mr_gelu_tanh_f32(xv[j])));
    }
    const float inv = mr_block_quant_inv_scale(lmax, 1.0f / 127.0f, s_max, out_scales, row, warp, lane);
    for (uint i = tid; i < c8; i += 256u) {
        float xv[8];
        mr_unpack_bf16x8(__ldg(src4 + i), xv);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) xv[j] = mr_gelu_tanh_f32(xv[j]);
        dst2[i] = mr_pack_i8x8(xv, inv);
    }
}

// 128-bit `uint4` vectorized UpsampleDCAE unshuffle + shortcut (`c_out % 8 == 0`, 16B-aligned).
TENSA_KERNEL_BOUNDS(256, 4) mr_vae_upsample_dcae_vec8_bf16(
    TENSA_GRID_PARAM,
    const uint4* __restrict__ conv_out,
    const bf16_t* __restrict__ x_in,
    uint4* __restrict__ out,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint c_out,
    uint ft,
    uint drop_first,
    uint add_shortcut
) {
    const uint c_out8 = c_out >> 3;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    MrUpsampleDcaeCoords m;
    if (!mr_upsample_dcae_coords(gid, t_in, h_in, w_in, c_in, c_out, c_out8, ft, drop_first, m)) return;
    const uint conv_ch8 = c_out8 * ft * 4u;
    const uint4 cv_raw = __ldg(conv_out + m.in_pos * conv_ch8 + m.sub_idx * c_out8 + m.oc);
    if (add_shortcut == 0u) {
        out[gid] = cv_raw;
        return;
    }
    float cv[8];
    mr_unpack_bf16x8(cv_raw, cv);
    const uint oc0 = m.oc << 3;
    const bf16_t* x_row = x_in + m.in_pos * c_in;
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint src_c = m.sub_idx * m.sub_c + ((oc0 + j) / m.rep);
        if (src_c >= c_in) src_c = c_in - 1u;
        cv[j] += bf16_to_f32(__ldg(x_row + src_c));
    }
    out[gid] = mr_pack_bf16x8_f32(cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7]);
}

// On-device BF16 `[-1, 1]` -> RGB24 `u8 [0, 255]` conversion (eliminates 40 MB D2H + 20M CPU loop).
TENSA_KERNEL_BOUNDS(256, 4) mr_bf16_to_rgb24_u8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ src,
    uchar* __restrict__ dst,
    uint total
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    float v = bf16_to_f32(__ldg(src + gid));
    v = fminf(fmaxf(v, -1.0f), 1.0f);
    const int u = static_cast<int>(rintf((v * 0.5f + 0.5f) * 255.0f));
    dst[gid] = static_cast<uchar>(u < 0 ? 0 : (u > 255 ? 255 : u));
}

// ============================================================================
// 8. Round 3 Extreme 3D Causal VAE Kernels:
//    - Warp-per-pixel zero-barrier RMSNorm+SiLU (100% active lanes for C=128/256/512/1024)
//    - SM80+/SM120 Tensor Core Implicit-GEMM 3x3x3 Causal Conv3D (ZERO im2col HBM traffic!)
//    - Direct Fused conv_out (C_in -> 3) + RGB24 u8
// ============================================================================

// Warp-per-pixel zero-barrier VAE RMSNorm + optional SiLU.
// Grid: `(ceil(rows / 8), 1, 1)`, Block: `(256, 1, 1)`.
// Supports `c_dim in {128, 256, 512, 1024}` with 16-byte aligned pointers.
TENSA_KERNEL_BOUNDS(256, 4) mr_vae_rmsnorm_warp_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ gamma,
    bf16_t* __restrict__ out,
    uint rows,
    uint c_dim,
    uint apply_swish
) {
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = threadgroup_position_in_grid().x * 8u + warp;
    if (row >= rows) return;
    const ulong base = static_cast<ulong>(row) * c_dim;

    if (c_dim == 128u) {
        float x0, x1, x2, x3, g0, g1, g2, g3;
        mr_unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(x + base) + lane), x0, x1, x2, x3);
        mr_unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(gamma) + lane), g0, g1, g2, g3);
        const float inv_rms = rsqrtf(fmaxf(simd_sum(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)))) * (1.0f / 128.0f), 1e-12f));
        float o0 = x0 * inv_rms * g0, o1 = x1 * inv_rms * g1, o2 = x2 * inv_rms * g2, o3 = x3 * inv_rms * g3;
        if (apply_swish != 0u) {
            o0 = mr_silu_f32(o0); o1 = mr_silu_f32(o1); o2 = mr_silu_f32(o2); o3 = mr_silu_f32(o3);
        }
        reinterpret_cast<uint2*>(out + base)[lane] =
            make_uint2(mr_pack_bf16x2_f32(o0, o1), mr_pack_bf16x2_f32(o2, o3));
        return;
    }

    const uint chunks = c_dim >> 8;  // 1 (256), 2 (512), 4 (1024)
    const uint4* src4 = reinterpret_cast<const uint4*>(x + base);
    const uint4* gam4 = reinterpret_cast<const uint4*>(gamma);
    uint4* dst4 = reinterpret_cast<uint4*>(out + base);
    float xv[4][8];
    float lsq = 0.0f;
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        if (k < chunks) {
            mr_unpack_bf16x8(__ldg(src4 + k * 32u + lane), xv[k]);
            lsq = fmaf(xv[k][0], xv[k][0], fmaf(xv[k][1], xv[k][1],
                  fmaf(xv[k][2], xv[k][2], fmaf(xv[k][3], xv[k][3],
                  fmaf(xv[k][4], xv[k][4], fmaf(xv[k][5], xv[k][5],
                  fmaf(xv[k][6], xv[k][6], fmaf(xv[k][7], xv[k][7], lsq))))))));
        }
    }
    const float tot = simd_sum(lsq);
    const float inv_rms = rsqrtf(fmaxf(tot / static_cast<float>(c_dim), 1e-12f));
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        if (k < chunks) {
            float gv[8];
            mr_unpack_bf16x8(__ldg(gam4 + k * 32u + lane), gv);
            float o[8];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float v = xv[k][i] * inv_rms * gv[i];
                if (apply_swish != 0u) v = mr_silu_f32(v);
                o[i] = v;
            }
            dst4[k * 32u + lane] =
                mr_pack_bf16x8_f32(o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Strictly 0-way bank-conflict-free swizzle for BK=32 BF16 rows across arbitrary row_base.
__device__ __forceinline__ uint mr_swz32(uint row, uint col) {
    return (row << 5) | (col ^ (((row & 3u) ^ ((row >> 2) & 1u)) << 3));
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
static __device__ __forceinline__ void mr_mma_m16n8k32_e4m3(
    float (&d)[4], const uint (&a)[4], const uint (&b)[2], const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

static __device__ __forceinline__ uint mr_bf16x4_to_e4m3x4(uint2 raw) {
    float v0, v1, v2, v3;
    mr_unpack_bf16x4(raw, v0, v1, v2, v3);
    const uint lo = static_cast<uint>(mr_f32x2_to_e4m3x2(v0, v1));
    const uint hi = static_cast<uint>(mr_f32x2_to_e4m3x2(v2, v3));
    return lo | (hi << 16);
}

static __device__ __forceinline__ uint mr_swz64_u8(uint row, uint col) {
    return (row << 6) | (col ^ (((row & 3u) ^ ((row >> 2) & 1u)) << 4));
}

static __device__ __forceinline__ void mr_sage2_load_v_fp8_async(
    uchar* smem,
    const uchar* gmem_tile,
    uint tid
) {
    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint r = idx >> 2;
        const uint c16 = idx & 3u;
        tensa_cp_async_16(smem + mr_swz64_u8(r, c16 << 4), gmem_tile + (static_cast<ulong>(r) << 6) + (c16 << 4));
    }
}
#endif

// Unified SM80+/SM89+ Tensor Core Direct Implicit-GEMM 3x3x3 Causal Conv3D (`BM=64 (4x16)`,
// `BN=128`, `BK=32` for BF16 or `BK=64` for FP8 E4M3, 8 warps = 256 threads).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool IS_FP8>
static __device__ __forceinline__ void mr_vae_conv3d_tc_impl(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ cache,
    const void* __restrict__ weight_raw,
    const float* __restrict__ w_scales,
    const bf16_t* __restrict__ bias,
    const bf16_t* __restrict__ residual,
    bf16_t* __restrict__ out,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint c_out,
    uint cache_t,
    uint has_bias,
    uint has_residual,
    uint3 tgid
) {
    const uint n_tiles = (c_out + 127u) >> 7;
    const uint ot = tgid.z / n_tiles;
    const uint nb = tgid.z - ot * n_tiles;
    const uint h0 = tgid.y * 4u;
    const uint w0 = tgid.x * 16u;
    const uint oc_base = nb * 128u;
    if (ot >= t_in || h0 >= h_in || w0 >= w_in || oc_base >= c_out) return;

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 2;
    const uint wn = warp_id & 3u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);

    constexpr uint BK_SHIFT = IS_FP8 ? 6u : 5u;
    __shared__ __align__(16) uint4 sX[2][108u * 4u];
    __shared__ __align__(16) uint4 sW[2][128u * 4u];

    const ulong frame_stride = static_cast<ulong>(h_in) * w_in * c_in;
    const ulong w_row_stride = static_cast<ulong>(27u) * c_in;
    const uint c_blocks = c_in >> BK_SHIFT;
    const uint n_outer = 3u * c_blocks;

    auto load_x = [&](uint4* smem_x_raw, uint kt, uint cb) {
        const bf16_t* frame_ptr = mr_vae_select_frame(x, cache, ot, kt, t_in, cache_t, frame_stride);
        const uint c_off = cb << BK_SHIFT;
        for (uint idx = tid; idx < 108u * 4u; idx += 256u) {
            const uint pix = idx >> 2;
            const uint chunk = idx & 3u;
            const uint hy = pix / 18u;
            const uint hx = pix - hy * 18u;
            int ih = static_cast<int>(h0) + static_cast<int>(hy) - 1;
            if (ih < 0) ih = 0;
            if (ih >= static_cast<int>(h_in)) ih = static_cast<int>(h_in) - 1;
            int iw = static_cast<int>(w0) + static_cast<int>(hx) - 1;
            if (iw < 0) iw = 0;
            if (iw >= static_cast<int>(w_in)) iw = static_cast<int>(w_in) - 1;
            const ulong pix_off = (static_cast<ulong>(ih) * w_in + static_cast<ulong>(iw)) * c_in + c_off;
            if constexpr (IS_FP8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const bf16_t* src = frame_ptr + pix_off + (chunk << 4);
                const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(src));
                const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(src + 8u));
                const uint4 packed = make_uint4(
                    mr_bf16x4_to_e4m3x4(make_uint2(raw0.x, raw0.y)),
                    mr_bf16x4_to_e4m3x4(make_uint2(raw0.z, raw0.w)),
                    mr_bf16x4_to_e4m3x4(make_uint2(raw1.x, raw1.y)),
                    mr_bf16x4_to_e4m3x4(make_uint2(raw1.z, raw1.w))
                );
                *reinterpret_cast<uint4*>(reinterpret_cast<uchar*>(smem_x_raw) + mr_swz64_u8(pix, chunk << 4)) = packed;
#endif
            } else {
                const bf16_t* src = frame_ptr + pix_off + (chunk << 3);
                ushort* dst = reinterpret_cast<ushort*>(smem_x_raw) + mr_swz32(pix, chunk << 3);
                tensa_cp_async_16(dst, src);
            }
        }
    };

    auto load_w_async = [&](uint4* smem_w_raw, uint k_idx, uint cb) {
        const ulong w_tap_off = static_cast<ulong>(k_idx) * c_in + (cb << BK_SHIFT);
#pragma unroll
        for (uint it_w = 0u; it_w < 2u; ++it_w) {
            const uint idx = tid + it_w * 256u;
            const uint n_local = idx >> 2;
            const uint chunk = idx & 3u;
            const uint oc = oc_base + n_local;
            if constexpr (IS_FP8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                uchar* dst = reinterpret_cast<uchar*>(smem_w_raw) + mr_swz64_u8(n_local, chunk << 4);
                if (oc < c_out) {
                    const uchar* src = static_cast<const uchar*>(weight_raw) + static_cast<ulong>(oc) * w_row_stride
                        + w_tap_off + (chunk << 4);
                    tensa_cp_async_16(dst, src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
#endif
            } else {
                ushort* dst = reinterpret_cast<ushort*>(smem_w_raw) + mr_swz32(n_local, chunk << 3);
                if (oc < c_out) {
                    const bf16_t* src = static_cast<const bf16_t*>(weight_raw) + static_cast<ulong>(oc) * w_row_stride
                        + w_tap_off + (chunk << 3);
                    tensa_cp_async_16(dst, src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    load_x(sX[0], 0u, 0u);
    load_w_async(sW[0], 0u, 0u);
    tensa_cp_async_commit();

    uint step_idx = 0u;
    for (uint outer = 0u; outer < n_outer; ++outer) {
        const uint cur_x = outer & 1u;
        const uint kt = outer / c_blocks;
        const uint cb = outer - kt * c_blocks;

        for (uint s_tap = 0u; s_tap < 9u; ++s_tap) {
            const uint cur_w = step_idx & 1u;
            const uint nxt_w = cur_w ^ 1u;
            const uint kh = s_tap / 3u;
            const uint kw = s_tap - kh * 3u;

            tensa_cp_async_wait<0>();
            __syncthreads();

            if (s_tap + 1u < 9u) {
                load_w_async(sW[nxt_w], kt * 9u + (s_tap + 1u), cb);
                tensa_cp_async_commit();
            } else if (outer + 1u < n_outer) {
                const uint nxt_outer = outer + 1u;
                const uint nxt_kt = nxt_outer / c_blocks;
                const uint nxt_cb = nxt_outer - nxt_kt * c_blocks;
                load_x(sX[cur_x ^ 1u], nxt_kt, nxt_cb);
                load_w_async(sW[nxt_w], nxt_kt * 9u, nxt_cb);
                tensa_cp_async_commit();
            }

            const uint n_warp_base = wn * 32u;
#pragma unroll
            for (uint kk = 0u; kk < 2u; ++kk) {
                uint bf0[4], bf1[4];
                if constexpr (IS_FP8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                    const uint k_sub = kk * 32u;
                    const uint ldm_b_col_u8 = ((lane >> 3) & 1u) * 16u;
                    const uint ldm4_c16 = (lane >> 4) * 16u;
                    const uchar* sw = reinterpret_cast<const uchar*>(sW[cur_w]);
                    const uchar* sx = reinterpret_cast<const uchar*>(sX[cur_x]);
                    tensa_ldmatrix_x4(bf0, sw + mr_swz64_u8(n_warp_base + ldm_b_row, k_sub + ldm_b_col_u8));
                    tensa_ldmatrix_x4(bf1, sw + mr_swz64_u8(n_warp_base + 16u + ldm_b_row, k_sub + ldm_b_col_u8));
                    const uint b0[2] = {bf0[0], bf0[1]}, b1[2] = {bf0[2], bf0[3]};
                    const uint b2[2] = {bf1[0], bf1[1]}, b3[2] = {bf1[2], bf1[3]};
#pragma unroll
                    for (uint mi = 0u; mi < 2u; ++mi) {
                        const uint x_row = (wm * 2u + mi + kh) * 18u + kw + ldm_r16;
                        uint a_frag[4];
                        tensa_ldmatrix_x4(a_frag, sx + mr_swz64_u8(x_row, k_sub + ldm4_c16));
                        mr_mma_m16n8k32_e4m3(acc[mi][0], a_frag, b0, acc[mi][0]);
                        mr_mma_m16n8k32_e4m3(acc[mi][1], a_frag, b1, acc[mi][1]);
                        mr_mma_m16n8k32_e4m3(acc[mi][2], a_frag, b2, acc[mi][2]);
                        mr_mma_m16n8k32_e4m3(acc[mi][3], a_frag, b3, acc[mi][3]);
                    }
#endif
                } else {
                    const uint k_sub = kk * 16u;
                    const uint ldm_b_col = ((lane >> 3) & 1u) * 8u;
                    const uint ldm4_c8 = (lane >> 4) * 8u;
                    const ushort* sw = reinterpret_cast<const ushort*>(sW[cur_w]);
                    const ushort* sx = reinterpret_cast<const ushort*>(sX[cur_x]);
                    tensa_ldmatrix_x4(bf0, sw + mr_swz32(n_warp_base + ldm_b_row, k_sub + ldm_b_col));
                    tensa_ldmatrix_x4(bf1, sw + mr_swz32(n_warp_base + 16u + ldm_b_row, k_sub + ldm_b_col));
                    const uint b0[2] = {bf0[0], bf0[1]}, b1[2] = {bf0[2], bf0[3]};
                    const uint b2[2] = {bf1[0], bf1[1]}, b3[2] = {bf1[2], bf1[3]};
#pragma unroll
                    for (uint mi = 0u; mi < 2u; ++mi) {
                        const uint x_row = (wm * 2u + mi + kh) * 18u + kw + ldm_r16;
                        uint a_frag[4];
                        tensa_ldmatrix_x4(a_frag, sx + mr_swz32(x_row, k_sub + ldm4_c8));
                        tensa_mma_m16n8k16_bf16(acc[mi][0], a_frag, b0, acc[mi][0]);
                        tensa_mma_m16n8k16_bf16(acc[mi][1], a_frag, b1, acc[mi][1]);
                        tensa_mma_m16n8k16_bf16(acc[mi][2], a_frag, b2, acc[mi][2]);
                        tensa_mma_m16n8k16_bf16(acc[mi][3], a_frag, b3, acc[mi][3]);
                    }
                }
            }
            ++step_idx;
        }
    }

    const uint iw0 = w0 + gid;
    const uint iw1 = w0 + gid + 8u;
    const ulong out_frame_off = static_cast<ulong>(ot) * h_in * w_in * c_out;
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint oc0 = oc_base + wn * 32u + ni * 8u + tid4 * 2u;
        const uint oc1 = oc0 + 1u;
        if (oc0 >= c_out) continue;
        const float sc0 = IS_FP8 ? __ldg(w_scales + oc0) : 1.0f;
        const float sc1 = IS_FP8 ? ((oc1 < c_out) ? __ldg(w_scales + oc1) : 0.0f) : 1.0f;
        float b_lo = 0.0f;
        float b_hi = 0.0f;
        if (has_bias != 0u) {
            b_lo = bf16_to_f32(__ldg(bias + oc0));
            b_hi = (oc1 < c_out) ? bf16_to_f32(__ldg(bias + oc1)) : 0.0f;
        }
#pragma unroll
        for (uint mi = 0u; mi < 2u; ++mi) {
            const uint ih = h0 + wm * 2u + mi;
            if (ih >= h_in) continue;
            const ulong row_base = out_frame_off + static_cast<ulong>(ih) * w_in * c_out;
            if (iw0 < w_in) {
                const ulong p0 = row_base + static_cast<ulong>(iw0) * c_out + oc0;
                float v0 = acc[mi][ni][0] * sc0 + b_lo;
                float v1 = acc[mi][ni][1] * sc1 + b_hi;
                if (has_residual != 0u) {
                    const uint rpair = __ldg(reinterpret_cast<const uint*>(residual + p0));
                    v0 += bf16_to_f32(static_cast<ushort>(rpair & 0xFFFFu));
                    v1 += bf16_to_f32(static_cast<ushort>(rpair >> 16));
                }
                *reinterpret_cast<uint*>(out + p0) = mr_pack_bf16x2_f32(v0, v1);
            }
            if (iw1 < w_in) {
                const ulong p1 = row_base + static_cast<ulong>(iw1) * c_out + oc0;
                float v2 = acc[mi][ni][2] * sc0 + b_lo;
                float v3 = acc[mi][ni][3] * sc1 + b_hi;
                if (has_residual != 0u) {
                    const uint rpair = __ldg(reinterpret_cast<const uint*>(residual + p1));
                    v2 += bf16_to_f32(static_cast<ushort>(rpair & 0xFFFFu));
                    v3 += bf16_to_f32(static_cast<ushort>(rpair >> 16));
                }
                *reinterpret_cast<uint*>(out + p1) = mr_pack_bf16x2_f32(v2, v3);
            }
        }
    }
}
#endif

TENSA_KERNEL_BOUNDS(256, 2) mr_vae_conv3d_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ cache,
    const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ bias,
    const bf16_t* __restrict__ residual,
    bf16_t* __restrict__ out,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint c_out,
    uint cache_t,
    uint has_bias,
    uint has_residual
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mr_vae_conv3d_tc_impl<false>(
        x, cache, weight, nullptr, bias, residual, out,
        t_in, h_in, w_in, c_in, c_out, cache_t, has_bias, has_residual,
        threadgroup_position_in_grid()
    );
#endif
}

TENSA_KERNEL_BOUNDS(256, 2) mr_vae_conv3d_tc_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ cache,
    const uchar* __restrict__ w_fp8,
    const float* __restrict__ w_scales,
    const bf16_t* __restrict__ bias,
    const bf16_t* __restrict__ residual,
    bf16_t* __restrict__ out,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint c_out,
    uint cache_t,
    uint has_bias,
    uint has_residual
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    mr_vae_conv3d_tc_impl<true>(
        x, cache, w_fp8, w_scales, bias, residual, out,
        t_in, h_in, w_in, c_in, c_out, cache_t, has_bias, has_residual,
        threadgroup_position_in_grid()
    );
#endif
}

// Direct Fused `conv_out (c_in -> 3)` + RGB24 `u8` with 6x18 SMEM spatial halo.
// Eliminates 45.9 GB `im2col`, unaligned `N=3` GEMM, `rgb_bf16` buffer, and RGB conversion pass.
// Grid: `(ceil(W / 16), ceil(H / 4), T)`, Block: `(256, 1, 1)`.
// Requires `c_in > 0 && c_in <= 128 && c_in % 8 == 0`, 16B-aligned `x`, `cache`, `weight`.
TENSA_KERNEL_BOUNDS(256, 2) mr_vae_conv3d_out3_rgb24_u8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ cache,
    const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ bias,
    uchar* __restrict__ rgb_u8,
    uint t_in,
    uint h_in,
    uint w_in,
    uint c_in,
    uint cache_t,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint ot = tgid.z;
    const uint h0 = tgid.y * 4u;
    const uint w0 = tgid.x * 16u;
    if (ot >= t_in || h0 >= h_in || w0 >= w_in) return;

    const uint tid = threadIdx.x;
    const uint pix = tid >> 2;   // 0..63 (4x16 patch)
    const uint sub = tid & 3u;   // 0..3 (4 threads cooperate per pixel)
    const uint ph = pix >> 4;    // 0..3
    const uint pw = pix & 15u;   // 0..15
    const uint c8 = c_in >> 3;   // <= 16
    const ulong frame_stride8 = static_cast<ulong>(h_in) * w_in * c8;
    const ulong w_oc_stride8 = static_cast<ulong>(27u) * c8;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* cache4 = reinterpret_cast<const uint4*>(cache);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);

    __shared__ __align__(16) uint4 sX[108u * 16u];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;

    for (uint kt = 0u; kt < 3u; ++kt) {
        const uint4* frame4 = mr_vae_select_frame(x4, cache4, ot, kt, t_in, cache_t, frame_stride8);

        const uint total_halo = 108u * c8;
        for (uint idx = tid; idx < total_halo; idx += 256u) {
            const uint hpix = idx / c8;
            const uint c = idx - hpix * c8;
            const uint hy = hpix / 18u;
            const uint hx = hpix - hy * 18u;
            int ih = static_cast<int>(h0) + static_cast<int>(hy) - 1;
            if (ih < 0) ih = 0;
            if (ih >= static_cast<int>(h_in)) ih = static_cast<int>(h_in) - 1;
            int iw = static_cast<int>(w0) + static_cast<int>(hx) - 1;
            if (iw < 0) iw = 0;
            if (iw >= static_cast<int>(w_in)) iw = static_cast<int>(w_in) - 1;
            sX[idx] = __ldg(frame4 + (static_cast<ulong>(ih) * w_in + iw) * c8 + c);
        }
        __syncthreads();

        for (uint kh = 0u; kh < 3u; ++kh) {
            for (uint kw = 0u; kw < 3u; ++kw) {
                const uint k_idx = kt * 9u + kh * 3u + kw;
                const uint s_row = (ph + kh) * 18u + (pw + kw);
                const ulong k_off = static_cast<ulong>(k_idx) * c8;
                for (uint c = sub; c < c8; c += 4u) {
                    float xv[8], wv0[8], wv1[8], wv2[8];
                    mr_unpack_bf16x8(sX[s_row * c8 + c], xv);
                    mr_unpack_bf16x8(__ldg(w4 + k_off + c), wv0);
                    mr_unpack_bf16x8(__ldg(w4 + w_oc_stride8 + k_off + c), wv1);
                    mr_unpack_bf16x8(__ldg(w4 + 2ull * w_oc_stride8 + k_off + c), wv2);
#pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        acc0 = fmaf(xv[j], wv0[j], acc0);
                        acc1 = fmaf(xv[j], wv1[j], acc1);
                        acc2 = fmaf(xv[j], wv2[j], acc2);
                    }
                }
            }
        }
        __syncthreads();
    }

    acc0 += __shfl_xor_sync(TENSA_FULL_MASK, acc0, 1);
    acc0 += __shfl_xor_sync(TENSA_FULL_MASK, acc0, 2);
    acc1 += __shfl_xor_sync(TENSA_FULL_MASK, acc1, 1);
    acc1 += __shfl_xor_sync(TENSA_FULL_MASK, acc1, 2);
    acc2 += __shfl_xor_sync(TENSA_FULL_MASK, acc2, 1);
    acc2 += __shfl_xor_sync(TENSA_FULL_MASK, acc2, 2);

    const uint ih_out = h0 + ph;
    const uint iw_out = w0 + pw;
    if (sub == 0u && ih_out < h_in && iw_out < w_in) {
        if (has_bias != 0u) {
            acc0 += bf16_to_f32(__ldg(bias + 0u));
            acc1 += bf16_to_f32(__ldg(bias + 1u));
            acc2 += bf16_to_f32(__ldg(bias + 2u));
        }
        auto to_u8 = [](float v) -> uchar {
            v = fminf(fmaxf(v, -1.0f), 1.0f);
            const int u = static_cast<int>(rintf((v * 0.5f + 0.5f) * 255.0f));
            return static_cast<uchar>(u < 0 ? 0 : (u > 255 ? 255 : u));
        };
        const ulong dst = ((static_cast<ulong>(ot) * h_in + ih_out) * w_in + iw_out) * 3ull;
        rgb_u8[dst + 0ull] = to_u8(acc0);
        rgb_u8[dst + 1ull] = to_u8(acc1);
        rgb_u8[dst + 2ull] = to_u8(acc2);
    }
}

// ============================================================================
// 8. DES-592 Real-Time Kernels: Fused i32 Epilogues + Smooth-K SageAttention
//    INT8 QK^T (m16n8k32) + SpargeAttn Protected Block-Sparse Selector
// ============================================================================

__device__ __forceinline__ uint mr_pack_i8x4_f32(float v0, float v1, float v2, float v3, float inv) {
    return static_cast<uint>(mr_quant_f32_to_i8_byte(v0, inv))
         | (static_cast<uint>(mr_quant_f32_to_i8_byte(v1, inv)) << 8)
         | (static_cast<uint>(mr_quant_f32_to_i8_byte(v2, inv)) << 16)
         | (static_cast<uint>(mr_quant_f32_to_i8_byte(v3, inv)) << 24);
}

// Unified fused FC1 dequant (`int4` or `uint2`) + bias + GELU-tanh + rowwise INT8 / FP8 quantize.
template <bool IS_FP8>
static __device__ __forceinline__ void mr_dequant_gelu_quantize_impl(
    const void* __restrict__ acc_raw,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    const bf16_t* __restrict__ bias,
    void* __restrict__ out_q,
    float* __restrict__ out_scales,
    uint valid_rows,
    uint cols,
    uint has_bias,
    uint row
) {
    __shared__ float s_max[8];
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const uint c4 = cols >> 2;
    const ulong base = static_cast<ulong>(row) * cols;

    if constexpr (IS_FP8) {
        if (row >= valid_rows) {
            uint* dst4 = reinterpret_cast<uint*>(static_cast<uchar*>(out_q) + base);
            for (uint i4 = tid; i4 < c4; i4 += 256u) dst4[i4] = 0u;
            return;
        }
    }

    const float xs = __ldg(x_scales + row);
    const bool vec4 = IS_FP8 || (
        ((cols & 3u) == 0u)
        && ((reinterpret_cast<size_t>(static_cast<const int*>(acc_raw) + base) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_scales) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(static_cast<signed char*>(out_q) + base) & 3u) == 0u)
    );

    if (vec4 && c4 <= 2048u) {
        const float4* ws4 = reinterpret_cast<const float4*>(w_scales);
        const uint2* b4 = reinterpret_cast<const uint2*>(bias);
        uint* dst4 = reinterpret_cast<uint*>(static_cast<uchar*>(out_q) + base);
        float reg[8][4];
        float lmax = 0.0f;
#pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint i4 = k * 256u + tid;
            if (i4 < c4) {
                float v0, v1, v2, v3;
                if constexpr (IS_FP8) {
                    const uint2* acc4 = reinterpret_cast<const uint2*>(acc_raw) + static_cast<ulong>(row) * c4;
                    mr_unpack_acc4_scaled<uint2>(__ldg(acc4 + i4), xs, __ldg(ws4 + i4), v0, v1, v2, v3);
                } else {
                    const int4* acc4 = reinterpret_cast<const int4*>(static_cast<const int*>(acc_raw) + base);
                    mr_unpack_acc4_scaled<int4>(__ldg(acc4 + i4), xs, __ldg(ws4 + i4), v0, v1, v2, v3);
                }
                if (has_bias != 0u) {
                    float b0, b1, b2, b3;
                    mr_unpack_bf16x4(__ldg(b4 + i4), b0, b1, b2, b3);
                    v0 += b0; v1 += b1; v2 += b2; v3 += b3;
                }
                v0 = mr_gelu_tanh_f32(v0);
                v1 = mr_gelu_tanh_f32(v1);
                v2 = mr_gelu_tanh_f32(v2);
                v3 = mr_gelu_tanh_f32(v3);
                reg[k][0] = v0; reg[k][1] = v1; reg[k][2] = v2; reg[k][3] = v3;
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
        }
        const float inv = mr_block_quant_inv_scale(
            lmax, IS_FP8 ? (1.0f / 448.0f) : (1.0f / 127.0f), s_max, out_scales, row, warp, lane
        );
#pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint i4 = k * 256u + tid;
            if (i4 < c4) {
                if constexpr (IS_FP8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                    const uint lo = static_cast<uint>(mr_f32x2_to_e4m3x2(reg[k][0] * inv, reg[k][1] * inv));
                    const uint hi = static_cast<uint>(mr_f32x2_to_e4m3x2(reg[k][2] * inv, reg[k][3] * inv));
                    dst4[i4] = lo | (hi << 16);
#endif
                } else {
                    dst4[i4] = mr_pack_i8x4_f32(reg[k][0], reg[k][1], reg[k][2], reg[k][3], inv);
                }
            }
        }
        return;
    }

    // Fallback for wider rows (`cols > 8192` or unaligned INT8).
    if constexpr (IS_FP8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const uint2* acc4 = reinterpret_cast<const uint2*>(acc_raw) + static_cast<ulong>(row) * c4;
        const float4* ws4 = reinterpret_cast<const float4*>(w_scales);
        const uint2* b4 = reinterpret_cast<const uint2*>(bias);
        uint* dst4 = reinterpret_cast<uint*>(static_cast<uchar*>(out_q) + base);
        float lmax = 0.0f;
        for (uint i4 = tid; i4 < c4; i4 += 256u) {
            float v0, v1, v2, v3;
            mr_unpack_acc4_scaled<uint2>(__ldg(acc4 + i4), xs, __ldg(ws4 + i4), v0, v1, v2, v3);
            if (has_bias != 0u) {
                float b0, b1, b2, b3;
                mr_unpack_bf16x4(__ldg(b4 + i4), b0, b1, b2, b3);
                v0 += b0; v1 += b1; v2 += b2; v3 += b3;
            }
            lmax = fmaxf(lmax, fmaxf(fabsf(mr_gelu_tanh_f32(v0)), fabsf(mr_gelu_tanh_f32(v1))));
            lmax = fmaxf(lmax, fmaxf(fabsf(mr_gelu_tanh_f32(v2)), fabsf(mr_gelu_tanh_f32(v3))));
        }
        const float inv = mr_block_quant_inv_scale(lmax, 1.0f / 448.0f, s_max, out_scales, row, warp, lane);
        for (uint i4 = tid; i4 < c4; i4 += 256u) {
            float v0, v1, v2, v3;
            mr_unpack_acc4_scaled<uint2>(__ldg(acc4 + i4), xs, __ldg(ws4 + i4), v0, v1, v2, v3);
            if (has_bias != 0u) {
                float b0, b1, b2, b3;
                mr_unpack_bf16x4(__ldg(b4 + i4), b0, b1, b2, b3);
                v0 += b0; v1 += b1; v2 += b2; v3 += b3;
            }
            const uint lo = static_cast<uint>(mr_f32x2_to_e4m3x2(mr_gelu_tanh_f32(v0) * inv, mr_gelu_tanh_f32(v1) * inv));
            const uint hi = static_cast<uint>(mr_f32x2_to_e4m3x2(mr_gelu_tanh_f32(v2) * inv, mr_gelu_tanh_f32(v3) * inv));
            dst4[i4] = lo | (hi << 16);
        }
#endif
    } else {
        const int* acc_i32 = static_cast<const int*>(acc_raw);
        signed char* out_i8 = static_cast<signed char*>(out_q);
        float lmax = 0.0f;
        for (uint c = tid; c < cols; c += 256u) {
            float v = static_cast<float>(__ldg(acc_i32 + base + c)) * (xs * __ldg(w_scales + c));
            if (has_bias != 0u) v += bf16_to_f32(__ldg(bias + c));
            lmax = fmaxf(lmax, fabsf(mr_gelu_tanh_f32(v)));
        }
        const float inv = mr_block_quant_inv_scale(lmax, 1.0f / 127.0f, s_max, out_scales, row, warp, lane);
        for (uint c = tid; c < cols; c += 256u) {
            float v = static_cast<float>(__ldg(acc_i32 + base + c)) * (xs * __ldg(w_scales + c));
            if (has_bias != 0u) v += bf16_to_f32(__ldg(bias + c));
            out_i8[base + c] = static_cast<signed char>(mr_quant_f32_to_i8_byte(mr_gelu_tanh_f32(v), inv));
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_i32_gelu_quantize_i8(
    TENSA_GRID_PARAM,
    const int* __restrict__ acc_i32,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    const bf16_t* __restrict__ bias,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint cols,
    uint has_bias
) {
    mr_dequant_gelu_quantize_impl<false>(
        acc_i32, x_scales, w_scales, bias, out_i8, out_scales, 0u, cols, has_bias,
        threadgroup_position_in_grid().x
    );
}

// Unified fused Proj/FC2 dequant (`int4` or `uint2`) + bias + strided gated residual.
template <typename Acc4T>
static __device__ __forceinline__ void mr_dequant_gate_residual_impl(
    const Acc4T* __restrict__ acc_buf,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    const uint2* __restrict__ res_in,
    const uint2* __restrict__ gate,
    uint2* __restrict__ out_bf16,
    uint rows,
    uint cols4,
    uint tpf,
    uint mod_stride4,
    uint has_bias,
    uint c4,
    uint r
) {
    if (r >= rows || c4 >= cols4) return;
    const ulong idx = static_cast<ulong>(r) * cols4 + c4;
    const ulong gidx = static_cast<ulong>(r / tpf) * mod_stride4 + c4;
    float v0, v1, v2, v3;
    mr_unpack_acc4_scaled<Acc4T>(__ldg(acc_buf + idx), __ldg(x_scales + r), __ldg(w_scales + c4), v0, v1, v2, v3);
    if (has_bias != 0u) {
        float b0, b1, b2, b3;
        mr_unpack_bf16x4(__ldg(bias + c4), b0, b1, b2, b3);
        v0 += b0; v1 += b1; v2 += b2; v3 += b3;
    }
    float r0, r1, r2, r3, g0, g1, g2, g3;
    mr_unpack_bf16x4(__ldg(res_in + idx), r0, r1, r2, r3);
    mr_unpack_bf16x4(__ldg(gate + gidx), g0, g1, g2, g3);
    out_bf16[idx] = make_uint2(
        mr_pack_bf16x2_f32(fmaf(g0, v0, r0), fmaf(g1, v1, r1)),
        mr_pack_bf16x2_f32(fmaf(g2, v2, r2), fmaf(g3, v3, r3))
    );
}

TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_i32_gate_residual_bf16(
    TENSA_GRID_PARAM,
    const int4* __restrict__ acc_i32,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    const uint2* __restrict__ res_in,
    const uint2* __restrict__ gate,
    uint2* __restrict__ out_bf16,
    uint rows,
    uint cols4,
    uint tpf,
    uint mod_stride4,
    uint has_bias
) {
    mr_dequant_gate_residual_impl<int4>(
        acc_i32, x_scales, w_scales, bias, res_in, gate, out_bf16,
        rows, cols4, tpf, mod_stride4, has_bias,
        thread_position_in_grid().x, threadgroup_position_in_grid().y
    );
}

// Unified fused QKV dequant (`int4` or `uint2`) + bias + split + QK-RMSNorm + optional 3D RoPE.
template <typename Acc4T>
static __device__ __forceinline__ void mr_qkv_split_qknorm_rope_impl(
    const Acc4T* __restrict__ acc_buf,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    const uint2* __restrict__ q_norm,
    const uint2* __restrict__ k_norm,
    const float2* __restrict__ cos_tbl,
    const float2* __restrict__ sin_tbl,
    uint2* __restrict__ q_out,
    uint2* __restrict__ k_out,
    uint2* __restrict__ v_out,
    uint num_tokens,
    uint heads_num,
    float eps,
    uint has_bias,
    uint apply_q_rope,
    uint apply_k_rope,
    uint3 tgid
) {
    const uint warp = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint h = tgid.x * 4u + warp;
    const uint t = tgid.y;
    if (h >= heads_num || t >= num_tokens) return;

    const ulong hidden4 = static_cast<ulong>(heads_num) * 32ull;
    const ulong row4 = static_cast<ulong>(t) * 3ull * hidden4;
    const ulong h4 = static_cast<ulong>(h) * 32ull + lane;
    const float xs = __ldg(x_scales + t);

    float q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3;
    mr_unpack_acc4_scaled<Acc4T>(__ldg(acc_buf + row4 + h4), xs, __ldg(w_scales + h4), q0, q1, q2, q3);
    mr_unpack_acc4_scaled<Acc4T>(__ldg(acc_buf + row4 + hidden4 + h4), xs, __ldg(w_scales + hidden4 + h4), k0, k1, k2, k3);
    mr_unpack_acc4_scaled<Acc4T>(__ldg(acc_buf + row4 + 2ull * hidden4 + h4), xs, __ldg(w_scales + 2ull * hidden4 + h4), v0, v1, v2, v3);

    if (has_bias != 0u) {
        float b0, b1, b2, b3;
        mr_unpack_bf16x4(__ldg(bias + h4), b0, b1, b2, b3);
        q0 += b0; q1 += b1; q2 += b2; q3 += b3;
        mr_unpack_bf16x4(__ldg(bias + hidden4 + h4), b0, b1, b2, b3);
        k0 += b0; k1 += b1; k2 += b2; k3 += b3;
        mr_unpack_bf16x4(__ldg(bias + 2ull * hidden4 + h4), b0, b1, b2, b3);
        v0 += b0; v1 += b1; v2 += b2; v3 += b3;
    }

    const float q_inv = rsqrtf(simd_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)))) * (1.0f / 128.0f) + eps);
    const float k_inv = rsqrtf(simd_sum(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)))) * (1.0f / 128.0f) + eps);
    float qw0, qw1, qw2, qw3, kw0, kw1, kw2, kw3;
    mr_unpack_bf16x4(__ldg(q_norm + lane), qw0, qw1, qw2, qw3);
    mr_unpack_bf16x4(__ldg(k_norm + lane), kw0, kw1, kw2, kw3);
    q0 *= q_inv * qw0; q1 *= q_inv * qw1; q2 *= q_inv * qw2; q3 *= q_inv * qw3;
    k0 *= k_inv * kw0; k1 *= k_inv * kw1; k2 *= k_inv * kw2; k3 *= k_inv * kw3;

    if (apply_q_rope != 0u || apply_k_rope != 0u) {
        const ulong r_idx = static_cast<ulong>(t) * 32ull + lane;
        const float2 c = __ldg(cos_tbl + r_idx);
        const float2 s = __ldg(sin_tbl + r_idx);
        if (apply_q_rope != 0u) {
            const float nq0 = fmaf(q0, c.x, -q1 * s.x), nq1 = fmaf(q0, s.x, q1 * c.x);
            const float nq2 = fmaf(q2, c.y, -q3 * s.y), nq3 = fmaf(q2, s.y, q3 * c.y);
            q0 = nq0; q1 = nq1; q2 = nq2; q3 = nq3;
        }
        if (apply_k_rope != 0u) {
            const float nk0 = fmaf(k0, c.x, -k1 * s.x), nk1 = fmaf(k0, s.x, k1 * c.x);
            const float nk2 = fmaf(k2, c.y, -k3 * s.y), nk3 = fmaf(k2, s.y, k3 * c.y);
            k0 = nk0; k1 = nk1; k2 = nk2; k3 = nk3;
        }
    }

    const ulong out_idx = static_cast<ulong>(t) * hidden4 + h4;
    q_out[out_idx] = make_uint2(mr_pack_bf16x2_f32(q0, q1), mr_pack_bf16x2_f32(q2, q3));
    k_out[out_idx] = make_uint2(mr_pack_bf16x2_f32(k0, k1), mr_pack_bf16x2_f32(k2, k3));
    v_out[out_idx] = make_uint2(mr_pack_bf16x2_f32(v0, v1), mr_pack_bf16x2_f32(v2, v3));
}

TENSA_KERNEL_BOUNDS(128, 8) mr_qkv_i32_split_qknorm_rope_bf16(
    TENSA_GRID_PARAM,
    const int4* __restrict__ acc_i32,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    const uint2* __restrict__ q_norm,
    const uint2* __restrict__ k_norm,
    const float2* __restrict__ cos_tbl,
    const float2* __restrict__ sin_tbl,
    uint2* __restrict__ q_out,
    uint2* __restrict__ k_out,
    uint2* __restrict__ v_out,
    uint num_tokens,
    uint heads_num,
    float eps,
    uint has_bias,
    uint apply_q_rope,
    uint apply_k_rope
) {
    mr_qkv_split_qknorm_rope_impl<int4>(
        acc_i32, x_scales, w_scales, bias, q_norm, k_norm, cos_tbl, sin_tbl,
        q_out, k_out, v_out, num_tokens, heads_num, eps, has_bias, apply_q_rope, apply_k_rope,
        threadgroup_position_in_grid()
    );
}

// Stage 1 of Smooth-K: partial channel mean over 16 partitions per head (zero atomics, deterministic).
// Grid: `(heads_num, 16, 1)`, Block: `(128, 1, 1)` (`head_dim == 128`).
TENSA_KERNEL_BOUNDS(128, 8) mr_sage_k_mean_part_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ k_bf16,
    float* __restrict__ k_mean_partial,
    uint k_len,
    uint heads_num
) {
    const uint h = threadgroup_position_in_grid().x;
    const uint part = threadgroup_position_in_grid().y;
    const uint d = threadIdx.x;
    if (h >= heads_num || d >= 128u) return;

    const ulong hidden = static_cast<ulong>(heads_num) * 128ull;
    const ulong base_off = static_cast<ulong>(h) * 128ull + d;
    float acc = 0.0f;
    for (uint r = part; r < k_len; r += 16u) {
        acc += bf16_to_f32(__ldg(k_bf16 + static_cast<ulong>(r) * hidden + base_off));
    }
    const float inv = (k_len > 0u) ? (1.0f / static_cast<float>(k_len)) : 0.0f;
    k_mean_partial[(static_cast<ulong>(h) * 16ull + part) * 128ull + d] = acc * inv;
}

// Quantize Q `[q_len, H, 128]` -> head-major `Q_i8 [H, q_len, 128]` + `Q_scales [H, q_len]`
// AND block-mean `Q_mean [H, n_qb, 128]` (`BQ=64`) in one HBM pass.
// Grid: `(heads_num, ceil(q_len / 64), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 8) mr_sage_quant_pool_q_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q_bf16,
    signed char* __restrict__ q_i8_hm,
    float* __restrict__ q_scales_hm,
    float* __restrict__ q_mean_hm,
    uint q_len,
    uint heads_num
) {
    __shared__ float s_mean[4][128];
    const uint h = threadgroup_position_in_grid().x;
    const uint qb = threadgroup_position_in_grid().y;
    const uint n_qb = (q_len + 63u) >> 6;
    if (h >= heads_num || qb >= n_qb) return;

    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const uint d0 = lane * 4u;
    const ulong hidden4 = static_cast<ulong>(heads_num) * 32ull;
    const ulong h4 = static_cast<ulong>(h) * 32ull + lane;
    const uint2* q4 = reinterpret_cast<const uint2*>(q_bf16);
    uint* dst_i8_4 = reinterpret_cast<uint*>(q_i8_hm);

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    const uint q_base = qb * 64u;
    const uint valid_cnt = (q_base + 64u <= q_len) ? 64u : (q_len - q_base);

    for (uint sub = 0u; sub < 16u; ++sub) {
        const uint gr = q_base + warp * 16u + sub;
        if (gr < q_len) {
            float v0, v1, v2, v3;
            mr_unpack_bf16x4(__ldg(q4 + static_cast<ulong>(gr) * hidden4 + h4), v0, v1, v2, v3);
            m0 += v0; m1 += v1; m2 += v2; m3 += v3;

            float lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            lmax = simd_max_f32(lmax);
            const float sc = (lmax <= 1e-12f) ? 0.0f : (lmax * (1.0f / 127.0f));
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            if (lane == 0u) {
                q_scales_hm[static_cast<ulong>(h) * q_len + gr] = sc;
            }
            dst_i8_4[(static_cast<ulong>(h) * q_len + gr) * 32ull + lane] =
                mr_pack_i8x4_f32(v0, v1, v2, v3, inv);
        }
    }

    s_mean[warp][d0 + 0u] = m0;
    s_mean[warp][d0 + 1u] = m1;
    s_mean[warp][d0 + 2u] = m2;
    s_mean[warp][d0 + 3u] = m3;
    __syncthreads();

    const float inv_n = (valid_cnt > 0u) ? (1.0f / static_cast<float>(valid_cnt)) : 0.0f;
    const float tot = (s_mean[0][tid] + s_mean[1][tid]) + (s_mean[2][tid] + s_mean[3][tid]);
    q_mean_hm[(static_cast<ulong>(h) * n_qb + qb) * 128ull + tid] = tot * inv_n;
}

// Smooth-K (`K - mu_K`) + per-BK-block INT8 quantize -> head-major `K_i8 [H, k_len, 128]`
// + `K_scales [H, n_kb]` + block-mean `K_mean [H, n_kb, 128]` (`BK=64`) in ONE HBM pass.
// Grid: `(heads_num, ceil(k_len / 64), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 2) mr_sage_quant_pool_k_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ k_bf16,
    const float* __restrict__ k_mean_partial,
    signed char* __restrict__ k_i8_hm,
    float* __restrict__ k_scales_hm,
    float* __restrict__ k_mean_hm,
    uint k_len,
    uint heads_num
) {
    __shared__ float s_mu[128];
    __shared__ float s_k[64 * 128];
    __shared__ float s_mean[4][128];
    __shared__ float s_max[4];

    const uint h = threadgroup_position_in_grid().x;
    const uint kb = threadgroup_position_in_grid().y;
    const uint n_kb = (k_len + 63u) >> 6;
    if (h >= heads_num || kb >= n_kb) return;

    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const uint d0 = lane * 4u;

    float mu = 0.0f;
    const ulong mp_base = static_cast<ulong>(h) * 16ull * 128ull + tid;
#pragma unroll
    for (uint p = 0u; p < 16u; ++p) {
        mu += __ldg(k_mean_partial + mp_base + static_cast<ulong>(p) * 128ull);
    }
    s_mu[tid] = mu;
    __syncthreads();

    const float mu0 = s_mu[d0 + 0u];
    const float mu1 = s_mu[d0 + 1u];
    const float mu2 = s_mu[d0 + 2u];
    const float mu3 = s_mu[d0 + 3u];

    const ulong hidden4 = static_cast<ulong>(heads_num) * 32ull;
    const ulong h4 = static_cast<ulong>(h) * 32ull + lane;
    const uint2* k4 = reinterpret_cast<const uint2*>(k_bf16);
    const uint k_base = kb * 64u;
    const uint valid_cnt = (k_base + 64u <= k_len) ? 64u : (k_len - k_base);

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float wmax = 0.0f;

    for (uint sub = 0u; sub < 16u; ++sub) {
        const uint lr = warp * 16u + sub;
        const uint gr = k_base + lr;
        if (gr < k_len) {
            float v0, v1, v2, v3;
            mr_unpack_bf16x4(__ldg(k4 + static_cast<ulong>(gr) * hidden4 + h4), v0, v1, v2, v3);
            v0 -= mu0; v1 -= mu1; v2 -= mu2; v3 -= mu3;
            s_k[lr * 128u + d0 + 0u] = v0;
            s_k[lr * 128u + d0 + 1u] = v1;
            s_k[lr * 128u + d0 + 2u] = v2;
            s_k[lr * 128u + d0 + 3u] = v3;
            m0 += v0; m1 += v1; m2 += v2; m3 += v3;
            wmax = fmaxf(wmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }
    wmax = simd_max_f32(wmax);
    if (lane == 0u) s_max[warp] = wmax;
    s_mean[warp][d0 + 0u] = m0;
    s_mean[warp][d0 + 1u] = m1;
    s_mean[warp][d0 + 2u] = m2;
    s_mean[warp][d0 + 3u] = m3;
    __syncthreads();

    const float inv_n = (valid_cnt > 0u) ? (1.0f / static_cast<float>(valid_cnt)) : 0.0f;
    const float tot = (s_mean[0][tid] + s_mean[1][tid]) + (s_mean[2][tid] + s_mean[3][tid]);
    k_mean_hm[(static_cast<ulong>(h) * n_kb + kb) * 128ull + tid] = tot * inv_n;

    const float bmax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const float sc = (bmax <= 1e-12f) ? 0.0f : (bmax * (1.0f / 127.0f));
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0u) {
        k_scales_hm[static_cast<ulong>(h) * n_kb + kb] = sc;
    }

    uint* dst_i8_4 = reinterpret_cast<uint*>(k_i8_hm);
    for (uint sub = 0u; sub < 16u; ++sub) {
        const uint lr = warp * 16u + sub;
        const uint gr = k_base + lr;
        if (gr < k_len) {
            const float* row_k = s_k + lr * 128u + d0;
            dst_i8_4[(static_cast<ulong>(h) * k_len + gr) * 32ull + lane] =
                mr_pack_i8x4_f32(row_k[0], row_k[1], row_k[2], row_k[3], inv);
        }
    }
}

// SpargeAttn Protected Block Selector: computes `Q_mean[h, qb] @ K_mean[h, kb]^T`, preserves
// mandatory text + Sink anchor + current-frame diagonal blocks, and selects Top-K remaining
// K-blocks via fast 6-iteration binary-search threshold + 4-warp parallel compact emit.
// Supports `n_kb <= 2048` (up to 131,072 KV tokens). Grid: `(heads_num, n_qb, 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 4) mr_sparge_select_kblocks(
    TENSA_GRID_PARAM,
    const float* __restrict__ q_mean_hm,
    const float* __restrict__ k_mean_hm,
    ushort* __restrict__ active_k_blocks,
    ushort* __restrict__ active_k_counts,
    uint n_qb,
    uint n_kb,
    uint max_k,
    uint target_k,
    uint img_k_blocks,
    uint sink_protect_blocks,
    uint past_tokens,
    uint tpf,
    uint heads_num
) {
    __shared__ float s_q[128];
    __shared__ float s_scores[2048];
    __shared__ uchar s_mand[2048];
    __shared__ float s_rmin[4];
    __shared__ float s_rmax[4];
    __shared__ uint s_rcnt[4];
    __shared__ uint s_wbase[4];

    const uint h = threadgroup_position_in_grid().x;
    const uint qb = threadgroup_position_in_grid().y;
    if (h >= heads_num || qb >= n_qb || n_kb > 2048u) return;

    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;

    s_q[tid] = __ldg(q_mean_hm + (static_cast<ulong>(h) * n_qb + qb) * 128ull + tid);
    __syncthreads();

    const uint qf = (tpf > 0u) ? ((qb * 64u) / tpf) : 0u;
    const uint f_lo = (past_tokens + qf * tpf) >> 6;
    const uint f_hi = (tpf > 0u) ? ((past_tokens + (qf + 1u) * tpf - 1u) >> 6) : f_lo;
    const ulong km_head = static_cast<ulong>(h) * n_kb * 128ull;

    for (uint kb = warp; kb < n_kb; kb += 4u) {
        const float* km = k_mean_hm + km_head + static_cast<ulong>(kb) * 128ull;
        const uint d = lane * 4u;
        float dot = fmaf(s_q[d + 0u], __ldg(km + d + 0u),
                    fmaf(s_q[d + 1u], __ldg(km + d + 1u),
                    fmaf(s_q[d + 2u], __ldg(km + d + 2u),
                         s_q[d + 3u] * __ldg(km + d + 3u))));
        dot = simd_sum(dot);
        if (lane == 0u) {
            s_scores[kb] = dot;
            const bool mand = (kb >= img_k_blocks)
                           || (kb < sink_protect_blocks)
                           || (kb >= f_lo && kb <= f_hi);
            s_mand[kb] = mand ? 1u : 0u;
        }
    }
    __syncthreads();

    float lmin = INFINITY;
    float lmax = -INFINITY;
    uint lmand = 0u;
    for (uint kb = tid; kb < n_kb; kb += 128u) {
        if (s_mand[kb] != 0u) {
            lmand += 1u;
        } else {
            const float v = s_scores[kb];
            lmin = fminf(lmin, v);
            lmax = fmaxf(lmax, v);
        }
    }
    lmin = simd_min_f32(lmin);
    lmax = simd_max_f32(lmax);
    lmand = simd_sum(lmand);
    if (lane == 0u) {
        s_rmin[warp] = lmin;
        s_rmax[warp] = lmax;
        s_rcnt[warp] = lmand;
    }
    __syncthreads();

    const uint mand_cnt = (s_rcnt[0] + s_rcnt[1]) + (s_rcnt[2] + s_rcnt[3]);
    const uint eff_target = (target_k < n_kb) ? ((target_k < max_k) ? target_k : max_k) : ((n_kb < max_k) ? n_kb : max_k);
    const ulong list_off = (static_cast<ulong>(h) * n_qb + qb) * max_k;
    ushort* dst_list = active_k_blocks + list_off;

    if (eff_target >= n_kb) {
        for (uint kb = tid; kb < n_kb; kb += 128u) {
            dst_list[kb] = static_cast<ushort>(kb);
        }
        if (tid == 0u) {
            active_k_counts[static_cast<ulong>(h) * n_qb + qb] = static_cast<ushort>(n_kb);
        }
        return;
    }

    float lo = fminf(fminf(s_rmin[0], s_rmin[1]), fminf(s_rmin[2], s_rmin[3]));
    float hi = fmaxf(fmaxf(s_rmax[0], s_rmax[1]), fmaxf(s_rmax[2], s_rmax[3]));
    const uint rem_budget = (eff_target > mand_cnt) ? (eff_target - mand_cnt) : 0u;

    // 7-iteration binary search narrows threshold to < 1% of range in minimal barriers.
    if (rem_budget > 0u && hi > lo) {
        for (uint iter = 0u; iter < 7u; ++iter) {
            const float mid = 0.5f * (lo + hi);
            uint cnt = 0u;
            for (uint kb = tid; kb < n_kb; kb += 128u) {
                if (s_mand[kb] == 0u && s_scores[kb] >= mid) cnt += 1u;
            }
            cnt = simd_sum(cnt);
            if (lane == 0u) s_rcnt[warp] = cnt;
            __syncthreads();
            const uint tot = (s_rcnt[0] + s_rcnt[1]) + (s_rcnt[2] + s_rcnt[3]);
            if (tot >= rem_budget) {
                lo = mid;
            } else {
                hi = mid;
            }
            __syncthreads();
        }
    }

    // 4-warp parallel contiguous-chunk compact emit (preserves ascending `kb` order!).
    const float thresh = (rem_budget > 0u) ? lo : INFINITY;
    const uint chunk = (n_kb + 3u) >> 2;
    const uint w_start = warp * chunk;
    const uint w_end = (w_start + chunk < n_kb) ? (w_start + chunk) : n_kb;

    uint w_cnt = 0u;
    for (uint base = w_start; base < w_end; base += 32u) {
        const uint kb = base + lane;
        const bool keep = (kb < w_end) && (s_mand[kb] != 0u || s_scores[kb] >= thresh);
        const uint mask = __ballot_sync(TENSA_FULL_MASK, keep);
        w_cnt += __popc(mask);
    }
    if (lane == 0u) s_rcnt[warp] = w_cnt;
    __syncthreads();

    if (tid == 0u) {
        uint acc = 0u;
        for (uint w = 0u; w < 4u; ++w) {
            s_wbase[w] = acc;
            acc += s_rcnt[w];
        }
        active_k_counts[static_cast<ulong>(h) * n_qb + qb] =
            static_cast<ushort>((acc < max_k) ? acc : max_k);
    }
    __syncthreads();

    uint cursor = s_wbase[warp];
    for (uint base = w_start; base < w_end; base += 32u) {
        const uint kb = base + lane;
        const bool keep = (kb < w_end) && (s_mand[kb] != 0u || s_scores[kb] >= thresh);
        const uint mask = __ballot_sync(TENSA_FULL_MASK, keep);
        if (keep) {
            const uint rank = __popc(mask & ((1u << lane) - 1u));
            const uint pos = cursor + rank;
            if (pos < max_k) {
                dst_list[pos] = static_cast<ushort>(kb);
            }
        }
        cursor += __popc(mask);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void mr_mma_m16n8k32_s8(
    int (&d)[4], const uint (&a)[4], const uint (&b)[2], const int (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

static __device__ __forceinline__ uint mr_swz_i8_128(uint r, uint c) {
    return (r << 7) | (((c >> 4) ^ (r & 7u)) << 4) | (c & 15u);
}

static __device__ __forceinline__ void mr_sage_load_k_i8_async(
    signed char* smem,
    const signed char* gmem_head,
    uint row_start,
    uint row_limit,
    uint tid
) {
    // 64 rows * 128 B = 512 x 16B chunks = 4 iterations for 128 threads.
    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint r = idx >> 3;
        const uint c16 = idx & 7u;
        signed char* dst = smem + mr_swz_i8_128(r, c16 << 4);
        const uint gr = row_start + r;
        if (gr < row_limit) {
            tensa_cp_async_16(dst, gmem_head + static_cast<ulong>(gr) * 128ull + (c16 << 4));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}
#endif

// Unified SageAttention (INT8 m16n8k32 QK^T + BF16 m16n8k16 or FP8 E4M3 m16n8k32 P@V)
// supporting BOTH Dense (`is_sparse == 0`) and SpargeAttn Protected Block-Sparse (`is_sparse != 0`).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool FP8_V>
static __device__ __forceinline__ void mr_sdpa_sage_d128_impl(
    const signed char* __restrict__ q_i8_hm,
    const float* __restrict__ q_scales_hm,
    const signed char* __restrict__ k_i8_hm,
    const float* __restrict__ k_scales_hm,
    const void* __restrict__ v_raw,
    const float* __restrict__ v_scales_hm,
    const ushort* __restrict__ active_k_blocks,
    const ushort* __restrict__ active_k_counts,
    bf16_t* __restrict__ out_bf16,
    uint q_len,
    uint k_len,
    uint heads_num,
    uint max_k,
    float scale,
    uint is_sparse,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 64u;
    constexpr uint MAX_D = 128u;
    constexpr uint K_D_STEPS = 4u;
    constexpr uint D_TILES = 16u;
    constexpr uint N_TILES = 8u;
    constexpr uint K_STEPS = FP8_V ? 2u : 4u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float FA4_RESCALE_TAU = FP8_V ? 0.0f : 4.0f;
    constexpr float P_SCALE_FP8 = 448.0f;
    constexpr float INV_P_SCALE_FP8 = 1.0f / 448.0f;

    const uint h = tgid.x;
    const uint qb = tgid.y;
    const uint q_start = qb * BQ;
    const uint n_qb = (q_len + BQ - 1u) / BQ;
    const uint n_kb = (k_len + BK - 1u) / BK;
    if (h >= heads_num || q_start >= q_len || k_len == 0u) return;

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint ldm_b_col_u8 = ((lane >> 3) & 1u) * 16u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const ulong hidden = static_cast<ulong>(heads_num) * MAX_D;
    const ulong head_off = static_cast<ulong>(h) * MAX_D;
    const float scale_log2e = scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    const signed char* q_head = q_i8_hm + static_cast<ulong>(h) * q_len * MAX_D;
    const float* q_sc_head = q_scales_hm + static_cast<ulong>(h) * q_len;
    const signed char* k_head = k_i8_hm + static_cast<ulong>(h) * k_len * MAX_D;
    const float* k_sc_head = k_scales_hm + static_cast<ulong>(h) * n_kb;

    const float q_sc0 = (gr0 < q_len) ? __ldg(q_sc_head + gr0) : 0.0f;
    const float q_sc1 = (gr1 < q_len) ? __ldg(q_sc_head + gr1) : 0.0f;

    uint q_frag[K_D_STEPS][4];
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 32u + tid4 * 4u;
        const uint d1 = d0 + 16u;
        q_frag[dk][0] = (gr0 < q_len) ? __ldg(reinterpret_cast<const uint*>(q_head + static_cast<ulong>(gr0) * MAX_D + d0)) : 0u;
        q_frag[dk][1] = (gr1 < q_len) ? __ldg(reinterpret_cast<const uint*>(q_head + static_cast<ulong>(gr1) * MAX_D + d0)) : 0u;
        q_frag[dk][2] = (gr0 < q_len) ? __ldg(reinterpret_cast<const uint*>(q_head + static_cast<ulong>(gr0) * MAX_D + d1)) : 0u;
        q_frag[dk][3] = (gr1 < q_len) ? __ldg(reinterpret_cast<const uint*>(q_head + static_cast<ulong>(gr1) * MAX_D + d1)) : 0u;
    }

    __shared__ __align__(16) signed char sK[BK * MAX_D];
    __shared__ __align__(16) uchar sV_bytes[2][FP8_V ? (MAX_D * BK) : (BK * MAX_D * 2u)];

    const bf16_t* v_bf16 = static_cast<const bf16_t*>(v_raw);
    const uchar* v_fp8_head = static_cast<const uchar*>(v_raw) + static_cast<ulong>(h) * n_kb * MAX_D * BK;
    const bool vec8_v = !FP8_V && ((reinterpret_cast<size_t>(v_bf16 + head_off) & 15u) == 0u);

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const ushort* k_list = (is_sparse != 0u)
        ? (active_k_blocks + (static_cast<ulong>(h) * n_qb + qb) * max_k)
        : nullptr;
    const uint n_iters = (is_sparse != 0u)
        ? static_cast<uint>(__ldg(active_k_counts + static_cast<ulong>(h) * n_qb + qb))
        : n_kb;
    if (n_iters == 0u) return;

    const uint first_kb = (is_sparse != 0u) ? static_cast<uint>(__ldg(k_list + 0u)) : 0u;
    mr_sage_load_k_i8_async(sK, k_head, first_kb * BK, k_len, tid);
    tensa_cp_async_commit();

    for (uint it = 0u; it < n_iters; ++it) {
        const uint kb = (is_sparse != 0u) ? static_cast<uint>(__ldg(k_list + it)) : it;
        const uint k0 = kb * BK;
        const uint cur_v = it & 1u;
        if constexpr (FP8_V) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            mr_sage2_load_v_fp8_async(sV_bytes[cur_v], v_fp8_head + static_cast<ulong>(kb) * MAX_D * BK, tid);
#endif
        } else {
            mr_fa2_load_swz_async<BK, MAX_D, 128u>(
                reinterpret_cast<ushort*>(sV_bytes[cur_v]), v_bf16 + head_off, k0, k_len, MAX_D, hidden, tid, vec8_v);
        }
        tensa_cp_async_commit();
        tensa_cp_async_wait<1>();
        __syncthreads();

        int s_i32[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_i32[ni][0] = 0; s_i32[ni][1] = 0; s_i32[ni][2] = 0; s_i32[ni][3] = 0;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 32u + ldm_b_col_u8;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ni += 2u) {
                uint bf4[4];
                tensa_ldmatrix_x4(bf4, sK + mr_swz_i8_128(ni * 8u + ldm_b_row, k_col));
                const uint b0[2] = {bf4[0], bf4[1]}, b1[2] = {bf4[2], bf4[3]};
                mr_mma_m16n8k32_s8(s_i32[ni], q_frag[dk], b0, s_i32[ni]);
                mr_mma_m16n8k32_s8(s_i32[ni + 1u], q_frag[dk], b1, s_i32[ni + 1u]);
            }
        }

        const float k_sc = __ldg(k_sc_head + kb);
        const float sc0 = q_sc0 * k_sc * scale_log2e;
        const float sc1 = q_sc1 * k_sc * scale_log2e;
        const bool full_valid = (k0 + BK <= k_len);

        float s_acc[N_TILES][4];
        float m0_blk = -INFINITY, m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            if (full_valid) {
                s_acc[ni][0] = static_cast<float>(s_i32[ni][0]) * sc0;
                s_acc[ni][1] = static_cast<float>(s_i32[ni][1]) * sc0;
                s_acc[ni][2] = static_cast<float>(s_i32[ni][2]) * sc1;
                s_acc[ni][3] = static_cast<float>(s_i32[ni][3]) * sc1;
            } else {
                const uint c0 = k0 + ni * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                s_acc[ni][0] = (c0 < k_len) ? (static_cast<float>(s_i32[ni][0]) * sc0) : -INFINITY;
                s_acc[ni][1] = (c1 < k_len) ? (static_cast<float>(s_i32[ni][1]) * sc0) : -INFINITY;
                s_acc[ni][2] = (c0 < k_len) ? (static_cast<float>(s_i32[ni][2]) * sc1) : -INFINITY;
                s_acc[ni][3] = (c1 < k_len) ? (static_cast<float>(s_i32[ni][3]) * sc1) : -INFINITY;
            }
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        const bool rescale0 = (m0_blk > -INFINITY) && (m0 == -INFINITY || m0_blk > m0 + FA4_RESCALE_TAU);
        const bool rescale1 = (m1_blk > -INFINITY) && (m1 == -INFINITY || m1_blk > m1 + FA4_RESCALE_TAU);
        const float m0_new = rescale0 ? fmaxf(m0, m0_blk) : m0;
        const float m1_new = rescale1 ? fmaxf(m1, m1_blk) : m1;
        const float alpha0 =
            (rescale0 && m0 > -INFINITY && m0_new > -INFINITY) ? mr_fa4_exp2f(m0 - m0_new) : 1.0f;
        const float alpha1 =
            (rescale1 && m1 > -INFINITY && m1_new > -INFINITY) ? mr_fa4_exp2f(m1 - m1_new) : 1.0f;
        if (it > 0u && ((rescale0 && alpha0 < 1.0f) || (rescale1 && alpha1 < 1.0f))) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
            }
        }
        if (rescale0 && m0 > -INFINITY) l0 *= alpha0;
        if (rescale1 && m1 > -INFINITY) l1 *= alpha1;

        const float m0_safe = (m0_new > -INFINITY) ? m0_new : 0.0f;
        const float m1_safe = (m1_new > -INFINITY) ? m1_new : 0.0f;
        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f, sum1 = 0.0f;
        if constexpr (FP8_V) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint n0 = kt * 4u, n1 = n0 + 1u, n2 = n0 + 2u, n3 = n0 + 3u;
                const float a00 = mr_fa4_exp2f(s_acc[n0][0] - m0_safe), a01 = mr_fa4_exp2f(s_acc[n0][1] - m0_safe);
                const float a10 = mr_fa4_exp2f(s_acc[n0][2] - m1_safe), a11 = mr_fa4_exp2f(s_acc[n0][3] - m1_safe);
                const float b00 = mr_fa4_exp2f(s_acc[n1][0] - m0_safe), b01 = mr_fa4_exp2f(s_acc[n1][1] - m0_safe);
                const float b10 = mr_fa4_exp2f(s_acc[n1][2] - m1_safe), b11 = mr_fa4_exp2f(s_acc[n1][3] - m1_safe);
                const float c00 = mr_fa4_exp2f(s_acc[n2][0] - m0_safe), c01 = mr_fa4_exp2f(s_acc[n2][1] - m0_safe);
                const float c10 = mr_fa4_exp2f(s_acc[n2][2] - m1_safe), c11 = mr_fa4_exp2f(s_acc[n2][3] - m1_safe);
                const float d00 = mr_fa4_exp2f(s_acc[n3][0] - m0_safe), d01 = mr_fa4_exp2f(s_acc[n3][1] - m0_safe);
                const float d10 = mr_fa4_exp2f(s_acc[n3][2] - m1_safe), d11 = mr_fa4_exp2f(s_acc[n3][3] - m1_safe);
                sum0 += ((a00 + a01) + (b00 + b01)) + ((c00 + c01) + (d00 + d01));
                sum1 += ((a10 + a11) + (b10 + b11)) + ((c10 + c11) + (d10 + d11));
                p_frag[kt][0] = static_cast<uint>(mr_f32x2_to_e4m3x2(a00 * P_SCALE_FP8, a01 * P_SCALE_FP8))
                              | (static_cast<uint>(mr_f32x2_to_e4m3x2(b00 * P_SCALE_FP8, b01 * P_SCALE_FP8)) << 16);
                p_frag[kt][1] = static_cast<uint>(mr_f32x2_to_e4m3x2(a10 * P_SCALE_FP8, a11 * P_SCALE_FP8))
                              | (static_cast<uint>(mr_f32x2_to_e4m3x2(b10 * P_SCALE_FP8, b11 * P_SCALE_FP8)) << 16);
                p_frag[kt][2] = static_cast<uint>(mr_f32x2_to_e4m3x2(c00 * P_SCALE_FP8, c01 * P_SCALE_FP8))
                              | (static_cast<uint>(mr_f32x2_to_e4m3x2(d00 * P_SCALE_FP8, d01 * P_SCALE_FP8)) << 16);
                p_frag[kt][3] = static_cast<uint>(mr_f32x2_to_e4m3x2(c10 * P_SCALE_FP8, c11 * P_SCALE_FP8))
                              | (static_cast<uint>(mr_f32x2_to_e4m3x2(d10 * P_SCALE_FP8, d11 * P_SCALE_FP8)) << 16);
            }
#endif
        } else {
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint n0 = kt * 2u, n1 = n0 + 1u;
                const float p00 = mr_fa4_exp2f(s_acc[n0][0] - m0_safe), p01 = mr_fa4_exp2f(s_acc[n0][1] - m0_safe);
                const float p10 = mr_fa4_exp2f(s_acc[n0][2] - m1_safe), p11 = mr_fa4_exp2f(s_acc[n0][3] - m1_safe);
                const float q00 = mr_fa4_exp2f(s_acc[n1][0] - m0_safe), q01 = mr_fa4_exp2f(s_acc[n1][1] - m0_safe);
                const float q10 = mr_fa4_exp2f(s_acc[n1][2] - m1_safe), q11 = mr_fa4_exp2f(s_acc[n1][3] - m1_safe);
                sum0 += (p00 + p01) + (q00 + q01);
                sum1 += (p10 + p11) + (q10 + q11);
                p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
                p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
                p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
                p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
            }
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new; m1 = m1_new; l0 += sum0; l1 += sum1;

        tensa_cp_async_wait<0>();
        __syncthreads();

        if (it + 1u < n_iters) {
            const uint next_kb = (is_sparse != 0u) ? static_cast<uint>(__ldg(k_list + it + 1u)) : (it + 1u);
            mr_sage_load_k_i8_async(sK, k_head, next_kb * BK, k_len, tid);
            tensa_cp_async_commit();
        }

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; nt += 2u) {
                uint bf4[4];
                if constexpr (FP8_V) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                    const uint k_col = kt * 32u + ldm_b_col_u8;
                    tensa_ldmatrix_x4(bf4, sV_bytes[cur_v] + mr_swz64_u8(nt * 8u + ldm_b_row, k_col));
                    const uint b0[2] = {bf4[0], bf4[1]}, b1[2] = {bf4[2], bf4[3]};
                    mr_mma_m16n8k32_e4m3(o_acc[nt], p_frag[kt], b0, o_acc[nt]);
                    mr_mma_m16n8k32_e4m3(o_acc[nt + 1u], p_frag[kt], b1, o_acc[nt + 1u]);
#endif
                } else {
                    const uint v_row = kt * 16u + ldm_r16;
                    tensa_ldmatrix_x4_trans(
                        bf4, reinterpret_cast<ushort*>(sV_bytes[cur_v]) + mr_swz_d<MAX_D>(v_row, nt * 8u + ldm4_c8));
                    const uint b0[2] = {bf4[0], bf4[1]}, b1[2] = {bf4[2], bf4[3]};
                    tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], b0, o_acc[nt]);
                    tensa_mma_m16n8k16_bf16(o_acc[nt + 1u], p_frag[kt], b1, o_acc[nt + 1u]);
                }
            }
        }
    }

    const float inv_num = FP8_V ? INV_P_SCALE_FP8 : 1.0f;
    const float inv0 = (l0 > 0.0f) ? (inv_num / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (inv_num / l1) : 0.0f;
    const float* v_sc_head = FP8_V ? (v_scales_hm + static_cast<ulong>(h) * MAX_D) : nullptr;
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const float vs0 = FP8_V ? __ldg(v_sc_head + gd0) : 1.0f;
        const float vs1 = FP8_V ? __ldg(v_sc_head + gd0 + 1u) : 1.0f;
        if (gr0 < q_len) {
            bf16_t* dst = out_bf16 + static_cast<ulong>(gr0) * hidden + head_off;
            *reinterpret_cast<uint*>(dst + gd0) =
                tensa_f32x2_to_bf16x2(o_acc[nt][0] * (inv0 * vs0), o_acc[nt][1] * (inv0 * vs1));
        }
        if (gr1 < q_len) {
            bf16_t* dst = out_bf16 + static_cast<ulong>(gr1) * hidden + head_off;
            *reinterpret_cast<uint*>(dst + gd0) =
                tensa_f32x2_to_bf16x2(o_acc[nt][2] * (inv1 * vs0), o_acc[nt][3] * (inv1 * vs1));
        }
    }
}
#endif

TENSA_KERNEL_BOUNDS(128, 2) mr_sdpa_sage_i8_d128_bf16(
    TENSA_GRID_PARAM,
    const signed char* __restrict__ q_i8_hm,
    const float* __restrict__ q_scales_hm,
    const signed char* __restrict__ k_i8_hm,
    const float* __restrict__ k_scales_hm,
    const bf16_t* __restrict__ v_bf16,
    const ushort* __restrict__ active_k_blocks,
    const ushort* __restrict__ active_k_counts,
    bf16_t* __restrict__ out_bf16,
    uint q_len,
    uint k_len,
    uint heads_num,
    uint max_k,
    float scale,
    uint is_sparse
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mr_sdpa_sage_d128_impl<false>(
        q_i8_hm, q_scales_hm, k_i8_hm, k_scales_hm, v_bf16, nullptr,
        active_k_blocks, active_k_counts, out_bf16,
        q_len, k_len, heads_num, max_k, scale, is_sparse, threadgroup_position_in_grid()
    );
#endif
}

// ============================================================================
// 10. DES-592 Phase 2C: SageAttention2 (`SM89+/SM120` INT8 QK^T + FP8 E4M3 P@V)
// ============================================================================

TENSA_KERNEL_BOUNDS(128, 8) mr_sage_v_absmax_part_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ v_bf16,
    float* __restrict__ v_max_partial,
    uint k_len,
    uint heads_num
) {
    const uint h = threadgroup_position_in_grid().x;
    const uint part = threadgroup_position_in_grid().y;
    const uint d = threadIdx.x;
    if (h >= heads_num || d >= 128u) return;

    const ulong hidden = static_cast<ulong>(heads_num) * 128ull;
    const ulong base_off = static_cast<ulong>(h) * 128ull + d;
    float mx = 0.0f;
    for (uint r = part; r < k_len; r += 16u) {
        mx = fmaxf(mx, fabsf(bf16_to_f32(__ldg(v_bf16 + static_cast<ulong>(r) * hidden + base_off))));
    }
    v_max_partial[(static_cast<ulong>(h) * 16ull + part) * 128ull + d] = mx;
}

TENSA_KERNEL_BOUNDS(128, 4) mr_sage_quant_pack_v_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ v_bf16,
    const float* __restrict__ v_max_partial,
    uchar* __restrict__ v_fp8_t,
    float* __restrict__ v_scales_hm,
    uint k_len,
    uint heads_num
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ float s_inv[128];
    __shared__ __align__(16) uchar s_vt[128 * 64];

    const uint h = threadgroup_position_in_grid().x;
    const uint kb = threadgroup_position_in_grid().y;
    const uint n_kb = (k_len + 63u) >> 6;
    if (h >= heads_num || kb >= n_kb) return;

    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const uint d0 = lane * 4u;

    float mx = 0.0f;
    const ulong mp_base = static_cast<ulong>(h) * 16ull * 128ull + tid;
#pragma unroll
    for (uint p = 0u; p < 16u; ++p) {
        mx = fmaxf(mx, __ldg(v_max_partial + mp_base + static_cast<ulong>(p) * 128ull));
    }
    const float sc = (mx <= 1e-12f) ? 0.0f : (mx * (1.0f / 448.0f));
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    s_inv[tid] = inv;
    if (kb == 0u) v_scales_hm[static_cast<ulong>(h) * 128ull + tid] = sc;
    __syncthreads();

    const float inv0 = s_inv[d0 + 0u], inv1 = s_inv[d0 + 1u], inv2 = s_inv[d0 + 2u], inv3 = s_inv[d0 + 3u];
    const ulong hidden4 = static_cast<ulong>(heads_num) * 32ull;
    const ulong h4 = static_cast<ulong>(h) * 32ull + lane;
    const uint2* v4 = reinterpret_cast<const uint2*>(v_bf16);
    const uint k_base = kb * 64u;

    for (uint sub = 0u; sub < 16u; ++sub) {
        const uint lr = warp * 16u + sub;
        const uint gr = k_base + lr;
        const uint pi_r = (lr & ~15u) | (lr & 1u) | ((lr & 8u) >> 2) | ((lr & 6u) << 1);
        if (gr < k_len) {
            float f0, f1, f2, f3;
            mr_unpack_bf16x4(__ldg(v4 + static_cast<ulong>(gr) * hidden4 + h4), f0, f1, f2, f3);
            const ushort p01 = mr_f32x2_to_e4m3x2(f0 * inv0, f1 * inv1);
            const ushort p23 = mr_f32x2_to_e4m3x2(f2 * inv2, f3 * inv3);
            s_vt[(d0 + 0u) * 64u + pi_r] = static_cast<uchar>(p01 & 0xFFu);
            s_vt[(d0 + 1u) * 64u + pi_r] = static_cast<uchar>(p01 >> 8);
            s_vt[(d0 + 2u) * 64u + pi_r] = static_cast<uchar>(p23 & 0xFFu);
            s_vt[(d0 + 3u) * 64u + pi_r] = static_cast<uchar>(p23 >> 8);
        } else {
            s_vt[(d0 + 0u) * 64u + pi_r] = 0u;
            s_vt[(d0 + 1u) * 64u + pi_r] = 0u;
            s_vt[(d0 + 2u) * 64u + pi_r] = 0u;
            s_vt[(d0 + 3u) * 64u + pi_r] = 0u;
        }
    }
    __syncthreads();

    uint4* dst4 = reinterpret_cast<uint4*>(v_fp8_t + (static_cast<ulong>(h) * n_kb + kb) * 128ull * 64ull);
    const uint4* src4 = reinterpret_cast<const uint4*>(s_vt);
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) dst4[tid + i * 128u] = src4[tid + i * 128u];
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) mr_sdpa_sage2_fp8_d128_bf16(
    TENSA_GRID_PARAM,
    const signed char* __restrict__ q_i8_hm,
    const float* __restrict__ q_scales_hm,
    const signed char* __restrict__ k_i8_hm,
    const float* __restrict__ k_scales_hm,
    const uchar* __restrict__ v_fp8_t,
    const float* __restrict__ v_scales_hm,
    const ushort* __restrict__ active_k_blocks,
    const ushort* __restrict__ active_k_counts,
    bf16_t* __restrict__ out_bf16,
    uint q_len,
    uint k_len,
    uint heads_num,
    uint max_k,
    float scale,
    uint is_sparse
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    mr_sdpa_sage_d128_impl<true>(
        q_i8_hm, q_scales_hm, k_i8_hm, k_scales_hm, v_fp8_t, v_scales_hm,
        active_k_blocks, active_k_counts, out_bf16,
        q_len, k_len, heads_num, max_k, scale, is_sparse, threadgroup_position_in_grid()
    );
#endif
}

// ============================================================================
// 11. DES-592 Round 3: SM89+/SM120 Native FP8 E4M3 W8A8 DiT GEMM Wrappers
// ============================================================================

TENSA_KERNEL_BOUNDS(256, 4) mr_quantize_rowwise_fp8(
    TENSA_GRID_PARAM,
    const uint2* __restrict__ x_bf16,
    uint* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    uint valid_rows,
    uint cols4
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ float s_max[8];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const ulong base4 = static_cast<ulong>(row) * cols4;

    if (row >= valid_rows) {
        for (uint c4 = tid; c4 < cols4; c4 += 256u) out_fp8[base4 + c4] = 0u;
        return;
    }

    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    float lmax = 0.0f;
    for (uint c4 = tid; c4 < cols4; c4 += 256u) {
        float v0, v1, v2, v3;
        mr_unpack_bf16x4(__ldg(x_bf16 + base4 + c4), v0, v1, v2, v3);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    const float inv = mr_block_quant_inv_scale(lmax, 1.0f / 448.0f, s_max, out_scales, row, warp, lane);
    for (uint c4 = tid; c4 < cols4; c4 += 256u) {
        float v0, v1, v2, v3;
        mr_unpack_bf16x4(__ldg(x_bf16 + base4 + c4), v0, v1, v2, v3);
        const uint lo = static_cast<uint>(mr_f32x2_to_e4m3x2(v0 * inv, v1 * inv));
        const uint hi = static_cast<uint>(mr_f32x2_to_e4m3x2(v2 * inv, v3 * inv));
        out_fp8[base4 + c4] = lo | (hi << 16);
    }
#endif
}

TENSA_KERNEL_BOUNDS(256, 4) mr_adaln_modulate_quantize_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ shift,
    const bf16_t* __restrict__ scale,
    uchar* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    uint valid_rows,
    uint dim,
    uint tpf,
    float eps,
    uint mod_stride
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    mr_adaln_modulate_quantize_impl<true>(
        x, shift, scale, out_fp8, out_scales, valid_rows, dim, tpf, eps, mod_stride,
        threadgroup_position_in_grid().x
    );
#endif
}

TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_bf16_to_bf16_vec4_epilogue(
    TENSA_GRID_PARAM,
    const uint2* __restrict__ acc_bf16,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    uint2* __restrict__ out_bf16,
    uint valid_rows,
    uint cols4,
    uint has_bias
) {
    mr_dequant_vec4_epilogue_impl<uint2>(
        acc_bf16, x_scales, w_scales, bias, out_bf16, valid_rows, cols4, has_bias,
        thread_position_in_grid().x, threadgroup_position_in_grid().y
    );
}

TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_bf16_gelu_quantize_fp8(
    TENSA_GRID_PARAM,
    const uint2* __restrict__ acc_bf16,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    uint* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    uint valid_rows,
    uint cols4,
    uint has_bias
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    mr_dequant_gelu_quantize_impl<true>(
        acc_bf16, x_scales, reinterpret_cast<const float*>(w_scales),
        reinterpret_cast<const bf16_t*>(bias), out_fp8, out_scales,
        valid_rows, cols4 << 2, has_bias, threadgroup_position_in_grid().x
    );
#endif
}

TENSA_KERNEL_BOUNDS(256, 4) mr_dequant_bf16_gate_residual_bf16(
    TENSA_GRID_PARAM,
    const uint2* __restrict__ acc_bf16,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    const uint2* __restrict__ res_in,
    const uint2* __restrict__ gate,
    uint2* __restrict__ out_bf16,
    uint valid_rows,
    uint cols4,
    uint tpf,
    uint mod_stride4,
    uint has_bias
) {
    mr_dequant_gate_residual_impl<uint2>(
        acc_bf16, x_scales, w_scales, bias, res_in, gate, out_bf16,
        valid_rows, cols4, tpf, mod_stride4, has_bias,
        thread_position_in_grid().x, threadgroup_position_in_grid().y
    );
}

TENSA_KERNEL_BOUNDS(128, 8) mr_qkv_bf16_split_qknorm_rope_bf16(
    TENSA_GRID_PARAM,
    const uint2* __restrict__ acc_bf16,
    const float* __restrict__ x_scales,
    const float4* __restrict__ w_scales,
    const uint2* __restrict__ bias,
    const uint2* __restrict__ q_norm,
    const uint2* __restrict__ k_norm,
    const float2* __restrict__ cos_tbl,
    const float2* __restrict__ sin_tbl,
    uint2* __restrict__ q_out,
    uint2* __restrict__ k_out,
    uint2* __restrict__ v_out,
    uint num_tokens,
    uint heads_num,
    float eps,
    uint has_bias,
    uint apply_q_rope,
    uint apply_k_rope
) {
    mr_qkv_split_qknorm_rope_impl<uint2>(
        acc_bf16, x_scales, w_scales, bias, q_norm, k_norm, cos_tbl, sin_tbl,
        q_out, k_out, v_out, num_tokens, heads_num, eps, has_bias, apply_q_rope, apply_k_rope,
        threadgroup_position_in_grid()
    );
}
