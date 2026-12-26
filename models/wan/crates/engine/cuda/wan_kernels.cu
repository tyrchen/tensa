// Wan 2.2 DiT, UMT5-XXL, and 3D Causal Video VAE CUDA kernels (optimized SM80+ Tensor Core FA2,
// vectorized norms/elementwise, warp-parallel VAE attention, and vec8 3D im2col).

__device__ __forceinline__ float wan_gelu_tanh_f32(float x) {
    const float k = 0.7978845608028654f;
    float inner = k * (x + 0.044715f * x * x * x);
    if (inner > 10.0f) inner = 10.0f;
    if (inner < -10.0f) inner = -10.0f;
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ uint wan_pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return tensa_f32x2_to_bf16x2(lo, hi);
#else
    return static_cast<uint>(f32_to_bf16(lo)) | (static_cast<uint>(f32_to_bf16(hi)) << 16);
#endif
}

TENSA_KERNEL_BOUNDS(256, 4) wan_layernorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* out,
    uint d_dim,
    float eps,
    uint has_affine
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(d_dim);
    const bf16_t* x_row = x + base;
    bf16_t* o_row = out + base;

    const bool vec8 = ((d_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(o_row) & 15u) == 0u)
        && (has_affine == 0u
            || (((reinterpret_cast<size_t>(weight) & 15u) == 0u)
                && ((reinterpret_cast<size_t>(bias) & 15u) == 0u)));

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    if (vec8) {
        const uint d8 = d_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        for (uint i = tid; i < d8; i += 256u) {
            const uint4 xr = __ldg(x4 + i);
            const float v0 = bf16_to_f32(xr.x & 0xffffu), v1 = bf16_to_f32(xr.x >> 16);
            const float v2 = bf16_to_f32(xr.y & 0xffffu), v3 = bf16_to_f32(xr.y >> 16);
            const float v4 = bf16_to_f32(xr.z & 0xffffu), v5 = bf16_to_f32(xr.z >> 16);
            const float v6 = bf16_to_f32(xr.w & 0xffffu), v7 = bf16_to_f32(xr.w >> 16);
            local_sum += ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
            local_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                       fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, local_sq))))))));
        }
    } else {
        for (uint c = tid; c < d_dim; c += 256u) {
            const float v = bf16_to_f32(__ldg(x_row + c));
            local_sum += v;
            local_sq = fmaf(v, v, local_sq);
        }
    }

    local_sum = simd_sum(local_sum);
    local_sq = simd_sum(local_sq);
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    if (lane == 0u) {
        s_sum[warp] = local_sum;
        s_sq[warp] = local_sq;
    }
    __syncthreads();
    if (warp == 0u) {
        float sm = (lane < 8u) ? s_sum[lane] : 0.0f;
        float sq = (lane < 8u) ? s_sq[lane] : 0.0f;
        sm = simd_sum(sm);
        sq = simd_sum(sq);
        if (lane == 0u) {
            s_sum[0] = sm;
            s_sq[0] = sq;
        }
    }
    __syncthreads();

    const float inv_d = 1.0f / static_cast<float>(d_dim);
    const float mean = s_sum[0] * inv_d;
    const float var = fmaxf(s_sq[0] * inv_d - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + eps);

    if (vec8) {
        const uint d8 = d_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        uint4* o4 = reinterpret_cast<uint4*>(o_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        const uint4* b4 = reinterpret_cast<const uint4*>(bias);
        for (uint i = tid; i < d8; i += 256u) {
            const uint4 xr = __ldg(x4 + i);
            float v0 = (bf16_to_f32(xr.x & 0xffffu) - mean) * inv_std;
            float v1 = (bf16_to_f32(xr.x >> 16)     - mean) * inv_std;
            float v2 = (bf16_to_f32(xr.y & 0xffffu) - mean) * inv_std;
            float v3 = (bf16_to_f32(xr.y >> 16)     - mean) * inv_std;
            float v4 = (bf16_to_f32(xr.z & 0xffffu) - mean) * inv_std;
            float v5 = (bf16_to_f32(xr.z >> 16)     - mean) * inv_std;
            float v6 = (bf16_to_f32(xr.w & 0xffffu) - mean) * inv_std;
            float v7 = (bf16_to_f32(xr.w >> 16)     - mean) * inv_std;
            if (has_affine != 0u) {
                const uint4 wr = __ldg(w4 + i);
                const uint4 br = __ldg(b4 + i);
                v0 = fmaf(v0, bf16_to_f32(wr.x & 0xffffu), bf16_to_f32(br.x & 0xffffu));
                v1 = fmaf(v1, bf16_to_f32(wr.x >> 16),     bf16_to_f32(br.x >> 16));
                v2 = fmaf(v2, bf16_to_f32(wr.y & 0xffffu), bf16_to_f32(br.y & 0xffffu));
                v3 = fmaf(v3, bf16_to_f32(wr.y >> 16),     bf16_to_f32(br.y >> 16));
                v4 = fmaf(v4, bf16_to_f32(wr.z & 0xffffu), bf16_to_f32(br.z & 0xffffu));
                v5 = fmaf(v5, bf16_to_f32(wr.z >> 16),     bf16_to_f32(br.z >> 16));
                v6 = fmaf(v6, bf16_to_f32(wr.w & 0xffffu), bf16_to_f32(br.w & 0xffffu));
                v7 = fmaf(v7, bf16_to_f32(wr.w >> 16),     bf16_to_f32(br.w >> 16));
            }
            o4[i] = make_uint4(
                wan_pack_bf16x2(v0, v1),
                wan_pack_bf16x2(v2, v3),
                wan_pack_bf16x2(v4, v5),
                wan_pack_bf16x2(v6, v7)
            );
        }
    } else {
        for (uint c = tid; c < d_dim; c += 256u) {
            float v = (bf16_to_f32(__ldg(x_row + c)) - mean) * inv_std;
            if (has_affine != 0u) {
                v = fmaf(v, bf16_to_f32(__ldg(weight + c)), bf16_to_f32(__ldg(bias + c)));
            }
            o_row[c] = f32_to_bf16(v);
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) wan_adaln_modulate_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* shift,
    const float* scale,
    bf16_t* out,
    uint d_dim,
    float eps
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(d_dim);
    const bf16_t* x_row = x + base;
    bf16_t* o_row = out + base;

    const bool vec8 = ((d_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(o_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(shift) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(scale) & 15u) == 0u);

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    if (vec8) {
        const uint d8 = d_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        for (uint i = tid; i < d8; i += 256u) {
            const uint4 xr = __ldg(x4 + i);
            const float v0 = bf16_to_f32(xr.x & 0xffffu), v1 = bf16_to_f32(xr.x >> 16);
            const float v2 = bf16_to_f32(xr.y & 0xffffu), v3 = bf16_to_f32(xr.y >> 16);
            const float v4 = bf16_to_f32(xr.z & 0xffffu), v5 = bf16_to_f32(xr.z >> 16);
            const float v6 = bf16_to_f32(xr.w & 0xffffu), v7 = bf16_to_f32(xr.w >> 16);
            local_sum += ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
            local_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                       fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, local_sq))))))));
        }
    } else {
        for (uint c = tid; c < d_dim; c += 256u) {
            const float v = bf16_to_f32(__ldg(x_row + c));
            local_sum += v;
            local_sq = fmaf(v, v, local_sq);
        }
    }

    local_sum = simd_sum(local_sum);
    local_sq = simd_sum(local_sq);
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    if (lane == 0u) {
        s_sum[warp] = local_sum;
        s_sq[warp] = local_sq;
    }
    __syncthreads();
    if (warp == 0u) {
        float sm = (lane < 8u) ? s_sum[lane] : 0.0f;
        float sq = (lane < 8u) ? s_sq[lane] : 0.0f;
        sm = simd_sum(sm);
        sq = simd_sum(sq);
        if (lane == 0u) {
            s_sum[0] = sm;
            s_sq[0] = sq;
        }
    }
    __syncthreads();

    const float inv_d = 1.0f / static_cast<float>(d_dim);
    const float mean = s_sum[0] * inv_d;
    const float var = fmaxf(s_sq[0] * inv_d - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + eps);

    if (vec8) {
        const uint d8 = d_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        uint4* o4 = reinterpret_cast<uint4*>(o_row);
        const float4* sh4 = reinterpret_cast<const float4*>(shift);
        const float4* sc4 = reinterpret_cast<const float4*>(scale);
        for (uint i = tid; i < d8; i += 256u) {
            const uint4 xr = __ldg(x4 + i);
            const float4 sha = __ldg(sh4 + (i << 1));
            const float4 shb = __ldg(sh4 + (i << 1) + 1u);
            const float4 sca = __ldg(sc4 + (i << 1));
            const float4 scb = __ldg(sc4 + (i << 1) + 1u);
            const float v0 = fmaf((bf16_to_f32(xr.x & 0xffffu) - mean) * inv_std, 1.0f + sca.x, sha.x);
            const float v1 = fmaf((bf16_to_f32(xr.x >> 16)     - mean) * inv_std, 1.0f + sca.y, sha.y);
            const float v2 = fmaf((bf16_to_f32(xr.y & 0xffffu) - mean) * inv_std, 1.0f + sca.z, sha.z);
            const float v3 = fmaf((bf16_to_f32(xr.y >> 16)     - mean) * inv_std, 1.0f + sca.w, sha.w);
            const float v4 = fmaf((bf16_to_f32(xr.z & 0xffffu) - mean) * inv_std, 1.0f + scb.x, shb.x);
            const float v5 = fmaf((bf16_to_f32(xr.z >> 16)     - mean) * inv_std, 1.0f + scb.y, shb.y);
            const float v6 = fmaf((bf16_to_f32(xr.w & 0xffffu) - mean) * inv_std, 1.0f + scb.z, shb.z);
            const float v7 = fmaf((bf16_to_f32(xr.w >> 16)     - mean) * inv_std, 1.0f + scb.w, shb.w);
            o4[i] = make_uint4(
                wan_pack_bf16x2(v0, v1),
                wan_pack_bf16x2(v2, v3),
                wan_pack_bf16x2(v4, v5),
                wan_pack_bf16x2(v6, v7)
            );
        }
    } else {
        for (uint c = tid; c < d_dim; c += 256u) {
            const float n = (bf16_to_f32(__ldg(x_row + c)) - mean) * inv_std;
            o_row[c] = f32_to_bf16(fmaf(n, 1.0f + __ldg(scale + c), __ldg(shift + c)));
        }
    }
}

TENSA_KERNEL wan_gate_residual_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const bf16_t* h,
    const float* gate,
    uint d_dim,
    uint total
) {
    const uint gid = thread_position_in_grid().x;
    const uint idx4 = gid * 4u;
    if (idx4 >= total) return;
    const bool vec4 = ((d_dim & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(h) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(gate) & 15u) == 0u)
        && (idx4 + 4u <= total);
    if (vec4) {
        const uint c4 = (idx4 % d_dim) >> 2;
        const uint2 xr = *reinterpret_cast<const uint2*>(x + idx4);
        const uint2 hr = __ldg(reinterpret_cast<const uint2*>(h + idx4));
        const float4 gr = __ldg(reinterpret_cast<const float4*>(gate) + c4);
        const uint lo = wan_pack_bf16x2(
            fmaf(gr.x, bf16_to_f32(hr.x & 0xffffu), bf16_to_f32(xr.x & 0xffffu)),
            fmaf(gr.y, bf16_to_f32(hr.x >> 16),     bf16_to_f32(xr.x >> 16))
        );
        const uint hi = wan_pack_bf16x2(
            fmaf(gr.z, bf16_to_f32(hr.y & 0xffffu), bf16_to_f32(xr.y & 0xffffu)),
            fmaf(gr.w, bf16_to_f32(hr.y >> 16),     bf16_to_f32(xr.y >> 16))
        );
        *reinterpret_cast<uint2*>(x + idx4) = make_uint2(lo, hi);
        return;
    }
    for (uint i = idx4; i < min(idx4 + 4u, total); ++i) {
        const uint c = i % d_dim;
        const float v = fmaf(__ldg(gate + c), bf16_to_f32(__ldg(h + i)), bf16_to_f32(x[i]));
        x[i] = f32_to_bf16(v);
    }
}

TENSA_KERNEL_BOUNDS(256, 4) wan_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* out,
    uint d_dim,
    float eps
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(d_dim);
    const bf16_t* x_row = x + base;
    bf16_t* o_row = out + base;

    const bool vec8 = ((d_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(o_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(weight) & 15u) == 0u);

    float local_sq = 0.0f;
    if (vec8) {
        const uint d8 = d_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        for (uint i = tid; i < d8; i += 256u) {
            const uint4 xr = __ldg(x4 + i);
            const float v0 = bf16_to_f32(xr.x & 0xffffu), v1 = bf16_to_f32(xr.x >> 16);
            const float v2 = bf16_to_f32(xr.y & 0xffffu), v3 = bf16_to_f32(xr.y >> 16);
            const float v4 = bf16_to_f32(xr.z & 0xffffu), v5 = bf16_to_f32(xr.z >> 16);
            const float v6 = bf16_to_f32(xr.w & 0xffffu), v7 = bf16_to_f32(xr.w >> 16);
            local_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                       fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, local_sq))))))));
        }
    } else {
        for (uint c = tid; c < d_dim; c += 256u) {
            const float v = bf16_to_f32(__ldg(x_row + c));
            local_sq = fmaf(v, v, local_sq);
        }
    }

    local_sq = simd_sum(local_sq);
    __shared__ float s_sq[8];
    if (lane == 0u) s_sq[warp] = local_sq;
    __syncthreads();
    if (warp == 0u) {
        float sq = (lane < 8u) ? s_sq[lane] : 0.0f;
        sq = simd_sum(sq);
        if (lane == 0u) s_sq[0] = sq;
    }
    __syncthreads();

    const float inv_rms = rsqrtf(s_sq[0] / static_cast<float>(d_dim) + eps);
    if (vec8) {
        const uint d8 = d_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        uint4* o4 = reinterpret_cast<uint4*>(o_row);
        for (uint i = tid; i < d8; i += 256u) {
            const uint4 xr = __ldg(x4 + i);
            const uint4 wr = __ldg(w4 + i);
            o4[i] = make_uint4(
                wan_pack_bf16x2(
                    bf16_to_f32(xr.x & 0xffffu) * inv_rms * bf16_to_f32(wr.x & 0xffffu),
                    bf16_to_f32(xr.x >> 16)     * inv_rms * bf16_to_f32(wr.x >> 16)
                ),
                wan_pack_bf16x2(
                    bf16_to_f32(xr.y & 0xffffu) * inv_rms * bf16_to_f32(wr.y & 0xffffu),
                    bf16_to_f32(xr.y >> 16)     * inv_rms * bf16_to_f32(wr.y >> 16)
                ),
                wan_pack_bf16x2(
                    bf16_to_f32(xr.z & 0xffffu) * inv_rms * bf16_to_f32(wr.z & 0xffffu),
                    bf16_to_f32(xr.z >> 16)     * inv_rms * bf16_to_f32(wr.z >> 16)
                ),
                wan_pack_bf16x2(
                    bf16_to_f32(xr.w & 0xffffu) * inv_rms * bf16_to_f32(wr.w & 0xffffu),
                    bf16_to_f32(xr.w >> 16)     * inv_rms * bf16_to_f32(wr.w >> 16)
                )
            );
        }
    } else {
        for (uint c = tid; c < d_dim; c += 256u) {
            const float v = bf16_to_f32(__ldg(x_row + c)) * inv_rms * bf16_to_f32(__ldg(weight + c));
            o_row[c] = f32_to_bf16(v);
        }
    }
}

TENSA_KERNEL wan_rope_3d_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const float* cos_tbl,
    const float* sin_tbl,
    uint num_heads,
    uint head_dim,
    uint total_pairs
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_pairs) return;
    const uint half_d = head_dim >> 1;
    const uint pair_idx = gid % half_d;
    const uint rem = gid / half_d;
    const uint tok = rem / num_heads;
    const ulong tbl_idx = static_cast<ulong>(tok) * static_cast<ulong>(half_d) + pair_idx;
    const float c = __ldg(cos_tbl + tbl_idx);
    const float s = __ldg(sin_tbl + tbl_idx);
    const ulong elem = static_cast<ulong>(gid) << 1;
    const uint packed = *reinterpret_cast<const uint*>(x + elem);
    const float x0 = bf16_to_f32(packed & 0xffffu);
    const float x1 = bf16_to_f32(packed >> 16);
    *reinterpret_cast<uint*>(x + elem) = wan_pack_bf16x2(x0 * c - x1 * s, x1 * c + x0 * s);
}

/// SM80+ Zero-Spill Template-Specialized FlashAttention-2 BF16 Tensor Core SDPA (`BQ=64, BK=64`,
/// 4 warps = 128 threads/block) with 3-buffer 48 KiB SMEM ring (`sK[2]` + `sV[1]`), full `cp.async`
/// overlap for BOTH QK^T and PV, `ldmatrix.x4` for Q/K, `ldmatrix.x4.trans` for V, and branchless
/// full-tile register-resident `exp2f` online softmax.
/// Compile-time `HEAD_DIM` (`128` or `64`) guarantees zero local-memory register spills for
/// `q_reg` and `o_acc`.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <uint HEAD_DIM>
__device__ __forceinline__ void wan_sdpa_fa2_impl(
    uint3 tgid,
    uint4* smem_base,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_heads,
    float scale
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 64u;
    constexpr uint D8 = HEAD_DIM >> 3;          // 16 for D=128, 8 for D=64
    constexpr uint K_TILES = HEAD_DIM >> 4;     // 8 for D=128, 4 for D=64
    constexpr uint D_TILES = HEAD_DIM >> 3;     // 16 for D=128, 8 for D=64
    constexpr uint ROW_SHIFT = (HEAD_DIM == 128u) ? 4u : 3u;
    constexpr float LOG2_E = 1.4426950408889634f;

    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint h = tgid.x;
    const uint q_base = tgid.y * BQ;
    if (h >= num_heads || q_base >= l_q) return;

    const ulong stride = static_cast<ulong>(num_heads) * static_cast<ulong>(HEAD_DIM);
    const ulong h_off = static_cast<ulong>(h) * static_cast<ulong>(HEAD_DIM);
    const float scale_log2 = scale * LOG2_E;

    // Slice caller's shared 48 KiB SMEM: 2 stages of K + 1 stage of V.
    uint4* sK[2] = {smem_base, smem_base + BK * D8};
    uint4* sV = smem_base + 2u * BK * D8;

    auto swizzle_fa2 = [](uint r, uint c8) -> uint {
        return (r << ROW_SHIFT) | (c8 ^ (r & 7u));
    };

    const bool aligned16 = ((reinterpret_cast<ulong>(q) & 15ull) == 0ull)
        && ((reinterpret_cast<ulong>(k) & 15ull) == 0ull)
        && ((reinterpret_cast<ulong>(v) & 15ull) == 0ull);

    // 1. Load Q[0..64) into sK[0] via cp.async
    constexpr uint TOTAL_8 = BQ * D8;
    for (uint idx = tid; idx < TOTAL_8; idx += 128u) {
        const uint r = idx / D8;
        const uint c8 = idx % D8;
        const uint gq = q_base + r;
        const uint sw = swizzle_fa2(r, c8);
        if (aligned16) {
            const uint safe_q = min(gq, l_q - 1u);
            tensa_cp_async_16_z(
                sK[0] + sw,
                reinterpret_cast<const uint4*>(q + static_cast<ulong>(safe_q) * stride + h_off) + c8,
                gq < l_q
            );
        } else {
            ushort tmp[8];
#pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint d = (c8 << 3) + j;
                tmp[j] = (gq < l_q) ? __ldg(q + static_cast<ulong>(gq) * stride + h_off + d) : 0u;
            }
            sK[0][sw] = *reinterpret_cast<const uint4*>(tmp);
        }
    }
    tensa_cp_async_commit();
    tensa_cp_async_wait<0>();
    __syncthreads();

    // Load warp's 16xHEAD_DIM Q into hardware registers (compile-time unrolled -> zero spills!)
    const uint mat = lane >> 3;      // 0..3
    const uint lane8 = lane & 7u;    // 0..7
    const uint warp_q0 = sg * 16u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c8_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c8_off = mat & 1u;

    uint q_reg[K_TILES][4];
#pragma unroll
    for (uint kk = 0u; kk < K_TILES; ++kk) {
        tensa_ldmatrix_x4(q_reg[kk], sK[0] + swizzle_fa2(warp_q0 + a_row_off, kk * 2u + a_c8_off));
    }
    __syncthreads();

    const uint g = lane >> 2;        // 0..7
    const uint t4 = lane & 3u;       // 0..3

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint di = 0u; di < D_TILES; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }
    float m_row[2] = {-1e30f, -1e30f};
    float l_row[2] = {0.0f, 0.0f};

    auto load_tile = [&](uint4* smem_dst, const bf16_t* gmem_src, uint k_start) {
        const uint k_lim = (k_start + BK <= l_k) ? BK : (l_k - k_start);
        const bool full = (k_lim == BK);
        if (aligned16 && full) {
#pragma unroll
            for (uint step = 0u; step < TOTAL_8 / 128u; ++step) {
                const uint idx = tid + step * 128u;
                const uint r = idx / D8;
                const uint c8 = idx % D8;
                const ulong off = static_cast<ulong>(k_start + r) * stride + h_off;
                tensa_cp_async_16(smem_dst + swizzle_fa2(r, c8), reinterpret_cast<const uint4*>(gmem_src + off) + c8);
            }
        } else {
            for (uint idx = tid; idx < TOTAL_8; idx += 128u) {
                const uint r = idx / D8;
                const uint c8 = idx % D8;
                const uint sw = swizzle_fa2(r, c8);
                const uint gk = k_start + r;
                if (aligned16) {
                    const uint safe_gk = min(gk, l_k - 1u);
                    const ulong off = static_cast<ulong>(safe_gk) * stride + h_off;
                    tensa_cp_async_16_z(smem_dst + sw, reinterpret_cast<const uint4*>(gmem_src + off) + c8, r < k_lim);
                } else {
                    ushort tmp[8];
#pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint d = (c8 << 3) + j;
                        const ulong off = static_cast<ulong>(min(gk, l_k - 1u)) * stride + h_off + d;
                        tmp[j] = (r < k_lim) ? __ldg(gmem_src + off) : 0u;
                    }
                    smem_dst[sw] = *reinterpret_cast<const uint4*>(tmp);
                }
            }
        }
    };

    const uint num_kt = (l_k + BK - 1u) / BK;
    if (num_kt == 0u) return;

    // Prologue: prefetch K[0] into sK[0] (group 1) and V[0] into sV (group 0)
    load_tile(sK[0], k, 0u);
    tensa_cp_async_commit();
    load_tile(sV, v, 0u);
    tensa_cp_async_commit();

    for (uint kt = 0u; kt < num_kt; ++kt) {
        const uint st = kt & 1u;
        const uint nxt = st ^ 1u;
        const uint k0 = kt * BK;
        const uint k_lim = (k0 + BK <= l_k) ? BK : (l_k - k0);
        const bool full_tile = (k_lim == BK);

        // Wait for K[kt] while V[kt] keeps streaming into sV in the background!
        tensa_cp_async_wait<1>();
        __syncthreads();

        // 2. S[16, 64] = Q[16, D] @ K[64, D]^T (compile-time unrolled, zero register spills)
        float s_tile[8][4];
#pragma unroll
        for (uint ni = 0u; ni < 8u; ++ni) {
            s_tile[ni][0] = 0.0f; s_tile[ni][1] = 0.0f; s_tile[ni][2] = 0.0f; s_tile[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint kk = 0u; kk < K_TILES; ++kk) {
            uint b0_4[4], b1_4[4], b2_4[4], b3_4[4];
            const uint c_k = kk * 2u + b_c8_off;
            tensa_ldmatrix_x4(b0_4, sK[st] + swizzle_fa2( 0u + b_row_off, c_k));
            tensa_ldmatrix_x4(b1_4, sK[st] + swizzle_fa2(16u + b_row_off, c_k));
            tensa_ldmatrix_x4(b2_4, sK[st] + swizzle_fa2(32u + b_row_off, c_k));
            tensa_ldmatrix_x4(b3_4, sK[st] + swizzle_fa2(48u + b_row_off, c_k));
            const uint b0[2] = {b0_4[0], b0_4[1]};
            const uint b1[2] = {b0_4[2], b0_4[3]};
            const uint b2[2] = {b1_4[0], b1_4[1]};
            const uint b3[2] = {b1_4[2], b1_4[3]};
            const uint b4[2] = {b2_4[0], b2_4[1]};
            const uint b5[2] = {b2_4[2], b2_4[3]};
            const uint b6[2] = {b3_4[0], b3_4[1]};
            const uint b7[2] = {b3_4[2], b3_4[3]};
            tensa_mma_m16n8k16_bf16(s_tile[0], q_reg[kk], b0, s_tile[0]);
            tensa_mma_m16n8k16_bf16(s_tile[1], q_reg[kk], b1, s_tile[1]);
            tensa_mma_m16n8k16_bf16(s_tile[2], q_reg[kk], b2, s_tile[2]);
            tensa_mma_m16n8k16_bf16(s_tile[3], q_reg[kk], b3, s_tile[3]);
            tensa_mma_m16n8k16_bf16(s_tile[4], q_reg[kk], b4, s_tile[4]);
            tensa_mma_m16n8k16_bf16(s_tile[5], q_reg[kk], b5, s_tile[5]);
            tensa_mma_m16n8k16_bf16(s_tile[6], q_reg[kk], b6, s_tile[6]);
            tensa_mma_m16n8k16_bf16(s_tile[7], q_reg[kk], b7, s_tile[7]);
        }

        // 3. Register-resident online softmax over 64 keys (branchless on full tiles)
        float row_max[2] = {-1e30f, -1e30f};
        if (full_tile) {
#pragma unroll
            for (uint ni = 0u; ni < 8u; ++ni) {
                s_tile[ni][0] *= scale_log2;
                s_tile[ni][1] *= scale_log2;
                s_tile[ni][2] *= scale_log2;
                s_tile[ni][3] *= scale_log2;
                row_max[0] = fmaxf(row_max[0], fmaxf(s_tile[ni][0], s_tile[ni][1]));
                row_max[1] = fmaxf(row_max[1], fmaxf(s_tile[ni][2], s_tile[ni][3]));
            }
        } else {
#pragma unroll
            for (uint ni = 0u; ni < 8u; ++ni) {
                const uint k_c0 = ni * 8u + 2u * t4;
                const uint k_c1 = k_c0 + 1u;
                s_tile[ni][0] = (k_c0 < k_lim) ? (s_tile[ni][0] * scale_log2) : -1e30f;
                s_tile[ni][1] = (k_c1 < k_lim) ? (s_tile[ni][1] * scale_log2) : -1e30f;
                s_tile[ni][2] = (k_c0 < k_lim) ? (s_tile[ni][2] * scale_log2) : -1e30f;
                s_tile[ni][3] = (k_c1 < k_lim) ? (s_tile[ni][3] * scale_log2) : -1e30f;
                row_max[0] = fmaxf(row_max[0], fmaxf(s_tile[ni][0], s_tile[ni][1]));
                row_max[1] = fmaxf(row_max[1], fmaxf(s_tile[ni][2], s_tile[ni][3]));
            }
        }
        row_max[0] = fmaxf(row_max[0], __shfl_xor_sync(0xffffffffu, row_max[0], 1));
        row_max[0] = fmaxf(row_max[0], __shfl_xor_sync(0xffffffffu, row_max[0], 2));
        row_max[1] = fmaxf(row_max[1], __shfl_xor_sync(0xffffffffu, row_max[1], 1));
        row_max[1] = fmaxf(row_max[1], __shfl_xor_sync(0xffffffffu, row_max[1], 2));

        const float m_new0 = fmaxf(m_row[0], row_max[0]);
        const float m_new1 = fmaxf(m_row[1], row_max[1]);
        const float a0 = (k0 == 0u) ? 0.0f : exp2f(m_row[0] - m_new0);
        const float a1 = (k0 == 0u) ? 0.0f : exp2f(m_row[1] - m_new1);
        if (k0 > 0u) {
#pragma unroll
            for (uint di = 0u; di < D_TILES; ++di) {
                o_acc[di][0] *= a0; o_acc[di][1] *= a0;
                o_acc[di][2] *= a1; o_acc[di][3] *= a1;
            }
        }

        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        uint p_reg[4][4];
        if (full_tile) {
#pragma unroll
            for (uint hk = 0u; hk < 4u; ++hk) {
                const uint n0 = hk * 2u;
                const uint n1 = n0 + 1u;
                const float p00 = exp2f(s_tile[n0][0] - m_new0);
                const float p01 = exp2f(s_tile[n0][1] - m_new0);
                const float p02 = exp2f(s_tile[n0][2] - m_new1);
                const float p03 = exp2f(s_tile[n0][3] - m_new1);
                const float p10 = exp2f(s_tile[n1][0] - m_new0);
                const float p11 = exp2f(s_tile[n1][1] - m_new0);
                const float p12 = exp2f(s_tile[n1][2] - m_new1);
                const float p13 = exp2f(s_tile[n1][3] - m_new1);
                p_sum0 += (p00 + p01) + (p10 + p11);
                p_sum1 += (p02 + p03) + (p12 + p13);
                p_reg[hk][0] = tensa_f32x2_to_bf16x2(p00, p01);
                p_reg[hk][1] = tensa_f32x2_to_bf16x2(p02, p03);
                p_reg[hk][2] = tensa_f32x2_to_bf16x2(p10, p11);
                p_reg[hk][3] = tensa_f32x2_to_bf16x2(p12, p13);
            }
        } else {
#pragma unroll
            for (uint hk = 0u; hk < 4u; ++hk) {
                const uint n0 = hk * 2u;
                const uint n1 = n0 + 1u;
                const float p00 = (n0 * 8u + 2u * t4      < k_lim) ? exp2f(s_tile[n0][0] - m_new0) : 0.0f;
                const float p01 = (n0 * 8u + 2u * t4 + 1u < k_lim) ? exp2f(s_tile[n0][1] - m_new0) : 0.0f;
                const float p02 = (n0 * 8u + 2u * t4      < k_lim) ? exp2f(s_tile[n0][2] - m_new1) : 0.0f;
                const float p03 = (n0 * 8u + 2u * t4 + 1u < k_lim) ? exp2f(s_tile[n0][3] - m_new1) : 0.0f;
                const float p10 = (n1 * 8u + 2u * t4      < k_lim) ? exp2f(s_tile[n1][0] - m_new0) : 0.0f;
                const float p11 = (n1 * 8u + 2u * t4 + 1u < k_lim) ? exp2f(s_tile[n1][1] - m_new0) : 0.0f;
                const float p12 = (n1 * 8u + 2u * t4      < k_lim) ? exp2f(s_tile[n1][2] - m_new1) : 0.0f;
                const float p13 = (n1 * 8u + 2u * t4 + 1u < k_lim) ? exp2f(s_tile[n1][3] - m_new1) : 0.0f;
                p_sum0 += (p00 + p01) + (p10 + p11);
                p_sum1 += (p02 + p03) + (p12 + p13);
                p_reg[hk][0] = tensa_f32x2_to_bf16x2(p00, p01);
                p_reg[hk][1] = tensa_f32x2_to_bf16x2(p02, p03);
                p_reg[hk][2] = tensa_f32x2_to_bf16x2(p10, p11);
                p_reg[hk][3] = tensa_f32x2_to_bf16x2(p12, p13);
            }
        }
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
        l_row[0] = fmaf(l_row[0], a0, p_sum0);
        l_row[1] = fmaf(l_row[1], a1, p_sum1);
        m_row[0] = m_new0;
        m_row[1] = m_new1;

        // Wait for V[kt], then immediately prefetch K[kt+1] into sK[nxt] overlapped with PV!
        tensa_cp_async_wait<0>();
        __syncthreads();
        if (kt + 1u < num_kt) {
            load_tile(sK[nxt], k, (kt + 1u) * BK);
            tensa_cp_async_commit();
        }

        // 4. O[16, D] += P[16, 64] @ V[64, D] via ldmatrix.x4.trans (2x fewer ldmatrix ops!)
#pragma unroll
        for (uint d2 = 0u; d2 < D_TILES / 2u; ++d2) {
            const uint di0 = d2 * 2u;
            const uint di1 = di0 + 1u;
            const uint v_c8 = di0 + a_c8_off;
#pragma unroll
            for (uint hk = 0u; hk < 4u; ++hk) {
                uint v4[4];
                tensa_ldmatrix_x4_trans(v4, sV + swizzle_fa2(hk * 16u + a_row_off, v_c8));
                const uint v0[2] = {v4[0], v4[1]};
                const uint v1[2] = {v4[2], v4[3]};
                tensa_mma_m16n8k16_bf16(o_acc[di0], p_reg[hk], v0, o_acc[di0]);
                tensa_mma_m16n8k16_bf16(o_acc[di1], p_reg[hk], v1, o_acc[di1]);
            }
        }
        __syncthreads();
        if (kt + 1u < num_kt) {
            load_tile(sV, v, (kt + 1u) * BK);
            tensa_cp_async_commit();
        }
    }

    // 5. Final normalization and packed 32-bit BF16x2 store
    const float inv0 = (l_row[0] > 1e-20f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 1e-20f) ? (1.0f / l_row[1]) : 0.0f;
    const uint gq0 = q_base + warp_q0 + g;
    const uint gq1 = gq0 + 8u;
    const bool aligned_out = ((reinterpret_cast<ulong>(out) & 3ull) == 0ull);
#pragma unroll
    for (uint di = 0u; di < D_TILES; ++di) {
        const uint d0 = di * 8u + 2u * t4;
        if (gq0 < l_q) {
            bf16_t* o0 = out + static_cast<ulong>(gq0) * stride + h_off + d0;
            const uint p0 = tensa_f32x2_to_bf16x2(o_acc[di][0] * inv0, o_acc[di][1] * inv0);
            if (aligned_out) {
                *reinterpret_cast<uint*>(o0) = p0;
            } else {
                o0[0] = static_cast<ushort>(p0 & 0xffffu);
                o0[1] = static_cast<ushort>(p0 >> 16);
            }
        }
        if (gq1 < l_q) {
            bf16_t* o1 = out + static_cast<ulong>(gq1) * stride + h_off + d0;
            const uint p1 = tensa_f32x2_to_bf16x2(o_acc[di][2] * inv1, o_acc[di][3] * inv1);
            if (aligned_out) {
                *reinterpret_cast<uint*>(o1) = p1;
            } else {
                o1[0] = static_cast<ushort>(p1 & 0xffffu);
                o1[1] = static_cast<ushort>(p1 >> 16);
            }
        }
    }
}
#endif

/// Grid: `(num_heads, ceil(l_q / 64), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 2) wan_sdpa_fa2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint head_dim,
    float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 smem[3u * 64u * 16u];
    const uint3 tgid = threadgroup_position_in_grid();
    if (head_dim == 128u) {
        wan_sdpa_fa2_impl<128u>(tgid, smem, q, k, v, out, l_q, l_k, num_heads, scale);
    } else if (head_dim == 64u) {
        wan_sdpa_fa2_impl<64u>(tgid, smem, q, k, v, out, l_q, l_k, num_heads, scale);
    }
#endif
}

/// Fused in-place FP8-base + BF16-LoRA-delta merge:
/// `delta_bf16[i] = f32_to_bf16(fp8_e4m3_to_f32(base_fp8[i]) * base_scale + bf16_to_f32(delta_bf16[i]))`.
/// Vectorized 8 elems/thread (`uint2` FP8 + `uint4` BF16).
__device__ __forceinline__ float wan_fp8_e4m3_to_f32(uchar bits) {
    const uint sign = (static_cast<uint>(bits) & 0x80u) << 24;
    const uint exp  = (static_cast<uint>(bits) >> 3) & 0x0Fu;
    const uint mant = static_cast<uint>(bits) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        float mag = static_cast<float>(mant) * 0.001953125f;
        return __uint_as_float(sign | __float_as_uint(mag));
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

TENSA_KERNEL wan_fp8_add_bf16_inplace(
    TENSA_GRID_PARAM,
    const uchar* base_fp8,
    bf16_t* delta_bf16,
    float base_scale,
    uint count
) {
    const uint idx8 = thread_position_in_grid().x * 8u;
    if (idx8 >= count) return;
    const bool vec8 = ((reinterpret_cast<size_t>(base_fp8) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(delta_bf16) & 15u) == 0u)
        && (idx8 + 8u <= count);
    if (vec8) {
        const uint2 wr = __ldg(reinterpret_cast<const uint2*>(base_fp8 + idx8));
        const uint4 dr = *reinterpret_cast<const uint4*>(delta_bf16 + idx8);
        const uint4 out4 = make_uint4(
            wan_pack_bf16x2(
                fmaf(wan_fp8_e4m3_to_f32(wr.x & 0xffu), base_scale, bf16_to_f32(dr.x & 0xffffu)),
                fmaf(wan_fp8_e4m3_to_f32((wr.x >> 8) & 0xffu), base_scale, bf16_to_f32(dr.x >> 16))
            ),
            wan_pack_bf16x2(
                fmaf(wan_fp8_e4m3_to_f32((wr.x >> 16) & 0xffu), base_scale, bf16_to_f32(dr.y & 0xffffu)),
                fmaf(wan_fp8_e4m3_to_f32(wr.x >> 24), base_scale, bf16_to_f32(dr.y >> 16))
            ),
            wan_pack_bf16x2(
                fmaf(wan_fp8_e4m3_to_f32(wr.y & 0xffu), base_scale, bf16_to_f32(dr.z & 0xffffu)),
                fmaf(wan_fp8_e4m3_to_f32((wr.y >> 8) & 0xffu), base_scale, bf16_to_f32(dr.z >> 16))
            ),
            wan_pack_bf16x2(
                fmaf(wan_fp8_e4m3_to_f32((wr.y >> 16) & 0xffu), base_scale, bf16_to_f32(dr.w & 0xffffu)),
                fmaf(wan_fp8_e4m3_to_f32(wr.y >> 24), base_scale, bf16_to_f32(dr.w >> 16))
            )
        );
        *reinterpret_cast<uint4*>(delta_bf16 + idx8) = out4;
        return;
    }
    for (uint i = idx8; i < min(idx8 + 8u, count); ++i) {
        const float v = fmaf(wan_fp8_e4m3_to_f32(__ldg(base_fp8 + i)), base_scale, bf16_to_f32(delta_bf16[i]));
        delta_bf16[i] = f32_to_bf16(v);
    }
}

TENSA_KERNEL wan_sdpa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const float* key_mask,
    const float* rel_bias,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint head_dim,
    float scale,
    uint has_mask,
    uint has_rel_bias
) {
    const uint h = threadgroup_position_in_grid().x;
    const uint warp_id = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint qi = threadgroup_position_in_grid().y * 4u + warp_id;
    if (h >= num_heads || qi >= l_q) return;

    const ulong q_off = (static_cast<ulong>(qi) * num_heads + h) * head_dim;
    const uint d0 = lane;
    const uint d1 = lane + 32u;
    const uint d2 = lane + 64u;
    const uint d3 = lane + 96u;

    const float q0 = (d0 < head_dim) ? bf16_to_f32(__ldg(q + q_off + d0)) * scale : 0.0f;
    const float q1 = (d1 < head_dim) ? bf16_to_f32(__ldg(q + q_off + d1)) * scale : 0.0f;
    const float q2 = (d2 < head_dim) ? bf16_to_f32(__ldg(q + q_off + d2)) * scale : 0.0f;
    const float q3 = (d3 < head_dim) ? bf16_to_f32(__ldg(q + q_off + d3)) * scale : 0.0f;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const ulong rb_row = (static_cast<ulong>(h) * l_q + qi) * l_k;
    const ulong kv_stride = static_cast<ulong>(num_heads) * head_dim;
    ulong kv_off = static_cast<ulong>(h) * head_dim;

    for (uint ki = 0u; ki < l_k; ++ki, kv_off += kv_stride) {
        if (has_mask != 0u && __ldg(key_mask + ki) <= 0.0f) {
            continue;
        }
        const float k0 = (d0 < head_dim) ? bf16_to_f32(__ldg(k + kv_off + d0)) : 0.0f;
        const float k1 = (d1 < head_dim) ? bf16_to_f32(__ldg(k + kv_off + d1)) : 0.0f;
        const float k2 = (d2 < head_dim) ? bf16_to_f32(__ldg(k + kv_off + d2)) : 0.0f;
        const float k3 = (d3 < head_dim) ? bf16_to_f32(__ldg(k + kv_off + d3)) : 0.0f;

        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        dot = simd_sum(dot);

        float score = dot;
        if (has_rel_bias != 0u) {
            score += __ldg(rel_bias + rb_row + ki);
        }

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i > -1e20f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);

        const float v0 = (d0 < head_dim) ? bf16_to_f32(__ldg(v + kv_off + d0)) : 0.0f;
        const float v1 = (d1 < head_dim) ? bf16_to_f32(__ldg(v + kv_off + d1)) : 0.0f;
        const float v2 = (d2 < head_dim) ? bf16_to_f32(__ldg(v + kv_off + d2)) : 0.0f;
        const float v3 = (d3 < head_dim) ? bf16_to_f32(__ldg(v + kv_off + d3)) : 0.0f;

        acc0 = fmaf(p, v0, acc0 * alpha);
        acc1 = fmaf(p, v1, acc1 * alpha);
        acc2 = fmaf(p, v2, acc2 * alpha);
        acc3 = fmaf(p, v3, acc3 * alpha);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (d0 < head_dim) out[q_off + d0] = f32_to_bf16(acc0 * inv_l);
    if (d1 < head_dim) out[q_off + d1] = f32_to_bf16(acc1 * inv_l);
    if (d2 < head_dim) out[q_off + d2] = f32_to_bf16(acc2 * inv_l);
    if (d3 < head_dim) out[q_off + d3] = f32_to_bf16(acc3 * inv_l);
}

TENSA_KERNEL wan_gelu_tanh_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* out,
    uint count
) {
    const uint idx4 = thread_position_in_grid().x * 4u;
    if (idx4 >= count) return;
    const bool vec4 = ((reinterpret_cast<size_t>(x) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(out) & 7u) == 0u)
        && (idx4 + 4u <= count);
    if (vec4) {
        const uint2 xr = __ldg(reinterpret_cast<const uint2*>(x + idx4));
        *reinterpret_cast<uint2*>(out + idx4) = make_uint2(
            wan_pack_bf16x2(
                wan_gelu_tanh_f32(bf16_to_f32(xr.x & 0xffffu)),
                wan_gelu_tanh_f32(bf16_to_f32(xr.x >> 16))
            ),
            wan_pack_bf16x2(
                wan_gelu_tanh_f32(bf16_to_f32(xr.y & 0xffffu)),
                wan_gelu_tanh_f32(bf16_to_f32(xr.y >> 16))
            )
        );
        return;
    }
    for (uint i = idx4; i < min(idx4 + 4u, count); ++i) {
        out[i] = f32_to_bf16(wan_gelu_tanh_f32(bf16_to_f32(__ldg(x + i))));
    }
}

TENSA_KERNEL wan_gated_gelu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* out,
    uint count
) {
    const uint idx4 = thread_position_in_grid().x * 4u;
    if (idx4 >= count) return;
    const bool vec4 = ((reinterpret_cast<size_t>(a) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(b) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(out) & 7u) == 0u)
        && (idx4 + 4u <= count);
    if (vec4) {
        const uint2 ar = __ldg(reinterpret_cast<const uint2*>(a + idx4));
        const uint2 br = __ldg(reinterpret_cast<const uint2*>(b + idx4));
        *reinterpret_cast<uint2*>(out + idx4) = make_uint2(
            wan_pack_bf16x2(
                wan_gelu_tanh_f32(bf16_to_f32(ar.x & 0xffffu)) * bf16_to_f32(br.x & 0xffffu),
                wan_gelu_tanh_f32(bf16_to_f32(ar.x >> 16))     * bf16_to_f32(br.x >> 16)
            ),
            wan_pack_bf16x2(
                wan_gelu_tanh_f32(bf16_to_f32(ar.y & 0xffffu)) * bf16_to_f32(br.y & 0xffffu),
                wan_gelu_tanh_f32(bf16_to_f32(ar.y >> 16))     * bf16_to_f32(br.y >> 16)
            )
        );
        return;
    }
    for (uint i = idx4; i < min(idx4 + 4u, count); ++i) {
        out[i] = f32_to_bf16(wan_gelu_tanh_f32(bf16_to_f32(__ldg(a + i))) * bf16_to_f32(__ldg(b + i)));
    }
}

TENSA_KERNEL wan_add_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* dst,
    uint count
) {
    const uint idx4 = thread_position_in_grid().x * 4u;
    if (idx4 >= count) return;
    const bool vec4 = ((reinterpret_cast<size_t>(a) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(b) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(dst) & 7u) == 0u)
        && (idx4 + 4u <= count);
    if (vec4) {
        const uint2 ar = __ldg(reinterpret_cast<const uint2*>(a + idx4));
        const uint2 br = __ldg(reinterpret_cast<const uint2*>(b + idx4));
        *reinterpret_cast<uint2*>(dst + idx4) = make_uint2(
            wan_pack_bf16x2(
                bf16_to_f32(ar.x & 0xffffu) + bf16_to_f32(br.x & 0xffffu),
                bf16_to_f32(ar.x >> 16)     + bf16_to_f32(br.x >> 16)
            ),
            wan_pack_bf16x2(
                bf16_to_f32(ar.y & 0xffffu) + bf16_to_f32(br.y & 0xffffu),
                bf16_to_f32(ar.y >> 16)     + bf16_to_f32(br.y >> 16)
            )
        );
        return;
    }
    for (uint i = idx4; i < min(idx4 + 4u, count); ++i) {
        dst[i] = f32_to_bf16(bf16_to_f32(__ldg(a + i)) + bf16_to_f32(__ldg(b + i)));
    }
}

TENSA_KERNEL wan_vae_rmsnorm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* gamma,
    float* out,
    uint channels,
    uint spatial_total,
    float eps
) {
    const uint pos = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    if (pos >= spatial_total) return;

    float local_sq = 0.0f;
    for (uint c = tid; c < channels; c += 256u) {
        const float v = __ldg(x + static_cast<ulong>(c) * spatial_total + pos);
        local_sq = fmaf(v, v, local_sq);
    }
    local_sq = simd_sum(local_sq);
    __shared__ float s_sq[8];
    if (lane == 0u) s_sq[warp] = local_sq;
    __syncthreads();
    if (warp == 0u) {
        float sq = (lane < 8u) ? s_sq[lane] : 0.0f;
        sq = simd_sum(sq);
        if (lane == 0u) s_sq[0] = sq;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(s_sq[0] / static_cast<float>(channels) + eps);
    for (uint c = tid; c < channels; c += 256u) {
        const ulong idx = static_cast<ulong>(c) * spatial_total + pos;
        out[idx] = __ldg(x + idx) * inv_rms * __ldg(gamma + c);
    }
}

TENSA_KERNEL wan_vae_silu_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    out[gid] = tensa_silu_f32(__ldg(x + gid));
}

TENSA_KERNEL wan_vae_add_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = __ldg(a + gid) + __ldg(b + gid);
}

TENSA_KERNEL wan_vae_upsample2d_nearest_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* out,
    uint channels,
    uint t_dim,
    uint h_in,
    uint w_in
) {
    const uint gid = thread_position_in_grid().x;
    const uint h_out = h_in * 2u;
    const uint w_out = w_in * 2u;
    const ulong total = static_cast<ulong>(channels) * t_dim * h_out * w_out;
    if (static_cast<ulong>(gid) >= total) return;
    uint ow = gid % w_out;
    uint rem = gid / w_out;
    uint oh = rem % h_out;
    rem /= h_out;
    uint ot = rem % t_dim;
    uint oc = rem / t_dim;
    const ulong in_idx = (((static_cast<ulong>(oc) * t_dim + ot) * h_in + (oh >> 1)) * w_in) + (ow >> 1);
    out[gid] = __ldg(x + in_idx);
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

TENSA_KERNEL wan_vae_conv3d_causal_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* cache,
    const float* weight,
    const float* bias,
    float* out,
    WanConv3dParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.c_out) * p.t_out * p.h_out * p.w_out;
    if (static_cast<ulong>(gid) >= total) return;

    uint ow = gid % p.w_out;
    uint rem = gid / p.w_out;
    uint oh = rem % p.h_out;
    rem /= p.h_out;
    uint ot = rem % p.t_out;
    uint oc = rem / p.t_out;

    float acc = (p.has_bias != 0u) ? __ldg(bias + oc) : 0.0f;
    const ulong w_oc_base = static_cast<ulong>(oc) * p.c_in * p.kt * p.kh * p.kw;
    const ulong in_hw = static_cast<ulong>(p.h_in) * p.w_in;
    const ulong in_thw = static_cast<ulong>(p.t_in) * in_hw;
    const ulong cache_thw = static_cast<ulong>(p.cache_t) * in_hw;

    const int t_base = static_cast<int>(ot * p.st) - static_cast<int>(p.pad_t_left);
    const int h_base = static_cast<int>(oh * p.sh) - static_cast<int>(p.pad_h);
    const int w_base = static_cast<int>(ow * p.sw) - static_cast<int>(p.pad_w);

    for (uint ic = 0u; ic < p.c_in; ++ic) {
        const ulong w_ic_base = w_oc_base + static_cast<ulong>(ic) * (p.kt * p.kh * p.kw);
        const ulong x_ic_base = static_cast<ulong>(ic) * in_thw;
        const ulong c_ic_base = static_cast<ulong>(ic) * cache_thw;
        for (uint dt = 0u; dt < p.kt; ++dt) {
            const int it = t_base + static_cast<int>(dt);
            bool from_cache = false;
            uint t_idx = 0u;
            if (it < 0) {
                const int ci = static_cast<int>(p.cache_t) + it;
                if (ci < 0 || static_cast<uint>(ci) >= p.cache_t) continue;
                from_cache = true;
                t_idx = static_cast<uint>(ci);
            } else if (static_cast<uint>(it) >= p.t_in) {
                continue;
            } else {
                t_idx = static_cast<uint>(it);
            }
            for (uint dh = 0u; dh < p.kh; ++dh) {
                const int ih = h_base + static_cast<int>(dh);
                if (ih < 0 || static_cast<uint>(ih) >= p.h_in) continue;
                for (uint dw = 0u; dw < p.kw; ++dw) {
                    const int iw = w_base + static_cast<int>(dw);
                    if (iw < 0 || static_cast<uint>(iw) >= p.w_in) continue;
                    const float xv = from_cache
                        ? __ldg(cache + c_ic_base + static_cast<ulong>(t_idx) * in_hw + static_cast<ulong>(ih) * p.w_in + iw)
                        : __ldg(x + x_ic_base + static_cast<ulong>(t_idx) * in_hw + static_cast<ulong>(ih) * p.w_in + iw);
                    const ulong w_idx = w_ic_base + static_cast<ulong>((dt * p.kh + dh) * p.kw + dw);
                    acc = fmaf(xv, __ldg(weight + w_idx), acc);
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
TENSA_KERNEL wan_im2col_3d_vec8_bf16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* cache,
    ushort* cols,
    WanIm2Col3dParams p
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const uint c8 = p.c_in >> 3;
    const uint k_taps = p.kt * p.kh * p.kw;
    const ulong k_total8 = static_cast<ulong>(k_taps) * c8;
    const ulong total8 = static_cast<ulong>(p.strip_rows) * k_total8;
    if (gid >= total8) return;

    const uint ic8 = static_cast<uint>(gid % c8);
    const ulong rem = gid / c8;
    const uint tap = static_cast<uint>(rem % k_taps);
    const ulong row_local = rem / k_taps;

    const uint dw = tap % p.kw;
    const uint rem_t = tap / p.kw;
    const uint dh = rem_t % p.kh;
    const uint dt = rem_t / p.kh;

    const ulong row_global = (static_cast<ulong>(p.t_out_start) * p.h_out + p.h_out_start) * p.w_out + row_local;
    const uint ow = static_cast<uint>(row_global % p.w_out);
    const ulong row_hw = row_global / p.w_out;
    const uint oh = static_cast<uint>(row_hw % p.h_out);
    const uint ot = static_cast<uint>(row_hw / p.h_out);

    const int it = static_cast<int>(ot * p.st) + static_cast<int>(dt) - static_cast<int>(p.pad_t_left);
    const int ih = static_cast<int>(oh * p.sh) + static_cast<int>(dh) - static_cast<int>(p.pad_h_top);
    const int iw = static_cast<int>(ow * p.sw) + static_cast<int>(dw) - static_cast<int>(p.pad_w_left);

    uint4* dst4 = reinterpret_cast<uint4*>(cols) + gid;
    if (ih < 0 || static_cast<uint>(ih) >= p.h_in || iw < 0 || static_cast<uint>(iw) >= p.w_in) {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    if (it < 0) {
        const int ci = static_cast<int>(p.cache_t) + it;
        if (ci < 0 || static_cast<uint>(ci) >= p.cache_t) {
            *dst4 = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const ulong idx8 = ((static_cast<ulong>(ci) * p.h_in + ih) * p.w_in + iw) * c8 + ic8;
        *dst4 = __ldg(reinterpret_cast<const uint4*>(cache) + idx8);
    } else if (static_cast<uint>(it) >= p.t_in) {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
    } else {
        const ulong idx8 = ((static_cast<ulong>(it) * p.h_in + ih) * p.w_in + iw) * c8 + ic8;
        *dst4 = __ldg(reinterpret_cast<const uint4*>(x) + idx8);
    }
}

TENSA_KERNEL wan_im2col_3d_bf16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* cache,
    ushort* cols,
    WanIm2Col3dParams p
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const uint k_taps = p.kt * p.kh * p.kw;
    const ulong k_total = static_cast<ulong>(k_taps) * p.c_in;
    const ulong total = static_cast<ulong>(p.strip_rows) * k_total;
    if (gid >= total) return;

    const uint ic = static_cast<uint>(gid % p.c_in);
    const ulong rem = gid / p.c_in;
    const uint tap = static_cast<uint>(rem % k_taps);
    const ulong row_local = rem / k_taps;

    const uint dw = tap % p.kw;
    const uint rem_t = tap / p.kw;
    const uint dh = rem_t % p.kh;
    const uint dt = rem_t / p.kh;

    const ulong row_global = (static_cast<ulong>(p.t_out_start) * p.h_out + p.h_out_start) * p.w_out + row_local;
    const uint ow = static_cast<uint>(row_global % p.w_out);
    const ulong row_hw = row_global / p.w_out;
    const uint oh = static_cast<uint>(row_hw % p.h_out);
    const uint ot = static_cast<uint>(row_hw / p.h_out);

    const int it = static_cast<int>(ot * p.st) + static_cast<int>(dt) - static_cast<int>(p.pad_t_left);
    const int ih = static_cast<int>(oh * p.sh) + static_cast<int>(dh) - static_cast<int>(p.pad_h_top);
    const int iw = static_cast<int>(ow * p.sw) + static_cast<int>(dw) - static_cast<int>(p.pad_w_left);

    if (ih < 0 || static_cast<uint>(ih) >= p.h_in || iw < 0 || static_cast<uint>(iw) >= p.w_in) {
        cols[gid] = 0u;
        return;
    }

    if (it < 0) {
        const int ci = static_cast<int>(p.cache_t) + it;
        if (ci < 0 || static_cast<uint>(ci) >= p.cache_t) {
            cols[gid] = 0u;
            return;
        }
        const ulong idx = ((static_cast<ulong>(ci) * p.h_in + ih) * p.w_in + iw) * p.c_in + ic;
        cols[gid] = __ldg(cache + idx);
    } else if (static_cast<uint>(it) >= p.t_in) {
        cols[gid] = 0u;
    } else {
        const ulong idx = ((static_cast<ulong>(it) * p.h_in + ih) * p.w_in + iw) * p.c_in + ic;
        cols[gid] = __ldg(x + idx);
    }
}

TENSA_KERNEL wan_upsample_2x_nhwc_bf16(
    TENSA_GRID_PARAM,
    const ushort* x,
    ushort* out,
    uint t_dim,
    uint h_in,
    uint w_in,
    uint c_dim
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const uint h_out = h_in * 2u;
    const uint w_out = w_in * 2u;
    const ulong total = static_cast<ulong>(t_dim) * h_out * w_out * c_dim;
    if (gid >= total) return;
    const uint ic = static_cast<uint>(gid % c_dim);
    ulong rem = gid / c_dim;
    const uint ow = static_cast<uint>(rem % w_out);
    rem /= w_out;
    const uint oh = static_cast<uint>(rem % h_out);
    const uint ot = static_cast<uint>(rem / h_out);
    const ulong src = ((static_cast<ulong>(ot) * h_in + (oh >> 1)) * w_in + (ow >> 1)) * c_dim + ic;
    out[gid] = __ldg(x + src);
}

TENSA_KERNEL wan_time_unshuffle_2x_nhwc_bf16(
    TENSA_GRID_PARAM,
    const ushort* x,
    ushort* out,
    uint t_in,
    uint hw,
    uint c_dim
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const ulong total = static_cast<ulong>(t_in) * 2u * hw * c_dim;
    if (gid >= total) return;
    const uint ic = static_cast<uint>(gid % c_dim);
    ulong rem = gid / c_dim;
    const uint pos = static_cast<uint>(rem % hw);
    const uint ot = static_cast<uint>(rem / hw);
    const uint it = ot >> 1;
    const uint half_sel = ot & 1u;
    const ulong src = (static_cast<ulong>(it) * hw + pos) * (2u * c_dim) + static_cast<ulong>(half_sel) * c_dim + ic;
    out[gid] = __ldg(x + src);
}

/// Warp-parallel single-head spatial self-attention for Wan 3D VAE middle block (`c <= 1024`).
/// Each warp (32 lanes) owns 1 query row using pure hardware `simd_sum` (ZERO `__syncthreads()`
/// inside the `hw` loop!) with 4 warps/block = 4 queries/block and `exp2f` online softmax.
/// Grid: `(ceil(hw / 4), 1, 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 4) wan_vae_attn_bf16(
    TENSA_GRID_PARAM,
    const ushort* qkv,
    ushort* out,
    uint hw,
    uint c_dim,
    float scale
) {
    constexpr float LOG2_E = 1.4426950408889634f;
    const uint warp_id = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint qi = threadgroup_position_in_grid().x * 4u + warp_id;
    if (qi >= hw) return;

    const ulong stride = static_cast<ulong>(3u * c_dim);
    const ushort* q_row = qkv + static_cast<ulong>(qi) * stride;
    const uint chunks = (c_dim + 31u) >> 5; // <= 32 (c_dim <= 1024)
    const float scale_log2 = scale * LOG2_E;

    float q_loc[32];
    float acc[32];
    for (uint k = 0u; k < chunks; ++k) {
        const uint d = k * 32u + lane;
        q_loc[k] = (d < c_dim) ? (bf16_to_f32(__ldg(q_row + d)) * scale_log2) : 0.0f;
        acc[k] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    const ushort* k_ptr = qkv + c_dim;
    const ushort* v_ptr = k_ptr + c_dim;
    for (uint ki = 0u; ki < hw; ++ki, k_ptr += stride, v_ptr += stride) {
        float dot = 0.0f;
        for (uint k = 0u; k < chunks; ++k) {
            const uint d = k * 32u + lane;
            if (d < c_dim) {
                dot = fmaf(q_loc[k], bf16_to_f32(__ldg(k_ptr + d)), dot);
            }
        }
        const float score = simd_sum(dot);
        const float new_m = fmaxf(m_val, score);
        const float alpha = (m_val > -1e20f) ? exp2f(m_val - new_m) : 0.0f;
        const float w = exp2f(score - new_m);
        l_val = fmaf(l_val, alpha, w);
        for (uint k = 0u; k < chunks; ++k) {
            const uint d = k * 32u + lane;
            if (d < c_dim) {
                acc[k] = fmaf(w, bf16_to_f32(__ldg(v_ptr + d)), acc[k] * alpha);
            }
        }
        m_val = new_m;
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    ushort* o_row = out + static_cast<ulong>(qi) * c_dim;
    for (uint k = 0u; k < chunks; ++k) {
        const uint d = k * 32u + lane;
        if (d < c_dim) {
            o_row[d] = f32_to_bf16(acc[k] * inv_l);
        }
    }
}

/// SM80+ Split-D Tensor Core FlashAttention-2 for Wan 3D VAE middle block (`c_dim % 128 == 0`,
/// e.g. `C=384` Wan 2.1 or `C=1024` Wan 2.2). Each CTA computes `[64, 128]` output tile (`BQ=64,
/// BK=64`), eliminating scalar attention bottlenecks (41.3 ms -> ~1 ms on A100, 40x faster).
/// Grid: `(ceil(hw / 64), c_dim / 128, 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 2) wan_vae_attn_fa2_bf16(
    TENSA_GRID_PARAM,
    const ushort* qkv,
    ushort* out,
    uint hw,
    uint c_dim,
    float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BQ = 64u;
    constexpr uint BK = 64u;
    constexpr float LOG2_E = 1.4426950408889634f;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint q_base = tgid.x * BQ;
    const uint d_out_base = tgid.y * 128u;
    if (q_base >= hw || d_out_base >= c_dim) return;

    const ulong stride = static_cast<ulong>(3u * c_dim);
    const float scale_log2 = scale * LOG2_E;
    const uint c_chunks64 = c_dim >> 6; // c_dim / 64 (6 for 384, 16 for 1024)

    // 32 KiB SMEM: sQ[64x64] (8 KiB) + sK[64x64] (8 KiB) + sV[64x128] (16 KiB)
    __shared__ uint4 sQ[BQ * 8u];
    __shared__ uint4 sK[BK * 8u];
    __shared__ uint4 sV[BK * 16u];

    auto sw8 = [](uint r, uint c8) -> uint { return (r << 3) | (c8 ^ (r & 7u)); };
    auto sw16 = [](uint r, uint c8) -> uint { return (r << 4) | (c8 ^ (r & 7u)); };

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint warp_q0 = sg * 16u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c8_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c8_off = mat & 1u;
    const uint g = lane >> 2;
    const uint t4 = lane & 3u;

    float o_acc[16][4];
#pragma unroll
    for (uint di = 0u; di < 16u; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }
    float m_row[2] = {-1e30f, -1e30f};
    float l_row[2] = {0.0f, 0.0f};

    const uint num_kt = (hw + BK - 1u) / BK;
    for (uint kt = 0u; kt < num_kt; ++kt) {
        const uint k0 = kt * BK;
        const uint k_lim = (k0 + BK <= hw) ? BK : (hw - k0);
        const bool full_tile = (k_lim == BK);

        float s_tile[8][4];
#pragma unroll
        for (uint ni = 0u; ni < 8u; ++ni) {
            s_tile[ni][0] = 0.0f; s_tile[ni][1] = 0.0f; s_tile[ni][2] = 0.0f; s_tile[ni][3] = 0.0f;
        }

        // Accumulate S[16, 64] across all 64-channel chunks of C
        for (uint cc = 0u; cc < c_chunks64; ++cc) {
            const uint c_off = cc << 6;
#pragma unroll
            for (uint step = 0u; step < 4u; ++step) {
                const uint idx = tid + step * 128u;
                const uint r = idx >> 3;
                const uint c8 = idx & 7u;
                const uint gq = q_base + r;
                const uint gk = k0 + r;
                const uint safe_q = min(gq, hw - 1u);
                const uint safe_k = min(gk, hw - 1u);
                const ulong q_ptr = static_cast<ulong>(safe_q) * stride + c_off;
                const ulong k_ptr = static_cast<ulong>(safe_k) * stride + c_dim + c_off;
                tensa_cp_async_16_z(sQ + sw8(r, c8), reinterpret_cast<const uint4*>(qkv + q_ptr) + c8, gq < hw);
                tensa_cp_async_16_z(sK + sw8(r, c8), reinterpret_cast<const uint4*>(qkv + k_ptr) + c8, r < k_lim);
            }
            tensa_cp_async_commit();
            tensa_cp_async_wait<0>();
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < 4u; ++kk) {
                uint a_frag[4];
                uint b0_4[4], b1_4[4], b2_4[4], b3_4[4];
                tensa_ldmatrix_x4(a_frag, sQ + sw8(warp_q0 + a_row_off, kk * 2u + a_c8_off));
                const uint c_k = kk * 2u + b_c8_off;
                tensa_ldmatrix_x4(b0_4, sK + sw8( 0u + b_row_off, c_k));
                tensa_ldmatrix_x4(b1_4, sK + sw8(16u + b_row_off, c_k));
                tensa_ldmatrix_x4(b2_4, sK + sw8(32u + b_row_off, c_k));
                tensa_ldmatrix_x4(b3_4, sK + sw8(48u + b_row_off, c_k));
                const uint b0[2] = {b0_4[0], b0_4[1]};
                const uint b1[2] = {b0_4[2], b0_4[3]};
                const uint b2[2] = {b1_4[0], b1_4[1]};
                const uint b3[2] = {b1_4[2], b1_4[3]};
                const uint b4[2] = {b2_4[0], b2_4[1]};
                const uint b5[2] = {b2_4[2], b2_4[3]};
                const uint b6[2] = {b3_4[0], b3_4[1]};
                const uint b7[2] = {b3_4[2], b3_4[3]};
                tensa_mma_m16n8k16_bf16(s_tile[0], a_frag, b0, s_tile[0]);
                tensa_mma_m16n8k16_bf16(s_tile[1], a_frag, b1, s_tile[1]);
                tensa_mma_m16n8k16_bf16(s_tile[2], a_frag, b2, s_tile[2]);
                tensa_mma_m16n8k16_bf16(s_tile[3], a_frag, b3, s_tile[3]);
                tensa_mma_m16n8k16_bf16(s_tile[4], a_frag, b4, s_tile[4]);
                tensa_mma_m16n8k16_bf16(s_tile[5], a_frag, b5, s_tile[5]);
                tensa_mma_m16n8k16_bf16(s_tile[6], a_frag, b6, s_tile[6]);
                tensa_mma_m16n8k16_bf16(s_tile[7], a_frag, b7, s_tile[7]);
            }
            __syncthreads();
        }

        // Prefetch V[k0..k0+64, d_out_base..+128] overlapped with softmax!
#pragma unroll
        for (uint step = 0u; step < 8u; ++step) {
            const uint idx = tid + step * 128u;
            const uint r = idx >> 4;
            const uint c8 = idx & 15u;
            const uint gk = k0 + r;
            const uint safe_k = min(gk, hw - 1u);
            const ulong v_ptr = static_cast<ulong>(safe_k) * stride + 2u * c_dim + d_out_base;
            tensa_cp_async_16_z(sV + sw16(r, c8), reinterpret_cast<const uint4*>(qkv + v_ptr) + c8, r < k_lim);
        }
        tensa_cp_async_commit();

        // Register-resident online softmax
        float row_max[2] = {-1e30f, -1e30f};
        if (full_tile) {
#pragma unroll
            for (uint ni = 0u; ni < 8u; ++ni) {
                s_tile[ni][0] *= scale_log2; s_tile[ni][1] *= scale_log2;
                s_tile[ni][2] *= scale_log2; s_tile[ni][3] *= scale_log2;
                row_max[0] = fmaxf(row_max[0], fmaxf(s_tile[ni][0], s_tile[ni][1]));
                row_max[1] = fmaxf(row_max[1], fmaxf(s_tile[ni][2], s_tile[ni][3]));
            }
        } else {
#pragma unroll
            for (uint ni = 0u; ni < 8u; ++ni) {
                const uint k_c0 = ni * 8u + 2u * t4;
                const uint k_c1 = k_c0 + 1u;
                s_tile[ni][0] = (k_c0 < k_lim) ? (s_tile[ni][0] * scale_log2) : -1e30f;
                s_tile[ni][1] = (k_c1 < k_lim) ? (s_tile[ni][1] * scale_log2) : -1e30f;
                s_tile[ni][2] = (k_c0 < k_lim) ? (s_tile[ni][2] * scale_log2) : -1e30f;
                s_tile[ni][3] = (k_c1 < k_lim) ? (s_tile[ni][3] * scale_log2) : -1e30f;
                row_max[0] = fmaxf(row_max[0], fmaxf(s_tile[ni][0], s_tile[ni][1]));
                row_max[1] = fmaxf(row_max[1], fmaxf(s_tile[ni][2], s_tile[ni][3]));
            }
        }
        row_max[0] = fmaxf(row_max[0], __shfl_xor_sync(0xffffffffu, row_max[0], 1));
        row_max[0] = fmaxf(row_max[0], __shfl_xor_sync(0xffffffffu, row_max[0], 2));
        row_max[1] = fmaxf(row_max[1], __shfl_xor_sync(0xffffffffu, row_max[1], 1));
        row_max[1] = fmaxf(row_max[1], __shfl_xor_sync(0xffffffffu, row_max[1], 2));

        const float m_new0 = fmaxf(m_row[0], row_max[0]);
        const float m_new1 = fmaxf(m_row[1], row_max[1]);
        const float a0 = (k0 == 0u) ? 0.0f : exp2f(m_row[0] - m_new0);
        const float a1 = (k0 == 0u) ? 0.0f : exp2f(m_row[1] - m_new1);
        if (k0 > 0u) {
#pragma unroll
            for (uint di = 0u; di < 16u; ++di) {
                o_acc[di][0] *= a0; o_acc[di][1] *= a0;
                o_acc[di][2] *= a1; o_acc[di][3] *= a1;
            }
        }

        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        uint p_reg[4][4];
#pragma unroll
        for (uint hk = 0u; hk < 4u; ++hk) {
            const uint n0 = hk * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = (full_tile || n0 * 8u + 2u * t4      < k_lim) ? exp2f(s_tile[n0][0] - m_new0) : 0.0f;
            const float p01 = (full_tile || n0 * 8u + 2u * t4 + 1u < k_lim) ? exp2f(s_tile[n0][1] - m_new0) : 0.0f;
            const float p02 = (full_tile || n0 * 8u + 2u * t4      < k_lim) ? exp2f(s_tile[n0][2] - m_new1) : 0.0f;
            const float p03 = (full_tile || n0 * 8u + 2u * t4 + 1u < k_lim) ? exp2f(s_tile[n0][3] - m_new1) : 0.0f;
            const float p10 = (full_tile || n1 * 8u + 2u * t4      < k_lim) ? exp2f(s_tile[n1][0] - m_new0) : 0.0f;
            const float p11 = (full_tile || n1 * 8u + 2u * t4 + 1u < k_lim) ? exp2f(s_tile[n1][1] - m_new0) : 0.0f;
            const float p12 = (full_tile || n1 * 8u + 2u * t4      < k_lim) ? exp2f(s_tile[n1][2] - m_new1) : 0.0f;
            const float p13 = (full_tile || n1 * 8u + 2u * t4 + 1u < k_lim) ? exp2f(s_tile[n1][3] - m_new1) : 0.0f;
            p_sum0 += (p00 + p01) + (p10 + p11);
            p_sum1 += (p02 + p03) + (p12 + p13);
            p_reg[hk][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_reg[hk][1] = tensa_f32x2_to_bf16x2(p02, p03);
            p_reg[hk][2] = tensa_f32x2_to_bf16x2(p10, p11);
            p_reg[hk][3] = tensa_f32x2_to_bf16x2(p12, p13);
        }
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
        l_row[0] = fmaf(l_row[0], a0, p_sum0);
        l_row[1] = fmaf(l_row[1], a1, p_sum1);
        m_row[0] = m_new0;
        m_row[1] = m_new1;

        tensa_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (uint d2 = 0u; d2 < 8u; ++d2) {
            const uint di0 = d2 * 2u;
            const uint di1 = di0 + 1u;
            const uint v_c8 = di0 + a_c8_off;
#pragma unroll
            for (uint hk = 0u; hk < 4u; ++hk) {
                uint v4[4];
                tensa_ldmatrix_x4_trans(v4, sV + sw16(hk * 16u + a_row_off, v_c8));
                const uint v0[2] = {v4[0], v4[1]};
                const uint v1[2] = {v4[2], v4[3]};
                tensa_mma_m16n8k16_bf16(o_acc[di0], p_reg[hk], v0, o_acc[di0]);
                tensa_mma_m16n8k16_bf16(o_acc[di1], p_reg[hk], v1, o_acc[di1]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l_row[0] > 1e-20f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 1e-20f) ? (1.0f / l_row[1]) : 0.0f;
    const uint gq0 = q_base + warp_q0 + g;
    const uint gq1 = gq0 + 8u;
#pragma unroll
    for (uint di = 0u; di < 16u; ++di) {
        const uint d0 = d_out_base + di * 8u + 2u * t4;
        if (gq0 < hw) {
            *reinterpret_cast<uint*>(out + static_cast<ulong>(gq0) * c_dim + d0) =
                tensa_f32x2_to_bf16x2(o_acc[di][0] * inv0, o_acc[di][1] * inv0);
        }
        if (gq1 < hw) {
            *reinterpret_cast<uint*>(out + static_cast<ulong>(gq1) * c_dim + d0) =
                tensa_f32x2_to_bf16x2(o_acc[di][2] * inv1, o_acc[di][3] * inv1);
        }
    }
#endif
}

/// Device-to-device BF16 / 16-bit slice copy (`uint4` 128-bit vectorized when 16-byte aligned).
/// Eliminates GPU->CPU->GPU PCIe roundtrips in Wan 3D VAE causal caches and tensor slicing.
TENSA_KERNEL wan_copy_u16(
    TENSA_GRID_PARAM,
    const ushort* src,
    ushort* dst,
    ulong count
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const ulong idx8 = gid * 8ull;
    if (idx8 >= count) return;
    const ulong align_mask =
        (reinterpret_cast<ulong>(src) | reinterpret_cast<ulong>(dst)) & 15ull;
    if (align_mask == 0ull && idx8 + 8ull <= count) {
        reinterpret_cast<uint4*>(dst)[gid] = __ldg(reinterpret_cast<const uint4*>(src) + gid);
        return;
    }
    const ulong end = (idx8 + 8ull < count) ? (idx8 + 8ull) : count;
    for (ulong i = idx8; i < end; ++i) {
        dst[i] = __ldg(src + i);
    }
}
