// CUDA C++ twin of shaders/fish_audio.metal compiled via NVRTC (`clade:RFC-134`).
// Uses tensa-cuda's Q4_GRID_PARAM / Q4_KERNEL ABI (shared with qwen4-rs-backend common.cuh).

#define q4_gid() thread_position_in_grid()
#define q4_tgid() threadgroup_position_in_grid()
#define q4_lane() thread_index_in_simdgroup()
#define q4_sg_id() simdgroup_index_in_threadgroup()

namespace fish_audio_detail {

__device__ __forceinline__ uint pack_bf16x2(bfloat a, bfloat b) {
    return static_cast<uint>(a.bits) | (static_cast<uint>(b.bits) << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint (&a)[4], const uint (&b)[2], const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}
#endif

struct Conv2dParams {
    uint batch;
    uint c_in;
    uint c_out;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
};

struct ConvPackParams {
    uint num_blocks;
    uint channels;
    uint freq_dim;
    uint t_padded;
};

struct LinearParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
    uint apply_gelu;
};

struct LayerNormParams {
    uint s;
    uint d;
    float eps;
};

struct AudioRopeParams {
    uint s;
    uint num_heads;
    uint head_dim;
    float log_base_inv;
};

struct AudioSdpaParams {
    uint s;
    uint num_heads;
    uint head_dim;
    int win_left;
    int win_right;
    float scale;
};

struct ElemParams {
    uint s;
    uint d;
    uint apply_gelu;
};

__device__ __forceinline__ float fish_erff(float x) {
    return erff(x);
}

__device__ __forceinline__ float fish_gelu(float x) {
    return 0.5f * x * (1.0f + fish_erff(x * 0.7071067811865475f));
}

} // namespace fish_audio_detail

Q4_KERNEL conv2d_3x3_s2_gelu_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ input,
    const bfloat* __restrict__ weight,
    const bfloat* __restrict__ bias,
    bfloat* __restrict__ output,
    const fish_audio_detail::Conv2dParams p
) {
    uint3 gid = q4_gid();
    uint ow = gid.x;
    uint oh = gid.y;
    uint bc = gid.z;
    if (ow >= p.w_out || oh >= p.h_out || bc >= p.batch * p.c_out) {
        return;
    }
    uint b = bc / p.c_out;
    uint oc = bc - b * p.c_out;

    int ih_base = int(oh * 2u) - 1;
    int iw_base = int(ow * 2u) - 1;

    float acc = float(bias[oc]);
    size_t in_batch_base = size_t(b) * size_t(p.c_in) * size_t(p.h_in) * size_t(p.w_in);
    size_t w_oc_base = size_t(oc) * size_t(p.c_in) * 9u;

    for (uint ic = 0; ic < p.c_in; ++ic) {
        size_t in_c_base = in_batch_base + size_t(ic) * size_t(p.h_in) * size_t(p.w_in);
        size_t w_c_base = w_oc_base + size_t(ic) * 9u;
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            int ih = ih_base + kh;
            if (ih < 0 || ih >= int(p.h_in)) {
                continue;
            }
            size_t in_row = in_c_base + size_t(ih) * size_t(p.w_in);
            size_t w_row = w_c_base + size_t(kh) * 3u;
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                int iw = iw_base + kw;
                if (iw >= 0 && iw < int(p.w_in)) {
                    acc = fmaf(float(input[in_row + size_t(iw)]), float(weight[w_row + size_t(kw)]), acc);
                }
            }
        }
    }

    size_t out_idx = (size_t(bc) * size_t(p.h_out) + size_t(oh)) * size_t(p.w_out) + size_t(ow);
    output[out_idx] = bfloat(fish_audio_detail::fish_gelu(acc));
}

Q4_KERNEL im2col_3x3_s2_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ input,
    bfloat* __restrict__ col,
    const fish_audio_detail::Conv2dParams p
) {
    uint3 gid = q4_gid();
    uint k_col = gid.x;
    uint hw = gid.y;
    uint b = gid.z;
    uint k_dim = p.c_in * 9u;
    uint hw_out = p.h_out * p.w_out;
    if (k_col >= k_dim || hw >= hw_out || b >= p.batch) {
        return;
    }
    uint ic = k_col / 9u;
    uint rem = k_col - ic * 9u;
    int kh = int(rem / 3u);
    int kw = int(rem % 3u);
    uint oh = hw / p.w_out;
    uint ow = hw - oh * p.w_out;
    int ih = int(oh * 2u) - 1 + kh;
    int iw = int(ow * 2u) - 1 + kw;

    bfloat val = bfloat(0.0f);
    if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) {
        size_t in_idx = (((size_t(b) * size_t(p.c_in) + size_t(ic)) * size_t(p.h_in) + size_t(ih))
            * size_t(p.w_in)) + size_t(iw);
        val = input[in_idx];
    }
    size_t row = size_t(b) * size_t(hw_out) + size_t(hw);
    col[row * size_t(k_dim) + size_t(k_col)] = val;
}

Q4_KERNEL col2chw_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ src,
    bfloat* __restrict__ dst,
    const fish_audio_detail::Conv2dParams p
) {
    uint3 gid = q4_gid();
    uint hw = gid.x;
    uint oc = gid.y;
    uint b = gid.z;
    uint hw_out = p.h_out * p.w_out;
    if (hw >= hw_out || oc >= p.c_out || b >= p.batch) {
        return;
    }
    size_t src_row = size_t(b) * size_t(hw_out) + size_t(hw);
    size_t dst_idx = (size_t(b) * size_t(p.c_out) + size_t(oc)) * size_t(hw_out) + size_t(hw);
    dst[dst_idx] = src[src_row * size_t(p.c_out) + size_t(oc)];
}

Q4_KERNEL bf16_gemm_bias_sg(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const bfloat* __restrict__ w,
    const bfloat* __restrict__ bias,
    bfloat* __restrict__ out,
    const fish_audio_detail::LinearParams p
) {
    // 32x32x32 tiled GEMM (128 threads = 4 warps; SM80+ uses mma.sync.aligned.m16n8k16 Tensor Cores).
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    uint3 tgid = q4_tgid();
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) {
        return;
    }
    uint tid = thread_index_in_threadgroup();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    uint gid = lane >> 2;
    uint tid4 = lane & 3u;
    uint wm = (warp_id >> 1) * 16u;
    uint wn = (warp_id & 1u) * 16u;

    __shared__ bfloat sA[BM * BK];
    __shared__ bfloat sB[BN * BK];

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    bool k_aligned8 = ((p.k & 7u) == 0u);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        if (k_aligned8 && (k0 + BK <= p.k)) {
            // 128 threads x 8 bf16 (uint4) = 1024 bf16 = full 32x32 tile in 1 load!
            uint r = tid >> 2;         // 0..31
            uint c8 = (tid & 3u) << 3; // 0, 8, 16, 24
            uint gr = row0 + r;
            uint gc = col0 + r;
            uint4 va = (gr < p.m)
                ? __ldg(reinterpret_cast<const uint4*>(x + size_t(gr) * size_t(p.k) + k0 + c8))
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 vb = (gc < p.n)
                ? __ldg(reinterpret_cast<const uint4*>(w + size_t(gc) * size_t(p.k) + k0 + c8))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sA + r * BK + c8) = va;
            *reinterpret_cast<uint4*>(sB + r * BK + c8) = vb;
        } else {
            #pragma unroll
            for (uint step = 0u; step < 8u; ++step) {
                uint idx = tid + step * 128u;
                uint r = idx >> 5;
                uint c = idx & 31u;
                uint gr = row0 + r;
                uint gc = col0 + r;
                uint gk = k0 + c;
                sA[idx] = (gr < p.m && gk < p.k) ? x[size_t(gr) * size_t(p.k) + gk] : bfloat(0.0f);
                sB[idx] = (gc < p.n && gk < p.k) ? w[size_t(gc) * size_t(p.k) + gk] : bfloat(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint kt = 0u; kt < 2u; ++kt) {
            uint k_off = kt * 16u + tid4 * 2u;
            uint a_frag[4];
            a_frag[0] = fish_audio_detail::pack_bf16x2(
                sA[(wm + gid) * BK + k_off], sA[(wm + gid) * BK + k_off + 1u]
            );
            a_frag[1] = fish_audio_detail::pack_bf16x2(
                sA[(wm + gid + 8u) * BK + k_off], sA[(wm + gid + 8u) * BK + k_off + 1u]
            );
            a_frag[2] = fish_audio_detail::pack_bf16x2(
                sA[(wm + gid) * BK + k_off + 8u], sA[(wm + gid) * BK + k_off + 9u]
            );
            a_frag[3] = fish_audio_detail::pack_bf16x2(
                sA[(wm + gid + 8u) * BK + k_off + 8u], sA[(wm + gid + 8u) * BK + k_off + 9u]
            );
            #pragma unroll
            for (uint nt = 0u; nt < 2u; ++nt) {
                uint nr = wn + nt * 8u + gid;
                uint b_frag[2];
                b_frag[0] = fish_audio_detail::pack_bf16x2(
                    sB[nr * BK + k_off], sB[nr * BK + k_off + 1u]
                );
                b_frag[1] = fish_audio_detail::pack_bf16x2(
                    sB[nr * BK + k_off + 8u], sB[nr * BK + k_off + 9u]
                );
                fish_audio_detail::mma_m16n8k16_bf16(acc[nt], a_frag, b_frag, acc[nt]);
            }
        }
        __syncthreads();
    }

    uint gr0 = row0 + wm + gid;
    uint gr1 = gr0 + 8u;
    #pragma unroll
    for (uint nt = 0u; nt < 2u; ++nt) {
        uint gc0 = col0 + wn + nt * 8u + tid4 * 2u;
        uint gc1 = gc0 + 1u;
        float b0 = (p.has_bias != 0u && gc0 < p.n) ? float(bias[gc0]) : 0.0f;
        float b1 = (p.has_bias != 0u && gc1 < p.n) ? float(bias[gc1]) : 0.0f;
        if (gr0 < p.m) {
            if (gc0 < p.n) {
                float v = acc[nt][0] + b0;
                if (p.apply_gelu != 0u) v = fish_audio_detail::fish_gelu(v);
                out[size_t(gr0) * size_t(p.n) + size_t(gc0)] = bfloat(v);
            }
            if (gc1 < p.n) {
                float v = acc[nt][1] + b1;
                if (p.apply_gelu != 0u) v = fish_audio_detail::fish_gelu(v);
                out[size_t(gr0) * size_t(p.n) + size_t(gc1)] = bfloat(v);
            }
        }
        if (gr1 < p.m) {
            if (gc0 < p.n) {
                float v = acc[nt][2] + b0;
                if (p.apply_gelu != 0u) v = fish_audio_detail::fish_gelu(v);
                out[size_t(gr1) * size_t(p.n) + size_t(gc0)] = bfloat(v);
            }
            if (gc1 < p.n) {
                float v = acc[nt][3] + b1;
                if (p.apply_gelu != 0u) v = fish_audio_detail::fish_gelu(v);
                out[size_t(gr1) * size_t(p.n) + size_t(gc1)] = bfloat(v);
            }
        }
    }
#else
    __shared__ float sA[BM * (BK + 4u)];
    __shared__ float sB[BN * (BK + 4u)];

    uint tr = (tid / 8u) * 2u;
    uint tc = (tid % 8u) * 4u;
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;
            uint gk = k0 + c;
            sA[r * (BK + 4u) + c] = (gr < p.m && gk < p.k) ? float(x[size_t(gr) * size_t(p.k) + gk]) : 0.0f;
            sB[r * (BK + 4u) + c] = (gc < p.n && gk < p.k) ? float(w[size_t(gc) * size_t(p.k) + gk]) : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0u; kk < BK; ++kk) {
            float a0 = sA[(tr + 0u) * (BK + 4u) + kk];
            float a1 = sA[(tr + 1u) * (BK + 4u) + kk];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float bv = sB[(tc + j) * (BK + 4u) + kk];
                acc[0][j] = fmaf(a0, bv, acc[0][j]);
                acc[1][j] = fmaf(a1, bv, acc[1][j]);
            }
        }
        __syncthreads();
    }

    for (uint i = 0u; i < 2u; ++i) {
        uint gr = row0 + tr + i;
        if (gr >= p.m) continue;
        for (uint j = 0u; j < 4u; ++j) {
            uint gc = col0 + tc + j;
            if (gc >= p.n) continue;
            float v = acc[i][j];
            if (p.has_bias != 0u) v += float(bias[gc]);
            if (p.apply_gelu != 0u) v = fish_audio_detail::fish_gelu(v);
            out[size_t(gr) * size_t(p.n) + size_t(gc)] = bfloat(v);
        }
    }
#endif
}

Q4_KERNEL conv2d_permute_pack_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ input,
    const uint* __restrict__ block_out_lens,
    const uint* __restrict__ block_out_offs,
    bfloat* __restrict__ output,
    const fish_audio_detail::ConvPackParams p
) {
    uint3 gid = q4_gid();
    uint cf = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    uint feat_dim = p.channels * p.freq_dim;
    if (b >= p.num_blocks || t >= p.t_padded || cf >= feat_dim) {
        return;
    }
    if (t >= block_out_lens[b]) {
        return;
    }
    uint c = cf / p.freq_dim;
    uint f = cf - c * p.freq_dim;
    size_t src_idx = (((size_t(b) * size_t(p.channels) + size_t(c)) * size_t(p.freq_dim) + size_t(f))
        * size_t(p.t_padded)) + size_t(t);
    size_t dst_frame = size_t(block_out_offs[b] + t);
    output[dst_frame * size_t(feat_dim) + size_t(cf)] = input[src_idx];
}

Q4_KERNEL bf16_linear_bias(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const bfloat* __restrict__ w,
    const bfloat* __restrict__ bias,
    bfloat* __restrict__ out,
    const fish_audio_detail::LinearParams p
) {
    uint lane = q4_lane();
    uint sg_id = q4_sg_id();
    uint3 tgid = q4_tgid();
    uint n = tgid.x * 4u + sg_id;
    uint m0 = tgid.y * 8u;
    if (n >= p.n || m0 >= p.m) {
        return;
    }
    uint bm = min(8u, p.m - m0);

    const bfloat* w_row = w + size_t(n) * size_t(p.k);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint k4 = p.k >> 2;
    const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
    for (uint i = lane; i < k4; i += 32u) {
        uint2 wp = __ldg(w4 + i);
        float w0 = q4_bf16_to_f32(static_cast<ushort>(wp.x & 0xFFFFu));
        float w1 = q4_bf16_to_f32(static_cast<ushort>(wp.x >> 16));
        float w2 = q4_bf16_to_f32(static_cast<ushort>(wp.y & 0xFFFFu));
        float w3 = q4_bf16_to_f32(static_cast<ushort>(wp.y >> 16));
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            if (r < bm) {
                const uint2* x4 = reinterpret_cast<const uint2*>(
                    x + size_t(m0 + r) * size_t(p.k)
                );
                uint2 xp = __ldg(x4 + i);
                acc[r] = fmaf(q4_bf16_to_f32(static_cast<ushort>(xp.x & 0xFFFFu)), w0, acc[r]);
                acc[r] = fmaf(q4_bf16_to_f32(static_cast<ushort>(xp.x >> 16)), w1, acc[r]);
                acc[r] = fmaf(q4_bf16_to_f32(static_cast<ushort>(xp.y & 0xFFFFu)), w2, acc[r]);
                acc[r] = fmaf(q4_bf16_to_f32(static_cast<ushort>(xp.y >> 16)), w3, acc[r]);
            }
        }
    }
    uint tail_start = k4 << 2;
    for (uint i = tail_start + lane; i < p.k; i += 32u) {
        float wv = float(w_row[i]);
        for (uint r = 0; r < bm; ++r) {
            acc[r] = fmaf(float(x[size_t(m0 + r) * size_t(p.k) + i]), wv, acc[r]);
        }
    }
    float bval = (p.has_bias != 0u) ? float(bias[n]) : 0.0f;
    for (uint r = 0; r < bm; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            sum += bval;
            if (p.apply_gelu != 0u) {
                sum = fish_audio_detail::fish_gelu(sum);
            }
            out[size_t(m0 + r) * size_t(p.n) + size_t(n)] = bfloat(sum);
        }
    }
}

Q4_KERNEL layernorm_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const bfloat* __restrict__ w,
    const bfloat* __restrict__ b,
    bfloat* __restrict__ out,
    const fish_audio_detail::LayerNormParams p
) {
    uint tid = threadIdx.x;
    uint lane = tid & 31u;
    uint sg_id = tid >> 5;
    uint3 tgid = q4_tgid();
    uint row = tgid.y;
    if (row >= p.s) {
        return;
    }
    const bfloat* xr = x + size_t(row) * size_t(p.d);
    bfloat* orow = out + size_t(row) * size_t(p.d);

    __shared__ float sm_sum[8];
    __shared__ float sm_sq[8];

    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        local_sum += float(xr[i]);
    }
    float sg_s = simd_sum(local_sum);
    if (lane == 0u) {
        sm_sum[sg_id] = sg_s;
    }
    __syncthreads();

    if (sg_id == 0u) {
        float v = (lane < 8u) ? sm_sum[lane] : 0.0f;
        float total_sum = simd_sum(v);
        if (lane == 0u) {
            sm_sum[0] = total_sum / float(p.d);
        }
    }
    __syncthreads();
    float mean = sm_sum[0];

    float local_sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float diff = float(xr[i]) - mean;
        local_sq = fmaf(diff, diff, local_sq);
    }
    float sg_q = simd_sum(local_sq);
    if (lane == 0u) {
        sm_sq[sg_id] = sg_q;
    }
    __syncthreads();

    if (sg_id == 0u) {
        float v = (lane < 8u) ? sm_sq[lane] : 0.0f;
        float var = simd_sum(v) / float(p.d);
        if (lane == 0u) {
            sm_sq[0] = rsqrtf(var + p.eps);
        }
    }
    __syncthreads();
    float inv_std = sm_sq[0];

    for (uint i = tid; i < p.d; i += 256u) {
        float y = (float(xr[i]) - mean) * inv_std * float(w[i]) + float(b[i]);
        orow[i] = bfloat(y);
    }
}

Q4_KERNEL audio_rope_interleaved_bf16(
    Q4_GRID_PARAM,
    bfloat* __restrict__ q,
    bfloat* __restrict__ k,
    const uint* __restrict__ pos_ids,
    const fish_audio_detail::AudioRopeParams p
) {
    uint3 gid = q4_gid();
    uint pair = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    uint half_d = p.head_dim >> 1;
    if (pair >= half_d || h >= p.num_heads || s >= p.s) {
        return;
    }
    float angle = float(pos_ids[s]) * exp2f(float(pair) * p.log_base_inv);
    float s_val, c_val;
    sincosf(angle, &s_val, &c_val);
    float c_bf = float(bfloat(c_val));
    float s_bf = float(bfloat(s_val));

    size_t idx = (size_t(s) * size_t(p.num_heads) + size_t(h)) * size_t(p.head_dim) + size_t(pair * 2u);
    float q0 = float(q[idx]);
    float q1 = float(q[idx + 1u]);
    q[idx] = bfloat(q0 * c_bf - q1 * s_bf);
    q[idx + 1u] = bfloat(q1 * c_bf + q0 * s_bf);

    float k0 = float(k[idx]);
    float k1 = float(k[idx + 1u]);
    k[idx] = bfloat(k0 * c_bf - k1 * s_bf);
    k[idx + 1u] = bfloat(k1 * c_bf + k0 * s_bf);
}

Q4_KERNEL audio_window_sdpa_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const uint* __restrict__ seg_bounds,
    bfloat* __restrict__ out,
    const fish_audio_detail::AudioSdpaParams p
) {
    uint lane = threadIdx.x & 31u;
    uint3 tgid = q4_tgid();
    uint h = tgid.y;
    uint s = tgid.z;
    if (h >= p.num_heads || s >= p.s) {
        return;
    }

    uint seg_start = seg_bounds[size_t(s) * 2u];
    uint seg_end = seg_bounds[size_t(s) * 2u + 1u];
    int rel_q = int(s) - int(seg_start);
    int k_lo_rel = (p.win_left >= 0) ? max(0, rel_q - p.win_left) : 0;
    int k_hi_rel = (p.win_right >= 0) ? min(int(seg_end - seg_start) - 1, rel_q + p.win_right) : int(seg_end - seg_start) - 1;
    uint k_lo = seg_start + uint(k_lo_rel);
    uint k_hi = seg_start + uint(k_hi_rel);

    size_t row_stride = size_t(p.num_heads) * size_t(p.head_dim);
    const bfloat* q_ptr = q + size_t(s) * row_stride + size_t(h) * size_t(p.head_dim);
    bfloat* o_ptr = out + size_t(s) * row_stride + size_t(h) * size_t(p.head_dim);

    uint elems = p.head_dim >> 5;
    uint d_off = lane * elems;
    float qv[4];
    float ov[4];
    for (uint i = 0; i < elems; ++i) {
        qv[i] = float(q_ptr[d_off + i]) * p.scale;
        ov[i] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = k_lo; t <= k_hi; ++t) {
        const bfloat* k_ptr = k + size_t(t) * row_stride + size_t(h) * size_t(p.head_dim);
        const bfloat* v_ptr = v + size_t(t) * row_stride + size_t(h) * size_t(p.head_dim);
        float dot = 0.0f;
        for (uint i = 0; i < elems; ++i) {
            dot = fmaf(qv[i], float(k_ptr[d_off + i]), dot);
        }
        float score = simd_sum(dot);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        for (uint i = 0; i < elems; ++i) {
            ov[i] = fmaf(beta, float(v_ptr[d_off + i]), ov[i] * alpha);
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint i = 0; i < elems; ++i) {
        o_ptr[d_off + i] = bfloat(ov[i] * inv_l);
    }
}

Q4_KERNEL bias_gelu_bf16(
    Q4_GRID_PARAM,
    bfloat* __restrict__ x,
    const bfloat* __restrict__ bias,
    const fish_audio_detail::ElemParams p
) {
    uint3 gid = q4_gid();
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    size_t idx = size_t(s) * size_t(p.d) + size_t(d);
    float v = float(x[idx]) + float(bias[d]);
    if (p.apply_gelu != 0u) {
        v = fish_audio_detail::fish_gelu(v);
    }
    x[idx] = bfloat(v);
}

Q4_KERNEL residual_add_bf16(
    Q4_GRID_PARAM,
    bfloat* __restrict__ dst,
    const bfloat* __restrict__ src,
    const fish_audio_detail::ElemParams p
) {
    uint3 gid = q4_gid();
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    size_t idx = size_t(s) * size_t(p.d) + size_t(d);
    dst[idx] = bfloat(float(dst[idx]) + float(src[idx]));
}

Q4_KERNEL gather_rows_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ table,
    const uint* __restrict__ row_ids,
    bfloat* __restrict__ out,
    const fish_audio_detail::ElemParams p
) {
    uint3 gid = q4_gid();
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint src_row = row_ids[s];
    out[size_t(s) * size_t(p.d) + size_t(d)] = table[size_t(src_row) * size_t(p.d) + size_t(d)];
}

Q4_KERNEL splice_rows_bf16(
    Q4_GRID_PARAM,
    bfloat* __restrict__ dst,
    const bfloat* __restrict__ src,
    const uint* __restrict__ dst_rows,
    const uint* __restrict__ src_rows,
    const fish_audio_detail::ElemParams p
) {
    uint3 gid = q4_gid();
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint dr = dst_rows[s];
    uint sr = src_rows[s];
    dst[size_t(dr) * size_t(p.d) + size_t(d)] = src[size_t(sr) * size_t(p.d) + size_t(d)];
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// SM80+ Zero-Barrier 4-Warp Split-K Tensor Core BF16 GEMM (`BM=16, BN=16, BK=32`).
// Launches `ceil(N / 16) * ceil(M / 16)` blocks (160..1152 CTAs, saturating all 108..188 SMs!),
// splits K across 4 warps with ZERO __syncthreads() inside the K-loop, and does 1 final 4 KiB
// SMEM reduction. Crushes small/medium-M (M=2..64) ATD (M=8) and AudioEncoder (M=39) workloads!
// Grid: (ceil(N / 16), ceil(M / 16), 1), Block: (128, 1, 1).
Q4_KERNEL_BOUNDS(128, 4) bf16_gemm_m16n16_splitk_tc(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const bfloat* __restrict__ w,
    const bfloat* __restrict__ bias,
    bfloat* __restrict__ out,
    const fish_audio_detail::LinearParams p
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 16u;
    constexpr uint BK = 32u;
    uint3 tgid = q4_tgid();
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) {
        return;
    }
    uint tid = thread_index_in_threadgroup();
    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    uint gid = lane >> 2;  // 0..7
    uint tid4 = lane & 3u; // 0..3

    uint r0 = row0 + gid;
    uint r1 = r0 + 8u;
    uint c0 = col0 + gid;
    uint c1 = c0 + 8u;

    const bfloat* x0 = (r0 < p.m) ? (x + size_t(r0) * size_t(p.k)) : nullptr;
    const bfloat* x1 = (r1 < p.m) ? (x + size_t(r1) * size_t(p.k)) : nullptr;
    const bfloat* w0 = (c0 < p.n) ? (w + size_t(c0) * size_t(p.k)) : nullptr;
    const bfloat* w1 = (c1 < p.n) ? (w + size_t(c1) * size_t(p.k)) : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Per-warp 1 KiB weight SMEM (4 KiB total) so each warp streams W via 128-bit coalesced
    // `uint4` loads (2 loads/lane = full 16x32 tile) with ZERO cross-warp `__syncthreads()`!
    __shared__ bfloat sW[4][BN * BK];
    bfloat* my_sW = sW[warp_id];

    if ((p.k & 15u) == 0u) {
        uint w_r0 = lane >> 2;         // 0..7
        uint w_r1 = w_r0 + 8u;         // 8..15
        uint w_c8 = (lane & 3u) << 3;  // 0, 8, 16, 24
        uint gc_a = col0 + w_r0;
        uint gc_b = col0 + w_r1;
        const bfloat* wa_ptr = (gc_a < p.n) ? (w + size_t(gc_a) * size_t(p.k)) : nullptr;
        const bfloat* wb_ptr = (gc_b < p.n) ? (w + size_t(gc_b) * size_t(p.k)) : nullptr;

        for (uint k0 = warp_id * BK; k0 < p.k; k0 += 4u * BK) {
            uint4 va = (wa_ptr != nullptr && (k0 + w_c8 + 8u <= p.k))
                ? __ldg(reinterpret_cast<const uint4*>(wa_ptr + k0 + w_c8))
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 vb = (wb_ptr != nullptr && (k0 + w_c8 + 8u <= p.k))
                ? __ldg(reinterpret_cast<const uint4*>(wb_ptr + k0 + w_c8))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(my_sW + w_r0 * BK + w_c8) = va;
            *reinterpret_cast<uint4*>(my_sW + w_r1 * BK + w_c8) = vb;
            __syncwarp();

            #pragma unroll
            for (uint kt = 0u; kt < 2u; ++kt) {
                uint kk = k0 + kt * 16u;
                if (kk >= p.k) break;
                uint k_lo = kk + tid4 * 2u;
                uint k_hi = k_lo + 8u;
                uint sk_lo = kt * 16u + tid4 * 2u;
                uint sk_hi = sk_lo + 8u;

                uint a_frag[4];
                if (x0 != nullptr) {
                    a_frag[0] = __ldg(reinterpret_cast<const uint*>(x0 + k_lo));
                    a_frag[2] = __ldg(reinterpret_cast<const uint*>(x0 + k_hi));
                } else {
                    a_frag[0] = 0u;
                    a_frag[2] = 0u;
                }
                if (x1 != nullptr) {
                    a_frag[1] = __ldg(reinterpret_cast<const uint*>(x1 + k_lo));
                    a_frag[3] = __ldg(reinterpret_cast<const uint*>(x1 + k_hi));
                } else {
                    a_frag[1] = 0u;
                    a_frag[3] = 0u;
                }

                uint b0[2];
                b0[0] = *reinterpret_cast<const uint*>(my_sW + gid * BK + sk_lo);
                b0[1] = *reinterpret_cast<const uint*>(my_sW + gid * BK + sk_hi);
                fish_audio_detail::mma_m16n8k16_bf16(acc0, a_frag, b0, acc0);

                uint b1[2];
                b1[0] = *reinterpret_cast<const uint*>(my_sW + (gid + 8u) * BK + sk_lo);
                b1[1] = *reinterpret_cast<const uint*>(my_sW + (gid + 8u) * BK + sk_hi);
                fish_audio_detail::mma_m16n8k16_bf16(acc1, a_frag, b1, acc1);
            }
            __syncwarp();
        }
    } else {
        auto load_pair = [&](const bfloat* ptr, uint off) -> uint {
            if (ptr == nullptr || off >= p.k) return 0u;
            bfloat v0 = ptr[off];
            bfloat v1 = (off + 1u < p.k) ? ptr[off + 1u] : bfloat(0.0f);
            return fish_audio_detail::pack_bf16x2(v0, v1);
        };
        for (uint k0 = warp_id * BK; k0 < p.k; k0 += 4u * BK) {
            #pragma unroll
            for (uint kt = 0u; kt < 2u; ++kt) {
                uint kk = k0 + kt * 16u;
                if (kk >= p.k) break;
                uint k_lo = kk + tid4 * 2u;
                uint k_hi = k_lo + 8u;
                uint a_frag[4] = {
                    load_pair(x0, k_lo), load_pair(x1, k_lo),
                    load_pair(x0, k_hi), load_pair(x1, k_hi)
                };
                uint b0[2] = {load_pair(w0, k_lo), load_pair(w0, k_hi)};
                fish_audio_detail::mma_m16n8k16_bf16(acc0, a_frag, b0, acc0);
                uint b1[2] = {load_pair(w1, k_lo), load_pair(w1, k_hi)};
                fish_audio_detail::mma_m16n8k16_bf16(acc1, a_frag, b1, acc1);
            }
        }
    }

    // Single 4 KiB SMEM reduction across the 4 K-split warps
    __shared__ float partial[4][256];
    float* wp = partial[warp_id];
    uint lc0 = tid4 * 2u;
    uint lc1 = 8u + tid4 * 2u;
    wp[gid * 16u + lc0] = acc0[0];
    wp[gid * 16u + lc0 + 1u] = acc0[1];
    wp[(gid + 8u) * 16u + lc0] = acc0[2];
    wp[(gid + 8u) * 16u + lc0 + 1u] = acc0[3];
    wp[gid * 16u + lc1] = acc1[0];
    wp[gid * 16u + lc1 + 1u] = acc1[1];
    wp[(gid + 8u) * 16u + lc1] = acc1[2];
    wp[(gid + 8u) * 16u + lc1 + 1u] = acc1[3];
    __syncthreads();

    // 128 threads x 2 elements = 256 outputs
    #pragma unroll
    for (uint step = 0u; step < 2u; ++step) {
        uint idx = tid + step * 128u;
        uint lm = idx >> 4;
        uint ln = idx & 15u;
        uint gr = row0 + lm;
        uint gc = col0 + ln;
        if (gr < p.m && gc < p.n) {
            float v = partial[0][idx] + partial[1][idx] + partial[2][idx] + partial[3][idx];
            if (p.has_bias != 0u) v += float(bias[gc]);
            if (p.apply_gelu != 0u) v = fish_audio_detail::fish_gelu(v);
            out[size_t(gr) * size_t(p.n) + size_t(gc)] = bfloat(v);
        }
    }
}
#endif

#undef q4_gid
#undef q4_tgid
#undef q4_lane
#undef q4_sg_id
