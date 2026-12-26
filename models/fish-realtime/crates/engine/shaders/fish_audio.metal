// Native Metal compute shaders for Fish Audio Realtime1-Mini shared 0.6B causal audio encoder
// and BF16 linear/elementwise primitives (`clade:RFC-134`).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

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

// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))), using Abramowitz-Stegun 7.1.26 (max err < 1.5e-7).
static inline float fish_erff(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f
        + t * (-0.284496736f
        + t * (1.421413741f
        + t * (-1.453152027f
        + t * 1.061405429f))));
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

static inline float fish_gelu(float x) {
    return 0.5f * x * (1.0f + fish_erff(x * 0.7071067811865475f));
}

// ---------------------------------------------------------------------------
// 1. 3x3 Stride-2 Pad-1 Conv2d + Bias + Exact GELU (BF16 IO, FP32 accumulation)
//    Grid: (w_out, h_out, batch * c_out)
// ---------------------------------------------------------------------------

kernel void conv2d_3x3_s2_gelu_bf16(
    const device bfloat* input [[buffer(0)]],
    const device bfloat* weight [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* output [[buffer(3)]],
    constant Conv2dParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ow = gid.x;
    uint oh = gid.y;
    uint bc = gid.z;
    if (ow >= p.w_out || oh >= p.h_out || bc >= p.batch * p.c_out) {
        return;
    }
    uint b = bc / p.c_out;
    uint oc = bc - b * p.c_out;

    int ih_base = int(oh * 2) - 1;
    int iw_base = int(ow * 2) - 1;

    float acc = float(bias[oc]);
    size_t in_batch_base = size_t(b) * size_t(p.c_in) * size_t(p.h_in) * size_t(p.w_in);
    size_t w_oc_base = size_t(oc) * size_t(p.c_in) * 9u;

    for (uint ic = 0; ic < p.c_in; ++ic) {
        size_t in_c_base = in_batch_base + size_t(ic) * size_t(p.h_in) * size_t(p.w_in);
        size_t w_c_base = w_oc_base + size_t(ic) * 9u;
        #pragma clang loop unroll(full)
        for (int kh = 0; kh < 3; ++kh) {
            int ih = ih_base + kh;
            if (ih < 0 || ih >= int(p.h_in)) {
                continue;
            }
            size_t in_row = in_c_base + size_t(ih) * size_t(p.w_in);
            size_t w_row = w_c_base + size_t(kh) * 3u;
            #pragma clang loop unroll(full)
            for (int kw = 0; kw < 3; ++kw) {
                int iw = iw_base + kw;
                if (iw >= 0 && iw < int(p.w_in)) {
                    acc = fma(float(input[in_row + size_t(iw)]), float(weight[w_row + size_t(kw)]), acc);
                }
            }
        }
    }

    size_t out_idx = (size_t(bc) * size_t(p.h_out) + size_t(oh)) * size_t(p.w_out) + size_t(ow);
    output[out_idx] = bfloat(fish_gelu(acc));
}

// ---------------------------------------------------------------------------
// 1b. im2col for 3x3 Stride-2 Pad-1 Conv2d: [B, C_in, H_in, W_in] -> [B * H_out * W_out, C_in * 9]
//     Grid: (C_in * 9, H_out * W_out, B)
// ---------------------------------------------------------------------------

kernel void im2col_3x3_s2_bf16(
    const device bfloat* input [[buffer(0)]],
    device bfloat* col [[buffer(1)]],
    constant Conv2dParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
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

// ---------------------------------------------------------------------------
// 1c. Transpose [B * H_out * W_out, C_out] -> [B, C_out, H_out, W_out]
//     Grid: (H_out * W_out, C_out, B)
// ---------------------------------------------------------------------------

kernel void col2chw_bf16(
    const device bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant Conv2dParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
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

// ---------------------------------------------------------------------------
// 3b. Hardware-Accelerated 32x32x32 Tiled BF16 GEMM (simdgroup_float8x8) + Bias + Optional GELU
//     Grid (threadgroups): (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1)
// ---------------------------------------------------------------------------

kernel void bf16_gemm_bias_sg(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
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
    if (row0 >= p.m || col0 >= p.n) {
        return;
    }

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool k_vec = ((p.k & 3u) == 0u);
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        bool full_k = (k0 + BK <= p.k);
        for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < p.m) {
                const device bfloat* xp = x + size_t(gr) * size_t(p.k) + size_t(k0 + c);
                if (full_k && k_vec) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) =
                        float4(*reinterpret_cast<const device bfloat4*>(xp));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < p.k) ? float(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < p.n) {
                const device bfloat* wp = w + size_t(gc) * size_t(p.k) + size_t(k0 + c);
                if (full_k && k_vec) {
                    *reinterpret_cast<threadgroup float4*>(dst_b) =
                        float4(*reinterpret_cast<const device bfloat4*>(wp));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c + i;
                        dst_b[i] = (gk < p.k) ? float(wp[i]) : 0.0f;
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
        if (gr < p.m && gc < p.n) {
            float v = sA[idx];
            if (p.has_bias != 0u) {
                v += float(bias[gc]);
            }
            if (p.apply_gelu != 0u) {
                v = fish_gelu(v);
            }
            out[size_t(gr) * size_t(p.n) + size_t(gc)] = bfloat(v);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Permute [B_blk, C, F, T_pad] -> Packed [TotalFrames, C * F]
//    block_out_lens[b]: valid frames in block b; block_out_offs[b]: destination frame offset.
//    Grid: (channels * freq_dim, t_padded, num_blocks)
// ---------------------------------------------------------------------------

kernel void conv2d_permute_pack_bf16(
    const device bfloat* input [[buffer(0)]],
    const device uint* block_out_lens [[buffer(1)]],
    const device uint* block_out_offs [[buffer(2)]],
    device bfloat* output [[buffer(3)]],
    constant ConvPackParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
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

// ---------------------------------------------------------------------------
// 3. Register-Tiled Vectorized BF16 Linear (BM=8 rows reuse each weight load 8x!):
//    out[m, n] = dot(x[m, :], w[n, :]) (+ bias[n]) (optional GELU)
//    Threadgroup: (32, 4, 1) -> 4 simdgroups compute 4 output features x up to 8 input rows.
//    Grid (threadgroups): (ceil(N / 4), ceil(M / 8), 1)
// ---------------------------------------------------------------------------

kernel void bf16_linear_bias(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint n = tgid.x * 4u + sg_id;
    uint m0 = tgid.y * 8u;
    if (n >= p.n || m0 >= p.m) {
        return;
    }
    uint bm = min(8u, p.m - m0);

    const device bfloat* w_row = w + size_t(n) * size_t(p.k);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint k4 = p.k >> 2;
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w_row);
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = float4(w4[i]);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 8u; ++r) {
            if (r < bm) {
                const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(
                    x + size_t(m0 + r) * size_t(p.k)
                );
                float4 xv = float4(x4[i]);
                acc[r] = fma(xv.x, wv.x, acc[r]);
                acc[r] = fma(xv.y, wv.y, acc[r]);
                acc[r] = fma(xv.z, wv.z, acc[r]);
                acc[r] = fma(xv.w, wv.w, acc[r]);
            }
        }
    }
    uint tail_start = k4 << 2;
    for (uint i = tail_start + lane; i < p.k; i += 32u) {
        float wv = float(w_row[i]);
        for (uint r = 0; r < bm; ++r) {
            acc[r] = fma(float(x[size_t(m0 + r) * size_t(p.k) + i]), wv, acc[r]);
        }
    }

    float bval = (p.has_bias != 0u) ? float(bias[n]) : 0.0f;
    for (uint r = 0; r < bm; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            sum += bval;
            if (p.apply_gelu != 0u) {
                sum = fish_gelu(sum);
            }
            out[size_t(m0 + r) * size_t(p.n) + size_t(n)] = bfloat(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Standard LayerNorm (BF16 IO, FP32 mean/var)
//    Grid (threadgroups): (1, S, 1), Threadgroup: (256, 1, 1) (8 simdgroups)
// ---------------------------------------------------------------------------

kernel void layernorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* b [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LayerNormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint row = tgid.y;
    if (row >= p.s) {
        return;
    }
    const device bfloat* xr = x + size_t(row) * size_t(p.d);
    device bfloat* orow = out + size_t(row) * size_t(p.d);

    threadgroup float sm_sum[8];
    threadgroup float sm_sq[8];

    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        local_sum += float(xr[i]);
    }
    float sg_s = simd_sum(local_sum);
    if (lane == 0u) {
        sm_sum[sg_id] = sg_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sum = 0.0f;
    if (sg_id == 0u) {
        float v = (lane < 8u) ? sm_sum[lane] : 0.0f;
        total_sum = simd_sum(v);
        if (lane == 0u) {
            sm_sum[0] = total_sum / float(p.d);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm_sum[0];

    float local_sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float diff = float(xr[i]) - mean;
        local_sq = fma(diff, diff, local_sq);
    }
    float sg_q = simd_sum(local_sq);
    if (lane == 0u) {
        sm_sq[sg_id] = sg_q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane < 8u) ? sm_sq[lane] : 0.0f;
        float var = simd_sum(v) / float(p.d);
        if (lane == 0u) {
            sm_sq[0] = rsqrt(var + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = sm_sq[0];

    for (uint i = tid; i < p.d; i += 256u) {
        float y = (float(xr[i]) - mean) * inv_std * float(w[i]) + float(b[i]);
        orow[i] = bfloat(y);
    }
}

// ---------------------------------------------------------------------------
// 5. Interleaved Complex RoPE for Audio Encoder (in-place on Q and K)
//    pos_ids[s]: per-token segment-local position index (0..seg_len-1).
//    Grid: (head_dim / 2, num_heads, S)
// ---------------------------------------------------------------------------

kernel void audio_rope_interleaved_bf16(
    device bfloat* q [[buffer(0)]],
    device bfloat* k [[buffer(1)]],
    const device uint* pos_ids [[buffer(2)]],
    constant AudioRopeParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint pair = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    uint half_d = p.head_dim >> 1;
    if (pair >= half_d || h >= p.num_heads || s >= p.s) {
        return;
    }
    float angle = float(pos_ids[s]) * exp2(float(pair) * p.log_base_inv);
    float c_val;
    float s_val = sincos(angle, c_val);
    // Match PyTorch `precompute_freqs_cis` BF16 storage cast before FP32 rotation.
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

// ---------------------------------------------------------------------------
// 6. Per-Segment Sliding-Window Multi-Head SDPA (BF16 IO, FP32 online softmax)
//    seg_bounds[s * 2 + 0] = seg_start, seg_bounds[s * 2 + 1] = seg_end.
//    Grid (threadgroups): (1, num_heads, S), Threadgroup: (32, 1, 1) (1 simdgroup per (s, h))
// ---------------------------------------------------------------------------

kernel void audio_window_sdpa_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device uint* seg_bounds [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant AudioSdpaParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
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
    const device bfloat* q_ptr = q + size_t(s) * row_stride + size_t(h) * size_t(p.head_dim);
    device bfloat* o_ptr = out + size_t(s) * row_stride + size_t(h) * size_t(p.head_dim);

    // Supports head_dim <= 128 (4 elems/lane); Audio Encoder has head_dim = 64 (2 elems/lane).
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
        const device bfloat* k_ptr = k + size_t(t) * row_stride + size_t(h) * size_t(p.head_dim);
        const device bfloat* v_ptr = v + size_t(t) * row_stride + size_t(h) * size_t(p.head_dim);
        float dot = 0.0f;
        for (uint i = 0; i < elems; ++i) {
            dot = fma(qv[i], float(k_ptr[d_off + i]), dot);
        }
        float score = simd_sum(dot);
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float beta = exp(score - m_new);
        l_i = l_i * alpha + beta;
        for (uint i = 0; i < elems; ++i) {
            ov[i] = fma(beta, float(v_ptr[d_off + i]), ov[i] * alpha);
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint i = 0; i < elems; ++i) {
        o_ptr[d_off + i] = bfloat(ov[i] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 7. Elementwise Bias (+ optional GELU) and Residual Add (BF16)
//    Grid: (D, S, 1)
// ---------------------------------------------------------------------------

kernel void bias_gelu_bf16(
    device bfloat* x [[buffer(0)]],
    const device bfloat* bias [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    size_t idx = size_t(s) * size_t(p.d) + size_t(d);
    float v = float(x[idx]) + float(bias[d]);
    if (p.apply_gelu != 0u) {
        v = fish_gelu(v);
    }
    x[idx] = bfloat(v);
}

kernel void residual_add_bf16(
    device bfloat* dst [[buffer(0)]],
    const device bfloat* src [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    size_t idx = size_t(s) * size_t(p.d) + size_t(d);
    dst[idx] = bfloat(float(dst[idx]) + float(src[idx]));
}

// ---------------------------------------------------------------------------
// 8. Row Gather / Embedding Lookup / Audio Embedding Splice (BF16)
//    Grid: (D, S, 1)
// ---------------------------------------------------------------------------

kernel void gather_rows_bf16(
    const device bfloat* table [[buffer(0)]],
    const device uint* row_ids [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint src_row = row_ids[s];
    out[size_t(s) * size_t(p.d) + size_t(d)] = table[size_t(src_row) * size_t(p.d) + size_t(d)];
}

kernel void splice_rows_bf16(
    device bfloat* dst [[buffer(0)]],
    const device bfloat* src [[buffer(1)]],
    const device uint* dst_rows [[buffer(2)]],
    const device uint* src_rows [[buffer(3)]],
    constant ElemParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint dr = dst_rows[s];
    uint sr = src_rows[s];
    dst[size_t(dr) * size_t(p.d) + size_t(d)] = src[size_t(sr) * size_t(p.d) + size_t(d)];
}
