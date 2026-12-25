// CUDA port of `shaders/vision_ops.metal` — Qwen4 Vision Tower & Interleaved MRoPE / QSA Indexer
// 3D kernels (`clade:DES-508`). Every kernel name, parameter struct layout, buffer slot order, and
// launch geometry matches the Metal counterpart so `Qwen4Kernels<B>` drives both backends cleanly.
#include "common.cuh"

namespace vision_ops_detail {

typedef unsigned long long usize;

struct VisionGemmParams {
    uint M;
    uint N;
    uint K;
    uint epilogue;
};

struct VisionPosInterpParams {
    uint N;
    uint D;
    uint table_len;
    uint _pad0;
};

struct VisionNormParams {
    uint N;
    uint D;
    float eps;
    uint _pad0;
};

struct VisionRope2dParams {
    uint N;
    uint num_heads;
    uint head_dim;
    uint _pad0;
};

struct VisionAttnParams {
    uint N;
    uint num_imgs;
    uint num_heads;
    uint head_dim;
    float scale;
    uint _pad0;
};

struct VisionScatterParams {
    uint num_vis;
    uint D;
    uint HC;
    uint S;
};

struct QsaBaseParams {
    uint S;
    uint HQ;
    uint HK;
    uint D;
    uint in_stride;
    uint k_off;
    uint v_off;
    uint rotary_dim;
    uint offset;
    uint max_ctx;
    float eps;
    float log_theta_inv;
    float scale;
};

struct QsaMropeParams {
    QsaBaseParams base;
    uint mrope_t;
    uint mrope_h;
    uint mrope_w;
};

struct QsaRopeOffsetParams {
    QsaBaseParams base;
    int rope_pos_base;
    uint _pad0;
    uint _pad1;
};

struct IndexerBaseParams {
    uint S;
    uint in_stride;
    uint idx_off;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint r;
    uint prev_offset;
    uint n_blocks;
    uint block_topk;
    float eps;
    float log_theta_inv;
    float scale;
};

struct IndexerMropeParams {
    IndexerBaseParams base;
    uint mrope_t;
    uint mrope_h;
    uint mrope_w;
};

struct IndexerRopeOffsetParams {
    IndexerBaseParams base;
    int rope_delta;
    uint straddle_block;
    int straddle_pos_t;
    int straddle_pos_h;
    int straddle_pos_w;
    uint mrope_h;
    uint mrope_w;
};

__device__ __forceinline__ float vision_gelu_tanh(float x) {
    if (x >= 10.0f) return x;
    if (x <= -10.0f) return 0.0f;
    const float k = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float vision_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ float vision_apply_epilogue(float v, uint epilogue, float res) {
    if (epilogue == 1u) return vision_gelu_tanh(v);
    if (epilogue == 2u) return vision_gelu_erf(v);
    if (epilogue == 3u) return v + res;
    return v;
}

__device__ __forceinline__ uint mrope_axis_for_pair(uint j, uint s_h, uint s_w) {
    if ((j % 3u) == 1u && j < s_h * 3u) return 1u;
    if ((j % 3u) == 2u && j < s_w * 3u) return 2u;
    return 0u;
}

}  // namespace vision_ops_detail

using namespace vision_ops_detail;

// 1. Tiled BF16 GEMM + Bias + Fused Epilogue (Grid: (ceil(N/64), ceil(M/64), 1), Block: (32, 4, 1))
extern "C" __global__ void vision_bf16_gemm_bias_native(
    const bfloat* __restrict__ x,
    const bfloat* __restrict__ w,
    const bfloat* __restrict__ bias,
    const bfloat* __restrict__ residual,
    bfloat* __restrict__ y,
    VisionGemmParams p) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 16u;
    const uint m_base = blockIdx.y * BM;
    const uint n_base = blockIdx.x * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    __shared__ float As[BM][BK + 1u];
    __shared__ float Bs[BN][BK + 1u];

    const uint tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..127
    // 128 threads cover 64x64 -> each thread owns an 8x4 register sub-tile.
    const uint tr = tid / 16u;       // 0..7 -> rows tr*8 .. tr*8+7
    const uint tc = tid % 16u;       // 0..15 -> cols tc*4 .. tc*4+3

    float acc[8][4];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i)
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            const uint r = idx / BK;
            const uint c = idx % BK;
            const uint gm = m_base + r;
            const uint gn = n_base + r;
            const uint gk = k0 + c;
            As[r][c] = (gm < p.M && gk < p.K) ? float(x[usize(gm) * usize(p.K) + gk]) : 0.0f;
            Bs[r][c] = (gn < p.N && gk < p.K) ? float(w[usize(gn) * usize(p.K) + gk]) : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            float a_reg[8];
            float b_reg[4];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) a_reg[i] = As[tr * 8u + i][kk];
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) b_reg[j] = Bs[tc * 4u + j][kk];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i)
#pragma unroll
                for (uint j = 0u; j < 4u; ++j) acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint gm = m_base + tr * 8u + i;
        if (gm >= p.M) continue;
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint gn = n_base + tc * 4u + j;
            if (gn >= p.N) continue;
            const float v = acc[i][j] + float(bias[gn]);
            const float res =
                (p.epilogue == 3u) ? float(residual[usize(gm) * usize(p.N) + gn]) : 0.0f;
            y[usize(gm) * usize(p.N) + gn] = bfloat(vision_apply_epilogue(v, p.epilogue, res));
        }
    }
}

// 2. 4-Tap Bilinear Position Embedding Gather + In-Place Add
extern "C" __global__ void vision_pos_interp_add_bf16_native(
    bfloat* __restrict__ hidden,
    const bfloat* __restrict__ pos_table,
    const uint* __restrict__ interp_indices,
    const float* __restrict__ interp_weights,
    VisionPosInterpParams p) {
    const uint d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint n = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= p.D || n >= p.N) return;
    const uint base4 = n * 4u;
    float acc = 0.0f;
#pragma unroll
    for (uint tap = 0u; tap < 4u; ++tap) {
        const uint idx = interp_indices[base4 + tap];
        const float w = interp_weights[base4 + tap];
        if (idx < p.table_len && w != 0.0f) {
            acc = fmaf(float(pos_table[usize(idx) * usize(p.D) + d]), w, acc);
        }
    }
    const usize off = usize(n) * usize(p.D) + d;
    hidden[off] = bfloat(float(hidden[off]) + acc);
}

// 3. Standard LayerNorm (BF16 -> BF16, Block: (256, 1, 1), Grid: (N, 1, 1))
extern "C" __global__ void vision_layernorm_bf16_native(
    const bfloat* __restrict__ x,
    const bfloat* __restrict__ w,
    const bfloat* __restrict__ b,
    bfloat* __restrict__ y,
    VisionNormParams p) {
    const uint row = blockIdx.x;
    if (row >= p.N) return;
    const uint tid = threadIdx.x;
    const uint lane = tid & 31u;
    const uint sg_id = tid >> 5;
    const bfloat* row_x = x + usize(row) * usize(p.D);
    bfloat* row_y = y + usize(row) * usize(p.D);

    __shared__ float tg_buf[8];
    float local_sum = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) local_sum += float(row_x[d]);
    const float sg_sum = simd_sum(local_sum);
    if (lane == 0u) tg_buf[sg_id] = sg_sum;
    __syncthreads();
    if (sg_id == 0u) {
        const float v = (lane < 8u) ? tg_buf[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) tg_buf[0] = tot / float(p.D);
    }
    __syncthreads();
    const float mean = tg_buf[0];

    float local_var = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        const float diff = float(row_x[d]) - mean;
        local_var = fmaf(diff, diff, local_var);
    }
    const float sg_var = simd_sum(local_var);
    if (lane == 0u) tg_buf[sg_id] = sg_var;
    __syncthreads();
    if (sg_id == 0u) {
        const float v = (lane < 8u) ? tg_buf[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) tg_buf[0] = rsqrtf(tot / float(p.D) + p.eps);
    }
    __syncthreads();
    const float inv_std = tg_buf[0];

    for (uint d = tid; d < p.D; d += 256u) {
        const float norm = (float(row_x[d]) - mean) * inv_std;
        row_y[d] = bfloat(fmaf(norm, float(w[d]), float(b[d])));
    }
}

// 4. QKV Unpack + 2D Axial Vision RoPE -> BSHD Q/K/V
extern "C" __global__ void vision_qkv_rope2d_split_bf16_native(
    const bfloat* __restrict__ qkv,
    const uint* __restrict__ pos_hw,
    const float* __restrict__ inv_freq,
    bfloat* __restrict__ q_out,
    bfloat* __restrict__ k_out,
    bfloat* __restrict__ v_out,
    VisionRope2dParams p) {
    const uint j = blockIdx.x * blockDim.x + threadIdx.x;
    const uint h = blockIdx.y * blockDim.y + threadIdx.y;
    const uint n = blockIdx.z * blockDim.z + threadIdx.z;
    const uint half_d = p.head_dim >> 1;
    const uint quarter_d = p.head_dim >> 2;
    if (j >= half_d || h >= p.num_heads || n >= p.N) return;

    const float coord = (j < quarter_d) ? float(pos_hw[n * 2u]) : float(pos_hw[n * 2u + 1u]);
    const float freq = inv_freq[(j < quarter_d) ? j : (j - quarter_d)];
    float sv, cv;
    sincosf(coord * freq, &sv, &cv);

    const usize h_stride = usize(p.num_heads) * usize(p.head_dim);
    const usize q_base = usize(n) * 3u * h_stride + usize(h) * usize(p.head_dim);
    const usize k_base = q_base + h_stride;
    const usize v_base = k_base + h_stride;
    const usize dst_base = (usize(h) * usize(p.N) + usize(n)) * usize(p.head_dim);

    const float q0 = float(qkv[q_base + j]);
    const float q1 = float(qkv[q_base + j + half_d]);
    q_out[dst_base + j] = bfloat(q0 * cv - q1 * sv);
    q_out[dst_base + j + half_d] = bfloat(q0 * sv + q1 * cv);

    const float k0 = float(qkv[k_base + j]);
    const float k1 = float(qkv[k_base + j + half_d]);
    k_out[dst_base + j] = bfloat(k0 * cv - k1 * sv);
    k_out[dst_base + j + half_d] = bfloat(k0 * sv + k1 * cv);

    v_out[dst_base + j] = qkv[v_base + j];
    v_out[dst_base + j + half_d] = qkv[v_base + j + half_d];
}

// 5. Packed `cu_seqlens` Q-Tiled Bidirectional FlashAttention-2
//    Grid: (1, num_heads, ceil(N / 32)), Block: (32, 4, 1) -> 32x less K/V DRAM traffic.
extern "C" __global__ void vision_bidir_flash_attn_bf16_native(
    const bfloat* __restrict__ q_in,
    const bfloat* __restrict__ k_in,
    const bfloat* __restrict__ v_in,
    const uint* __restrict__ cu_seqlens,
    bfloat* __restrict__ out,
    VisionAttnParams p) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr float NEG_INF = -1e30f;

    const uint h = blockIdx.y;
    const uint q0 = blockIdx.z * BQ;
    if (h >= p.num_heads || q0 >= p.N) return;

    const uint lane = threadIdx.x;
    const uint sg_id = threadIdx.y;
    const uint q_cnt = min(BQ, p.N - q0);
    const uint q_last = q0 + q_cnt - 1u;

    uint tile_k_start = 0u;
    uint tile_k_end = p.N;
    for (uint img = 0u; img < p.num_imgs; ++img) {
        const uint s0 = cu_seqlens[img];
        const uint s1 = cu_seqlens[img + 1u];
        if (q0 >= s0 && q0 < s1) tile_k_start = s0;
        if (q_last >= s0 && q_last < s1) {
            tile_k_end = s1;
            break;
        }
    }

    uint row_s0[8];
    uint row_s1[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint gq = q0 + sg_id * 8u + r;
        uint rs0 = tile_k_start;
        uint rs1 = tile_k_end;
        if (gq < p.N && p.num_imgs > 1u) {
            for (uint img = 0u; img < p.num_imgs; ++img) {
                const uint s0 = cu_seqlens[img];
                const uint s1 = cu_seqlens[img + 1u];
                if (gq >= s0 && gq < s1) {
                    rs0 = s0;
                    rs1 = s1;
                    break;
                }
            }
        }
        row_s0[r] = rs0;
        row_s1[r] = rs1;
    }

    const uint hd = p.head_dim;
    const usize tok_stride = usize(p.num_heads) * usize(hd);
    const usize h_off = usize(h) * usize(hd);
    const usize qkv_head_off = usize(h) * usize(p.N) * usize(hd);

    __shared__ bfloat Ks[BK * 128u];
    __shared__ bfloat Vs[BK * 128u];

    float qv[8][4];
    float o_acc[8][4];
    float m_row[8];
    float l_row[8];

#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint gq = q0 + sg_id * 8u + r;
        m_row[r] = NEG_INF;
        l_row[r] = 0.0f;
        const bfloat* q_ptr = (gq < p.N) ? (q_in + qkv_head_off + usize(gq) * usize(hd)) : nullptr;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            qv[r][i] = (q_ptr != nullptr && d < hd) ? (float(q_ptr[d]) * p.scale) : 0.0f;
            o_acc[r][i] = 0.0f;
        }
    }

    for (uint k0 = tile_k_start; k0 < tile_k_end; k0 += BK) {
        const uint k_rem = min(BK, tile_k_end - k0);
        for (uint bk = sg_id; bk < k_rem; bk += 4u) {
            const usize kv_off = qkv_head_off + usize(k0 + bk) * usize(hd);
            const bfloat* kp = k_in + kv_off;
            const bfloat* vp = v_in + kv_off;
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < hd) {
                    Ks[bk * 128u + d] = kp[d];
                    Vs[bk * 128u + d] = vp[d];
                }
            }
        }
        __syncthreads();

        for (uint bk = 0u; bk < k_rem; ++bk) {
            const uint gk = k0 + bk;
            float kv[4];
            float vv[4];
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                kv[i] = (d < hd) ? float(Ks[bk * 128u + d]) : 0.0f;
                vv[i] = (d < hd) ? float(Vs[bk * 128u + d]) : 0.0f;
            }
#pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const uint gq = q0 + sg_id * 8u + r;
                if (gq < p.N && gk >= row_s0[r] && gk < row_s1[r]) {
                    float dot = 0.0f;
#pragma unroll
                    for (uint i = 0u; i < 4u; ++i) dot = fmaf(qv[r][i], kv[i], dot);
                    const float score = simd_sum(dot);
                    const float new_m = fmaxf(m_row[r], score);
                    const float alpha = (l_row[r] > 0.0f) ? expf(m_row[r] - new_m) : 0.0f;
                    const float w = expf(score - new_m);
                    l_row[r] = fmaf(l_row[r], alpha, w);
                    m_row[r] = new_m;
#pragma unroll
                    for (uint i = 0u; i < 4u; ++i) o_acc[r][i] = fmaf(o_acc[r][i], alpha, w * vv[i]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint gq = q0 + sg_id * 8u + r;
        if (gq < p.N) {
            const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
            bfloat* out_ptr = out + usize(gq) * tok_stride + h_off;
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < hd) out_ptr[d] = bfloat(o_acc[r][i] * inv_l);
            }
        }
    }
}

// 6. Scatter Visual Embeddings into 4-Stream HC `h_stream[S, HC * D]`
extern "C" __global__ void vision_scatter_hc_tile_bf16_native(
    const bfloat* __restrict__ vis_embeds,
    const uint* __restrict__ vis_slots,
    bfloat* __restrict__ h_stream,
    VisionScatterParams p) {
    const uint d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint v = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= p.D || v >= p.num_vis) return;
    const uint slot = vis_slots[v];
    if (slot >= p.S) return;
    const bfloat val = vis_embeds[usize(v) * usize(p.D) + d];
    const usize row_base = usize(slot) * usize(p.HC) * usize(p.D);
    for (uint c = 0u; c < p.HC; ++c) {
        h_stream[row_base + usize(c) * usize(p.D) + d] = val;
    }
}

// 7a. QSA Q/K RMSNorm + 3D Interleaved MRoPE + Direct KV-Cache Write
extern "C" __global__ void qsa_qk_norm_mrope_kv_write_native(
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ q_w,
    const bfloat* __restrict__ k_w,
    const int* __restrict__ pos_ids_3d,
    bfloat* __restrict__ q_out,
    bfloat* __restrict__ k_cache,
    bfloat* __restrict__ v_cache,
    QsaMropeParams pm) {
    const QsaBaseParams p = pm.base;
    const uint lane = threadIdx.x & 31u;
    const uint head_slot = blockIdx.y;
    const uint s = blockIdx.z;
    if (s >= p.S || head_slot >= p.HQ + 2u * p.HK) return;

    const usize tok_base = usize(s) * usize(p.in_stride);
    const uint kv_pos = p.offset + s;

    if (head_slot >= p.HQ + p.HK) {
        const uint vh = head_slot - (p.HQ + p.HK);
        const bfloat* v_in = proj_all + tok_base + p.v_off + usize(vh) * usize(p.D);
        bfloat* v_dst = v_cache + (usize(vh) * usize(p.max_ctx) + usize(kv_pos)) * usize(p.D);
        for (uint d = lane; d < p.D; d += 32u) v_dst[d] = v_in[d];
        return;
    }

    const bool is_q = head_slot < p.HQ;
    const uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const bfloat* in_ptr = is_q ? (proj_all + tok_base + usize(h_idx) * usize(2u * p.D))
                                : (proj_all + tok_base + p.k_off + usize(h_idx) * usize(p.D));
    const bfloat* w_ptr = is_q ? q_w : k_w;
    bfloat* out_ptr = is_q
        ? (q_out + (usize(s) * usize(p.HQ) + usize(h_idx)) * usize(p.D))
        : (k_cache + (usize(h_idx) * usize(p.max_ctx) + usize(kv_pos)) * usize(p.D));

    const float pos3[3] = {
        float(pos_ids_3d[s]),
        float(pos_ids_3d[p.S + s]),
        float(pos_ids_3d[2u * p.S + s]),
    };

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        const float v = float(in_ptr[d]);
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(simd_sum(sq) / float(p.D) + p.eps);
    const uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32u) {
        const float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        const float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        const uint ax = mrope_axis_for_pair(j, pm.mrope_h, pm.mrope_w);
        float sv, cv;
        sincosf(pos3[ax] * exp2f(float(j) * p.log_theta_inv), &sv, &cv);
        out_ptr[j] = bfloat(x0 * cv - x1 * sv);
        out_ptr[j + half_rot] = bfloat(x0 * sv + x1 * cv);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32u) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// 7b. QSA Q/K RMSNorm + Decoupled 1D RoPE Offset + Direct KV-Cache Write
extern "C" __global__ void qsa_qk_norm_rope_offset_kv_write_native(
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ q_w,
    const bfloat* __restrict__ k_w,
    bfloat* __restrict__ q_out,
    bfloat* __restrict__ k_cache,
    bfloat* __restrict__ v_cache,
    QsaRopeOffsetParams po) {
    const QsaBaseParams p = po.base;
    const uint lane = threadIdx.x & 31u;
    const uint head_slot = blockIdx.y;
    const uint s = blockIdx.z;
    if (s >= p.S || head_slot >= p.HQ + 2u * p.HK) return;

    const usize tok_base = usize(s) * usize(p.in_stride);
    const uint kv_pos = p.offset + s;
    const float rope_pos = float(po.rope_pos_base + int(s));

    if (head_slot >= p.HQ + p.HK) {
        const uint vh = head_slot - (p.HQ + p.HK);
        const bfloat* v_in = proj_all + tok_base + p.v_off + usize(vh) * usize(p.D);
        bfloat* v_dst = v_cache + (usize(vh) * usize(p.max_ctx) + usize(kv_pos)) * usize(p.D);
        for (uint d = lane; d < p.D; d += 32u) v_dst[d] = v_in[d];
        return;
    }

    const bool is_q = head_slot < p.HQ;
    const uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const bfloat* in_ptr = is_q ? (proj_all + tok_base + usize(h_idx) * usize(2u * p.D))
                                : (proj_all + tok_base + p.k_off + usize(h_idx) * usize(p.D));
    const bfloat* w_ptr = is_q ? q_w : k_w;
    bfloat* out_ptr = is_q
        ? (q_out + (usize(s) * usize(p.HQ) + usize(h_idx)) * usize(p.D))
        : (k_cache + (usize(h_idx) * usize(p.max_ctx) + usize(kv_pos)) * usize(p.D));

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        const float v = float(in_ptr[d]);
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(simd_sum(sq) / float(p.D) + p.eps);
    const uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32u) {
        const float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        const float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        float sv, cv;
        sincosf(rope_pos * exp2f(float(j) * p.log_theta_inv), &sv, &cv);
        out_ptr[j] = bfloat(x0 * cv - x1 * sv);
        out_ptr[j + half_rot] = bfloat(x0 * sv + x1 * cv);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32u) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// 8a. QSA Indexer Block Update with Group-Start 3D Interleaved MRoPE
extern "C" __global__ void qsa_indexer_update_blocks_mrope_native(
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ k_norm_w,
    const int* __restrict__ block_pos0,
    bfloat* __restrict__ pending_k,
    bfloat* __restrict__ block_keys,
    IndexerMropeParams pm) {
    const IndexerBaseParams p = pm.base;
    const uint lane = threadIdx.x & 31u;
    const uint b_rel = blockIdx.y;
    const uint prev_blocks = p.prev_offset / p.r;
    const uint new_blocks = p.n_blocks - prev_blocks;
    const uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    const uint elems = p.head_dim >> 5;

    if (b_rel < new_blocks) {
        const uint block_idx = prev_blocks + b_rel;
        const uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float inv_r = 1.0f / float(p.r);

        for (uint j = 0u; j < p.r; ++j) {
            const uint global_t = first_tok + j;
            const bfloat* src_ptr;
            if (global_t < p.prev_offset) {
                const uint pend_slot = global_t - prev_blocks * p.r;
                src_ptr = pending_k + usize(pend_slot) * usize(p.head_dim);
            } else {
                const uint local_s = global_t - p.prev_offset;
                src_ptr = proj_all + usize(local_s) * usize(p.in_stride) + k_col_off;
            }
            for (uint i = 0u; i < elems && i < 4u; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32u]) * inv_r;
            }
        }

        float sq = 0.0f;
        for (uint i = 0u; i < elems && i < 4u; ++i) sq = fmaf(pooled[i], pooled[i], sq);
        const float inv_rms = rsqrtf(simd_sum(sq) / float(p.head_dim) + p.eps);

        bfloat* dst = block_keys + usize(block_idx) * usize(p.head_dim);
        const float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        const float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32u]);
        const float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64u]);
        const float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96u]);

        const uint ax = mrope_axis_for_pair(lane, pm.mrope_h, pm.mrope_w);
        const float pos = float(block_pos0[b_rel * 3u + ax]);
        float sv, cv;
        sincosf(pos * exp2f(float(lane) * p.log_theta_inv), &sv, &cv);
        dst[lane] = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32u] = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64u] = bfloat(n2);
        dst[lane + 96u] = bfloat(n3);
    }

    if (b_rel == 0u) {
        const uint new_offset = p.prev_offset + p.S;
        const uint tail_start = p.n_blocks * p.r;
        const uint tail_len = new_offset - tail_start;
        for (uint j = 0u; j < tail_len; ++j) {
            const uint global_t = tail_start + j;
            if (global_t >= p.prev_offset) {
                const uint local_s = global_t - p.prev_offset;
                const bfloat* src_ptr = proj_all + usize(local_s) * usize(p.in_stride) + k_col_off;
                bfloat* dst_p = pending_k + usize(j) * usize(p.head_dim);
                for (uint i = 0u; i < elems && i < 4u; ++i) {
                    dst_p[lane + i * 32u] = src_ptr[lane + i * 32u];
                }
            }
        }
    }
}

// 8b. QSA Indexer Query Prep with 3D Interleaved MRoPE
extern "C" __global__ void qsa_indexer_prep_q_mrope_native(
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ q_norm_w,
    const int* __restrict__ pos_ids_3d,
    bfloat* __restrict__ q_idx_out,
    IndexerMropeParams pm) {
    const IndexerBaseParams p = pm.base;
    const uint lane = threadIdx.x & 31u;
    const uint h = blockIdx.y * blockDim.y + threadIdx.y;
    const uint s = blockIdx.z;
    if (h >= p.n_heads || s >= p.S) return;

    const bfloat* qh =
        proj_all + usize(s) * usize(p.in_stride) + p.idx_off + usize(h) * usize(p.head_dim);
    const float x0 = float(qh[lane]);
    const float x1 = float(qh[lane + 32u]);
    const float x2 = float(qh[lane + 64u]);
    const float x3 = float(qh[lane + 96u]);
    const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
    const float inv_rms = rsqrtf(simd_sum(sq) / float(p.head_dim) + p.eps);

    const float n0 = x0 * inv_rms * float(q_norm_w[lane]) * p.scale;
    const float n1 = x1 * inv_rms * float(q_norm_w[lane + 32u]) * p.scale;
    const float n2 = x2 * inv_rms * float(q_norm_w[lane + 64u]) * p.scale;
    const float n3 = x3 * inv_rms * float(q_norm_w[lane + 96u]) * p.scale;

    const uint ax = mrope_axis_for_pair(lane, pm.mrope_h, pm.mrope_w);
    const float pos = float(pos_ids_3d[ax * p.S + s]);
    float sv, cv;
    sincosf(pos * exp2f(float(lane) * p.log_theta_inv), &sv, &cv);

    bfloat* dst = q_idx_out + (usize(s) * usize(p.n_heads) + usize(h)) * usize(p.head_dim);
    dst[lane] = bfloat(n0 * cv - n1 * sv);
    dst[lane + 32u] = bfloat(n0 * sv + n1 * cv);
    dst[lane + 64u] = bfloat(n2);
    dst[lane + 96u] = bfloat(n3);
}

// 8c. QSA Indexer Block Update with Decoupled Logical Offset + Straddling 3D Anchor
extern "C" __global__ void qsa_indexer_update_blocks_rope_offset_native(
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ k_norm_w,
    bfloat* __restrict__ pending_k,
    bfloat* __restrict__ block_keys,
    IndexerRopeOffsetParams po) {
    const IndexerBaseParams p = po.base;
    const uint lane = threadIdx.x & 31u;
    const uint b_rel = blockIdx.y;
    const uint prev_blocks = p.prev_offset / p.r;
    const uint new_blocks = p.n_blocks - prev_blocks;
    const uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    const uint elems = p.head_dim >> 5;

    if (b_rel < new_blocks) {
        const uint block_idx = prev_blocks + b_rel;
        const uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float inv_r = 1.0f / float(p.r);

        for (uint j = 0u; j < p.r; ++j) {
            const uint global_t = first_tok + j;
            const bfloat* src_ptr;
            if (global_t < p.prev_offset) {
                const uint pend_slot = global_t - prev_blocks * p.r;
                src_ptr = pending_k + usize(pend_slot) * usize(p.head_dim);
            } else {
                const uint local_s = global_t - p.prev_offset;
                src_ptr = proj_all + usize(local_s) * usize(p.in_stride) + k_col_off;
            }
            for (uint i = 0u; i < elems && i < 4u; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32u]) * inv_r;
            }
        }

        float sq = 0.0f;
        for (uint i = 0u; i < elems && i < 4u; ++i) sq = fmaf(pooled[i], pooled[i], sq);
        const float inv_rms = rsqrtf(simd_sum(sq) / float(p.head_dim) + p.eps);

        bfloat* dst = block_keys + usize(block_idx) * usize(p.head_dim);
        const float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        const float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32u]);
        const float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64u]);
        const float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96u]);

        float pos;
        if (block_idx == po.straddle_block) {
            const uint ax = mrope_axis_for_pair(lane, po.mrope_h, po.mrope_w);
            const int p3 = (ax == 0u) ? po.straddle_pos_t
                         : ((ax == 1u) ? po.straddle_pos_h : po.straddle_pos_w);
            pos = float(p3);
        } else {
            pos = float(int(first_tok) + po.rope_delta);
        }
        float sv, cv;
        sincosf(pos * exp2f(float(lane) * p.log_theta_inv), &sv, &cv);
        dst[lane] = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32u] = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64u] = bfloat(n2);
        dst[lane + 96u] = bfloat(n3);
    }

    if (b_rel == 0u) {
        const uint new_offset = p.prev_offset + p.S;
        const uint tail_start = p.n_blocks * p.r;
        const uint tail_len = new_offset - tail_start;
        for (uint j = 0u; j < tail_len; ++j) {
            const uint global_t = tail_start + j;
            if (global_t >= p.prev_offset) {
                const uint local_s = global_t - p.prev_offset;
                const bfloat* src_ptr = proj_all + usize(local_s) * usize(p.in_stride) + k_col_off;
                bfloat* dst_p = pending_k + usize(j) * usize(p.head_dim);
                for (uint i = 0u; i < elems && i < 4u; ++i) {
                    dst_p[lane + i * 32u] = src_ptr[lane + i * 32u];
                }
            }
        }
    }
}

// 8d. QSA Indexer Query Prep with Decoupled 1D Logical Position
extern "C" __global__ void qsa_indexer_prep_q_rope_offset_native(
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ q_norm_w,
    bfloat* __restrict__ q_idx_out,
    IndexerRopeOffsetParams po) {
    const IndexerBaseParams p = po.base;
    const uint lane = threadIdx.x & 31u;
    const uint h = blockIdx.y * blockDim.y + threadIdx.y;
    const uint s = blockIdx.z;
    if (h >= p.n_heads || s >= p.S) return;

    const bfloat* qh =
        proj_all + usize(s) * usize(p.in_stride) + p.idx_off + usize(h) * usize(p.head_dim);
    const float x0 = float(qh[lane]);
    const float x1 = float(qh[lane + 32u]);
    const float x2 = float(qh[lane + 64u]);
    const float x3 = float(qh[lane + 96u]);
    const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
    const float inv_rms = rsqrtf(simd_sum(sq) / float(p.head_dim) + p.eps);

    const float n0 = x0 * inv_rms * float(q_norm_w[lane]) * p.scale;
    const float n1 = x1 * inv_rms * float(q_norm_w[lane + 32u]) * p.scale;
    const float n2 = x2 * inv_rms * float(q_norm_w[lane + 64u]) * p.scale;
    const float n3 = x3 * inv_rms * float(q_norm_w[lane + 96u]) * p.scale;

    const float pos = float(int(p.prev_offset + s) + po.rope_delta);
    float sv, cv;
    sincosf(pos * exp2f(float(lane) * p.log_theta_inv), &sv, &cv);

    bfloat* dst = q_idx_out + (usize(s) * usize(p.n_heads) + usize(h)) * usize(p.head_dim);
    dst[lane] = bfloat(n0 * cv - n1 * sv);
    dst[lane + 32u] = bfloat(n0 * sv + n1 * cv);
    dst[lane + 64u] = bfloat(n2);
    dst[lane + 96u] = bfloat(n3);
}
