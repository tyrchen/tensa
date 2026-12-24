// Native CUDA Compute Kernels for DFlash2 Parallel Block Speculative Drafting
// (`clade:RES-236`, `clade:DES-474` Phases 1 & 5).
//
// Line-by-line port of `shaders/dflash2_ops.metal` onto the shared `common.cuh` ABI:
// - Full zero-conversion BF16 I/O pipeline (7 kernels: `dflash_capture_slice_bf16`,
//   `dflash_rms_norm_bf16`, `dflash_conv_prepare_bf16`, `dflash_conv_res_norm_bf16`,
//   `dflash_ctx_kv_write_bf16`, `dflash_attn_gqa_bf16`, `dflash_swiglu_elem_bf16`)
// - Vectorized multi-row BF16 GEMM (`dflash_bf16_gemm`)
// - Exact warp-register Top-K (`K <= 16`, lowest-ID tie-break) over full or prefix+tail vocab
//   (`dflash_topk_tiles_bf16`, `dflash_topk_merge`)
// - Legacy FP32/mixed compatibility kernels (`dflash_capture_slice_f32`, `dflash_f32_to_bf16`,
//   `dflash_bf16_to_f32`, `dflash_rms_norm`, `dflash_conv_prepare`, `dflash_conv_res_norm`,
//   `dflash_ctx_kv_write`, `dflash_attn_gqa`, `dflash_swiglu_elem`)

#include "common.cuh"

namespace dflash2_detail {

struct DFlashCaptureParams {
    uint s;
    uint d;
    uint num_captures;
    uint cap_idx;
};

struct DFlashGemmParams {
    uint m;
    uint n;
    uint k;
    uint x_is_bf16;
    uint out_is_bf16;
    uint pad0;
};

struct DFlashNormParams {
    uint m;
    uint dim;
    uint out_bf16;
    float eps;
};

struct DFlashConvParams {
    uint hidden;
    uint length;
    uint ks;
    uint group_size;
    uint set;
    uint skip_first;
    uint write_bf16;
    float eps;
};

struct DFlashRopeParams {
    uint count;
    uint nq;
    uint nk;
    uint hd;
    uint ring_cap;
    uint pos_base;
    float eps;
    float theta;
};

struct DFlashAttnParams {
    uint block_len;
    uint nq;
    uint nk;
    uint hd;
    uint ring_cap;
    uint window;
    uint total_ctx;
    uint causal;
    uint out_bf16;
    float eps;
    float theta;
    uint pad0;
};

struct DFlashTopKEntry {
    float val;
    uint id;
};

struct DFlashTopKParams {
    uint vocab;
    uint tiles;
    uint k;
    uint prefix;
    uint tail_start;
    uint pad0;
};

__device__ __forceinline__ float4 load_bf16x4_f32(const ushort* p) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    return make_float4(
        q4_bf16_to_f32(static_cast<ushort>(u.x & 0xffffu)),
        q4_bf16_to_f32(static_cast<ushort>(u.x >> 16)),
        q4_bf16_to_f32(static_cast<ushort>(u.y & 0xffffu)),
        q4_bf16_to_f32(static_cast<ushort>(u.y >> 16))
    );
}

__device__ __forceinline__ float dot4(const float4 a, const float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float4 fma4(const float4 a, const float s, const float4 b) {
    return make_float4(
        fmaf(a.x, s, b.x),
        fmaf(a.y, s, b.y),
        fmaf(a.z, s, b.z),
        fmaf(a.w, s, b.w)
    );
}

__device__ __forceinline__ float4 fma4_scale(const float s, const float4 a, const float4 b) {
    return make_float4(
        fmaf(s, a.x, b.x),
        fmaf(s, a.y, b.y),
        fmaf(s, a.z, b.z),
        fmaf(s, a.w, b.w)
    );
}

__device__ __forceinline__ void rms_rope_smem_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const ushort* __restrict__ w,
    uint hd,
    uint pos,
    float eps,
    float theta,
    float extra_scale,
    uint lane
) {
    float ss = 0.0f;
    for (uint i = lane; i < hd; i += 32u) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(simd_sum(ss) / static_cast<float>(hd) + eps) * extra_scale;
    const uint half_d = hd >> 1;
    const float neg_log2_step = -log2f(theta) / static_cast<float>(half_d);
    for (uint i = lane; i < half_d; i += 32u) {
        const float a = src[i] * inv * q4_bf16_to_f32(w[i]);
        const float b = src[i + half_d] * inv * q4_bf16_to_f32(w[i + half_d]);
        const float angle = static_cast<float>(pos) * exp2f(static_cast<float>(i) * neg_log2_step);
        float sn, cs;
        __sincosf(angle, &sn, &cs);
        dst[i] = a * cs - b * sn;
        dst[i + half_d] = a * sn + b * cs;
    }
}

__device__ __forceinline__ void rms_rope_smem_bf16(
    const ushort* __restrict__ src,
    float* __restrict__ dst,
    const ushort* __restrict__ w,
    uint hd,
    uint pos,
    float eps,
    float theta,
    float extra_scale,
    uint lane
) {
    float ss = 0.0f;
    for (uint i = lane; i < hd; i += 32u) {
        const float v = q4_bf16_to_f32(src[i]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(simd_sum(ss) / static_cast<float>(hd) + eps) * extra_scale;
    const uint half_d = hd >> 1;
    const float neg_log2_step = -log2f(theta) / static_cast<float>(half_d);
    for (uint i = lane; i < half_d; i += 32u) {
        const float a = q4_bf16_to_f32(src[i]) * inv * q4_bf16_to_f32(w[i]);
        const float b = q4_bf16_to_f32(src[i + half_d]) * inv * q4_bf16_to_f32(w[i + half_d]);
        const float angle = static_cast<float>(pos) * exp2f(static_cast<float>(i) * neg_log2_step);
        float sn, cs;
        __sincosf(angle, &sn, &cs);
        dst[i] = a * cs - b * sn;
        dst[i + half_d] = a * sn + b * cs;
    }
}

__device__ __forceinline__ void simd_topk_insert(
    float& my_val,
    uint& my_id,
    uint k,
    uint lane,
    float val,
    uint id
) {
    const bool gt = (lane < k) && (val > my_val || (val == my_val && id < my_id));
    const uint pos = simd_min(gt ? lane : k);
    if (pos >= k) {
        return;
    }
    const float prev_v = simd_shuffle_up(my_val, 1u);
    const uint prev_i = simd_shuffle_up(my_id, 1u);
    if (lane == pos) {
        my_val = val;
        my_id = id;
    } else if (lane > pos && lane < k) {
        my_val = prev_v;
        my_id = prev_i;
    }
}

}  // namespace dflash2_detail

// 1. Target feature capture (BF16 -> F32).
Q4_KERNEL dflash_capture_slice_f32(
    Q4_GRID_PARAM,
    const ushort* __restrict__ src,
    float* __restrict__ dst,
    const dflash2_detail::DFlashCaptureParams p
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.d || gid.y >= p.s) return;
    const unsigned long long dst_off =
        (static_cast<unsigned long long>(gid.y) * p.num_captures + p.cap_idx) * p.d + gid.x;
    dst[dst_off] = q4_bf16_to_f32(src[static_cast<unsigned long long>(gid.y) * p.d + gid.x]);
}

Q4_KERNEL dflash_f32_to_bf16(
    Q4_GRID_PARAM,
    const float* __restrict__ src,
    ushort* __restrict__ dst,
    const uint count
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = q4_f32_to_bf16(src[gid]);
}

Q4_KERNEL dflash_bf16_to_f32(
    Q4_GRID_PARAM,
    const ushort* __restrict__ src,
    float* __restrict__ dst,
    const uint count
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = q4_bf16_to_f32(src[gid]);
}

// 2. Standard RMSNorm (F32 in -> F32 + optional BF16 out).
Q4_KERNEL dflash_rms_norm(
    Q4_GRID_PARAM,
    const float* __restrict__ x,
    const ushort* __restrict__ w,
    float* __restrict__ y_f32,
    ushort* __restrict__ y_bf16,
    const dflash2_detail::DFlashNormParams p
) {
    (void)q4_threads_per_grid;
    const uint row = threadgroup_position_in_grid().x;
    if (row >= p.m) return;
    const uint tid = thread_index_in_threadgroup();
    const uint size = threads_per_threadgroup().x;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();

    __shared__ float partials[16];
    const float* xr = x + static_cast<unsigned long long>(row) * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += size) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier_all();
    const uint nsg = size >> 5;
    if (sg == 0u) {
        const float total = simd_sum(lane < nsg ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrtf(total / static_cast<float>(p.dim) + p.eps);
    }
    threadgroup_barrier_all();
    const float inv = partials[0];
    float* yr = y_f32 + static_cast<unsigned long long>(row) * p.dim;
    ushort* yb = y_bf16 + static_cast<unsigned long long>(row) * p.dim;
    for (uint i = tid; i < p.dim; i += size) {
        const float res = xr[i] * inv * q4_bf16_to_f32(w[i]);
        yr[i] = res;
        if (p.out_bf16 != 0u) {
            yb[i] = q4_f32_to_bf16(res);
        }
    }
}

// 3. Exact DFlash2 grouped dynamic convolution prepare stage (F32).
Q4_KERNEL dflash_conv_prepare(
    Q4_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const ushort* __restrict__ base_k,
    float* __restrict__ dst_f32,
    ushort* __restrict__ dst_bf16,
    const dflash2_detail::DFlashConvParams p
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint e = thread_position_in_grid().x;
    const uint total = p.length * p.hidden;
    if (e >= total) return;
    const uint c = e % p.hidden;
    const uint t = e / p.hidden;
    const uint groups = p.hidden / p.group_size;
    const uint g = c / p.group_size;
    float acc = 0.0f;
    for (uint o = 0u; o < p.ks; ++o) {
        if (t >= o) {
            const float xv = x[e - o * p.hidden];
            const float b = q4_bf16_to_f32(base_k[(p.set * p.ks + o) * p.hidden + c]);
            const float d = dyn[((t * 2u + p.set) * p.ks + o) * groups + g];
            acc = fmaf(b + d, xv, acc);
        }
    }
    dst_f32[e] = acc;
    if (p.write_bf16 != 0u) {
        dst_bf16[e] = q4_f32_to_bf16(acc);
    }
}

// 4. Fused conv.finish + residual add + RMSNorm (F32).
Q4_KERNEL dflash_conv_res_norm(
    Q4_GRID_PARAM,
    const float* __restrict__ branch,
    const float* __restrict__ dyn,
    const ushort* __restrict__ base_k,
    float* __restrict__ h,
    const ushort* __restrict__ norm_w,
    float* __restrict__ norm_f32,
    ushort* __restrict__ norm_bf16,
    const dflash2_detail::DFlashConvParams p
) {
    (void)q4_threads_per_grid;
    const uint t = threadgroup_position_in_grid().x;
    if (t >= p.length) return;
    const uint tid = thread_index_in_threadgroup();
    const uint size = threads_per_threadgroup().x;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();

    __shared__ float partials[16];
    const uint groups = p.hidden / p.group_size;
    const unsigned long long row_off = static_cast<unsigned long long>(t) * p.hidden;
    const bool write_norm = (p.skip_first == 0u) || (t > 0u);

    float ss = 0.0f;
    for (uint c = tid; c < p.hidden; c += size) {
        const uint g = c / p.group_size;
        float acc = 0.0f;
        for (uint o = 0u; o < p.ks; ++o) {
            if (t >= o) {
                const float xv = branch[row_off - static_cast<unsigned long long>(o) * p.hidden + c];
                const float b = q4_bf16_to_f32(base_k[(p.set * p.ks + o) * p.hidden + c]);
                const float d = dyn[((t * 2u + p.set) * p.ks + o) * groups + g];
                acc = fmaf(b + d, xv, acc);
            }
        }
        const float val = h[row_off + c] + acc;
        h[row_off + c] = val;
        if (write_norm) ss = fmaf(val, val, ss);
    }
    if (!write_norm) return;
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier_all();
    const uint nsg = size >> 5;
    if (sg == 0u) {
        const float total = simd_sum(lane < nsg ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrtf(total / static_cast<float>(p.hidden) + p.eps);
    }
    threadgroup_barrier_all();
    const float inv = partials[0];
    const unsigned long long dst_row =
        static_cast<unsigned long long>(p.skip_first != 0u ? (t - 1u) : t) * p.hidden;
    float* yr = norm_f32 + dst_row;
    ushort* yb = norm_bf16 + dst_row;
    for (uint c = tid; c < p.hidden; c += size) {
        const float res = h[row_off + c] * inv * q4_bf16_to_f32(norm_w[c]);
        yr[c] = res;
        if (p.write_bf16 != 0u) {
            yb[c] = q4_f32_to_bf16(res);
        }
    }
}

// 5. Context KV write (F32).
Q4_KERNEL dflash_ctx_kv_write(
    Q4_GRID_PARAM,
    const float* __restrict__ ck,
    const float* __restrict__ cv,
    const ushort* __restrict__ k_norm,
    float* __restrict__ kv_cache,
    const dflash2_detail::DFlashRopeParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.nk || t >= p.count) return;
    const uint lane = thread_index_in_simdgroup();
    const uint kv_dim = p.nk * p.hd;
    const uint abs_pos = p.pos_base + t;
    const uint slot = abs_pos % p.ring_cap;

    const float* k_src = ck + static_cast<unsigned long long>(t) * kv_dim + h * p.hd;
    const float* v_src = cv + static_cast<unsigned long long>(t) * kv_dim + h * p.hd;
    float* k_dst = kv_cache + static_cast<unsigned long long>(slot) * kv_dim + h * p.hd;
    float* v_dst = kv_cache + static_cast<unsigned long long>(p.ring_cap + slot) * kv_dim + h * p.hd;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        const float v = k_src[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(simd_sum(ss) / static_cast<float>(p.hd) + p.eps);
    const uint half_d = p.hd >> 1;
    const float neg_log2_step = -log2f(p.theta) / static_cast<float>(half_d);
    for (uint i = lane; i < half_d; i += 32u) {
        const float a = k_src[i] * inv * q4_bf16_to_f32(k_norm[i]);
        const float b = k_src[i + half_d] * inv * q4_bf16_to_f32(k_norm[i + half_d]);
        const float angle = static_cast<float>(abs_pos) * exp2f(static_cast<float>(i) * neg_log2_step);
        float sn, cs;
        __sincosf(angle, &sn, &cs);
        k_dst[i] = a * cs - b * sn;
        k_dst[i + half_d] = a * sn + b * cs;
    }
    for (uint i = lane; i < p.hd; i += 32u) {
        v_dst[i] = v_src[i];
    }
}

// 6. Fused Q/K RMSNorm + NeoX RoPE + striped GQA (F32).
Q4_KERNEL dflash_attn_gqa(
    Q4_GRID_PARAM,
    const float* __restrict__ q,
    const float* __restrict__ kv_cache,
    const float* __restrict__ pk,
    const float* __restrict__ pv,
    float* __restrict__ out_f32,
    ushort* __restrict__ out_bf16,
    const ushort* __restrict__ q_norm,
    const ushort* __restrict__ k_norm,
    const dflash2_detail::DFlashAttnParams p
) {
    (void)q4_threads_per_grid;
    constexpr uint STRIPES = 4u;
    __shared__ float tg_acc[STRIPES * 128];
    __shared__ float tg_pk[8 * 128];
    __shared__ float tg_q[128];
    __shared__ float tg_best[STRIPES];
    __shared__ float tg_sum[STRIPES];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= p.nq || b >= p.block_len) return;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint kv_h = h / (p.nq / p.nk);
    const uint kv_dim = p.nk * p.hd;
    const uint q_pos = p.total_ctx + b;
    const uint min_pos = (q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    const uint ctx_lo = min(min_pos, p.total_ctx);
    const uint ctx_count = p.total_ctx - ctx_lo;
    const uint blk_count = (p.causal != 0u) ? (b + 1u) : p.block_len;
    const uint total_keys = ctx_count + blk_count;
    const float scale = rsqrtf(static_cast<float>(p.hd));

    if (sg == 0u) {
        const float* qp = q + static_cast<unsigned long long>(b) * p.nq * p.hd + h * p.hd;
        dflash2_detail::rms_rope_smem_f32(qp, tg_q, q_norm, p.hd, q_pos, p.eps, p.theta, scale, lane);
    }
    for (uint bi = sg; bi < blk_count; bi += STRIPES) {
        const float* kp = pk + static_cast<unsigned long long>(bi) * kv_dim + kv_h * p.hd;
        dflash2_detail::rms_rope_smem_f32(
            kp, tg_pk + bi * 128u, k_norm, p.hd, p.total_ctx + bi, p.eps, p.theta, 1.0f, lane
        );
    }
    threadgroup_barrier_all();

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint j = 0u; j < 4u; ++j) {
        const uint d = lane + j * 32u;
        if (d < p.hd) qv[j] = tg_q[d];
    }

    float best = -INFINITY;
    float sum = 0.0f;
    for (uint idx = sg; idx < total_keys; idx += STRIPES) {
        float part = 0.0f;
        const float* vp;
        if (idx < ctx_count) {
            const uint slot = (ctx_lo + idx) % p.ring_cap;
            const float* kp = kv_cache + static_cast<unsigned long long>(slot) * kv_dim + kv_h * p.hd;
            vp = kv_cache + static_cast<unsigned long long>(p.ring_cap + slot) * kv_dim + kv_h * p.hd;
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = lane + j * 32u;
                if (d < p.hd) part = fmaf(qv[j], kp[d], part);
            }
        } else {
            const uint bi = idx - ctx_count;
            const float* kp = tg_pk + bi * 128u;
            vp = pv + static_cast<unsigned long long>(bi) * kv_dim + kv_h * p.hd;
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = lane + j * 32u;
                if (d < p.hd) part = fmaf(qv[j], kp[d], part);
            }
        }
        const float score = simd_sum(part);
        if (score > best) {
            const float keep = (best == -INFINITY) ? 0.0f : expf(best - score);
            sum = fmaf(sum, keep, 1.0f);
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = lane + j * 32u;
                if (d < p.hd) acc[j] = fmaf(acc[j], keep, vp[d]);
            }
            best = score;
        } else {
            const float prob = expf(score - best);
            sum += prob;
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = lane + j * 32u;
                if (d < p.hd) acc[j] = fmaf(prob, vp[d], acc[j]);
            }
        }
    }

    for (uint j = 0u; j < 4u; ++j) {
        const uint d = lane + j * 32u;
        if (d < p.hd) tg_acc[sg * 128u + d] = acc[j];
    }
    if (lane == 0u) {
        tg_best[sg] = best;
        tg_sum[sg] = sum;
    }
    threadgroup_barrier_all();

    const uint tid = sg * 32u + lane;
    if (tid < p.hd) {
        float top = -INFINITY;
        for (uint g = 0u; g < STRIPES; ++g) top = fmaxf(top, tg_best[g]);
        float total = 0.0f, value = 0.0f;
        if (top > -INFINITY) {
            for (uint g = 0u; g < STRIPES; ++g) {
                if (tg_best[g] > -INFINITY) {
                    const float w = expf(tg_best[g] - top);
                    total += tg_sum[g] * w;
                    value += tg_acc[g * 128u + tid] * w;
                }
            }
        }
        const float res = total > 0.0f ? (value / total) : 0.0f;
        const unsigned long long oidx =
            static_cast<unsigned long long>(b) * p.nq * p.hd + h * p.hd + tid;
        out_f32[oidx] = res;
        if (p.out_bf16 != 0u) {
            out_bf16[oidx] = q4_f32_to_bf16(res);
        }
    }
}

// 7. Multi-row BF16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T`, `M <= 8`).
Q4_KERNEL dflash_bf16_gemm(
    Q4_GRID_PARAM,
    const uchar* __restrict__ x_raw,
    const ushort* __restrict__ w,
    float* __restrict__ y_f32,
    ushort* __restrict__ y_bf16,
    const dflash2_detail::DFlashGemmParams p
) {
    (void)q4_threads_per_grid;
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint row0 = (tgid * 4u + sg) * 2u;
    if (row0 >= p.n) return;
    const uint m_lim = min(p.m, 8u);
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, p.n - 1u);
    const bool has_r1 = (row0 + 1u) < p.n;
    const ushort* w0 = w + static_cast<unsigned long long>(r0) * p.k;
    const ushort* w1 = w + static_cast<unsigned long long>(r1) * p.k;

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if ((p.k & 3u) == 0u) {
        const uint groups = p.k >> 2;
        for (uint g = lane; g < groups; g += 32u) {
            const float4 a0 = dflash2_detail::load_bf16x4_f32(w0 + (g << 2));
            const float4 a1 = has_r1
                ? dflash2_detail::load_bf16x4_f32(w1 + (g << 2))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint m = 0u; m < m_lim; ++m) {
                const float4 xv = (p.x_is_bf16 != 0u)
                    ? dflash2_detail::load_bf16x4_f32(
                          reinterpret_cast<const ushort*>(x_raw)
                          + static_cast<unsigned long long>(m) * p.k + (g << 2))
                    : __ldg(reinterpret_cast<const float4*>(
                          reinterpret_cast<const float*>(x_raw)
                          + static_cast<unsigned long long>(m) * p.k) + g);
                acc0[m] += dflash2_detail::dot4(a0, xv);
                if (has_r1) acc1[m] += dflash2_detail::dot4(a1, xv);
            }
        }
    } else {
        for (uint c = lane; c < p.k; c += 32u) {
            const float a0 = q4_bf16_to_f32(w0[c]);
            const float a1 = has_r1 ? q4_bf16_to_f32(w1[c]) : 0.0f;
            for (uint m = 0u; m < m_lim; ++m) {
                const float xv = (p.x_is_bf16 != 0u)
                    ? q4_bf16_to_f32(reinterpret_cast<const ushort*>(x_raw)
                          [static_cast<unsigned long long>(m) * p.k + c])
                    : reinterpret_cast<const float*>(x_raw)
                          [static_cast<unsigned long long>(m) * p.k + c];
                acc0[m] = fmaf(a0, xv, acc0[m]);
                if (has_r1) acc1[m] = fmaf(a1, xv, acc1[m]);
            }
        }
    }

    for (uint m = 0u; m < m_lim; ++m) {
        const float s0 = simd_sum(acc0[m]);
        const float s1 = has_r1 ? simd_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            const unsigned long long base = static_cast<unsigned long long>(m) * p.n;
            if (p.out_is_bf16 != 2u) y_f32[base + r0] = s0;
            if (p.out_is_bf16 != 0u) y_bf16[base + r0] = q4_f32_to_bf16(s0);
            if (has_r1) {
                if (p.out_is_bf16 != 2u) y_f32[base + r1] = s1;
                if (p.out_is_bf16 != 0u) y_bf16[base + r1] = q4_f32_to_bf16(s1);
            }
        }
    }
}

// 8. Elementwise SwiGLU (F32 -> F32 + BF16).
Q4_KERNEL dflash_swiglu_elem(
    Q4_GRID_PARAM,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out_f32,
    ushort* __restrict__ out_bf16,
    const uint count
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float y = q4_silu(gate[gid]) * up[gid];
    out_f32[gid] = y;
    out_bf16[gid] = q4_f32_to_bf16(y);
}

// 9. Exact warp-register Top-K tiles & merge (`K <= 16`, lowest ID wins ties).
Q4_KERNEL dflash_topk_tiles_bf16(
    Q4_GRID_PARAM,
    const ushort* __restrict__ logits,
    dflash2_detail::DFlashTopKEntry* __restrict__ out,
    const dflash2_detail::DFlashTopKParams p,
    const ushort* __restrict__ tail_logits
) {
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint tile = tgid.x * 4u + sg;
    if (tile >= p.tiles) return;
    const uint row = tgid.y;
    const ushort* src;
    uint start, end, id_base;
    if (p.prefix > 0u) {
        const uint prefix_tiles = p.tiles - 1u;
        if (tile < prefix_tiles) {
            const uint per = (p.prefix + prefix_tiles - 1u) / prefix_tiles;
            start = tile * per;
            end = min(start + per, p.prefix);
            src = logits + static_cast<unsigned long long>(row) * p.prefix;
            id_base = 0u;
        } else {
            const uint tail_len = p.vocab - p.tail_start;
            start = 0u;
            end = tail_len;
            src = tail_logits + static_cast<unsigned long long>(row) * tail_len;
            id_base = p.tail_start;
        }
    } else {
        const uint per = (p.vocab + p.tiles - 1u) / p.tiles;
        start = tile * per;
        end = min(start + per, p.vocab);
        src = logits + static_cast<unsigned long long>(row) * p.vocab;
        id_base = 0u;
    }

    float my_val = -INFINITY;
    uint my_id = p.vocab;
    float thresh = -INFINITY;
    uint thresh_id = p.vocab;
    const uint last_lane = p.k - 1u;

    for (uint base = start; base < end; base += 32u) {
        const uint local_id = base + lane;
        const uint id = id_base + local_id;
        const float v = local_id < end ? q4_bf16_to_f32(__ldg(src + local_id)) : -INFINITY;
        const bool ok = local_id < end && isfinite(v);
        bool cand = ok && (v > thresh || (v == thresh && id < thresh_id));
        while (simd_any(cand)) {
            const float peak = simd_max(cand ? v : -INFINITY);
            const uint win = simd_min((cand && v == peak) ? lane : 32u);
            dflash2_detail::simd_topk_insert(my_val, my_id, p.k, lane, peak, id_base + base + win);
            thresh = simd_shuffle(my_val, last_lane);
            thresh_id = simd_shuffle(my_id, last_lane);
            if (lane == win) {
                cand = false;
            } else {
                cand = cand && (v > thresh || (v == thresh && id < thresh_id));
            }
        }
    }
    if (lane < p.k) {
        out[(static_cast<unsigned long long>(row) * p.tiles + tile) * p.k + lane] =
            dflash2_detail::DFlashTopKEntry{my_val, my_id};
    }
}

Q4_KERNEL dflash_topk_merge(
    Q4_GRID_PARAM,
    const dflash2_detail::DFlashTopKEntry* __restrict__ tiles,
    dflash2_detail::DFlashTopKEntry* __restrict__ out,
    const dflash2_detail::DFlashTopKParams p
) {
    (void)q4_threads_per_grid;
    __shared__ dflash2_detail::DFlashTopKEntry partials[64];
    const uint row = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint total = p.tiles * p.k;
    const dflash2_detail::DFlashTopKEntry* src =
        tiles + static_cast<unsigned long long>(row) * total;

    float my_val = -INFINITY;
    uint my_id = p.vocab;
    float thresh = -INFINITY;
    uint thresh_id = p.vocab;
    const uint last_lane = p.k - 1u;

    for (uint base = sg * 32u; base < total; base += 128u) {
        const uint idx = base + lane;
        const dflash2_detail::DFlashTopKEntry e =
            idx < total ? src[idx] : dflash2_detail::DFlashTopKEntry{-INFINITY, p.vocab};
        const bool ok = idx < total && e.id < p.vocab;
        bool cand = ok && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
        while (simd_any(cand)) {
            const float peak = simd_max(cand ? e.val : -INFINITY);
            const uint win_id = simd_min((cand && e.val == peak) ? e.id : p.vocab);
            const uint win_lane = simd_min((cand && e.val == peak && e.id == win_id) ? lane : 32u);
            dflash2_detail::simd_topk_insert(my_val, my_id, p.k, lane, peak, win_id);
            thresh = simd_shuffle(my_val, last_lane);
            thresh_id = simd_shuffle(my_id, last_lane);
            if (lane == win_lane) {
                cand = false;
            } else {
                cand = cand && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
            }
        }
    }
    if (lane < p.k) {
        partials[sg * 16u + lane] = dflash2_detail::DFlashTopKEntry{my_val, my_id};
    }
    threadgroup_barrier_all();

    if (sg == 0u) {
        my_val = -INFINITY;
        my_id = p.vocab;
        thresh = -INFINITY;
        thresh_id = p.vocab;
        for (uint g = 0u; g < 4u; ++g) {
            const bool ok = lane < p.k && partials[g * 16u + lane].id < p.vocab;
            const dflash2_detail::DFlashTopKEntry e = ok
                ? partials[g * 16u + lane]
                : dflash2_detail::DFlashTopKEntry{-INFINITY, p.vocab};
            bool cand = ok && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
            while (simd_any(cand)) {
                const float peak = simd_max(cand ? e.val : -INFINITY);
                const uint win_id = simd_min((cand && e.val == peak) ? e.id : p.vocab);
                const uint win_lane =
                    simd_min((cand && e.val == peak && e.id == win_id) ? lane : 32u);
                dflash2_detail::simd_topk_insert(my_val, my_id, p.k, lane, peak, win_id);
                thresh = simd_shuffle(my_val, last_lane);
                thresh_id = simd_shuffle(my_id, last_lane);
                if (lane == win_lane) {
                    cand = false;
                } else {
                    cand = cand && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
                }
            }
        }
        if (lane < p.k) {
            out[static_cast<unsigned long long>(row) * p.k + lane] =
                dflash2_detail::DFlashTopKEntry{my_val, my_id};
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Zero-Conversion Native BF16 I/O DFlash2 Pipeline (`clade:DES-474` Phase 1)
// ---------------------------------------------------------------------------

// 10a. Target feature capture (BF16 -> BF16).
Q4_KERNEL dflash_capture_slice_bf16(
    Q4_GRID_PARAM,
    const ushort* __restrict__ src,
    ushort* __restrict__ dst,
    const dflash2_detail::DFlashCaptureParams p
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.d || gid.y >= p.s) return;
    const unsigned long long dst_off =
        (static_cast<unsigned long long>(gid.y) * p.num_captures + p.cap_idx) * p.d + gid.x;
    dst[dst_off] = src[static_cast<unsigned long long>(gid.y) * p.d + gid.x];
}

// 10b. Standard RMSNorm (BF16 in -> BF16 out, FP32 accumulation).
Q4_KERNEL dflash_rms_norm_bf16(
    Q4_GRID_PARAM,
    const ushort* __restrict__ x,
    const ushort* __restrict__ w,
    ushort* __restrict__ y,
    const dflash2_detail::DFlashNormParams p
) {
    (void)q4_threads_per_grid;
    const uint row = threadgroup_position_in_grid().x;
    if (row >= p.m) return;
    const uint tid = thread_index_in_threadgroup();
    const uint size = threads_per_threadgroup().x;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();

    __shared__ float partials[16];
    const ushort* xr = x + static_cast<unsigned long long>(row) * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += size) {
        const float v = q4_bf16_to_f32(xr[i]);
        ss = fmaf(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier_all();
    const uint nsg = size >> 5;
    if (sg == 0u) {
        const float total = simd_sum(lane < nsg ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrtf(total / static_cast<float>(p.dim) + p.eps);
    }
    threadgroup_barrier_all();
    const float inv = partials[0];
    ushort* yb = y + static_cast<unsigned long long>(row) * p.dim;
    for (uint i = tid; i < p.dim; i += size) {
        yb[i] = q4_f32_to_bf16(q4_bf16_to_f32(xr[i]) * inv * q4_bf16_to_f32(w[i]));
    }
}

// 10c. Grouped dynamic convolution prepare stage (BF16 in -> BF16 out, FP32 FMA).
Q4_KERNEL dflash_conv_prepare_bf16(
    Q4_GRID_PARAM,
    const ushort* __restrict__ x,
    const ushort* __restrict__ dyn,
    const ushort* __restrict__ base_k,
    ushort* __restrict__ dst,
    const dflash2_detail::DFlashConvParams p
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint e = thread_position_in_grid().x;
    const uint total = p.length * p.hidden;
    if (e >= total) return;
    const uint c = e % p.hidden;
    const uint t = e / p.hidden;
    const uint groups = p.hidden / p.group_size;
    const uint g = c / p.group_size;
    float acc = 0.0f;
    for (uint o = 0u; o < p.ks; ++o) {
        if (t >= o) {
            const float xv = q4_bf16_to_f32(x[e - o * p.hidden]);
            const float b = q4_bf16_to_f32(base_k[(p.set * p.ks + o) * p.hidden + c]);
            const float d = q4_bf16_to_f32(dyn[((t * 2u + p.set) * p.ks + o) * groups + g]);
            acc = fmaf(b + d, xv, acc);
        }
    }
    dst[e] = q4_f32_to_bf16(acc);
}

// 10d. Fused conv.finish (BF16) + FP32 residual h + RMSNorm -> BF16 out.
Q4_KERNEL dflash_conv_res_norm_bf16(
    Q4_GRID_PARAM,
    const ushort* __restrict__ branch,
    const ushort* __restrict__ dyn,
    const ushort* __restrict__ base_k,
    float* __restrict__ h,
    const ushort* __restrict__ norm_w,
    ushort* __restrict__ norm_bf16,
    const dflash2_detail::DFlashConvParams p
) {
    (void)q4_threads_per_grid;
    const uint t = threadgroup_position_in_grid().x;
    if (t >= p.length) return;
    const uint tid = thread_index_in_threadgroup();
    const uint size = threads_per_threadgroup().x;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();

    __shared__ float partials[16];
    const uint groups = p.hidden / p.group_size;
    const unsigned long long row_off = static_cast<unsigned long long>(t) * p.hidden;
    const bool write_norm = (p.skip_first == 0u) || (t > 0u);

    float ss = 0.0f;
    for (uint c = tid; c < p.hidden; c += size) {
        const uint g = c / p.group_size;
        float acc = 0.0f;
        for (uint o = 0u; o < p.ks; ++o) {
            if (t >= o) {
                const float xv =
                    q4_bf16_to_f32(branch[row_off - static_cast<unsigned long long>(o) * p.hidden + c]);
                const float b = q4_bf16_to_f32(base_k[(p.set * p.ks + o) * p.hidden + c]);
                const float d = q4_bf16_to_f32(dyn[((t * 2u + p.set) * p.ks + o) * groups + g]);
                acc = fmaf(b + d, xv, acc);
            }
        }
        const float val = h[row_off + c] + acc;
        h[row_off + c] = val;
        if (write_norm) ss = fmaf(val, val, ss);
    }
    if (!write_norm) return;
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier_all();
    const uint nsg = size >> 5;
    if (sg == 0u) {
        const float total = simd_sum(lane < nsg ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrtf(total / static_cast<float>(p.hidden) + p.eps);
    }
    threadgroup_barrier_all();
    const float inv = partials[0];
    const unsigned long long dst_row =
        static_cast<unsigned long long>(p.skip_first != 0u ? (t - 1u) : t) * p.hidden;
    ushort* yb = norm_bf16 + dst_row;
    for (uint c = tid; c < p.hidden; c += size) {
        yb[c] = q4_f32_to_bf16(h[row_off + c] * inv * q4_bf16_to_f32(norm_w[c]));
    }
}

// 10e. Context KV write (BF16 ck/cv -> BF16 ring `[2, ring_cap, nk*hd]`).
Q4_KERNEL dflash_ctx_kv_write_bf16(
    Q4_GRID_PARAM,
    const ushort* __restrict__ ck,
    const ushort* __restrict__ cv,
    const ushort* __restrict__ k_norm,
    ushort* __restrict__ kv_cache,
    const dflash2_detail::DFlashRopeParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.nk || t >= p.count) return;
    const uint lane = thread_index_in_simdgroup();
    const uint kv_dim = p.nk * p.hd;
    const uint abs_pos = p.pos_base + t;
    const uint slot = abs_pos % p.ring_cap;

    const ushort* k_src = ck + static_cast<unsigned long long>(t) * kv_dim + h * p.hd;
    const ushort* v_src = cv + static_cast<unsigned long long>(t) * kv_dim + h * p.hd;
    ushort* k_dst = kv_cache + static_cast<unsigned long long>(slot) * kv_dim + h * p.hd;
    ushort* v_dst = kv_cache + static_cast<unsigned long long>(p.ring_cap + slot) * kv_dim + h * p.hd;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        const float v = q4_bf16_to_f32(k_src[i]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(simd_sum(ss) / static_cast<float>(p.hd) + p.eps);
    const uint half_d = p.hd >> 1;
    const float neg_log2_step = -log2f(p.theta) / static_cast<float>(half_d);
    for (uint i = lane; i < half_d; i += 32u) {
        const float a = q4_bf16_to_f32(k_src[i]) * inv * q4_bf16_to_f32(k_norm[i]);
        const float b = q4_bf16_to_f32(k_src[i + half_d]) * inv * q4_bf16_to_f32(k_norm[i + half_d]);
        const float angle = static_cast<float>(abs_pos) * exp2f(static_cast<float>(i) * neg_log2_step);
        float sn, cs;
        __sincosf(angle, &sn, &cs);
        k_dst[i] = q4_f32_to_bf16(a * cs - b * sn);
        k_dst[i + half_d] = q4_f32_to_bf16(a * sn + b * cs);
    }
    for (uint i = lane; i < p.hd; i += 32u) {
        v_dst[i] = v_src[i];
    }
}

// 10f. Vectorized 8-stripe (256-thread) fused BF16 Q/K RMSNorm + NeoX RoPE + GQA over BF16 KV ring.
Q4_KERNEL dflash_attn_gqa_bf16(
    Q4_GRID_PARAM,
    const ushort* __restrict__ q,
    const ushort* __restrict__ kv_cache,
    const ushort* __restrict__ pk,
    const ushort* __restrict__ pv,
    ushort* __restrict__ out_bf16,
    const ushort* __restrict__ q_norm,
    const ushort* __restrict__ k_norm,
    const dflash2_detail::DFlashAttnParams p
) {
    (void)q4_threads_per_grid;
    constexpr uint STRIPES = 8u;
    __shared__ float tg_acc[STRIPES * 128];
    __shared__ float tg_pk[8 * 128];
    __shared__ float tg_q[128];
    __shared__ float tg_best[STRIPES];
    __shared__ float tg_sum[STRIPES];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= p.nq || b >= p.block_len) return;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint kv_h = h / (p.nq / p.nk);
    const uint kv_dim = p.nk * p.hd;
    const uint q_pos = p.total_ctx + b;
    const uint min_pos = (q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    const uint ctx_lo = min(min_pos, p.total_ctx);
    const uint ctx_count = p.total_ctx - ctx_lo;
    const uint blk_count = (p.causal != 0u) ? (b + 1u) : p.block_len;
    const uint total_keys = ctx_count + blk_count;
    const float scale = rsqrtf(static_cast<float>(p.hd));

    if (sg == 0u) {
        const ushort* qp = q + static_cast<unsigned long long>(b) * p.nq * p.hd + h * p.hd;
        dflash2_detail::rms_rope_smem_bf16(qp, tg_q, q_norm, p.hd, q_pos, p.eps, p.theta, scale, lane);
    }
    for (uint bi = sg; bi < blk_count; bi += STRIPES) {
        const ushort* kp = pk + static_cast<unsigned long long>(bi) * kv_dim + kv_h * p.hd;
        dflash2_detail::rms_rope_smem_bf16(
            kp, tg_pk + bi * 128u, k_norm, p.hd, p.total_ctx + bi, p.eps, p.theta, 1.0f, lane
        );
    }
    threadgroup_barrier_all();

    if (p.hd == 128u) {
        const uint d0 = lane << 2;
        const float4 qv = *reinterpret_cast<const float4*>(tg_q + d0);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float best = -INFINITY;
        float sum = 0.0f;

        for (uint idx = sg; idx < total_keys; idx += STRIPES) {
            float4 kv_vec, vv_vec;
            if (idx < ctx_count) {
                const uint slot = (ctx_lo + idx) % p.ring_cap;
                const ushort* kp =
                    kv_cache + static_cast<unsigned long long>(slot) * kv_dim + kv_h * 128u + d0;
                const ushort* vp =
                    kv_cache + static_cast<unsigned long long>(p.ring_cap + slot) * kv_dim
                    + kv_h * 128u + d0;
                kv_vec = dflash2_detail::load_bf16x4_f32(kp);
                vv_vec = dflash2_detail::load_bf16x4_f32(vp);
            } else {
                const uint bi = idx - ctx_count;
                kv_vec = *reinterpret_cast<const float4*>(tg_pk + bi * 128u + d0);
                const ushort* vp =
                    pv + static_cast<unsigned long long>(bi) * kv_dim + kv_h * 128u + d0;
                vv_vec = dflash2_detail::load_bf16x4_f32(vp);
            }
            const float score = simd_sum(dflash2_detail::dot4(qv, kv_vec));
            if (score > best) {
                const float keep = (best == -INFINITY) ? 0.0f : __expf(best - score);
                sum = fmaf(sum, keep, 1.0f);
                acc = dflash2_detail::fma4(acc, keep, vv_vec);
                best = score;
            } else {
                const float prob = __expf(score - best);
                sum += prob;
                acc = dflash2_detail::fma4_scale(prob, vv_vec, acc);
            }
        }
        *reinterpret_cast<float4*>(tg_acc + sg * 128u + d0) = acc;
        if (lane == 0u) {
            tg_best[sg] = best;
            tg_sum[sg] = sum;
        }
    } else {
        float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint j = 0u; j < 4u; ++j) {
            const uint d = lane + j * 32u;
            if (d < p.hd) qv[j] = tg_q[d];
        }
        float best = -INFINITY;
        float sum = 0.0f;
        for (uint idx = sg; idx < total_keys; idx += STRIPES) {
            float part = 0.0f;
            const ushort* vp;
            if (idx < ctx_count) {
                const uint slot = (ctx_lo + idx) % p.ring_cap;
                const ushort* kp =
                    kv_cache + static_cast<unsigned long long>(slot) * kv_dim + kv_h * p.hd;
                vp = kv_cache + static_cast<unsigned long long>(p.ring_cap + slot) * kv_dim
                     + kv_h * p.hd;
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < p.hd) part = fmaf(qv[j], q4_bf16_to_f32(kp[d]), part);
                }
            } else {
                const uint bi = idx - ctx_count;
                const float* kp = tg_pk + bi * 128u;
                vp = pv + static_cast<unsigned long long>(bi) * kv_dim + kv_h * p.hd;
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < p.hd) part = fmaf(qv[j], kp[d], part);
                }
            }
            const float score = simd_sum(part);
            if (score > best) {
                const float keep = (best == -INFINITY) ? 0.0f : __expf(best - score);
                sum = fmaf(sum, keep, 1.0f);
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < p.hd) acc[j] = fmaf(acc[j], keep, q4_bf16_to_f32(vp[d]));
                }
                best = score;
            } else {
                const float prob = __expf(score - best);
                sum += prob;
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < p.hd) acc[j] = fmaf(prob, q4_bf16_to_f32(vp[d]), acc[j]);
                }
            }
        }
        for (uint j = 0u; j < 4u; ++j) {
            const uint d = lane + j * 32u;
            if (d < p.hd) tg_acc[sg * 128u + d] = acc[j];
        }
        if (lane == 0u) {
            tg_best[sg] = best;
            tg_sum[sg] = sum;
        }
    }
    threadgroup_barrier_all();

    const uint tid = sg * 32u + lane;
    if (tid < p.hd) {
        float top = -INFINITY;
        for (uint g = 0u; g < STRIPES; ++g) top = fmaxf(top, tg_best[g]);
        float total = 0.0f, value = 0.0f;
        if (top > -INFINITY) {
            for (uint g = 0u; g < STRIPES; ++g) {
                if (tg_best[g] > -INFINITY) {
                    const float w = __expf(tg_best[g] - top);
                    total += tg_sum[g] * w;
                    value += tg_acc[g * 128u + tid] * w;
                }
            }
        }
        const float res = total > 0.0f ? (value / total) : 0.0f;
        const unsigned long long oidx =
            static_cast<unsigned long long>(b) * p.nq * p.hd + h * p.hd + tid;
        out_bf16[oidx] = q4_f32_to_bf16(res);
    }
}

// 10g. Elementwise SwiGLU (BF16 gate & up -> BF16 out, FP32 SiLU).
Q4_KERNEL dflash_swiglu_elem_bf16(
    Q4_GRID_PARAM,
    const ushort* __restrict__ gate,
    const ushort* __restrict__ up,
    ushort* __restrict__ out_bf16,
    const uint count
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float g = q4_bf16_to_f32(gate[gid]);
    const float y = q4_silu(g) * q4_bf16_to_f32(up[gid]);
    out_bf16[gid] = q4_f32_to_bf16(y);
}

// ---------------------------------------------------------------------------
// 11. RING8 INT8 DFlash2 Context KV Ring + Single-Sync GPU CandidateSelector
//     (`clade:DES-476` P1)
// ---------------------------------------------------------------------------
namespace dflash2_detail {

struct DFlashSelectorParams {
    uint anchor_tok;
    uint drafts;
    uint k;
    uint rank;
    uint vocab_size;
    uint use_vocab_map;
    uint use_selector;
    uint sparse_m;
    float inv_temp;
    float top_p;
    float min_p;
    uint top_k;
    uint rng_seed;
    uint pad0;
    uint pad1;
    uint pad2;
};

__device__ __forceinline__ float4 load_i8x4_f32(const int8_t* p, const float sc) {
    const uint u = __ldg(reinterpret_cast<const uint*>(p));
    return make_float4(
        static_cast<float>(static_cast<int8_t>(u & 0xffu)) * sc,
        static_cast<float>(static_cast<int8_t>((u >> 8) & 0xffu)) * sc,
        static_cast<float>(static_cast<int8_t>((u >> 16) & 0xffu)) * sc,
        static_cast<float>(static_cast<int8_t>((u >> 24) & 0xffu)) * sc
    );
}

__device__ __forceinline__ int8_t quant_i8_sym(const float v) {
    const float c = fminf(fmaxf(rintf(v), -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(c));
}

__device__ __forceinline__ float dflash_philox_u01(uint seed, uint salt, uint key) {
    uint hi = seed ^ (salt * 0x9E3779B9u);
    uint lo = key + 0xBB67AE85u;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const unsigned long long prod =
            static_cast<unsigned long long>(lo) * 0xD256D193ull;
        lo = static_cast<uint>(prod >> 32) ^ hi ^ (seed + r * 0x9E3779B9u);
        hi = static_cast<uint>(prod);
    }
    const uint bits = (hi ^ lo) >> 8;
    const float u = (static_cast<float>(bits) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

}  // namespace dflash2_detail

// 11a. Context KV write -> symmetric INT8 `[2, ring_cap, nk*hd]` + per-(pos, head) FP32 scale.
Q4_KERNEL dflash_ctx_kv_write_i8(
    Q4_GRID_PARAM,
    const ushort* __restrict__ ck,
    const ushort* __restrict__ cv,
    const ushort* __restrict__ k_norm,
    int8_t* __restrict__ kv_cache_i8,
    float* __restrict__ kv_scales,
    const dflash2_detail::DFlashRopeParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.nk || t >= p.count) return;
    const uint lane = thread_index_in_simdgroup();
    const uint kv_dim = p.nk * p.hd;
    const uint abs_pos = p.pos_base + t;
    const uint slot = abs_pos % p.ring_cap;

    const ushort* k_src = ck + static_cast<unsigned long long>(t) * kv_dim + h * p.hd;
    const ushort* v_src = cv + static_cast<unsigned long long>(t) * kv_dim + h * p.hd;
    int8_t* k_dst = kv_cache_i8 + static_cast<unsigned long long>(slot) * kv_dim + h * p.hd;
    int8_t* v_dst = kv_cache_i8 + static_cast<unsigned long long>(p.ring_cap + slot) * kv_dim + h * p.hd;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        const float v = q4_bf16_to_f32(k_src[i]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(simd_sum(ss) / static_cast<float>(p.hd) + p.eps);
    const uint half_d = p.hd >> 1;
    const float neg_log2_step = -log2f(p.theta) / static_cast<float>(half_d);

    float kr_lo[2] = {0.0f, 0.0f};
    float kr_hi[2] = {0.0f, 0.0f};
    float k_max = 0.0f;
    for (uint j = 0u; j < 2u; ++j) {
        const uint i = lane + j * 32u;
        if (i < half_d) {
            const float a = q4_bf16_to_f32(k_src[i]) * inv * q4_bf16_to_f32(k_norm[i]);
            const float b = q4_bf16_to_f32(k_src[i + half_d]) * inv * q4_bf16_to_f32(k_norm[i + half_d]);
            const float angle = static_cast<float>(abs_pos) * exp2f(static_cast<float>(i) * neg_log2_step);
            float sn, cs;
            __sincosf(angle, &sn, &cs);
            const float r0 = a * cs - b * sn;
            const float r1 = a * sn + b * cs;
            kr_lo[j] = r0;
            kr_hi[j] = r1;
            k_max = fmaxf(k_max, fmaxf(fabsf(r0), fabsf(r1)));
        }
    }
    const float k_sc = fmaxf(simd_max(k_max) / 127.0f, 1e-8f);
    const float k_inv_sc = 1.0f / k_sc;
    for (uint j = 0u; j < 2u; ++j) {
        const uint i = lane + j * 32u;
        if (i < half_d) {
            k_dst[i] = dflash2_detail::quant_i8_sym(kr_lo[j] * k_inv_sc);
            k_dst[i + half_d] = dflash2_detail::quant_i8_sym(kr_hi[j] * k_inv_sc);
        }
    }

    float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v_max = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        const uint i = lane + j * 32u;
        if (i < p.hd) {
            const float val = q4_bf16_to_f32(v_src[i]);
            vv[j] = val;
            v_max = fmaxf(v_max, fabsf(val));
        }
    }
    const float v_sc = fmaxf(simd_max(v_max) / 127.0f, 1e-8f);
    const float v_inv_sc = 1.0f / v_sc;
    for (uint j = 0u; j < 4u; ++j) {
        const uint i = lane + j * 32u;
        if (i < p.hd) {
            v_dst[i] = dflash2_detail::quant_i8_sym(vv[j] * v_inv_sc);
        }
    }
    if (lane == 0u) {
        kv_scales[static_cast<unsigned long long>(slot) * p.nk + h] = k_sc;
        kv_scales[static_cast<unsigned long long>(p.ring_cap + slot) * p.nk + h] = v_sc;
    }
}

// 11b. Vectorized 8-stripe fused BF16 Q/K RMSNorm + NeoX RoPE + GQA over RING8 INT8 KV ring.
Q4_KERNEL dflash_attn_gqa_i8(
    Q4_GRID_PARAM,
    const ushort* __restrict__ q,
    const int8_t* __restrict__ kv_cache_i8,
    const float* __restrict__ kv_scales,
    const ushort* __restrict__ pk,
    const ushort* __restrict__ pv,
    ushort* __restrict__ out_bf16,
    const ushort* __restrict__ q_norm,
    const ushort* __restrict__ k_norm,
    const dflash2_detail::DFlashAttnParams p
) {
    (void)q4_threads_per_grid;
    constexpr uint STRIPES = 8u;
    __shared__ float tg_acc[STRIPES * 128];
    __shared__ float tg_pk[8 * 128];
    __shared__ float tg_q[128];
    __shared__ float tg_best[STRIPES];
    __shared__ float tg_sum[STRIPES];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint h = tgid.x;
    const uint b = tgid.y;
    if (h >= p.nq || b >= p.block_len) return;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint kv_h = h / (p.nq / p.nk);
    const uint kv_dim = p.nk * p.hd;
    const uint q_pos = p.total_ctx + b;
    const uint min_pos = (q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    const uint ctx_lo = min(min_pos, p.total_ctx);
    const uint ctx_count = p.total_ctx - ctx_lo;
    const uint blk_count = (p.causal != 0u) ? (b + 1u) : p.block_len;
    const uint total_keys = ctx_count + blk_count;
    const float scale = rsqrtf(static_cast<float>(p.hd));

    if (sg == 0u) {
        const ushort* qp = q + static_cast<unsigned long long>(b) * p.nq * p.hd + h * p.hd;
        dflash2_detail::rms_rope_smem_bf16(qp, tg_q, q_norm, p.hd, q_pos, p.eps, p.theta, scale, lane);
    }
    for (uint bi = sg; bi < blk_count; bi += STRIPES) {
        const ushort* kp = pk + static_cast<unsigned long long>(bi) * kv_dim + kv_h * p.hd;
        dflash2_detail::rms_rope_smem_bf16(
            kp, tg_pk + bi * 128u, k_norm, p.hd, p.total_ctx + bi, p.eps, p.theta, 1.0f, lane
        );
    }
    threadgroup_barrier_all();

    if (p.hd == 128u) {
        const uint d0 = lane << 2;
        const float4 qv = *reinterpret_cast<const float4*>(tg_q + d0);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float best = -INFINITY;
        float sum = 0.0f;

        for (uint idx = sg; idx < total_keys; idx += STRIPES) {
            float4 kv_vec, vv_vec;
            if (idx < ctx_count) {
                const uint slot = (ctx_lo + idx) % p.ring_cap;
                const float k_sc = kv_scales[static_cast<unsigned long long>(slot) * p.nk + kv_h];
                const float v_sc = kv_scales[static_cast<unsigned long long>(p.ring_cap + slot) * p.nk + kv_h];
                kv_vec = dflash2_detail::load_i8x4_f32(
                    kv_cache_i8 + static_cast<unsigned long long>(slot) * kv_dim + kv_h * 128u + d0, k_sc);
                vv_vec = dflash2_detail::load_i8x4_f32(
                    kv_cache_i8 + static_cast<unsigned long long>(p.ring_cap + slot) * kv_dim + kv_h * 128u + d0, v_sc);
            } else {
                const uint bi = idx - ctx_count;
                kv_vec = *reinterpret_cast<const float4*>(tg_pk + bi * 128u + d0);
                const ushort* vp = pv + static_cast<unsigned long long>(bi) * kv_dim + kv_h * 128u + d0;
                vv_vec = dflash2_detail::load_bf16x4_f32(vp);
            }
            const float score = simd_sum(dflash2_detail::dot4(qv, kv_vec));
            if (score > best) {
                const float keep = (best == -INFINITY) ? 0.0f : __expf(best - score);
                sum = fmaf(sum, keep, 1.0f);
                acc = dflash2_detail::fma4(acc, keep, vv_vec);
                best = score;
            } else {
                const float prob = __expf(score - best);
                sum += prob;
                acc = dflash2_detail::fma4_scale(prob, vv_vec, acc);
            }
        }
        *reinterpret_cast<float4*>(tg_acc + sg * 128u + d0) = acc;
        if (lane == 0u) {
            tg_best[sg] = best;
            tg_sum[sg] = sum;
        }
    } else {
        float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint j = 0u; j < 4u; ++j) {
            const uint d = lane + j * 32u;
            if (d < p.hd) qv[j] = tg_q[d];
        }
        float best = -INFINITY;
        float sum = 0.0f;
        for (uint idx = sg; idx < total_keys; idx += STRIPES) {
            float part = 0.0f;
            float v_sc = 1.0f;
            const int8_t* vp_i8 = nullptr;
            const ushort* vp_bf16 = nullptr;
            if (idx < ctx_count) {
                const uint slot = (ctx_lo + idx) % p.ring_cap;
                const float k_sc = kv_scales[static_cast<unsigned long long>(slot) * p.nk + kv_h];
                v_sc = kv_scales[static_cast<unsigned long long>(p.ring_cap + slot) * p.nk + kv_h];
                const int8_t* kp = kv_cache_i8 + static_cast<unsigned long long>(slot) * kv_dim + kv_h * p.hd;
                vp_i8 = kv_cache_i8 + static_cast<unsigned long long>(p.ring_cap + slot) * kv_dim + kv_h * p.hd;
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < p.hd) part = fmaf(qv[j], static_cast<float>(kp[d]) * k_sc, part);
                }
            } else {
                const uint bi = idx - ctx_count;
                const float* kp = tg_pk + bi * 128u;
                vp_bf16 = pv + static_cast<unsigned long long>(bi) * kv_dim + kv_h * p.hd;
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < p.hd) part = fmaf(qv[j], kp[d], part);
                }
            }
            const float score = simd_sum(part);
            if (score > best) {
                const float keep = (best == -INFINITY) ? 0.0f : __expf(best - score);
                sum = fmaf(sum, keep, 1.0f);
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < p.hd) {
                        const float vv = (vp_i8 != nullptr)
                            ? (static_cast<float>(vp_i8[d]) * v_sc)
                            : q4_bf16_to_f32(vp_bf16[d]);
                        acc[j] = fmaf(acc[j], keep, vv);
                    }
                }
                best = score;
            } else {
                const float prob = __expf(score - best);
                sum += prob;
                for (uint j = 0u; j < 4u; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < p.hd) {
                        const float vv = (vp_i8 != nullptr)
                            ? (static_cast<float>(vp_i8[d]) * v_sc)
                            : q4_bf16_to_f32(vp_bf16[d]);
                        acc[j] = fmaf(prob, vv, acc[j]);
                    }
                }
            }
        }
        for (uint j = 0u; j < 4u; ++j) {
            const uint d = lane + j * 32u;
            if (d < p.hd) tg_acc[sg * 128u + d] = acc[j];
        }
        if (lane == 0u) {
            tg_best[sg] = best;
            tg_sum[sg] = sum;
        }
    }
    threadgroup_barrier_all();

    const uint tid = sg * 32u + lane;
    if (tid < p.hd) {
        float top = -INFINITY;
        for (uint g = 0u; g < STRIPES; ++g) top = fmaxf(top, tg_best[g]);
        float total = 0.0f, value = 0.0f;
        if (top > -INFINITY) {
            for (uint g = 0u; g < STRIPES; ++g) {
                if (tg_best[g] > -INFINITY) {
                    const float w = __expf(tg_best[g] - top);
                    total += tg_sum[g] * w;
                    value += tg_acc[g * 128u + tid] * w;
                }
            }
        }
        const float res = total > 0.0f ? (value / total) : 0.0f;
        const unsigned long long oidx =
            static_cast<unsigned long long>(b) * p.nq * p.hd + h * p.hd + tid;
        out_bf16[oidx] = q4_f32_to_bf16(res);
    }
}

// 11c. Single-Sync GPU CandidateSelector (`walk_greedy` + `walk_sampled` over INT8 codebooks).
Q4_KERNEL dflash_selector_walk_i8(
    Q4_GRID_PARAM,
    const ushort* __restrict__ proj_bf16,
    const dflash2_detail::DFlashTopKEntry* __restrict__ topk_in,
    const int8_t* __restrict__ pred_cb_i8,
    const float* __restrict__ pred_cb_sc,
    const int8_t* __restrict__ succ_cb_i8,
    const float* __restrict__ succ_cb_sc,
    const uint* __restrict__ vocab_map,
    int* __restrict__ out_verify_ids,
    uint* __restrict__ out_draft_ids,
    uint2* __restrict__ out_draft_dist,
    float* __restrict__ out_probs,
    const dflash2_detail::DFlashSelectorParams p
) {
    (void)q4_threads_per_grid;
    (void)q4_block_offset;
    constexpr uint EMPTY_TOK = 0xFFFFFFFFu;
    const uint lane = thread_index_in_simdgroup();
    if (lane == 0u) {
        out_verify_ids[0] = static_cast<int>(p.anchor_tok);
    }

    uint pred = p.anchor_tok;
    const uint k_lim = min(p.k, 16u);
    const uint sparse_m = min(p.sparse_m, 64u);

    __shared__ float tg_scores[16];
    __shared__ uint tg_ids[16];
    __shared__ uint tg_next_pred;

    for (uint pos = 0u; pos < p.drafts; ++pos) {
        float ph[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const bool pred_ok = (p.use_selector != 0u) && (pred < p.vocab_size);
        const float p_sc = pred_ok ? pred_cb_sc[pred] : 0.0f;
        const ushort* proj_row = proj_bf16 + static_cast<unsigned long long>(pos) * p.rank;
        const int8_t* pred_row = pred_ok
            ? (pred_cb_i8 + static_cast<unsigned long long>(pred) * p.rank)
            : nullptr;
        if (pred_ok) {
            for (uint j = 0u; j < 8u; ++j) {
                const uint r = lane + j * 32u;
                if (r < p.rank) {
                    ph[j] = q4_bf16_to_f32(proj_row[r]) * (static_cast<float>(pred_row[r]) * p_sc);
                }
            }
        }

        for (uint c = 0u; c < k_lim; ++c) {
            const dflash2_detail::DFlashTopKEntry entry = topk_in[pos * p.k + c];
            const uint raw_id = entry.id;
            const uint cid = (p.use_vocab_map != 0u && raw_id < p.vocab_size) ? vocab_map[raw_id] : raw_id;
            float sc = -INFINITY;
            if (cid < p.vocab_size && isfinite(entry.val)) {
                float edge = 0.0f;
                if (pred_ok) {
                    const float s_sc = succ_cb_sc[cid];
                    const int8_t* succ_row = succ_cb_i8 + static_cast<unsigned long long>(cid) * p.rank;
                    float part = 0.0f;
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint r = lane + j * 32u;
                        if (r < p.rank) {
                            part = fmaf(ph[j], static_cast<float>(succ_row[r]) * s_sc, part);
                        }
                    }
                    for (uint r = lane + 256u; r < p.rank; r += 32u) {
                        const float phr =
                            q4_bf16_to_f32(proj_row[r]) * (static_cast<float>(pred_row[r]) * p_sc);
                        part = fmaf(phr, static_cast<float>(succ_row[r]) * s_sc, part);
                    }
                    edge = simd_sum(part);
                }
                sc = entry.val + edge;
            }
            if (lane == 0u) {
                tg_scores[c] = sc;
                tg_ids[c] = cid;
            }
        }
        simdgroup_barrier_all();

        if (lane == 0u) {
            const unsigned long long dist_base = static_cast<unsigned long long>(pos) * sparse_m;
            for (uint m = 0u; m < sparse_m; ++m) {
                out_draft_dist[dist_base + m] = make_uint2(EMPTY_TOK, 0u);
            }
            if (p.inv_temp <= 0.0f) {
                float best_sc = -INFINITY;
                uint best_id = 0u;
                for (uint c = 0u; c < k_lim; ++c) {
                    if (tg_scores[c] > best_sc) {
                        best_sc = tg_scores[c];
                        best_id = tg_ids[c];
                    }
                }
                float denom = 0.0f;
                for (uint c = 0u; c < k_lim; ++c) {
                    if (isfinite(tg_scores[c])) {
                        denom += expf(tg_scores[c] - best_sc);
                    }
                }
                out_probs[pos] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                out_draft_dist[dist_base] = make_uint2(best_id, __float_as_uint(1.0f));
                out_verify_ids[1u + pos] = static_cast<int>(best_id);
                out_draft_ids[pos] = best_id;
                tg_next_pred = best_id;
            } else {
                float s_sc[16];
                uint s_id[16];
                uint cnt = 0u;
                for (uint c = 0u; c < k_lim; ++c) {
                    if (isfinite(tg_scores[c]) && tg_ids[c] < p.vocab_size) {
                        s_sc[cnt] = tg_scores[c];
                        s_id[cnt] = tg_ids[c];
                        cnt++;
                    }
                }
                for (uint i = 1u; i < cnt; ++i) {
                    const float kv = s_sc[i];
                    const uint ki = s_id[i];
                    uint j = i;
                    while (j > 0u && s_sc[j - 1u] < kv) {
                        s_sc[j] = s_sc[j - 1u];
                        s_id[j] = s_id[j - 1u];
                        j--;
                    }
                    s_sc[j] = kv;
                    s_id[j] = ki;
                }
                if (cnt == 0u) {
                    out_probs[pos] = 0.0f;
                    out_verify_ids[1u + pos] = 0;
                    out_draft_ids[pos] = 0u;
                    tg_next_pred = 0u;
                } else {
                    const float max_s = s_sc[0];
                    float w[16];
                    float sum_all = 0.0f;
                    uint tk_cap = (p.top_k > 0u && p.top_k < cnt) ? p.top_k : cnt;
                    const float min_p_val = (p.min_p > 0.0f && p.min_p < 1.0f) ? p.min_p : 0.0f;
                    for (uint i = 0u; i < tk_cap; ++i) {
                        const float wi = expf((s_sc[i] - max_s) * p.inv_temp);
                        if (i == 0u || wi >= min_p_val) {
                            w[i] = wi;
                            sum_all += wi;
                        } else {
                            tk_cap = i;
                            break;
                        }
                    }
                    uint kept = tk_cap;
                    float kept_sum = sum_all;
                    if (p.top_p > 0.0f && p.top_p < 1.0f && sum_all > 0.0f) {
                        const float target = p.top_p * sum_all;
                        float cum = 0.0f;
                        kept = 0u;
                        for (uint i = 0u; i < tk_cap; ++i) {
                            cum += w[i];
                            kept = i + 1u;
                            if (cum >= target) break;
                        }
                        kept_sum = cum;
                    }
                    float denom_t1 = 0.0f;
                    for (uint i = 0u; i < cnt; ++i) {
                        denom_t1 += __expf(s_sc[i] - max_s);
                    }
                    const float inv_sum = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 1.0f;
                    const float u = dflash2_detail::dflash_philox_u01(p.rng_seed, 0xD1F2u + pos, pos);
                    float acc = 0.0f;
                    uint chosen = s_id[kept - 1u];
                    bool picked = false;
                    for (uint i = 0u; i < kept; ++i) {
                        const float qi = w[i] * inv_sum;
                        if (i < sparse_m) {
                            out_draft_dist[dist_base + i] = make_uint2(s_id[i], __float_as_uint(qi));
                        }
                        acc += qi;
                        if (!picked && acc >= u) {
                            chosen = s_id[i];
                            picked = true;
                        }
                    }
                    out_probs[pos] = (denom_t1 > 0.0f) ? (1.0f / denom_t1) : 0.0f;
                    out_verify_ids[1u + pos] = static_cast<int>(chosen);
                    out_draft_ids[pos] = chosen;
                    tg_next_pred = chosen;
                }
            }
        }
        simdgroup_barrier_all();
        pred = tg_next_pred;
    }
}

// 11d. Full Selector Lattice Log-Prob Scorer (`clade:DES-476` P3, CUDA parity).
Q4_KERNEL dflash_selector_lattice_i8(
    Q4_GRID_PARAM,
    const ushort* __restrict__ proj_bf16,
    const dflash2_detail::DFlashTopKEntry* __restrict__ topk_in,
    const int8_t* __restrict__ pred_cb_i8,
    const float* __restrict__ pred_cb_sc,
    const int8_t* __restrict__ succ_cb_i8,
    const float* __restrict__ succ_cb_sc,
    const uint* __restrict__ vocab_map,
    uint* __restrict__ out_cand_ids,
    float* __restrict__ out_logprobs,
    const dflash2_detail::DFlashSelectorParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint p_idx = tgid.x;
    const uint pos = tgid.y;
    const uint k_lim = (p.k < 16u) ? p.k : 16u;
    if (pos >= p.drafts || p_idx >= k_lim) return;
    if (pos == 0u && p_idx > 0u) return;
    const uint lane = thread_index_in_simdgroup();

    uint pred = p.anchor_tok;
    bool pred_valid = true;
    if (pos > 0u) {
        const dflash2_detail::DFlashTopKEntry pe = topk_in[(pos - 1u) * p.k + p_idx];
        const uint raw_p = pe.id;
        pred = (p.use_vocab_map != 0u && raw_p < p.vocab_size) ? vocab_map[raw_p] : raw_p;
        pred_valid = (pred < p.vocab_size) && isfinite(pe.val);
    }

    const bool use_pred = (p.use_selector != 0u) && pred_valid && (pred < p.vocab_size);
    const float p_sc = use_pred ? pred_cb_sc[pred] : 0.0f;
    const ushort* proj_row = proj_bf16 + static_cast<unsigned long long>(pos) * p.rank;
    const int8_t* pred_row = use_pred
        ? (pred_cb_i8 + static_cast<unsigned long long>(pred) * p.rank)
        : nullptr;

    float ph[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (use_pred) {
        for (uint j = 0u; j < 8u; ++j) {
            const uint r = lane + j * 32u;
            if (r < p.rank) {
                ph[j] = q4_bf16_to_f32(proj_row[r]) * (static_cast<float>(pred_row[r]) * p_sc);
            }
        }
    }

    __shared__ float tg_sc[16];
    for (uint c = 0u; c < k_lim; ++c) {
        const dflash2_detail::DFlashTopKEntry entry = topk_in[pos * p.k + c];
        const uint raw_id = entry.id;
        const uint cid = (p.use_vocab_map != 0u && raw_id < p.vocab_size) ? vocab_map[raw_id] : raw_id;
        if (p_idx == 0u && lane == 0u) {
            out_cand_ids[pos * 16u + c] = cid;
        }
        float sc = -INFINITY;
        if (pred_valid && cid < p.vocab_size && isfinite(entry.val)) {
            float edge = 0.0f;
            if (use_pred) {
                const float s_sc = succ_cb_sc[cid];
                const int8_t* succ_row = succ_cb_i8 + static_cast<unsigned long long>(cid) * p.rank;
                float part = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    const uint r = lane + j * 32u;
                    if (r < p.rank) {
                        part = fmaf(ph[j], static_cast<float>(succ_row[r]) * s_sc, part);
                    }
                }
                for (uint r = lane + 256u; r < p.rank; r += 32u) {
                    const float phr = q4_bf16_to_f32(proj_row[r]) * (static_cast<float>(pred_row[r]) * p_sc);
                    part = fmaf(phr, static_cast<float>(succ_row[r]) * s_sc, part);
                }
                edge = simd_sum(part);
            }
            sc = entry.val + edge;
        }
        if (lane == 0u) {
            tg_sc[c] = sc;
        }
    }
    simdgroup_barrier_all();

    if (lane == 0u) {
        const unsigned long long row_base =
            (static_cast<unsigned long long>(pos) * 16u + p_idx) * 16u;
        const float scale_t = (p.inv_temp > 0.0f) ? p.inv_temp : 1.0f;
        float max_s = -INFINITY;
        for (uint c = 0u; c < k_lim; ++c) {
            if (isfinite(tg_sc[c])) {
                max_s = fmaxf(max_s, tg_sc[c] * scale_t);
            }
        }
        float sum_e = 0.0f;
        if (isfinite(max_s)) {
            for (uint c = 0u; c < k_lim; ++c) {
                if (isfinite(tg_sc[c])) {
                    sum_e += __expf(tg_sc[c] * scale_t - max_s);
                }
            }
        }
        const float lse = (sum_e > 0.0f) ? (max_s + logf(sum_e)) : 0.0f;
        for (uint c = 0u; c < 16u; ++c) {
            if (c < k_lim && isfinite(tg_sc[c]) && sum_e > 0.0f) {
                out_logprobs[row_base + c] = tg_sc[c] * scale_t - lse;
            } else {
                out_logprobs[row_base + c] = -1e30f;
            }
        }
    }
}
