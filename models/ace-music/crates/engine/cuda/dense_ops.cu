#include "common.cuh"

// ============================================================================
// ACE-Music Group-32 Quantized Linear Projections, Offset/Gated Norms,
// and Looped-Transformer Orthogonal Boundary Injection
// (Core BF16 GEMV/GEMM/TensorCore, plain RMSNorm, plain Add+RMSNorm,
//  SwiGLU, Add, and BF16<->F32 casts are shared via `tensa-ops` `SharedBf16Ops`.)
// ============================================================================

namespace ace_dense_detail {

__device__ __forceinline__ float safe_silu(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + expf(-x)));
}

}  // namespace ace_dense_detail

// Group-32 symmetric INT8 GEMV / multi-row GEMM (w[N, K]: int8, scales[N, K/32]: bf16).
// Grid: (ceil(N / 4), M, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL qmm_int8_g32_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const signed char* w,
    const bf16_t* scales,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint simd_id = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (row >= n_dim || m >= m_dim) return;

    const uint num_groups = k_dim >> 5;
    const bf16_t* x_row = x + static_cast<ulong>(m) * static_cast<ulong>(k_dim);
    const signed char* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    const bf16_t* s_row = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);

    float acc = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
        const uint k = (g << 5) + lane;
        const float sc = bf16_to_f32(__ldg(s_row + g));
        const float wv = static_cast<float>(__ldg(w_row + k)) * sc;
        acc = fmaf(bf16_to_f32(__ldg(x_row + k)), wv, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bf16_to_f32(bias[row]);
        y[static_cast<ulong>(m) * static_cast<ulong>(n_dim) + static_cast<ulong>(row)] = f32_to_bf16(acc);
    }
}

// Group-32 affine INT4 GEMV / multi-row GEMM.
// Grid: (ceil(N / 4), M, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL qmm_int4_g32_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uint* packed,
    const bf16_t* scales,
    const bf16_t* q_biases,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint simd_id = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (row >= n_dim || m >= m_dim) return;

    const uint num_groups = k_dim >> 5;
    const uint packed_stride = k_dim >> 3;
    const bf16_t* x_row = x + static_cast<ulong>(m) * static_cast<ulong>(k_dim);
    const uint* p_row = packed + static_cast<ulong>(row) * static_cast<ulong>(packed_stride);
    const bf16_t* s_row = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
    const bf16_t* b_row = q_biases + static_cast<ulong>(row) * static_cast<ulong>(num_groups);

    float acc = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
        const uint word_idx = (g << 2) + (lane >> 3);
        const uint shift = (lane & 7u) << 2;
        const uint q = (__ldg(p_row + word_idx) >> shift) & 0xFu;
        const float sc = bf16_to_f32(__ldg(s_row + g));
        const float qb = bf16_to_f32(__ldg(b_row + g));
        const float wv = fmaf(static_cast<float>(q), sc, qb);
        acc = fmaf(bf16_to_f32(__ldg(x_row + ((g << 5) + lane))), wv, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bf16_to_f32(bias[row]);
        y[static_cast<ulong>(m) * static_cast<ulong>(n_dim) + static_cast<ulong>(row)] = f32_to_bf16(acc);
    }
}

// BF16 embedding table lookup: out[l, d] = table[token_ids[l], d].
// Grid: (D, L, 1).
TENSA_KERNEL embed_lookup_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* table,
    const uint* token_ids,
    bf16_t* out,
    uint seq_len,
    uint hidden_size,
    uint vocab_size
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint l = gid.y;
    if (d >= hidden_size || l >= seq_len) return;
    const uint tok = token_ids[l];
    const bf16_t val = (tok < vocab_size)
        ? table[static_cast<ulong>(tok) * static_cast<ulong>(hidden_size) + static_cast<ulong>(d)]
        : 0u;
    out[static_cast<ulong>(l) * static_cast<ulong>(hidden_size) + static_cast<ulong>(d)] = val;
}

// Qwen3.5 zero-centered RMSNorm ((1.0 + weight) * x / sqrt(mean(x^2) + eps)), FP32 reduction.
// Grid: (num_rows, 1, 1) blocks, Block: (256, 1, 1).
TENSA_KERNEL rmsnorm_offset_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* y,
    uint num_rows,
    uint dim,
    float eps
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;
    if (tgid >= num_rows) return;
    __shared__ float shared_sum[8];

    const ulong base = static_cast<ulong>(tgid) * static_cast<ulong>(dim);
    float partial = 0.0f;
    for (uint d = tid; d < dim; d += tg_size) {
        float v = bf16_to_f32(x[base + d]);
        partial = fmaf(v, v, partial);
    }
    const float sg = simd_sum(partial);
    const uint simd_id = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    __syncthreads();

    const uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = shared_sum[0];
    for (uint d = tid; d < dim; d += tg_size) {
        float xv = bf16_to_f32(x[base + d]);
        float wv = 1.0f + bf16_to_f32(weight[d]);
        y[base + d] = f32_to_bf16(xv * inv_rms * wv);
    }
}

// GDN gated output RMSNorm (plain weight, NO +1, multiplied by FP32 SiLU(z)).
// Grid: (num_rows, 1, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL rmsnorm_gated_bf16(
    TENSA_GRID_PARAM,
    const float* x_f32,
    const bf16_t* z_bf16,
    const bf16_t* weight,
    bf16_t* y,
    uint num_rows,
    uint head_dim,
    float eps
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;
    if (tgid >= num_rows) return;
    __shared__ float shared_sum[4];

    const ulong base = static_cast<ulong>(tgid) * static_cast<ulong>(head_dim);
    float partial = 0.0f;
    for (uint d = tid; d < head_dim; d += tg_size) {
        float v = x_f32[base + d];
        partial = fmaf(v, v, partial);
    }
    const float sg = simd_sum(partial);
    const uint simd_id = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    __syncthreads();

    const uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = shared_sum[0];
    for (uint d = tid; d < head_dim; d += tg_size) {
        float xv = x_f32[base + d];
        float zv = bf16_to_f32(z_bf16[base + d]);
        float silu_z = ace_dense_detail::safe_silu(zv);
        float normed = xv * inv_rms * bf16_to_f32(weight[d]);
        y[base + d] = f32_to_bf16(normed * silu_z);
    }
}

// Per-column FP32 scaling of BF16 rows: out[r, d] = bfloat(float(x[r, d]) * scale[d]).
// Grid: (dim, num_rows, 1).
TENSA_KERNEL scale_rows_bf16_by_f32(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* scale,
    bf16_t* out,
    uint num_rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    out[idx] = f32_to_bf16(bf16_to_f32(x[idx]) * scale[d]);
}

static __device__ __forceinline__ void loop_ortho_inject_bf16_core(
    const bf16_t* state_table,
    const bf16_t* write_buf,
    const float* decay,
    bf16_t* out,
    uint pos_off,
    uint num_rows,
    uint dim,
    float ortho_eps,
    uint use_ortho,
    uint tgid,
    uint tid,
    uint tg_size
) {
    if (tgid >= num_rows) return;
    __shared__ float sh_rw[8];
    __shared__ float sh_ww[8];

    const ulong st_base = static_cast<ulong>(pos_off + tgid) * static_cast<ulong>(dim);
    const ulong base = static_cast<ulong>(tgid) * static_cast<ulong>(dim);
    float alpha = 0.0f;

    if (use_ortho != 0u) {
        float partial_rw = 0.0f;
        float partial_ww = 0.0f;
        for (uint d = tid; d < dim; d += tg_size) {
            float r = bf16_to_f32(state_table[st_base + d]) * decay[d];
            float w = bf16_to_f32(write_buf[base + d]);
            partial_rw = fmaf(r, w, partial_rw);
            partial_ww = fmaf(w, w, partial_ww);
        }
        const float sg_rw = simd_sum(partial_rw);
        const float sg_ww = simd_sum(partial_ww);
        const uint simd_id = tid >> 5;
        const uint lane = tid & 31u;
        if (lane == 0u) {
            sh_rw[simd_id] = sg_rw;
            sh_ww[simd_id] = sg_ww;
        }
        __syncthreads();

        const uint num_sg = (tg_size + 31u) >> 5;
        if (simd_id == 0u) {
            float v_rw = (lane < num_sg) ? sh_rw[lane] : 0.0f;
            float v_ww = (lane < num_sg) ? sh_ww[lane] : 0.0f;
            float tot_rw = simd_sum(v_rw);
            float tot_ww = simd_sum(v_ww);
            if (lane == 0u) {
                sh_rw[0] = tot_rw / (tot_ww + ortho_eps);
            }
        }
        __syncthreads();
        alpha = sh_rw[0];
    }

    for (uint d = tid; d < dim; d += tg_size) {
        float r = bf16_to_f32(state_table[st_base + d]) * decay[d];
        float w = bf16_to_f32(write_buf[base + d]);
        float res = (use_ortho != 0u) ? (r - alpha * w) : r;
        out[base + d] = f32_to_bf16(res + w);
    }
}

// Looped Qwen3.5 boundary orthogonal injection.
// Grid: (M, 1, 1) blocks, Block: (256, 1, 1).
TENSA_KERNEL loop_ortho_inject_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* state,
    const bf16_t* write_buf,
    const float* decay,
    bf16_t* out,
    uint num_rows,
    uint dim,
    float ortho_eps,
    uint use_ortho
) {
    loop_ortho_inject_bf16_core(
        state, write_buf, decay, out, 0u, num_rows, dim, ortho_eps, use_ortho,
        threadgroup_position_in_grid().x, thread_index_in_threadgroup(), threads_per_threadgroup().x
    );
}

TENSA_KERNEL loop_ortho_inject_devpos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* state_table,
    const bf16_t* write_buf,
    const float* decay,
    bf16_t* out,
    const uint* pos_dev,
    uint num_rows,
    uint dim,
    float ortho_eps,
    uint use_ortho
) {
    loop_ortho_inject_bf16_core(
        state_table, write_buf, decay, out, pos_dev[0], num_rows, dim, ortho_eps, use_ortho,
        threadgroup_position_in_grid().x, thread_index_in_threadgroup(), threads_per_threadgroup().x
    );
}

// ============================================================================
// Accelerated Dense & Group-32 Quantized CUDA Kernels
// ============================================================================

TENSA_KERNEL add_rmsnorm_offset_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    const bf16_t* weight,
    bf16_t* res_out,
    bf16_t* norm_out,
    uint num_rows,
    uint dim,
    float eps
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;
    if (tgid >= num_rows) return;
    __shared__ float shared_sum[8];

    const ulong base = static_cast<ulong>(tgid) * static_cast<ulong>(dim);
    float partial = 0.0f;
    for (uint d = tid; d < dim; d += tg_size) {
        const bf16_t rv_bf = f32_to_bf16(bf16_to_f32(a[base + d]) + bf16_to_f32(b[base + d]));
        res_out[base + d] = rv_bf;
        const float rv = bf16_to_f32(rv_bf);
        partial = fmaf(rv, rv, partial);
    }
    const float sg = simd_sum(partial);
    const uint simd_id = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    __syncthreads();

    const uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        const float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = shared_sum[0];
    for (uint d = tid; d < dim; d += tg_size) {
        const float rv = bf16_to_f32(res_out[base + d]);
        const float wv = 1.0f + bf16_to_f32(weight[d]);
        norm_out[base + d] = f32_to_bf16(rv * inv_rms * wv);
    }
}

/// Fast M==1 parallel-across-groups Group-32 INT8 QMV (2 rows/warp = 8 rows/block).
/// Grid: `(ceil(N / 8), 1, 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 4) qmv_int8_g32_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const signed char* w,
    const bf16_t* scales,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim >> 5;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);
    const signed char* w0 = w + static_cast<ulong>(r0) * k_dim;
    const signed char* w1 = w + static_cast<ulong>(r1) * k_dim;
    const bf16_t* s0 = scales + static_cast<ulong>(r0) * num_groups;
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f;
    const uint g_sub = lane >> 2;
    const uint l_off = (lane & 3u) << 3;
    for (uint g = g_sub; g < num_groups; g += 8u) {
        const uint idx = (g << 5) + l_off;
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + idx));
        const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
        const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
        const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
        const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
        auto dot_s8x8 = [&](const signed char* wp) -> float {
            const uint2 p = __ldg(reinterpret_cast<const uint2*>(wp + idx));
            const signed char* b = reinterpret_cast<const signed char*>(&p);
            return fmaf(x0, float(b[0]), fmaf(x1, float(b[1]), fmaf(x2, float(b[2]), fmaf(x3, float(b[3]),
                   fmaf(x4, float(b[4]), fmaf(x5, float(b[5]), fmaf(x6, float(b[6]), x7 * float(b[7]))))))));
        };
        acc0 = fmaf(dot_s8x8(w0), bf16_to_f32(__ldg(s0 + g)), acc0);
        acc1 = fmaf(dot_s8x8(w1), bf16_to_f32(__ldg(s1 + g)), acc1);
    }

    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (has_bias != 0u) { acc0 += bf16_to_f32(bias[r0]); acc1 += bf16_to_f32(bias[r1]); }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = f32_to_bf16(acc1);
    }
}

/// Fast M==1 parallel-across-groups Group-32 affine INT4 QMV (2 rows/warp = 8 rows/block).
/// Grid: `(ceil(N / 8), 1, 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 4) qmv_int4_g32_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uint* packed,
    const bf16_t* scales,
    const bf16_t* q_biases,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim >> 5;
    const uint packed_stride = k_dim >> 3;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);
    const uint* p0 = packed + static_cast<ulong>(r0) * packed_stride;
    const uint* p1 = packed + static_cast<ulong>(r1) * packed_stride;
    const bf16_t* s0 = scales + static_cast<ulong>(r0) * num_groups;
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * num_groups;
    const bf16_t* z0 = q_biases + static_cast<ulong>(r0) * num_groups;
    const bf16_t* z1 = q_biases + static_cast<ulong>(r1) * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f;
    const uint g_sub = lane >> 2;
    const uint w_sub = lane & 3u;
    for (uint g = g_sub; g < num_groups; g += 8u) {
        const uint w_idx = (g << 2) + w_sub;
        const uint k_idx = w_idx << 3;
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + k_idx));
        const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
        const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
        const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
        const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
        const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        auto dot_u4x8 = [&](uint u) -> float {
            return fmaf(x0, float(u & 0xFu), fmaf(x1, float((u >> 4) & 0xFu),
                   fmaf(x2, float((u >> 8) & 0xFu), fmaf(x3, float((u >> 12) & 0xFu),
                   fmaf(x4, float((u >> 16) & 0xFu), fmaf(x5, float((u >> 20) & 0xFu),
                   fmaf(x6, float((u >> 24) & 0xFu), x7 * float(u >> 28))))))));
        };
        acc0 = fmaf(dot_u4x8(__ldg(p0 + w_idx)), bf16_to_f32(__ldg(s0 + g)), fmaf(xsum, bf16_to_f32(__ldg(z0 + g)), acc0));
        acc1 = fmaf(dot_u4x8(__ldg(p1 + w_idx)), bf16_to_f32(__ldg(s1 + g)), fmaf(xsum, bf16_to_f32(__ldg(z1 + g)), acc1));
    }

    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (has_bias != 0u) { acc0 += bf16_to_f32(bias[r0]); acc1 += bf16_to_f32(bias[r1]); }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = f32_to_bf16(acc1);
    }
}

/// Compile-time-M multi-row (`2 <= M <= 8`) Group-32 symmetric INT8 QMV (2 rows/warp = 8 rows/block).
template <uint M_STATIC>
__device__ __forceinline__ void qmv_multi_int8_impl(
    const bf16_t* x,
    const signed char* w,
    const bf16_t* scales,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint tgid
) {
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim >> 5;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);
    const signed char* w0 = w + static_cast<ulong>(r0) * k_dim;
    const signed char* w1 = w + static_cast<ulong>(r1) * k_dim;
    const bf16_t* s0 = scales + static_cast<ulong>(r0) * num_groups;
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * num_groups;

    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint g_sub = lane >> 2;
    const uint l_off = (lane & 3u) << 3;
    for (uint g = g_sub; g < num_groups; g += 8u) {
        const uint idx = (g << 5) + l_off;
        const float sc0 = bf16_to_f32(__ldg(s0 + g));
        const float sc1 = bf16_to_f32(__ldg(s1 + g));
        const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(w0 + idx));
        const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(w1 + idx));
        const signed char* b0 = reinterpret_cast<const signed char*>(&p0);
        const signed char* b1 = reinterpret_cast<const signed char*>(&p1);
        const float w0_0 = float(b0[0]) * sc0, w0_1 = float(b0[1]) * sc0, w0_2 = float(b0[2]) * sc0, w0_3 = float(b0[3]) * sc0;
        const float w0_4 = float(b0[4]) * sc0, w0_5 = float(b0[5]) * sc0, w0_6 = float(b0[6]) * sc0, w0_7 = float(b0[7]) * sc0;
        const float w1_0 = float(b1[0]) * sc1, w1_1 = float(b1[1]) * sc1, w1_2 = float(b1[2]) * sc1, w1_3 = float(b1[3]) * sc1;
        const float w1_4 = float(b1[4]) * sc1, w1_5 = float(b1[5]) * sc1, w1_6 = float(b1[6]) * sc1, w1_7 = float(b1[7]) * sc1;
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<ulong>(m) * k_dim + idx));
            const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
            const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
            const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
            const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
            acc0[m] += fmaf(x0, w0_0, fmaf(x1, w0_1, fmaf(x2, w0_2, fmaf(x3, w0_3, fmaf(x4, w0_4, fmaf(x5, w0_5, fmaf(x6, w0_6, x7 * w0_7)))))));
            acc1[m] += fmaf(x0, w1_0, fmaf(x1, w1_1, fmaf(x2, w1_2, fmaf(x3, w1_3, fmaf(x4, w1_4, fmaf(x5, w1_5, fmaf(x6, w1_6, x7 * w1_7)))))));
        }
    }
    const float bias0 = (has_bias != 0u) ? bf16_to_f32(bias[r0]) : 0.0f;
    const float bias1 = (has_bias != 0u) ? bf16_to_f32(bias[r1]) : 0.0f;
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        const float v0 = simd_sum(acc0[m]);
        const float v1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            const ulong yb = static_cast<ulong>(m) * n_dim;
            y[yb + row0] = f32_to_bf16(v0 + bias0);
            if (row0 + 1u < n_dim) y[yb + row0 + 1u] = f32_to_bf16(v1 + bias1);
        }
    }
}

/// Compile-time-M multi-row (`2 <= M <= 8`) Group-32 affine INT4 QMV (2 rows/warp = 8 rows/block).
template <uint M_STATIC>
__device__ __forceinline__ void qmv_multi_int4_impl(
    const bf16_t* x,
    const uint* packed,
    const bf16_t* scales,
    const bf16_t* q_biases,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint tgid
) {
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim >> 5;
    const uint packed_stride = k_dim >> 3;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);
    const uint* p0 = packed + static_cast<ulong>(r0) * packed_stride;
    const uint* p1 = packed + static_cast<ulong>(r1) * packed_stride;
    const bf16_t* s0 = scales + static_cast<ulong>(r0) * num_groups;
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * num_groups;
    const bf16_t* z0 = q_biases + static_cast<ulong>(r0) * num_groups;
    const bf16_t* z1 = q_biases + static_cast<ulong>(r1) * num_groups;

    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint g_sub = lane >> 2;
    const uint w_sub = lane & 3u;
    for (uint g = g_sub; g < num_groups; g += 8u) {
        const uint w_idx = (g << 2) + w_sub;
        const uint k_idx = w_idx << 3;
        const uint u0 = __ldg(p0 + w_idx);
        const uint u1 = __ldg(p1 + w_idx);
        const float sc0 = bf16_to_f32(__ldg(s0 + g)), zb0 = bf16_to_f32(__ldg(z0 + g));
        const float sc1 = bf16_to_f32(__ldg(s1 + g)), zb1 = bf16_to_f32(__ldg(z1 + g));
        const float w0_0 = fmaf(float(u0 & 0xFu), sc0, zb0), w0_1 = fmaf(float((u0 >> 4) & 0xFu), sc0, zb0);
        const float w0_2 = fmaf(float((u0 >> 8) & 0xFu), sc0, zb0), w0_3 = fmaf(float((u0 >> 12) & 0xFu), sc0, zb0);
        const float w0_4 = fmaf(float((u0 >> 16) & 0xFu), sc0, zb0), w0_5 = fmaf(float((u0 >> 20) & 0xFu), sc0, zb0);
        const float w0_6 = fmaf(float((u0 >> 24) & 0xFu), sc0, zb0), w0_7 = fmaf(float(u0 >> 28), sc0, zb0);
        const float w1_0 = fmaf(float(u1 & 0xFu), sc1, zb1), w1_1 = fmaf(float((u1 >> 4) & 0xFu), sc1, zb1);
        const float w1_2 = fmaf(float((u1 >> 8) & 0xFu), sc1, zb1), w1_3 = fmaf(float((u1 >> 12) & 0xFu), sc1, zb1);
        const float w1_4 = fmaf(float((u1 >> 16) & 0xFu), sc1, zb1), w1_5 = fmaf(float((u1 >> 20) & 0xFu), sc1, zb1);
        const float w1_6 = fmaf(float((u1 >> 24) & 0xFu), sc1, zb1), w1_7 = fmaf(float(u1 >> 28), sc1, zb1);
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<ulong>(m) * k_dim + k_idx));
            const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
            const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
            const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
            const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
            acc0[m] += fmaf(x0, w0_0, fmaf(x1, w0_1, fmaf(x2, w0_2, fmaf(x3, w0_3, fmaf(x4, w0_4, fmaf(x5, w0_5, fmaf(x6, w0_6, x7 * w0_7)))))));
            acc1[m] += fmaf(x0, w1_0, fmaf(x1, w1_1, fmaf(x2, w1_2, fmaf(x3, w1_3, fmaf(x4, w1_4, fmaf(x5, w1_5, fmaf(x6, w1_6, x7 * w1_7)))))));
        }
    }
    const float bias0 = (has_bias != 0u) ? bf16_to_f32(bias[r0]) : 0.0f;
    const float bias1 = (has_bias != 0u) ? bf16_to_f32(bias[r1]) : 0.0f;
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        const float v0 = simd_sum(acc0[m]);
        const float v1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            const ulong yb = static_cast<ulong>(m) * n_dim;
            y[yb + row0] = f32_to_bf16(v0 + bias0);
            if (row0 + 1u < n_dim) y[yb + row0 + 1u] = f32_to_bf16(v1 + bias1);
        }
    }
}

#define DEFINE_QMV_MULTI_INT8(M) \
TENSA_KERNEL_BOUNDS(128, 4) qmv_m##M##_int8_g32_bf16( \
    TENSA_GRID_PARAM, const bf16_t* x, const signed char* w, const bf16_t* scales, \
    const bf16_t* bias, bf16_t* y, uint k_dim, uint n_dim, uint has_bias \
) { qmv_multi_int8_impl<M>(x, w, scales, bias, y, k_dim, n_dim, has_bias, threadgroup_position_in_grid().x); }

#define DEFINE_QMV_MULTI_INT4(M) \
TENSA_KERNEL_BOUNDS(128, 4) qmv_m##M##_int4_g32_bf16( \
    TENSA_GRID_PARAM, const bf16_t* x, const uint* packed, const bf16_t* scales, \
    const bf16_t* q_biases, const bf16_t* bias, bf16_t* y, uint k_dim, uint n_dim, uint has_bias \
) { qmv_multi_int4_impl<M>(x, packed, scales, q_biases, bias, y, k_dim, n_dim, has_bias, threadgroup_position_in_grid().x); }

DEFINE_QMV_MULTI_INT8(2)
DEFINE_QMV_MULTI_INT8(3)
DEFINE_QMV_MULTI_INT8(4)
DEFINE_QMV_MULTI_INT8(5)
DEFINE_QMV_MULTI_INT8(6)
DEFINE_QMV_MULTI_INT8(7)
DEFINE_QMV_MULTI_INT8(8)

DEFINE_QMV_MULTI_INT4(2)
DEFINE_QMV_MULTI_INT4(3)
DEFINE_QMV_MULTI_INT4(4)
DEFINE_QMV_MULTI_INT4(5)
DEFINE_QMV_MULTI_INT4(6)
DEFINE_QMV_MULTI_INT4(7)
DEFINE_QMV_MULTI_INT4(8)

#undef DEFINE_QMV_MULTI_INT8
#undef DEFINE_QMV_MULTI_INT4

/// SM80+ BF16 Tensor Core tiled `32x64x32` Group-32 symmetric INT8 QMM.
/// Grid: `(ceil(N / 64), ceil(M / 32), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 4) qmm_int8_g32_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const signed char* w,
    const bf16_t* scales,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;
    const uint num_groups = k_dim >> 5;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ ushort sA[BM * BK];
    __shared__ ushort sB[BN * BK];

    const uint warp_m = (sg >> 1) * 16u;
    const uint warp_n = (sg & 1u) * 32u;
    const uint g_l = lane >> 2;
    const uint t4 = lane & 3u;
    float c[4][4];
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) { c[ni][0] = 0.f; c[ni][1] = 0.f; c[ni][2] = 0.f; c[ni][3] = 0.f; }

    const uint r_load = tid >> 2;
    const uint c_load = (tid & 3u) << 3;
    const uint gr = row0 + r_load;

    for (uint grp = 0u; grp < num_groups; ++grp) {
        const uint k0 = grp << 5;
        for (uint i = 0u; i < 8u; ++i) {
            sA[r_load * BK + c_load + i] = (gr < m_dim) ? __ldg(x + static_cast<ulong>(gr) * k_dim + k0 + c_load + i) : 0u;
        }
        for (uint s = 0u; s < 2u; ++s) {
            const uint rb = r_load + s * 32u;
            const uint gc = col0 + rb;
            if (gc < n_dim) {
                const float sc = bf16_to_f32(__ldg(scales + static_cast<ulong>(gc) * num_groups + grp));
                const signed char* wp = w + static_cast<ulong>(gc) * k_dim + k0 + c_load;
                for (uint i = 0u; i < 8u; ++i) {
                    sB[rb * BK + c_load + i] = f32_to_bf16(static_cast<float>(__ldg(wp + i)) * sc);
                }
            } else {
                for (uint i = 0u; i < 8u; ++i) sB[rb * BK + c_load + i] = 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint ko = ks * 16u;
            const uint ar0 = warp_m + g_l, ar1 = warp_m + g_l + 8u;
            uint a_reg[4];
            a_reg[0] = static_cast<uint>(sA[ar0 * BK + ko + 2u * t4]) | (static_cast<uint>(sA[ar0 * BK + ko + 2u * t4 + 1u]) << 16);
            a_reg[1] = static_cast<uint>(sA[ar1 * BK + ko + 2u * t4]) | (static_cast<uint>(sA[ar1 * BK + ko + 2u * t4 + 1u]) << 16);
            a_reg[2] = static_cast<uint>(sA[ar0 * BK + ko + 8u + 2u * t4]) | (static_cast<uint>(sA[ar0 * BK + ko + 8u + 2u * t4 + 1u]) << 16);
            a_reg[3] = static_cast<uint>(sA[ar1 * BK + ko + 8u + 2u * t4]) | (static_cast<uint>(sA[ar1 * BK + ko + 8u + 2u * t4 + 1u]) << 16);
#pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint br = warp_n + ni * 8u + g_l;
                uint b_reg[2];
                b_reg[0] = static_cast<uint>(sB[br * BK + ko + 2u * t4]) | (static_cast<uint>(sB[br * BK + ko + 2u * t4 + 1u]) << 16);
                b_reg[1] = static_cast<uint>(sB[br * BK + ko + 8u + 2u * t4]) | (static_cast<uint>(sB[br * BK + ko + 8u + 2u * t4 + 1u]) << 16);
                tensa_mma_m16n8k16_bf16(c[ni], a_reg, b_reg, c[ni]);
            }
        }
        __syncthreads();
    }

    const uint gm0 = row0 + warp_m + g_l, gm1 = gm0 + 8u;
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint gn0 = col0 + warp_n + ni * 8u + 2u * t4, gn1 = gn0 + 1u;
        const float b0 = (has_bias != 0u && gn0 < n_dim) ? bf16_to_f32(bias[gn0]) : 0.f;
        const float b1 = (has_bias != 0u && gn1 < n_dim) ? bf16_to_f32(bias[gn1]) : 0.f;
        if (gm0 < m_dim && gn0 < n_dim) y[static_cast<ulong>(gm0) * n_dim + gn0] = f32_to_bf16(c[ni][0] + b0);
        if (gm0 < m_dim && gn1 < n_dim) y[static_cast<ulong>(gm0) * n_dim + gn1] = f32_to_bf16(c[ni][1] + b1);
        if (gm1 < m_dim && gn0 < n_dim) y[static_cast<ulong>(gm1) * n_dim + gn0] = f32_to_bf16(c[ni][2] + b0);
        if (gm1 < m_dim && gn1 < n_dim) y[static_cast<ulong>(gm1) * n_dim + gn1] = f32_to_bf16(c[ni][3] + b1);
    }
#else
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint gr = row0 + idx / BN, gc = col0 + idx % BN;
        if (gr >= m_dim || gc >= n_dim) continue;
        float acc = (has_bias != 0u) ? bf16_to_f32(bias[gc]) : 0.f;
        for (uint g = 0u; g < num_groups; ++g) {
            const float sc = bf16_to_f32(scales[static_cast<ulong>(gc) * num_groups + g]);
            for (uint kk = 0u; kk < 32u; ++kk) {
                const uint k = (g << 5) + kk;
                acc = fmaf(bf16_to_f32(x[static_cast<ulong>(gr) * k_dim + k]), static_cast<float>(w[static_cast<ulong>(gc) * k_dim + k]) * sc, acc);
            }
        }
        y[static_cast<ulong>(gr) * n_dim + gc] = f32_to_bf16(acc);
    }
#endif
}

/// SM80+ BF16 Tensor Core tiled `32x64x32` Group-32 affine INT4 QMM.
/// Grid: `(ceil(N / 64), ceil(M / 32), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 4) qmm_int4_g32_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uint* packed,
    const bf16_t* scales,
    const bf16_t* q_biases,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;
    const uint num_groups = k_dim >> 5;
    const uint packed_stride = k_dim >> 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ ushort sA[BM * BK];
    __shared__ ushort sB[BN * BK];

    const uint warp_m = (sg >> 1) * 16u;
    const uint warp_n = (sg & 1u) * 32u;
    const uint g_l = lane >> 2;
    const uint t4 = lane & 3u;
    float c[4][4];
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) { c[ni][0] = 0.f; c[ni][1] = 0.f; c[ni][2] = 0.f; c[ni][3] = 0.f; }

    const uint r_load = tid >> 2;
    const uint w_sub = tid & 3u;
    const uint c_load = w_sub << 3;
    const uint gr = row0 + r_load;

    for (uint grp = 0u; grp < num_groups; ++grp) {
        const uint k0 = grp << 5;
        for (uint i = 0u; i < 8u; ++i) {
            sA[r_load * BK + c_load + i] = (gr < m_dim) ? __ldg(x + static_cast<ulong>(gr) * k_dim + k0 + c_load + i) : 0u;
        }
        for (uint s = 0u; s < 2u; ++s) {
            const uint rb = r_load + s * 32u;
            const uint gc = col0 + rb;
            if (gc < n_dim) {
                const float sc = bf16_to_f32(__ldg(scales + static_cast<ulong>(gc) * num_groups + grp));
                const float qb = bf16_to_f32(__ldg(q_biases + static_cast<ulong>(gc) * num_groups + grp));
                const uint u = __ldg(packed + static_cast<ulong>(gc) * packed_stride + (grp << 2) + w_sub);
                for (uint i = 0u; i < 8u; ++i) {
                    const uint q = (u >> (i * 4u)) & 0xFu;
                    sB[rb * BK + c_load + i] = f32_to_bf16(fmaf(static_cast<float>(q), sc, qb));
                }
            } else {
                for (uint i = 0u; i < 8u; ++i) sB[rb * BK + c_load + i] = 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint ko = ks * 16u;
            const uint ar0 = warp_m + g_l, ar1 = warp_m + g_l + 8u;
            uint a_reg[4];
            a_reg[0] = static_cast<uint>(sA[ar0 * BK + ko + 2u * t4]) | (static_cast<uint>(sA[ar0 * BK + ko + 2u * t4 + 1u]) << 16);
            a_reg[1] = static_cast<uint>(sA[ar1 * BK + ko + 2u * t4]) | (static_cast<uint>(sA[ar1 * BK + ko + 2u * t4 + 1u]) << 16);
            a_reg[2] = static_cast<uint>(sA[ar0 * BK + ko + 8u + 2u * t4]) | (static_cast<uint>(sA[ar0 * BK + ko + 8u + 2u * t4 + 1u]) << 16);
            a_reg[3] = static_cast<uint>(sA[ar1 * BK + ko + 8u + 2u * t4]) | (static_cast<uint>(sA[ar1 * BK + ko + 8u + 2u * t4 + 1u]) << 16);
#pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint br = warp_n + ni * 8u + g_l;
                uint b_reg[2];
                b_reg[0] = static_cast<uint>(sB[br * BK + ko + 2u * t4]) | (static_cast<uint>(sB[br * BK + ko + 2u * t4 + 1u]) << 16);
                b_reg[1] = static_cast<uint>(sB[br * BK + ko + 8u + 2u * t4]) | (static_cast<uint>(sB[br * BK + ko + 8u + 2u * t4 + 1u]) << 16);
                tensa_mma_m16n8k16_bf16(c[ni], a_reg, b_reg, c[ni]);
            }
        }
        __syncthreads();
    }

    const uint gm0 = row0 + warp_m + g_l, gm1 = gm0 + 8u;
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint gn0 = col0 + warp_n + ni * 8u + 2u * t4, gn1 = gn0 + 1u;
        const float b0 = (has_bias != 0u && gn0 < n_dim) ? bf16_to_f32(bias[gn0]) : 0.f;
        const float b1 = (has_bias != 0u && gn1 < n_dim) ? bf16_to_f32(bias[gn1]) : 0.f;
        if (gm0 < m_dim && gn0 < n_dim) y[static_cast<ulong>(gm0) * n_dim + gn0] = f32_to_bf16(c[ni][0] + b0);
        if (gm0 < m_dim && gn1 < n_dim) y[static_cast<ulong>(gm0) * n_dim + gn1] = f32_to_bf16(c[ni][1] + b1);
        if (gm1 < m_dim && gn0 < n_dim) y[static_cast<ulong>(gm1) * n_dim + gn0] = f32_to_bf16(c[ni][2] + b0);
        if (gm1 < m_dim && gn1 < n_dim) y[static_cast<ulong>(gm1) * n_dim + gn1] = f32_to_bf16(c[ni][3] + b1);
    }
#else
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint gr = row0 + idx / BN, gc = col0 + idx % BN;
        if (gr >= m_dim || gc >= n_dim) continue;
        float acc = (has_bias != 0u) ? bf16_to_f32(bias[gc]) : 0.f;
        for (uint g = 0u; g < num_groups; ++g) {
            const float sc = bf16_to_f32(scales[static_cast<ulong>(gc) * num_groups + g]);
            const float qb = bf16_to_f32(q_biases[static_cast<ulong>(gc) * num_groups + g]);
            for (uint kk = 0u; kk < 32u; ++kk) {
                const uint u = packed[static_cast<ulong>(gc) * packed_stride + (g << 2) + (kk >> 3)];
                const uint q = (u >> ((kk & 7u) << 2)) & 0xFu;
                acc = fmaf(bf16_to_f32(x[static_cast<ulong>(gr) * k_dim + (g << 5) + kk]), fmaf(static_cast<float>(q), sc, qb), acc);
            }
        }
        y[static_cast<ulong>(gr) * n_dim + gc] = f32_to_bf16(acc);
    }
#endif
}

TENSA_KERNEL embed_lookup_int4_g32_bf16(
    TENSA_GRID_PARAM,
    const uint* packed,
    const bf16_t* scales,
    const bf16_t* q_biases,
    const uint* token_ids,
    bf16_t* out,
    uint seq_len,
    uint hidden_size,
    uint vocab_size
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint l = gid.y;
    if (d >= hidden_size || l >= seq_len) return;
    const uint tok = token_ids[l];
    bf16_t val = 0u;
    if (tok < vocab_size) {
        const uint packed_stride = hidden_size >> 3;
        const uint num_groups = hidden_size >> 5;
        const uint g = d >> 5;
        const uint w_idx = d >> 3;
        const uint shift = (d & 7u) << 2;
        const uint q = (__ldg(packed + static_cast<ulong>(tok) * packed_stride + w_idx) >> shift) & 0xFu;
        const ulong m_idx = static_cast<ulong>(tok) * num_groups + g;
        const float sc = bf16_to_f32(__ldg(scales + m_idx));
        const float qb = bf16_to_f32(__ldg(q_biases + m_idx));
        val = f32_to_bf16(fmaf(static_cast<float>(q), sc, qb));
    }
    out[static_cast<ulong>(l) * hidden_size + d] = val;
}

// Scatters src[num_rows, dim] into dst[num_rows, num_taps * dim] at column tap_slot * dim.
TENSA_KERNEL scatter_tap_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint num_rows,
    uint dim,
    uint tap_slot,
    uint num_taps
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    const ulong dst_stride = static_cast<ulong>(num_taps) * static_cast<ulong>(dim);
    dst[static_cast<ulong>(r) * dst_stride + static_cast<ulong>(tap_slot) * dim + d] =
        src[static_cast<ulong>(r) * dim + d];
}
