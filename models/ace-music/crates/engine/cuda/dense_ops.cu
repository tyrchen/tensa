#include "common.cuh"

// ============================================================================
// ACE-Music Unique Model-Specific Dense & Norm CUDA Kernels
// (All BF16 GEMV/GEMM/TensorCore, MLX-affine INT8/INT4 QMV/QMM/TC, BF16/INT4
//  embedding lookups, plain RMSNorm, plain Add+RMSNorm, SwiGLU, Add, and
//  BF16<->F32 casts are shared via `tensa-ops` `SharedBf16Ops` /
//  `SharedOpsLibrary`.)
// ============================================================================

namespace ace_dense_detail {

__device__ __forceinline__ float safe_silu(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + expf(-x)));
}

}  // namespace ace_dense_detail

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

// Fused residual add + Qwen3.5 zero-centered RMSNorm.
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
