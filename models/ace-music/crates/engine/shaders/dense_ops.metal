#include <metal_stdlib>
using namespace metal;

// ============================================================================
// ACE-Music Unique Model-Specific Dense & Norm Kernels (`clade:DES-438`).
// (All BF16 GEMV/GEMM/NAX, MLX-affine INT8/INT4 QMV/QMM/NAX, BF16/INT4
//  embedding lookups, plain RMSNorm, plain Add+RMSNorm, SwiGLU, Add, and
//  BF16<->F32 casts are shared via `tensa-ops` `SharedBf16Ops` /
//  `SharedOpsLibrary`.)
// ============================================================================

inline float safe_silu(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + exp(-x)));
}

/// Qwen3.5 zero-centered RMSNorm (`(1.0 + weight) * x / sqrt(mean(x^2) + eps)`), FP32 reduction.
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_offset_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tgid >= num_rows) return;
    threadgroup float shared_sum[8];

    ulong base = (ulong)tgid * (ulong)dim;
    float partial = 0.0f;
    for (uint d = tid; d < dim; d += tg_size) {
        float v = float(x[base + d]);
        partial = fma(v, v, partial);
    }
    float sg = simd_sum(partial);
    uint simd_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_sum[0];
    for (uint d = tid; d < dim; d += tg_size) {
        float xv = float(x[base + d]);
        float wv = 1.0f + float(weight[d]);
        y[base + d] = bfloat(xv * inv_rms * wv);
    }
}

/// GDN gated output RMSNorm (`Qwen35RMSNormGated`, `clade:RES-186`):
/// Uses PLAIN `weight` (NO `+1`), multiplies by FP32 `SiLU(z)`.
/// `x` and `z` have shape `[num_rows, head_dim]` (where `num_rows = seq_len * num_v_heads`).
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void rmsnorm_gated_bf16(
    device const float* x_f32 [[buffer(0)]],
    device const bfloat* z_bf16 [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tgid >= num_rows) return;
    threadgroup float shared_sum[4];

    ulong base = (ulong)tgid * (ulong)head_dim;
    float partial = 0.0f;
    for (uint d = tid; d < head_dim; d += tg_size) {
        float v = x_f32[base + d];
        partial = fma(v, v, partial);
    }
    float sg = simd_sum(partial);
    uint simd_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrt(total / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_sum[0];
    for (uint d = tid; d < head_dim; d += tg_size) {
        float xv = x_f32[base + d];
        float zv = float(z_bf16[base + d]);
        float silu_z = safe_silu(zv);
        float normed = xv * inv_rms * float(weight[d]);
        y[base + d] = bfloat(normed * silu_z);
    }
}

/// Per-column FP32 scaling of BF16 rows: `out[r, d] = bfloat(float(x[r, d]) * scale[d])`.
/// Safe in-place (`x == out`).
/// Grid: `(dim, num_rows, 1)`.
kernel void scale_rows_bf16_by_f32(
    device const bfloat* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    ulong idx = (ulong)r * (ulong)dim + (ulong)d;
    out[idx] = bfloat(float(x[idx]) * scale[d]);
}

/// Looped Qwen3.5 boundary orthogonal injection (`clade:RES-186`):
/// Given `state[M, D]` (BF16), `write[M, D]` (BF16), and precomputed `decay[D]` (FP32):
///   `r = state * decay` (FP32)
///   if `use_ortho != 0`:
///     `alpha = dot(r, write) / (dot(write, write) + ortho_eps)`
///     `r = r - alpha * write`
///   `out = bfloat(r + write)`
static inline void loop_ortho_inject_bf16_core(
    device const bfloat* state_table,
    device const bfloat* write_buf,
    device const float* decay,
    device bfloat* out,
    uint pos_off,
    uint num_rows,
    uint dim,
    float ortho_eps,
    uint use_ortho,
    uint tgid,
    uint tid,
    uint tg_size,
    threadgroup float* sh_rw,
    threadgroup float* sh_ww
) {
    if (tgid >= num_rows) return;
    ulong st_base = (ulong)(pos_off + tgid) * (ulong)dim;
    ulong base = (ulong)tgid * (ulong)dim;
    float alpha = 0.0f;

    if (use_ortho != 0u) {
        float partial_rw = 0.0f;
        float partial_ww = 0.0f;
        for (uint d = tid; d < dim; d += tg_size) {
            float r = float(state_table[st_base + d]) * decay[d];
            float w = float(write_buf[base + d]);
            partial_rw = fma(r, w, partial_rw);
            partial_ww = fma(w, w, partial_ww);
        }
        float sg_rw = simd_sum(partial_rw);
        float sg_ww = simd_sum(partial_ww);
        uint simd_id = tid >> 5;
        uint lane = tid & 31u;
        if (lane == 0u) {
            sh_rw[simd_id] = sg_rw;
            sh_ww[simd_id] = sg_ww;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint num_sg = (tg_size + 31u) >> 5;
        if (simd_id == 0u) {
            float v_rw = (lane < num_sg) ? sh_rw[lane] : 0.0f;
            float v_ww = (lane < num_sg) ? sh_ww[lane] : 0.0f;
            float tot_rw = simd_sum(v_rw);
            float tot_ww = simd_sum(v_ww);
            if (lane == 0u) {
                sh_rw[0] = tot_rw / (tot_ww + ortho_eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        alpha = sh_rw[0];
    }

    for (uint d = tid; d < dim; d += tg_size) {
        float r = float(state_table[st_base + d]) * decay[d];
        float w = float(write_buf[base + d]);
        float res = (use_ortho != 0u) ? (r - alpha * w) : r;
        out[base + d] = bfloat(res + w);
    }
}

/// Grid: `(M, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void loop_ortho_inject_bf16(
    device const bfloat* state [[buffer(0)]],
    device const bfloat* write_buf [[buffer(1)]],
    device const float* decay [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant float& ortho_eps [[buffer(6)]],
    constant uint& use_ortho [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sh_rw[8];
    threadgroup float sh_ww[8];
    loop_ortho_inject_bf16_core(
        state, write_buf, decay, out, 0u, num_rows, dim, ortho_eps, use_ortho,
        tgid, tid, tg_size, sh_rw, sh_ww
    );
}

/// Graph-invariant Looped Qwen3.5 boundary orthogonal injection reading `pos_offset` from device
/// buffer `pos_dev[0]` so `initial_state` is passed at constant base offset 0.
kernel void loop_ortho_inject_devpos_bf16(
    device const bfloat* state_table [[buffer(0)]],
    device const bfloat* write_buf [[buffer(1)]],
    device const float* decay [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device const uint* pos_dev [[buffer(4)]],
    constant uint& num_rows [[buffer(5)]],
    constant uint& dim [[buffer(6)]],
    constant float& ortho_eps [[buffer(7)]],
    constant uint& use_ortho [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sh_rw[8];
    threadgroup float sh_ww[8];
    loop_ortho_inject_bf16_core(
        state_table, write_buf, decay, out, pos_dev[0], num_rows, dim, ortho_eps, use_ortho,
        tgid, tid, tg_size, sh_rw, sh_ww
    );
}

/// Fused residual add + Qwen3.5 zero-centered RMSNorm:
///   `res_out = a + b`
///   `norm_out = (1.0 + weight) * res_out / sqrt(mean(res_out^2) + eps)`
/// Safe when `res_out == a`.
/// Grid: `(num_rows, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void add_rmsnorm_offset_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device bfloat* res_out [[buffer(3)]],
    device bfloat* norm_out [[buffer(4)]],
    constant uint& num_rows [[buffer(5)]],
    constant uint& dim [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tgid >= num_rows) return;
    threadgroup float shared_sum[8];

    ulong base = (ulong)tgid * (ulong)dim;
    float partial = 0.0f;
    if ((dim & 3u) == 0u) {
        uint d4 = dim >> 2;
        for (uint i = tid; i < d4; i += tg_size) {
            uint off = i << 2;
            float4 av = float4(*reinterpret_cast<device const bfloat4*>(a + base + off));
            float4 bv = float4(*reinterpret_cast<device const bfloat4*>(b + base + off));
            bfloat4 rv_bf = bfloat4(av + bv);
            *reinterpret_cast<device bfloat4*>(res_out + base + off) = rv_bf;
            float4 rv = float4(rv_bf);
            partial += dot(rv, rv);
        }
    } else {
        for (uint d = tid; d < dim; d += tg_size) {
            bfloat rv_bf = bfloat(float(a[base + d]) + float(b[base + d]));
            res_out[base + d] = rv_bf;
            float rv = float(rv_bf);
            partial = fma(rv, rv, partial);
        }
    }

    float sg = simd_sum(partial);
    uint simd_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_sum[0];
    if ((dim & 3u) == 0u) {
        uint d4 = dim >> 2;
        for (uint i = tid; i < d4; i += tg_size) {
            uint off = i << 2;
            float4 rv = float4(*reinterpret_cast<device const bfloat4*>(res_out + base + off));
            float4 wv = float4(1.0f) + float4(*reinterpret_cast<device const bfloat4*>(weight + off));
            *reinterpret_cast<device bfloat4*>(norm_out + base + off) = bfloat4(rv * inv_rms * wv);
        }
    } else {
        for (uint d = tid; d < dim; d += tg_size) {
            float rv = float(res_out[base + d]);
            float wv = 1.0f + float(weight[d]);
            norm_out[base + d] = bfloat(rv * inv_rms * wv);
        }
    }
}

/// Scatters one tapped hidden state `src[num_rows, dim]` into concatenated buffer
/// `dst[num_rows, num_taps * dim]` at column slot `tap_slot * dim`.
/// Grid: `(dim, num_rows, 1)`.
kernel void scatter_tap_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& num_rows [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& tap_slot [[buffer(4)]],
    constant uint& num_taps [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    ulong dst_stride = (ulong)num_taps * (ulong)dim;
    dst[(ulong)r * dst_stride + (ulong)tap_slot * (ulong)dim + (ulong)d] =
        src[(ulong)r * (ulong)dim + (ulong)d];
}
