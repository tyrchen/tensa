#include "common.cuh"

// ============================================================================
// VoxCPM2 Model-Specific BF16 & CFM Euler CUDA Kernels
// (Core BF16 GEMV/GEMM/TensorCore, QMV/QMM, Embed, RMSNorm, SwiGLU, SiLU,
//  AddScaled, F32<->BF16 kernels are shared via `tensa-ops` `SharedBf16Ops`.)
// ============================================================================

TENSA_KERNEL fsq_tanh_round_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* out,
    float scale,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    // Clamp to [-20, 20] before tanh: tanh(+-20) == +-1.0f in IEEE FP32, avoiding inf/inf = NaN.
    const float v = fminf(fmaxf(bf16_to_f32(x[gid]), -20.0f), 20.0f);
    const float h = tanhf(v);
    const float q = rintf(h * scale) / scale;
    out[gid] = f32_to_bf16(q);
}

TENSA_KERNEL masked_blend_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    const float* mask_a,
    const float* mask_b,
    bf16_t* dst,
    uint rows,
    uint cols
) {
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= cols || gid.y >= rows) return;
    const ulong idx = static_cast<ulong>(gid.y) * static_cast<ulong>(cols) + static_cast<ulong>(gid.x);
    const float va = bf16_to_f32(a[idx]) * mask_a[gid.y];
    const float vb = bf16_to_f32(b[idx]) * mask_b[gid.y];
    dst[idx] = f32_to_bf16(va + vb);
}

/// Row-wise mask scale: dst[r, c] = mask[r] * a[r, c].
TENSA_KERNEL mask_rows_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const float* mask,
    bf16_t* dst,
    uint rows,
    uint cols
) {
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= cols || gid.y >= rows) return;
    const ulong idx = static_cast<ulong>(gid.y) * static_cast<ulong>(cols) + static_cast<ulong>(gid.x);
    dst[idx] = f32_to_bf16(bf16_to_f32(a[idx]) * mask[gid.y]);
}

/// Concatenates A[rows, d1] and B[rows, d2] along the last dimension -> dst[rows, d1 + d2].
TENSA_KERNEL concat_last_dim_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* dst,
    uint rows,
    uint d1,
    uint d2
) {
    const uint3 gid = thread_position_in_grid();
    const uint total = d1 + d2;
    if (gid.x >= total || gid.y >= rows) return;
    const ulong dst_idx = static_cast<ulong>(gid.y) * static_cast<ulong>(total) + static_cast<ulong>(gid.x);
    if (gid.x < d1) {
        dst[dst_idx] = a[static_cast<ulong>(gid.y) * static_cast<ulong>(d1) + static_cast<ulong>(gid.x)];
    } else {
        dst[dst_idx] = b[static_cast<ulong>(gid.y) * static_cast<ulong>(d2) + static_cast<ulong>(gid.x - d1)];
    }
}

/// Prepends `cls[H]` token to each of `B` sequences of `P` tokens: `[B, P, H] -> [B, P+1, H]`.
TENSA_KERNEL prepend_cls_token_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* cls_tok,
    const bf16_t* body,
    bf16_t* dst,
    uint batch,
    uint body_len,
    uint hidden
) {
    const uint3 gid = thread_position_in_grid();
    const uint h = gid.x;
    const uint pos = gid.y;
    const uint b = gid.z;
    const uint out_len = body_len + 1u;
    if (h >= hidden || pos >= out_len || b >= batch) return;
    const ulong out_idx = (static_cast<ulong>(b) * static_cast<ulong>(out_len) + static_cast<ulong>(pos)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
    if (pos == 0u) {
        dst[out_idx] = cls_tok[h];
    } else {
        const ulong in_idx = (static_cast<ulong>(b) * static_cast<ulong>(body_len) + static_cast<ulong>(pos - 1u)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
        dst[out_idx] = body[in_idx];
    }
}

/// Extracts position `pos_idx` from each batch item: `[B, L, H] -> [B, H]`.
TENSA_KERNEL gather_seq_pos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint batch,
    uint seq_len,
    uint hidden,
    uint pos_idx
) {
    const uint3 gid = thread_position_in_grid();
    const uint h = gid.x;
    const uint b = gid.y;
    if (h >= hidden || b >= batch) return;
    dst[static_cast<ulong>(b) * static_cast<ulong>(hidden) + static_cast<ulong>(h)] =
        src[(static_cast<ulong>(b) * static_cast<ulong>(seq_len) + static_cast<ulong>(pos_idx)) * static_cast<ulong>(hidden) + static_cast<ulong>(h)];
}

TENSA_KERNEL transpose_3d_12_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint batch,
    uint d1,
    uint d2
) {
    const uint3 gid = thread_position_in_grid();
    const uint j = gid.x;
    const uint i = gid.y;
    const uint b = gid.z;
    if (j >= d2 || i >= d1 || b >= batch) return;
    const ulong src_idx = (static_cast<ulong>(b) * static_cast<ulong>(d1) + static_cast<ulong>(i)) * static_cast<ulong>(d2) + static_cast<ulong>(j);
    const ulong dst_idx = (static_cast<ulong>(b) * static_cast<ulong>(d2) + static_cast<ulong>(j)) * static_cast<ulong>(d1) + static_cast<ulong>(i);
    dst[dst_idx] = src[src_idx];
}

/// F32 Euler step: `x[i] = x[i] - dt * v[i]`.
TENSA_KERNEL f32_euler_step(
    TENSA_GRID_PARAM,
    float* x,
    const float* v,
    float dt,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    x[gid] = fmaf(-dt, v[gid], x[gid]);
}

/// F32 CFG-Zero* (or standard CFG) + Euler step fused into a single pass per batch item.
/// `pos` and `neg` are `[B, count_per_batch]` in BF16 (directly from DiT out_proj).
/// `x` is `[B, count_per_batch]` in F32, updated in-place: `x -= dt * guided`.
/// Grid: (B, 1, 1), Threadgroup: (256, 1, 1).
TENSA_KERNEL cfm_cfg_euler_step(
    TENSA_GRID_PARAM,
    float* x,
    const bf16_t* pos,
    const bf16_t* neg,
    uint count_per_batch,
    float cfg_value,
    float dt,
    uint use_cfg_zero_star
) {
    const uint b = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;

    __shared__ float p_dot[8];
    __shared__ float p_sq[8];

    float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(count_per_batch);
    const bf16_t* pb = pos + static_cast<ulong>(b) * static_cast<ulong>(count_per_batch);
    const bf16_t* nb = neg + static_cast<ulong>(b) * static_cast<ulong>(count_per_batch);

    float st_star = 1.0f;
    if (use_cfg_zero_star != 0u) {
        float d = 0.0f;
        float sq = 0.0f;
        for (uint i = tid; i < count_per_batch; i += tg_size) {
            const float pv = bf16_to_f32(pb[i]);
            const float nv = bf16_to_f32(nb[i]);
            d = fmaf(pv, nv, d);
            sq = fmaf(nv, nv, sq);
        }
        d = simd_sum(d);
        sq = simd_sum(sq);
        const uint sg = simdgroup_index_in_threadgroup();
        const uint lane = thread_index_in_simdgroup();
        if (lane == 0u) {
            p_dot[sg] = d;
            p_sq[sg] = sq;
        }
        __syncthreads();
        const uint num_sg = simdgroups_per_threadgroup();
        if (tid == 0u) {
            float tot_d = 0.0f;
            float tot_sq = 0.0f;
            for (uint s = 0; s < num_sg; ++s) {
                tot_d += p_dot[s];
                tot_sq += p_sq[s];
            }
            p_dot[0] = tot_d / (tot_sq + 1e-8f);
        }
        __syncthreads();
        st_star = p_dot[0];
    }

    for (uint i = tid; i < count_per_batch; i += tg_size) {
        const float pv = bf16_to_f32(pb[i]);
        const float nv = bf16_to_f32(nb[i]) * st_star;
        const float guided = fmaf(cfg_value, pv - nv, nv);
        xb[i] = fmaf(-dt, guided, xb[i]);
    }
}

/// Assembles `LocDiT V2` input sequence `[B, num_mu + 1 + prefix_len + x_len, H]` in BF16:
/// - For `b == 0` (positive / single branch): `[mu[0..num_mu], t_comb, cond[0..prefix], x[0..x_len]]`
/// - For `b == 1` (CFG negative branch):      `[0..0,          t_comb, cond[0..prefix], x[0..x_len]]`
/// Grid: `(H, total_seq, B)`.
TENSA_KERNEL assemble_dit_tokens_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* mu,
    const bf16_t* t_comb,
    const bf16_t* cond_proj,
    const bf16_t* x_proj,
    bf16_t* dst,
    uint batch,
    uint num_mu,
    uint prefix_len,
    uint x_len,
    uint hidden
) {
    const uint3 gid = thread_position_in_grid();
    const uint h = gid.x;
    const uint pos = gid.y;
    const uint b = gid.z;
    const uint total = num_mu + 1u + prefix_len + x_len;
    if (h >= hidden || pos >= total || b >= batch) return;

    const ulong out_idx = (static_cast<ulong>(b) * static_cast<ulong>(total) + static_cast<ulong>(pos)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
    if (pos < num_mu) {
        dst[out_idx] = (b == 0u) ? mu[static_cast<ulong>(pos) * static_cast<ulong>(hidden) + static_cast<ulong>(h)] : f32_to_bf16(0.0f);
    } else if (pos == num_mu) {
        dst[out_idx] = t_comb[h];
    } else if (pos < num_mu + 1u + prefix_len) {
        const uint p = pos - (num_mu + 1u);
        dst[out_idx] = cond_proj[static_cast<ulong>(p) * static_cast<ulong>(hidden) + static_cast<ulong>(h)];
    } else {
        const uint p = pos - (num_mu + 1u + prefix_len);
        dst[out_idx] = x_proj[static_cast<ulong>(p) * static_cast<ulong>(hidden) + static_cast<ulong>(h)];
    }
}

/// Slices trailing positions `[start_pos .. start_pos + take_len)` from each batch item of
/// `src[B, seq_len, H]` -> `dst[B, take_len, H]`.
/// Grid: `(H, take_len, B)`.
TENSA_KERNEL slice_seq_tail_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint batch,
    uint seq_len,
    uint start_pos,
    uint take_len,
    uint hidden
) {
    const uint3 gid = thread_position_in_grid();
    const uint h = gid.x;
    const uint p = gid.y;
    const uint b = gid.z;
    if (h >= hidden || p >= take_len || b >= batch) return;
    const ulong src_idx = (static_cast<ulong>(b) * static_cast<ulong>(seq_len) + static_cast<ulong>(start_pos + p)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
    const ulong dst_idx = (static_cast<ulong>(b) * static_cast<ulong>(take_len) + static_cast<ulong>(p)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
    dst[dst_idx] = src[src_idx];
}

/// Elementwise BF16 buffer copy (`dst[i] = src[i]`) keeping buffer addresses invariant for CUDA
/// Graph capture (eliminates period-2 ping-pong swaps).
TENSA_KERNEL copy_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = src[gid];
}
