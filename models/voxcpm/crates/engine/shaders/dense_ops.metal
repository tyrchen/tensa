#include "tensa_bf16_compat.h"

kernel void fsq_tanh_round_bf16(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* out [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    // Clamp to [-20, 20] before tanh: tanh(+-20) == +-1.0f in IEEE FP32, avoiding inf/inf = NaN
    // under -ffast-math when |x| > 44.36.
    float v = clamp(bf16_to_f32(x[gid]), -20.0f, 20.0f);
    float h = precise::tanh(v);
    float q = rint(h * scale) / scale;
    out[gid] = f32_to_bf16(q);
}


kernel void masked_blend_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device const float* mask_a [[buffer(2)]],
    device const float* mask_b [[buffer(3)]],
    device bf16_t* dst [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cols || gid.y >= rows) return;
    ulong idx = (ulong)gid.y * (ulong)cols + (ulong)gid.x;
    float va = bf16_to_f32(a[idx]) * mask_a[gid.y];
    float vb = bf16_to_f32(b[idx]) * mask_b[gid.y];
    dst[idx] = f32_to_bf16(va + vb);
}

/// Row-wise mask scale: dst[r, c] = mask[r] * a[r, c].
kernel void mask_rows_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cols || gid.y >= rows) return;
    ulong idx = (ulong)gid.y * (ulong)cols + (ulong)gid.x;
    dst[idx] = f32_to_bf16(bf16_to_f32(a[idx]) * mask[gid.y]);
}

/// Concatenates A[rows, d1] and B[rows, d2] along the last dimension -> dst[rows, d1 + d2].
kernel void concat_last_dim_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& d1 [[buffer(4)]],
    constant uint& d2 [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint total = d1 + d2;
    if (gid.x >= total || gid.y >= rows) return;
    ulong dst_idx = (ulong)gid.y * (ulong)total + (ulong)gid.x;
    if (gid.x < d1) {
        dst[dst_idx] = a[(ulong)gid.y * (ulong)d1 + (ulong)gid.x];
    } else {
        dst[dst_idx] = b[(ulong)gid.y * (ulong)d2 + (ulong)(gid.x - d1)];
    }
}

/// Prepends `cls[H]` token to each of `B` sequences of `P` tokens: `[B, P, H] -> [B, P+1, H]`.
kernel void prepend_cls_token_bf16(
    device const bf16_t* cls_tok [[buffer(0)]],
    device const bf16_t* body [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& body_len [[buffer(4)]],
    constant uint& hidden [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint pos = gid.y;
    uint b = gid.z;
    uint out_len = body_len + 1;
    if (h >= hidden || pos >= out_len || b >= batch) return;
    ulong out_idx = ((ulong)b * (ulong)out_len + (ulong)pos) * (ulong)hidden + (ulong)h;
    if (pos == 0) {
        dst[out_idx] = cls_tok[h];
    } else {
        ulong in_idx = ((ulong)b * (ulong)body_len + (ulong)(pos - 1)) * (ulong)hidden + (ulong)h;
        dst[out_idx] = body[in_idx];
    }
}

/// Extracts position `pos_idx` from each batch item: `[B, L, H] -> [B, H]`.
kernel void gather_seq_pos_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    constant uint& pos_idx [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= hidden || b >= batch) return;
    dst[(ulong)b * (ulong)hidden + (ulong)h] =
        src[((ulong)b * (ulong)seq_len + (ulong)pos_idx) * (ulong)hidden + (ulong)h];
}

/// Casts F32 to BF16.

kernel void transpose_3d_12_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& d1 [[buffer(3)]],
    constant uint& d2 [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (j >= d2 || i >= d1 || b >= batch) return;
    ulong src_idx = ((ulong)b * (ulong)d1 + (ulong)i) * (ulong)d2 + (ulong)j;
    ulong dst_idx = ((ulong)b * (ulong)d2 + (ulong)j) * (ulong)d1 + (ulong)i;
    dst[dst_idx] = src[src_idx];
}

/// F32 Euler step: `x[i] = x[i] - dt * v[i]`.
kernel void f32_euler_step(
    device float* x [[buffer(0)]],
    device const float* v [[buffer(1)]],
    constant float& dt [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    x[gid] = fma(-dt, v[gid], x[gid]);
}

/// F32 CFG-Zero* (or standard CFG) + Euler step fused into a single pass per batch item.
/// `pos` and `neg` are `[B, count_per_batch]` in BF16 (directly from DiT out_proj).
/// `x` is `[B, count_per_batch]` in F32, updated in-place: `x -= dt * guided`.
/// Grid: (B, 1, 1), Threadgroup: (256, 1, 1).
kernel void cfm_cfg_euler_step(
    device float* x [[buffer(0)]],
    device const bf16_t* pos [[buffer(1)]],
    device const bf16_t* neg [[buffer(2)]],
    constant uint& count_per_batch [[buffer(3)]],
    constant float& cfg_value [[buffer(4)]],
    constant float& dt [[buffer(5)]],
    constant uint& use_cfg_zero_star [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float p_dot[8];
    threadgroup float p_sq[8];

    device float* xb = x + (ulong)b * (ulong)count_per_batch;
    device const bf16_t* pb = pos + (ulong)b * (ulong)count_per_batch;
    device const bf16_t* nb = neg + (ulong)b * (ulong)count_per_batch;

    float st_star = 1.0f;
    if (use_cfg_zero_star != 0) {
        float d = 0.0f;
        float sq = 0.0f;
        for (uint i = tid; i < count_per_batch; i += tg_size) {
            float pv = bf16_to_f32(pb[i]);
            float nv = bf16_to_f32(nb[i]);
            d = fma(pv, nv, d);
            sq = fma(nv, nv, sq);
        }
        d = simd_sum(d);
        sq = simd_sum(sq);
        uint sg = tid / 32;
        uint lane = tid % 32;
        if (lane == 0) {
            p_dot[sg] = d;
            p_sq[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint num_sg = (tg_size + 31) / 32;
        if (tid == 0) {
            float tot_d = 0.0f;
            float tot_sq = 0.0f;
            for (uint s = 0; s < num_sg; ++s) {
                tot_d += p_dot[s];
                tot_sq += p_sq[s];
            }
            p_dot[0] = tot_d / (tot_sq + 1e-8f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        st_star = p_dot[0];
    }

    for (uint i = tid; i < count_per_batch; i += tg_size) {
        float pv = bf16_to_f32(pb[i]);
        float nv = bf16_to_f32(nb[i]) * st_star;
        float guided = fma(cfg_value, pv - nv, nv);
        xb[i] = fma(-dt, guided, xb[i]);
    }
}

/// Assembles `LocDiT V2` input sequence `[B, num_mu + 1 + prefix_len + x_len, H]` in BF16:
/// - For `b == 0` (positive / single branch): `[mu[0..num_mu], t_comb, cond[0..prefix], x[0..x_len]]`
/// - For `b == 1` (CFG negative branch):      `[0..0,          t_comb, cond[0..prefix], x[0..x_len]]`
/// Grid: `(H, total_seq, B)`.
kernel void assemble_dit_tokens_bf16(
    device const bf16_t* mu [[buffer(0)]],
    device const bf16_t* t_comb [[buffer(1)]],
    device const bf16_t* cond_proj [[buffer(2)]],
    device const bf16_t* x_proj [[buffer(3)]],
    device bf16_t* dst [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& num_mu [[buffer(6)]],
    constant uint& prefix_len [[buffer(7)]],
    constant uint& x_len [[buffer(8)]],
    constant uint& hidden [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint pos = gid.y;
    uint b = gid.z;
    uint total = num_mu + 1 + prefix_len + x_len;
    if (h >= hidden || pos >= total || b >= batch) return;

    ulong out_idx = ((ulong)b * (ulong)total + (ulong)pos) * (ulong)hidden + (ulong)h;
    if (pos < num_mu) {
        dst[out_idx] = (b == 0) ? mu[(ulong)pos * (ulong)hidden + (ulong)h] : f32_to_bf16(0.0f);
    } else if (pos == num_mu) {
        dst[out_idx] = t_comb[h];
    } else if (pos < num_mu + 1 + prefix_len) {
        uint p = pos - (num_mu + 1);
        dst[out_idx] = cond_proj[(ulong)p * (ulong)hidden + (ulong)h];
    } else {
        uint p = pos - (num_mu + 1 + prefix_len);
        dst[out_idx] = x_proj[(ulong)p * (ulong)hidden + (ulong)h];
    }
}

/// Slices trailing positions `[start_pos .. start_pos + take_len)` from each batch item of
/// `src[B, seq_len, H]` -> `dst[B, take_len, H]`.
/// Grid: `(H, take_len, B)`.
kernel void slice_seq_tail_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& start_pos [[buffer(4)]],
    constant uint& take_len [[buffer(5)]],
    constant uint& hidden [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint p = gid.y;
    uint b = gid.z;
    if (h >= hidden || p >= take_len || b >= batch) return;
    ulong src_idx = ((ulong)b * (ulong)seq_len + (ulong)(start_pos + p)) * (ulong)hidden + (ulong)h;
    ulong dst_idx = ((ulong)b * (ulong)take_len + (ulong)p) * (ulong)hidden + (ulong)h;
    dst[dst_idx] = src[src_idx];
}

/// Elementwise BF16 buffer copy (`dst[i] = src[i]`) keeping host buffer pointers invariant for
/// single-variant CUDA Graph capture (avoids period-2 ping-pong buffer swaps).
/// Grid: `(count, 1, 1)`.
kernel void copy_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = src[gid];
}
