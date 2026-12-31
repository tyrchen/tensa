// Shared backend-generic DiT / Diffusion Metal compute kernels (`clade:RFC-176`, `clade:DES-603`).
//
// Provides 4 fused primitives across Metal 2/3/4:
// - `adaln_modulate_bf16`: fused LayerNorm (affine-free) or RMSNorm + `(1 + scale) * norm(x) + shift`
// - `gated_residual_add_bf16`: fused AdaLN-Zero residual gate `out = residual + gate * x`
// - `rope_nd_bf16`: generalized 2D/3D Axial RoPE over `[T, H, D]` with `[T, 3]` i32 coordinates
// - `timestep_sinusoidal_embed_f32`: FLUX/DiT/diffusers cos/sin half-split sinusoidal embeddings

#include "tensa_bf16_compat.h"

struct AdaLnModulateParams {
    uint num_tokens;
    uint hidden_dim;
    uint broadcast_cond;
    uint use_rmsnorm;
    float eps;
    uint pad0;
};

struct GatedResidualAddParams {
    uint num_tokens;
    uint hidden_dim;
    uint broadcast_gate;
    uint pad0;
};

struct RopeNdParams {
    uint num_tokens;
    uint num_heads;
    uint head_dim;
    uint axis_d0;
    uint axis_d1;
    uint axis_d2;
    uint interleaved;
    float theta;
};

struct TimestepSinusoidalParams {
    uint batch_size;
    uint dim;
    float max_period;
    float time_scale;
};

// Fused affine-free LayerNorm or RMSNorm + AdaLN modulation:
//   y[t, d] = norm(x[t])[d] * (1.0 + scale[cond_idx, d]) + shift[cond_idx, d]
// Grid: (num_tokens, 1, 1), TG: (256, 1, 1). Safe for in-place `y == x`.
kernel void adaln_modulate_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* shift [[buffer(1)]],
    device const bf16_t* scale [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant AdaLnModulateParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.num_tokens || p.hidden_dim == 0u) return;

    threadgroup float partial[32];
    threadgroup float stats[2];

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_sg = (tg_size + 31u) >> 5u;
    uint d = p.hidden_dim;

    device const bf16_t* xr = x + ulong(row) * ulong(d);
    device bf16_t* yr = y + ulong(row) * ulong(d);

    float mean = 0.0f;
    float inv_std = 1.0f;

    if (p.use_rmsnorm != 0u) {
        float sum_sq = 0.0f;
        for (uint i = tid; i < d; i += tg_size) {
            float v = bf16_to_f32(xr[i]);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) partial[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < num_sg; ++s) total += partial[s];
            stats[1] = rsqrt(total / float(d) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_std = stats[1];
    } else {
        float sum = 0.0f;
        for (uint i = tid; i < d; i += tg_size) {
            sum += bf16_to_f32(xr[i]);
        }
        sum = simd_sum(sum);
        if (lane == 0u) partial[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < num_sg; ++s) total += partial[s];
            stats[0] = total / float(d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean = stats[0];

        float var_sum = 0.0f;
        for (uint i = tid; i < d; i += tg_size) {
            float diff = bf16_to_f32(xr[i]) - mean;
            var_sum = fma(diff, diff, var_sum);
        }
        var_sum = simd_sum(var_sum);
        if (lane == 0u) partial[sg] = var_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < num_sg; ++s) total += partial[s];
            stats[1] = rsqrt(total / float(d) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_std = stats[1];
    }

    ulong cond_row = (p.broadcast_cond != 0u) ? 0ul : ulong(row);
    device const bf16_t* sh = shift + cond_row * ulong(d);
    device const bf16_t* sc = scale + cond_row * ulong(d);

    for (uint i = tid; i < d; i += tg_size) {
        float norm_x = (bf16_to_f32(xr[i]) - mean) * inv_std;
        float out_v = fma(norm_x, 1.0f + bf16_to_f32(sc[i]), bf16_to_f32(sh[i]));
        yr[i] = f32_to_bf16(out_v);
    }
}

// Fused AdaLN-Zero residual gate:
//   out[t, d] = residual[t, d] + gate[cond_idx, d] * x[t, d]
// Grid: (num_tokens, 1, 1), TG: (256, 1, 1). Safe for in-place `out == residual` or `out == x`.
kernel void gated_residual_add_bf16(
    device const bf16_t* residual [[buffer(0)]],
    device const bf16_t* x [[buffer(1)]],
    device const bf16_t* gate [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant GatedResidualAddParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.num_tokens || p.hidden_dim == 0u) return;

    uint d = p.hidden_dim;
    ulong row_off = ulong(row) * ulong(d);
    ulong gate_off = (p.broadcast_gate != 0u) ? 0ul : row_off;

    device const bf16_t* rr = residual + row_off;
    device const bf16_t* xr = x + row_off;
    device const bf16_t* gr = gate + gate_off;
    device bf16_t* orow = out + row_off;

    for (uint i = tid; i < d; i += tg_size) {
        float v = fma(bf16_to_f32(gr[i]), bf16_to_f32(xr[i]), bf16_to_f32(rr[i]));
        orow[i] = f32_to_bf16(v);
    }
}

// Generalized 2D/3D Axial Rotary Position Embedding over `[T, H, D]` BF16 tensors.
// `pos_ids` is `[T, 3]` i32 `(t, h, w)`. Channels `[0 .. 2*(d0+d1+d2))` are rotated per-axis;
// remaining tail channels `[2*(d0+d1+d2) .. D)` are passed through unmodified.
// Grid: (ceil(H * (D / 2) / 64), T, 1), TG: (64, 1, 1). Safe for in-place `y == x`.
kernel void rope_nd_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const int* pos_ids [[buffer(1)]],
    device bf16_t* y [[buffer(2)]],
    constant RopeNdParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1u;
    uint total_pairs = p.num_heads * half_d;
    uint pair_idx = gid.x;
    uint tok = gid.y;
    if (pair_idx >= total_pairs || tok >= p.num_tokens) return;

    uint h = pair_idx / half_d;
    uint pair = pair_idx - h * half_d;
    ulong base = (ulong(tok) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);

    uint d0 = p.axis_d0;
    uint d1 = p.axis_d1;
    uint d2 = p.axis_d2;
    uint d01 = d0 + d1;
    uint d012 = d01 + d2;

    if (pair >= d012) {
        ulong c0 = base + ulong(2u * pair);
        ulong c1 = c0 + 1ul;
        y[c0] = x[c0];
        y[c1] = x[c1];
        return;
    }

    uint axis;
    uint local_i;
    uint axis_d;
    uint axis_base;
    if (pair < d0) {
        axis = 0u;
        local_i = pair;
        axis_d = d0;
        axis_base = 0u;
    } else if (pair < d01) {
        axis = 1u;
        local_i = pair - d0;
        axis_d = d1;
        axis_base = 2u * d0;
    } else {
        axis = 2u;
        local_i = pair - d01;
        axis_d = d2;
        axis_base = 2u * d01;
    }

    int pos = pos_ids[ulong(tok) * 3ul + ulong(axis)];
    float inv_freq = pow(p.theta, -float(local_i) / float(axis_d));
    float ang = float(pos) * inv_freq;
    float c = cos(ang);
    float s = sin(ang);

    ulong p0;
    ulong p1;
    if (p.interleaved != 0u) {
        p0 = base + ulong(axis_base + 2u * local_i);
        p1 = p0 + 1ul;
    } else {
        p0 = base + ulong(axis_base + local_i);
        p1 = base + ulong(axis_base + axis_d + local_i);
    }

    float x0 = bf16_to_f32(x[p0]);
    float x1 = bf16_to_f32(x[p1]);
    y[p0] = f32_to_bf16(x0 * c - x1 * s);
    y[p1] = f32_to_bf16(x0 * s + x1 * c);
}

// Computes `[B, dim]` FP32 sinusoidal timestep embeddings (`cos`/`sin` half-split matching
// diffusers / FLUX / DiT `get_timestep_embedding` with `max_period` and `time_scale`).
// Grid: (ceil((dim / 2) / 64), B, 1), TG: (64, 1, 1).
kernel void timestep_sinusoidal_embed_f32(
    device const float* timesteps [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant TimestepSinusoidalParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_d = p.dim >> 1u;
    uint i = gid.x;
    uint b = gid.y;
    if (i >= half_d || b >= p.batch_size) return;

    float freq = exp(-log(p.max_period) * float(i) / float(half_d));
    float arg = (timesteps[b] * p.time_scale) * freq;
    ulong base = ulong(b) * ulong(p.dim);
    out[base + ulong(i)] = cos(arg);
    out[base + ulong(half_d + i)] = sin(arg);
    if ((p.dim & 1u) != 0u && i == 0u) {
        out[base + ulong(p.dim - 1u)] = 0.0f;
    }
}
