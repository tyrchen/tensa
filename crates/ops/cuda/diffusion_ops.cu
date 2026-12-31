// Shared backend-generic DiT / Diffusion CUDA compute kernels (`clade:RFC-176`, `clade:DES-603`).
//
// Provides 4 fused primitives optimized for Ampere/Ada/Hopper/Blackwell GPUs:
// - `adaln_modulate_bf16`: 128-bit uint4 vectorized fused LayerNorm/RMSNorm + AdaLN modulation
// - `gated_residual_add_bf16`: 128-bit uint4 vectorized fused AdaLN-Zero residual gate
// - `rope_nd_bf16`: generalized 2D/3D Axial RoPE over `[T, H, D]` with `[T, 3]` i32 coordinates
// - `timestep_sinusoidal_embed_f32`: FLUX/DiT/diffusers cos/sin half-split sinusoidal embeddings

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
// Grid: (num_tokens, 1, 1), Block: (256, 1, 1). Safe for in-place `y == x`.
TENSA_KERNEL_BOUNDS(256, 4) adaln_modulate_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* shift,
    const bf16_t* scale,
    bf16_t* y,
    AdaLnModulateParams p
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint d = p.hidden_dim;
    if (row >= p.num_tokens || d == 0u) return;

    __shared__ float partial[32];
    __shared__ float stats[2];

    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = blockDim.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint num_sg = (tg_size + 31u) >> 5u;

    const bf16_t* xr = x + static_cast<ulong>(row) * static_cast<ulong>(d);
    bf16_t* yr = y + static_cast<ulong>(row) * static_cast<ulong>(d);

    const ulong cond_row = (p.broadcast_cond != 0u) ? 0ull : static_cast<ulong>(row);
    const bf16_t* sh = shift + cond_row * static_cast<ulong>(d);
    const bf16_t* sc = scale + cond_row * static_cast<ulong>(d);

    const bool vec8 = ((d & 7u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(sh) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(sc) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(yr) & 15u) == 0u);

    float mean = 0.0f;
    float inv_std = 1.0f;

    if (p.use_rmsnorm != 0u) {
        float sum_sq = 0.0f;
        if (vec8) {
            const uint d8 = d >> 3u;
            const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
            for (uint i = tid; i < d8; i += tg_size) {
                uint4 v = __ldg(xv4 + i);
                float f0 = bf16_to_f32(v.x & 0xffffu), f1 = bf16_to_f32(v.x >> 16);
                float f2 = bf16_to_f32(v.y & 0xffffu), f3 = bf16_to_f32(v.y >> 16);
                float f4 = bf16_to_f32(v.z & 0xffffu), f5 = bf16_to_f32(v.z >> 16);
                float f6 = bf16_to_f32(v.w & 0xffffu), f7 = bf16_to_f32(v.w >> 16);
                sum_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3,
                         fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sum_sq))))))));
            }
        } else {
            for (uint i = tid; i < d; i += tg_size) {
                float v = bf16_to_f32(__ldg(xr + i));
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) partial[sg] = sum_sq;
        __syncthreads();

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < num_sg; ++s) total += partial[s];
            stats[1] = rsqrtf(total / static_cast<float>(d) + p.eps);
        }
        __syncthreads();
        inv_std = stats[1];
    } else {
        float sum = 0.0f;
        if (vec8) {
            const uint d8 = d >> 3u;
            const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
            for (uint i = tid; i < d8; i += tg_size) {
                uint4 v = __ldg(xv4 + i);
                sum += bf16_to_f32(v.x & 0xffffu) + bf16_to_f32(v.x >> 16)
                     + bf16_to_f32(v.y & 0xffffu) + bf16_to_f32(v.y >> 16)
                     + bf16_to_f32(v.z & 0xffffu) + bf16_to_f32(v.z >> 16)
                     + bf16_to_f32(v.w & 0xffffu) + bf16_to_f32(v.w >> 16);
            }
        } else {
            for (uint i = tid; i < d; i += tg_size) {
                sum += bf16_to_f32(__ldg(xr + i));
            }
        }
        sum = simd_sum(sum);
        if (lane == 0u) partial[sg] = sum;
        __syncthreads();

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < num_sg; ++s) total += partial[s];
            stats[0] = total / static_cast<float>(d);
        }
        __syncthreads();
        mean = stats[0];

        float var_sum = 0.0f;
        if (vec8) {
            const uint d8 = d >> 3u;
            const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
            for (uint i = tid; i < d8; i += tg_size) {
                uint4 v = __ldg(xv4 + i);
                float f0 = bf16_to_f32(v.x & 0xffffu) - mean;
                float f1 = bf16_to_f32(v.x >> 16) - mean;
                float f2 = bf16_to_f32(v.y & 0xffffu) - mean;
                float f3 = bf16_to_f32(v.y >> 16) - mean;
                float f4 = bf16_to_f32(v.z & 0xffffu) - mean;
                float f5 = bf16_to_f32(v.z >> 16) - mean;
                float f6 = bf16_to_f32(v.w & 0xffffu) - mean;
                float f7 = bf16_to_f32(v.w >> 16) - mean;
                var_sum = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3,
                          fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, var_sum))))))));
            }
        } else {
            for (uint i = tid; i < d; i += tg_size) {
                float diff = bf16_to_f32(__ldg(xr + i)) - mean;
                var_sum = fmaf(diff, diff, var_sum);
            }
        }
        var_sum = simd_sum(var_sum);
        if (lane == 0u) partial[sg] = var_sum;
        __syncthreads();

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < num_sg; ++s) total += partial[s];
            stats[1] = rsqrtf(total / static_cast<float>(d) + p.eps);
        }
        __syncthreads();
        inv_std = stats[1];
    }

    if (vec8) {
        const uint d8 = d >> 3u;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        const uint4* sh4 = reinterpret_cast<const uint4*>(sh);
        const uint4* sc4 = reinterpret_cast<const uint4*>(sc);
        uint4* yv4 = reinterpret_cast<uint4*>(yr);
        for (uint i = tid; i < d8; i += tg_size) {
            uint4 xv = __ldg(xv4 + i);
            uint4 shv = __ldg(sh4 + i);
            uint4 scv = __ldg(sc4 + i);

            float y0 = fmaf((bf16_to_f32(xv.x & 0xffffu) - mean) * inv_std, 1.0f + bf16_to_f32(scv.x & 0xffffu), bf16_to_f32(shv.x & 0xffffu));
            float y1 = fmaf((bf16_to_f32(xv.x >> 16)     - mean) * inv_std, 1.0f + bf16_to_f32(scv.x >> 16),     bf16_to_f32(shv.x >> 16));
            float y2 = fmaf((bf16_to_f32(xv.y & 0xffffu) - mean) * inv_std, 1.0f + bf16_to_f32(scv.y & 0xffffu), bf16_to_f32(shv.y & 0xffffu));
            float y3 = fmaf((bf16_to_f32(xv.y >> 16)     - mean) * inv_std, 1.0f + bf16_to_f32(scv.y >> 16),     bf16_to_f32(shv.y >> 16));
            float y4 = fmaf((bf16_to_f32(xv.z & 0xffffu) - mean) * inv_std, 1.0f + bf16_to_f32(scv.z & 0xffffu), bf16_to_f32(shv.z & 0xffffu));
            float y5 = fmaf((bf16_to_f32(xv.z >> 16)     - mean) * inv_std, 1.0f + bf16_to_f32(scv.z >> 16),     bf16_to_f32(shv.z >> 16));
            float y6 = fmaf((bf16_to_f32(xv.w & 0xffffu) - mean) * inv_std, 1.0f + bf16_to_f32(scv.w & 0xffffu), bf16_to_f32(shv.w & 0xffffu));
            float y7 = fmaf((bf16_to_f32(xv.w >> 16)     - mean) * inv_std, 1.0f + bf16_to_f32(scv.w >> 16),     bf16_to_f32(shv.w >> 16));

            yv4[i] = make_uint4(
                tensa_pack_bf16x2(f32_to_bf16(y0), f32_to_bf16(y1)),
                tensa_pack_bf16x2(f32_to_bf16(y2), f32_to_bf16(y3)),
                tensa_pack_bf16x2(f32_to_bf16(y4), f32_to_bf16(y5)),
                tensa_pack_bf16x2(f32_to_bf16(y6), f32_to_bf16(y7))
            );
        }
    } else {
        for (uint i = tid; i < d; i += tg_size) {
            float norm_x = (bf16_to_f32(__ldg(xr + i)) - mean) * inv_std;
            float out_v = fmaf(norm_x, 1.0f + bf16_to_f32(__ldg(sc + i)), bf16_to_f32(__ldg(sh + i)));
            yr[i] = f32_to_bf16(out_v);
        }
    }
}

// Fused AdaLN-Zero residual gate:
//   out[t, d] = residual[t, d] + gate[cond_idx, d] * x[t, d]
// Grid: (num_tokens, 1, 1), Block: (256, 1, 1). Safe for in-place `out == residual` or `out == x`.
TENSA_KERNEL_BOUNDS(256, 4) gated_residual_add_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* residual,
    const bf16_t* x,
    const bf16_t* gate,
    bf16_t* out,
    GatedResidualAddParams p
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint d = p.hidden_dim;
    if (row >= p.num_tokens || d == 0u) return;

    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = blockDim.x;
    const ulong row_off = static_cast<ulong>(row) * static_cast<ulong>(d);
    const ulong gate_off = (p.broadcast_gate != 0u) ? 0ull : row_off;

    const bf16_t* rr = residual + row_off;
    const bf16_t* xr = x + row_off;
    const bf16_t* gr = gate + gate_off;
    bf16_t* orow = out + row_off;

    const bool vec8 = ((d & 7u) == 0u)
        && ((reinterpret_cast<size_t>(rr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(gr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(orow) & 15u) == 0u);

    if (vec8) {
        const uint d8 = d >> 3u;
        const uint4* r4 = reinterpret_cast<const uint4*>(rr);
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* g4 = reinterpret_cast<const uint4*>(gr);
        uint4* o4 = reinterpret_cast<uint4*>(orow);
        for (uint i = tid; i < d8; i += tg_size) {
            uint4 rv = __ldg(r4 + i);
            uint4 xv = __ldg(x4 + i);
            uint4 gv = __ldg(g4 + i);

            float y0 = fmaf(bf16_to_f32(gv.x & 0xffffu), bf16_to_f32(xv.x & 0xffffu), bf16_to_f32(rv.x & 0xffffu));
            float y1 = fmaf(bf16_to_f32(gv.x >> 16),     bf16_to_f32(xv.x >> 16),     bf16_to_f32(rv.x >> 16));
            float y2 = fmaf(bf16_to_f32(gv.y & 0xffffu), bf16_to_f32(xv.y & 0xffffu), bf16_to_f32(rv.y & 0xffffu));
            float y3 = fmaf(bf16_to_f32(gv.y >> 16),     bf16_to_f32(xv.y >> 16),     bf16_to_f32(rv.y >> 16));
            float y4 = fmaf(bf16_to_f32(gv.z & 0xffffu), bf16_to_f32(xv.z & 0xffffu), bf16_to_f32(rv.z & 0xffffu));
            float y5 = fmaf(bf16_to_f32(gv.z >> 16),     bf16_to_f32(xv.z >> 16),     bf16_to_f32(rv.z >> 16));
            float y6 = fmaf(bf16_to_f32(gv.w & 0xffffu), bf16_to_f32(xv.w & 0xffffu), bf16_to_f32(rv.w & 0xffffu));
            float y7 = fmaf(bf16_to_f32(gv.w >> 16),     bf16_to_f32(xv.w >> 16),     bf16_to_f32(rv.w >> 16));

            o4[i] = make_uint4(
                tensa_pack_bf16x2(f32_to_bf16(y0), f32_to_bf16(y1)),
                tensa_pack_bf16x2(f32_to_bf16(y2), f32_to_bf16(y3)),
                tensa_pack_bf16x2(f32_to_bf16(y4), f32_to_bf16(y5)),
                tensa_pack_bf16x2(f32_to_bf16(y6), f32_to_bf16(y7))
            );
        }
    } else {
        for (uint i = tid; i < d; i += tg_size) {
            float v = fmaf(
                bf16_to_f32(__ldg(gr + i)),
                bf16_to_f32(__ldg(xr + i)),
                bf16_to_f32(__ldg(rr + i))
            );
            orow[i] = f32_to_bf16(v);
        }
    }
}

// Generalized 2D/3D Axial Rotary Position Embedding over `[T, H, D]` BF16 tensors.
// `pos_ids` is `[T, 3]` i32 `(t, h, w)`.
// Grid: (ceil(H * (D / 2) / 64), T, 1), Block: (64, 1, 1). Safe for in-place `y == x`.
TENSA_KERNEL rope_nd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const int* pos_ids,
    bf16_t* y,
    RopeNdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = p.head_dim >> 1u;
    const uint total_pairs = p.num_heads * half_d;
    const uint pair_idx = gid.x;
    const uint tok = gid.y;
    if (pair_idx >= total_pairs || tok >= p.num_tokens) return;

    const uint h = pair_idx / half_d;
    const uint pair = pair_idx - h * half_d;
    const ulong base =
        (static_cast<ulong>(tok) * static_cast<ulong>(p.num_heads) + static_cast<ulong>(h))
        * static_cast<ulong>(p.head_dim);

    const uint d0 = p.axis_d0;
    const uint d1 = p.axis_d1;
    const uint d2 = p.axis_d2;
    const uint d01 = d0 + d1;
    const uint d012 = d01 + d2;

    if (pair >= d012) {
        const ulong c0 = base + static_cast<ulong>(2u * pair);
        const ulong c1 = c0 + 1ull;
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

    const int pos = __ldg(pos_ids + static_cast<ulong>(tok) * 3ull + static_cast<ulong>(axis));
    const float inv_freq =
        powf(p.theta, -static_cast<float>(local_i) / static_cast<float>(axis_d));
    const float ang = static_cast<float>(pos) * inv_freq;
    float s = 0.0f;
    float c = 0.0f;
    sincosf(ang, &s, &c);

    ulong p0;
    ulong p1;
    if (p.interleaved != 0u) {
        p0 = base + static_cast<ulong>(axis_base + 2u * local_i);
        p1 = p0 + 1ull;
    } else {
        p0 = base + static_cast<ulong>(axis_base + local_i);
        p1 = base + static_cast<ulong>(axis_base + axis_d + local_i);
    }

    const float x0 = bf16_to_f32(x[p0]);
    const float x1 = bf16_to_f32(x[p1]);
    y[p0] = f32_to_bf16(x0 * c - x1 * s);
    y[p1] = f32_to_bf16(x0 * s + x1 * c);
}

// Computes `[B, dim]` FP32 sinusoidal timestep embeddings (`cos`/`sin` half-split matching
// diffusers / FLUX / DiT `get_timestep_embedding` with `max_period` and `time_scale`).
// Grid: (ceil((dim / 2) / 64), B, 1), Block: (64, 1, 1).
TENSA_KERNEL timestep_sinusoidal_embed_f32(
    TENSA_GRID_PARAM,
    const float* timesteps,
    float* out,
    TimestepSinusoidalParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = p.dim >> 1u;
    const uint i = gid.x;
    const uint b = gid.y;
    if (i >= half_d || b >= p.batch_size) return;

    const float freq =
        expf(-logf(p.max_period) * static_cast<float>(i) / static_cast<float>(half_d));
    const float arg = (__ldg(timesteps + b) * p.time_scale) * freq;
    float s = 0.0f;
    float c = 0.0f;
    sincosf(arg, &s, &c);

    const ulong base = static_cast<ulong>(b) * static_cast<ulong>(p.dim);
    out[base + static_cast<ulong>(i)] = c;
    out[base + static_cast<ulong>(half_d + i)] = s;
    if ((p.dim & 1u) != 0u && i == 0u) {
        out[base + static_cast<ulong>(p.dim - 1u)] = 0.0f;
    }
}
