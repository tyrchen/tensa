#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Normalization, Fused AdaLN, Residual Gating, Activations, Casts, and SDE
// ============================================================================

/// Row-wise RMSNorm: `y[r, d] = x[r, d] * rsqrt(mean(x^2) + eps) * (has_weight ? w[d] : 1)`.
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& has_weight [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const bfloat* x_row = x + (ulong)row * (ulong)dim;
    device bfloat* y_row = y + (ulong)row * (ulong)dim;

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0) sg_sums[sgitg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (sgitg == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]) * inv_rms;
        if (has_weight != 0) v *= float(weight[d]);
        y_row[d] = bfloat(v);
    }
}

/// Fused RMSNorm + AdaLN modulation (used before every LTX-2.5 Self/Cross-Attn and FFN):
/// `y[r, d] = rmsnorm(x[r, d]) * (1.0 + scale[d]) + shift[d]`.
/// When `per_row_mod != 0`, `scale` and `shift` have shape `[num_rows, dim]`; otherwise `[dim]`.
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_adaln_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* scale [[buffer(1)]],
    device const bfloat* shift [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& per_row_mod [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const bfloat* x_row = x + (ulong)row * (ulong)dim;
    device bfloat* y_row = y + (ulong)row * (ulong)dim;
    ulong mod_base = (per_row_mod != 0) ? (ulong)row * (ulong)dim : 0ul;
    device const bfloat* sc = scale + mod_base;
    device const bfloat* sh = shift + mod_base;

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0) sg_sums[sgitg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256) {
        float norm_v = float(x_row[d]) * inv_rms;
        float out_v = fma(norm_v, 1.0f + float(sc[d]), float(sh[d]));
        y_row[d] = bfloat(out_v);
    }
}

/// Fused LayerNorm (zero-mean, elementwise_affine=False) + AdaLN modulation
/// (used at LTX-2.5 DiT final `norm_out` and `audio_norm_out`):
/// `y[r, d] = ((x[r, d] - mean) * rsqrt(var + eps)) * (1.0 + scale[d]) + shift[d]`.
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void layernorm_adaln_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* scale [[buffer(1)]],
    device const bfloat* shift [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const bfloat* x_row = x + (ulong)row * (ulong)dim;
    device bfloat* y_row = y + (ulong)row * (ulong)dim;

    float sum = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        sum += float(x_row[d]);
    }
    sum = simd_sum(sum);

    threadgroup float sg_sums[8];
    if (lane == 0) sg_sums[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0) sg_sums[0] = total / float(dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sg_sums[0];

    float var_sum = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float diff = float(x_row[d]) - mean;
        var_sum = fma(diff, diff, var_sum);
    }
    var_sum = simd_sum(var_sum);
    if (lane == 0) sg_sums[sgitg] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = sg_sums[0];

    for (uint d = tid; d < dim; d += 256) {
        float norm_v = (float(x_row[d]) - mean) * inv_std;
        float out_v = fma(norm_v, 1.0f + float(scale[d]), float(shift[d]));
        y_row[d] = bfloat(out_v);
    }
}

/// Pure affine AdaLN modulation WITHOUT normalization (for LTX-2.5 cross-attention K/V context):
/// `y[r, d] = x[r, d] * (1.0 + scale[d]) + shift[d]`.
/// Grid: `(dim, num_rows, 1)` threads.
kernel void affine_mod_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* scale [[buffer(1)]],
    device const bfloat* shift [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    ulong idx = (ulong)r * (ulong)dim + (ulong)d;
    y[idx] = bfloat(fma(float(x[idx]), 1.0f + float(scale[d]), float(shift[d])));
}

/// Broadcast row add in-place: `x[r, d] += bias[d]` for `r in [0..num_rows)`.
/// Used for `keyframes_abs_pos_embedding` on the first latent frame tokens.
kernel void add_broadcast_row_bf16(
    device bfloat* x [[buffer(0)]],
    device const bfloat* vec [[buffer(1)]],
    constant uint& num_rows [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    ulong idx = (ulong)r * (ulong)dim + (ulong)d;
    x[idx] = bfloat(float(x[idx]) + float(vec[d]));
}

/// Fused gated residual connection: `out[r, d] = x[r, d] + gate[d] * y[r, d]`.
/// Supports in-place (`out == x`).
kernel void residual_gate_add_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* y [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& per_row_gate [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    ulong idx = (ulong)r * (ulong)dim + (ulong)d;
    ulong g_idx = (per_row_gate != 0) ? idx : (ulong)d;
    out[idx] = bfloat(fma(float(gate[g_idx]), float(y[idx]), float(x[idx])));
}

/// Approximate GELU (tanh approximation matching PyTorch `gelu-approximate`).
kernel void gelu_approx_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float v = float(x[gid]);
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    float inner = clamp(SQRT_2_OVER_PI * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
    y[gid] = bfloat(0.5f * v * (1.0f + tanh(inner)));
}

/// Fused GeGLU (`Gemma 4` MLP): `out[i] = gelu_approx(gate[i]) * up[i]`.
kernel void geglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = float(gate[gid]);
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    float inner = clamp(SQRT_2_OVER_PI * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
    float act = 0.5f * g * (1.0f + tanh(inner));
    out[gid] = bfloat(act * float(up[gid]));
}

/// Embedding table lookup with optional scaling (Gemma 4 multiplies by `sqrt(hidden_size)`).
/// `token_ids[seq_len]` (u32), `table[vocab_size, dim]` (BF16) -> `out[seq_len, dim]` (BF16).
kernel void embed_lookup_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= dim || t >= seq_len) return;
    uint tok = token_ids[t];
    float v = (tok < vocab_size) ? float(table[(ulong)tok * (ulong)dim + (ulong)d]) * scale : 0.0f;
    out[(ulong)t * (ulong)dim + (ulong)d] = bfloat(v);
}

/// Scalar multiply in-place or out-of-place: `out[i] = x[i] * scalar`.
kernel void scale_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant float& scalar [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = bfloat(float(x[gid]) * scalar);
}

/// LTX-2.5 Gated Attention modulation: `x[l, h, d] *= 2.0 * sigmoid(gate_logits[l, h])`.
/// Grid: `(head_dim, num_heads, seq_len)`.
kernel void apply_attn_gate_bf16(
    device bfloat* x [[buffer(0)]],
    device const bfloat* gate_logits [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint l = gid.z;
    if (d >= head_dim || h >= num_heads || l >= seq_len) return;
    float g = float(gate_logits[(ulong)l * (ulong)num_heads + (ulong)h]);
    float mult = 2.0f / (1.0f + exp(-g));
    ulong idx = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)head_dim + (ulong)d;
    x[idx] = bfloat(float(x[idx]) * mult);
}

/// FeatureExtractorV2 scatter: takes a single layer's hidden states `x[seq_len, dim]` (BF16),
/// applies per-token RMSNorm (`eps = 1e-6`), zeros masked tokens (`mask[t] == 0`), and writes
/// into `out[seq_len, dim * num_layers]` at `(t, d * num_layers + layer_idx)` matching
/// `torch.stack(hidden_states, dim=-1).reshape(B, T, D * L)`.
/// Grid: `(seq_len, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void scatter_layer_rms_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint* mask [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& num_layers [[buffer(4)]],
    constant uint& layer_idx [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint valid = mask[row];
    device const bfloat* x_row = x + (ulong)row * (ulong)dim;
    ulong out_row_base = (ulong)row * (ulong)dim * (ulong)num_layers;

    if (valid == 0) {
        for (uint d = tid; d < dim; d += 256) {
            out[out_row_base + (ulong)d * (ulong)num_layers + (ulong)layer_idx] = bfloat(0.0f);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0) sg_sums[sgitg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]) * inv_rms;
        out[out_row_base + (ulong)d * (ulong)num_layers + (ulong)layer_idx] = bfloat(v);
    }
}

/// FP32 Flow-Matching / Ancestral Euler SDE latent step:
/// `out[i] = sample[i] + dt * velocity[i] + noise_coeff * noise[i]`.
kernel void ancestral_euler_step_f32(
    device const float* sample [[buffer(0)]],
    device const float* velocity [[buffer(1)]],
    device const float* noise [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& dt [[buffer(5)]],
    constant float& noise_coeff [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float val = fma(dt, velocity[gid], sample[gid]);
    if (noise_coeff != 0.0f) {
        val = fma(noise_coeff, noise[gid], val);
    }
    out[gid] = val;
}

/// Fused RMSNorm + AdaLN modulation + Block-wise Regular Hadamard Transform (`H_4^{\otimes k}`):
///   `norm[r, d] = rmsnorm(x[r, d]) * (1 + scale[d]) + shift[d]`
///   `y_rot[r, :] = BlockFWHT(norm[r, :], group_size)`
/// Optionally also writes `y_norm` when `write_norm != 0` (for gated attention `to_gate_logits`).
/// Eliminates the full `[M, dim]` DRAM round-trip before every INT8-ConvRot Attention & FFN!
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_adaln_fwht_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* scale [[buffer(1)]],
    device const bfloat* shift [[buffer(2)]],
    device bfloat* y_rot [[buffer(3)]],
    device bfloat* y_norm [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    constant uint& per_row_mod [[buffer(8)]],
    constant uint& write_norm [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const bfloat* x_row = x + (ulong)row * (ulong)dim;
    device bfloat* yr_row = y_rot + (ulong)row * (ulong)dim;
    device bfloat* yn_row = y_norm + (ulong)row * (ulong)dim;
    ulong mod_base = (per_row_mod != 0u) ? (ulong)row * (ulong)dim : 0ul;
    device const bfloat* sc = scale + mod_base;
    device const bfloat* sh = shift + mod_base;

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    threadgroup float buf[1024];
    if (lane == 0u) sg_sums[sgitg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    bool is_pow4 = (group_size >= 4u) && ((group_size & (group_size - 1u)) == 0u) && ((group_size & 0x55555555u) != 0u);
    float inv_sqrt = rsqrt(float(group_size));
    uint num_blocks = dim / group_size;

    for (uint blk = 0u; blk < num_blocks; ++blk) {
        uint base = blk * group_size;
        for (uint i = tid; i < group_size; i += 256u) {
            uint d = base + i;
            float out_v = fma(float(x_row[d]) * inv_rms, 1.0f + float(sc[d]), float(sh[d]));
            bfloat bf_v = bfloat(out_v);
            if (write_norm != 0u) yn_row[d] = bf_v;
            buf[i] = float(bf_v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_pow4) {
            uint quad_g = group_size >> 2;
            for (uint stride = 1u; stride < group_size; stride <<= 2) {
                uint mask = stride - 1u;
                for (uint p = tid; p < quad_g; p += 256u) {
                    uint b_idx = p / stride;
                    uint off = p & mask;
                    uint i0 = (b_idx * (stride << 2)) + off;
                    uint i1 = i0 + stride;
                    uint i2 = i1 + stride;
                    uint i3 = i2 + stride;
                    float a = buf[i0], b = buf[i1], c = buf[i2], d = buf[i3];
                    float s = (a + b) + (c + d);
                    buf[i0] = s - 2.0f * d;
                    buf[i1] = s - 2.0f * c;
                    buf[i2] = s - 2.0f * b;
                    buf[i3] = s - 2.0f * a;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            uint half_g = group_size >> 1;
            for (uint stride = 1u; stride < group_size; stride <<= 1) {
                uint mask = stride - 1u;
                for (uint p = tid; p < half_g; p += 256u) {
                    uint b_idx = p / stride;
                    uint off = p & mask;
                    uint i0 = (b_idx * (stride << 1)) + off;
                    uint i1 = i0 + stride;
                    float a = buf[i0], b = buf[i1];
                    buf[i0] = a + b;
                    buf[i1] = a - b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint i = tid; i < group_size; i += 256u) {
            yr_row[base + i] = bfloat(buf[i] * inv_sqrt);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
