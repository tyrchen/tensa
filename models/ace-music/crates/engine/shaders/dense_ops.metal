#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Dense BF16 & Group-32 Quantized Linear Projections, Norms, Activations,
// and Looped-Transformer Orthogonal Boundary Injection (`clade:DES-438`).
// ============================================================================

inline float safe_silu(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + exp(-x)));
}

/// Portable Metal 3 tiled BF16 GEMM (`y[M, N] = x[M, K] @ w[N, K]^T + bias`, FP32 accumulate).
/// Grid: `(ceil(N / 16), ceil(M / 16), 1)` threadgroups, Threadgroup: `(16, 16, 1)`.
kernel void bf16_gemm_m3(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    constexpr uint TILE = 16u;
    threadgroup float sm_a[TILE][TILE];
    threadgroup float sm_b[TILE][TILE];

    uint row = tgid.y * TILE + tid.y;
    uint col = tgid.x * TILE + tid.x;
    float acc = 0.0f;

    for (uint k0 = 0u; k0 < k_dim; k0 += TILE) {
        uint ka = k0 + tid.x;
        uint kb = k0 + tid.y;
        sm_a[tid.y][tid.x] = (row < m_dim && ka < k_dim)
            ? float(x[(ulong)row * (ulong)k_dim + (ulong)ka])
            : 0.0f;
        sm_b[tid.y][tid.x] = (col < n_dim && kb < k_dim)
            ? float(w[(ulong)col * (ulong)k_dim + (ulong)kb])
            : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < TILE; ++kk) {
            acc = fma(sm_a[tid.y][kk], sm_b[kk][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < m_dim && col < n_dim) {
        if (has_bias != 0u) {
            acc += float(bias[col]);
        }
        y[(ulong)row * (ulong)n_dim + (ulong)col] = bfloat(acc);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX BF16 GEMM (32x32 tile, dynamic K, FP32 accumulate).
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void bf16_gemm_nax_32(
    device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(k_dim, m_dim));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(k_dim, n_dim));
    auto sA = tA.slice(0, int(row0));
    auto sB = tB.slice(0, int(col0));
    auto cT = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    mm.run(sA, sB, cT);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gc = col0 + uint(coord[0]);
            uint gr = row0 + uint(coord[1]);
            if (gr < m_dim && gc < n_dim) {
                float val = cT[i];
                if (has_bias != 0u) val += float(bias[gc]);
                y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
            }
        }
    }
}

/// Metal 4 NAX BF16 GEMM (64x64 tile, dynamic K, FP32 accumulate).
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void bf16_gemm_nax_64(
    device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(k_dim, m_dim));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(k_dim, n_dim));
    auto sA = tA.slice(0, int(row0));
    auto sB = tB.slice(0, int(col0));
    auto cT = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    mm.run(sA, sB, cT);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gc = col0 + uint(coord[0]);
            uint gr = row0 + uint(coord[1]);
            if (gr < m_dim && gc < n_dim) {
                float val = cT[i];
                if (has_bias != 0u) val += float(bias[gc]);
                y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
            }
        }
    }
}
#endif

/// Group-32 symmetric INT8 GEMV / multi-row GEMM (`w[N, K]: int8_t`, `scales[N, K/32]: bfloat`).
/// `K` must be a multiple of 32.
/// Grid: `(ceil(N / 4), M, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int8_g32_bf16(
    device const bfloat* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    uint m = tgid.y;
    if (row >= n_dim || m >= m_dim) return;

    uint num_groups = k_dim >> 5;
    device const bfloat* x_row = x + (ulong)m * (ulong)k_dim;
    device const int8_t* w_row = w + (ulong)row * (ulong)k_dim;
    device const bfloat* s_row = scales + (ulong)row * (ulong)num_groups;

    float acc = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
        uint k = (g << 5) + lane;
        float sc = float(s_row[g]);
        float wv = float(w_row[k]) * sc;
        acc = fma(float(x_row[k]), wv, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += float(bias[row]);
        y[(ulong)m * (ulong)n_dim + (ulong)row] = bfloat(acc);
    }
}

/// Group-32 affine INT4 GEMV / multi-row GEMM:
/// `packed[N, K/8]: uint32_t` (8 unsigned 4-bit nibbles LSB-first),
/// `scales[N, K/32]: bfloat`, `biases[N, K/32]: bfloat`.
/// Dequantizes as `w = float(q) * scale + bias`. `K` must be a multiple of 32.
/// Grid: `(ceil(N / 4), M, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int4_g32_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint32_t* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* q_biases [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    uint m = tgid.y;
    if (row >= n_dim || m >= m_dim) return;

    uint num_groups = k_dim >> 5;
    uint packed_stride = k_dim >> 3;
    device const bfloat* x_row = x + (ulong)m * (ulong)k_dim;
    device const uint32_t* p_row = packed + (ulong)row * (ulong)packed_stride;
    device const bfloat* s_row = scales + (ulong)row * (ulong)num_groups;
    device const bfloat* b_row = q_biases + (ulong)row * (ulong)num_groups;

    float acc = 0.0f;
    // 32 lanes process 1 group of 32 weights per iteration: 4 uint32 words, 8 lanes per word?
    // Even simpler: each lane handles 1 element k = g*32 + lane.
    for (uint g = 0u; g < num_groups; ++g) {
        uint word_idx = (g << 2) + (lane >> 3);
        uint shift = (lane & 7u) << 2;
        uint q = (p_row[word_idx] >> shift) & 0xFu;
        float sc = float(s_row[g]);
        float qb = float(b_row[g]);
        float wv = fma(float(q), sc, qb);
        acc = fma(float(x_row[(g << 5) + lane]), wv, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += float(bias[row]);
        y[(ulong)m * (ulong)n_dim + (ulong)row] = bfloat(acc);
    }
}

/// Group-32 affine INT4 embedding table lookup:
/// `out[l, d] = bfloat(fma(float(q), float(scales[tok, d/32]), float(q_biases[tok, d/32])))`.
/// Grid: `(D, L, 1)`.
kernel void embed_lookup_int4_g32_bf16(
    device const uint32_t* packed [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* q_biases [[buffer(2)]],
    device const uint32_t* token_ids [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& hidden_size [[buffer(6)]],
    constant uint& vocab_size [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint l = gid.y;
    if (d >= hidden_size || l >= seq_len) return;
    uint tok = token_ids[l];
    bfloat val = bfloat(0.0f);
    if (tok < vocab_size) {
        uint packed_stride = hidden_size >> 3;
        uint num_groups = hidden_size >> 5;
        uint g = d >> 5;
        uint w_idx = d >> 3;
        uint shift = (d & 7u) << 2;
        uint q = (packed[(ulong)tok * (ulong)packed_stride + (ulong)w_idx] >> shift) & 0xFu;
        ulong m_idx = (ulong)tok * (ulong)num_groups + (ulong)g;
        val = bfloat(fma(float(q), float(scales[m_idx]), float(q_biases[m_idx])));
    }
    out[(ulong)l * (ulong)hidden_size + (ulong)d] = val;
}

/// BF16 embedding table lookup: `out[l, d] = table[token_ids[l], d]`.
/// Grid: `(D, L, 1)`.
kernel void embed_lookup_bf16(
    device const bfloat* table [[buffer(0)]],
    device const uint32_t* token_ids [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& hidden_size [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint l = gid.y;
    if (d >= hidden_size || l >= seq_len) return;
    uint tok = token_ids[l];
    bfloat val = (tok < vocab_size) ? table[(ulong)tok * (ulong)hidden_size + (ulong)d] : bfloat(0.0f);
    out[(ulong)l * (ulong)hidden_size + (ulong)d] = val;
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

/// Elementwise BF16 residual add: `out[i] = a[i] + b[i]` (FP32 accumulate, safe in-place).
/// Grid: `(count, 1, 1)`.
kernel void add_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = bfloat(float(a[gid]) + float(b[gid]));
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
    if (tgid >= num_rows) return;
    threadgroup float sh_rw[8];
    threadgroup float sh_ww[8];

    ulong base = (ulong)tgid * (ulong)dim;
    float alpha = 0.0f;

    if (use_ortho != 0u) {
        float partial_rw = 0.0f;
        float partial_ww = 0.0f;
        for (uint d = tid; d < dim; d += tg_size) {
            float r = float(state[base + d]) * decay[d];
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
        float r = float(state[base + d]) * decay[d];
        float w = float(write_buf[base + d]);
        float res = (use_ortho != 0u) ? (r - alpha * w) : r;
        out[base + d] = bfloat(res + w);
    }
}

/// Graph-invariant Looped Qwen3.5 boundary orthogonal injection reading `pos_offset` from device
/// buffer `pos_dev[0]` so `initial_state` is passed at constant base offset 0 (no per-step
/// subslice pointer drift in CUDA Graph capture).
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
    if (tgid >= num_rows) return;
    threadgroup float sh_rw[8];
    threadgroup float sh_ww[8];

    uint pos_off = pos_dev[0];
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

// ============================================================================
// Accelerated Dense & Group-32 Quantized Kernels (Fused Add+RMSNorm,
// Vectorized Parallel-Group QMV, Tiled NAX / Metal 3 QMM)
// ============================================================================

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

/// Fast M==1 parallel-across-groups Group-32 symmetric INT8 QMV (4 rows/simdgroup, 16 rows/TG).
/// Grid: `(ceil(N / 16), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_int8_g32_bf16(
    device const bfloat* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgitg) * 4u;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim >> 5;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);
    uint r2 = min(row0 + 2u, n_dim - 1u);
    uint r3 = min(row0 + 3u, n_dim - 1u);

    device const int8_t* w0 = w + (ulong)r0 * (ulong)k_dim;
    device const int8_t* w1 = w + (ulong)r1 * (ulong)k_dim;
    device const int8_t* w2 = w + (ulong)r2 * (ulong)k_dim;
    device const int8_t* w3 = w + (ulong)r3 * (ulong)k_dim;
    device const bfloat* s0 = scales + (ulong)r0 * (ulong)num_groups;
    device const bfloat* s1 = scales + (ulong)r1 * (ulong)num_groups;
    device const bfloat* s2 = scales + (ulong)r2 * (ulong)num_groups;
    device const bfloat* s3 = scales + (ulong)r3 * (ulong)num_groups;

    // 4 lanes/group (8 elems/lane) -> 8 groups per step across 32 lanes (100% active lanes!).
    uint g_sub = lane >> 2;
    uint l_off = (lane & 3u) << 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = g_sub; g < num_groups; g += 8u) {
        uint idx = (g << 5) + l_off;
        float4 xa = float4(*reinterpret_cast<device const bfloat4*>(x + idx));
        float4 xb = float4(*reinterpret_cast<device const bfloat4*>(x + idx + 4u));
        float sc0 = float(s0[g]), sc1 = float(s1[g]), sc2 = float(s2[g]), sc3 = float(s3[g]);
        char4 q0a = *reinterpret_cast<device const char4*>(w0 + idx);
        char4 q0b = *reinterpret_cast<device const char4*>(w0 + idx + 4u);
        char4 q1a = *reinterpret_cast<device const char4*>(w1 + idx);
        char4 q1b = *reinterpret_cast<device const char4*>(w1 + idx + 4u);
        char4 q2a = *reinterpret_cast<device const char4*>(w2 + idx);
        char4 q2b = *reinterpret_cast<device const char4*>(w2 + idx + 4u);
        char4 q3a = *reinterpret_cast<device const char4*>(w3 + idx);
        char4 q3b = *reinterpret_cast<device const char4*>(w3 + idx + 4u);
        acc0 = fma(dot(xa, float4(q0a)) + dot(xb, float4(q0b)), sc0, acc0);
        acc1 = fma(dot(xa, float4(q1a)) + dot(xb, float4(q1b)), sc1, acc1);
        acc2 = fma(dot(xa, float4(q2a)) + dot(xb, float4(q2b)), sc2, acc2);
        acc3 = fma(dot(xa, float4(q3a)) + dot(xb, float4(q3b)), sc3, acc3);
    }

    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0u) {
        if (has_bias != 0u) {
            acc0 += float(bias[r0]); acc1 += float(bias[r1]);
            acc2 += float(bias[r2]); acc3 += float(bias[r3]);
        }
        y[row0] = bfloat(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = bfloat(acc1);
        if (row0 + 2u < n_dim) y[row0 + 2u] = bfloat(acc2);
        if (row0 + 3u < n_dim) y[row0 + 3u] = bfloat(acc3);
    }
}

/// Fast M==1 parallel-across-groups Group-32 affine INT4 QMV (4 rows/simdgroup, 16 rows/TG).
/// Grid: `(ceil(N / 16), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_int4_g32_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint32_t* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* q_biases [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgitg) * 4u;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim >> 5;
    uint packed_stride = k_dim >> 3;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);
    uint r2 = min(row0 + 2u, n_dim - 1u);
    uint r3 = min(row0 + 3u, n_dim - 1u);

    device const uint32_t* p0 = packed + (ulong)r0 * (ulong)packed_stride;
    device const uint32_t* p1 = packed + (ulong)r1 * (ulong)packed_stride;
    device const uint32_t* p2 = packed + (ulong)r2 * (ulong)packed_stride;
    device const uint32_t* p3 = packed + (ulong)r3 * (ulong)packed_stride;
    device const bfloat* s0 = scales + (ulong)r0 * (ulong)num_groups;
    device const bfloat* s1 = scales + (ulong)r1 * (ulong)num_groups;
    device const bfloat* s2 = scales + (ulong)r2 * (ulong)num_groups;
    device const bfloat* s3 = scales + (ulong)r3 * (ulong)num_groups;
    device const bfloat* z0 = q_biases + (ulong)r0 * (ulong)num_groups;
    device const bfloat* z1 = q_biases + (ulong)r1 * (ulong)num_groups;
    device const bfloat* z2 = q_biases + (ulong)r2 * (ulong)num_groups;
    device const bfloat* z3 = q_biases + (ulong)r3 * (ulong)num_groups;

    // 4 lanes/group -> 1 uint32 (8 nibbles) per lane! 8 groups per step across 32 lanes!
    uint g_sub = lane >> 2;
    uint w_sub = lane & 3u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = g_sub; g < num_groups; g += 8u) {
        uint w_idx = (g << 2) + w_sub;
        uint k_idx = w_idx << 3;
        float4 xa = float4(*reinterpret_cast<device const bfloat4*>(x + k_idx));
        float4 xb = float4(*reinterpret_cast<device const bfloat4*>(x + k_idx + 4u));
        float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);

        uint u0 = p0[w_idx], u1 = p1[w_idx], u2 = p2[w_idx], u3 = p3[w_idx];
        float d0 = dot(xa, float4(float(u0 & 0xFu), float((u0 >> 4) & 0xFu), float((u0 >> 8) & 0xFu), float((u0 >> 12) & 0xFu)))
                 + dot(xb, float4(float((u0 >> 16) & 0xFu), float((u0 >> 20) & 0xFu), float((u0 >> 24) & 0xFu), float(u0 >> 28)));
        float d1 = dot(xa, float4(float(u1 & 0xFu), float((u1 >> 4) & 0xFu), float((u1 >> 8) & 0xFu), float((u1 >> 12) & 0xFu)))
                 + dot(xb, float4(float((u1 >> 16) & 0xFu), float((u1 >> 20) & 0xFu), float((u1 >> 24) & 0xFu), float(u1 >> 28)));
        float d2 = dot(xa, float4(float(u2 & 0xFu), float((u2 >> 4) & 0xFu), float((u2 >> 8) & 0xFu), float((u2 >> 12) & 0xFu)))
                 + dot(xb, float4(float((u2 >> 16) & 0xFu), float((u2 >> 20) & 0xFu), float((u2 >> 24) & 0xFu), float(u2 >> 28)));
        float d3 = dot(xa, float4(float(u3 & 0xFu), float((u3 >> 4) & 0xFu), float((u3 >> 8) & 0xFu), float((u3 >> 12) & 0xFu)))
                 + dot(xb, float4(float((u3 >> 16) & 0xFu), float((u3 >> 20) & 0xFu), float((u3 >> 24) & 0xFu), float(u3 >> 28)));

        acc0 = fma(d0, float(s0[g]), fma(xsum, float(z0[g]), acc0));
        acc1 = fma(d1, float(s1[g]), fma(xsum, float(z1[g]), acc1));
        acc2 = fma(d2, float(s2[g]), fma(xsum, float(z2[g]), acc2));
        acc3 = fma(d3, float(s3[g]), fma(xsum, float(z3[g]), acc3));
    }

    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0u) {
        if (has_bias != 0u) {
            acc0 += float(bias[r0]); acc1 += float(bias[r1]);
            acc2 += float(bias[r2]); acc3 += float(bias[r3]);
        }
        y[row0] = bfloat(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = bfloat(acc1);
        if (row0 + 2u < n_dim) y[row0 + 2u] = bfloat(acc2);
        if (row0 + 3u < n_dim) y[row0 + 3u] = bfloat(acc3);
    }
}

/// Compile-time-M multi-row (`2 <= M <= 8`) Group-32 symmetric INT8 QMV.
/// Static `M` guarantees full loop unrolling and 100% scalar register allocation for `acc0`/`acc1`
/// (zero thread-local stack spills), reading weights ONCE from HBM while looping across
/// L1-resident input rows in exact FP32.
/// Grid: `(ceil(N / 8), 1, 1)`, Threadgroup: `(128, 1, 1)` (2 output rows/simdgroup = 8 rows/TG).
template <uint M_STATIC>
static inline void qmv_multi_int8_impl(
    device const bfloat* x,
    device const int8_t* w,
    device const bfloat* scales,
    device const bfloat* bias,
    device bfloat* y,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint tgid,
    uint sgitg,
    uint lane
) {
    uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim >> 5;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);
    device const int8_t* w0 = w + (ulong)r0 * (ulong)k_dim;
    device const int8_t* w1 = w + (ulong)r1 * (ulong)k_dim;
    device const bfloat* s0 = scales + (ulong)r0 * (ulong)num_groups;
    device const bfloat* s1 = scales + (ulong)r1 * (ulong)num_groups;

    uint g_sub = lane >> 2;
    uint l_off = (lane & 3u) << 3;
    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M_STATIC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (uint g = g_sub; g < num_groups; g += 8u) {
        uint idx = (g << 5) + l_off;
        float sc0 = float(s0[g]);
        float sc1 = float(s1[g]);
        float4 w0a = float4(*reinterpret_cast<device const char4*>(w0 + idx)) * sc0;
        float4 w0b = float4(*reinterpret_cast<device const char4*>(w0 + idx + 4u)) * sc0;
        float4 w1a = float4(*reinterpret_cast<device const char4*>(w1 + idx)) * sc1;
        float4 w1b = float4(*reinterpret_cast<device const char4*>(w1 + idx + 4u)) * sc1;

        #pragma clang loop unroll(full)
        for (uint m = 0u; m < M_STATIC; ++m) {
            device const bfloat* xm = x + (ulong)m * (ulong)k_dim + idx;
            float4 xa = float4(*reinterpret_cast<device const bfloat4*>(xm));
            float4 xb = float4(*reinterpret_cast<device const bfloat4*>(xm + 4u));
            acc0[m] += dot(xa, w0a) + dot(xb, w0b);
            acc1[m] += dot(xa, w1a) + dot(xb, w1b);
        }
    }

    float b0 = (has_bias != 0u) ? float(bias[r0]) : 0.0f;
    float b1 = (has_bias != 0u) ? float(bias[r1]) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M_STATIC; ++m) {
        float v0 = simd_sum(acc0[m]);
        float v1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            ulong y_base = (ulong)m * (ulong)n_dim;
            y[y_base + row0] = bfloat(v0 + b0);
            if (row0 + 1u < n_dim) y[y_base + row0 + 1u] = bfloat(v1 + b1);
        }
    }
}

/// Compile-time-M multi-row (`2 <= M <= 8`) Group-32 affine INT4 QMV.
/// Pre-scales unpacked nibbles ONCE per group (`w = q * sc + zb`) and fully unrolls `0..M_STATIC`
/// so all accumulators live in scalar registers with ZERO thread-local stack spills.
/// Grid: `(ceil(N / 8), 1, 1)`, Threadgroup: `(128, 1, 1)` (2 output rows/simdgroup = 8 rows/TG).
template <uint M_STATIC>
static inline void qmv_multi_int4_impl(
    device const bfloat* x,
    device const uint32_t* packed,
    device const bfloat* scales,
    device const bfloat* q_biases,
    device const bfloat* bias,
    device bfloat* y,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint tgid,
    uint sgitg,
    uint lane
) {
    uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim >> 5;
    uint packed_stride = k_dim >> 3;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);
    device const uint32_t* p0 = packed + (ulong)r0 * (ulong)packed_stride;
    device const uint32_t* p1 = packed + (ulong)r1 * (ulong)packed_stride;
    device const bfloat* s0 = scales + (ulong)r0 * (ulong)num_groups;
    device const bfloat* s1 = scales + (ulong)r1 * (ulong)num_groups;
    device const bfloat* z0 = q_biases + (ulong)r0 * (ulong)num_groups;
    device const bfloat* z1 = q_biases + (ulong)r1 * (ulong)num_groups;

    uint g_sub = lane >> 2;
    uint w_sub = lane & 3u;
    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M_STATIC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (uint g = g_sub; g < num_groups; g += 8u) {
        uint w_idx = (g << 2) + w_sub;
        uint k_idx = w_idx << 3;
        uint u0 = p0[w_idx];
        uint u1 = p1[w_idx];
        float sc0 = float(s0[g]), zb0 = float(z0[g]);
        float sc1 = float(s1[g]), zb1 = float(z1[g]);
        float4 w0a = fma(float4(float(u0 & 0xFu), float((u0 >> 4) & 0xFu), float((u0 >> 8) & 0xFu), float((u0 >> 12) & 0xFu)), sc0, zb0);
        float4 w0b = fma(float4(float((u0 >> 16) & 0xFu), float((u0 >> 20) & 0xFu), float((u0 >> 24) & 0xFu), float(u0 >> 28)), sc0, zb0);
        float4 w1a = fma(float4(float(u1 & 0xFu), float((u1 >> 4) & 0xFu), float((u1 >> 8) & 0xFu), float((u1 >> 12) & 0xFu)), sc1, zb1);
        float4 w1b = fma(float4(float((u1 >> 16) & 0xFu), float((u1 >> 20) & 0xFu), float((u1 >> 24) & 0xFu), float(u1 >> 28)), sc1, zb1);

        #pragma clang loop unroll(full)
        for (uint m = 0u; m < M_STATIC; ++m) {
            device const bfloat* xm = x + (ulong)m * (ulong)k_dim + k_idx;
            float4 xa = float4(*reinterpret_cast<device const bfloat4*>(xm));
            float4 xb = float4(*reinterpret_cast<device const bfloat4*>(xm + 4u));
            acc0[m] += dot(xa, w0a) + dot(xb, w0b);
            acc1[m] += dot(xa, w1a) + dot(xb, w1b);
        }
    }

    float b0 = (has_bias != 0u) ? float(bias[r0]) : 0.0f;
    float b1 = (has_bias != 0u) ? float(bias[r1]) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M_STATIC; ++m) {
        float v0 = simd_sum(acc0[m]);
        float v1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            ulong y_base = (ulong)m * (ulong)n_dim;
            y[y_base + row0] = bfloat(v0 + b0);
            if (row0 + 1u < n_dim) y[y_base + row0 + 1u] = bfloat(v1 + b1);
        }
    }
}

#define DEFINE_QMV_MULTI_INT8(M) \
kernel void qmv_m##M##_int8_g32_bf16( \
    device const bfloat* x [[buffer(0)]], \
    device const int8_t* w [[buffer(1)]], \
    device const bfloat* scales [[buffer(2)]], \
    device const bfloat* bias [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], \
    constant uint& k_dim [[buffer(5)]], \
    constant uint& n_dim [[buffer(6)]], \
    constant uint& has_bias [[buffer(7)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sgitg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { qmv_multi_int8_impl<M>(x, w, scales, bias, y, k_dim, n_dim, has_bias, tgid, sgitg, lane); }

#define DEFINE_QMV_MULTI_INT4(M) \
kernel void qmv_m##M##_int4_g32_bf16( \
    device const bfloat* x [[buffer(0)]], \
    device const uint32_t* packed [[buffer(1)]], \
    device const bfloat* scales [[buffer(2)]], \
    device const bfloat* q_biases [[buffer(3)]], \
    device const bfloat* bias [[buffer(4)]], \
    device bfloat* y [[buffer(5)]], \
    constant uint& k_dim [[buffer(6)]], \
    constant uint& n_dim [[buffer(7)]], \
    constant uint& has_bias [[buffer(8)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint sgitg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { qmv_multi_int4_impl<M>(x, packed, scales, q_biases, bias, y, k_dim, n_dim, has_bias, tgid, sgitg, lane); }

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

/// Portable Metal 3 tiled `32x32x32` `simdgroup_float8x8` Group-32 INT8 QMM (`BK == 32 == group_size`).
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int8_g32_m3_bf16(
    device const bfloat* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, BK_PAD = 36u;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1, sg_n = sgitg & 1u;
    uint num_groups = k_dim >> 5;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < num_groups; ++g) {
        uint k0 = g << 5;
        for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
            uint r = idx / BK, c = idx % BK;
            uint gr = row0 + r, gc = col0 + r;
            threadgroup float* da = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                *reinterpret_cast<threadgroup float4*>(da) =
                    float4(*reinterpret_cast<device const bfloat4*>(x + (ulong)gr * k_dim + k0 + c));
            } else {
                *reinterpret_cast<threadgroup float4*>(da) = float4(0.0f);
            }
            threadgroup float* db = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                float sc = float(scales[(ulong)gc * num_groups + g]);
                char4 qv = *reinterpret_cast<device const char4*>(w + (ulong)gc * k_dim + k0 + c);
                *reinterpret_cast<threadgroup float4*>(db) = float4(qv) * sc;
            } else {
                *reinterpret_cast<threadgroup float4*>(db) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16u + 0u) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16u + 8u) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16u + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n * 16u + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN, c = idx % BN;
        uint gr = row0 + r, gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float v = sA[idx];
            if (has_bias != 0u) v += float(bias[gc]);
            y[(ulong)gr * n_dim + gc] = bfloat(v);
        }
    }
}

/// Portable Metal 3 tiled `32x32x32` `simdgroup_float8x8` Group-32 INT4 QMM.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int4_g32_m3_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint32_t* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* q_biases [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, BK_PAD = 36u;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1, sg_n = sgitg & 1u;
    uint num_groups = k_dim >> 5;
    uint packed_stride = k_dim >> 3;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < num_groups; ++g) {
        uint k0 = g << 5;
        // 128 threads load 32x32 sA (8 elems/thread) and dequantize 32x32 sB (1 uint32 = 8 nibbles/thread!)
        uint r = tid >> 2;
        uint w_sub = tid & 3u;
        uint c = w_sub << 3;
        uint gr = row0 + r, gc = col0 + r;
        threadgroup float* da = sA + r * BK_PAD + c;
        if (gr < m_dim) {
            device const bfloat* xp = x + (ulong)gr * k_dim + k0 + c;
            *reinterpret_cast<threadgroup float4*>(da) = float4(*reinterpret_cast<device const bfloat4*>(xp));
            *reinterpret_cast<threadgroup float4*>(da + 4u) = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
        } else {
            *reinterpret_cast<threadgroup float4*>(da) = float4(0.0f);
            *reinterpret_cast<threadgroup float4*>(da + 4u) = float4(0.0f);
        }
        threadgroup float* db = sB + r * BK_PAD + c;
        if (gc < n_dim) {
            float sc = float(scales[(ulong)gc * num_groups + g]);
            float qb = float(q_biases[(ulong)gc * num_groups + g]);
            uint u = packed[(ulong)gc * packed_stride + (g << 2) + w_sub];
            *reinterpret_cast<threadgroup float4*>(db) = fma(
                float4(float(u & 0xFu), float((u >> 4) & 0xFu), float((u >> 8) & 0xFu), float((u >> 12) & 0xFu)),
                sc, qb
            );
            *reinterpret_cast<threadgroup float4*>(db + 4u) = fma(
                float4(float((u >> 16) & 0xFu), float((u >> 20) & 0xFu), float((u >> 24) & 0xFu), float(u >> 28)),
                sc, qb
            );
        } else {
            *reinterpret_cast<threadgroup float4*>(db) = float4(0.0f);
            *reinterpret_cast<threadgroup float4*>(db + 4u) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16u + 0u) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16u + 8u) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16u + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n * 16u + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN, c = idx % BN;
        uint gr = row0 + r, gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float v = sA[idx];
            if (has_bias != 0u) v += float(bias[gc]);
            y[(ulong)gr * n_dim + gc] = bfloat(v);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX tiled `32x32x32` Group-32 INT8 QMM (direct-device X + TG dequantized BF16 W).
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int8_g32_nax_bf16(
    device const bfloat* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    uint num_groups = k_dim >> 5;
    threadgroup bfloat sB[BN * BK];

    using DevBf16T = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T  = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);
    auto tB = TgBf16T(sB, dextents<int, 2>(int(BK), int(BN)), array<int, 2>{1, int(BK)});

    uint r = tid >> 2;
    uint c = (tid & 3u) << 3;
    uint gc = col0 + r;

    for (uint g = 0u; g < num_groups; ++g) {
        uint k0 = g << 5;
        threadgroup bfloat* dst = sB + r * BK + c;
        if (gc < n_dim) {
            float sc = float(scales[(ulong)gc * num_groups + g]);
            device const int8_t* wp = w + (ulong)gc * k_dim + k0 + c;
            char4 qa = *reinterpret_cast<device const char4*>(wp);
            char4 qb = *reinterpret_cast<device const char4*>(wp + 4u);
            *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(float4(qa) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(float4(qb) * sc);
        } else {
            *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(0.0bf);
            *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(int(BK), m_rem), array<int, 2>{1, int(k_dim)});
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < m_dim && gn < n_dim) {
                float v = cT[i];
                if (has_bias != 0u) v += float(bias[gn]);
                y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(v);
            }
        }
    }
}

/// Metal 4 NAX tiled `32x32x32` Group-32 INT4 QMM (direct-device X + TG dequantized BF16 W).
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int4_g32_nax_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint32_t* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* q_biases [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    uint num_groups = k_dim >> 5;
    uint packed_stride = k_dim >> 3;
    threadgroup bfloat sB[BN * BK];

    using DevBf16T = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T  = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);
    auto tB = TgBf16T(sB, dextents<int, 2>(int(BK), int(BN)), array<int, 2>{1, int(BK)});

    uint r = tid >> 2;
    uint w_sub = tid & 3u;
    uint c = w_sub << 3;
    uint gc = col0 + r;

    for (uint g = 0u; g < num_groups; ++g) {
        uint k0 = g << 5;
        threadgroup bfloat* dst = sB + r * BK + c;
        if (gc < n_dim) {
            float sc = float(scales[(ulong)gc * num_groups + g]);
            float qb = float(q_biases[(ulong)gc * num_groups + g]);
            uint u = packed[(ulong)gc * packed_stride + (g << 2) + w_sub];
            *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(fma(
                float4(float(u & 0xFu), float((u >> 4) & 0xFu), float((u >> 8) & 0xFu), float((u >> 12) & 0xFu)),
                sc, qb
            ));
            *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(fma(
                float4(float((u >> 16) & 0xFu), float((u >> 20) & 0xFu), float((u >> 24) & 0xFu), float(u >> 28)),
                sc, qb
            ));
        } else {
            *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(0.0bf);
            *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(int(BK), m_rem), array<int, 2>{1, int(k_dim)});
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < m_dim && gn < n_dim) {
                float v = cT[i];
                if (has_bias != 0u) v += float(bias[gn]);
                y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(v);
            }
        }
    }
}

/// Metal 4 NAX tiled `64x64x32` Group-32 INT8 QMM (4x higher arithmetic intensity for DiT).
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int8_g32_nax_64_bf16(
    device const bfloat* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    uint num_groups = k_dim >> 5;
    threadgroup bfloat sB[BN * BK];

    using DevBf16T = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T  = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);
    auto tB = TgBf16T(sB, dextents<int, 2>(int(BK), int(BN)), array<int, 2>{1, int(BK)});

    uint r0 = tid >> 2;
    uint c = (tid & 3u) << 3;

    for (uint g = 0u; g < num_groups; ++g) {
        uint k0 = g << 5;
        #pragma clang loop unroll(full)
        for (uint half_n = 0u; half_n < 2u; ++half_n) {
            uint r = r0 + half_n * 32u;
            uint gc = col0 + r;
            threadgroup bfloat* dst = sB + r * BK + c;
            if (gc < n_dim) {
                float sc = float(scales[(ulong)gc * num_groups + g]);
                device const int8_t* wp = w + (ulong)gc * k_dim + k0 + c;
                char4 qa = *reinterpret_cast<device const char4*>(wp);
                char4 qb = *reinterpret_cast<device const char4*>(wp + 4u);
                *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(float4(qa) * sc);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(float4(qb) * sc);
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(0.0bf);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(int(BK), m_rem), array<int, 2>{1, int(k_dim)});
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < m_dim && gn < n_dim) {
                float v = cT[i];
                if (has_bias != 0u) v += float(bias[gn]);
                y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(v);
            }
        }
    }
}

/// Metal 4 NAX tiled `64x64x32` Group-32 INT4 QMM (4x higher arithmetic intensity for DiT/prefill).
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int4_g32_nax_64_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint32_t* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* q_biases [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    uint num_groups = k_dim >> 5;
    uint packed_stride = k_dim >> 3;
    threadgroup bfloat sB[BN * BK];

    using DevBf16T = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T  = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);
    auto tB = TgBf16T(sB, dextents<int, 2>(int(BK), int(BN)), array<int, 2>{1, int(BK)});

    uint r0 = tid >> 2;
    uint w_sub = tid & 3u;
    uint c = w_sub << 3;

    for (uint g = 0u; g < num_groups; ++g) {
        uint k0 = g << 5;
        #pragma clang loop unroll(full)
        for (uint half_n = 0u; half_n < 2u; ++half_n) {
            uint r = r0 + half_n * 32u;
            uint gc = col0 + r;
            threadgroup bfloat* dst = sB + r * BK + c;
            if (gc < n_dim) {
                float sc = float(scales[(ulong)gc * num_groups + g]);
                float qb = float(q_biases[(ulong)gc * num_groups + g]);
                uint u = packed[(ulong)gc * packed_stride + (g << 2) + w_sub];
                *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(fma(
                    float4(float(u & 0xFu), float((u >> 4) & 0xFu), float((u >> 8) & 0xFu), float((u >> 12) & 0xFu)),
                    sc, qb
                ));
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(fma(
                    float4(float((u >> 16) & 0xFu), float((u >> 20) & 0xFu), float((u >> 24) & 0xFu), float(u >> 28)),
                    sc, qb
                ));
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(0.0bf);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(int(BK), m_rem), array<int, 2>{1, int(k_dim)});
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < m_dim && gn < n_dim) {
                float v = cT[i];
                if (has_bias != 0u) v += float(bias[gn]);
                y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(v);
            }
        }
    }
}
#endif

/// Plain Qwen3 RMSNorm (`weight * x / sqrt(mean(x^2) + eps)`, NO `+ 1.0` offset) for DSpark.
/// Safe in-place (`x == y`).
/// Grid: `(num_rows, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_plain_bf16(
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
    if ((dim & 3u) == 0u) {
        uint d4 = dim >> 2;
        for (uint i = tid; i < d4; i += tg_size) {
            float4 xv = float4(*reinterpret_cast<device const bfloat4*>(x + base + (i << 2)));
            partial += dot(xv, xv);
        }
    } else {
        for (uint d = tid; d < dim; d += tg_size) {
            float v = float(x[base + d]);
            partial = fma(v, v, partial);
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
            float4 xv = float4(*reinterpret_cast<device const bfloat4*>(x + base + off));
            float4 wv = float4(*reinterpret_cast<device const bfloat4*>(weight + off));
            *reinterpret_cast<device bfloat4*>(y + base + off) = bfloat4(xv * inv_rms * wv);
        }
    } else {
        for (uint d = tid; d < dim; d += tg_size) {
            y[base + d] = bfloat(float(x[base + d]) * inv_rms * float(weight[d]));
        }
    }
}

/// Fused residual add + plain Qwen3 RMSNorm (`res_out = a + b`, `norm_out = w * res_out / rms`).
/// Safe when `res_out == a`.
/// Grid: `(num_rows, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void add_rmsnorm_plain_bf16(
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
            float4 wv = float4(*reinterpret_cast<device const bfloat4*>(weight + off));
            *reinterpret_cast<device bfloat4*>(norm_out + base + off) = bfloat4(rv * inv_rms * wv);
        }
    } else {
        for (uint d = tid; d < dim; d += tg_size) {
            norm_out[base + d] = bfloat(float(res_out[base + d]) * inv_rms * float(weight[d]));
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
