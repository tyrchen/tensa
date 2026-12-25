// Native Metal 3/4 Qwen4 Vision Tower & Interleaved MRoPE / QSA Indexer 3D kernels
// (`clade:DES-508`).
//   1. `vision_bf16_gemm_bias_native`: hardware `simdgroup_bfloat8x8` 64x64 tiled BF16 GEMM
//      `Y = X @ W^T + bias` with fused epilogue (`none | gelu_tanh | gelu_erf | residual_add`).
//   2. `vision_pos_interp_add_bf16_native`: 4-tap bilinear `pos_embed` gather + add in-place.
//   3. `vision_layernorm_bf16_native`: FP32-reduced standard LayerNorm (`eps = 1e-6`).
//   4. `vision_qkv_rope2d_split_bf16_native`: QKV unpack + 2D Axial RoPE (`head_dim = 72`) -> BSHD.
//   5. `vision_bidir_flash_attn_bf16_native`: packed `cu_seqlens` bidirectional FlashAttention-2.
//   6. `vision_scatter_hc_tile_bf16_native`: scatter visual embeddings into 4-stream `h_stream`.
//   7. `qsa_qk_norm_mrope_kv_write_native` & `qsa_qk_norm_rope_offset_kv_write_native`:
//      Interleaved 3D MRoPE prefill & decoupled `rope_delta` 1D decode/text RoPE.
//   8. `qsa_indexer_update_blocks_mrope_native` & `qsa_indexer_prep_q_mrope_native`:
//      group-start 3D MRoPE for QSA sparse indexer blocks & queries.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

struct VisionGemmParams {
    uint M;
    uint N;
    uint K;
    uint epilogue; // 0=none, 1=gelu_tanh, 2=gelu_erf, 3=residual_add
};

struct VisionPosInterpParams {
    uint N;
    uint D;
    uint table_len;
    uint _pad0;
};

struct VisionNormParams {
    uint N;
    uint D;
    float eps;
    uint _pad0;
};

struct VisionRope2dParams {
    uint N;
    uint num_heads;
    uint head_dim;
    uint _pad0;
};

struct VisionAttnParams {
    uint N;
    uint num_imgs;
    uint num_heads;
    uint head_dim;
    float scale;
    uint _pad0;
};

struct VisionScatterParams {
    uint num_vis;
    uint D;
    uint HC;
    uint S;
};

struct QsaBaseParams {
    uint S;
    uint HQ;
    uint HK;
    uint D;
    uint in_stride;
    uint k_off;
    uint v_off;
    uint rotary_dim;
    uint offset;
    uint max_ctx;
    float eps;
    float log_theta_inv;
    float scale;
};

struct QsaMropeParams {
    QsaBaseParams base;
    uint mrope_t;
    uint mrope_h;
    uint mrope_w;
};

struct QsaRopeOffsetParams {
    QsaBaseParams base;
    int rope_pos_base;
    uint _pad0;
    uint _pad1;
};

struct IndexerBaseParams {
    uint S;
    uint in_stride;
    uint idx_off;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint r;
    uint prev_offset;
    uint n_blocks;
    uint block_topk;
    float eps;
    float log_theta_inv;
    float scale;
};

struct IndexerMropeParams {
    IndexerBaseParams base;
    uint mrope_t;
    uint mrope_h;
    uint mrope_w;
};

static inline float vision_gelu_tanh(float x) {
    // PyTorch `gelu(approximate="tanh")`: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // Clamp `inner` to [-15, 15] so Metal fast-math `tanh` never overflows `exp(2*inner) -> NaN`.
    if (x >= 10.0f) {
        return x;
    }
    if (x <= -10.0f) {
        return 0.0f;
    }
    const float k = 0.7978845608028654f;
    float inner = clamp(k * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

static inline float vision_erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (`|err| <= 1.5e-7`, matching `erff` within BF16 precision).
    float ax = min(abs(x), 10.0f);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t
                  + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return (x >= 0.0f) ? y : -y;
}

static inline float vision_gelu_erf(float x) {
    return 0.5f * x * (1.0f + vision_erf_approx(x * 0.7071067811865475f));
}

static inline float vision_apply_epilogue(float v, uint epilogue, float res) {
    if (epilogue == 1u) {
        return vision_gelu_tanh(v);
    }
    if (epilogue == 2u) {
        return vision_gelu_erf(v);
    }
    if (epilogue == 3u) {
        return v + res;
    }
    return v;
}

static inline uint mrope_axis_for_pair(uint j, uint s_h, uint s_w) {
    if ((j % 3u) == 1u && j < s_h * 3u) {
        return 1u;
    }
    if ((j % 3u) == 2u && j < s_w * 3u) {
        return 2u;
    }
    return 0u;
}

// ---------------------------------------------------------------------------
// 1. Hardware-Tiled BF16 GEMM + Bias + Fused Epilogue
//    Y[M, N] = epilogue(X[M, K] @ W[N, K]^T + bias[N], residual[M, N])
//    Grid (threadgroups): (ceil(N / 64), ceil(M / 64), 1), Threadgroup: (32, 4, 1).
//    4 simdgroups each compute a 32x32 output tile via `simdgroup_bfloat8x8` -> `float8x8`.
// ---------------------------------------------------------------------------

kernel void vision_bf16_gemm_bias_native(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    const device bfloat* residual [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant VisionGemmParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint A_STRIDE = 40u; // 32 + 8 padding to eliminate bank conflicts
    constexpr uint B_STRIDE = 40u;

    uint m_base = tgid.y * BM;
    uint n_base = tgid.x * BN;
    if (m_base >= p.M || n_base >= p.N) {
        return;
    }

    threadgroup bfloat As[BM * A_STRIDE];
    threadgroup bfloat Bs[BN * B_STRIDE];
    threadgroup float Cs[BM * BN];

    uint sg_m = (sg_id >> 1) * 32u;
    uint sg_n = (sg_id & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint tid = sg_id * 32u + lane; // 0..127
    // Each of 128 threads loads 16 elements of As (64*32 / 128 = 16) and 16 elements of Bs.
    uint load_row_base = tid >> 2;   // 0..31 (2 rows per thread: +0, +32)
    uint load_col_base = (tid & 3u) * 8u; // 0, 8, 16, 24

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        bool full_k = (k0 + BK <= p.K);
        #pragma clang loop unroll(full)
        for (uint r_step = 0u; r_step < 2u; ++r_step) {
            uint r = load_row_base + r_step * 32u;
            uint gm = m_base + r;
            uint gn = n_base + r;
            if (full_k && gm < p.M) {
                const device bfloat4* xp4 = reinterpret_cast<const device bfloat4*>(
                    x + size_t(gm) * size_t(p.K) + k0 + load_col_base
                );
                threadgroup bfloat4* ap4 = reinterpret_cast<threadgroup bfloat4*>(
                    As + r * A_STRIDE + load_col_base
                );
                ap4[0] = xp4[0];
                ap4[1] = xp4[1];
            } else {
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 8u; ++c) {
                    uint gk = k0 + load_col_base + c;
                    As[r * A_STRIDE + load_col_base + c] =
                        (gm < p.M && gk < p.K) ? x[size_t(gm) * size_t(p.K) + gk] : bfloat(0.0f);
                }
            }
            if (full_k && gn < p.N) {
                const device bfloat4* wp4 = reinterpret_cast<const device bfloat4*>(
                    w + size_t(gn) * size_t(p.K) + k0 + load_col_base
                );
                threadgroup bfloat4* bp4 = reinterpret_cast<threadgroup bfloat4*>(
                    Bs + r * B_STRIDE + load_col_base
                );
                bp4[0] = wp4[0];
                bp4[1] = wp4[1];
            } else {
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 8u; ++c) {
                    uint gk = k0 + load_col_base + c;
                    Bs[r * B_STRIDE + load_col_base + c] =
                        (gn < p.N && gk < p.K) ? w[size_t(gn) * size_t(p.K) + gk] : bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 a_frag[4];
            simdgroup_bfloat8x8 b_frag[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(a_frag[i], As + (sg_m + i * 8u) * A_STRIDE + kk, A_STRIDE);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(
                    b_frag[j],
                    Bs + (sg_n + j * 8u) * B_STRIDE + kk,
                    B_STRIDE,
                    ulong2(0, 0),
                    true
                );
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators into shared Cs[64][64], then coalesce bias + epilogue writeback.
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], Cs + (sg_m + i * 8u) * BN + (sg_n + j * 8u), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gm = m_base + r;
        uint gn = n_base + c;
        if (gm < p.M && gn < p.N) {
            float v = Cs[idx] + float(bias[gn]);
            float res = (p.epilogue == 3u) ? float(residual[size_t(gm) * size_t(p.N) + gn]) : 0.0f;
            y[size_t(gm) * size_t(p.N) + gn] = bfloat(vision_apply_epilogue(v, p.epilogue, res));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 4-Tap Bilinear Position Embedding Gather + In-Place Add
//    Grid: (D, N, 1), Threadgroup: (min(D, 256), 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_pos_interp_add_bf16_native(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* pos_table [[buffer(1)]],
    const device uint* interp_indices [[buffer(2)]],
    const device float* interp_weights [[buffer(3)]],
    constant VisionPosInterpParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint n = gid.y;
    if (d >= p.D || n >= p.N) {
        return;
    }
    uint base4 = n * 4u;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint tap = 0u; tap < 4u; ++tap) {
        uint idx = interp_indices[base4 + tap];
        float w = interp_weights[base4 + tap];
        if (idx < p.table_len && w != 0.0f) {
            acc = fma(float(pos_table[size_t(idx) * size_t(p.D) + d]), w, acc);
        }
    }
    size_t off = size_t(n) * size_t(p.D) + d;
    hidden[off] = bfloat(float(hidden[off]) + acc);
}

// ---------------------------------------------------------------------------
// 3. Standard LayerNorm (BF16 -> BF16, FP32 mean/variance reduction)
//    Grid (threadgroups): (N, 1, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_layernorm_bf16_native(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* b [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant VisionNormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (tgid >= p.N) {
        return;
    }
    const device bfloat* row_x = x + size_t(tgid) * size_t(p.D);
    device bfloat* row_y = y + size_t(tgid) * size_t(p.D);

    float local_sum = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        local_sum += float(row_x[d]);
    }
    float sg_sum = simd_sum(local_sum);
    threadgroup float tg_buf[8];
    if (lane == 0u) {
        tg_buf[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = 0.0f;
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) {
            tg_buf[0] = tot / float(p.D);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mean = tg_buf[0];

    float local_var = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float diff = float(row_x[d]) - mean;
        local_var = fma(diff, diff, local_var);
    }
    float sg_var = simd_sum(local_var);
    if (lane == 0u) {
        tg_buf[sg_id] = sg_var;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) {
            tg_buf[0] = rsqrt(tot / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = tg_buf[0];

    for (uint d = tid; d < p.D; d += 256u) {
        float norm = (float(row_x[d]) - mean) * inv_std;
        row_y[d] = bfloat(fma(norm, float(w[d]), float(b[d])));
    }
}

// ---------------------------------------------------------------------------
// 4. QKV Unpack + 2D Axial Vision RoPE (`head_dim = 72`, full rotation) -> BSHD Q/K/V
//    Input `qkv` layout: `[N, 3, num_heads, head_dim]` matching `nn.Linear(D, 3*D)` reshaped as
//    `(N, 3, H, HD)`.
//    Grid: (half_d, num_heads, N), Threadgroup: (min(half_d, 64), 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_qkv_rope2d_split_bf16_native(
    const device bfloat* qkv [[buffer(0)]],
    const device uint* pos_hw [[buffer(1)]],
    const device float* inv_freq [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_out [[buffer(4)]],
    device bfloat* v_out [[buffer(5)]],
    constant VisionRope2dParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint j = gid.x; // 0 .. head_dim/2
    uint h = gid.y; // 0 .. num_heads
    uint n = gid.z; // 0 .. N
    uint half_d = p.head_dim >> 1;
    uint quarter_d = p.head_dim >> 2;
    if (j >= half_d || h >= p.num_heads || n >= p.N) {
        return;
    }

    float coord = (j < quarter_d) ? float(pos_hw[n * 2u]) : float(pos_hw[n * 2u + 1u]);
    float freq = inv_freq[(j < quarter_d) ? j : (j - quarter_d)];
    float angle = coord * freq;
    float cv;
    float sv = sincos(angle, cv);

    size_t h_stride = size_t(p.num_heads) * size_t(p.head_dim);
    size_t q_base = size_t(n) * 3u * h_stride + size_t(h) * size_t(p.head_dim);
    size_t k_base = q_base + h_stride;
    size_t v_base = k_base + h_stride;
    size_t dst_base = (size_t(n) * size_t(p.num_heads) + size_t(h)) * size_t(p.head_dim);

    float q0 = float(qkv[q_base + j]);
    float q1 = float(qkv[q_base + j + half_d]);
    q_out[dst_base + j] = bfloat(q0 * cv - q1 * sv);
    q_out[dst_base + j + half_d] = bfloat(q0 * sv + q1 * cv);

    float k0 = float(qkv[k_base + j]);
    float k1 = float(qkv[k_base + j + half_d]);
    k_out[dst_base + j] = bfloat(k0 * cv - k1 * sv);
    k_out[dst_base + j + half_d] = bfloat(k0 * sv + k1 * cv);

    v_out[dst_base + j] = qkv[v_base + j];
    v_out[dst_base + j + half_d] = qkv[v_base + j + half_d];
}

// ---------------------------------------------------------------------------
// 5. Packed `cu_seqlens` Bidirectional FlashAttention-2 (O(1) extra VRAM!)
//    Grid (threadgroups): (1, num_heads, N), Threadgroup: (256, 1, 1) (8 simdgroups).
//    Supports arbitrary `head_dim <= 128` (Qwen4 ViT uses `head_dim = 72`, 3 floats/lane).
// ---------------------------------------------------------------------------

kernel void vision_bidir_flash_attn_bf16_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_in [[buffer(1)]],
    const device bfloat* v_in [[buffer(2)]],
    const device uint* cu_seqlens [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant VisionAttnParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8u;
    uint h = tgid.y;
    uint qi = tgid.z;
    if (h >= p.num_heads || qi >= p.N) {
        return;
    }

    // Locate packed segment `[seg_start, seg_end)` containing `qi`.
    uint seg_start = 0u;
    uint seg_end = p.N;
    for (uint img = 0u; img < p.num_imgs; ++img) {
        uint s0 = cu_seqlens[img];
        uint s1 = cu_seqlens[img + 1u];
        if (qi >= s0 && qi < s1) {
            seg_start = s0;
            seg_end = s1;
            break;
        }
    }

    size_t tok_stride = size_t(p.num_heads) * size_t(p.head_dim);
    const device bfloat* q_ptr = q_in + size_t(qi) * tok_stride + size_t(h) * size_t(p.head_dim);

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) {
            qv[i] = float(q_ptr[d]) * p.scale;
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint kj = seg_start + sg_id; kj < seg_end; kj += NSG) {
        size_t kv_off = size_t(kj) * tok_stride + size_t(h) * size_t(p.head_dim);
        const device bfloat* kp = k_in + kv_off;
        const device bfloat* vp = v_in + kv_off;

        float dot = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                dot = fma(qv[i], float(kp[d]), dot);
            }
        }
        float score = simd_sum(dot);
        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][128];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) {
            tg_o[sg_id][d] = o_acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_max = -1e30f;
        for (uint s = 0u; s < NSG; ++s) {
            g_max = max(g_max, tg_m[s]);
        }
        float g_l = 0.0f;
        float scale_s[NSG];
        for (uint s = 0u; s < NSG; ++s) {
            float sc = (tg_l[s] > 0.0f) ? exp(tg_m[s] - g_max) : 0.0f;
            scale_s[s] = sc;
            g_l = fma(tg_l[s], sc, g_l);
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device bfloat* out_ptr = out + size_t(qi) * tok_stride + size_t(h) * size_t(p.head_dim);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                float acc = 0.0f;
                for (uint s = 0u; s < NSG; ++s) {
                    acc = fma(tg_o[s][d], scale_s[s], acc);
                }
                out_ptr[d] = bfloat(acc * inv_l);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Scatter Visual Embeddings into 4-Stream HC Residual `h_stream[S, HC * D]`
//    Grid: (D, num_vis, 1), Threadgroup: (min(D, 256), 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_scatter_hc_tile_bf16_native(
    const device bfloat* vis_embeds [[buffer(0)]],
    const device uint* vis_slots [[buffer(1)]],
    device bfloat* h_stream [[buffer(2)]],
    constant VisionScatterParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint v = gid.y;
    if (d >= p.D || v >= p.num_vis) {
        return;
    }
    uint slot = vis_slots[v];
    if (slot >= p.S) {
        return;
    }
    bfloat val = vis_embeds[size_t(v) * size_t(p.D) + d];
    size_t row_base = size_t(slot) * size_t(p.HC) * size_t(p.D);
    for (uint c = 0u; c < p.HC; ++c) {
        h_stream[row_base + size_t(c) * size_t(p.D) + d] = val;
    }
}

// ---------------------------------------------------------------------------
// 7a. QSA Q/K RMSNorm + 3D Interleaved MRoPE + Direct KV-Cache Write
//     `pos_ids_3d` has layout `[3, S]` (`T = [0..S]`, `H = [S..2S]`, `W = [2S..3S]`).
//     Grid: (32, HQ + 2 * HK, S), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void qsa_qk_norm_mrope_kv_write_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    const device int* pos_ids_3d [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]],
    device bfloat* k_cache [[buffer(5)]],
    device bfloat* v_cache [[buffer(6)]],
    constant QsaMropeParams& pm [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    QsaBaseParams p = pm.base;
    uint head_slot = gid.y;
    uint s = gid.z;
    if (s >= p.S || head_slot >= p.HQ + 2u * p.HK) {
        return;
    }

    size_t tok_base = size_t(s) * size_t(p.in_stride);
    uint kv_pos = p.offset + s;

    if (head_slot >= p.HQ + p.HK) {
        uint vh = head_slot - (p.HQ + p.HK);
        const device bfloat* v_in = proj_all + tok_base + p.v_off + size_t(vh) * size_t(p.D);
        device bfloat* v_dst =
            v_cache + (size_t(vh) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D);
        uint d4 = p.D >> 2;
        const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(v_in);
        device bfloat4* vd4 = reinterpret_cast<device bfloat4*>(v_dst);
        for (uint i = lane; i < d4; i += 32u) {
            vd4[i] = vs4[i];
        }
        return;
    }

    bool is_q = (head_slot < p.HQ);
    uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const device bfloat* in_ptr = is_q
        ? (proj_all + tok_base + size_t(h_idx) * size_t(2u * p.D))
        : (proj_all + tok_base + p.k_off + size_t(h_idx) * size_t(p.D));
    const device bfloat* w_ptr = is_q ? q_w : k_w;
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(s) * size_t(p.HQ) + size_t(h_idx)) * size_t(p.D))
        : (k_cache + (size_t(h_idx) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D));

    float pos3[3] = {
        float(pos_ids_3d[s]),
        float(pos_ids_3d[p.S + s]),
        float(pos_ids_3d[2u * p.S + s])
    };

    if (p.D == 256u && p.rotary_dim == 64u) {
        float xv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float v = float(in_ptr[lane + i * 32u]);
            xv[i] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
        float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
        float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32u]);
        uint ax = mrope_axis_for_pair(lane, pm.mrope_h, pm.mrope_w);
        float angle = pos3[ax] * exp2(float(lane) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[lane] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[lane + 32u] = bfloat(x0 * s_val + x1 * c_val);
        #pragma clang loop unroll(full)
        for (uint i = 2u; i < 8u; ++i) {
            uint d = lane + i * 32u;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        float v = float(in_ptr[d]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
    uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32u) {
        float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        uint ax = mrope_axis_for_pair(j, pm.mrope_h, pm.mrope_w);
        float angle = pos3[ax] * exp2(float(j) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[j] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[j + half_rot] = bfloat(x0 * s_val + x1 * c_val);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32u) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// ---------------------------------------------------------------------------
// 7b. QSA Q/K RMSNorm + Decoupled 1D RoPE Offset + Direct KV-Cache Write
//     Used when `rope_delta != 0` on 1D post-image text chunks, Decode, and MTP.
//     Grid: (32, HQ + 2 * HK, S), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void qsa_qk_norm_rope_offset_kv_write_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]],
    device bfloat* v_cache [[buffer(5)]],
    constant QsaRopeOffsetParams& po [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    QsaBaseParams p = po.base;
    uint head_slot = gid.y;
    uint s = gid.z;
    if (s >= p.S || head_slot >= p.HQ + 2u * p.HK) {
        return;
    }

    size_t tok_base = size_t(s) * size_t(p.in_stride);
    uint kv_pos = p.offset + s;
    float rope_pos = float(po.rope_pos_base + int(s));

    if (head_slot >= p.HQ + p.HK) {
        uint vh = head_slot - (p.HQ + p.HK);
        const device bfloat* v_in = proj_all + tok_base + p.v_off + size_t(vh) * size_t(p.D);
        device bfloat* v_dst =
            v_cache + (size_t(vh) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D);
        uint d4 = p.D >> 2;
        const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(v_in);
        device bfloat4* vd4 = reinterpret_cast<device bfloat4*>(v_dst);
        for (uint i = lane; i < d4; i += 32u) {
            vd4[i] = vs4[i];
        }
        return;
    }

    bool is_q = (head_slot < p.HQ);
    uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const device bfloat* in_ptr = is_q
        ? (proj_all + tok_base + size_t(h_idx) * size_t(2u * p.D))
        : (proj_all + tok_base + p.k_off + size_t(h_idx) * size_t(p.D));
    const device bfloat* w_ptr = is_q ? q_w : k_w;
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(s) * size_t(p.HQ) + size_t(h_idx)) * size_t(p.D))
        : (k_cache + (size_t(h_idx) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D));

    if (p.D == 256u && p.rotary_dim == 64u) {
        float xv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float v = float(in_ptr[lane + i * 32u]);
            xv[i] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
        float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
        float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32u]);
        float angle = rope_pos * exp2(float(lane) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[lane] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[lane + 32u] = bfloat(x0 * s_val + x1 * c_val);
        #pragma clang loop unroll(full)
        for (uint i = 2u; i < 8u; ++i) {
            uint d = lane + i * 32u;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        float v = float(in_ptr[d]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
    uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32u) {
        float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        float angle = rope_pos * exp2(float(j) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[j] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[j + half_rot] = bfloat(x0 * s_val + x1 * c_val);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32u) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// ---------------------------------------------------------------------------
// 8a. QSA Indexer Block Update with Group-Start 3D Interleaved MRoPE
//     `block_pos0[new_blocks, 3]` holds the exact `(T, H, W)` coordinates of the 0th token of
//     each newly completed `r`-token block (matching `Qwen4MoeTextQSAIndexer`).
//     Grid: (32, max(new_blocks, 1), 1), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_update_blocks_mrope_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* k_norm_w [[buffer(1)]],
    const device int* block_pos0 [[buffer(2)]],
    device bfloat* pending_k [[buffer(3)]],
    device bfloat* block_keys [[buffer(4)]],
    constant IndexerMropeParams& pm [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    IndexerBaseParams p = pm.base;
    uint prev_blocks = p.prev_offset / p.r;
    uint new_blocks = p.n_blocks - prev_blocks;
    uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    uint elems = p.head_dim >> 5; // 4 for head_dim=128

    uint b_rel = gid.y;
    if (b_rel < new_blocks) {
        uint block_idx = prev_blocks + b_rel;
        uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float inv_r = 1.0f / float(p.r);

        for (uint j = 0u; j < p.r; ++j) {
            uint global_t = first_tok + j;
            const device bfloat* src_ptr;
            if (global_t < p.prev_offset) {
                uint pend_slot = global_t - prev_blocks * p.r;
                src_ptr = pending_k + size_t(pend_slot) * size_t(p.head_dim);
            } else {
                uint local_s = global_t - p.prev_offset;
                src_ptr = proj_all + size_t(local_s) * size_t(p.in_stride) + k_col_off;
            }
            for (uint i = 0u; i < elems; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32u]) * inv_r;
            }
        }

        float sq = 0.0f;
        for (uint i = 0u; i < elems; ++i) {
            sq = fma(pooled[i], pooled[i], sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);

        device bfloat* dst = block_keys + size_t(block_idx) * size_t(p.head_dim);
        float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32u]);
        float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64u]);
        float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96u]);

        uint ax = mrope_axis_for_pair(lane, pm.mrope_h, pm.mrope_w);
        float pos = float(block_pos0[b_rel * 3u + ax]);
        float angle = pos * exp2(float(lane) * p.log_theta_inv);
        float cv;
        float sv = sincos(angle, cv);
        dst[lane]       = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32u] = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64u] = bfloat(n2);
        dst[lane + 96u] = bfloat(n3);
    }

    if (b_rel == 0u) {
        uint new_offset = p.prev_offset + p.S;
        uint tail_start = p.n_blocks * p.r;
        uint tail_len = new_offset - tail_start;
        for (uint j = 0u; j < tail_len; ++j) {
            uint global_t = tail_start + j;
            if (global_t >= p.prev_offset) {
                uint local_s = global_t - p.prev_offset;
                const device bfloat* src_ptr =
                    proj_all + size_t(local_s) * size_t(p.in_stride) + k_col_off;
                device bfloat* dst_p = pending_k + size_t(j) * size_t(p.head_dim);
                for (uint i = 0u; i < elems; ++i) {
                    dst_p[lane + i * 32u] = src_ptr[lane + i * 32u];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8b. QSA Indexer Query Prep with 3D Interleaved MRoPE
//     `pos_ids_3d` has layout `[3, S]`.
//     Grid: (32, n_heads, S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_prep_q_mrope_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    const device int* pos_ids_3d [[buffer(2)]],
    device bfloat* q_idx_out [[buffer(3)]],
    constant IndexerMropeParams& pm [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    IndexerBaseParams p = pm.base;
    uint h = gid.y;
    uint s = gid.z;
    if (h >= p.n_heads || s >= p.S) {
        return;
    }

    const device bfloat* qh =
        proj_all + size_t(s) * size_t(p.in_stride) + p.idx_off + size_t(h) * size_t(p.head_dim);
    float x0 = float(qh[lane]);
    float x1 = float(qh[lane + 32u]);
    float x2 = float(qh[lane + 64u]);
    float x3 = float(qh[lane + 96u]);
    float sq = fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3)));
    float inv_rms = rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);

    float n0 = x0 * inv_rms * float(q_norm_w[lane]) * p.scale;
    float n1 = x1 * inv_rms * float(q_norm_w[lane + 32u]) * p.scale;
    float n2 = x2 * inv_rms * float(q_norm_w[lane + 64u]) * p.scale;
    float n3 = x3 * inv_rms * float(q_norm_w[lane + 96u]) * p.scale;

    uint ax = mrope_axis_for_pair(lane, pm.mrope_h, pm.mrope_w);
    float pos = float(pos_ids_3d[ax * p.S + s]);
    float angle = pos * exp2(float(lane) * p.log_theta_inv);
    float cv;
    float sv = sincos(angle, cv);

    device bfloat* dst =
        q_idx_out + (size_t(s) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim);
    dst[lane]       = bfloat(n0 * cv - n1 * sv);
    dst[lane + 32u] = bfloat(n0 * sv + n1 * cv);
    dst[lane + 64u] = bfloat(n2);
    dst[lane + 96u] = bfloat(n3);
}
