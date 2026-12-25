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
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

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

struct IndexerRopeOffsetParams {
    IndexerBaseParams base;
    int rope_delta;
    uint straddle_block;
    int straddle_pos_t;
    int straddle_pos_h;
    int straddle_pos_w;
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
//    - Metal 4 (M5+ NAX): Zero-SMEM direct-device `mpp::tensor_ops::matmul2d<64, 64, 64>` with
//      in-register epilogue (0 B threadgroup SRAM, 0 barriers in K-loop).
//    - Metal 3.1+ (M1-M4): 4 simdgroups `simdgroup_bfloat8x8` with union-aliased SRAM (16 KiB).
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

    uint m_base = tgid.y * BM;
    uint n_base = tgid.x * BN;
    if (m_base >= p.M || n_base >= p.N) {
        return;
    }

#if __METAL_VERSION__ >= 400
    constexpr uint BK_NAX = 64u;
    int m_rem = int(min(BM, p.M - m_base));
    int n_rem = int(min(BN, p.N - n_base));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM),
        int(BN),
        int(BK_NAX),
        false, // transpose_left
        true,  // transpose_right: W is [N, K] row-major
        true,  // relaxed_precision for full-rate M5 NAX throughput
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(m_base) * size_t(p.K);
    device bfloat* w_base = const_cast<device bfloat*>(w) + size_t(n_base) * size_t(p.K);
    for (uint k0 = 0u; k0 < p.K; k0 += BK_NAX) {
        int k_rem = int(min(BK_NAX, p.K - k0));
        auto tA = DevBf16Tensor(
            x_base + k0,
            dextents<int, 2>(k_rem, m_rem),
            array<int, 2>{1, int(p.K)}
        );
        auto tB = DevBf16Tensor(
            w_base + k0,
            dextents<int, 2>(k_rem, n_rem),
            array<int, 2>{1, int(p.K)}
        );
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = m_base + uint(coord[1]);
            uint gn = n_base + uint(coord[0]);
            if (gm < p.M && gn < p.N) {
                float v = cT[i] + float(bias[gn]);
                float res =
                    (p.epilogue == 3u) ? float(residual[size_t(gm) * size_t(p.N) + gn]) : 0.0f;
                y[size_t(gm) * size_t(p.N) + gn] = bfloat(vision_apply_epilogue(v, p.epilogue, res));
            }
        }
    }
#else
    constexpr uint BK = 32u;
    constexpr uint A_STRIDE = 40u; // 32 + 8 padding to eliminate bank conflicts
    constexpr uint B_STRIDE = 40u;

    // Alias As/Bs with Cs (never live simultaneously) -> 16 KiB SRAM instead of 26.6 KiB.
    union SharedTile {
        struct {
            bfloat As[BM * A_STRIDE];
            bfloat Bs[BN * B_STRIDE];
        } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedTile smem;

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
    uint load_row_base = tid >> 2;
    uint load_col_base = (tid & 3u) * 8u;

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
                    smem.ab.As + r * A_STRIDE + load_col_base
                );
                ap4[0] = xp4[0];
                ap4[1] = xp4[1];
            } else {
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 8u; ++c) {
                    uint gk = k0 + load_col_base + c;
                    smem.ab.As[r * A_STRIDE + load_col_base + c] =
                        (gm < p.M && gk < p.K) ? x[size_t(gm) * size_t(p.K) + gk] : bfloat(0.0f);
                }
            }
            if (full_k && gn < p.N) {
                const device bfloat4* wp4 = reinterpret_cast<const device bfloat4*>(
                    w + size_t(gn) * size_t(p.K) + k0 + load_col_base
                );
                threadgroup bfloat4* bp4 = reinterpret_cast<threadgroup bfloat4*>(
                    smem.ab.Bs + r * B_STRIDE + load_col_base
                );
                bp4[0] = wp4[0];
                bp4[1] = wp4[1];
            } else {
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 8u; ++c) {
                    uint gk = k0 + load_col_base + c;
                    smem.ab.Bs[r * B_STRIDE + load_col_base + c] =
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
                simdgroup_load(a_frag[i], smem.ab.As + (sg_m + i * 8u) * A_STRIDE + kk, A_STRIDE);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(
                    b_frag[j],
                    smem.ab.Bs + (sg_n + j * 8u) * B_STRIDE + kk,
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

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], smem.Cs + (sg_m + i * 8u) * BN + (sg_n + j * 8u), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gm = m_base + r;
        uint gn = n_base + c;
        if (gm < p.M && gn < p.N) {
            float v = smem.Cs[idx] + float(bias[gn]);
            float res = (p.epilogue == 3u) ? float(residual[size_t(gm) * size_t(p.N) + gn]) : 0.0f;
            y[size_t(gm) * size_t(p.N) + gn] = bfloat(vision_apply_epilogue(v, p.epilogue, res));
        }
    }
#endif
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
// 4. QKV Unpack + 2D Axial Vision RoPE (`head_dim = 72`, full rotation) -> BHSD `[H, N, HD]` Q/K/V
//    Head-contiguous layout gives 16x tighter L1/L2 cache-line locality in FlashAttention-2.
//    Input `qkv` layout: `[N, 3, num_heads, head_dim]` matching `nn.Linear(D, 3*D)`.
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
    size_t dst_base = (size_t(h) * size_t(p.N) + size_t(n)) * size_t(p.head_dim);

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
// 5. Packed `cu_seqlens` Bidirectional Tiled FlashAttention-2 (O(1) extra VRAM!)
//    Grid (threadgroups): (1, num_heads, ceil(N / 32)), Threadgroup: (32, 4, 1) (4 simdgroups).
//    - Metal 4 (M5+ NAX): `BQ = 32, BK = 64, BD = 32` hardware `mpp::tensor_ops::matmul2d`
//      reducing K/V DRAM traffic by 32x and accelerating Q@K^T & P@V on NAX (12.5 KiB SRAM).
//    - Metal 3.1+ (M1-M4): `BQ = 32, BK = 32` SMEM-tiled K/V reuse across 32 queries (16 KiB SRAM).
//    Supports arbitrary `head_dim <= 128` (Qwen4 ViT uses `head_dim = 72`) and arbitrary unaligned
//    multi-image `cu_seqlens` segment boundaries with exact per-query masking.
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
    constexpr uint BQ = 32u;
    constexpr float NEG_INF = -1e30f;
    constexpr float NEG_CHK = -1e29f;

    uint h = tgid.y;
    uint q0 = tgid.z * BQ;
    if (h >= p.num_heads || q0 >= p.N) {
        return;
    }

    uint q_cnt = min(BQ, p.N - q0);
    uint q_last = q0 + q_cnt - 1u;
    uint tile_k_start = 0u;
    uint tile_k_end = p.N;
    for (uint img = 0u; img < p.num_imgs; ++img) {
        uint s0 = cu_seqlens[img];
        uint s1 = cu_seqlens[img + 1u];
        if (q0 >= s0 && q0 < s1) {
            tile_k_start = s0;
        }
        if (q_last >= s0 && q_last < s1) {
            tile_k_end = s1;
            break;
        }
    }

    // Per-simdgroup rows (`sg_id * 8 + r`, r in 0..8) resolve their exact image segment `[s0, s1)`.
    uint row_s0[8];
    uint row_s1[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        uint gq = q0 + sg_id * 8u + r;
        uint rs0 = tile_k_start;
        uint rs1 = tile_k_end;
        if (gq < p.N && p.num_imgs > 1u) {
            for (uint img = 0u; img < p.num_imgs; ++img) {
                uint s0 = cu_seqlens[img];
                uint s1 = cu_seqlens[img + 1u];
                if (gq >= s0 && gq < s1) {
                    rs0 = s0;
                    rs1 = s1;
                    break;
                }
            }
        }
        row_s0[r] = rs0;
        row_s1[r] = rs1;
    }

    uint hd = p.head_dim;
    size_t tok_stride = size_t(p.num_heads) * size_t(hd);
    size_t h_off = size_t(h) * size_t(hd);
    size_t qkv_head_off = size_t(h) * size_t(p.N) * size_t(hd);

#if __METAL_VERSION__ >= 400
    constexpr uint BK = 64u;
    constexpr uint BD = 32u;
    uint d_chunks = (hd + BD - 1u) / BD; // 3 for Qwen4 head_dim=72 (up to 4 for hd<=128)
    int q_rem = int(q_cnt);

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        int(BQ),
        int(BK),
        int(BD),
        false,
        true,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        int(BQ),
        int(BD),
        int(BK),
        false,
        false,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroups<4>> mm_qk;
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroups<4>> mm_pv;

    // 12.5 KiB total SRAM -> high occupancy on Apple M5 cores.
    threadgroup float sS[BQ * BK];
    threadgroup bfloat sP[BQ * BK];
    threadgroup float sAlpha[BQ];
    threadgroup float sInvL[BQ];
    threadgroup uint sNeedRescale[4];
    auto tS = TgF32Tensor(sS, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tP = TgBf16Tensor(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    auto cO0 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO1 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO2 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO3 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            cO0[i] = 0.0f;
            cO1[i] = 0.0f;
            cO2[i] = 0.0f;
            cO3[i] = 0.0f;
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = NEG_INF;
        l_row[r] = 0.0f;
    }

    device bfloat* q_base = const_cast<device bfloat*>(q_in) + qkv_head_off + size_t(q0) * size_t(hd);
    device bfloat* k_head = const_cast<device bfloat*>(k_in) + qkv_head_off;
    device bfloat* v_head = const_cast<device bfloat*>(v_in) + qkv_head_off;

    for (uint k0 = tile_k_start; k0 < tile_k_end; k0 += BK) {
        int k_rem = int(min(BK, tile_k_end - k0));
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                cS[i] = 0.0f;
            }
        }
        device bfloat* k_tile = k_head + size_t(k0) * size_t(hd);
        for (uint d0 = 0u; d0 < hd; d0 += BD) {
            int d_rem = int(min(BD, hd - d0));
            auto tQ = DevBf16Tensor(
                q_base + d0,
                dextents<int, 2>(d_rem, q_rem),
                array<int, 2>{1, int(hd)}
            );
            auto tK = DevBf16Tensor(
                k_tile + d0,
                dextents<int, 2>(d_rem, k_rem),
                array<int, 2>{1, int(hd)}
            );
            mm_qk.run(tQ, tK, cS);
        }
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_need = 0u;
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            uint gq = q0 + row;
            if (gq < p.N) {
                uint gk0 = k0 + lane;
                uint gk1 = k0 + 32u + lane;
                bool v0 = (lane < uint(k_rem)) && (gk0 >= row_s0[r]) && (gk0 < row_s1[r]);
                bool v1 = (lane + 32u < uint(k_rem)) && (gk1 >= row_s0[r]) && (gk1 < row_s1[r]);
                float sc0 = v0 ? (sS[row * BK + lane] * p.scale) : NEG_INF;
                float sc1 = v1 ? (sS[row * BK + 32u + lane] * p.scale) : NEG_INF;
                float tile_max = simd_max(max(sc0, sc1));
                float pmax = m_row[r];
                float nmax = max(pmax, tile_max);
                float alpha = (pmax > NEG_CHK && nmax > NEG_CHK) ? exp(pmax - nmax) : 0.0f;
                float pv0 = (v0 && nmax > NEG_CHK) ? exp(sc0 - nmax) : 0.0f;
                float pv1 = (v1 && nmax > NEG_CHK) ? exp(sc1 - nmax) : 0.0f;
                sP[row * BK + lane] = bfloat(pv0);
                sP[row * BK + 32u + lane] = bfloat(pv1);
                l_row[r] = fma(l_row[r], alpha, simd_sum(pv0 + pv1));
                m_row[r] = nmax;
                if (lane == 0u) {
                    sAlpha[row] = alpha;
                    if (alpha < 1.0f) {
                        local_need = 1u;
                    }
                }
            } else {
                sP[row * BK + lane] = bfloat(0.0f);
                sP[row * BK + 32u + lane] = bfloat(0.0f);
                if (lane == 0u) {
                    sAlpha[row] = 1.0f;
                }
            }
        }
        if (lane == 0u) {
            sNeedRescale[sg_id] = local_need;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > tile_k_start
            && ((sNeedRescale[0] | sNeedRescale[1] | sNeedRescale[2] | sNeedRescale[3]) != 0u)) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    uint row = uint(cO0.get_multidimensional_index(i)[1]);
                    float a = sAlpha[row];
                    cO0[i] *= a;
                    if (d_chunks > 1u) cO1[i] *= a;
                    if (d_chunks > 2u) cO2[i] *= a;
                    if (d_chunks > 3u) cO3[i] *= a;
                }
            }
        }

        device bfloat* v_tile = v_head + size_t(k0) * size_t(hd);
        {
            int d_rem0 = int(min(BD, hd));
            auto tV0 = DevBf16Tensor(
                v_tile,
                dextents<int, 2>(d_rem0, k_rem),
                array<int, 2>{1, int(hd)}
            );
            mm_pv.run(tP, tV0, cO0);
        }
        if (d_chunks > 1u) {
            int d_rem1 = int(min(BD, hd - BD));
            auto tV1 = DevBf16Tensor(
                v_tile + BD,
                dextents<int, 2>(d_rem1, k_rem),
                array<int, 2>{1, int(hd)}
            );
            mm_pv.run(tP, tV1, cO1);
        }
        if (d_chunks > 2u) {
            int d_rem2 = int(min(BD, hd - 2u * BD));
            auto tV2 = DevBf16Tensor(
                v_tile + 2u * BD,
                dextents<int, 2>(d_rem2, k_rem),
                array<int, 2>{1, int(hd)}
            );
            mm_pv.run(tP, tV2, cO2);
        }
        if (d_chunks > 3u) {
            int d_rem3 = int(min(BD, hd - 3u * BD));
            auto tV3 = DevBf16Tensor(
                v_tile + 3u * BD,
                dextents<int, 2>(d_rem3, k_rem),
                array<int, 2>{1, int(hd)}
            );
            mm_pv.run(tP, tV3, cO3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            sInvL[row] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* o_base = out + size_t(q0) * tok_stride + h_off;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto coord = cO0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (q0 + row < p.N) {
                float inv = sInvL[row];
                size_t roff = size_t(row) * tok_stride + size_t(col);
                if (col < hd) {
                    o_base[roff] = bfloat(cO0[i] * inv);
                }
                if (d_chunks > 1u && col + BD < hd) {
                    o_base[roff + BD] = bfloat(cO1[i] * inv);
                }
                if (d_chunks > 2u && col + 2u * BD < hd) {
                    o_base[roff + 2u * BD] = bfloat(cO2[i] * inv);
                }
                if (d_chunks > 3u && col + 3u * BD < hd) {
                    o_base[roff + 3u * BD] = bfloat(cO3[i] * inv);
                }
            }
        }
    }
#else
    // Metal 3.1+ Q-tiled FlashAttention-2 (`BQ = 32, BK = 32`, 16 KiB SRAM -> 32x less K/V DRAM).
    constexpr uint BK = 32u;
    threadgroup bfloat Ks[BK * 128u];
    threadgroup bfloat Vs[BK * 128u];

    float qv[8][4];
    float o_acc[8][4];
    float m_row[8];
    float l_row[8];

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        uint gq = q0 + sg_id * 8u + r;
        m_row[r] = NEG_INF;
        l_row[r] = 0.0f;
        const device bfloat* q_ptr =
            (gq < p.N) ? (q_in + qkv_head_off + size_t(gq) * size_t(hd)) : nullptr;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            qv[r][i] = (q_ptr != nullptr && d < hd) ? (float(q_ptr[d]) * p.scale) : 0.0f;
            o_acc[r][i] = 0.0f;
        }
    }

    uint tid = sg_id * 32u + lane;
    for (uint k0 = tile_k_start; k0 < tile_k_end; k0 += BK) {
        uint k_rem = min(BK, tile_k_end - k0);
        // Cooperatively load K and V tiles into threadgroup SRAM (128 threads x 8 rows each).
        for (uint bk = sg_id; bk < k_rem; bk += 4u) {
            size_t kv_off = qkv_head_off + size_t(k0 + bk) * size_t(hd);
            const device bfloat* kp = k_in + kv_off;
            const device bfloat* vp = v_in + kv_off;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                uint d = lane + i * 32u;
                if (d < hd) {
                    Ks[bk * 128u + d] = kp[d];
                    Vs[bk * 128u + d] = vp[d];
                }
            }
        }
        (void)tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint bk = 0u; bk < k_rem; ++bk) {
            uint gk = k0 + bk;
            float kv[4];
            float vv[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                uint d = lane + i * 32u;
                kv[i] = (d < hd) ? float(Ks[bk * 128u + d]) : 0.0f;
                vv[i] = (d < hd) ? float(Vs[bk * 128u + d]) : 0.0f;
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; ++r) {
                uint gq = q0 + sg_id * 8u + r;
                if (gq < p.N && gk >= row_s0[r] && gk < row_s1[r]) {
                    float dot = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        dot = fma(qv[r][i], kv[i], dot);
                    }
                    float score = simd_sum(dot);
                    float new_m = max(m_row[r], score);
                    float alpha = (l_row[r] > 0.0f) ? exp(m_row[r] - new_m) : 0.0f;
                    float w = exp(score - new_m);
                    l_row[r] = fma(l_row[r], alpha, w);
                    m_row[r] = new_m;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        o_acc[r][i] = fma(o_acc[r][i], alpha, w * vv[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        uint gq = q0 + sg_id * 8u + r;
        if (gq < p.N) {
            float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
            device bfloat* out_ptr = out + size_t(gq) * tok_stride + h_off;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                uint d = lane + i * 32u;
                if (d < hd) {
                    out_ptr[d] = bfloat(o_acc[r][i] * inv_l);
                }
            }
        }
    }
#endif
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

// ---------------------------------------------------------------------------
// 8c. QSA Indexer Block Update with Decoupled Logical Offset + Straddling 3D Anchor
//     Preserves exact 3D `(T, H, W)` rotation for `straddle_block` (a block whose 0th token
//     originated inside multimodal prefill) and applies 1D shifted logical position
//     `int(block_idx * r) + rope_delta` for all subsequent post-image blocks.
//     Grid: (32, max(new_blocks, 1), 1), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_update_blocks_rope_offset_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* k_norm_w [[buffer(1)]],
    device bfloat* pending_k [[buffer(2)]],
    device bfloat* block_keys [[buffer(3)]],
    constant IndexerRopeOffsetParams& po [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    IndexerBaseParams p = po.base;
    uint prev_blocks = p.prev_offset / p.r;
    uint new_blocks = p.n_blocks - prev_blocks;
    uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    uint elems = p.head_dim >> 5;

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

        float pos;
        if (block_idx == po.straddle_block) {
            uint ax = mrope_axis_for_pair(lane, po.mrope_h, po.mrope_w);
            int p3 = (ax == 0u) ? po.straddle_pos_t
                   : ((ax == 1u) ? po.straddle_pos_h : po.straddle_pos_w);
            pos = float(p3);
        } else {
            pos = float(int(first_tok) + po.rope_delta);
        }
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
// 8d. QSA Indexer Query Prep with Decoupled 1D Logical Position (`prev_offset + s + rope_delta`)
//     Grid: (32, n_heads, S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_prep_q_rope_offset_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    device bfloat* q_idx_out [[buffer(2)]],
    constant IndexerRopeOffsetParams& po [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    IndexerBaseParams p = po.base;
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

    float pos = float(int(p.prev_offset + s) + po.rope_delta);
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
