#include "common.cuh"

// CUDA port of crates/metal-runtime/shaders/moe_ops.metal: fused 256-expert top-8 MoE kernels
// (router, top-k softmax, routed gate/up/SwiGLU and down/combine, shared expert, and the
// expert-grouped prefill path). Launch geometry is identical to crates/metal-runtime/src/ops.rs.
//
// Mapping notes:
// - Grid positions come from the common.cuh macros inside each Q4_KERNEL body (they honour the
//   launcher's q4_block_offset grid splitting) and are passed to the helpers as arguments.
// - Every Metal SIMD group is a 32-wide warp along threadIdx.x (all launches use a 32-wide x
//   dimension), so per-simdgroup early returns stay warp-uniform and never strand a shuffle.
// - bfloat4 / uint2 / uint4 vector loads keep the 8 / 8 / 16-byte alignment Metal relies on.
// - The grouped prefill kernels port the portable (non-NAX) Metal path; the Apple NAX router GEMM
//   is replaced by moe_router_gemm_bf16_tiled, a SIMT shared-memory tiled GEMM.

namespace moe_detail {

// Byte-identical to crates/backend/src/params.rs MoeParams.
struct MoeParams {
    uint S;
    uint D;
    uint I;
    uint E;
    uint top_k;
    uint G;
};

// Byte-identical to the #[repr(C)] SharedFusedParams in the moe_shared_fused_m launcher.
struct SharedFusedParams {
    uint D;
    uint I;
    uint g_gu;
    uint g_sg;
};

// Byte-identical to the #[repr(C)] MoeDownSharedParams in the moe_down_shared_combine launcher.
struct MoeDownSharedParams {
    MoeParams base;
    uint shared_I;
    uint shared_G;
};

// Grouped prefill tile: TM tokens x BN output rows, BK = one 64-weight quantization group.
constexpr uint GROUPED_TM = 32;
constexpr uint GROUPED_BN = 64;
constexpr uint GROUPED_BK = 64;
constexpr uint GROUPED_STRIDE = GROUPED_BK + 8;  // 72 bf16 per shared row (as in Metal)

// Bucket-sort capacity. Metal sizes its threadgroup counters for 256 experts; 512 matches the
// router launcher's E <= 512 limit and is identical for E <= 256.
constexpr uint BUCKET_CAPACITY = 512;
constexpr uint BUCKET_THREADS = 256;

// Router GEMM tile: 64x64 logits per 128-thread block, K staged through shared memory.
constexpr uint GEMM_TILE = 64;
constexpr uint GEMM_BK = 32;
constexpr uint GEMM_SMEM_STRIDE = GEMM_TILE + 1;  // f32 [k][m|n] rows, padded against conflicts

// Metal ctz(): count of trailing zeros, 32 for zero.
__device__ __forceinline__ uint ctz(uint v) { return static_cast<uint>(__clz(__brev(v))); }

__device__ __forceinline__ float bf16_lo(uint w) { return q4_bf16_to_f32(static_cast<ushort>(w & 0xffffu)); }
__device__ __forceinline__ float bf16_hi(uint w) { return q4_bf16_to_f32(static_cast<ushort>(w >> 16)); }

// One Metal bfloat4 load (8-byte aligned) -> 4 floats.
__device__ __forceinline__ void load_bf16x4(const bfloat* p, float* v) {
    const uint2 w = *reinterpret_cast<const uint2*>(p);
    v[0] = bf16_lo(w.x);
    v[1] = bf16_hi(w.x);
    v[2] = bf16_lo(w.y);
    v[3] = bf16_hi(w.y);
}

// Two consecutive Metal bfloat4 loads -> 8 floats.
__device__ __forceinline__ void load_bf16x8(const bfloat* p, float (&v)[8]) {
    load_bf16x4(p, v);
    load_bf16x4(p + 4, v + 4);
}

__device__ __forceinline__ uint pack_bf16x2(float a, float b) {
    return static_cast<uint>(q4_f32_to_bf16(a)) | (static_cast<uint>(q4_f32_to_bf16(b)) << 16);
}

__device__ __forceinline__ void unpack_8_u4(uint packed, float (&w)[8]) {
    w[0] = static_cast<float>((packed) & 0xFu);
    w[1] = static_cast<float>((packed >> 4) & 0xFu);
    w[2] = static_cast<float>((packed >> 8) & 0xFu);
    w[3] = static_cast<float>((packed >> 12) & 0xFu);
    w[4] = static_cast<float>((packed >> 16) & 0xFu);
    w[5] = static_cast<float>((packed >> 20) & 0xFu);
    w[6] = static_cast<float>((packed >> 24) & 0xFu);
    w[7] = static_cast<float>((packed >> 28) & 0xFu);
}

// 1a. Router matvec over bf16 gate rows: one expert row per warp (LaunchTuning::
// router_rows_per_simdgroup = 1), each lane streaming 16-byte row segments with U in flight so a
// D = 2048 row is one pass. Grid (32, E rounded to 4, S), TG (32, 4, 1).
// Loads 8 raw bf16 values as 4 uint words (16-byte load when aligned).
__device__ __forceinline__ void load_bf16x8_raw_ldg(const bfloat* p, uint (&w)[4]) {
    if ((reinterpret_cast<size_t>(p) & 15u) == 0) {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(p));
        w[0] = q.x; w[1] = q.y; w[2] = q.z; w[3] = q.w;
    } else {
        const uint2* q = reinterpret_cast<const uint2*>(p);
        const uint2 a = __ldg(q);
        const uint2 b = __ldg(q + 1);
        w[0] = a.x; w[1] = a.y; w[2] = b.x; w[3] = b.y;
    }
}

__device__ __forceinline__ float router_dot_row(const bfloat* __restrict__ xs, const bfloat* __restrict__ w_row,
                                                uint D, uint lane) {
    constexpr uint U = 8;
    float acc = 0.0f;
    for (uint db = 0; db < D; db += 256 * U) {
        uint ww[U][4];
        uint dd[U];
        bool valid[U];
        // Phase 1: issue all U weight loads up front so DRAM latency overlaps.
#pragma unroll
        for (uint u = 0; u < U; ++u) {
            const uint d = db + u * 256 + lane * 8;
            valid[u] = d < D;
            dd[u] = valid[u] ? d : 0u;
            load_bf16x8_raw_ldg(w_row + dd[u], ww[u]);
        }
        // Phase 2: read cache-hot activations and accumulate.
#pragma unroll
        for (uint u = 0; u < U; ++u) {
            float xv[8];
            load_bf16x8(xs + dd[u], xv);
            float a = 0.0f;
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                a = fmaf(xv[2 * i], bf16_lo(ww[u][i]), a);
                a = fmaf(xv[2 * i + 1], bf16_hi(ww[u][i]), a);
            }
            acc += valid[u] ? a : 0.0f;
        }
    }
    return simd_sum(acc);
}

__device__ __forceinline__ void router_matvec(const bfloat* __restrict__ x, const bfloat* __restrict__ gate_w,
                                              float* __restrict__ logits_out, const MoeParams& p,
                                              const uint3 gid) {
    const uint lane = thread_index_in_simdgroup();
    const uint e = gid.y;
    const uint s = gid.z;
    if (e >= p.E || s >= p.S) {
        return;  // warp-uniform: gid.y and gid.z are shared by the whole warp
    }
    const bfloat* xs = x + static_cast<size_t>(s) * p.D;
    const bfloat* w_row = gate_w + static_cast<size_t>(e) * p.D;
    const float val = router_dot_row(xs, w_row, p.D, lane);
    if (lane == 0) {
        logits_out[static_cast<size_t>(s) * p.E + e] = val;
    }
}

// 1b. Exact top-k + softmax, one warp per token. Grid (32, S, 1), TG (32, min(S, 8), 1).
// Requires E % 32 == 0, E <= 512 and top_k <= 16 (validated by the launcher). Each lane keeps its
// E / 32 logits in registers (loops unrolled to the compile-time bound MAX_ELEMS, so nothing is
// indexed dynamically), and lane k holds the k-th pick, so the softmax runs across lanes.
template <uint MAX_ELEMS, bool USE_LDCG>
__device__ __forceinline__ void topk_softmax_regs(const float* __restrict__ row, int* __restrict__ out_idx,
                                                  float* __restrict__ out_weights, const MoeParams& p,
                                                  const uint lane) {
    const uint elems = p.E / 32;
    float vals[MAX_ELEMS];
#pragma unroll
    for (uint i = 0; i < MAX_ELEMS; ++i) {
        if (i < elems) {
            vals[i] = USE_LDCG ? q4q::q4_ldcg_f32(row + lane + i * 32) : row[lane + i * 32];
        } else {
            vals[i] = -INFINITY;
        }
    }

    int my_idx = 0;
    float my_val = -INFINITY;
    for (uint k = 0; k < p.top_k; ++k) {
        float local_max = -INFINITY;
        uint local_pos = 0;
#pragma unroll
        for (uint i = 0; i < MAX_ELEMS; ++i) {
            if (vals[i] > local_max) {
                local_max = vals[i];
                local_pos = i;
            }
        }
        const float global_max = simd_max(local_max);
        const uint cand = (local_max == global_max) ? (lane + local_pos * 32) : p.E;
        const uint winner = simd_min(cand);
        if (lane == k) {
            my_idx = static_cast<int>(winner);
            my_val = global_max;
        }
#pragma unroll
        for (uint i = 0; i < MAX_ELEMS; ++i) {
            vals[i] = (cand == winner && i == local_pos) ? -INFINITY : vals[i];
        }
    }

    // Lane 0 holds the largest pick. The denominator is summed in pick order (not as a tree) so the
    // weights round exactly like the Metal kernel's sequential softmax.
    const bool picked = lane < p.top_k;
    const float m = simd_broadcast_first(my_val);
    const float ev = picked ? expf(my_val - m) : 0.0f;
    float sum_exp = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        sum_exp += simd_shuffle(ev, k);
    }
    const float inv_sum = 1.0f / sum_exp;
    if (picked) {
        out_idx[lane] = my_idx;
        out_weights[lane] = ev * inv_sum;
    }
}

__device__ __forceinline__ void topk_softmax(const float* __restrict__ logits, int* __restrict__ top_idx,
                                             float* __restrict__ top_weights, const MoeParams& p,
                                             const uint3 gid) {
    const uint lane = thread_index_in_simdgroup();
    const uint s = gid.y;
    if (s >= p.S) {
        return;  // warp-uniform; also covers the partial last block when S % 8 != 0
    }
    const float* row = logits + static_cast<size_t>(s) * p.E;
    int* oi = top_idx + static_cast<size_t>(s) * p.top_k;
    float* ow = top_weights + static_cast<size_t>(s) * p.top_k;
    if (p.E <= 256) {
        topk_softmax_regs<8, false>(row, oi, ow, p, lane);
    } else {
        topk_softmax_regs<16, false>(row, oi, ow, p, lane);
    }
}

// 1c. Fused multi-block router matvec + last-block atomic top-k softmax (bit-identical to 1a + 1b).
// Grid (threadgroups): (ceil(E/4), S, 1) = 64 blocks for E = 256, block (32, 4, 1).
__device__ __forceinline__ void router_topk_fused(const bfloat* __restrict__ x, const bfloat* __restrict__ gate_w,
                                                  float* __restrict__ logits_scratch, int* __restrict__ top_idx,
                                                  float* __restrict__ top_weights, uint* __restrict__ done,
                                                  const MoeParams& p, const uint3 tgid) {
    __shared__ bool is_last;
    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint s = tgid.y;
    if (s >= p.S) {
        return;  // block-uniform
    }
    const uint e = tgid.x * 4u + warp;
    if (e < p.E) {
        const bfloat* xs = x + static_cast<size_t>(s) * p.D;
        const bfloat* w_row = gate_w + static_cast<size_t>(e) * p.D;
        const float val = router_dot_row(xs, w_row, p.D, lane);
        if (lane == 0) {
            logits_scratch[static_cast<size_t>(s) * p.E + e] = val;
            // Flush every warp's global store to L2 before the CTA barrier and atomic counter.
            __threadfence();
        }
    }
    threadgroup_barrier_all();
    if (warp == 0 && lane == 0) {
        const uint prev = atomicAdd(&done[s], 1u);
        is_last = (prev == gridDim.x - 1u);
        if (is_last) {
            atomicExch(&done[s], 0u);
        }
    }
    threadgroup_barrier_all();
    if (is_last && warp == 0) {
        const float* row = logits_scratch + static_cast<size_t>(s) * p.E;
        int* oi = top_idx + static_cast<size_t>(s) * p.top_k;
        float* ow = top_weights + static_cast<size_t>(s) * p.top_k;
        if (p.E <= 256) {
            topk_softmax_regs<8, true>(row, oi, ow, p, lane);
        } else {
            topk_softmax_regs<16, true>(row, oi, ow, p, lane);
        }
    }
}

// 1d. SM80+ BF16 Tensor Core fused router GEMM + top-k softmax for S >= 5:
//     BN=8 with 4-warp intra-CTA K-split (`K / 4`, zero `__syncthreads()` inside the K-loop!):
//     Grid: (ceil(E / 8), ceil(S / 16), 1) = 64 CTAs at B=32 (8x higher SM occupancy than BN=64!).
//     Each warp independently streams 32-wide K slices via 2-stage cp.async into its own 1.5 KiB
//     slice of SMEM (12 KiB total -> 12 CTAs/SM), runs m16n8k16 MMA, reduces across 4 warps in
//     SMEM (100% deterministic), and the last block per m_block runs 4-warp top-k softmax!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint router_swizzle_c4(uint row, uint c4) {
    return (row << 2) | (c4 ^ (row & 3u));
}

// 1d. 3-stage cp.async BF16 Tensor Core router GEMM (`clade:RFC-132` P0):
// BM=16, BN=16, BK=64, 2 warps/CTA (64 threads -> 12 CTAs/SM, 12 KiB SMEM). Both warps share a
// single `sA[3][2][64]` (4x less `x` traffic vs old BN=8), use `wait1` 3-stage pipelining, and
// write L2-hot `logits_scratch[S, E]` directly with ZERO `__threadfence()`, ZERO `done` atomic,
// and ZERO single-CTA serial top-k tail (paired with parallel 1-warp-per-token `moe_topk8`)!
__device__ __forceinline__ void router_topk_tc_impl(
    const bfloat* __restrict__ x,
    const bfloat* __restrict__ gate_w,
    float* __restrict__ logits_scratch,
    int* __restrict__ top_idx,
    float* __restrict__ top_weights,
    uint* __restrict__ done,
    const MoeParams& p,
    const uint3 tgid
) {
    (void)top_idx;
    (void)top_weights;
    (void)done;
    constexpr uint STAGES = 3u;
    constexpr uint BM = 16u;
    constexpr uint BN = 16u;
    constexpr uint BK = 64u;
    __shared__ uint4 sA[STAGES][2][BM * 4u];      // 6 KiB (shared by both warps!)
    __shared__ uint4 sB[STAGES][2][2][8u * 4u];   // 6 KiB (1 warp per 8 experts)

    const uint m_block = tgid.y * BM;
    const uint n_block = tgid.x * BN;
    if (m_block >= p.S || n_block >= p.E) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();  // 0..1
    const uint tid = sg_id * 32u + lane;                  // 0..63
    const uint K = p.D;
    const uint k_tiles = K >> 6;

    // 64 threads load 16x64 BF16 = 128 uint4 (2 cp.async/thread: rows a_r0 and a_r0+8).
    const uint a_r0 = tid >> 3;       // 0..7
    const uint a_c8 = tid & 7u;       // 0..7
    const uint a_ks = a_c8 >> 2;      // 0..1
    const uint a_c4 = a_c8 & 3u;      // 0..3
    const uint gm0 = m_block + a_r0;
    const uint gm1 = gm0 + 8u;
    const bool pred_a0 = (gm0 < p.S);
    const bool pred_a1 = (gm1 < p.S);
    const bfloat* a_row0 = pred_a0 ? (x + static_cast<size_t>(gm0) * static_cast<size_t>(K)) : x;
    const bfloat* a_row1 = pred_a1 ? (x + static_cast<size_t>(gm1) * static_cast<size_t>(K)) : x;

    // Each warp (32 lanes) loads its 8x64 BF16 = 64 uint4 (2 cp.async/lane: ks=0 and ks=1).
    const uint b_r = lane >> 2;       // 0..7
    const uint b_c4 = lane & 3u;      // 0..3
    const uint ge_load = n_block + sg_id * 8u + b_r;
    const bool pred_b = (ge_load < p.E);
    const bfloat* b_row = pred_b ? (gate_w + static_cast<size_t>(ge_load) * static_cast<size_t>(K)) : gate_w;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto issue_stage = [&](uint stage, uint kt) {
        const uint gk_a = kt * BK + (a_c8 << 3);
        q4_cp_async_16(&sA[stage][a_ks][router_swizzle_c4(a_r0, a_c4)], pred_a0 ? (a_row0 + gk_a) : x, pred_a0);
        q4_cp_async_16(&sA[stage][a_ks][router_swizzle_c4(a_r0 + 8u, a_c4)], pred_a1 ? (a_row1 + gk_a) : x, pred_a1);
        const uint gk_b0 = kt * BK + (b_c4 << 3);
        const uint gk_b1 = gk_b0 + 32u;
        q4_cp_async_16(&sB[stage][sg_id][0][router_swizzle_c4(b_r, b_c4)], pred_b ? (b_row + gk_b0) : gate_w, pred_b);
        q4_cp_async_16(&sB[stage][sg_id][1][router_swizzle_c4(b_r, b_c4)], pred_b ? (b_row + gk_b1) : gate_w, pred_b);
        q4_cp_async_commit();
    };

    const uint pre = min(k_tiles, STAGES - 1u);
#pragma unroll
    for (uint i = 0u; i < STAGES - 1u; ++i) {
        if (i < pre) {
            issue_stage(i, i);
        }
    }
    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const uint cur = kt % STAGES;
        if (kt + 1u < k_tiles) {
            q4_cp_async_wait1();
        } else {
            q4_cp_async_wait0();
        }
        threadgroup_barrier_all();
        if (kt + (STAGES - 1u) < k_tiles) {
            issue_stage((kt + (STAGES - 1u)) % STAGES, kt + (STAGES - 1u));
        }
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            uint a0[4], a1[4], b_all[4];
            q4_ldmatrix_x4(a0, sA[cur][ks] + router_swizzle_c4(a_row_off, a_c4_off));
            q4_ldmatrix_x4(a1, sA[cur][ks] + router_swizzle_c4(a_row_off, 2u + a_c4_off));
            q4_ldmatrix_x4(b_all, sB[cur][sg_id][ks] + router_swizzle_c4(lane8, mat));
            const uint b0[2] = {b_all[0], b_all[1]};
            const uint b1[2] = {b_all[2], b_all[3]};
            q4_mma_m16n8k16_bf16(c, a0, b0, c);
            q4_mma_m16n8k16_bf16(c, a1, b1, c);
        }
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ge0 = n_block + sg_id * 8u + tid4 * 2u;
    const uint gs0 = m_block + gid;
    const uint gs1 = gs0 + 8u;
    if (ge0 + 1u < p.E) {
        if (gs0 < p.S) {
            *reinterpret_cast<float2*>(logits_scratch + static_cast<size_t>(gs0) * p.E + ge0) = make_float2(c[0], c[1]);
        }
        if (gs1 < p.S) {
            *reinterpret_cast<float2*>(logits_scratch + static_cast<size_t>(gs1) * p.E + ge0) = make_float2(c[2], c[3]);
        }
    } else if (ge0 < p.E) {
        if (gs0 < p.S) logits_scratch[static_cast<size_t>(gs0) * p.E + ge0] = c[0];
        if (gs1 < p.S) logits_scratch[static_cast<size_t>(gs1) * p.E + ge0] = c[2];
    }
}
#endif

// 2. Routed 4-bit gate + up + SwiGLU, 1 row per warp (LaunchTuning rows.moe_gate_up = 1): the gate
// and up rows of one output form a 2-row q4q product (16-byte chunks, K = 2048 in one unrolled pass)
// with twice the warps per SM and lower register pressure than NR = 2.
// Grid (32, ceil(I) rounded to 4, S * top_k), TG (32, 4, 1).
__device__ __forceinline__ void gate_up_swiglu_qmv_4b(
    const bfloat* __restrict__ x, const int* __restrict__ top_idx, const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s, const bfloat* __restrict__ gate_b, const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b, bfloat* __restrict__ inter_out,
    const MoeParams& p, const uint3 gid) {
    constexpr uint NR = 1;
    constexpr uint CW = q4q::DefaultCw<4>::value;
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = gid.y * NR;
    const uint slot_global = gid.z;
    if (row0 >= p.I || slot_global >= p.S * p.top_k) {
        return;  // warp-uniform
    }

    const uint s = slot_global / p.top_k;
    const size_t expert = static_cast<size_t>(top_idx[slot_global]);
    const uint K = p.D;
    const uint g_shift = moe_detail::ctz(p.G);

    q4q::Row rows[2 * NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t row = expert * p.I + min(row0 + r, p.I - 1);
        rows[r] = q4q::row_of<4>(gate_w, gate_s, gate_b, row, K, g_shift);
        rows[NR + r] = q4q::row_of<4>(up_w, up_s, up_b, row, K, g_shift);
    }
    float acc[2 * NR] = {0.0f, 0.0f};
    q4q::rows_dot<4, CW, 2 * NR, 2, 32>(rows, q4q::XBf16{x + static_cast<size_t>(s) * K}, K, g_shift, lane, acc);

    const size_t out_base = static_cast<size_t>(slot_global) * p.I;
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const float gv = q4q::subgroup_sum<32>(acc[r]);
        const float uv = q4q::subgroup_sum<32>(acc[NR + r]);
        if (lane == 0 && (row0 + r) < p.I) {
            inter_out[out_base + row0 + r] = bfloat(q4_silu(gv) * uv);
        }
    }
}

// Shared two-phase routed down_proj accumulation for one output row across all top_k slots:
// issues all SLOT_U = 4 slots' weight/scale/bias loads per half-warp UP FRONT before reading
// activations and computing, keeping 4 wide weight loads in flight per lane.
__device__ __forceinline__ float routed_down_row_4b(
    const bfloat* __restrict__ inter, const int* __restrict__ top_idx, const float* __restrict__ top_weights,
    const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s, const bfloat* __restrict__ down_b,
    const MoeParams& p, uint row, uint s, uint lane) {
    constexpr uint CW = q4q::DefaultCw<4>::value;  // 32 weights = 16 bytes
    constexpr uint LPR = 16;
    constexpr uint SG = 32 / LPR;
    constexpr uint SLOT_U = 4;
    constexpr uint STEP = LPR * CW;  // 512: covers I = 512 in one pass
    const uint K = p.I;
    const uint g_shift = moe_detail::ctz(p.G);
    const uint sub = lane / LPR;
    const uint sl = lane % LPR;
    const uint my_slot = s * p.top_k + min(lane, p.top_k - 1);
    const int my_expert = top_idx[my_slot];
    const float my_weight = top_weights[my_slot];

    float acc = 0.0f;
    for (uint slot0 = 0; slot0 < p.top_k; slot0 += SG * SLOT_U) {
        q4q::Row slot_rows[SLOT_U];
        float slot_wt[SLOT_U];
        uint slot_src[SLOT_U];
#pragma unroll
        for (uint u = 0; u < SLOT_U; ++u) {
            const uint slot = slot0 + u * SG + sub;
            const uint src = min(slot, p.top_k - 1);
            slot_src[u] = src;
            const size_t expert = static_cast<size_t>(simd_shuffle(my_expert, src));
            const float wt_src = simd_shuffle(my_weight, src);
            slot_wt[u] = (slot < p.top_k) ? wt_src : 0.0f;
            slot_rows[u] = q4q::row_of<4>(down_w, down_s, down_b, expert * p.D + row, K, g_shift);
        }
        for (uint kb = 0; kb < K; kb += STEP) {
            const uint k = kb + sl * CW;
            const bool valid = k < K;
            const uint kk = valid ? k : 0u;
            const uint g = kk >> g_shift;
            const size_t byte = (static_cast<size_t>(kk) * 4u) >> 3;
            q4q::Raw raw[SLOT_U];
            float sc[SLOT_U];
            float bi[SLOT_U];
            // Phase 1: issue all 4 slots' weight, scale and bias loads together.
#pragma unroll
            for (uint u = 0; u < SLOT_U; ++u) {
                raw[u] = q4q::load_raw<4, CW>(slot_rows[u].w + byte);
                sc[u] = q4q::ldg_bf16(slot_rows[u].s + g);
                bi[u] = q4q::ldg_bf16(slot_rows[u].b + g);
            }
            // Phase 2: stream 8 activations at a time (8 regs instead of 32!) and compute.
#pragma unroll
            for (uint u = 0; u < SLOT_U; ++u) {
                const bfloat* xs = inter + (static_cast<size_t>(s) * p.top_k + slot_src[u]) * K;
                float dot = 0.0f;
                float xsum = 0.0f;
#pragma unroll
                for (uint s8 = 0; s8 < CW / 8u; ++s8) {
                    float xv[8];
                    xsum += q4q::XBf16{xs}.load8(kk + s8 * 8u, xv);
                    dot += q4q::dot8_raw<4>(raw[u], s8, xv);
                }
                const float d = fmaf(dot, sc[u], xsum * bi[u]);
                acc = fmaf(valid ? slot_wt[u] : 0.0f, d, acc);
            }
        }
    }
    return q4q::subgroup_sum<32>(acc);
}

// 3. Routed 4-bit down_proj over all top_k experts + weighted sum + sigmoid(shared gate) * shared.
// Grid (32, D rounded to 4, S), TG (32, 4, 1).
__device__ __forceinline__ void down_combine_qmv_4b(
    const bfloat* __restrict__ inter, const int* __restrict__ top_idx, const float* __restrict__ top_weights,
    const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s, const bfloat* __restrict__ down_b,
    const bfloat* __restrict__ shared_out, const bfloat* __restrict__ shared_gate_logit, bfloat* __restrict__ out,
    const MoeParams& p, const uint3 gid) {
    const uint lane = thread_index_in_simdgroup();
    const uint row = gid.y;
    const uint s = gid.z;
    if (row >= p.D || s >= p.S) {
        return;  // warp-uniform
    }
    const float routed = routed_down_row_4b(inter, top_idx, top_weights, down_w, down_s, down_b, p, row, s, lane);
    const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(s) * p.D + row;
        out[idx] = bfloat(fmaf(sg, static_cast<float>(shared_out[idx]), routed));
    }
}

// 3b. Fused routed 4-bit down_proj + shared_expert.down_proj (8/6/4-bit) + gated combine.
// Eliminates the standalone shared_down launch and shared_out DRAM round-trip while staying at
// <= 64 registers/thread (50% occupancy via launch bounds).
// Grid (32, D rounded to 4, S), TG (32, 4, 1).
template <int SH_BITS>
__device__ __forceinline__ void down_shared_combine_impl(
    const bfloat* __restrict__ inter, const int* __restrict__ top_idx, const float* __restrict__ top_weights,
    const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s, const bfloat* __restrict__ down_b,
    const bfloat* __restrict__ shared_act, const uchar* __restrict__ sh_w, const bfloat* __restrict__ sh_s,
    const bfloat* __restrict__ sh_b, const bfloat* __restrict__ shared_gate_logit, bfloat* __restrict__ out,
    const MoeDownSharedParams& sp, const uint3 gid) {
    const MoeParams& p = sp.base;
    const uint lane = thread_index_in_simdgroup();
    const uint row = gid.y;
    const uint s = gid.z;
    if (row >= p.D || s >= p.S) {
        return;  // warp-uniform
    }

    constexpr uint SH_CW = q4q::DefaultCw<SH_BITS>::value;
    const uint sh_g_shift = ctz(sp.shared_G);
    q4q::Row sh_rows[1] = {q4q::row_of<SH_BITS>(sh_w, sh_s, sh_b, row, sp.shared_I, sh_g_shift)};
    float sh_acc[1] = {0.0f};
    q4q::rows_dot<SH_BITS, SH_CW, 1, 1, 32>(
        sh_rows, q4q::XBf16{shared_act + static_cast<size_t>(s) * sp.shared_I}, sp.shared_I, sh_g_shift, lane,
        sh_acc);
    const float sh_val = q4q::subgroup_sum<32>(sh_acc[0]);

    const float routed = routed_down_row_4b(inter, top_idx, top_weights, down_w, down_s, down_b, p, row, s, lane);
    const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
    if (lane == 0) {
        out[static_cast<size_t>(s) * p.D + row] = bfloat(fmaf(sg, sh_val, routed));
    }
}

// 4./7. Shared expert gate + up + SwiGLU for M = 1..4 tokens (one row per warp, LaunchTuning
// rows.moe_shared = 1: its gate and up rows form one 2-row q4q product) plus the shared_expert_gate
// dot on the extra warp sg_id == I. Grid (32, ceil((I + 1) / 4) * 4, 1), TG (32, 4, 1).
template <int BITS, uint M>
__device__ __forceinline__ void shared_fused(
    const bfloat* __restrict__ x, const uchar* __restrict__ gu_w, const bfloat* __restrict__ gu_s,
    const bfloat* __restrict__ gu_b, const uchar* __restrict__ sg_w, const bfloat* __restrict__ sg_s,
    const bfloat* __restrict__ sg_b, bfloat* __restrict__ act_out, bfloat* __restrict__ gate_out,
    const SharedFusedParams& p, const uint sg_id) {
    constexpr uint NR = 1;
    constexpr uint CW = q4q::DefaultCw<BITS>::value;
    constexpr uint U = q4q::WarpUnroll<BITS, 2 * NR>::value;
    const uint lane = thread_index_in_simdgroup();
    const uint act_sgs = (p.I + NR - 1) / NR;
    if (sg_id > act_sgs) {
        return;  // warp-uniform
    }

    const uint K = p.D;
    q4q::XBf16 xs[M];
#pragma unroll
    for (uint m = 0; m < M; ++m) xs[m] = q4q::XBf16{x + static_cast<size_t>(m) * K};

    if (sg_id == act_sgs) {
        const uint g_shift_sg = ctz(p.g_sg);
        q4q::Row rows[1] = {q4q::row_of<BITS>(sg_w, sg_s, sg_b, 0, K, g_shift_sg)};
        float acc[1][M];
#pragma unroll
        for (uint m = 0; m < M; ++m) acc[0][m] = 0.0f;
        q4q::rows_dot_multi<BITS, CW, 1, M, U, 32>(rows, xs, K, g_shift_sg, lane, acc);
#pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float res = q4q::subgroup_sum<32>(acc[0][m]);
            if (lane == 0) gate_out[m] = bfloat(res);
        }
        return;
    }

    const uint row0 = sg_id * NR;
    const uint g_shift_gu = ctz(p.g_gu);
    q4q::Row rows[2 * NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t gr = min(row0 + r, p.I - 1);
        rows[r] = q4q::row_of<BITS>(gu_w, gu_s, gu_b, gr, K, g_shift_gu);
        rows[NR + r] = q4q::row_of<BITS>(gu_w, gu_s, gu_b, p.I + gr, K, g_shift_gu);
    }
    float acc[2 * NR][M];
#pragma unroll
    for (uint r = 0; r < 2 * NR; ++r) {
#pragma unroll
        for (uint m = 0; m < M; ++m) acc[r][m] = 0.0f;
    }
    q4q::rows_dot_multi<BITS, CW, 2 * NR, M, U, 32>(rows, xs, K, g_shift_gu, lane, acc);
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
#pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float gv = q4q::subgroup_sum<32>(acc[r][m]);
            const float uv = q4q::subgroup_sum<32>(acc[NR + r][m]);
            if (lane == 0 && (row0 + r) < p.I) {
                act_out[static_cast<size_t>(m) * p.I + row0 + r] = bfloat(q4_silu(gv) * uv);
            }
        }
    }
}

// 5a. Counting sort of the S * top_k slots into expert buckets. One block of 256 threads.
__device__ __forceinline__ void bucket_sort(const int* __restrict__ top_idx, uint* __restrict__ expert_offsets,
                                            uint* __restrict__ sorted_slots, const MoeParams& p) {
    __shared__ uint counts[BUCKET_CAPACITY];
    __shared__ uint cursors[BUCKET_CAPACITY];

    const uint tid = thread_index_in_threadgroup();
    const uint buckets = min(p.E, BUCKET_CAPACITY);
    for (uint e = tid; e < BUCKET_CAPACITY; e += BUCKET_THREADS) {
        counts[e] = 0u;
    }
    threadgroup_barrier_all();

    const uint total = p.S * p.top_k;
    for (uint i = tid; i < total; i += BUCKET_THREADS) {
        const uint e = static_cast<uint>(top_idx[i]);
        if (e < buckets) {
            atomicAdd(&counts[e], 1u);
        }
    }
    threadgroup_barrier_all();

    if (tid == 0) {
        uint acc = 0u;
        uint num_active = 0u;
        for (uint e = 0; e < p.E; ++e) {
            expert_offsets[e] = acc;
            if (e < buckets) {
                cursors[e] = acc;
                const uint c = counts[e];
                if (c > 0u) {
                    expert_offsets[p.E + 2u + num_active] = e;
                    ++num_active;
                }
                acc += c;
            }
        }
        expert_offsets[p.E] = acc;
        expert_offsets[p.E + 1u] = num_active;
    }
    threadgroup_barrier_all();

    for (uint i = tid; i < total; i += BUCKET_THREADS) {
        const uint e = static_cast<uint>(top_idx[i]);
        if (e < buckets) {
            const uint pos = atomicAdd(&cursors[e], 1u);
            sorted_slots[pos] = i;
        }
    }
}

// Cooperatively dequantize a 4-bit B[64 rows, 64 k] tile into bf16 shared memory (128 threads,
// 2 per row, each reading 16 contiguous bytes = 32 weights of one quantization group).
__device__ __forceinline__ void load_b_tile_64x64_4b(const uchar* w_base, const bfloat* s_base,
                                                     const bfloat* b_base, uint n_block, uint n_limit,
                                                     uint k_base, uint k_limit, uint n_groups, uint g_size,
                                                     size_t row_bytes, uint tid, ushort* bs) {
    const uint b_row = tid >> 1;
    const uint b_col0 = (tid & 1) * 32;
    const uint gn = n_block + b_row;
    uint2* dst = reinterpret_cast<uint2*>(bs + b_row * GROUPED_STRIDE + b_col0);
    if (gn < n_limit && (k_base + b_col0) < k_limit) {
        const uchar* wr = w_base + static_cast<size_t>(gn) * row_bytes + ((k_base + b_col0) >> 1);
        const uint g_idx = (k_base + b_col0) / g_size;
        const float sc = static_cast<float>(s_base[static_cast<size_t>(gn) * n_groups + g_idx]);
        const float bi = static_cast<float>(b_base[static_cast<size_t>(gn) * n_groups + g_idx]);
        const uint4 packed4 = *reinterpret_cast<const uint4*>(wr);
        const uint words[4] = {packed4.x, packed4.y, packed4.z, packed4.w};
#pragma unroll
        for (uint ch = 0; ch < 4; ++ch) {
            float q[8];
            unpack_8_u4(words[ch], q);
            dst[ch * 2] = make_uint2(pack_bf16x2(fmaf(q[0], sc, bi), fmaf(q[1], sc, bi)),
                                     pack_bf16x2(fmaf(q[2], sc, bi), fmaf(q[3], sc, bi)));
            dst[ch * 2 + 1] = make_uint2(pack_bf16x2(fmaf(q[4], sc, bi), fmaf(q[5], sc, bi)),
                                         pack_bf16x2(fmaf(q[6], sc, bi), fmaf(q[7], sc, bi)));
        }
    } else {
#pragma unroll
        for (uint ch = 0; ch < 8; ++ch) {
            dst[ch] = make_uint2(0u, 0u);
        }
    }
}

// Load A[32 tokens, 64 k] (bf16) into shared memory: 4 threads per row, 16 bf16 each.
// Rows are gathered through row_ids; rows >= cnt are zero-filled.
__device__ __forceinline__ void load_a_tile_32x64(const bfloat* src, const uint* row_ids, uint cnt, uint K,
                                                  uint k_base, uint tid, ushort* as) {
    const uint a_row = tid >> 2;
    const uint a_col4 = (tid & 3) * 4;
    uint2* dst = reinterpret_cast<uint2*>(as + a_row * GROUPED_STRIDE);
    if (a_row < cnt) {
        const uint2* src2 = reinterpret_cast<const uint2*>(src + static_cast<size_t>(row_ids[a_row]) * K + k_base);
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
            dst[a_col4 + c] = src2[a_col4 + c];
        }
    } else {
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
            dst[a_col4 + c] = make_uint2(0u, 0u);
        }
    }
}

// acc[t] += dot(As[sg_m + t, 0..64), Bs[bn, 0..64)) for t < m_cnt (portable Metal fallback path).
// The k loop is outermost so each Bs element is read once; every acc[t] still accumulates in
// ascending k order, so the result is bit-identical to the Metal t-outer loop.
__device__ __forceinline__ void tile_dot_16(const ushort* as, const ushort* bs, uint sg_m, uint bn, uint m_cnt,
                                            float (&acc)[16]) {
    const ushort* br = bs + bn * GROUPED_STRIDE;
    for (uint kk = 0; kk < GROUPED_BK; ++kk) {
        const float b = q4_bf16_to_f32(br[kk]);
#pragma unroll
        for (uint t = 0; t < 16; ++t) {
            if (t < m_cnt) {
                acc[t] = fmaf(q4_bf16_to_f32(as[(sg_m + t) * GROUPED_STRIDE + kk]), b, acc[t]);
            }
        }
    }
}

// 5b. Expert-grouped 4-bit gate + up + SwiGLU: compact active-expert dispatch (`tgid.z < num_active`),
// NR = 2 output cols per warp (BN = 8 cols/block -> 64 blocks/expert), zero-barrier `cnt == 1` fast
// path (4-row parallel `uint4` loads = 4x activation reuse & MLP), register-clean `2 <= cnt <= 4`,
// and SM80+ 2-stage double-buffered BF16 Tensor Core path (`BM=16, BN=8 gate+up=16, BK=128`) for
// `cnt >= 5` (hot concurrent experts, same-prompt batches, and prefill).
// Grid: (ceil(I/8), 1, min(E, S*top_k)), Block: (32, 4, 1).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint moe_swizzle_c4(uint r, uint c4) {
    return (r << 2) | (c4 ^ ((r >> 1) & 3u));
}

__device__ __forceinline__ void moe_dequant_16_4b_bf16_u4x2(
    const uchar* w_row,
    uint k_idx,
    float sc,
    float bi,
    uint4& out0,
    uint4& out1
) {
    const uint2 pk = __ldg(reinterpret_cast<const uint2*>(w_row + (k_idx >> 1)));
    out0 = make_uint4(
        q4_f32x2_to_bf16x2(fmaf(float(pk.x & 0xfu), sc, bi), fmaf(float((pk.x >> 4) & 0xfu), sc, bi)),
        q4_f32x2_to_bf16x2(fmaf(float((pk.x >> 8) & 0xfu), sc, bi), fmaf(float((pk.x >> 12) & 0xfu), sc, bi)),
        q4_f32x2_to_bf16x2(fmaf(float((pk.x >> 16) & 0xfu), sc, bi), fmaf(float((pk.x >> 20) & 0xfu), sc, bi)),
        q4_f32x2_to_bf16x2(fmaf(float((pk.x >> 24) & 0xfu), sc, bi), fmaf(float(pk.x >> 28), sc, bi))
    );
    out1 = make_uint4(
        q4_f32x2_to_bf16x2(fmaf(float(pk.y & 0xfu), sc, bi), fmaf(float((pk.y >> 4) & 0xfu), sc, bi)),
        q4_f32x2_to_bf16x2(fmaf(float((pk.y >> 8) & 0xfu), sc, bi), fmaf(float((pk.y >> 12) & 0xfu), sc, bi)),
        q4_f32x2_to_bf16x2(fmaf(float((pk.y >> 16) & 0xfu), sc, bi), fmaf(float((pk.y >> 20) & 0xfu), sc, bi)),
        q4_f32x2_to_bf16x2(fmaf(float((pk.y >> 24) & 0xfu), sc, bi), fmaf(float(pk.y >> 28), sc, bi))
    );
}
#endif

__device__ __forceinline__ void grouped_gate_up_swiglu_4b(
    const bfloat* __restrict__ x, const uint* __restrict__ expert_offsets, const uint* __restrict__ sorted_slots,
    const uchar* __restrict__ gate_w, const bfloat* __restrict__ gate_s, const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w, const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b,
    bfloat* __restrict__ inter_out, const MoeParams& p, const uint3 tgid) {
    constexpr uint CHUNK_SLOTS = 32u;
    constexpr uint CW = q4q::DefaultCw<4>::value;  // 32 weights = 16 bytes
    __shared__ uint s_slots[CHUNK_SLOTS];
    __shared__ uint s_toks[CHUNK_SLOTS];
    union SharedBuf {
        struct {
            float g_part[4][CHUNK_SLOTS];
            float u_part[4][CHUNK_SLOTS];
        } simt;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        struct {
            uint4 sA[2][4][16 * 4];  // 8 KiB
            uint4 sB[2][4][16 * 4];  // 8 KiB (rows 0..7 = gate, 8..15 = up)
        } tc;
#endif
    };
    __shared__ SharedBuf s_buf;

    const uint num_active = expert_offsets[p.E + 1u];
    if (tgid.z >= num_active) {
        return;  // block-uniform
    }
    const uint expert = expert_offsets[p.E + 2u + tgid.z];
    const uint start = expert_offsets[expert];
    const uint end = expert_offsets[expert + 1u];
    const uint total_cnt = end - start;
    if (total_cnt == 0u) {
        return;  // block-uniform
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_idx = simdgroup_index_in_threadgroup();
    const uint tid = sg_idx * 32u + lane;
    const uint block_col0 = tgid.x * 8u;
    const uint col0 = block_col0 + sg_idx * 2u;
    const uint K = p.D;
    const uint g_shift = moe_detail::ctz(p.G);
    const size_t expert_row_base = static_cast<size_t>(expert) * static_cast<size_t>(p.I);

    // Zero-barrier fast path for the common `total_cnt == 1` case (~75% of active experts at batch <= 16):
    // reads `x[tok0]` ONCE across 2 gate rows + 2 up rows (`NR = 4`, 4x MLP, zero SMEM/barriers).
    if (total_cnt == 1u) {
        if (col0 >= p.I) {
            return;
        }
        const uint slot0 = sorted_slots[start];
        const uint tok0 = slot0 / p.top_k;
        const size_t r0 = expert_row_base + static_cast<size_t>(col0);
        const size_t r1 = expert_row_base + static_cast<size_t>(min(col0 + 1u, p.I - 1u));
        const q4q::Row rows[4] = {
            q4q::row_of<4>(gate_w, gate_s, gate_b, r0, K, g_shift),
            q4q::row_of<4>(up_w, up_s, up_b, r0, K, g_shift),
            q4q::row_of<4>(gate_w, gate_s, gate_b, r1, K, g_shift),
            q4q::row_of<4>(up_w, up_s, up_b, r1, K, g_shift),
        };
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        q4q::rows_dot<4, CW, 4, 1, 32>(rows, q4q::XBf16{x + static_cast<size_t>(tok0) * K}, K, g_shift, lane, acc);
        const float gv0 = q4q::subgroup_sum<32>(acc[0]);
        const float uv0 = q4q::subgroup_sum<32>(acc[1]);
        const float gv1 = q4q::subgroup_sum<32>(acc[2]);
        const float uv1 = q4q::subgroup_sum<32>(acc[3]);
        if (lane == 0u) {
            bfloat* dst = inter_out + static_cast<size_t>(slot0) * p.I + col0;
            if (col0 + 1u < p.I) {
                const uint packed = pack_bf16x2(q4_silu(gv0) * uv0, q4_silu(gv1) * uv1);
                *reinterpret_cast<uint*>(dst) = packed;
            } else {
                dst[0] = bfloat(q4_silu(gv0) * uv0);
            }
        }
        return;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // SM80+ BF16 Tensor Core path for `total_cnt >= 5` (hot concurrent experts, same-prompt batches,
    // and prefill): BM=16, BN=8 (8 gate + 8 up = 16 B-rows), BK=128, 2-stage double-buffered SMEM.
    if (total_cnt >= 5u && (K & 127u) == 0u && p.G >= 16u) {
        if (block_col0 >= p.I) {
            return;
        }
        constexpr uint TC_BM = 16u;
        constexpr uint TC_BK = 128u;
        const uint n_groups = K >> g_shift;
        const size_t row_stride_bytes = static_cast<size_t>(K) >> 1;
        const uint k_tiles = K >> 7;

        const uint b_row = tid >> 3;         // 0..15 (0..7 gate, 8..15 up)
        const uint b_k8 = tid & 7u;          // 0..7 (16 elements per thread)
        const uint k_chunk = b_k8 >> 1;      // 0..3
        const uint b_half = b_k8 & 1u;       // 0..1
        const uint c4_0 = b_half << 1;       // 0 or 2
        const uint c4_1 = c4_0 + 1u;         // 1 or 3

        const uint local_col = b_row & 7u;
        const bool is_up = (b_row >= 8u);
        const uint gn = block_col0 + local_col;
        const bool b_valid = gn < p.I;
        const size_t w_row_idx = expert_row_base + static_cast<size_t>(b_valid ? gn : 0u);
        const uchar* b_wr = (is_up ? up_w : gate_w) + w_row_idx * row_stride_bytes;
        const bfloat* b_sr = (is_up ? up_s : gate_s) + w_row_idx * static_cast<size_t>(n_groups);
        const bfloat* b_br = (is_up ? up_b : gate_b) + w_row_idx * static_cast<size_t>(n_groups);

        const uint mat = lane >> 3;
        const uint lane8 = lane & 7u;
        const uint a_row_off = lane8 + ((mat & 1u) << 3);
        const uint a_c4_off = mat >> 1;
        const uint b_row_off = lane8 + ((mat >> 1) << 3);
        const uint b_c4_off = mat & 1u;
        const uint gid = lane >> 2;
        const uint tid4 = lane & 3u;
        const uint out_r = tid >> 3;
        const uint out_c = tid & 7u;

        for (uint m0 = start; m0 < end; m0 += TC_BM) {
            const uint cnt = min(TC_BM, end - m0);
            if (tid < cnt) {
                const uint slot = sorted_slots[m0 + tid];
                s_slots[tid] = slot;
                s_toks[tid] = slot / p.top_k;
            }
            threadgroup_barrier_all();

            const bfloat* a_row_ptr =
                (b_row < cnt) ? (x + static_cast<size_t>(s_toks[b_row]) * static_cast<size_t>(K)) : nullptr;

            auto load_stage = [&](uint stage, uint kt) {
                const uint gk = kt * TC_BK + (b_k8 << 4);
                if (a_row_ptr != nullptr) {
                    const uint4* xp = reinterpret_cast<const uint4*>(a_row_ptr + gk);
                    s_buf.tc.sA[stage][k_chunk][moe_swizzle_c4(b_row, c4_0)] = __ldg(xp);
                    s_buf.tc.sA[stage][k_chunk][moe_swizzle_c4(b_row, c4_1)] = __ldg(xp + 1);
                } else {
                    s_buf.tc.sA[stage][k_chunk][moe_swizzle_c4(b_row, c4_0)] = make_uint4(0u, 0u, 0u, 0u);
                    s_buf.tc.sA[stage][k_chunk][moe_swizzle_c4(b_row, c4_1)] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (b_valid) {
                    const uint g_idx = gk >> g_shift;
                    const float sc = q4q::ldg_bf16(b_sr + g_idx);
                    const float bi = q4q::ldg_bf16(b_br + g_idx);
                    uint4 q0, q1;
                    moe_dequant_16_4b_bf16_u4x2(b_wr, gk, sc, bi, q0, q1);
                    s_buf.tc.sB[stage][k_chunk][moe_swizzle_c4(b_row, c4_0)] = q0;
                    s_buf.tc.sB[stage][k_chunk][moe_swizzle_c4(b_row, c4_1)] = q1;
                } else {
                    s_buf.tc.sB[stage][k_chunk][moe_swizzle_c4(b_row, c4_0)] = make_uint4(0u, 0u, 0u, 0u);
                    s_buf.tc.sB[stage][k_chunk][moe_swizzle_c4(b_row, c4_1)] = make_uint4(0u, 0u, 0u, 0u);
                }
            };

            float c_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            load_stage(0u, 0u);
            threadgroup_barrier_all();

            for (uint kt = 0u; kt < k_tiles; ++kt) {
                const uint cur = kt & 1u;
                const uint nxt = cur ^ 1u;

                uint b0[4], b1[4], a0[4], a1[4];
                q4_ldmatrix_x4(b0, s_buf.tc.sB[cur][sg_idx] + moe_swizzle_c4(b_row_off, b_c4_off));
                q4_ldmatrix_x4(b1, s_buf.tc.sB[cur][sg_idx] + moe_swizzle_c4(b_row_off, 2u + b_c4_off));
                q4_ldmatrix_x4(a0, s_buf.tc.sA[cur][sg_idx] + moe_swizzle_c4(a_row_off, a_c4_off));
                q4_ldmatrix_x4(a1, s_buf.tc.sA[cur][sg_idx] + moe_swizzle_c4(a_row_off, 2u + a_c4_off));

                const uint b0_gate[2] = {b0[0], b0[1]};
                const uint b0_up[2] = {b0[2], b0[3]};
                const uint b1_gate[2] = {b1[0], b1[1]};
                const uint b1_up[2] = {b1[2], b1[3]};

                q4_mma_m16n8k16_bf16(c_gate, a0, b0_gate, c_gate);
                q4_mma_m16n8k16_bf16(c_up, a0, b0_up, c_up);
                q4_mma_m16n8k16_bf16(c_gate, a1, b1_gate, c_gate);
                q4_mma_m16n8k16_bf16(c_up, a1, b1_up, c_up);

                if (kt + 1u < k_tiles) {
                    load_stage(nxt, kt + 1u);
                }
                threadgroup_barrier_all();
            }

            // 4-warp intra-CTA K-reduction reusing `s_buf.tc.sA` (4 KiB <= 8 KiB).
            float* smem_red = reinterpret_cast<float*>(s_buf.tc.sA);
            const uint warp_base = sg_idx * 256u;
            const uint r0 = gid;
            const uint r1 = gid + 8u;
            const uint cc = tid4 * 2u;
            smem_red[warp_base + r0 * 16u + cc] = c_gate[0];
            smem_red[warp_base + r0 * 16u + cc + 1u] = c_gate[1];
            smem_red[warp_base + r1 * 16u + cc] = c_gate[2];
            smem_red[warp_base + r1 * 16u + cc + 1u] = c_gate[3];
            smem_red[warp_base + r0 * 16u + 8u + cc] = c_up[0];
            smem_red[warp_base + r0 * 16u + 8u + cc + 1u] = c_up[1];
            smem_red[warp_base + r1 * 16u + 8u + cc] = c_up[2];
            smem_red[warp_base + r1 * 16u + 8u + cc + 1u] = c_up[3];
            threadgroup_barrier_all();

            if (out_r < cnt && (block_col0 + out_c) < p.I) {
                const uint gi = out_r * 16u + out_c;
                const uint ui = gi + 8u;
                const float gv = (smem_red[gi] + smem_red[256u + gi]) + (smem_red[512u + gi] + smem_red[768u + gi]);
                const float uv = (smem_red[ui] + smem_red[256u + ui]) + (smem_red[512u + ui] + smem_red[768u + ui]);
                inter_out[static_cast<size_t>(s_slots[out_r]) * static_cast<size_t>(p.I) + block_col0 + out_c] =
                    bfloat(q4_silu(gv) * uv);
            }
            threadgroup_barrier_all();
        }
        return;
    }
#endif

    // Multi-token expert (`2 <= total_cnt <= 4` or fallback): stage up to 32 slots in SMEM, read
    // each weight chunk ONCE across all `cnt` tokens, keeping register pressure <= 48 regs.
    for (uint m0 = start; m0 < end; m0 += CHUNK_SLOTS) {
        const uint cnt = min(CHUNK_SLOTS, end - m0);
        if (tid < cnt) {
            const uint slot = sorted_slots[m0 + tid];
            s_slots[tid] = slot;
            s_toks[tid] = slot / p.top_k;
        }
        threadgroup_barrier_all();

        if (col0 < p.I) {
#pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint col = col0 + r;
                if (col >= p.I) {
                    break;
                }
                const size_t w_row_idx = expert_row_base + static_cast<size_t>(col);
                const q4q::Row g_row = q4q::row_of<4>(gate_w, gate_s, gate_b, w_row_idx, K, g_shift);
                const q4q::Row u_row = q4q::row_of<4>(up_w, up_s, up_b, w_row_idx, K, g_shift);

                if (K == 2048u && cnt <= 4u) {
                    // Ultra-fast register-only path for `2 <= cnt <= 4`: processes K in two
                    // 1024-wide halves -> only 8 weight regs live at once!
                    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (uint kh = 0u; kh < 2u; ++kh) {
                        const uint k0 = kh * 1024u + lane * CW;
                        const uint g0 = k0 >> g_shift;
                        const size_t b0 = static_cast<size_t>(k0) >> 1;
                        const q4q::Raw gr = q4q::load_raw<4, CW>(g_row.w + b0);
                        const q4q::Raw ur = q4q::load_raw<4, CW>(u_row.w + b0);
                        const float gs = q4q::ldg_bf16(g_row.s + g0);
                        const float gb = q4q::ldg_bf16(g_row.b + g0);
                        const float us = q4q::ldg_bf16(u_row.s + g0);
                        const float ub = q4q::ldg_bf16(u_row.b + g0);
#pragma unroll
                        for (uint t = 0u; t < 4u; ++t) {
                            if (t < cnt) {
                                const q4q::XBf16 xt{x + static_cast<size_t>(s_toks[t]) * 2048u};
                                float gd = 0.0f, ud = 0.0f, xs = 0.0f;
#pragma unroll
                                for (uint s8 = 0u; s8 < 4u; ++s8) {
                                    float xv[8];
                                    xs += xt.load8(k0 + s8 * 8u, xv);
                                    gd += q4q::dot8_raw<4>(gr, s8, xv);
                                    ud += q4q::dot8_raw<4>(ur, s8, xv);
                                }
                                ga[t] += fmaf(gd, gs, xs * gb);
                                ua[t] += fmaf(ud, us, xs * ub);
                            }
                        }
                    }
#pragma unroll
                    for (uint t = 0u; t < 4u; ++t) {
                        if (t < cnt) {
                            const float gv = q4q::subgroup_sum<32>(ga[t]);
                            const float uv = q4q::subgroup_sum<32>(ua[t]);
                            if (lane == 0u) {
                                inter_out[static_cast<size_t>(s_slots[t]) * p.I + col] = bfloat(q4_silu(gv) * uv);
                            }
                        }
                    }
                } else {
                    // General K / pre-SM80 fallback: accumulate per-token partial sums in SMEM
                    // across 1024-wide K steps so every weight byte is still loaded ONLY ONCE!
                    if (lane < cnt) {
                        s_buf.simt.g_part[sg_idx][lane] = 0.0f;
                        s_buf.simt.u_part[sg_idx][lane] = 0.0f;
                    }
                    simdgroup_barrier_all();
                    for (uint kb = 0u; kb < K; kb += 32u * CW) {
                        const uint k0 = kb + lane * CW;
                        const bool valid = k0 < K;
                        const uint kk = valid ? k0 : 0u;
                        const uint g0 = kk >> g_shift;
                        const size_t b0 = static_cast<size_t>(kk) >> 1;
                        const q4q::Raw gr = q4q::load_raw<4, CW>(g_row.w + b0);
                        const q4q::Raw ur = q4q::load_raw<4, CW>(u_row.w + b0);
                        const float gs = q4q::ldg_bf16(g_row.s + g0);
                        const float gb = q4q::ldg_bf16(g_row.b + g0);
                        const float us = q4q::ldg_bf16(u_row.s + g0);
                        const float ub = q4q::ldg_bf16(u_row.b + g0);
                        for (uint t = 0u; t < cnt; ++t) {
                            const q4q::XBf16 xt{x + static_cast<size_t>(s_toks[t]) * K};
                            float gd = 0.0f, ud = 0.0f, xs = 0.0f;
#pragma unroll
                            for (uint s8 = 0u; s8 < 4u; ++s8) {
                                float xv[8];
                                xs += xt.load8(kk + s8 * 8u, xv);
                                gd += q4q::dot8_raw<4>(gr, s8, xv);
                                ud += q4q::dot8_raw<4>(ur, s8, xv);
                            }
                            const float gp = q4q::subgroup_sum<32>(valid ? fmaf(gd, gs, xs * gb) : 0.0f);
                            const float up = q4q::subgroup_sum<32>(valid ? fmaf(ud, us, xs * ub) : 0.0f);
                            if (lane == 0u) {
                                s_buf.simt.g_part[sg_idx][t] += gp;
                                s_buf.simt.u_part[sg_idx][t] += up;
                            }
                        }
                    }
                    simdgroup_barrier_all();
                    if (lane < cnt) {
                        const float gv = s_buf.simt.g_part[sg_idx][lane];
                        const float uv = s_buf.simt.u_part[sg_idx][lane];
                        inter_out[static_cast<size_t>(s_slots[lane]) * p.I + col] = bfloat(q4_silu(gv) * uv);
                    }
                }
            }
        }
        threadgroup_barrier_all();
    }
}

// 5c. Expert-grouped 4-bit down_proj scaled by routing weight: compact active-expert dispatch,
// 8 half-warps x 4 rows/half-warp = BN = 32 output cols/block (64 blocks/expert = 8x fewer blocks!),
// zero-barrier `cnt == 1` fast path, and SM80+ 2-stage double-buffered BF16 Tensor Core path
// (`BM=16, BN=32, BK=64`, zero intra-CTA K-reduction) for `cnt >= 5`.
// Grid: (ceil(D/32), 1, min(E, S*top_k)), Block: (32, 4, 1).
__device__ __forceinline__ void grouped_down_4b(
    const bfloat* __restrict__ inter, const uint* __restrict__ expert_offsets, const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights, const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s,
    const bfloat* __restrict__ down_b, bfloat* __restrict__ expert_out, const MoeParams& p, const uint3 tgid) {
    constexpr uint CHUNK_SLOTS = 64u;
    constexpr uint CW = q4q::DefaultCw<4>::value;  // 32 weights = 16 bytes
    constexpr uint LPR = 16u;
    constexpr uint NR = 4u;
    __shared__ uint s_slots[CHUNK_SLOTS];
    __shared__ float s_w[CHUNK_SLOTS];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sA[2][2][16 * 4];  // 4 KiB (2 stages x 2 k32-slices x 16 rows x 32 bf16)
    __shared__ uint4 sB[2][2][32 * 4];  // 8 KiB (2 stages x 2 k32-slices x 32 rows x 32 bf16)
#endif

    const uint num_active = expert_offsets[p.E + 1u];
    if (tgid.z >= num_active) {
        return;  // block-uniform
    }
    const uint expert = expert_offsets[p.E + 2u + tgid.z];
    const uint start = expert_offsets[expert];
    const uint end = expert_offsets[expert + 1u];
    const uint total_cnt = end - start;
    if (total_cnt == 0u) {
        return;  // block-uniform
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_idx = simdgroup_index_in_threadgroup();
    const uint tid = sg_idx * 32u + lane;
    const uint hw_idx = tid >> 4;   // 0..7 (8 half-warps per block)
    const uint sl = lane & 15u;     // 0..15 lane within half-warp
    const uint block_col0 = tgid.x * (8u * NR);
    const uint col0 = block_col0 + hw_idx * NR;
    const uint K = p.I;
    const uint g_shift = moe_detail::ctz(p.G);
    const size_t expert_row_base = static_cast<size_t>(expert) * static_cast<size_t>(p.D);

    // Zero-barrier fast path for `total_cnt == 1` (~75% of active experts at batch <= 16).
    if (total_cnt == 1u) {
        if (col0 >= p.D) {
            return;
        }
        const uint slot0 = sorted_slots[start];
        const float w0 = top_weights[slot0];
        q4q::Row rows[NR];
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const uint col = min(col0 + r, p.D - 1u);
            rows[r] = q4q::row_of<4>(down_w, down_s, down_b, expert_row_base + static_cast<size_t>(col), K, g_shift);
        }
        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        q4q::rows_dot<4, CW, NR, 1, LPR>(rows, q4q::XBf16{inter + static_cast<size_t>(slot0) * K}, K, g_shift, sl,
                                         acc);
        float out_v[NR];
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            out_v[r] = q4q::subgroup_sum<LPR>(acc[r]) * w0;
        }
        if (sl == 0u) {
            bfloat* dst = expert_out + static_cast<size_t>(slot0) * p.D + col0;
            if (col0 + 3u < p.D) {
                *reinterpret_cast<uint2*>(dst) =
                    make_uint2(pack_bf16x2(out_v[0], out_v[1]), pack_bf16x2(out_v[2], out_v[3]));
            } else {
#pragma unroll
                for (uint r = 0u; r < NR; ++r) {
                    if (col0 + r < p.D) {
                        dst[r] = bfloat(out_v[r]);
                    }
                }
            }
        }
        return;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // SM80+ BF16 Tensor Core path for `total_cnt >= 5`: BM=16, BN=32 (4 warps x 8 N-cols), BK=64,
    // 2-stage double-buffered SMEM (12 KiB), ZERO intra-CTA K-reduction!
    if (total_cnt >= 5u && (K & 63u) == 0u && p.G >= 16u) {
        if (block_col0 >= p.D) {
            return;
        }
        constexpr uint TC_BM = 16u;
        constexpr uint TC_BK = 64u;
        const uint n_groups = K >> g_shift;
        const size_t row_stride_bytes = static_cast<size_t>(K) >> 1;
        const uint k_tiles = K >> 6;
        const bool out_aligned4 = ((p.D & 1u) == 0u) && ((reinterpret_cast<size_t>(expert_out) & 3u) == 0u);

        // A loader: 128 threads -> 16 rows x 8 uint4 (8 bf16/thread, 1 vectorized uint4 load!)
        const uint a_row = tid >> 3;        // 0..15
        const uint a_c8 = tid & 7u;         // 0..7
        const uint a_ks = a_c8 >> 2;        // 0 or 1
        const uint a_c4 = a_c8 & 3u;        // 0..3

        // B loader: 128 threads -> 32 rows x 4 threads/row (16 4-bit weights = 8B -> 2 uint4/thread)
        const uint b_row = tid >> 2;        // 0..31
        const uint b_k4 = tid & 3u;         // 0..3
        const uint b_ks = b_k4 >> 1;        // 0 or 1
        const uint b_half = b_k4 & 1u;      // 0 or 1
        const uint b_c4_0 = b_half << 1;    // 0 or 2
        const uint b_c4_1 = b_c4_0 + 1u;    // 1 or 3

        const uint gn_b = block_col0 + b_row;
        const bool b_valid = gn_b < p.D;
        const size_t w_row_idx = expert_row_base + static_cast<size_t>(b_valid ? gn_b : 0u);
        const uchar* b_wr = down_w + w_row_idx * row_stride_bytes;
        const bfloat* b_sr = down_s + w_row_idx * static_cast<size_t>(n_groups);
        const bfloat* b_br = down_b + w_row_idx * static_cast<size_t>(n_groups);

        const uint warp_n = sg_idx * 8u;
        const uint mat = lane >> 3;
        const uint lane8 = lane & 7u;
        const uint a_row_off = lane8 + ((mat & 1u) << 3);
        const uint a_c4_off = mat >> 1;
        const uint b_row_off = warp_n + lane8;
        const uint b_c4_off = mat;
        const uint gid = lane >> 2;
        const uint tid4 = lane & 3u;

        for (uint m0 = start; m0 < end; m0 += TC_BM) {
            const uint cnt = min(TC_BM, end - m0);
            if (tid < cnt) {
                const uint slot = sorted_slots[m0 + tid];
                s_slots[tid] = slot;
                s_w[tid] = top_weights[slot];
            }
            threadgroup_barrier_all();

            const bfloat* a_row_ptr =
                (a_row < cnt) ? (inter + static_cast<size_t>(s_slots[a_row]) * static_cast<size_t>(K)) : nullptr;

            auto load_stage = [&](uint stage, uint kt) {
                const uint k_base = kt * TC_BK;
                if (a_row_ptr != nullptr) {
                    const uint gk_a = k_base + (a_c8 << 3);
                    sA[stage][a_ks][moe_swizzle_c4(a_row, a_c4)] =
                        __ldg(reinterpret_cast<const uint4*>(a_row_ptr + gk_a));
                } else {
                    sA[stage][a_ks][moe_swizzle_c4(a_row, a_c4)] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (b_valid) {
                    const uint gk_b = k_base + (b_k4 << 4);
                    const uint g_idx = gk_b >> g_shift;
                    const float sc = q4q::ldg_bf16(b_sr + g_idx);
                    const float bi = q4q::ldg_bf16(b_br + g_idx);
                    uint4 q0, q1;
                    moe_dequant_16_4b_bf16_u4x2(b_wr, gk_b, sc, bi, q0, q1);
                    sB[stage][b_ks][moe_swizzle_c4(b_row, b_c4_0)] = q0;
                    sB[stage][b_ks][moe_swizzle_c4(b_row, b_c4_1)] = q1;
                } else {
                    sB[stage][b_ks][moe_swizzle_c4(b_row, b_c4_0)] = make_uint4(0u, 0u, 0u, 0u);
                    sB[stage][b_ks][moe_swizzle_c4(b_row, b_c4_1)] = make_uint4(0u, 0u, 0u, 0u);
                }
            };

            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            load_stage(0u, 0u);
            threadgroup_barrier_all();

            for (uint kt = 0u; kt < k_tiles; ++kt) {
                const uint cur = kt & 1u;
                const uint nxt = cur ^ 1u;
#pragma unroll
                for (uint ks = 0u; ks < 2u; ++ks) {
                    uint b[4], a0[4], a1[4];
                    q4_ldmatrix_x4(b, sB[cur][ks] + moe_swizzle_c4(b_row_off, b_c4_off));
                    q4_ldmatrix_x4(a0, sA[cur][ks] + moe_swizzle_c4(a_row_off, a_c4_off));
                    q4_ldmatrix_x4(a1, sA[cur][ks] + moe_swizzle_c4(a_row_off, 2u + a_c4_off));
                    const uint b_lo[2] = {b[0], b[1]};
                    const uint b_hi[2] = {b[2], b[3]};
                    q4_mma_m16n8k16_bf16(c, a0, b_lo, c);
                    q4_mma_m16n8k16_bf16(c, a1, b_hi, c);
                }
                if (kt + 1u < k_tiles) {
                    load_stage(nxt, kt + 1u);
                }
                threadgroup_barrier_all();
            }

            const uint r0 = gid;
            const uint r1 = gid + 8u;
            const uint gn = block_col0 + warp_n + tid4 * 2u;
            if (r0 < cnt) {
                const float wt0 = s_w[r0];
                bfloat* dst = expert_out + static_cast<size_t>(s_slots[r0]) * static_cast<size_t>(p.D) + gn;
                if (gn + 1u < p.D) {
                    const uint packed = q4_f32x2_to_bf16x2(c[0] * wt0, c[1] * wt0);
                    if (out_aligned4) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                        dst[1].bits = static_cast<ushort>(packed >> 16);
                    }
                } else if (gn < p.D) {
                    dst[0] = bfloat(c[0] * wt0);
                }
            }
            if (r1 < cnt) {
                const float wt1 = s_w[r1];
                bfloat* dst = expert_out + static_cast<size_t>(s_slots[r1]) * static_cast<size_t>(p.D) + gn;
                if (gn + 1u < p.D) {
                    const uint packed = q4_f32x2_to_bf16x2(c[2] * wt1, c[3] * wt1);
                    if (out_aligned4) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                        dst[1].bits = static_cast<ushort>(packed >> 16);
                    }
                } else if (gn < p.D) {
                    dst[0] = bfloat(c[2] * wt1);
                }
            }
            threadgroup_barrier_all();
        }
        return;
    }
#endif

    // Multi-token expert (`2 <= total_cnt <= 4` or fallback): load all 4 `K = 512` rows ONCE in
    // registers (`4 uint4` = 16 regs + 8 scale/bias regs) and multiply across all `cnt` slots.
    for (uint m0 = start; m0 < end; m0 += CHUNK_SLOTS) {
        const uint cnt = min(CHUNK_SLOTS, end - m0);
        if (tid < cnt) {
            const uint slot = sorted_slots[m0 + tid];
            s_slots[tid] = slot;
            s_w[tid] = top_weights[slot];
        }
        threadgroup_barrier_all();

        if (col0 < p.D) {
            q4q::Row rows[NR];
#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const uint col = min(col0 + r, p.D - 1u);
                rows[r] =
                    q4q::row_of<4>(down_w, down_s, down_b, expert_row_base + static_cast<size_t>(col), K, g_shift);
            }

            if (K == 512u) {
                const uint k0 = sl * CW;
                const uint g0 = k0 >> g_shift;
                const size_t byte0 = static_cast<size_t>(k0) >> 1;
                q4q::Raw dr[NR];
                float ds[NR];
                float db[NR];
#pragma unroll
                for (uint r = 0u; r < NR; ++r) {
                    dr[r] = q4q::load_raw<4, CW>(rows[r].w + byte0);
                    ds[r] = q4q::ldg_bf16(rows[r].s + g0);
                    db[r] = q4q::ldg_bf16(rows[r].b + g0);
                }

                for (uint t = 0u; t < cnt; ++t) {
                    const uint slot = s_slots[t];
                    const float wt = s_w[t];
                    const q4q::XBf16 xt{inter + static_cast<size_t>(slot) * 512u};
                    float dot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float xs = 0.0f;
#pragma unroll
                    for (uint s8 = 0u; s8 < 4u; ++s8) {
                        float xv[8];
                        xs += xt.load8(k0 + s8 * 8u, xv);
#pragma unroll
                        for (uint r = 0u; r < NR; ++r) {
                            dot[r] += q4q::dot8_raw<4>(dr[r], s8, xv);
                        }
                    }
                    float out_v[NR];
#pragma unroll
                    for (uint r = 0u; r < NR; ++r) {
                        out_v[r] = q4q::subgroup_sum<LPR>(fmaf(dot[r], ds[r], xs * db[r])) * wt;
                    }
                    if (sl == 0u) {
                        bfloat* dst = expert_out + static_cast<size_t>(slot) * p.D + col0;
                        if (col0 + 3u < p.D) {
                            *reinterpret_cast<uint2*>(dst) =
                                make_uint2(pack_bf16x2(out_v[0], out_v[1]), pack_bf16x2(out_v[2], out_v[3]));
                        } else {
#pragma unroll
                            for (uint r = 0u; r < NR; ++r) {
                                if (col0 + r < p.D) {
                                    dst[r] = bfloat(out_v[r]);
                                }
                            }
                        }
                    }
                }
            } else {
                for (uint t = 0u; t < cnt; ++t) {
                    const uint slot = s_slots[t];
                    const float wt = s_w[t];
                    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
                    q4q::rows_dot<4, CW, NR, 1, LPR>(rows, q4q::XBf16{inter + static_cast<size_t>(slot) * K}, K,
                                                     g_shift, sl, acc);
                    float out_v[NR];
#pragma unroll
                    for (uint r = 0u; r < NR; ++r) {
                        out_v[r] = q4q::subgroup_sum<LPR>(acc[r]) * wt;
                    }
                    if (sl == 0u) {
                        bfloat* dst = expert_out + static_cast<size_t>(slot) * p.D + col0;
                        if (col0 + 3u < p.D) {
                            *reinterpret_cast<uint2*>(dst) =
                                make_uint2(pack_bf16x2(out_v[0], out_v[1]), pack_bf16x2(out_v[2], out_v[3]));
                        } else {
#pragma unroll
                            for (uint r = 0u; r < NR; ++r) {
                                if (col0 + r < p.D) {
                                    dst[r] = bfloat(out_v[r]);
                                }
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier_all();
    }
}

// 5d. Sum of the top_k expert outputs + sigmoid(shared gate) * shared_out, 4 columns per thread.
// Grid (D/4, S, 1), TG (min(D/4, 256), 1, 1).
__device__ __forceinline__ void combine_shared(const bfloat* __restrict__ expert_out,
                                               const bfloat* __restrict__ shared_out,
                                               const bfloat* __restrict__ shared_gate_logit, bfloat* __restrict__ out,
                                               const MoeParams& p, const uint3 gid) {
    const uint d4 = p.D >> 2;
    const uint i = gid.x;
    const uint s = gid.y;
    if (i >= d4 || s >= p.S) {
        return;
    }

    const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
    float acc[4];
    load_bf16x4(shared_out + static_cast<size_t>(s) * p.D + static_cast<size_t>(i) * 4, acc);
#pragma unroll
    for (uint c = 0; c < 4; ++c) {
        acc[c] *= sg;
    }

    const size_t base_slot = static_cast<size_t>(s) * p.top_k;
    if (p.top_k == 8u) {
#pragma unroll
        for (uint k = 0; k < 8u; ++k) {
            float eo[4];
            load_bf16x4(expert_out + (base_slot + k) * p.D + static_cast<size_t>(i) * 4, eo);
#pragma unroll
            for (uint c = 0; c < 4; ++c) {
                acc[c] += eo[c];
            }
        }
    } else {
        for (uint k = 0; k < p.top_k; ++k) {
            float eo[4];
            load_bf16x4(expert_out + (base_slot + k) * p.D + static_cast<size_t>(i) * 4, eo);
#pragma unroll
            for (uint c = 0; c < 4; ++c) {
                acc[c] += eo[c];
            }
        }
    }

    *reinterpret_cast<uint2*>(out + static_cast<size_t>(s) * p.D + static_cast<size_t>(i) * 4) =
        make_uint2(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]));
}

// 6. Router GEMM for prefill (replaces the Apple NAX kernel): logits[S, E] (f32, row-major)
// = x[S, D] @ gate_w[E, D]^T. Blocks (ceil(E/64), ceil(S/64), 1), TG (32, 4, 1).
// Each of the 128 threads owns an 8 (tokens) x 4 (experts) micro-tile: tokens tm + 8 * i and
// experts tn + 16 * j. K is staged in 32-wide f32 slices stored transposed ([k][row]) so the
// global loads coalesce along k and the inner-loop shared reads are conflict-free.
__device__ __forceinline__ void router_gemm_tiled(const bfloat* __restrict__ x, const bfloat* __restrict__ gate_w,
                                                  float* __restrict__ logits_out, const MoeParams& p,
                                                  const uint3 tgid) {
    constexpr uint THREADS = 128;
    constexpr uint MI = 8;  // token rows per thread
    constexpr uint NJ = 4;  // expert columns per thread
    __shared__ float as[GEMM_BK * GEMM_SMEM_STRIDE];
    __shared__ float bs[GEMM_BK * GEMM_SMEM_STRIDE];

    const uint m_block = tgid.y * GEMM_TILE;
    const uint n_block = tgid.x * GEMM_TILE;
    const uint tid = thread_index_in_threadgroup();
    const uint tm = tid / 16;  // 0..7
    const uint tn = tid % 16;  // 0..15

    float acc[MI][NJ];
#pragma unroll
    for (uint i = 0; i < MI; ++i) {
#pragma unroll
        for (uint j = 0; j < NJ; ++j) acc[i][j] = 0.0f;
    }

    for (uint k_base = 0; k_base < p.D; k_base += GEMM_BK) {
        // 64 rows x 32 k per operand = 16 elements per thread; one warp covers one row slice.
#pragma unroll
        for (uint it = 0; it < (GEMM_TILE * GEMM_BK) / THREADS; ++it) {
            const uint idx = tid + it * THREADS;
            const uint row = idx / GEMM_BK;
            const uint kk = idx % GEMM_BK;
            const uint gk = k_base + kk;
            const uint gm = m_block + row;
            const uint gn = n_block + row;
            as[kk * GEMM_SMEM_STRIDE + row] =
                (gm < p.S && gk < p.D) ? static_cast<float>(x[static_cast<size_t>(gm) * p.D + gk]) : 0.0f;
            bs[kk * GEMM_SMEM_STRIDE + row] =
                (gn < p.E && gk < p.D) ? static_cast<float>(gate_w[static_cast<size_t>(gn) * p.D + gk]) : 0.0f;
        }
        threadgroup_barrier_all();

#pragma unroll 8
        for (uint kk = 0; kk < GEMM_BK; ++kk) {
            float a[MI];
            float b[NJ];
#pragma unroll
            for (uint i = 0; i < MI; ++i) a[i] = as[kk * GEMM_SMEM_STRIDE + tm + 8 * i];
#pragma unroll
            for (uint j = 0; j < NJ; ++j) b[j] = bs[kk * GEMM_SMEM_STRIDE + tn + 16 * j];
#pragma unroll
            for (uint i = 0; i < MI; ++i) {
#pragma unroll
                for (uint j = 0; j < NJ; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
            }
        }
        threadgroup_barrier_all();
    }

#pragma unroll
    for (uint i = 0; i < MI; ++i) {
        const uint gm = m_block + tm + 8 * i;
#pragma unroll
        for (uint j = 0; j < NJ; ++j) {
            const uint gn = n_block + tn + 16 * j;
            if (gm < p.S && gn < p.E) {
                logits_out[static_cast<size_t>(gm) * p.E + gn] = acc[i][j];
            }
        }
    }
}

}  // namespace moe_detail

// Entry points ---------------------------------------------------------------------------------

Q4_KERNEL moe_router_matvec_bf16_native(Q4_GRID_PARAM, const bfloat* __restrict__ x,
                                        const bfloat* __restrict__ gate_w, float* __restrict__ logits_out,
                                        const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // warp-uniform (32-wide x)
    moe_detail::router_matvec(x, gate_w, logits_out, p, thread_position_in_grid());
}

Q4_KERNEL moe_router_gemm_bf16_tiled(Q4_GRID_PARAM, const bfloat* __restrict__ x,
                                     const bfloat* __restrict__ gate_w, float* __restrict__ logits_out,
                                     const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;  // dispatch_threadgroups: every thread is inside the grid
    moe_detail::router_gemm_tiled(x, gate_w, logits_out, p, threadgroup_position_in_grid());
}

Q4_KERNEL moe_topk8_softmax_native(Q4_GRID_PARAM, const float* __restrict__ logits, int* __restrict__ top_idx,
                                   float* __restrict__ top_weights, const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // warp-uniform (32-wide x)
    moe_detail::topk_softmax(logits, top_idx, top_weights, p, thread_position_in_grid());
}

Q4_KERNEL moe_router_topk_fused_native(Q4_GRID_PARAM, const bfloat* __restrict__ x, const bfloat* __restrict__ gate_w,
                                       float* __restrict__ logits_scratch, int* __restrict__ top_idx,
                                       float* __restrict__ top_weights, uint* __restrict__ done,
                                       const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;  // dispatch_threadgroups: every thread is inside the grid
    moe_detail::router_topk_fused(x, gate_w, logits_scratch, top_idx, top_weights, done, p,
                                  threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(64, 12) moe_router_topk_tc_native(Q4_GRID_PARAM, const bfloat* __restrict__ x,
                                                   const bfloat* __restrict__ gate_w,
                                                   float* __restrict__ logits_scratch, int* __restrict__ top_idx,
                                                   float* __restrict__ top_weights, uint* __restrict__ done,
                                                   const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    moe_detail::router_topk_tc_impl(x, gate_w, logits_scratch, top_idx, top_weights, done, p,
                                    threadgroup_position_in_grid());
#else
    (void)x; (void)gate_w; (void)logits_scratch; (void)top_idx; (void)top_weights; (void)done; (void)p;
#endif
}

Q4_KERNEL moe_gate_up_swiglu_qmv_4b(Q4_GRID_PARAM, const bfloat* __restrict__ x, const int* __restrict__ top_idx,
                                    const uchar* __restrict__ gate_w, const bfloat* __restrict__ gate_s,
                                    const bfloat* __restrict__ gate_b, const uchar* __restrict__ up_w,
                                    const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b,
                                    bfloat* __restrict__ inter_out, const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // warp-uniform (32-wide x)
    moe_detail::gate_up_swiglu_qmv_4b(x, top_idx, gate_w, gate_s, gate_b, up_w, up_s, up_b, inter_out, p, thread_position_in_grid());
}

Q4_KERNEL moe_down_combine_qmv_4b(Q4_GRID_PARAM, const bfloat* __restrict__ inter, const int* __restrict__ top_idx,
                                  const float* __restrict__ top_weights, const uchar* __restrict__ down_w,
                                  const bfloat* __restrict__ down_s, const bfloat* __restrict__ down_b,
                                  const bfloat* __restrict__ shared_out, const bfloat* __restrict__ shared_gate_logit,
                                  bfloat* __restrict__ out, const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // warp-uniform (32-wide x)
    moe_detail::down_combine_qmv_4b(inter, top_idx, top_weights, down_w, down_s, down_b, shared_out,
                                    shared_gate_logit, out, p, thread_position_in_grid());
}

#define MOE_DOWN_SHARED_PARAMS                                                                                 \
    Q4_GRID_PARAM, const bfloat *__restrict__ inter, const int *__restrict__ top_idx,                          \
        const float *__restrict__ top_weights, const uchar *__restrict__ down_w,                               \
        const bfloat *__restrict__ down_s, const bfloat *__restrict__ down_b,                                  \
        const bfloat *__restrict__ shared_act, const uchar *__restrict__ sh_w, const bfloat *__restrict__ sh_s,\
        const bfloat *__restrict__ sh_b, const bfloat *__restrict__ shared_gate_logit, bfloat *__restrict__ out,\
        const moe_detail::MoeDownSharedParams sp

#define MOE_DEFINE_DOWN_SHARED(BITS)                                                                           \
    Q4_KERNEL_BOUNDS(128, 8) moe_down_shared_combine_##BITS##b(MOE_DOWN_SHARED_PARAMS) {                       \
        if (!q4_in_grid(q4_threads_per_grid)) return;                                                          \
        moe_detail::down_shared_combine_impl<BITS>(inter, top_idx, top_weights, down_w, down_s, down_b,        \
                                                   shared_act, sh_w, sh_s, sh_b, shared_gate_logit, out, sp,   \
                                                   thread_position_in_grid());                                 \
    }

MOE_DEFINE_DOWN_SHARED(8)
MOE_DEFINE_DOWN_SHARED(6)
MOE_DEFINE_DOWN_SHARED(4)

#undef MOE_DEFINE_DOWN_SHARED
#undef MOE_DOWN_SHARED_PARAMS

#define MOE_OPS_SHARED_PARAMS                                                                          \
    Q4_GRID_PARAM, const bfloat *__restrict__ x, const uchar *__restrict__ gu_w,                       \
        const bfloat *__restrict__ gu_s, const bfloat *__restrict__ gu_b, const uchar *__restrict__ sg_w, \
        const bfloat *__restrict__ sg_s, const bfloat *__restrict__ sg_b, bfloat *__restrict__ act_out, \
        bfloat *__restrict__ gate_out, const moe_detail::SharedFusedParams p
#define MOE_OPS_SHARED_ARGS x, gu_w, gu_s, gu_b, sg_w, sg_s, sg_b, act_out, gate_out, p, thread_position_in_grid().y

#define MOE_OPS_DEFINE_SHARED_FUSED(BITS)                                                    \
    Q4_KERNEL moe_shared_gate_up_swiglu_qmv_##BITS##b(MOE_OPS_SHARED_PARAMS) {               \
        if (!q4_in_grid(q4_threads_per_grid)) return; /* warp-uniform (32-wide x) */          \
        moe_detail::shared_fused<BITS, 1>(MOE_OPS_SHARED_ARGS);                              \
    }                                                                                        \
    Q4_KERNEL moe_shared_gate_up_swiglu_m2_##BITS##b(MOE_OPS_SHARED_PARAMS) {                \
        if (!q4_in_grid(q4_threads_per_grid)) return;                                        \
        moe_detail::shared_fused<BITS, 2>(MOE_OPS_SHARED_ARGS);                           \
    }                                                                                        \
    Q4_KERNEL moe_shared_gate_up_swiglu_m3_##BITS##b(MOE_OPS_SHARED_PARAMS) {                \
        if (!q4_in_grid(q4_threads_per_grid)) return;                                        \
        moe_detail::shared_fused<BITS, 3>(MOE_OPS_SHARED_ARGS);                           \
    }                                                                                        \
    Q4_KERNEL moe_shared_gate_up_swiglu_m4_##BITS##b(MOE_OPS_SHARED_PARAMS) {                \
        if (!q4_in_grid(q4_threads_per_grid)) return;                                        \
        moe_detail::shared_fused<BITS, 4>(MOE_OPS_SHARED_ARGS);                           \
    }

MOE_OPS_DEFINE_SHARED_FUSED(8)
MOE_OPS_DEFINE_SHARED_FUSED(6)
MOE_OPS_DEFINE_SHARED_FUSED(4)

Q4_KERNEL moe_bucket_sort_native(Q4_GRID_PARAM, const int* __restrict__ top_idx, uint* __restrict__ expert_offsets,
                                 uint* __restrict__ sorted_slots, const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;  // dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    (void)q4_block_offset;
    moe_detail::bucket_sort(top_idx, expert_offsets, sorted_slots, p);
}

Q4_KERNEL_BOUNDS(128, 6) moe_grouped_gate_up_swiglu_4b(Q4_GRID_PARAM, const bfloat* __restrict__ x,
                                        const uint* __restrict__ expert_offsets, const uint* __restrict__ sorted_slots,
                                        const uchar* __restrict__ gate_w, const bfloat* __restrict__ gate_s,
                                        const bfloat* __restrict__ gate_b, const uchar* __restrict__ up_w,
                                        const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b,
                                        bfloat* __restrict__ inter_out, const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;  // dispatch_threadgroups: every thread is inside the grid
    moe_detail::grouped_gate_up_swiglu_4b(x, expert_offsets, sorted_slots, gate_w, gate_s, gate_b, up_w, up_s, up_b,
                                          inter_out, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(128, 6) moe_grouped_down_4b(Q4_GRID_PARAM, const bfloat* __restrict__ inter, const uint* __restrict__ expert_offsets,
                              const uint* __restrict__ sorted_slots, const float* __restrict__ top_weights,
                              const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s,
                              const bfloat* __restrict__ down_b, bfloat* __restrict__ expert_out,
                              const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;  // dispatch_threadgroups: every thread is inside the grid
    moe_detail::grouped_down_4b(inter, expert_offsets, sorted_slots, top_weights, down_w, down_s, down_b, expert_out, p,
                                threadgroup_position_in_grid());
}

Q4_KERNEL moe_combine_shared_native(Q4_GRID_PARAM, const bfloat* __restrict__ expert_out,
                                    const bfloat* __restrict__ shared_out,
                                    const bfloat* __restrict__ shared_gate_logit, bfloat* __restrict__ out,
                                    const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // last block may extend past D/4
    moe_detail::combine_shared(expert_out, shared_out, shared_gate_logit, out, p, thread_position_in_grid());
}

// ---------------------------------------------------------------------------
// Bounded SLRU GPU Slab Paged 4-bit MoE kernels (`clade:RES-236` P0-2, `clade:DES-474` Phase 6B)
// Uses native 64-bit CUDA virtual addresses in `expert_addrs[E]` (`0` = cold miss).
// Matches `LaunchTuning` CUDA `rows.moe_gate_up = 1` and `rows.moe_down = 1`.
// ---------------------------------------------------------------------------
namespace moe_paged_detail {

struct ExpertPagedLayout {
    uint off_gate_w;
    uint off_gate_s;
    uint off_gate_b;
    uint off_up_w;
    uint off_up_s;
    uint off_up_b;
    uint off_down_w;
    uint off_down_s;
    uint off_down_b;
    uint slot_bytes;
};

}  // namespace moe_paged_detail

Q4_KERNEL moe_gate_up_swiglu_qmv_4b_paged(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const int* __restrict__ top_idx,
    const unsigned long long* __restrict__ expert_addrs,
    uint* __restrict__ miss_flag,
    bfloat* __restrict__ inter_out,
    const moe_detail::MoeParams p,
    const moe_paged_detail::ExpertPagedLayout lay
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    constexpr uint CW = q4q::DefaultCw<4>::value;
    const uint3 gid = thread_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint row = gid.y;
    const uint slot_global = gid.z;
    if (row >= p.I || slot_global >= p.S * p.top_k) {
        return;  // warp-uniform
    }
    const uint s = slot_global / p.top_k;
    const uint expert = static_cast<uint>(top_idx[slot_global]);
    const unsigned long long base_addr = expert_addrs[expert];
    if (base_addr == 0ull) {
        if (lane == 0u) {
            atomicOr(miss_flag, 1u);
        }
        return;
    }

    const uchar* gate_w = reinterpret_cast<const uchar*>(base_addr + lay.off_gate_w);
    const bfloat* gate_s = reinterpret_cast<const bfloat*>(base_addr + lay.off_gate_s);
    const bfloat* gate_b = reinterpret_cast<const bfloat*>(base_addr + lay.off_gate_b);
    const uchar* up_w = reinterpret_cast<const uchar*>(base_addr + lay.off_up_w);
    const bfloat* up_s = reinterpret_cast<const bfloat*>(base_addr + lay.off_up_s);
    const bfloat* up_b = reinterpret_cast<const bfloat*>(base_addr + lay.off_up_b);
    const uint K = p.D;
    const uint g_shift = moe_detail::ctz(p.G);

    q4q::Row rows[2];
    rows[0] = q4q::row_of<4>(gate_w, gate_s, gate_b, row, K, g_shift);
    rows[1] = q4q::row_of<4>(up_w, up_s, up_b, row, K, g_shift);
    float acc[2] = {0.0f, 0.0f};
    q4q::rows_dot<4, CW, 2, 2, 32>(rows, q4q::XBf16{x + static_cast<size_t>(s) * K}, K, g_shift, lane, acc);

    const float gv = q4q::subgroup_sum<32>(acc[0]);
    const float uv = q4q::subgroup_sum<32>(acc[1]);
    if (lane == 0u) {
        inter_out[static_cast<size_t>(slot_global) * p.I + row] = bfloat(q4_silu(gv) * uv);
    }
}

Q4_KERNEL moe_down_combine_qmv_4b_paged(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ inter,
    const int* __restrict__ top_idx,
    const float* __restrict__ top_weights,
    const unsigned long long* __restrict__ expert_addrs,
    uint* __restrict__ miss_flag,
    const bfloat* __restrict__ shared_out,
    const bfloat* __restrict__ shared_gate_logit,
    bfloat* __restrict__ out,
    const moe_detail::MoeParams p,
    const moe_paged_detail::ExpertPagedLayout lay
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    if (*miss_flag != 0u) {
        return;
    }
    constexpr uint CW = q4q::DefaultCw<4>::value;
    const uint3 gid = thread_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint row = gid.y;
    const uint s = gid.z;
    if (row >= p.D || s >= p.S) {
        return;  // warp-uniform
    }
    const uint K = p.I;
    const uint g_shift = moe_detail::ctz(p.G);
    float routed = 0.0f;

    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint slot_global = s * p.top_k + slot;
        const uint expert = static_cast<uint>(top_idx[slot_global]);
        const unsigned long long base_addr = expert_addrs[expert];
        if (base_addr == 0ull) {
            if (lane == 0u) {
                atomicOr(miss_flag, 1u);
            }
            return;
        }
        const uchar* down_w = reinterpret_cast<const uchar*>(base_addr + lay.off_down_w);
        const bfloat* down_s = reinterpret_cast<const bfloat*>(base_addr + lay.off_down_s);
        const bfloat* down_b = reinterpret_cast<const bfloat*>(base_addr + lay.off_down_b);
        q4q::Row r[1];
        r[0] = q4q::row_of<4>(down_w, down_s, down_b, row, K, g_shift);
        float acc[1] = {0.0f};
        q4q::rows_dot<4, CW, 1, 2, 32>(
            r, q4q::XBf16{inter + static_cast<size_t>(slot_global) * K}, K, g_shift, lane, acc
        );
        routed = fmaf(top_weights[slot_global], q4q::subgroup_sum<32>(acc[0]), routed);
    }

    const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
    if (lane == 0u) {
        const size_t idx = static_cast<size_t>(s) * p.D + row;
        out[idx] = bfloat(fmaf(sg, static_cast<float>(shared_out[idx]), routed));
    }
}

// ---------------------------------------------------------------------------
// Opt-in 3-bit g64 Mixed-Precision Routed MoE Kernels (`clade:DES-477` V4-P5/P6)
// Matches the fixed `NR = 2` (gate/up) and `NR = 4` (down) launcher geometry in
// `kernels/mod.rs` using vectorized 32-bit `uint3` / 16-bit `ushort3` loads.
// ---------------------------------------------------------------------------
namespace moe_3b_detail {

__device__ __forceinline__ void unpack_8_u3(const uchar* ptr, float (&w)[8]) {
    const uint bits24 = uint(ptr[0]) | (uint(ptr[1]) << 8) | (uint(ptr[2]) << 16);
    w[0] = float(bits24 & 0x7u);
    w[1] = float((bits24 >> 3) & 0x7u);
    w[2] = float((bits24 >> 6) & 0x7u);
    w[3] = float((bits24 >> 9) & 0x7u);
    w[4] = float((bits24 >> 12) & 0x7u);
    w[5] = float((bits24 >> 15) & 0x7u);
    w[6] = float((bits24 >> 18) & 0x7u);
    w[7] = float((bits24 >> 21) & 0x7u);
}

__device__ __forceinline__ float dot_16_u3_ushort3(const ushort* sp, const float (&x)[16]) {
    const uint s0 = uint(sp[0]);
    const uint s1 = uint(sp[1]);
    const uint s2 = uint(sp[2]);
    const uint lo = s0 | ((s1 & 0xFFu) << 16);
    const uint hi = (s1 >> 8) | (s2 << 8);
    const float a0 = fmaf(float(lo & 7u), x[0], fmaf(float((lo >> 6) & 7u), x[2],
                     fmaf(float((lo >> 12) & 7u), x[4], float((lo >> 18) & 7u) * x[6])));
    const float a1 = fmaf(float((lo >> 3) & 7u), x[1], fmaf(float((lo >> 9) & 7u), x[3],
                     fmaf(float((lo >> 15) & 7u), x[5], float((lo >> 21) & 7u) * x[7])));
    const float b0 = fmaf(float(hi & 7u), x[8], fmaf(float((hi >> 6) & 7u), x[10],
                     fmaf(float((hi >> 12) & 7u), x[12], float((hi >> 18) & 7u) * x[14])));
    const float b1 = fmaf(float((hi >> 3) & 7u), x[9], fmaf(float((hi >> 9) & 7u), x[11],
                     fmaf(float((hi >> 15) & 7u), x[13], float((hi >> 21) & 7u) * x[15])));
    return (a0 + a1) + (b0 + b1);
}

__device__ __forceinline__ float dot_32_u3_uint3(const uint* wp, const float (&x)[32]) {
    const uint u0 = wp[0];
    const uint u1 = wp[1];
    const uint u2 = wp[2];
    const float d0 = fmaf(float(u0 & 7u), x[0], fmaf(float((u0 >> 6) & 7u), x[2],
                     fmaf(float((u0 >> 12) & 7u), x[4], fmaf(float((u0 >> 18) & 7u), x[6],
                     float((u0 >> 24) & 7u) * x[8]))));
    const float d1 = fmaf(float((u0 >> 3) & 7u), x[1], fmaf(float((u0 >> 9) & 7u), x[3],
                     fmaf(float((u0 >> 15) & 7u), x[5], fmaf(float((u0 >> 21) & 7u), x[7],
                     float((u0 >> 27) & 7u) * x[9]))));
    const uint w10 = (u0 >> 30) | ((u1 & 1u) << 2);
    const float d2 = fmaf(float(w10), x[10], fmaf(float((u1 >> 4) & 7u), x[12],
                     fmaf(float((u1 >> 10) & 7u), x[14], fmaf(float((u1 >> 16) & 7u), x[16],
                     fmaf(float((u1 >> 22) & 7u), x[18], float((u1 >> 28) & 7u) * x[20])))));
    const float d3 = fmaf(float((u1 >> 1) & 7u), x[11], fmaf(float((u1 >> 7) & 7u), x[13],
                     fmaf(float((u1 >> 13) & 7u), x[15], fmaf(float((u1 >> 19) & 7u), x[17],
                     float((u1 >> 25) & 7u) * x[19]))));
    const uint w21 = (u1 >> 31) | ((u2 & 3u) << 1);
    const float d4 = fmaf(float((u2 >> 2) & 7u), x[22], fmaf(float((u2 >> 8) & 7u), x[24],
                     fmaf(float((u2 >> 14) & 7u), x[26], fmaf(float((u2 >> 20) & 7u), x[28],
                     float((u2 >> 26) & 7u) * x[30]))));
    const float d5 = fmaf(float(w21), x[21], fmaf(float((u2 >> 5) & 7u), x[23],
                     fmaf(float((u2 >> 11) & 7u), x[25], fmaf(float((u2 >> 17) & 7u), x[27],
                     fmaf(float((u2 >> 23) & 7u), x[29], float((u2 >> 29) & 7u) * x[31])))));
    return ((d0 + d1) + (d2 + d3)) + (d4 + d5);
}

}  // namespace moe_3b_detail

Q4_KERNEL moe_gate_up_swiglu_qmv_3b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const int* __restrict__ top_idx,
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    bfloat* __restrict__ inter_out,
    const moe_detail::MoeParams p
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    constexpr uint NR = 2u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint row0 = gid.y * NR;
    const uint slot_global = gid.z;
    if (row0 >= p.I || slot_global >= p.S * p.top_k) {
        return;
    }

    const uint s = slot_global / p.top_k;
    const uint expert = static_cast<uint>(top_idx[slot_global]);
    const uint K = p.D;
    const uint g_shift = moe_detail::ctz(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = (size_t(K) * 3u) >> 3;
    const size_t expert_w_off = size_t(expert) * size_t(p.I) * row_bytes;
    const size_t expert_sb_off = size_t(expert) * size_t(p.I) * size_t(n_groups);

    const bfloat* xs = x + size_t(s) * size_t(K);
    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    const uchar* gw_r[NR];
    const bfloat* gs_r[NR];
    const bfloat* gb_r[NR];
    const uchar* uw_r[NR];
    const bfloat* us_r[NR];
    const bfloat* ub_r[NR];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const uint row = min(row0 + r, p.I - 1u);
        gw_r[r] = gate_w + expert_w_off + size_t(row) * row_bytes;
        gs_r[r] = gate_s + expert_sb_off + size_t(row) * size_t(n_groups);
        gb_r[r] = gate_b + expert_sb_off + size_t(row) * size_t(n_groups);
        uw_r[r] = up_w + expert_w_off + size_t(row) * row_bytes;
        us_r[r] = up_s + expert_sb_off + size_t(row) * size_t(n_groups);
        ub_r[r] = up_b + expert_sb_off + size_t(row) * size_t(n_groups);
    }

    if ((K & 1023u) == 0u && p.G >= 32u) {
        for (uint k_base = 0u; k_base < K; k_base += 1024u) {
            const uint k_idx = k_base + lane * 32u;
            float xv[32];
            float x_sum = 0.0f;
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                moe_detail::load_bf16x4(xs + k_idx + i * 4u, xv + i * 4u);
                x_sum += (xv[i * 4u + 0u] + xv[i * 4u + 1u]) + (xv[i * 4u + 2u] + xv[i * 4u + 3u]);
            }
            const uint g_idx = k_idx >> g_shift;
            const size_t k_byte = (size_t(k_idx) >> 3) * 3u;
#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const float dg = moe_3b_detail::dot_32_u3_uint3(
                    reinterpret_cast<const uint*>(gw_r[r] + k_byte), xv);
                g_acc[r] = fmaf(dg, float(gs_r[r][g_idx]), fmaf(x_sum, float(gb_r[r][g_idx]), g_acc[r]));
                const float du = moe_3b_detail::dot_32_u3_uint3(
                    reinterpret_cast<const uint*>(uw_r[r] + k_byte), xv);
                u_acc[r] = fmaf(du, float(us_r[r][g_idx]), fmaf(x_sum, float(ub_r[r][g_idx]), u_acc[r]));
            }
        }
    } else {
        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            const uint k_idx = k_base + lane * 8u;
            if (k_idx < K) {
                float xv[8];
                moe_detail::load_bf16x8(xs + k_idx, xv);
                const float x_sum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
                const uint g_idx = k_idx >> g_shift;
                const size_t k_byte = (size_t(k_idx) >> 3) * 3u;
#pragma unroll
                for (uint r = 0u; r < NR; ++r) {
                    float wv[8];
                    moe_3b_detail::unpack_8_u3(gw_r[r] + k_byte, wv);
                    const float dg0 = fmaf(wv[0], xv[0], fmaf(wv[2], xv[2], fmaf(wv[4], xv[4], wv[6] * xv[6])));
                    const float dg1 = fmaf(wv[1], xv[1], fmaf(wv[3], xv[3], fmaf(wv[5], xv[5], wv[7] * xv[7])));
                    g_acc[r] = fmaf(dg0 + dg1, float(gs_r[r][g_idx]), fmaf(x_sum, float(gb_r[r][g_idx]), g_acc[r]));

                    moe_3b_detail::unpack_8_u3(uw_r[r] + k_byte, wv);
                    const float du0 = fmaf(wv[0], xv[0], fmaf(wv[2], xv[2], fmaf(wv[4], xv[4], wv[6] * xv[6])));
                    const float du1 = fmaf(wv[1], xv[1], fmaf(wv[3], xv[3], fmaf(wv[5], xv[5], wv[7] * xv[7])));
                    u_acc[r] = fmaf(du0 + du1, float(us_r[r][g_idx]), fmaf(x_sum, float(ub_r[r][g_idx]), u_acc[r]));
                }
            }
        }
    }

    const size_t out_base = size_t(slot_global) * size_t(p.I);
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        if (lane == 0u && (row0 + r) < p.I) {
            inter_out[out_base + row0 + r] = bfloat(q4_silu(gv) * uv);
        }
    }
}

Q4_KERNEL moe_down_combine_qmv_3b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ inter,
    const int* __restrict__ top_idx,
    const float* __restrict__ top_weights,
    const uchar* __restrict__ down_w,
    const bfloat* __restrict__ down_s,
    const bfloat* __restrict__ down_b,
    const bfloat* __restrict__ shared_out,
    const bfloat* __restrict__ shared_gate_logit,
    bfloat* __restrict__ out,
    const moe_detail::MoeParams p
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint row0 = gid.y * NR;
    const uint s = gid.z;
    if (row0 >= p.D || s >= p.S) {
        return;
    }

    const uint K = p.I;
    const uint g_shift = moe_detail::ctz(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = (size_t(K) * 3u) >> 3;
    const size_t expert_w_stride = size_t(p.D) * row_bytes;
    const size_t expert_sb_stride = size_t(p.D) * size_t(n_groups);

    size_t row_w_offs[NR];
    size_t row_sb_offs[NR];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const uint row = min(row0 + r, p.D - 1u);
        row_w_offs[r] = size_t(row) * row_bytes;
        row_sb_offs[r] = size_t(row) * size_t(n_groups);
    }

    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (K == 512u) {
        const uint k_idx = lane * 16u;
        const uint g_idx = k_idx >> g_shift;
        const size_t k_byte = size_t(lane) * 6u;
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            const uint slot_global = s * p.top_k + slot;
            const uint expert = static_cast<uint>(top_idx[slot_global]);
            const float wt = top_weights[slot_global];

            const bfloat* xs = inter + size_t(slot_global) * 512u + k_idx;
            float xv[16];
            float x_sum = 0.0f;
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                moe_detail::load_bf16x4(xs + i * 4u, xv + i * 4u);
                x_sum += (xv[i * 4u + 0u] + xv[i * 4u + 1u]) + (xv[i * 4u + 2u] + xv[i * 4u + 3u]);
            }

            const uchar* ew_base = down_w + size_t(expert) * expert_w_stride + k_byte;
            const bfloat* es_base = down_s + size_t(expert) * expert_sb_stride + g_idx;
            const bfloat* eb_base = down_b + size_t(expert) * expert_sb_stride + g_idx;
#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const float dot = moe_3b_detail::dot_16_u3_ushort3(
                    reinterpret_cast<const ushort*>(ew_base + row_w_offs[r]), xv);
                const float sc = float(es_base[row_sb_offs[r]]);
                const float bi = float(eb_base[row_sb_offs[r]]);
                acc[r] = fmaf(wt, fmaf(dot, sc, x_sum * bi), acc[r]);
            }
        }
    } else {
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            const uint slot_global = s * p.top_k + slot;
            const uint expert = static_cast<uint>(top_idx[slot_global]);
            const float wt = top_weights[slot_global];

            const bfloat* xs = inter + size_t(slot_global) * size_t(K);
            const size_t ew = size_t(expert) * expert_w_stride;
            const size_t esb = size_t(expert) * expert_sb_stride;

            for (uint k_base = 0u; k_base < K; k_base += 256u) {
                const uint k_idx = k_base + lane * 8u;
                if (k_idx < K) {
                    float xv[8];
                    moe_detail::load_bf16x8(xs + k_idx, xv);
                    const float x_sum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
                    const uint g_idx = k_idx >> g_shift;
                    const size_t k_byte = (size_t(k_idx) >> 3) * 3u;
#pragma unroll
                    for (uint r = 0u; r < NR; ++r) {
                        float wv[8];
                        moe_3b_detail::unpack_8_u3(down_w + ew + row_w_offs[r] + k_byte, wv);
                        const float d0 = fmaf(wv[0], xv[0], fmaf(wv[2], xv[2], fmaf(wv[4], xv[4], wv[6] * xv[6])));
                        const float d1 = fmaf(wv[1], xv[1], fmaf(wv[3], xv[3], fmaf(wv[5], xv[5], wv[7] * xv[7])));
                        const float sc = float(down_s[esb + row_sb_offs[r] + g_idx]);
                        const float bi = float(down_b[esb + row_sb_offs[r] + g_idx]);
                        acc[r] = fmaf(wt, fmaf(d0 + d1, sc, x_sum * bi), acc[r]);
                    }
                }
            }
        }
    }

    const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
    const size_t out_base = size_t(s) * size_t(p.D);
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float routed = simd_sum(acc[r]);
        if (lane == 0u && (row0 + r) < p.D) {
            const float sh = float(shared_out[out_base + row0 + r]);
            out[out_base + row0 + r] = bfloat(fmaf(sg, sh, routed));
        }
    }
}

#undef MOE_OPS_DEFINE_SHARED_FUSED
#undef MOE_OPS_SHARED_ARGS
#undef MOE_OPS_SHARED_PARAMS
