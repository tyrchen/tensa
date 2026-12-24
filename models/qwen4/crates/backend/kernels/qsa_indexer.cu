// CUDA port of crates/metal-runtime/shaders/qsa_indexer.metal (long-context QSA sparse indexer).
//   1. qsa_indexer_update_blocks_native: mean-pools every r raw indexer keys, RMSNorm + r-scaled
//      NeoX RoPE, appends into block_keys[max_blocks, head_dim]; keeps pending_k for the tail.
//   2. qsa_indexer_prep_q_native: normalized + RoPE'd + scaled indexer queries q_idx[S, H, hd].
//      qsa_indexer_score_blocks_native: score[s, b] = sum_h relu(dot(q_idx[s, h], block_keys[b])).
//   3. qsa_indexer_select_topk_native: 256-bin histogram top-K block selection, expanded into
//      tok_indices[S, (block_topk + 1) * r] (-1 for masked slots).
// Indexer kernels assume head_dim == 128 and rotary_dim == 64 (lane holds RoPE pair lane, lane+32),
// exactly like the Metal kernels.
#include "common.cuh"

namespace qsa_indexer_detail {

typedef unsigned long long usize;

// Byte-identical to the Rust #[repr(C)] IndexerParams (crates/backend/src/params.rs).
struct IndexerParams {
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

constexpr uint BLOCKS_PER_SG = 16;
constexpr uint TOPK_THREADS = 256;

struct F4 {
    float x, y, z, w;
};

__device__ __forceinline__ float pos_inf() { return __uint_as_float(0x7f800000u); }
__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }
__device__ __forceinline__ bool is_finite(float v) {
    return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
}

// Metal bfloat4 -> float4 load (8-byte aligned, as in the Metal kernel).
__device__ __forceinline__ F4 load_bf16x4(const bfloat* ptr) {
    const uint2 u = *reinterpret_cast<const uint2*>(ptr);
    return F4{__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
              __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u)};
}

__device__ __forceinline__ float dot4(F4 a, F4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// Histogram bin of a finite score: 0 = highest score.
__device__ __forceinline__ uint score_bin(float mx, float v, float inv_span) {
    return min(static_cast<uint>((mx - v) * inv_span), 255u);
}

// Writes the r token indices of block b into output slot "slot".
__device__ __forceinline__ void emit_block(int* out_row, uint slot, uint b, uint r) {
    for (uint j = 0; j < r; ++j) {
        out_row[slot * r + j] = static_cast<int>(b * r + j);
    }
}

// One warp; b_rel = gid.y selects the newly completed block, b_rel == 0 also refreshes pending_k.
__device__ __forceinline__ void update_blocks(const bfloat* __restrict__ proj_all,
                                              const bfloat* __restrict__ k_norm_w,
                                              bfloat* __restrict__ pending_k,
                                              bfloat* __restrict__ block_keys,
                                              const IndexerParams& p, uint lane, uint b_rel) {
    const uint prev_blocks = p.prev_offset / p.r;
    const uint new_blocks = p.n_blocks - prev_blocks;
    const uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    const uint elems = p.head_dim >> 5;  // 4 for head_dim = 128

    // Step A: emit block prev_blocks + b_rel.
    if (b_rel < new_blocks) {
        const uint block_idx = prev_blocks + b_rel;
        const uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float inv_r = 1.0f / float(p.r);

        for (uint j = 0; j < p.r; ++j) {
            const uint global_t = first_tok + j;
            const bfloat* src_ptr;
            if (global_t < p.prev_offset) {
                const uint pend_slot = global_t - prev_blocks * p.r;
                src_ptr = pending_k + usize(pend_slot) * usize(p.head_dim);
            } else {
                const uint local_s = global_t - p.prev_offset;
                src_ptr = proj_all + usize(local_s) * usize(p.in_stride) + k_col_off;
            }
            for (uint i = 0; i < elems && i < 4; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32]) * inv_r;
            }
        }

        float sq = 0.0f;
        for (uint i = 0; i < elems && i < 4; ++i) {
            sq = fmaf(pooled[i], pooled[i], sq);
        }
        const float inv_rms = rsqrtf(simd_sum(sq) / float(p.head_dim) + p.eps);

        bfloat* dst = block_keys + usize(block_idx) * usize(p.head_dim);
        const float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        const float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32]);
        const float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64]);
        const float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96]);

        const float pos = float(block_idx) * float(p.r);
        const float angle = pos * exp2f(float(lane) * p.log_theta_inv);
        float sv;
        float cv;
        sincosf(angle, &sv, &cv);
        dst[lane] = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32] = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64] = bfloat(n2);
        dst[lane + 96] = bfloat(n3);
    }

    // Step B: copy the trailing (new_offset % r) raw keys into pending_k.
    if (b_rel == 0) {
        const uint new_offset = p.prev_offset + p.S;
        const uint tail_start = p.n_blocks * p.r;
        const uint tail_len = new_offset - tail_start;
        for (uint j = 0; j < tail_len; ++j) {
            const uint global_t = tail_start + j;
            if (global_t >= p.prev_offset) {
                const uint local_s = global_t - p.prev_offset;
                const bfloat* src_ptr = proj_all + usize(local_s) * usize(p.in_stride) + k_col_off;
                bfloat* dst_p = pending_k + usize(j) * usize(p.head_dim);
                for (uint i = 0; i < elems; ++i) {
                    dst_p[lane + i * 32] = src_ptr[lane + i * 32];
                }
            }
        }
    }
}

// One warp per (head h, token s).
__device__ __forceinline__ void prep_q(const bfloat* __restrict__ proj_all,
                                       const bfloat* __restrict__ q_norm_w,
                                       bfloat* __restrict__ q_idx_out, const IndexerParams& p,
                                       uint lane, uint h, uint s) {
    const bfloat* qh =
        proj_all + usize(s) * usize(p.in_stride) + p.idx_off + usize(h) * usize(p.head_dim);
    const float x0 = qh[lane];
    const float x1 = qh[lane + 32];
    const float x2 = qh[lane + 64];
    const float x3 = qh[lane + 96];
    const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
    const float inv_rms = rsqrtf(simd_sum(sq) / float(p.head_dim) + p.eps);

    const float n0 = x0 * inv_rms * float(q_norm_w[lane]) * p.scale;
    const float n1 = x1 * inv_rms * float(q_norm_w[lane + 32]) * p.scale;
    const float n2 = x2 * inv_rms * float(q_norm_w[lane + 64]) * p.scale;
    const float n3 = x3 * inv_rms * float(q_norm_w[lane + 96]) * p.scale;

    const uint q_pos = p.prev_offset + s;
    const float angle = float(q_pos) * exp2f(float(lane) * p.log_theta_inv);
    float sv;
    float cv;
    sincosf(angle, &sv, &cv);

    bfloat* dst = q_idx_out + (usize(s) * usize(p.n_heads) + usize(h)) * usize(p.head_dim);
    dst[lane] = bfloat(n0 * cv - n1 * sv);
    dst[lane + 32] = bfloat(n0 * sv + n1 * cv);
    dst[lane + 64] = bfloat(n2);
    dst[lane + 96] = bfloat(n3);
}

// One warp sweeps BLOCKS_PER_SG consecutive blocks for token s with q_idx held in registers.
__device__ __forceinline__ void score_blocks(const bfloat* __restrict__ q_idx,
                                             const bfloat* __restrict__ block_keys,
                                             float* __restrict__ block_scores,
                                             const IndexerParams& p, uint lane, uint gy, uint s) {
    const uint b_start = gy * BLOCKS_PER_SG;
    if (b_start >= p.n_blocks || s >= p.S) {
        return;
    }
    const uint b_end = min(b_start + BLOCKS_PER_SG, p.n_blocks);

    const uint q_pos = p.prev_offset + s;
    const uint n_complete = (q_pos + 1) / p.r;
    float* score_row = block_scores + usize(s) * usize(p.n_blocks);

    if (b_start >= n_complete) {
        if (lane == 0) {
            for (uint b = b_start; b < b_end; ++b) {
                score_row[b] = neg_inf();
            }
        }
        return;
    }

    const bfloat* q_base = q_idx + usize(s) * usize(p.n_heads) * usize(p.head_dim);
    const F4 q0 = load_bf16x4(q_base + lane * 4u);
    const F4 q1 = load_bf16x4(q_base + usize(p.head_dim) + lane * 4u);
    const F4 q2 = load_bf16x4(q_base + usize(2 * p.head_dim) + lane * 4u);
    const F4 q3 = load_bf16x4(q_base + usize(3 * p.head_dim) + lane * 4u);

    const uint valid_end = min(b_end, n_complete);
    for (uint b = b_start; b < valid_end; ++b) {
        const F4 kv = load_bf16x4(block_keys + usize(b) * usize(p.head_dim) + lane * 4u);
        const float d0 = simd_sum(dot4(q0, kv));
        const float d1 = simd_sum(dot4(q1, kv));
        const float d2 = simd_sum(dot4(q2, kv));
        const float d3 = simd_sum(dot4(q3, kv));
        if (lane == 0) {
            score_row[b] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
        }
    }
    if (lane == 0) {
        for (uint b = valid_end; b < b_end; ++b) {
            score_row[b] = neg_inf();
        }
    }
}

// Block-wide (256 threads) min/max of the finite scores; result broadcast to every thread.
__device__ __forceinline__ void block_min_max(float lmin, float lmax, uint lane, uint sg_id,
                                              float& mn, float& mx) {
    __shared__ float sg_min[TOPK_THREADS / 32];
    __shared__ float sg_max[TOPK_THREADS / 32];
    const float smin = simd_min(lmin);
    const float smax = simd_max(lmax);
    if (lane == 0) {
        sg_min[sg_id] = smin;
        sg_max[sg_id] = smax;
    }
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float gmin = simd_min((lane < 8) ? sg_min[lane] : pos_inf());
        const float gmax = simd_max((lane < 8) ? sg_max[lane] : neg_inf());
        if (lane == 0) {
            sg_min[0] = gmin;
            sg_max[0] = gmax;
        }
    }
    threadgroup_barrier_all();
    mn = sg_min[0];
    mx = sg_max[0];
}

// One 256-thread block per token s.
__device__ __forceinline__ void select_topk(const float* __restrict__ block_scores,
                                            int* __restrict__ tok_indices, const IndexerParams& p,
                                            uint s) {
    __shared__ uint hist[256];
    __shared__ uint cut_bin;
    __shared__ uint write_pos;

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    if (s >= p.S) {
        return;  // uniform across the block
    }

    const uint q_pos = p.prev_offset + s;
    const uint n_complete = (q_pos + 1) / p.r;
    const uint sel_blocks = min(p.block_topk, n_complete);
    const uint out_stride = (p.block_topk + 1) * p.r;
    int* out_row = tok_indices + usize(s) * usize(out_stride);
    const float* sc_row = block_scores + usize(s) * usize(p.n_blocks);

    // Tail block [n_complete * r, (n_complete + 1) * r), masked past q_pos.
    if (tid < p.r) {
        const uint tok = n_complete * p.r + tid;
        out_row[p.block_topk * p.r + tid] = (tok <= q_pos) ? static_cast<int>(tok) : -1;
    }

    if (n_complete <= p.block_topk) {
        for (uint b = tid; b < p.block_topk; b += TOPK_THREADS) {
            for (uint j = 0; j < p.r; ++j) {
                out_row[b * p.r + j] = (b < n_complete) ? static_cast<int>(b * p.r + j) : -1;
            }
        }
        return;  // uniform across the block
    }

    float lmin = pos_inf();
    float lmax = neg_inf();
    for (uint b = tid; b < n_complete; b += TOPK_THREADS) {
        const float v = sc_row[b];
        if (is_finite(v)) {
            lmin = fminf(lmin, v);
            lmax = fmaxf(lmax, v);
        }
    }
    float mn;
    float mx;
    block_min_max(lmin, lmax, lane, sg_id, mn, mx);
    const float span = fmaxf(mx - mn, 1e-6f);
    const float inv_span = 255.0f / span;

    hist[tid] = 0u;
    threadgroup_barrier_all();

    for (uint b = tid; b < n_complete; b += TOPK_THREADS) {
        const float v = sc_row[b];
        if (is_finite(v)) {
            atomicAdd(&hist[score_bin(mx, v, inv_span)], 1u);
        }
    }
    threadgroup_barrier_all();

    if (tid == 0) {
        uint cum = 0u;
        uint cb = 255u;
        for (uint bin = 0; bin < 256; ++bin) {
            cum += hist[bin];
            if (cum >= sel_blocks) {
                cb = bin;
                break;
            }
        }
        cut_bin = cb;
        write_pos = 0u;
    }
    threadgroup_barrier_all();
    const uint cb = cut_bin;

    // Pass A: blocks strictly above the cut bin.
    for (uint b = tid; b < n_complete; b += TOPK_THREADS) {
        const float v = sc_row[b];
        if (is_finite(v) && score_bin(mx, v, inv_span) < cb) {
            const uint slot = atomicAdd(&write_pos, 1u);
            if (slot < p.block_topk) {
                emit_block(out_row, slot, b, p.r);
            }
        }
    }
    threadgroup_barrier_all();

    // Pass B: fill the remaining slots from the boundary bin.
    for (uint b = tid; b < n_complete; b += TOPK_THREADS) {
        const float v = sc_row[b];
        if (is_finite(v) && score_bin(mx, v, inv_span) == cb) {
            const uint slot = atomicAdd(&write_pos, 1u);
            if (slot < p.block_topk) {
                emit_block(out_row, slot, b, p.r);
            }
        }
    }
}

}  // namespace qsa_indexer_detail

// Grid: (32, max(new_blocks, 1), 1) threads, block (32, 1, 1).
Q4_KERNEL qsa_indexer_update_blocks_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                           const bfloat* __restrict__ k_norm_w,
                                           bfloat* __restrict__ pending_k,
                                           bfloat* __restrict__ block_keys,
                                           const qsa_indexer_detail::IndexerParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;  // warp-uniform: the block is exactly one warp wide
    }
    qsa_indexer_detail::update_blocks(proj_all, k_norm_w, pending_k, block_keys, p,
                                      thread_index_in_simdgroup(), thread_position_in_grid().y);
}

// Grid: (32, n_heads, S) threads, block (32, n_heads, 1): one warp per (head, token).
Q4_KERNEL qsa_indexer_prep_q_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                    const bfloat* __restrict__ q_norm_w,
                                    bfloat* __restrict__ q_idx_out,
                                    const qsa_indexer_detail::IndexerParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;  // warp-uniform: blockDim.x == 32
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.y >= p.n_heads || gid.z >= p.S) {
        return;
    }
    qsa_indexer_detail::prep_q(proj_all, q_norm_w, q_idx_out, p, thread_index_in_simdgroup(), gid.y,
                               gid.z);
}

// Grid: (32, round_up(ceil(n_blocks / 16), 4), S) threads, block (32, 4, 1).
Q4_KERNEL qsa_indexer_score_blocks_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_idx,
                                          const bfloat* __restrict__ block_keys,
                                          float* __restrict__ block_scores,
                                          const qsa_indexer_detail::IndexerParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;  // warp-uniform: blockDim.x == 32
    }
    const uint3 gid = thread_position_in_grid();
    qsa_indexer_detail::score_blocks(q_idx, block_keys, block_scores, p,
                                     thread_index_in_simdgroup(), gid.y, gid.z);
}

// Grid (threadgroups): (S, 1, 1), block (256, 1, 1).
Q4_KERNEL qsa_indexer_select_topk_native(Q4_GRID_PARAM, const float* __restrict__ block_scores,
                                         int* __restrict__ tok_indices,
                                         const qsa_indexer_detail::IndexerParams p) {
    (void)q4_threads_per_grid;
    qsa_indexer_detail::select_topk(block_scores, tok_indices, p, threadgroup_position_in_grid().x);
}

namespace qsa_indexer_detail {

// Byte-identical to Rust `#[repr(C)] QsaSlotDesc` (48 bytes, 8-byte aligned).
struct QsaSlotDesc {
    unsigned long long k_cache;
    unsigned long long v_cache;
    unsigned long long pending_k;
    unsigned long long block_keys;
    uint offset;
    uint max_ctx;
    uint n_blocks;
    uint _pad;
};

}  // namespace qsa_indexer_detail

// 4. Batched pointer-table indexer block-key update for B single-token decode slots in ONE launch.
//    dispatch_threads grid (32, B, 1), threadgroup (32, 1, 1).
Q4_KERNEL qsa_indexer_update_blocks_batched_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                                   const bfloat* __restrict__ k_norm_w,
                                                   const qsa_indexer_detail::QsaSlotDesc* __restrict__ slots,
                                                   const qsa_indexer_detail::IndexerParams p) {
    using namespace qsa_indexer_detail;
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;  // warp-uniform
    }
    const uint b = thread_position_in_grid().y;
    if (b >= p.S) {
        return;
    }
    const QsaSlotDesc desc = slots[b];
    IndexerParams lp = p;
    lp.S = 1u;
    lp.prev_offset = desc.offset;
    lp.n_blocks = desc.n_blocks;
    update_blocks(
        proj_all + usize(b) * usize(p.in_stride),
        k_norm_w,
        reinterpret_cast<bfloat*>(desc.pending_k),
        reinterpret_cast<bfloat*>(desc.block_keys),
        lp,
        thread_index_in_simdgroup(),
        0u
    );
}

// 5a. INT8 split block-key update (`clade:DES-458`, Phase 2).
Q4_KERNEL qsa_indexer_update_blocks_q8_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                              const bfloat* __restrict__ k_norm_w,
                                              bfloat* __restrict__ pending_k,
                                              int8_t* __restrict__ block_keys_i8,
                                              bfloat* __restrict__ block_scales,
                                              const qsa_indexer_detail::IndexerParams p) {
    using namespace qsa_indexer_detail;
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint lane = thread_index_in_simdgroup();
    const uint b_rel = thread_position_in_grid().y;
    const uint prev_blocks = p.prev_offset / p.r;
    const uint new_blocks = p.n_blocks - prev_blocks;
    const uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    const uint elems = p.head_dim >> 5;

    if (b_rel < new_blocks) {
        const uint block_idx = prev_blocks + b_rel;
        const uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float inv_r = 1.0f / float(p.r);

        for (uint j = 0u; j < p.r; ++j) {
            const uint global_t = first_tok + j;
            const bfloat* src_ptr;
            if (global_t < p.prev_offset) {
                const uint pend_slot = global_t - prev_blocks * p.r;
                src_ptr = pending_k + usize(pend_slot) * usize(p.head_dim);
            } else {
                const uint local_s = global_t - p.prev_offset;
                src_ptr = proj_all + usize(local_s) * usize(p.in_stride) + k_col_off;
            }
            for (uint i = 0u; i < elems && i < 4u; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32u]) * inv_r;
            }
        }

        float sq = 0.0f;
        for (uint i = 0u; i < elems && i < 4u; ++i) {
            sq = fmaf(pooled[i], pooled[i], sq);
        }
        const float inv_rms = rsqrtf(simd_sum(sq) / float(p.head_dim) + p.eps);

        const float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        const float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32u]);
        const float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64u]);
        const float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96u]);

        const float pos = float(block_idx) * float(p.r);
        const float angle = pos * exp2f(float(lane) * p.log_theta_inv);
        float sv;
        float cv;
        sincosf(angle, &sv, &cv);
        const float y0 = n0 * cv - n1 * sv;
        const float y1 = n0 * sv + n1 * cv;
        const float y2 = n2;
        const float y3 = n3;

        const float lmax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        const float amax = simd_max(lmax);
        const float scale = amax * (1.0f / 127.0f);
        const float inv_scale = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

        auto q_i8 = [&](float v) -> int8_t {
            const float r = rintf(v * inv_scale);
            return static_cast<int8_t>(fminf(fmaxf(r, -127.0f), 127.0f));
        };

        int8_t* dst_i8 = block_keys_i8 + usize(block_idx) * usize(p.head_dim);
        dst_i8[lane] = q_i8(y0);
        dst_i8[lane + 32u] = q_i8(y1);
        dst_i8[lane + 64u] = q_i8(y2);
        dst_i8[lane + 96u] = q_i8(y3);
        if (lane == 0u) {
            block_scales[block_idx] = bfloat(scale);
        }
    }

    if (b_rel == 0u) {
        const uint new_offset = p.prev_offset + p.S;
        const uint tail_start = p.n_blocks * p.r;
        const uint tail_len = new_offset - tail_start;
        for (uint j = 0u; j < tail_len; ++j) {
            const uint global_t = tail_start + j;
            if (global_t >= p.prev_offset) {
                const uint local_s = global_t - p.prev_offset;
                const bfloat* src_ptr = proj_all + usize(local_s) * usize(p.in_stride) + k_col_off;
                bfloat* dst_p = pending_k + usize(j) * usize(p.head_dim);
                for (uint i = 0u; i < elems; ++i) {
                    dst_p[lane + i * 32u] = src_ptr[lane + i * 32u];
                }
            }
        }
    }
}

// 5b. INT8 split block-key scoring (`score[s, b] = scale[b] * sum_h relu(dot(q_idx[s, h], k_i8[b]))`).
Q4_KERNEL qsa_indexer_score_blocks_q8_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_idx,
                                             const int8_t* __restrict__ block_keys_i8,
                                             const bfloat* __restrict__ block_scales,
                                             float* __restrict__ block_scores,
                                             const qsa_indexer_detail::IndexerParams p) {
    using namespace qsa_indexer_detail;
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint b_start = gid.y * BLOCKS_PER_SG;
    const uint s = gid.z;
    if (b_start >= p.n_blocks || s >= p.S) {
        return;
    }
    const uint b_end = min(b_start + BLOCKS_PER_SG, p.n_blocks);

    const uint q_pos = p.prev_offset + s;
    const uint n_complete = (q_pos + 1u) / p.r;
    float* score_row = block_scores + usize(s) * usize(p.n_blocks);

    if (b_start >= n_complete) {
        if (lane == 0u) {
            for (uint b = b_start; b < b_end; ++b) {
                score_row[b] = neg_inf();
            }
        }
        return;
    }

    const bfloat* q_base = q_idx + usize(s) * usize(p.n_heads) * usize(p.head_dim);
    const F4 q0 = load_bf16x4(q_base + lane * 4u);
    const F4 q1 = load_bf16x4(q_base + usize(p.head_dim) + lane * 4u);
    const F4 q2 = load_bf16x4(q_base + usize(2u * p.head_dim) + lane * 4u);
    const F4 q3 = load_bf16x4(q_base + usize(3u * p.head_dim) + lane * 4u);

    const uint valid_end = min(b_end, n_complete);
    for (uint b = b_start; b < valid_end; ++b) {
        const int8_t* kp = block_keys_i8 + usize(b) * usize(p.head_dim) + lane * 4u;
        const F4 kv{float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3])};
        const float d0 = simd_sum(dot4(q0, kv));
        const float d1 = simd_sum(dot4(q1, kv));
        const float d2 = simd_sum(dot4(q2, kv));
        const float d3 = simd_sum(dot4(q3, kv));
        if (lane == 0u) {
            const float sc = float(block_scales[b]);
            score_row[b] = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * sc;
        }
    }
    if (lane == 0u) {
        for (uint b = valid_end; b < b_end; ++b) {
            score_row[b] = neg_inf();
        }
    }
}

namespace qsa_indexer_detail {
struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};
struct QsaChunkTopkParams {
    uint S;
    uint n_blocks;
    uint prev_offset;
    uint r;
    uint block_topk;
    uint chunk_blocks;
    uint n_chunks;
    uint pad0;
};
__device__ __forceinline__ uint f32_to_ord(float v) {
    if (!isfinite(v)) return 0u;
    const uint u = __float_as_uint(v);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}
}  // namespace qsa_indexer_detail

Q4_KERNEL qsa_indexer_update_blocks_rows_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ saved_idx_k,
    const bfloat* __restrict__ k_norm_w,
    bfloat* __restrict__ pending_k,
    bfloat* __restrict__ block_keys,
    const qsa_indexer_detail::IndexerParams p,
    const qsa_indexer_detail::SpecTreeMetaW8 tree
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint lane = thread_index_in_simdgroup();
    const uint b_rel = thread_position_in_grid().y;
    const uint prev_blocks = p.prev_offset / p.r;
    const uint new_blocks = p.n_blocks - prev_blocks;
    const uint elems = p.head_dim >> 5;

    if (b_rel < new_blocks) {
        const uint block_idx = prev_blocks + b_rel;
        const uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float inv_r = 1.0f / float(p.r);
        for (uint j = 0u; j < p.r; ++j) {
            const uint global_t = first_tok + j;
            const bfloat* src_ptr;
            if (global_t < p.prev_offset) {
                const uint pend_slot = global_t - prev_blocks * p.r;
                src_ptr = pending_k + size_t(pend_slot) * size_t(p.head_dim);
            } else {
                const uint acc_step = global_t - p.prev_offset;
                const uint local_s = tree.accepted_rows[acc_step];
                src_ptr = saved_idx_k + size_t(local_s) * size_t(p.head_dim);
            }
            for (uint i = 0u; i < elems; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32u]) * inv_r;
            }
        }
        float sq = 0.0f;
        for (uint i = 0u; i < elems; ++i) sq = fmaf(pooled[i], pooled[i], sq);
        const float inv_rms = rsqrtf(simd_sum(sq) / float(p.head_dim) + p.eps);
        bfloat* dst = block_keys + size_t(block_idx) * size_t(p.head_dim);
        const float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        const float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32u]);
        const float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64u]);
        const float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96u]);
        const float angle = float(block_idx) * float(p.r) * exp2f(float(lane) * p.log_theta_inv);
        float sv, cv;
        sincosf(angle, &sv, &cv);
        dst[lane] = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32u] = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64u] = bfloat(n2);
        dst[lane + 96u] = bfloat(n3);
    }

    if (b_rel == 0u) {
        const uint new_offset = p.prev_offset + tree.accepted_len;
        const uint tail_start = p.n_blocks * p.r;
        const uint tail_len = new_offset - tail_start;
        for (uint j = 0u; j < tail_len; ++j) {
            const uint global_t = tail_start + j;
            if (global_t >= p.prev_offset) {
                const uint acc_step = global_t - p.prev_offset;
                const uint local_s = tree.accepted_rows[acc_step];
                const bfloat* src_ptr = saved_idx_k + size_t(local_s) * size_t(p.head_dim);
                bfloat* dst_p = pending_k + size_t(j) * size_t(p.head_dim);
                for (uint i = 0u; i < elems; ++i) dst_p[lane + i * 32u] = src_ptr[lane + i * 32u];
            }
        }
    }
}

Q4_KERNEL qsa_indexer_topk_chunk_stage1_native(
    Q4_GRID_PARAM,
    const float* __restrict__ block_scores,
    float* __restrict__ chunk_scores,
    int* __restrict__ chunk_ids,
    const qsa_indexer_detail::QsaChunkTopkParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint ch = tgid.x;
    const uint s = tgid.y;
    if (ch >= p.n_chunks || s >= p.S) return;

    const uint q_pos = p.prev_offset + s;
    const uint n_complete = (q_pos + 1u) / p.r;
    const uint b_start = ch * p.chunk_blocks;
    const uint b_end = min(b_start + p.chunk_blocks, n_complete);
    const uint k_out = p.block_topk;
    const size_t dst_base = (size_t(s) * size_t(p.n_chunks) + size_t(ch)) * size_t(k_out);
    float* dst_sc = chunk_scores + dst_base;
    int* dst_id = chunk_ids + dst_base;
    const float* sc_row = block_scores + size_t(s) * size_t(p.n_blocks);

    if (b_start >= b_end) {
        for (uint i = tid; i < k_out; i += 256u) {
            dst_sc[i] = -INFINITY;
            dst_id[i] = -1;
        }
        return;
    }
    const uint len = b_end - b_start;
    if (len <= k_out) {
        for (uint i = tid; i < k_out; i += 256u) {
            if (i < len) {
                const uint b = b_start + i;
                dst_sc[i] = sc_row[b];
                dst_id[i] = int(b);
            } else {
                dst_sc[i] = -INFINITY;
                dst_id[i] = -1;
            }
        }
        return;
    }

    __shared__ uint hist[256];
    __shared__ uint tg_prefix;
    __shared__ uint tg_mask;
    __shared__ uint tg_rem;
    __shared__ uint write_pos;
    if (tid == 0u) {
        tg_prefix = 0u;
        tg_mask = 0u;
        tg_rem = k_out;
        write_pos = 0u;
    }
    threadgroup_barrier_all();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        threadgroup_barrier_all();
        const uint pfx = tg_prefix;
        const uint msk = tg_mask;
        for (uint b = b_start + tid; b < b_end; b += 256u) {
            const uint key = qsa_indexer_detail::f32_to_ord(sc_row[b]);
            if ((key & msk) == pfx) {
                atomicAdd(&hist[(key >> uint(shift)) & 0xFFu], 1u);
            }
        }
        threadgroup_barrier_all();
        if (tid == 0u) {
            uint cum = 0u;
            const uint rem = tg_rem;
            uint chosen = 0u;
            for (int bkt = 255; bkt >= 0; --bkt) {
                const uint c = hist[bkt];
                if (cum + c >= rem) {
                    chosen = uint(bkt);
                    tg_rem = rem - cum;
                    break;
                }
                cum += c;
            }
            tg_prefix = pfx | (chosen << uint(shift));
            tg_mask = msk | (0xFFu << uint(shift));
        }
        threadgroup_barrier_all();
    }

    const uint thresh = tg_prefix;
    for (uint b = b_start + tid; b < b_end; b += 256u) {
        const float v = sc_row[b];
        if (qsa_indexer_detail::f32_to_ord(v) > thresh) {
            const uint slot = atomicAdd(&write_pos, 1u);
            if (slot < k_out) {
                dst_sc[slot] = v;
                dst_id[slot] = int(b);
            }
        }
    }
    threadgroup_barrier_all();
    for (uint b = b_start + tid; b < b_end; b += 256u) {
        const float v = sc_row[b];
        if (qsa_indexer_detail::f32_to_ord(v) == thresh) {
            const uint slot = atomicAdd(&write_pos, 1u);
            if (slot < k_out) {
                dst_sc[slot] = v;
                dst_id[slot] = int(b);
            }
        }
    }
}

Q4_KERNEL qsa_indexer_topk_chunk_stage2_native(
    Q4_GRID_PARAM,
    const float* __restrict__ chunk_scores,
    const int* __restrict__ chunk_ids,
    int* __restrict__ tok_indices,
    const qsa_indexer_detail::QsaChunkTopkParams p
) {
    (void)q4_threads_per_grid;
    const uint s = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    if (s >= p.S) return;

    const uint q_pos = p.prev_offset + s;
    const uint n_complete = (q_pos + 1u) / p.r;
    const uint k_out = p.block_topk;
    const uint out_stride = (k_out + 1u) * p.r;
    int* out_row = tok_indices + size_t(s) * size_t(out_stride);
    if (tid < p.r) {
        const uint tok = n_complete * p.r + tid;
        out_row[k_out * p.r + tid] = (tok <= q_pos) ? int(tok) : -1;
    }
    const uint total_cands = p.n_chunks * k_out;
    const size_t src_base = size_t(s) * size_t(total_cands);
    const float* c_sc = chunk_scores + src_base;
    const int* c_id = chunk_ids + src_base;

    if (n_complete <= k_out) {
        for (uint b = tid; b < k_out; b += 256u) {
            for (uint j = 0u; j < p.r; ++j) {
                out_row[b * p.r + j] = (b < n_complete) ? int(b * p.r + j) : -1;
            }
        }
        return;
    }

    __shared__ uint hist[256];
    __shared__ uint tg_prefix;
    __shared__ uint tg_mask;
    __shared__ uint tg_rem;
    __shared__ uint write_pos;
    if (tid == 0u) {
        tg_prefix = 0u;
        tg_mask = 0u;
        tg_rem = k_out;
        write_pos = 0u;
    }
    threadgroup_barrier_all();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        threadgroup_barrier_all();
        const uint pfx = tg_prefix;
        const uint msk = tg_mask;
        for (uint i = tid; i < total_cands; i += 256u) {
            if (c_id[i] >= 0) {
                const uint key = qsa_indexer_detail::f32_to_ord(c_sc[i]);
                if ((key & msk) == pfx) {
                    atomicAdd(&hist[(key >> uint(shift)) & 0xFFu], 1u);
                }
            }
        }
        threadgroup_barrier_all();
        if (tid == 0u) {
            uint cum = 0u;
            const uint rem = tg_rem;
            uint chosen = 0u;
            for (int bkt = 255; bkt >= 0; --bkt) {
                const uint c = hist[bkt];
                if (cum + c >= rem) {
                    chosen = uint(bkt);
                    tg_rem = rem - cum;
                    break;
                }
                cum += c;
            }
            tg_prefix = pfx | (chosen << uint(shift));
            tg_mask = msk | (0xFFu << uint(shift));
        }
        threadgroup_barrier_all();
    }

    const uint thresh = tg_prefix;
    for (uint i = tid; i < total_cands; i += 256u) {
        const int bid = c_id[i];
        if (bid >= 0 && qsa_indexer_detail::f32_to_ord(c_sc[i]) > thresh) {
            const uint slot = atomicAdd(&write_pos, 1u);
            if (slot < k_out) {
                for (uint j = 0u; j < p.r; ++j) {
                    out_row[slot * p.r + j] = int(uint(bid) * p.r + j);
                }
            }
        }
    }
    threadgroup_barrier_all();
    for (uint i = tid; i < total_cands; i += 256u) {
        const int bid = c_id[i];
        if (bid >= 0 && qsa_indexer_detail::f32_to_ord(c_sc[i]) == thresh) {
            const uint slot = atomicAdd(&write_pos, 1u);
            if (slot < k_out) {
                for (uint j = 0u; j < p.r; ++j) {
                    out_row[slot * p.r + j] = int(uint(bid) * p.r + j);
                }
            }
        }
    }
}
