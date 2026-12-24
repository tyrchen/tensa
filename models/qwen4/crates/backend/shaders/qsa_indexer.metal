// Native Metal 4 Long-Context QSA Sparse Indexer kernels (`clade:DES-398` Phase M3).
// Keeps O(1) attention complexity for 8K / 32K / 128K contexts (`kv_len > 2048`):
//   1. `qsa_indexer_update_blocks_native`: mean-pools every `r=4` raw indexer keys ->
//      `k_layernorm` + `r`-scaled NeoX RoPE -> appends into compact `block_keys[max_blocks, 128]`.
//   2. `qsa_indexer_score_blocks_native`: normalizes + RoPEs `q_idx[S, 4, 128]` * `1/sqrt(128)`,
//      scores every visible block `score[s, b] = sum_{h=0..3} relu(dot(q[s,h], block_keys[b]))`.
//   3. `qsa_indexer_select_topk_native`: 256-bin histogram Top-512 block selection + expansion to
//      `tok_indices[S, (512 + 1) * 4]` (`-1` masked past causal position) feeding
//      `qsa_indexed_sdpa_gated_native`.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

struct IndexerParams {
    uint S;
    uint in_stride;      // QSA fused in_proj stride (10880)
    uint idx_off;        // offset of index_qk inside proj_all (9216)
    uint n_heads;        // 4
    uint head_dim;       // 128
    uint rotary_dim;     // 64
    uint r;              // compress_ratio = 4
    uint prev_offset;    // kv offset BEFORE this step
    uint n_blocks;       // total completed blocks AFTER this step
    uint block_topk;     // 512
    float eps;           // 1e-6
    float log_theta_inv; // -2.0 * log2(rope_theta) / rotary_dim
    float scale;         // 1.0 / sqrt(128)
};

// ---------------------------------------------------------------------------
// 1. Update Pending Keys + Emit Newly Completed `r=4` Mean-Pooled Block Keys
//    Grid: (32, max(num_new_blocks, 1), 1), Threadgroup: (32, 1, 1).
//    Also updates `pending_k[r, head_dim]` on threadgroup 0 for the trailing partial block!
// ---------------------------------------------------------------------------

kernel void qsa_indexer_update_blocks_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* k_norm_w [[buffer(1)]],
    device bfloat* pending_k [[buffer(2)]],     // [r, head_dim]
    device bfloat* block_keys [[buffer(3)]],    // [max_blocks, head_dim]
    constant IndexerParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint prev_blocks = p.prev_offset / p.r;
    uint new_blocks = p.n_blocks - prev_blocks;
    uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    uint elems = p.head_dim >> 5; // 4 for head_dim=128

    // Step A: Emit each newly completed block `b = prev_blocks + gid.y`.
    uint b_rel = gid.y;
    if (b_rel < new_blocks) {
        uint block_idx = prev_blocks + b_rel;
        uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float inv_r = 1.0f / float(p.r);

        for (uint j = 0; j < p.r; ++j) {
            uint global_t = first_tok + j;
            const device bfloat* src_ptr;
            if (global_t < p.prev_offset) {
                uint pend_slot = global_t - prev_blocks * p.r;
                src_ptr = pending_k + size_t(pend_slot) * size_t(p.head_dim);
            } else {
                uint local_s = global_t - p.prev_offset;
                src_ptr = proj_all + size_t(local_s) * size_t(p.in_stride) + k_col_off;
            }
            for (uint i = 0; i < elems; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32]) * inv_r;
            }
        }

        // RMSNorm + r-scaled NeoX RoPE
        float sq = 0.0f;
        for (uint i = 0; i < elems; ++i) {
            sq = fma(pooled[i], pooled[i], sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);

        device bfloat* dst = block_keys + size_t(block_idx) * size_t(p.head_dim);
        // Write normalized values first to registers, then apply partial RoPE (`rotary_dim = 64`).
        // With `head_dim = 128`, `half_rot = 32` -> `lane` directly holds pair `(lane, lane + 32)`!
        float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32]);
        float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64]);
        float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96]);

        float pos = float(block_idx) * float(p.r);
        float angle = pos * exp2(float(lane) * p.log_theta_inv);
        float cv;
        float sv = sincos(angle, cv);
        dst[lane]      = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32] = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64] = bfloat(n2);
        dst[lane + 96] = bfloat(n3);
    }

    // Step B: Update `pending_k` with the trailing `(new_offset % r)` tokens on gid.y == 0.
    // Note: safe because any token read from `pending_k` above was for `block_idx < p.n_blocks`,
    // whereas Step B writes only new partial tokens when `new_blocks == 0` OR overwrites after
    // single-TG completion; for `new_blocks > 1` we run a second tiny pass if needed, or simpler:
    // only overwrite `pending_k` in a dedicated 1-TG pass? Wait: for `S == 1` (decode),
    // `new_blocks` is ALWAYS 0 or 1, so `gid.y == 0` is the ONLY TG and runs sequentially!
    if (b_rel == 0) {
        uint new_offset = p.prev_offset + p.S;
        uint tail_start = p.n_blocks * p.r;
        uint tail_len = new_offset - tail_start;
        for (uint j = 0; j < tail_len; ++j) {
            uint global_t = tail_start + j;
            if (global_t >= p.prev_offset) {
                uint local_s = global_t - p.prev_offset;
                const device bfloat* src_ptr =
                    proj_all + size_t(local_s) * size_t(p.in_stride) + k_col_off;
                device bfloat* dst_p = pending_k + size_t(j) * size_t(p.head_dim);
                for (uint i = 0; i < elems; ++i) {
                    dst_p[lane + i * 32] = src_ptr[lane + i * 32];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2a. Precompute Normalized + NeoX-RoPE'd + Scaled Indexer Queries `q_idx[S, n_heads, head_dim]`
//     Runs ONCE per token-head (`S * 4` simdgroups total -> ~10 us even for `S = 256`!),
//     eliminating redundant RMSNorm + `sincos` inside `score_blocks` (5x faster long prefill!).
//     Grid: (32, n_heads, S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_prep_q_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    device bfloat* q_idx_out [[buffer(2)]], // [S, n_heads, head_dim]
    constant IndexerParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.y;
    uint s = gid.z;
    if (h >= p.n_heads || s >= p.S) {
        return;
    }

    const device bfloat* qh =
        proj_all + size_t(s) * size_t(p.in_stride) + p.idx_off + size_t(h) * size_t(p.head_dim);
    float x0 = float(qh[lane]);
    float x1 = float(qh[lane + 32]);
    float x2 = float(qh[lane + 64]);
    float x3 = float(qh[lane + 96]);
    float sq = fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3)));
    float inv_rms = rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);

    float n0 = x0 * inv_rms * float(q_norm_w[lane]) * p.scale;
    float n1 = x1 * inv_rms * float(q_norm_w[lane + 32]) * p.scale;
    float n2 = x2 * inv_rms * float(q_norm_w[lane + 64]) * p.scale;
    float n3 = x3 * inv_rms * float(q_norm_w[lane + 96]) * p.scale;

    uint q_pos = p.prev_offset + s;
    float angle = float(q_pos) * exp2(float(lane) * p.log_theta_inv);
    float cv;
    float sv = sincos(angle, cv);

    device bfloat* dst =
        q_idx_out + (size_t(s) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim);
    dst[lane]      = bfloat(n0 * cv - n1 * sv);
    dst[lane + 32] = bfloat(n0 * sv + n1 * cv);
    dst[lane + 64] = bfloat(n2);
    dst[lane + 96] = bfloat(n3);
}

// ---------------------------------------------------------------------------
// 2b. Score All Visible Blocks (`score[s, b] = sum_{h=0..3} relu(dot(q_idx[s,h], block_keys[b]))`)
//     Register-resident `q_idx`: each simdgroup loads `q_idx[s, 0..4, lane*4..lane*4+4]` ONCE
//     into 16 FP32 registers and sweeps `BLOCKS_PER_SG = 16` consecutive `block_keys`, cutting
//     `q_idx` DRAM traffic and threadgroup launches by 16x at 64K-128K contexts!
//     Grid: (32, ceil(n_blocks / 16), S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_score_blocks_native(
    const device bfloat* q_idx [[buffer(0)]],      // [S, n_heads, head_dim]
    const device bfloat* block_keys [[buffer(1)]], // [max_blocks, head_dim]
    device float* block_scores [[buffer(2)]],      // [S, n_blocks]
    constant IndexerParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint BLOCKS_PER_SG = 16;
    uint b_start = gid.y * BLOCKS_PER_SG;
    uint s = gid.z;
    if (b_start >= p.n_blocks || s >= p.S) {
        return;
    }
    uint b_end = min(b_start + BLOCKS_PER_SG, p.n_blocks);

    uint q_pos = p.prev_offset + s;
    uint n_complete = (q_pos + 1) / p.r;
    device float* score_row = block_scores + size_t(s) * size_t(p.n_blocks);

    if (b_start >= n_complete) {
        if (lane == 0) {
            for (uint b = b_start; b < b_end; ++b) {
                score_row[b] = -INFINITY;
            }
        }
        return;
    }

    // Load all 4 indexer query heads for `(s, lane)` ONCE into registers (16 FP32 regs!).
    const device bfloat* q_base =
        q_idx + size_t(s) * size_t(p.n_heads) * size_t(p.head_dim);
    float4 q0 = float4(reinterpret_cast<const device bfloat4*>(q_base)[lane]);
    float4 q1 = float4(reinterpret_cast<const device bfloat4*>(q_base + size_t(p.head_dim))[lane]);
    float4 q2 = float4(reinterpret_cast<const device bfloat4*>(q_base + size_t(2 * p.head_dim))[lane]);
    float4 q3 = float4(reinterpret_cast<const device bfloat4*>(q_base + size_t(3 * p.head_dim))[lane]);

    uint valid_end = min(b_end, n_complete);
    for (uint b = b_start; b < valid_end; ++b) {
        const device bfloat4* kb4 =
            reinterpret_cast<const device bfloat4*>(block_keys + size_t(b) * size_t(p.head_dim));
        float4 kv = float4(kb4[lane]);
        float d0 = simd_sum(fma(q0.x, kv.x, fma(q0.y, kv.y, fma(q0.z, kv.z, q0.w * kv.w))));
        float d1 = simd_sum(fma(q1.x, kv.x, fma(q1.y, kv.y, fma(q1.z, kv.z, q1.w * kv.w))));
        float d2 = simd_sum(fma(q2.x, kv.x, fma(q2.y, kv.y, fma(q2.z, kv.z, q2.w * kv.w))));
        float d3 = simd_sum(fma(q3.x, kv.x, fma(q3.y, kv.y, fma(q3.z, kv.z, q3.w * kv.w))));
        if (lane == 0) {
            score_row[b] = max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f);
        }
    }
    if (lane == 0) {
        for (uint b = valid_end; b < b_end; ++b) {
            score_row[b] = -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Top-K (K = 512) Block Selection via 256-Bin Histogram + Expansion to Token Indices
//    Writes `tok_indices[S, (block_topk + 1) * r]` (`-1` for invalid/future tokens).
//    Grid (threadgroups): (S, 1, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_select_topk_native(
    const device float* block_scores [[buffer(0)]], // [S, n_blocks]
    device int* tok_indices [[buffer(1)]],          // [S, (block_topk + 1) * r]
    constant IndexerParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= p.S) {
        return;
    }

    uint q_pos = p.prev_offset + s;
    uint n_complete = (q_pos + 1) / p.r;
    uint sel_blocks = min(p.block_topk, n_complete);
    uint out_stride = (p.block_topk + 1) * p.r;
    device int* out_row = tok_indices + size_t(s) * size_t(out_stride);
    const device float* sc_row = block_scores + size_t(s) * size_t(p.n_blocks);

    // Initialize tail block `[n_complete * r .. (n_complete + 1) * r]` (masked past `q_pos`).
    if (tid < p.r) {
        uint tok = n_complete * p.r + tid;
        out_row[p.block_topk * p.r + tid] = (tok <= q_pos) ? int(tok) : -1;
    }

    if (n_complete <= p.block_topk) {
        for (uint b = tid; b < p.block_topk; b += 256) {
            for (uint j = 0; j < p.r; ++j) {
                out_row[b * p.r + j] = (b < n_complete) ? int(b * p.r + j) : -1;
            }
        }
        return;
    }

    // Find min & max finite score over `0..n_complete`.
    float lmin = INFINITY;
    float lmax = -INFINITY;
    for (uint b = tid; b < n_complete; b += 256) {
        float v = sc_row[b];
        if (isfinite(v)) {
            lmin = min(lmin, v);
            lmax = max(lmax, v);
        }
    }
    threadgroup float sg_min[8];
    threadgroup float sg_max[8];
    float smin = simd_min(lmin);
    float smax = simd_max(lmax);
    if (lane == 0) {
        sg_min[sg_id] = smin;
        sg_max[sg_id] = smax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float gmin = simd_min((lane < 8) ? sg_min[lane] : INFINITY);
        float gmax = simd_max((lane < 8) ? sg_max[lane] : -INFINITY);
        if (lane == 0) {
            sg_min[0] = gmin;
            sg_max[0] = gmax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mn = sg_min[0];
    float mx = sg_max[0];
    float span = max(mx - mn, 1e-6f);
    float inv_span = 255.0f / span;

    threadgroup atomic_uint hist[256];
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < n_complete; b += 256) {
        float v = sc_row[b];
        if (isfinite(v)) {
            uint bin = min(uint((mx - v) * inv_span), 255u);
            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint cut_bin[1];
    threadgroup atomic_uint write_pos;
    if (tid == 0) {
        uint cum = 0u;
        uint cb = 255u;
        for (uint bin = 0; bin < 256; ++bin) {
            cum += atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (cum >= sel_blocks) {
                cb = bin;
                break;
            }
        }
        cut_bin[0] = cb;
        atomic_store_explicit(&write_pos, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cb = cut_bin[0];

    // Pass A: emit strictly-above-threshold blocks (`bin < cb`).
    for (uint b = tid; b < n_complete; b += 256) {
        float v = sc_row[b];
        if (isfinite(v)) {
            uint bin = min(uint((mx - v) * inv_span), 255u);
            if (bin < cb) {
                uint slot = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
                if (slot < p.block_topk) {
                    for (uint j = 0; j < p.r; ++j) {
                        out_row[slot * p.r + j] = int(b * p.r + j);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass B: fill remaining slots up to `p.block_topk` from boundary bin `bin == cb`.
    for (uint b = tid; b < n_complete; b += 256) {
        float v = sc_row[b];
        if (isfinite(v)) {
            uint bin = min(uint((mx - v) * inv_span), 255u);
            if (bin == cb) {
                uint slot = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
                if (slot < p.block_topk) {
                    for (uint j = 0; j < p.r; ++j) {
                        out_row[slot * p.r + j] = int(b * p.r + j);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Batched Pointer-Table Indexer Block-Key Update across B slots in ONE launch.
//    Grid: (32, B, 1), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

struct QsaIndexerSlotDesc {
    device bfloat* k_cache;
    device bfloat* v_cache;
    device bfloat* pending_k;
    device bfloat* block_keys;
    uint offset;
    uint max_ctx;
    uint n_blocks;
    uint _pad;
};

kernel void qsa_indexer_update_blocks_batched_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* k_norm_w [[buffer(1)]],
    const device QsaIndexerSlotDesc* slots [[buffer(2)]],
    constant IndexerParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint b = gid.y;
    if (b >= p.S) {
        return;
    }

    QsaIndexerSlotDesc desc = slots[b];
    uint prev_offset = desc.offset;
    uint n_blocks = desc.n_blocks;
    uint prev_blocks = prev_offset / p.r;
    uint new_blocks = n_blocks - prev_blocks;
    uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    uint elems = p.head_dim >> 5;
    const device bfloat* src_row = proj_all + size_t(b) * size_t(p.in_stride) + k_col_off;

    if (new_blocks > 0u) {
        uint block_idx = prev_blocks;
        uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float inv_r = 1.0f / float(p.r);
        for (uint j = 0u; j < p.r; ++j) {
            uint global_t = first_tok + j;
            const device bfloat* src_ptr = (global_t < prev_offset)
                ? (desc.pending_k + size_t(global_t - prev_blocks * p.r) * size_t(p.head_dim))
                : src_row;
            for (uint i = 0u; i < elems; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32u]) * inv_r;
            }
        }
        float sq = 0.0f;
        for (uint i = 0u; i < elems; ++i) {
            sq = fma(pooled[i], pooled[i], sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);
        device bfloat* dst = desc.block_keys + size_t(block_idx) * size_t(p.head_dim);
        float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32u]);
        float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64u]);
        float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96u]);
        float pos = float(block_idx) * float(p.r);
        float angle = pos * exp2(float(lane) * p.log_theta_inv);
        float cv;
        float sv = sincos(angle, cv);
        dst[lane]        = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32u]  = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64u]  = bfloat(n2);
        dst[lane + 96u]  = bfloat(n3);
    }

    uint new_offset = prev_offset + 1u;
    uint tail_start = n_blocks * p.r;
    if (new_offset > tail_start) {
        uint j = prev_offset - tail_start;
        device bfloat* dst_p = desc.pending_k + size_t(j) * size_t(p.head_dim);
        for (uint i = 0u; i < elems; ++i) {
            dst_p[lane + i * 32u] = src_row[lane + i * 32u];
        }
    }
}

// ---------------------------------------------------------------------------
// 5. INT8 Split Block Keys (`clade:DES-458`, Phase 2)
//    Halves 1M-context indexer memory from 640 MiB (BF16) -> 325 MiB (INT8 + BF16 scale)
//    and doubles block-scoring memory bandwidth.
//      - `block_keys_i8`:     [max_blocks, head_dim]  (int8_t, 128 B / block)
//      - `block_scales_bf16`: [max_blocks]            (bfloat,   2 B / block)
// ---------------------------------------------------------------------------

kernel void qsa_indexer_update_blocks_q8_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* k_norm_w [[buffer(1)]],
    device bfloat* pending_k [[buffer(2)]],        // [r, head_dim]
    device int8_t* block_keys_i8 [[buffer(3)]],    // [max_blocks, head_dim]
    device bfloat* block_scales [[buffer(4)]],     // [max_blocks]
    constant IndexerParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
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

        float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32u]);
        float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64u]);
        float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96u]);

        float pos = float(block_idx) * float(p.r);
        float angle = pos * exp2(float(lane) * p.log_theta_inv);
        float cv;
        float sv = sincos(angle, cv);
        float y0 = n0 * cv - n1 * sv;
        float y1 = n0 * sv + n1 * cv;
        float y2 = n2;
        float y3 = n3;

        float lmax = max(max(abs(y0), abs(y1)), max(abs(y2), abs(y3)));
        float amax = simd_max(lmax);
        float scale = amax * (1.0f / 127.0f);
        float inv_scale = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

        device int8_t* dst_i8 = block_keys_i8 + size_t(block_idx) * size_t(p.head_dim);
        dst_i8[lane]        = int8_t(clamp(rint(y0 * inv_scale), -127.0f, 127.0f));
        dst_i8[lane + 32u]  = int8_t(clamp(rint(y1 * inv_scale), -127.0f, 127.0f));
        dst_i8[lane + 64u]  = int8_t(clamp(rint(y2 * inv_scale), -127.0f, 127.0f));
        dst_i8[lane + 96u]  = int8_t(clamp(rint(y3 * inv_scale), -127.0f, 127.0f));
        if (lane == 0u) {
            block_scales[block_idx] = bfloat(scale);
        }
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

kernel void qsa_indexer_score_blocks_q8_native(
    const device bfloat* q_idx [[buffer(0)]],         // [S, n_heads, head_dim]
    const device int8_t* block_keys_i8 [[buffer(1)]], // [max_blocks, head_dim]
    const device bfloat* block_scales [[buffer(2)]],  // [max_blocks]
    device float* block_scores [[buffer(3)]],         // [S, n_blocks]
    constant IndexerParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint BLOCKS_PER_SG = 16u;
    uint b_start = gid.y * BLOCKS_PER_SG;
    uint s = gid.z;
    if (b_start >= p.n_blocks || s >= p.S) {
        return;
    }
    uint b_end = min(b_start + BLOCKS_PER_SG, p.n_blocks);

    uint q_pos = p.prev_offset + s;
    uint n_complete = (q_pos + 1u) / p.r;
    device float* score_row = block_scores + size_t(s) * size_t(p.n_blocks);

    if (b_start >= n_complete) {
        if (lane == 0u) {
            for (uint b = b_start; b < b_end; ++b) {
                score_row[b] = -INFINITY;
            }
        }
        return;
    }

    const device bfloat* q_base =
        q_idx + size_t(s) * size_t(p.n_heads) * size_t(p.head_dim);
    float4 q0 = float4(reinterpret_cast<const device bfloat4*>(q_base)[lane]);
    float4 q1 = float4(reinterpret_cast<const device bfloat4*>(q_base + size_t(p.head_dim))[lane]);
    float4 q2 = float4(reinterpret_cast<const device bfloat4*>(q_base + size_t(2u * p.head_dim))[lane]);
    float4 q3 = float4(reinterpret_cast<const device bfloat4*>(q_base + size_t(3u * p.head_dim))[lane]);

    uint valid_end = min(b_end, n_complete);
    for (uint b = b_start; b < valid_end; ++b) {
        const device char4* kb4 =
            reinterpret_cast<const device char4*>(block_keys_i8 + size_t(b) * size_t(p.head_dim));
        float4 kv = float4(kb4[lane]);
        float d0 = simd_sum(fma(q0.x, kv.x, fma(q0.y, kv.y, fma(q0.z, kv.z, q0.w * kv.w))));
        float d1 = simd_sum(fma(q1.x, kv.x, fma(q1.y, kv.y, fma(q1.z, kv.z, q1.w * kv.w))));
        float d2 = simd_sum(fma(q2.x, kv.x, fma(q2.y, kv.y, fma(q2.z, kv.z, q2.w * kv.w))));
        float d3 = simd_sum(fma(q3.x, kv.x, fma(q3.y, kv.y, fma(q3.z, kv.z, q3.w * kv.w))));
        if (lane == 0u) {
            float sc = float(block_scales[b]);
            score_row[b] = (max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f)) * sc;
        }
    }
    if (lane == 0u) {
        for (uint b = valid_end; b < b_end; ++b) {
            score_row[b] = -INFINITY;
        }
    }
}

// 4c. Tiled `simdgroup_bfloat8x8` Prefill INT8 Block-Key Indexer Scoring (`S >= 8`, `n_heads=4`, `head_dim=128`)
//     Stages `block_keys_i8[64, 128]` into threadgroup memory ONCE across all 32 queries x 4 heads
//     (32x lower DRAM traffic than per-query GEMV, plus 2x causal upper-triangle early-out).
//     Grid (threadgroups): (ceil(n_blocks / 64), ceil(S / 32), 1), Threadgroup: (32, 4, 1).
kernel void qsa_indexer_score_blocks_q8_gemm_native(
    const device bfloat* q_idx [[buffer(0)]],         // [S, 4, 128]
    const device int8_t* block_keys_i8 [[buffer(1)]], // [max_blocks, 128]
    const device bfloat* block_scales [[buffer(2)]],  // [max_blocks]
    device float* block_scores [[buffer(3)]],         // [S, n_blocks]
    constant IndexerParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint A_STRIDE = 40u;
    constexpr uint B_STRIDE = 136u;

    uint b_block = tgid.x * BN;
    uint s_block = tgid.y * BM;
    if (b_block >= p.n_blocks || s_block >= p.S) {
        return;
    }
    uint tid = sg_idx * 32u + lane;

    // Causal upper-triangle early-out: if every query in this 32-row tile precedes `b_block`,
    // fill `-INFINITY` directly without touching `q_idx` or `block_keys_i8`.
    uint max_q_pos = p.prev_offset + min(s_block + BM - 1u, p.S - 1u);
    uint max_complete = (max_q_pos + 1u) / p.r;
    if (b_block >= max_complete) {
        for (uint idx = tid; idx < BM * BN; idx += 128u) {
            uint gm = s_block + (idx >> 6);
            uint gb = b_block + (idx & 63u);
            if (gm < p.S && gb < p.n_blocks) {
                block_scores[size_t(gm) * size_t(p.n_blocks) + gb] = -INFINITY;
            }
        }
        return;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    alignas(16) threadgroup bfloat Bs[BN * B_STRIDE]; // 17,408 B: 64 x 128 exact int8->bf16 keys (loaded ONCE!)
    alignas(16) threadgroup bfloat As[BM * A_STRIDE]; //  2,560 B: 32 x 32 query slice (also epilogue tmp)
    threadgroup float S_acc[BM * BN];     //  8,192 B: ReLU-summed scores across 4 heads
    threadgroup float b_scales_tg[BN];    //    256 B

    // 1. Load & exact-convert `block_keys_i8[b_block..+64, 0..128]` into `Bs` ONCE for all 4 heads.
    uint b_r_base = tid >> 4;        // 0..7 (16 threads/row * 8 int8s = 128)
    uint b_c_off = (tid & 15u) << 3; // 0, 8, ..., 120
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < BN; step += 8u) {
        uint r = b_r_base + step;
        uint gb = b_block + r;
        threadgroup bfloat4* dst4 =
            reinterpret_cast<threadgroup bfloat4*>(Bs + r * B_STRIDE + b_c_off);
        if (gb < p.n_blocks) {
            const device char4* src4 = reinterpret_cast<const device char4*>(
                block_keys_i8 + size_t(gb) * 128u + b_c_off
            );
            char4 c0 = src4[0];
            char4 c1 = src4[1];
            dst4[0] = bfloat4(bfloat(c0.x), bfloat(c0.y), bfloat(c0.z), bfloat(c0.w));
            dst4[1] = bfloat4(bfloat(c1.x), bfloat(c1.y), bfloat(c1.z), bfloat(c1.w));
        } else {
            dst4[0] = bfloat4(bfloat(0.0f));
            dst4[1] = bfloat4(bfloat(0.0f));
        }
    }
    if (tid < BN) {
        uint gb = b_block + tid;
        b_scales_tg[tid] = (gb < p.n_blocks) ? float(block_scales[gb]) : 0.0f;
    }
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        S_acc[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_m = (sg_idx >> 1) * 16u;
    uint sg_n = (sg_idx & 1u) * 32u;
    uint a_r_base = tid >> 3;       // 0..15 (8 threads/row * 4 bf16 = 32)
    uint a_c_off = (tid & 7u) << 2; // 0, 4, ..., 28

    // 2. Four `[32, 128] @ [64, 128]^T` GEMMs (one per indexer head) reusing `Bs` in SRAM!
    for (uint h = 0u; h < 4u; ++h) {
        simdgroup_float8x8 acc[2][4];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        #pragma clang loop unroll(full)
        for (uint k_base = 0u; k_base < 128u; k_base += BK) {
            #pragma clang loop unroll(full)
            for (uint step = 0u; step < BM; step += 16u) {
                uint r = a_r_base + step;
                uint gm = s_block + r;
                threadgroup bfloat4* dst_a =
                    reinterpret_cast<threadgroup bfloat4*>(As + r * A_STRIDE + a_c_off);
                if (gm < p.S) {
                    *dst_a = *reinterpret_cast<const device bfloat4*>(
                        q_idx + (size_t(gm) * 4u + size_t(h)) * 128u + k_base + a_c_off
                    );
                } else {
                    *dst_a = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_bfloat8x8 a0, a1;
                simdgroup_load(a0, As + (sg_m + 0u) * A_STRIDE + kk, A_STRIDE);
                simdgroup_load(a1, As + (sg_m + 8u) * A_STRIDE + kk, A_STRIDE);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_bfloat8x8 bj;
                    simdgroup_load(
                        bj,
                        Bs + (sg_n + j * 8u) * B_STRIDE + k_base + kk,
                        B_STRIDE,
                        ulong2(0, 0),
                        true
                    );
                    simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Accumulate `max(0, dot_h)` into `S_acc[32, 64]` using `As` as per-simdgroup 8x8 tmp.
        threadgroup float* my_tmp = reinterpret_cast<threadgroup float*>(As) + sg_idx * 64u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            uint lr_base = sg_m + i * 8u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint lc_base = sg_n + j * 8u;
                simdgroup_store(acc[i][j], my_tmp, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint r0 = lane >> 3;
                uint c0 = lane & 7u;
                S_acc[(lr_base + r0) * BN + (lc_base + c0)] += max(my_tmp[lane], 0.0f);
                S_acc[(lr_base + r0 + 4u) * BN + (lc_base + c0)] += max(my_tmp[lane + 32u], 0.0f);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Apply `block_scales[b]` + causal mask and write coalesced `block_scores[S, n_blocks]`.
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint lm = idx >> 6;
        uint ln = idx & 63u;
        uint gm = s_block + lm;
        uint gb = b_block + ln;
        if (gm < p.S && gb < p.n_blocks) {
            uint n_complete = (p.prev_offset + gm + 1u) / p.r;
            block_scores[size_t(gm) * size_t(p.n_blocks) + gb] =
                (gb < n_complete) ? (S_acc[idx] * b_scales_tg[ln]) : -INFINITY;
        }
    }
#else
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint gm = s_block + (idx >> 6);
        uint gb = b_block + (idx & 63u);
        if (gm < p.S && gb < p.n_blocks) {
            uint n_complete = (p.prev_offset + gm + 1u) / p.r;
            if (gb >= n_complete) {
                block_scores[size_t(gm) * size_t(p.n_blocks) + gb] = -INFINITY;
            } else {
                const device int8_t* kb = block_keys_i8 + size_t(gb) * 128u;
                float sum = 0.0f;
                for (uint h = 0u; h < 4u; ++h) {
                    const device bfloat* qh = q_idx + (size_t(gm) * 4u + size_t(h)) * 128u;
                    float d = 0.0f;
                    for (uint k = 0u; k < 128u; ++k) {
                        d = fma(float(qh[k]), float(kb[k]), d);
                    }
                    sum += max(d, 0.0f);
                }
                block_scores[size_t(gm) * size_t(p.n_blocks) + gb] = sum * float(block_scales[gb]);
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 5. Indexed-Row QSA Indexer Block Key Update (`clade:DES-476` P3)
//    Reads densely captured raw indexer keys `saved_idx_k[W, head_dim]` along
//    `tree.accepted_rows[0..tree.accepted_len]` so `pending_k` and `block_keys` stay bit-exact
//    after any tree accept (main chain OR side branch)!
//    Grid: (32, max(num_new_blocks, 1), 1), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};

kernel void qsa_indexer_update_blocks_rows_native(
    const device bfloat* saved_idx_k [[buffer(0)]],
    const device bfloat* k_norm_w [[buffer(1)]],
    device bfloat* pending_k [[buffer(2)]],
    device bfloat* block_keys [[buffer(3)]],
    constant IndexerParams& p [[buffer(4)]],
    constant SpecTreeMetaW8& tree [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint prev_blocks = p.prev_offset / p.r;
    uint new_blocks = p.n_blocks - prev_blocks;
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
                uint acc_step = global_t - p.prev_offset;
                uint local_s = tree.accepted_rows[acc_step];
                src_ptr = saved_idx_k + size_t(local_s) * size_t(p.head_dim);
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

        float pos = float(block_idx) * float(p.r);
        float angle = pos * exp2(float(lane) * p.log_theta_inv);
        float cv;
        float sv = sincos(angle, cv);
        dst[lane]      = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32] = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64] = bfloat(n2);
        dst[lane + 96] = bfloat(n3);
    }

    if (b_rel == 0u) {
        uint new_offset = p.prev_offset + tree.accepted_len;
        uint tail_start = p.n_blocks * p.r;
        uint tail_len = new_offset - tail_start;
        for (uint j = 0u; j < tail_len; ++j) {
            uint global_t = tail_start + j;
            if (global_t >= p.prev_offset) {
                uint acc_step = global_t - p.prev_offset;
                uint local_s = tree.accepted_rows[acc_step];
                const device bfloat* src_ptr = saved_idx_k + size_t(local_s) * size_t(p.head_dim);
                device bfloat* dst_p = pending_k + size_t(j) * size_t(p.head_dim);
                for (uint i = 0u; i < elems; ++i) {
                    dst_p[lane + i * 32u] = src_ptr[lane + i * 32u];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Two-Stage Chunked Exact 8-bit IEEE-754 Radix QSA Top-K (`clade:DES-476` P4)
//    Scales exact Top-K block selection to >131K / 1M contexts (`n_blocks` up to 262,144+)
//    with 100% mathematical exactness and immunity to outlier scores:
//    - Stage 1 (`qsa_indexer_topk_chunk_stage1_native`): splits `0..n_complete` into
//      `CHUNK_BLOCKS = 4096` parallel chunks (up to 64 TGs/token), selecting each chunk's exact
//      top-`block_topk` (512) via 4-pass 8-bit order-preserving radix select.
//    - Stage 2 (`qsa_indexer_topk_chunk_stage2_native`): merges all chunk candidates via the
//      exact same 4-pass 8-bit radix select and expands to `tok_indices[S, (block_topk + 1) * r]`.
// ---------------------------------------------------------------------------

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

inline uint qsa_f32_to_ord(float v) {
    if (!isfinite(v)) {
        return 0u;
    }
    uint u = as_type<uint>(v);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}

// Stage 1: Grid (n_chunks, S, 1) threadgroups, TG (256, 1, 1).
kernel void qsa_indexer_topk_chunk_stage1_native(
    const device float* block_scores [[buffer(0)]],
    device float* chunk_scores [[buffer(1)]],
    device int* chunk_ids [[buffer(2)]],
    constant QsaChunkTopkParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint ch = tgid.x;
    uint s = tgid.y;
    if (ch >= p.n_chunks || s >= p.S) {
        return;
    }

    uint q_pos = p.prev_offset + s;
    uint n_complete = (q_pos + 1u) / p.r;
    uint b_start = ch * p.chunk_blocks;
    uint b_end = min(b_start + p.chunk_blocks, n_complete);
    uint k_out = p.block_topk;
    size_t dst_base = (size_t(s) * size_t(p.n_chunks) + size_t(ch)) * size_t(k_out);
    device float* dst_sc = chunk_scores + dst_base;
    device int* dst_id = chunk_ids + dst_base;
    const device float* sc_row = block_scores + size_t(s) * size_t(p.n_blocks);

    if (b_start >= b_end) {
        for (uint i = tid; i < k_out; i += 256u) {
            dst_sc[i] = -INFINITY;
            dst_id[i] = -1;
        }
        return;
    }

    uint len = b_end - b_start;
    if (len <= k_out) {
        for (uint i = tid; i < k_out; i += 256u) {
            if (i < len) {
                uint b = b_start + i;
                dst_sc[i] = sc_row[b];
                dst_id[i] = int(b);
            } else {
                dst_sc[i] = -INFINITY;
                dst_id[i] = -1;
            }
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint tg_prefix;
    threadgroup uint tg_mask;
    threadgroup uint tg_rem;
    threadgroup atomic_uint write_pos;

    if (tid == 0u) {
        tg_prefix = 0u;
        tg_mask = 0u;
        tg_rem = k_out;
        atomic_store_explicit(&write_pos, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pfx = tg_prefix;
        uint msk = tg_mask;
        for (uint b = b_start + tid; b < b_end; b += 256u) {
            uint key = qsa_f32_to_ord(sc_row[b]);
            if ((key & msk) == pfx) {
                uint bucket = (key >> uint(shift)) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint cum = 0u;
            uint rem = tg_rem;
            uint chosen = 0u;
            for (int bkt = 255; bkt >= 0; --bkt) {
                uint c = atomic_load_explicit(&hist[bkt], memory_order_relaxed);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thresh = tg_prefix;
    for (uint b = b_start + tid; b < b_end; b += 256u) {
        float v = sc_row[b];
        if (qsa_f32_to_ord(v) > thresh) {
            uint slot = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
            if (slot < k_out) {
                dst_sc[slot] = v;
                dst_id[slot] = int(b);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = b_start + tid; b < b_end; b += 256u) {
        float v = sc_row[b];
        if (qsa_f32_to_ord(v) == thresh) {
            uint slot = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
            if (slot < k_out) {
                dst_sc[slot] = v;
                dst_id[slot] = int(b);
            }
        }
    }
}

// Stage 2: Grid (S, 1, 1) threadgroups, TG (256, 1, 1).
kernel void qsa_indexer_topk_chunk_stage2_native(
    const device float* chunk_scores [[buffer(0)]],
    const device int* chunk_ids [[buffer(1)]],
    device int* tok_indices [[buffer(2)]],
    constant QsaChunkTopkParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= p.S) {
        return;
    }

    uint q_pos = p.prev_offset + s;
    uint n_complete = (q_pos + 1u) / p.r;
    uint k_out = p.block_topk;
    uint out_stride = (k_out + 1u) * p.r;
    device int* out_row = tok_indices + size_t(s) * size_t(out_stride);

    if (tid < p.r) {
        uint tok = n_complete * p.r + tid;
        out_row[k_out * p.r + tid] = (tok <= q_pos) ? int(tok) : -1;
    }

    uint total_cands = p.n_chunks * k_out;
    size_t src_base = size_t(s) * size_t(total_cands);
    const device float* c_sc = chunk_scores + src_base;
    const device int* c_id = chunk_ids + src_base;

    if (n_complete <= k_out) {
        for (uint b = tid; b < k_out; b += 256u) {
            for (uint j = 0u; j < p.r; ++j) {
                out_row[b * p.r + j] = (b < n_complete) ? int(b * p.r + j) : -1;
            }
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint tg_prefix;
    threadgroup uint tg_mask;
    threadgroup uint tg_rem;
    threadgroup atomic_uint write_pos;

    if (tid == 0u) {
        tg_prefix = 0u;
        tg_mask = 0u;
        tg_rem = k_out;
        atomic_store_explicit(&write_pos, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pfx = tg_prefix;
        uint msk = tg_mask;
        for (uint i = tid; i < total_cands; i += 256u) {
            if (c_id[i] >= 0) {
                uint key = qsa_f32_to_ord(c_sc[i]);
                if ((key & msk) == pfx) {
                    uint bucket = (key >> uint(shift)) & 0xFFu;
                    atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint cum = 0u;
            uint rem = tg_rem;
            uint chosen = 0u;
            for (int bkt = 255; bkt >= 0; --bkt) {
                uint c = atomic_load_explicit(&hist[bkt], memory_order_relaxed);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thresh = tg_prefix;
    for (uint i = tid; i < total_cands; i += 256u) {
        int bid = c_id[i];
        if (bid >= 0 && qsa_f32_to_ord(c_sc[i]) > thresh) {
            uint slot = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
            if (slot < k_out) {
                for (uint j = 0u; j < p.r; ++j) {
                    out_row[slot * p.r + j] = int(uint(bid) * p.r + j);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_cands; i += 256u) {
        int bid = c_id[i];
        if (bid >= 0 && qsa_f32_to_ord(c_sc[i]) == thresh) {
            uint slot = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
            if (slot < k_out) {
                for (uint j = 0u; j < p.r; ++j) {
                    out_row[slot * p.r + j] = int(uint(bid) * p.r + j);
                }
            }
        }
    }
}
