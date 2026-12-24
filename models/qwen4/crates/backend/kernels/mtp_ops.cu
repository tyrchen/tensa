// CUDA port of crates/metal-runtime/shaders/mtp_ops.metal: full-vector RMSNorm, MTP broadcast
// residual add, GPU-side token slot copy, bf16 slice copy, and the GDN / PLE state rollbacks used
// on partial speculative accept. Algorithms mirror the Metal kernels; launch geometry is identical
// (see crates/metal-runtime/src/ops.rs).
#include "common.cuh"

namespace mtp_detail {

struct FullRmsParams {
    uint S;
    uint D;
    float eps;
};

struct MtpAddParams {
    uint S;
    uint HC;
    uint D;
};

struct PackTokParams {
    uint src_idx;
    uint dst_idx;
};

struct CopySliceParams {
    uint src_b4_off;
    uint dst_b4_off;
    uint count_b4;
};

struct ConvRollbackParams {
    uint conv_dim;
    uint in_stride;
    uint keep;
    uint accepted;  // 1..=K verified tokens committed, including the bonus token
};

struct PleRollbackParams {
    uint dim;        // HC * D
    uint conv_keep;  // (conv_k - 1) * dilation
    uint tail_len;   // ngram_size - 1
    uint accepted;   // 1..=K
};

struct F4 {
    float x, y, z, w;
};

// Metal bfloat4 load/store: one 8-byte access, same alignment Metal relies on.
__device__ __forceinline__ F4 load_bf4(const bfloat* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return F4{q4_bf16_to_f32(static_cast<ushort>(u.x & 0xffffu)), q4_bf16_to_f32(static_cast<ushort>(u.x >> 16)),
              q4_bf16_to_f32(static_cast<ushort>(u.y & 0xffffu)), q4_bf16_to_f32(static_cast<ushort>(u.y >> 16))};
}

__device__ __forceinline__ void store_bf4(bfloat* p, const F4 v) {
    uint2 u;
    u.x = static_cast<uint>(q4_f32_to_bf16(v.x)) | (static_cast<uint>(q4_f32_to_bf16(v.y)) << 16);
    u.y = static_cast<uint>(q4_f32_to_bf16(v.z)) | (static_cast<uint>(q4_f32_to_bf16(v.w)) << 16);
    *reinterpret_cast<uint2*>(p) = u;
}

}  // namespace mtp_detail

// 1. Full-vector bf16 RMSNorm ([S, D] -> [S, D]), 256 threads (8 warps) per row.
//    dispatch_threadgroups (1, S, 1), threadgroup (256, 1, 1).
Q4_KERNEL rms_norm_full_native(Q4_GRID_PARAM, const bfloat* __restrict__ x, const bfloat* __restrict__ w,
                               bfloat* __restrict__ out, const mtp_detail::FullRmsParams p) {
    using namespace mtp_detail;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint s = threadgroup_position_in_grid().y;
    // Block-uniform exit: the whole block leaves before any barrier.
    if (s >= p.S) return;

    const size_t base = size_t(s) * size_t(p.D);
    const bfloat* x_row = x + base;
    bfloat* o_row = out + base;
    const uint d4 = p.D >> 2;

    float sq = 0.0f;
    for (uint i = tid; i < d4; i += 256) {
        const F4 vf = load_bf4(x_row + 4 * i);
        sq = fmaf(vf.x, vf.x, fmaf(vf.y, vf.y, fmaf(vf.z, vf.z, fmaf(vf.w, vf.w, sq))));
    }

    __shared__ float sg_sums[8];
    const float sg_sq = simd_sum(sq);
    if (lane == 0) sg_sums[sg_id] = sg_sq;
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float tot = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrtf(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier_all();
    const float inv_rms = sg_sums[0];

    for (uint i = tid; i < d4; i += 256) {
        const F4 vf = load_bf4(x_row + 4 * i);
        const F4 wf = load_bf4(w + 4 * i);
        store_bf4(o_row + 4 * i,
                  F4{vf.x * inv_rms * wf.x, vf.y * inv_rms * wf.y, vf.z * inv_rms * wf.z, vf.w * inv_rms * wf.w});
    }
}

// 2. MTP broadcast residual: out[s, c, d] = proj_emb[s, d] + proj_hid[s, c, d], 4 elements/thread.
//    dispatch_threads grid (D / 4, HC, S), threadgroup (min(D / 4, 256), 1, 1).
Q4_KERNEL mtp_add_broadcast_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_emb,
                                   const bfloat* __restrict__ proj_hid, bfloat* __restrict__ out,
                                   const mtp_detail::MtpAddParams p) {
    using namespace mtp_detail;
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d4 = p.D >> 2;
    const uint i = gid.x;
    const uint c = gid.y;
    const uint s = gid.z;
    if (i >= d4 || c >= p.HC || s >= p.S) return;

    const size_t hc_off = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D);
    const F4 pe = load_bf4(proj_emb + size_t(s) * size_t(p.D) + 4 * size_t(i));
    const F4 ph = load_bf4(proj_hid + hc_off + 4 * size_t(i));
    store_bf4(out + hc_off + 4 * size_t(i), F4{pe.x + ph.x, pe.y + ph.y, pe.z + ph.z, pe.w + ph.w});
}

// 3. GPU-side token slot copy (dst[dst_idx] = src[src_idx]).
//    dispatch_threads grid (1, 1, 1), threadgroup (1, 1, 1).
Q4_KERNEL mtp_pack_token_native(Q4_GRID_PARAM, const uint* __restrict__ src, int* __restrict__ dst,
                                const mtp_detail::PackTokParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    dst[p.dst_idx] = int(src[p.src_idx]);
}

// 4. Vectorized bf16 slice copy of count_b4 4-element (8-byte) chunks.
//    dispatch_threads grid (count_b4, 1, 1), threadgroup (min(count_b4, 256), 1, 1).
Q4_KERNEL mtp_copy_bf16_slice_native(Q4_GRID_PARAM, const ushort4* __restrict__ src, ushort4* __restrict__ dst,
                                     const mtp_detail::CopySliceParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count_b4) return;
    dst[p.dst_b4_off + gid] = src[p.src_b4_off + gid];
}

// 5. GDN conv1d state rollback: out_conv[keep, conv_dim] = trailing keep rows of
//    concat(prev_conv[keep, conv_dim], saved_proj[0..accepted, 0..conv_dim]).
//    dispatch_threads grid (conv_dim, 1, 1), threadgroup (min(conv_dim, 256), 1, 1).
Q4_KERNEL gdn_conv_state_rollback_native(Q4_GRID_PARAM, const bfloat* __restrict__ prev_conv,
                                         const bfloat* __restrict__ saved_proj, bfloat* __restrict__ out_conv,
                                         const mtp_detail::ConvRollbackParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint ch = thread_position_in_grid().x;
    if (ch >= p.conv_dim) return;
    for (uint k = 0; k < p.keep; ++k) {
        const int t_src = int(p.accepted) - int(p.keep) + int(k);
        const bfloat v = (t_src < 0) ? prev_conv[size_t(t_src + int(p.keep)) * size_t(p.conv_dim) + ch]
                                     : saved_proj[size_t(t_src) * size_t(p.in_stride) + ch];
        out_conv[size_t(k) * size_t(p.conv_dim) + ch] = v;
    }
}

// 6. PLE conv1d + n-gram tail rollback on partial speculative accept.
//    dispatch_threads grid (dim, 1, 1), threadgroup (min(dim, 256), 1, 1).
Q4_KERNEL ple_state_rollback_native(Q4_GRID_PARAM, const bfloat* __restrict__ prev_conv,
                                    const bfloat* __restrict__ saved_conv_in, bfloat* __restrict__ out_conv,
                                    const int* __restrict__ prev_tail, const int* __restrict__ verify_ids,
                                    int* __restrict__ out_tail, const mtp_detail::PleRollbackParams p) {
    // Threads past the Metal grid did not exist in Metal: they must not write the tail either.
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint ch = thread_position_in_grid().x;
    if (ch < p.tail_len) {
        const int t_src = int(p.accepted) - int(p.tail_len) + int(ch);
        out_tail[ch] = (t_src < 0) ? prev_tail[t_src + int(p.tail_len)] : verify_ids[t_src];
    }
    if (ch >= p.dim) return;
    for (uint k = 0; k < p.conv_keep; ++k) {
        const int t_src = int(p.accepted) - int(p.conv_keep) + int(k);
        const bfloat v = (t_src < 0) ? prev_conv[size_t(t_src + int(p.conv_keep)) * size_t(p.dim) + ch]
                                     : saved_conv_in[size_t(t_src) * size_t(p.dim) + ch];
        out_conv[size_t(k) * size_t(p.dim) + ch] = v;
    }
}

namespace mtp_detail {

// Byte-identical to Rust `LastHSlotDesc` (16 bytes, 8-byte aligned).
struct LastHSlotDesc {
    unsigned long long ptr;
    uint row_idx;
    uint _pad;
};

struct BatchedRowCopyParams {
    uint num_slots;
    uint row_b4;
};

}  // namespace mtp_detail

// 7. Indirect pointer-table batched gather of per-slot `last_h` rows into contiguous `dst[B, row_b4]`.
//    Eliminates B per-slot `copy_bf16_slice` graph nodes & per-session pointer graph-key churn.
//    dispatch_threads grid (row_b4, num_slots, 1), threadgroup (min(row_b4, 256), 1, 1).
Q4_KERNEL mtp_gather_bf16_rows_batched_native(
    Q4_GRID_PARAM,
    const mtp_detail::LastHSlotDesc* __restrict__ slots,
    ushort4* __restrict__ dst,
    const mtp_detail::BatchedRowCopyParams p
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint i = gid.x;
    const uint s = gid.y;
    if (i >= p.row_b4 || s >= p.num_slots) return;
    const ushort4* src = reinterpret_cast<const ushort4*>(slots[s].ptr);
    dst[size_t(s) * size_t(p.row_b4) + i] = src[i];
}

// 8. Indirect pointer-table batched scatter from `src[row_idx, row_b4]` into each slot's `last_h`.
//    Eliminates variable `last_h_src_rows[slot_i]` scalar args that busted CUDA Graph caching on
//    100% of distinct batched MTP steps!
//    dispatch_threads grid (row_b4, num_slots, 1), threadgroup (min(row_b4, 256), 1, 1).
Q4_KERNEL mtp_scatter_bf16_rows_batched_native(
    Q4_GRID_PARAM,
    const ushort4* __restrict__ src,
    const mtp_detail::LastHSlotDesc* __restrict__ slots,
    const mtp_detail::BatchedRowCopyParams p
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint i = gid.x;
    const uint s = gid.y;
    if (i >= p.row_b4 || s >= p.num_slots) return;
    const mtp_detail::LastHSlotDesc desc = slots[s];
    ushort4* dst = reinterpret_cast<ushort4*>(desc.ptr);
    dst[i] = src[size_t(desc.row_idx) * size_t(p.row_b4) + i];
}

namespace mtp_detail {
struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};
}  // namespace mtp_detail

Q4_KERNEL gdn_conv_state_rollback_rows_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ prev_conv,
    const bfloat* __restrict__ saved_proj,
    bfloat* __restrict__ out_conv,
    const mtp_detail::ConvRollbackParams p,
    const mtp_detail::SpecTreeMetaW8 tree
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint ch = thread_position_in_grid().x;
    if (ch >= p.conv_dim) return;
    const uint acc = tree.accepted_len;
    for (uint k = 0u; k < p.keep; ++k) {
        const int t_src = int(acc) - int(p.keep) + int(k);
        const bfloat v = (t_src < 0)
            ? prev_conv[size_t(t_src + int(p.keep)) * size_t(p.conv_dim) + ch]
            : saved_proj[size_t(tree.accepted_rows[t_src]) * size_t(p.in_stride) + ch];
        out_conv[size_t(k) * size_t(p.conv_dim) + ch] = v;
    }
}

Q4_KERNEL ple_state_rollback_rows_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ prev_conv,
    const bfloat* __restrict__ saved_conv_in,
    bfloat* __restrict__ out_conv,
    const int* __restrict__ prev_tail,
    const int* __restrict__ verify_ids,
    int* __restrict__ out_tail,
    const mtp_detail::PleRollbackParams p,
    const mtp_detail::SpecTreeMetaW8 tree
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint ch = thread_position_in_grid().x;
    const uint acc = tree.accepted_len;
    if (ch < p.tail_len) {
        const int t_src = int(acc) - int(p.tail_len) + int(ch);
        out_tail[ch] = (t_src < 0)
            ? prev_tail[t_src + int(p.tail_len)]
            : verify_ids[tree.accepted_rows[t_src]];
    }
    if (ch >= p.dim) return;
    for (uint k = 0u; k < p.conv_keep; ++k) {
        const int t_src = int(acc) - int(p.conv_keep) + int(k);
        const bfloat v = (t_src < 0)
            ? prev_conv[size_t(t_src + int(p.conv_keep)) * size_t(p.dim) + ch]
            : saved_conv_in[size_t(tree.accepted_rows[t_src]) * size_t(p.dim) + ch];
        out_conv[size_t(k) * size_t(p.dim) + ch] = v;
    }
}
