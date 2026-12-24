// Native Metal 4 Lightning MTP (Multi-Token Prediction) & Zero-Copy Verify Rollback kernels
// (`clade:DES-398` Phase M3).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ---------------------------------------------------------------------------
// 1. Full-Vector Vectorized BF16 RMSNorm (`[S, D]` -> `[S, D]`)
//    Used by `mtp.pre_fc_norm_embedding` (D=2048) and `mtp.pre_fc_norm_hidden` (D=8192).
//    Grid (threadgroups): (1, S, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

struct FullRmsParams {
    uint S;
    uint D;
    float eps;
};

kernel void rms_norm_full_native(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant FullRmsParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.S) {
        return;
    }

    size_t base = size_t(s) * size_t(p.D);
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x + base);
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w);
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + base);
    uint d4 = p.D >> 2;

    float sq = 0.0f;
    for (uint i = tid; i < d4; i += 256) {
        float4 vf = float4(x4[i]);
        sq = fma(vf.x, vf.x, fma(vf.y, vf.y, fma(vf.z, vf.z, fma(vf.w, vf.w, sq))));
    }

    threadgroup float sg_sums[8];
    float sg_sq = simd_sum(sq);
    if (lane == 0) {
        sg_sums[sg_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
        if (lane == 0) {
            sg_sums[0] = rsqrt(tot / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint i = tid; i < d4; i += 256) {
        float4 vf = float4(x4[i]) * inv_rms * float4(w4[i]);
        o4[i] = bfloat4(bfloat(vf.x), bfloat(vf.y), bfloat(vf.z), bfloat(vf.w));
    }
}

// ---------------------------------------------------------------------------
// 2. MTP Broadcast Residual Fusion:
//    `out[s, c, d] = proj_emb[s, d] + proj_hid[s, c, d]` (`[S, HC * D]`)
//    Grid: (D / 4, HC, S), Threadgroup: (min(D / 4, 256), 1, 1).
// ---------------------------------------------------------------------------

struct MtpAddParams {
    uint S;
    uint HC;
    uint D;
};

kernel void mtp_add_broadcast_native(
    const device bfloat* proj_emb [[buffer(0)]],
    const device bfloat* proj_hid [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant MtpAddParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d4 = p.D >> 2;
    uint i = gid.x;
    uint c = gid.y;
    uint s = gid.z;
    if (i >= d4 || c >= p.HC || s >= p.S) {
        return;
    }

    const device bfloat4* pe = reinterpret_cast<const device bfloat4*>(proj_emb + size_t(s) * size_t(p.D));
    size_t hc_off = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D);
    const device bfloat4* ph = reinterpret_cast<const device bfloat4*>(proj_hid + hc_off);
    device bfloat4* dst = reinterpret_cast<device bfloat4*>(out + hc_off);

    float4 sum = float4(pe[i]) + float4(ph[i]);
    dst[i] = bfloat4(bfloat(sum.x), bfloat(sum.y), bfloat(sum.z), bfloat(sum.w));
}

// ---------------------------------------------------------------------------
// 3. GPU-Side Token Slot Copy (`dst[dst_idx] = src[src_idx]`, zero CPU sync!)
//    Grid: (1, 1, 1), Threadgroup: (1, 1, 1).
// ---------------------------------------------------------------------------

struct PackTokParams {
    uint src_idx;
    uint dst_idx;
};

kernel void mtp_pack_token_native(
    const device uint* src [[buffer(0)]],
    device int* dst [[buffer(1)]],
    constant PackTokParams& p [[buffer(2)]]
) {
    dst[p.dst_idx] = int(src[p.src_idx]);
}

// ---------------------------------------------------------------------------
// 4. Fast Vectorized BF16 Slice Copy (`count_b4` bfloat4 elements)
//    Used to copy `h_stream` rows across steps without host sync.
//    Grid: (count_b4, 1, 1), Threadgroup: (min(count_b4, 256), 1, 1).
// ---------------------------------------------------------------------------

struct CopySliceParams {
    uint src_b4_off;
    uint dst_b4_off;
    uint count_b4;
};

kernel void mtp_copy_bf16_slice_native(
    const device ushort4* src [[buffer(0)]],
    device ushort4* dst [[buffer(1)]],
    constant CopySliceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count_b4) {
        return;
    }
    dst[p.dst_b4_off + gid] = src[p.src_b4_off + gid];
}

// ---------------------------------------------------------------------------
// 5. Gated DeltaNet Conv1d State Rollback on Partial Speculative Accept
//    Reconstructs `out_conv[keep, conv_dim]` as the trailing `keep` rows of
//    `concat(prev_conv[keep, conv_dim], saved_proj[0..accepted, 0..conv_dim])`.
//    Grid: (conv_dim, 1, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

struct ConvRollbackParams {
    uint conv_dim;
    uint in_stride;
    uint keep;
    uint accepted; // 1..=K (number of verified tokens committed, including bonus token)
};

kernel void gdn_conv_state_rollback_native(
    const device bfloat* prev_conv [[buffer(0)]],
    const device bfloat* saved_proj [[buffer(1)]],
    device bfloat* out_conv [[buffer(2)]],
    constant ConvRollbackParams& p [[buffer(3)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.conv_dim) {
        return;
    }
    for (uint k = 0; k < p.keep; ++k) {
        int t_src = int(p.accepted) - int(p.keep) + int(k);
        bfloat v = (t_src < 0)
            ? prev_conv[size_t(t_src + int(p.keep)) * size_t(p.conv_dim) + ch]
            : saved_proj[size_t(t_src) * size_t(p.in_stride) + ch];
        out_conv[size_t(k) * size_t(p.conv_dim) + ch] = v;
    }
}

// ---------------------------------------------------------------------------
// 6. Layer-2 PLE Conv1d + N-gram Tail Rollback on Partial Speculative Accept
//    Grid: (dim, 1, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

struct PleRollbackParams {
    uint dim;      // HC * D = 8192
    uint conv_keep;// (conv_k - 1) * dilation = 9
    uint tail_len; // ngram_size - 1 = 2
    uint accepted; // 1..=K
};

kernel void ple_state_rollback_native(
    const device bfloat* prev_conv [[buffer(0)]],
    const device bfloat* saved_conv_in [[buffer(1)]],
    device bfloat* out_conv [[buffer(2)]],
    const device int* prev_tail [[buffer(3)]],
    const device int* verify_ids [[buffer(4)]],
    device int* out_tail [[buffer(5)]],
    constant PleRollbackParams& p [[buffer(6)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch < p.tail_len) {
        int t_src = int(p.accepted) - int(p.tail_len) + int(ch);
        out_tail[ch] = (t_src < 0)
            ? prev_tail[t_src + int(p.tail_len)]
            : verify_ids[t_src];
    }
    if (ch >= p.dim) {
        return;
    }
    for (uint k = 0; k < p.conv_keep; ++k) {
        int t_src = int(p.accepted) - int(p.conv_keep) + int(k);
        bfloat v = (t_src < 0)
            ? prev_conv[size_t(t_src + int(p.conv_keep)) * size_t(p.dim) + ch]
            : saved_conv_in[size_t(t_src) * size_t(p.dim) + ch];
        out_conv[size_t(k) * size_t(p.dim) + ch] = v;
    }
}

// ---------------------------------------------------------------------------
// 7 & 8. Indirect Pointer-Table Batched Gather / Scatter of Per-Slot `last_h` Rows
//    Grid: (row_b4, num_slots, 1), Threadgroup: (min(row_b4, 256), 1, 1).
// ---------------------------------------------------------------------------

struct LastHSlotDesc {
    device ushort4* ptr;
    uint row_idx;
    uint _pad;
};

struct BatchedRowCopyParams {
    uint num_slots;
    uint row_b4;
};

kernel void mtp_gather_bf16_rows_batched_native(
    const device LastHSlotDesc* slots [[buffer(0)]],
    device ushort4* dst [[buffer(1)]],
    constant BatchedRowCopyParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint s = gid.y;
    if (i >= p.row_b4 || s >= p.num_slots) {
        return;
    }
    const device ushort4* src = slots[s].ptr;
    dst[size_t(s) * size_t(p.row_b4) + i] = src[i];
}

kernel void mtp_scatter_bf16_rows_batched_native(
    const device ushort4* src [[buffer(0)]],
    const device LastHSlotDesc* slots [[buffer(1)]],
    constant BatchedRowCopyParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint s = gid.y;
    if (i >= p.row_b4 || s >= p.num_slots) {
        return;
    }
    LastHSlotDesc desc = slots[s];
    desc.ptr[i] = src[size_t(desc.row_idx) * size_t(p.row_b4) + i];
}

// ---------------------------------------------------------------------------
// 9 & 10. Indexed-Row GDN Conv1d & PLE State Commit/Rollback (`clade:DES-476` P3)
//         Reconstructs trailing state windows along `tree.accepted_rows[0..tree.accepted_len]`.
// ---------------------------------------------------------------------------

struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};

kernel void gdn_conv_state_rollback_rows_native(
    const device bfloat* prev_conv [[buffer(0)]],
    const device bfloat* saved_proj [[buffer(1)]],
    device bfloat* out_conv [[buffer(2)]],
    constant ConvRollbackParams& p [[buffer(3)]],
    constant SpecTreeMetaW8& tree [[buffer(4)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.conv_dim) {
        return;
    }
    uint acc = tree.accepted_len;
    for (uint k = 0u; k < p.keep; ++k) {
        int t_src = int(acc) - int(p.keep) + int(k);
        bfloat v = (t_src < 0)
            ? prev_conv[size_t(t_src + int(p.keep)) * size_t(p.conv_dim) + ch]
            : saved_proj[size_t(tree.accepted_rows[t_src]) * size_t(p.in_stride) + ch];
        out_conv[size_t(k) * size_t(p.conv_dim) + ch] = v;
    }
}

kernel void ple_state_rollback_rows_native(
    const device bfloat* prev_conv [[buffer(0)]],
    const device bfloat* saved_conv_in [[buffer(1)]],
    device bfloat* out_conv [[buffer(2)]],
    const device int* prev_tail [[buffer(3)]],
    const device int* verify_ids [[buffer(4)]],
    device int* out_tail [[buffer(5)]],
    constant PleRollbackParams& p [[buffer(6)]],
    constant SpecTreeMetaW8& tree [[buffer(7)]],
    uint ch [[thread_position_in_grid]]
) {
    uint acc = tree.accepted_len;
    if (ch < p.tail_len) {
        int t_src = int(acc) - int(p.tail_len) + int(ch);
        out_tail[ch] = (t_src < 0)
            ? prev_tail[t_src + int(p.tail_len)]
            : verify_ids[tree.accepted_rows[t_src]];
    }
    if (ch >= p.dim) {
        return;
    }
    for (uint k = 0u; k < p.conv_keep; ++k) {
        int t_src = int(acc) - int(p.conv_keep) + int(k);
        bfloat v = (t_src < 0)
            ? prev_conv[size_t(t_src + int(p.conv_keep)) * size_t(p.dim) + ch]
            : saved_conv_in[size_t(tree.accepted_rows[t_src]) * size_t(p.dim) + ch];
        out_conv[size_t(k) * size_t(p.dim) + ch] = v;
    }
}
