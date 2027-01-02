#include <metal_stdlib>
using namespace metal;

// Extended zero-fallback PrimOps Metal 2/3/4 kernels (`clade:DES-545` §2.4, `clade:PLAN-125`
// PR-3.1). ABI-identical to `cuda/prim_ops_ext.cu`.

struct StridedCopyParams {
    uint numel;
    uint rank;
    uint offset;
    uint _pad;
    uint shape[8];
    uint strides[8];
};

struct ExtCatSliceParams {
    uint outer;
    uint src_dim;
    uint dst_dim;
    uint dst_offset;
    uint inner;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ExtTriMaskParams {
    uint batches;
    uint rows;
    uint cols;
    int diagonal;
    uint lower;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ExtCumsumParams {
    uint outer;
    uint len;
    uint inner;
    uint _pad;
};

struct ExtTopkParams {
    uint outer;
    uint len;
    uint inner;
    uint k;
    uint largest;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ExtScatterNdParams {
    uint outer;
    uint dst_dim;
    uint idx_dim;
    uint inner;
    uint accumulate;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ExtPool2dParams {
    uint n;
    uint c;
    uint h;
    uint w;
    uint oh;
    uint ow;
    uint kh;
    uint kw;
    uint sh;
    uint sw;
    uint ph;
    uint pw;
};

struct ExtGridSampleParams {
    uint n;
    uint c;
    uint ih;
    uint iw;
    uint oh;
    uint ow;
    uint align_corners;
    uint compute_d_input;
};

struct ExtIm2Col3dParams {
    uint batch;
    uint c_in;
    uint d_in;
    uint h_in;
    uint w_in;
    uint kd;
    uint kh;
    uint kw;
    uint d_out;
    uint h_out;
    uint w_out;
    uint sd;
    uint sh;
    uint sw;
    uint pd;
    uint ph;
    uint pw;
    uint dd;
    uint dh;
    uint dw;
};

struct ExtFftParams {
    uint rows;
    uint n;
    uint freq_bins;
    uint _pad;
};

struct ExtStftFrameParams {
    uint batch;
    uint sig_len;
    uint frames;
    uint n_fft;
    uint hop_length;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static inline void ext_atomic_add_f32(device atomic_uint* addr, float val) {
    uint old_bits = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        uint new_bits = as_type<uint>(as_type<float>(old_bits) + val);
        if (atomic_compare_exchange_weak_explicit(
                addr, &old_bits, new_bits, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

kernel void prim_strided_copy_u16(
    device const ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant StridedCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.numel) return;
    uint rem = gid;
    ulong off = p.offset;
    for (int d = int(p.rank) - 1; d >= 0; --d) {
        uint dim = p.shape[d];
        uint coord = rem % dim;
        rem /= dim;
        off += ulong(coord) * p.strides[d];
    }
    dst[gid] = src[off];
}

kernel void prim_strided_copy_i32(
    device const int* src [[buffer(0)]],
    device int* dst [[buffer(1)]],
    constant StridedCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.numel) return;
    uint rem = gid;
    ulong off = p.offset;
    for (int d = int(p.rank) - 1; d >= 0; --d) {
        uint dim = p.shape[d];
        uint coord = rem % dim;
        rem /= dim;
        off += ulong(coord) * p.strides[d];
    }
    dst[gid] = src[off];
}

kernel void prim_cat_slice_i32(
    device const int* src [[buffer(0)]],
    device int* dst [[buffer(1)]],
    constant ExtCatSliceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.outer) * ulong(p.src_dim) * ulong(p.inner);
    if (ulong(gid) >= total) return;
    uint i = gid % p.inner;
    uint tmp = gid / p.inner;
    uint a = tmp % p.src_dim;
    uint o = tmp / p.src_dim;
    ulong dst_idx = (ulong(o) * p.dst_dim + (p.dst_offset + a)) * p.inner + i;
    dst[dst_idx] = src[gid];
}

kernel void prim_cat_slice_u16(
    device const ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant ExtCatSliceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.outer) * ulong(p.src_dim) * ulong(p.inner);
    if (ulong(gid) >= total) return;
    uint i = gid % p.inner;
    uint tmp = gid / p.inner;
    uint a = tmp % p.src_dim;
    uint o = tmp / p.src_dim;
    ulong dst_idx = (ulong(o) * p.dst_dim + (p.dst_offset + a)) * p.inner + i;
    dst[dst_idx] = src[gid];
}

kernel void prim_triangular_mask_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ExtTriMaskParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batches * p.rows * p.cols;
    if (gid >= total) return;
    uint c = gid % p.cols;
    uint r = (gid / p.cols) % p.rows;
    long diff = long(c) - long(r);
    bool keep = (p.lower != 0u) ? (diff <= long(p.diagonal)) : (diff >= long(p.diagonal));
    dst[gid] = keep ? src[gid] : 0.0f;
}

kernel void prim_cast_f32_to_i32(
    device const float* src [[buffer(0)]],
    device int* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = int(src[gid]);
}

kernel void prim_cast_i32_to_f32(
    device const int* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = float(src[gid]);
}

kernel void prim_cumsum_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ExtCumsumParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint lanes = p.outer * p.inner;
    if (gid >= lanes) return;
    uint o = gid / p.inner;
    uint i = gid % p.inner;
    ulong base = ulong(o) * p.len * p.inner + i;
    float acc = 0.0f;
    for (uint r = 0u; r < p.len; ++r) {
        ulong idx = base + ulong(r) * p.inner;
        acc += src[idx];
        dst[idx] = acc;
    }
}

kernel void prim_topk_f32(
    device const float* src [[buffer(0)]],
    device float* out_vals [[buffer(1)]],
    device int* out_idxs [[buffer(2)]],
    constant ExtTopkParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint lanes = p.outer * p.inner;
    if (gid >= lanes) return;
    uint o = gid / p.inner;
    uint i = gid % p.inner;
    ulong src_base = ulong(o) * p.len * p.inner + i;
    ulong dst_base = ulong(o) * p.k * p.inner + i;

    uint prev_key = 0u;
    uint prev_idx = 0u;
    bool has_prev = false;

    for (uint slot = 0u; slot < p.k; ++slot) {
        float best_val = 0.0f;
        uint best_key = 0u;
        uint best_idx = 0u;
        bool found = false;
        for (uint r = 0u; r < p.len; ++r) {
            float v = src[src_base + ulong(r) * p.inner];
            uint bits = as_type<uint>(v);
            uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (has_prev) {
                if (p.largest != 0u) {
                    if (key > prev_key || (key == prev_key && r <= prev_idx)) continue;
                } else {
                    if (key < prev_key || (key == prev_key && r <= prev_idx)) continue;
                }
            }
            bool better = !found;
            if (found) {
                if (p.largest != 0u) {
                    better = (key > best_key) || (key == best_key && r < best_idx);
                } else {
                    better = (key < best_key) || (key == best_key && r < best_idx);
                }
            }
            if (better) {
                best_val = v;
                best_key = key;
                best_idx = r;
                found = true;
            }
        }
        ulong out_pos = dst_base + ulong(slot) * p.inner;
        out_vals[out_pos] = best_val;
        out_idxs[out_pos] = int(best_idx);
        prev_key = best_key;
        prev_idx = best_idx;
        has_prev = true;
    }
}

static inline uint topk_sort_key_f32(float v, uint largest) {
    uint bits = as_type<uint>(v);
    uint ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (largest != 0u) ? ~ordered : ordered;
}

static inline bool topk_pair_less(uint key_a, uint idx_a, uint key_b, uint idx_b) {
    return (key_a < key_b) || (key_a == key_b && idx_a < idx_b);
}

kernel void prim_topk_row_f32(
    device const float* src [[buffer(0)]],
    device float* out_vals [[buffer(1)]],
    device int* out_idxs [[buffer(2)]],
    constant ExtTopkParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.outer || p.k == 0u || p.k > 256u) return;

    uint lane = tid & 31u;
    uint warp = tid >> 5;
    ulong src_base = ulong(row) * p.len;
    ulong dst_base = ulong(row) * p.k;
    device const float* src_row = src + src_base;

    threadgroup atomic_uint hist[2048];
    threadgroup uint warp_totals[8];
    threadgroup uint s_keys[256];
    threadgroup uint s_idxs[256];
    threadgroup uint s_chosen_bin;
    threadgroup uint s_chosen_before;
    threadgroup atomic_uint s_less_pos;
    threadgroup uint s_tie_collected;

    uint prefix_val = 0u;
    uint prefix_mask = 0u;
    uint rem_k = p.k;

    const uint shifts[3] = {21u, 10u, 0u};
    const uint bin_counts[3] = {2048u, 2048u, 1024u};

    for (uint pass = 0u; pass < 3u; ++pass) {
        uint shift = shifts[pass];
        uint bins = bin_counts[pass];
        uint digit_mask = bins - 1u;
        uint chunk = bins >> 8;

        for (uint b = tid; b < bins; b += 256u) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = tid; r < p.len; r += 256u) {
            uint sk = topk_sort_key_f32(src_row[r], p.largest);
            if ((sk & prefix_mask) == prefix_val) {
                atomic_fetch_add_explicit(&hist[(sk >> shift) & digit_mask], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_sum = 0u;
        uint b_start = tid * chunk;
        for (uint j = 0u; j < chunk; ++j) {
            local_sum += atomic_load_explicit(&hist[b_start + j], memory_order_relaxed);
        }
        uint val = simd_prefix_inclusive_sum(local_sum);
        if (lane == 31u) {
            warp_totals[warp] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp == 0u) {
            uint wt = (lane < 8u) ? warp_totals[lane] : 0u;
            uint pref = simd_prefix_inclusive_sum(wt);
            if (lane < 8u) {
                warp_totals[lane] = pref;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint warp_base = (warp > 0u) ? warp_totals[warp - 1u] : 0u;
        uint chunk_end = val + warp_base;
        uint chunk_start = chunk_end - local_sum;

        if (chunk_start < rem_k && rem_k <= chunk_end) {
            uint acc = chunk_start;
            for (uint j = 0u; j < chunk; ++j) {
                uint b = b_start + j;
                uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem_k) {
                    s_chosen_bin = b;
                    s_chosen_before = acc;
                    break;
                }
                acc += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        rem_k -= s_chosen_before;
        prefix_val |= (s_chosen_bin << shift);
        prefix_mask |= (digit_mask << shift);
    }

    uint threshold_key = prefix_val;
    uint n_lt = p.k - rem_k;

    s_keys[tid] = 0xFFFFFFFFu;
    s_idxs[tid] = 0xFFFFFFFFu;
    if (tid == 0u) {
        atomic_store_explicit(&s_less_pos, 0u, memory_order_relaxed);
        s_tie_collected = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < p.len; base += 256u) {
        uint r = base + tid;
        uint is_tie = 0u;
        if (r < p.len) {
            uint sk = topk_sort_key_f32(src_row[r], p.largest);
            if (sk < threshold_key) {
                uint slot = atomic_fetch_add_explicit(&s_less_pos, 1u, memory_order_relaxed);
                if (slot < n_lt) {
                    s_keys[slot] = sk;
                    s_idxs[slot] = r;
                }
            } else if (sk == threshold_key && s_tie_collected < rem_k) {
                is_tie = 1u;
            }
        }
        uint warp_ties = simd_sum(is_tie);
        if (lane == 0u) {
            warp_totals[warp] = warp_ties;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            uint wt = (lane < 8u) ? warp_totals[lane] : 0u;
            uint pref = simd_prefix_inclusive_sum(wt);
            if (lane < 8u) {
                warp_totals[lane] = pref;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp_totals[7] != 0u) {
            uint in_warp = simd_prefix_exclusive_sum(is_tie);
            uint warp_base = (warp > 0u) ? warp_totals[warp - 1u] : 0u;
            uint cur_collected = s_tie_collected;
            if (is_tie != 0u) {
                uint tie_rank = cur_collected + warp_base + in_warp;
                if (tie_rank < rem_k) {
                    s_keys[n_lt + tie_rank] = threshold_key;
                    s_idxs[n_lt + tie_rank] = r;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                s_tie_collected = cur_collected + warp_totals[7];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 2u; size <= 256u; size <<= 1) {
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            uint partner = tid ^ stride;
            if (partner > tid) {
                bool ascending = ((tid & size) == 0u);
                uint ka = s_keys[tid];
                uint ia = s_idxs[tid];
                uint kb = s_keys[partner];
                uint ib = s_idxs[partner];
                bool a_lt_b = topk_pair_less(ka, ia, kb, ib);
                if (ascending ? !a_lt_b : a_lt_b) {
                    s_keys[tid] = kb;
                    s_idxs[tid] = ib;
                    s_keys[partner] = ka;
                    s_idxs[partner] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < p.k) {
        uint win_idx = s_idxs[tid];
        out_vals[dst_base + tid] = src_row[win_idx];
        out_idxs[dst_base + tid] = int(win_idx);
    }
}

kernel void prim_scatter_add_nd_f32(
    device const float* src [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device atomic_uint* dst [[buffer(2)]],
    constant ExtScatterNdParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.outer * p.idx_dim * p.inner;
    if (gid >= total) return;
    uint i = gid % p.inner;
    uint tmp = gid / p.inner;
    uint o = tmp / p.idx_dim;
    int d_idx = indices[gid];
    if (d_idx < 0 || uint(d_idx) >= p.dst_dim) return;
    ulong dst_pos = (ulong(o) * p.dst_dim + uint(d_idx)) * p.inner + i;
    float val = src[gid];
    if (p.accumulate != 0u) {
        ext_atomic_add_f32(dst + dst_pos, val);
    } else {
        atomic_store_explicit(dst + dst_pos, as_type<uint>(val), memory_order_relaxed);
    }
}

kernel void prim_max_pool2d_fwd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device int* argmax_idx [[buffer(2)]],
    constant ExtPool2dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.n * p.c * p.oh * p.ow;
    if (gid >= total) return;
    uint ox = gid % p.ow;
    uint tmp1 = gid / p.ow;
    uint oy = tmp1 % p.oh;
    uint nc = tmp1 / p.oh;
    ulong in_base = ulong(nc) * p.h * p.w;

    float best = -INFINITY;
    int best_i = -1;
    bool has_best = false;
    for (uint ky = 0u; ky < p.kh; ++ky) {
        int iy = int(oy * p.sh + ky) - int(p.ph);
        if (iy < 0 || uint(iy) >= p.h) continue;
        for (uint kx = 0u; kx < p.kw; ++kx) {
            int ix = int(ox * p.sw + kx) - int(p.pw);
            if (ix < 0 || uint(ix) >= p.w) continue;
            ulong idx = in_base + ulong(uint(iy)) * p.w + uint(ix);
            float v = src[idx];
            if (!has_best || v > best) {
                best = v;
                best_i = int(idx);
                has_best = true;
            }
        }
    }
    dst[gid] = best;
    argmax_idx[gid] = best_i;
}

kernel void prim_max_pool2d_bwd_f32(
    device const float* g_out [[buffer(0)]],
    device const int* argmax_idx [[buffer(1)]],
    device atomic_uint* dx [[buffer(2)]],
    constant uint& out_numel [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= out_numel) return;
    int idx = argmax_idx[gid];
    if (idx >= 0) {
        ext_atomic_add_f32(dx + idx, g_out[gid]);
    }
}

kernel void prim_avg_pool2d_fwd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ExtPool2dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.n * p.c * p.oh * p.ow;
    if (gid >= total) return;
    uint ox = gid % p.ow;
    uint tmp1 = gid / p.ow;
    uint oy = tmp1 % p.oh;
    uint nc = tmp1 / p.oh;
    uint in_base = nc * p.h * p.w;

    float sum = 0.0f;
    for (uint ky = 0u; ky < p.kh; ++ky) {
        int iy = int(oy * p.sh + ky) - int(p.ph);
        if (iy < 0 || uint(iy) >= p.h) continue;
        for (uint kx = 0u; kx < p.kw; ++kx) {
            int ix = int(ox * p.sw + kx) - int(p.pw);
            if (ix < 0 || uint(ix) >= p.w) continue;
            sum += src[in_base + uint(iy) * p.w + uint(ix)];
        }
    }
    dst[gid] = sum / float(p.kh * p.kw);
}

kernel void prim_avg_pool2d_bwd_f32(
    device const float* g_out [[buffer(0)]],
    device atomic_uint* dx [[buffer(1)]],
    constant ExtPool2dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.n * p.c * p.oh * p.ow;
    if (gid >= total) return;
    uint ox = gid % p.ow;
    uint tmp1 = gid / p.ow;
    uint oy = tmp1 % p.oh;
    uint nc = tmp1 / p.oh;
    uint in_base = nc * p.h * p.w;
    float share = g_out[gid] / float(p.kh * p.kw);

    for (uint ky = 0u; ky < p.kh; ++ky) {
        int iy = int(oy * p.sh + ky) - int(p.ph);
        if (iy < 0 || uint(iy) >= p.h) continue;
        for (uint kx = 0u; kx < p.kw; ++kx) {
            int ix = int(ox * p.sw + kx) - int(p.pw);
            if (ix < 0 || uint(ix) >= p.w) continue;
            ext_atomic_add_f32(dx + in_base + uint(iy) * p.w + uint(ix), share);
        }
    }
}

kernel void prim_adaptive_avg_pool2d_fwd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ExtPool2dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.n * p.c * p.oh * p.ow;
    if (gid >= total) return;
    uint ox = gid % p.ow;
    uint tmp1 = gid / p.ow;
    uint oy = tmp1 % p.oh;
    uint nc = tmp1 / p.oh;
    uint in_base = nc * p.h * p.w;

    uint y0 = (oy * p.h) / p.oh;
    uint y1 = ((oy + 1u) * p.h + p.oh - 1u) / p.oh;
    uint x0 = (ox * p.w) / p.ow;
    uint x1 = ((ox + 1u) * p.w + p.ow - 1u) / p.ow;
    float sum = 0.0f;
    for (uint iy = y0; iy < y1; ++iy) {
        for (uint ix = x0; ix < x1; ++ix) {
            sum += src[in_base + iy * p.w + ix];
        }
    }
    dst[gid] = sum / float((y1 - y0) * (x1 - x0));
}

kernel void prim_adaptive_avg_pool2d_bwd_f32(
    device const float* g_out [[buffer(0)]],
    device atomic_uint* dx [[buffer(1)]],
    constant ExtPool2dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.n * p.c * p.oh * p.ow;
    if (gid >= total) return;
    uint ox = gid % p.ow;
    uint tmp1 = gid / p.ow;
    uint oy = tmp1 % p.oh;
    uint nc = tmp1 / p.oh;
    uint in_base = nc * p.h * p.w;

    uint y0 = (oy * p.h) / p.oh;
    uint y1 = ((oy + 1u) * p.h + p.oh - 1u) / p.oh;
    uint x0 = (ox * p.w) / p.ow;
    uint x1 = ((ox + 1u) * p.w + p.ow - 1u) / p.ow;
    float share = g_out[gid] / float((y1 - y0) * (x1 - x0));
    for (uint iy = y0; iy < y1; ++iy) {
        for (uint ix = x0; ix < x1; ++ix) {
            ext_atomic_add_f32(dx + in_base + iy * p.w + ix, share);
        }
    }
}

kernel void prim_grid_sample_2d_fwd_f32(
    device const float* inp [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant ExtGridSampleParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.n * p.c * p.oh * p.ow;
    if (gid >= total) return;
    uint ox = gid % p.ow;
    uint tmp1 = gid / p.ow;
    uint oy = tmp1 % p.oh;
    uint tmp2 = tmp1 / p.oh;
    uint ch = tmp2 % p.c;
    uint b = tmp2 / p.c;

    uint g_off = ((b * p.oh + oy) * p.ow + ox) * 2u;
    float gx = grid[g_off];
    float gy = grid[g_off + 1u];
    float ix = (p.align_corners != 0u)
                   ? ((gx + 1.0f) * 0.5f * float(p.iw > 0u ? p.iw - 1u : 0u))
                   : ((gx + 1.0f) * 0.5f * float(p.iw) - 0.5f);
    float iy = (p.align_corners != 0u)
                   ? ((gy + 1.0f) * 0.5f * float(p.ih > 0u ? p.ih - 1u : 0u))
                   : ((gy + 1.0f) * 0.5f * float(p.ih) - 0.5f);
    int ix0 = int(floor(ix));
    int iy0 = int(floor(iy));
    int ix1 = ix0 + 1;
    int iy1 = iy0 + 1;
    float wx1 = ix - float(ix0);
    float wy1 = iy - float(iy0);
    float wx0 = 1.0f - wx1;
    float wy0 = 1.0f - wy1;
    uint in_base = (b * p.c + ch) * p.ih * p.iw;

    float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
    if (iy0 >= 0 && uint(iy0) < p.ih) {
        if (ix0 >= 0 && uint(ix0) < p.iw) v00 = inp[in_base + uint(iy0) * p.iw + uint(ix0)];
        if (ix1 >= 0 && uint(ix1) < p.iw) v01 = inp[in_base + uint(iy0) * p.iw + uint(ix1)];
    }
    if (iy1 >= 0 && uint(iy1) < p.ih) {
        if (ix0 >= 0 && uint(ix0) < p.iw) v10 = inp[in_base + uint(iy1) * p.iw + uint(ix0)];
        if (ix1 >= 0 && uint(ix1) < p.iw) v11 = inp[in_base + uint(iy1) * p.iw + uint(ix1)];
    }
    dst[gid] = wy0 * wx0 * v00 + wy0 * wx1 * v01 + wy1 * wx0 * v10 + wy1 * wx1 * v11;
}

kernel void prim_grid_sample_2d_bwd_f32(
    device const float* inp [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device const float* g_out [[buffer(2)]],
    device atomic_uint* d_inp [[buffer(3)]],
    device float* d_grid [[buffer(4)]],
    constant ExtGridSampleParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint pixels = p.n * p.oh * p.ow;
    if (gid >= pixels) return;
    uint ox = gid % p.ow;
    uint tmp1 = gid / p.ow;
    uint oy = tmp1 % p.oh;
    uint b = tmp1 / p.oh;

    uint g_off = gid * 2u;
    float gx = grid[g_off];
    float gy = grid[g_off + 1u];
    float mult_x = (p.align_corners != 0u) ? (0.5f * float(p.iw > 0u ? p.iw - 1u : 0u)) : (0.5f * float(p.iw));
    float mult_y = (p.align_corners != 0u) ? (0.5f * float(p.ih > 0u ? p.ih - 1u : 0u)) : (0.5f * float(p.ih));
    float ix = (p.align_corners != 0u) ? ((gx + 1.0f) * mult_x) : ((gx + 1.0f) * mult_x - 0.5f);
    float iy = (p.align_corners != 0u) ? ((gy + 1.0f) * mult_y) : ((gy + 1.0f) * mult_y - 0.5f);
    int ix0 = int(floor(ix));
    int iy0 = int(floor(iy));
    int ix1 = ix0 + 1;
    int iy1 = iy0 + 1;
    float wx1 = ix - float(ix0);
    float wy1 = iy - float(iy0);
    float wx0 = 1.0f - wx1;
    float wy0 = 1.0f - wy1;

    float gx_acc = 0.0f;
    float gy_acc = 0.0f;
    for (uint ch = 0u; ch < p.c; ++ch) {
        float go = g_out[((b * p.c + ch) * p.oh + oy) * p.ow + ox];
        uint in_base = (b * p.c + ch) * p.ih * p.iw;
        float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
        if (iy0 >= 0 && uint(iy0) < p.ih) {
            if (ix0 >= 0 && uint(ix0) < p.iw) {
                uint idx = in_base + uint(iy0) * p.iw + uint(ix0);
                if (p.compute_d_input != 0u) ext_atomic_add_f32(d_inp + idx, go * wy0 * wx0);
                v00 = inp[idx];
            }
            if (ix1 >= 0 && uint(ix1) < p.iw) {
                uint idx = in_base + uint(iy0) * p.iw + uint(ix1);
                if (p.compute_d_input != 0u) ext_atomic_add_f32(d_inp + idx, go * wy0 * wx1);
                v01 = inp[idx];
            }
        }
        if (iy1 >= 0 && uint(iy1) < p.ih) {
            if (ix0 >= 0 && uint(ix0) < p.iw) {
                uint idx = in_base + uint(iy1) * p.iw + uint(ix0);
                if (p.compute_d_input != 0u) ext_atomic_add_f32(d_inp + idx, go * wy1 * wx0);
                v10 = inp[idx];
            }
            if (ix1 >= 0 && uint(ix1) < p.iw) {
                uint idx = in_base + uint(iy1) * p.iw + uint(ix1);
                if (p.compute_d_input != 0u) ext_atomic_add_f32(d_inp + idx, go * wy1 * wx1);
                v11 = inp[idx];
            }
        }
        gx_acc += go * (wy0 * (v01 - v00) + wy1 * (v11 - v10));
        gy_acc += go * (wx0 * (v10 - v00) + wx1 * (v11 - v01));
    }
    d_grid[g_off] = gx_acc * mult_x;
    d_grid[g_off + 1u] = gy_acc * mult_y;
}

kernel void prim_im2col_3d_f32(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant ExtIm2Col3dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint k_vol = p.kd * p.kh * p.kw;
    uint out_vol = p.d_out * p.h_out * p.w_out;
    uint total = p.batch * p.c_in * k_vol * out_vol;
    if (gid >= total) return;

    uint o_flat = gid % out_vol;
    uint tmp1 = gid / out_vol;
    uint k_flat = tmp1 % k_vol;
    uint tmp2 = tmp1 / k_vol;
    uint ch = tmp2 % p.c_in;
    uint b = tmp2 / p.c_in;

    uint ow = o_flat % p.w_out;
    uint oh = (o_flat / p.w_out) % p.h_out;
    uint od = o_flat / (p.h_out * p.w_out);

    uint kw = k_flat % p.kw;
    uint kh = (k_flat / p.kw) % p.kh;
    uint kd = k_flat / (p.kh * p.kw);

    int id = int(od * p.sd + kd * p.dd) - int(p.pd);
    int ih = int(oh * p.sh + kh * p.dh) - int(p.ph);
    int iw = int(ow * p.sw + kw * p.dw) - int(p.pw);

    float val = 0.0f;
    if (id >= 0 && uint(id) < p.d_in &&
        ih >= 0 && uint(ih) < p.h_in &&
        iw >= 0 && uint(iw) < p.w_in) {
        ulong x_idx = (((ulong(b) * p.c_in + ch) * p.d_in + uint(id)) * p.h_in + uint(ih)) * p.w_in + uint(iw);
        val = x[x_idx];
    }
    col[gid] = val;
}

kernel void prim_col2im_3d_f32(
    device const float* col [[buffer(0)]],
    device atomic_uint* dx [[buffer(1)]],
    constant ExtIm2Col3dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint k_vol = p.kd * p.kh * p.kw;
    uint out_vol = p.d_out * p.h_out * p.w_out;
    uint total = p.batch * p.c_in * k_vol * out_vol;
    if (gid >= total) return;

    uint o_flat = gid % out_vol;
    uint tmp1 = gid / out_vol;
    uint k_flat = tmp1 % k_vol;
    uint tmp2 = tmp1 / k_vol;
    uint ch = tmp2 % p.c_in;
    uint b = tmp2 / p.c_in;

    uint ow = o_flat % p.w_out;
    uint oh = (o_flat / p.w_out) % p.h_out;
    uint od = o_flat / (p.h_out * p.w_out);

    uint kw = k_flat % p.kw;
    uint kh = (k_flat / p.kw) % p.kh;
    uint kd = k_flat / (p.kh * p.kw);

    int id = int(od * p.sd + kd * p.dd) - int(p.pd);
    int ih = int(oh * p.sh + kh * p.dh) - int(p.ph);
    int iw = int(ow * p.sw + kw * p.dw) - int(p.pw);

    if (id >= 0 && uint(id) < p.d_in &&
        ih >= 0 && uint(ih) < p.h_in &&
        iw >= 0 && uint(iw) < p.w_in) {
        ulong x_idx = (((ulong(b) * p.c_in + ch) * p.d_in + uint(id)) * p.h_in + uint(ih)) * p.w_in + uint(iw);
        ext_atomic_add_f32(dx + x_idx, col[gid]);
    }
}

kernel void prim_rfft_1d_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ExtFftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.rows * p.freq_bins;
    if (gid >= total) return;
    uint k = gid % p.freq_bins;
    uint row = gid / p.freq_bins;
    ulong in_base = ulong(row) * p.n;
    float re = 0.0f;
    float im = 0.0f;
    for (uint j = 0u; j < p.n; ++j) {
        float x = src[in_base + j];
        uint kj = uint((ulong(k) * ulong(j)) % ulong(p.n));
        float ang = -6.28318530717958647692f * float(kj) / float(p.n);
        re += x * cos(ang);
        im += x * sin(ang);
    }
    ulong dst_off = ulong(gid) * 2u;
    dst[dst_off] = re;
    dst[dst_off + 1u] = im;
}

kernel void prim_irfft_1d_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ExtFftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.rows * p.n;
    if (gid >= total) return;
    uint j = gid % p.n;
    uint row = gid / p.n;
    ulong in_base = ulong(row) * p.freq_bins * 2u;
    bool even_n = (p.n % 2u) == 0u;
    float acc = src[in_base];
    for (uint k = 1u; k < p.freq_bins; ++k) {
        float re = src[in_base + ulong(k) * 2u];
        float im = (even_n && k == p.freq_bins - 1u) ? 0.0f : src[in_base + ulong(k) * 2u + 1u];
        uint kj = uint((ulong(k) * ulong(j)) % ulong(p.n));
        float ang = 6.28318530717958647692f * float(kj) / float(p.n);
        float term = re * cos(ang) - im * sin(ang);
        float mult = (even_n && k == p.freq_bins - 1u) ? 1.0f : 2.0f;
        acc += mult * term;
    }
    dst[gid] = acc / float(p.n);
}

kernel void prim_stft_frame_f32(
    device const float* sig [[buffer(0)]],
    device const float* win [[buffer(1)]],
    device float* frames_out [[buffer(2)]],
    constant ExtStftFrameParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.frames * p.n_fft;
    if (gid >= total) return;
    uint j = gid % p.n_fft;
    uint tmp = gid / p.n_fft;
    uint f = tmp % p.frames;
    uint b = tmp / p.frames;
    uint pos = f * p.hop_length + j;
    float s = (pos < p.sig_len) ? sig[ulong(b) * p.sig_len + pos] : 0.0f;
    frames_out[gid] = s * win[j];
}

kernel void prim_overlap_add_1d_f32(
    device const float* frame_grads [[buffer(0)]],
    device const float* win [[buffer(1)]],
    device atomic_uint* dx [[buffer(2)]],
    constant ExtStftFrameParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.frames * p.n_fft;
    if (gid >= total) return;
    uint j = gid % p.n_fft;
    uint tmp = gid / p.n_fft;
    uint f = tmp % p.frames;
    uint b = tmp / p.frames;
    uint pos = f * p.hop_length + j;
    if (pos < p.sig_len) {
        ext_atomic_add_f32(dx + ulong(b) * p.sig_len + pos, frame_grads[gid] * win[j]);
    }
}
