// Extended zero-fallback PrimOps CUDA kernel bundle for `tensa-tensor` (`clade:DES-545` §2.4,
// `clade:PLAN-125` PR-3.1). ABI-identical to `shaders/prim_ops_ext.metal`.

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

TENSA_KERNEL prim_strided_copy_u16(
    TENSA_GRID_PARAM,
    const ushort* src,
    ushort* dst,
    const StridedCopyParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.numel) return;
    uint rem = gid;
    ulong off = p.offset;
    for (int d = static_cast<int>(p.rank) - 1; d >= 0; --d) {
        const uint dim = p.shape[d];
        const uint coord = rem % dim;
        rem /= dim;
        off += static_cast<ulong>(coord) * p.strides[d];
    }
    dst[gid] = __ldg(src + off);
}

TENSA_KERNEL prim_strided_copy_i32(
    TENSA_GRID_PARAM,
    const int* src,
    int* dst,
    const StridedCopyParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.numel) return;
    uint rem = gid;
    ulong off = p.offset;
    for (int d = static_cast<int>(p.rank) - 1; d >= 0; --d) {
        const uint dim = p.shape[d];
        const uint coord = rem % dim;
        rem /= dim;
        off += static_cast<ulong>(coord) * p.strides[d];
    }
    dst[gid] = __ldg(src + off);
}

TENSA_KERNEL prim_cat_slice_i32(
    TENSA_GRID_PARAM,
    const int* src,
    int* dst,
    const ExtCatSliceParams p
) {
    const ulong total = static_cast<ulong>(p.outer) * p.src_dim * p.inner;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;
    const uint i = static_cast<uint>(gid % p.inner);
    const ulong tmp = gid / p.inner;
    const uint a = static_cast<uint>(tmp % p.src_dim);
    const uint o = static_cast<uint>(tmp / p.src_dim);
    const ulong dst_idx = (static_cast<ulong>(o) * p.dst_dim + (p.dst_offset + a)) * p.inner + i;
    dst[dst_idx] = __ldg(src + gid);
}

TENSA_KERNEL prim_cat_slice_u16(
    TENSA_GRID_PARAM,
    const unsigned short* src,
    unsigned short* dst,
    const ExtCatSliceParams p
) {
    const ulong total = static_cast<ulong>(p.outer) * p.src_dim * p.inner;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;
    const uint i = static_cast<uint>(gid % p.inner);
    const ulong tmp = gid / p.inner;
    const uint a = static_cast<uint>(tmp % p.src_dim);
    const uint o = static_cast<uint>(tmp / p.src_dim);
    const ulong dst_idx = (static_cast<ulong>(o) * p.dst_dim + (p.dst_offset + a)) * p.inner + i;
    dst[dst_idx] = __ldg(src + gid);
}

TENSA_KERNEL prim_triangular_mask_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const ExtTriMaskParams p
) {
    const uint total = p.batches * p.rows * p.cols;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint c = gid % p.cols;
    const uint r = (gid / p.cols) % p.rows;
    const long long diff = static_cast<long long>(c) - static_cast<long long>(r);
    const bool keep = (p.lower != 0u) ? (diff <= static_cast<long long>(p.diagonal))
                                      : (diff >= static_cast<long long>(p.diagonal));
    dst[gid] = keep ? __ldg(src + gid) : 0.0f;
}

TENSA_KERNEL prim_cast_f32_to_i32(
    TENSA_GRID_PARAM,
    const float* src,
    int* dst,
    const uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = static_cast<int>(__ldg(src + gid));
}

TENSA_KERNEL prim_cumsum_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const ExtCumsumParams p
) {
    const uint lanes = p.outer * p.inner;
    const uint gid = thread_position_in_grid().x;
    if (gid >= lanes) return;
    const uint o = gid / p.inner;
    const uint i = gid % p.inner;
    const ulong base = static_cast<ulong>(o) * p.len * p.inner + i;
    double acc = 0.0;
    for (uint r = 0u; r < p.len; ++r) {
        const ulong idx = base + static_cast<ulong>(r) * p.inner;
        acc += static_cast<double>(__ldg(src + idx));
        dst[idx] = static_cast<float>(acc);
    }
}

TENSA_KERNEL prim_topk_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* out_vals,
    int* out_idxs,
    const ExtTopkParams p
) {
    const uint lanes = p.outer * p.inner;
    const uint gid = thread_position_in_grid().x;
    if (gid >= lanes) return;
    const uint o = gid / p.inner;
    const uint i = gid % p.inner;
    const ulong src_base = static_cast<ulong>(o) * p.len * p.inner + i;
    const ulong dst_base = static_cast<ulong>(o) * p.k * p.inner + i;

    uint prev_key = 0u;
    uint prev_idx = 0u;
    bool has_prev = false;

    for (uint slot = 0u; slot < p.k; ++slot) {
        float best_val = 0.0f;
        uint best_key = 0u;
        uint best_idx = 0u;
        bool found = false;
        for (uint r = 0u; r < p.len; ++r) {
            const float v = __ldg(src + src_base + static_cast<ulong>(r) * p.inner);
            const uint bits = __float_as_uint(v);
            const uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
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
        const ulong out_pos = dst_base + static_cast<ulong>(slot) * p.inner;
        out_vals[out_pos] = best_val;
        out_idxs[out_pos] = static_cast<int>(best_idx);
        prev_key = best_key;
        prev_idx = best_idx;
        has_prev = true;
    }
}

TENSA_KERNEL prim_scatter_add_nd_f32(
    TENSA_GRID_PARAM,
    const float* src,
    const int* indices,
    float* dst,
    const ExtScatterNdParams p
) {
    const uint total = p.outer * p.idx_dim * p.inner;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint i = gid % p.inner;
    const uint tmp = gid / p.inner;
    const uint o = tmp / p.idx_dim;
    const int d_idx = __ldg(indices + gid);
    if (d_idx < 0 || static_cast<uint>(d_idx) >= p.dst_dim) return;
    const ulong dst_pos =
        (static_cast<ulong>(o) * p.dst_dim + static_cast<uint>(d_idx)) * p.inner + i;
    const float val = __ldg(src + gid);
    if (p.accumulate != 0u) {
        atomicAdd(dst + dst_pos, val);
    } else {
        dst[dst_pos] = val;
    }
}

TENSA_KERNEL prim_max_pool2d_fwd_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    int* argmax_idx,
    const ExtPool2dParams p
) {
    const uint total = p.n * p.c * p.oh * p.ow;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint ox = gid % p.ow;
    const uint tmp1 = gid / p.ow;
    const uint oy = tmp1 % p.oh;
    const uint nc = tmp1 / p.oh;
    const ulong in_base = static_cast<ulong>(nc) * p.h * p.w;

    float best = -INFINITY;
    int best_i = -1;
    bool has_best = false;
    for (uint ky = 0u; ky < p.kh; ++ky) {
        const int iy = static_cast<int>(oy * p.sh + ky) - static_cast<int>(p.ph);
        if (iy < 0 || static_cast<uint>(iy) >= p.h) continue;
        for (uint kx = 0u; kx < p.kw; ++kx) {
            const int ix = static_cast<int>(ox * p.sw + kx) - static_cast<int>(p.pw);
            if (ix < 0 || static_cast<uint>(ix) >= p.w) continue;
            const ulong idx = in_base + static_cast<ulong>(static_cast<uint>(iy)) * p.w + static_cast<uint>(ix);
            const float v = __ldg(src + idx);
            if (!has_best || v > best) {
                best = v;
                best_i = static_cast<int>(idx);
                has_best = true;
            }
        }
    }
    dst[gid] = best;
    argmax_idx[gid] = best_i;
}

TENSA_KERNEL prim_max_pool2d_bwd_f32(
    TENSA_GRID_PARAM,
    const float* g_out,
    const int* argmax_idx,
    float* dx,
    const uint out_numel
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= out_numel) return;
    const int idx = __ldg(argmax_idx + gid);
    if (idx >= 0) {
        atomicAdd(dx + idx, __ldg(g_out + gid));
    }
}

TENSA_KERNEL prim_avg_pool2d_fwd_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const ExtPool2dParams p
) {
    const uint total = p.n * p.c * p.oh * p.ow;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint ox = gid % p.ow;
    const uint tmp1 = gid / p.ow;
    const uint oy = tmp1 % p.oh;
    const uint nc = tmp1 / p.oh;
    const uint in_base = nc * p.h * p.w;

    float sum = 0.0f;
    for (uint ky = 0u; ky < p.kh; ++ky) {
        const int iy = static_cast<int>(oy * p.sh + ky) - static_cast<int>(p.ph);
        if (iy < 0 || static_cast<uint>(iy) >= p.h) continue;
        for (uint kx = 0u; kx < p.kw; ++kx) {
            const int ix = static_cast<int>(ox * p.sw + kx) - static_cast<int>(p.pw);
            if (ix < 0 || static_cast<uint>(ix) >= p.w) continue;
            sum += __ldg(src + in_base + static_cast<uint>(iy) * p.w + static_cast<uint>(ix));
        }
    }
    dst[gid] = sum / static_cast<float>(p.kh * p.kw);
}

TENSA_KERNEL prim_avg_pool2d_bwd_f32(
    TENSA_GRID_PARAM,
    const float* g_out,
    float* dx,
    const ExtPool2dParams p
) {
    const uint total = p.n * p.c * p.oh * p.ow;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint ox = gid % p.ow;
    const uint tmp1 = gid / p.ow;
    const uint oy = tmp1 % p.oh;
    const uint nc = tmp1 / p.oh;
    const uint in_base = nc * p.h * p.w;
    const float share = __ldg(g_out + gid) / static_cast<float>(p.kh * p.kw);

    for (uint ky = 0u; ky < p.kh; ++ky) {
        const int iy = static_cast<int>(oy * p.sh + ky) - static_cast<int>(p.ph);
        if (iy < 0 || static_cast<uint>(iy) >= p.h) continue;
        for (uint kx = 0u; kx < p.kw; ++kx) {
            const int ix = static_cast<int>(ox * p.sw + kx) - static_cast<int>(p.pw);
            if (ix < 0 || static_cast<uint>(ix) >= p.w) continue;
            atomicAdd(dx + in_base + static_cast<uint>(iy) * p.w + static_cast<uint>(ix), share);
        }
    }
}

TENSA_KERNEL prim_adaptive_avg_pool2d_fwd_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const ExtPool2dParams p
) {
    const uint total = p.n * p.c * p.oh * p.ow;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint ox = gid % p.ow;
    const uint tmp1 = gid / p.ow;
    const uint oy = tmp1 % p.oh;
    const uint nc = tmp1 / p.oh;
    const uint in_base = nc * p.h * p.w;

    const uint y0 = (oy * p.h) / p.oh;
    const uint y1 = ((oy + 1u) * p.h + p.oh - 1u) / p.oh;
    const uint x0 = (ox * p.w) / p.ow;
    const uint x1 = ((ox + 1u) * p.w + p.ow - 1u) / p.ow;
    float sum = 0.0f;
    for (uint iy = y0; iy < y1; ++iy) {
        for (uint ix = x0; ix < x1; ++ix) {
            sum += __ldg(src + in_base + iy * p.w + ix);
        }
    }
    dst[gid] = sum / static_cast<float>((y1 - y0) * (x1 - x0));
}

TENSA_KERNEL prim_adaptive_avg_pool2d_bwd_f32(
    TENSA_GRID_PARAM,
    const float* g_out,
    float* dx,
    const ExtPool2dParams p
) {
    const uint total = p.n * p.c * p.oh * p.ow;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint ox = gid % p.ow;
    const uint tmp1 = gid / p.ow;
    const uint oy = tmp1 % p.oh;
    const uint nc = tmp1 / p.oh;
    const uint in_base = nc * p.h * p.w;

    const uint y0 = (oy * p.h) / p.oh;
    const uint y1 = ((oy + 1u) * p.h + p.oh - 1u) / p.oh;
    const uint x0 = (ox * p.w) / p.ow;
    const uint x1 = ((ox + 1u) * p.w + p.ow - 1u) / p.ow;
    const float share = __ldg(g_out + gid) / static_cast<float>((y1 - y0) * (x1 - x0));
    for (uint iy = y0; iy < y1; ++iy) {
        for (uint ix = x0; ix < x1; ++ix) {
            atomicAdd(dx + in_base + iy * p.w + ix, share);
        }
    }
}

TENSA_KERNEL prim_grid_sample_2d_fwd_f32(
    TENSA_GRID_PARAM,
    const float* inp,
    const float* grid,
    float* dst,
    const ExtGridSampleParams p
) {
    const uint total = p.n * p.c * p.oh * p.ow;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint ox = gid % p.ow;
    const uint tmp1 = gid / p.ow;
    const uint oy = tmp1 % p.oh;
    const uint tmp2 = tmp1 / p.oh;
    const uint ch = tmp2 % p.c;
    const uint b = tmp2 / p.c;

    const uint g_off = ((b * p.oh + oy) * p.ow + ox) * 2u;
    const float gx = __ldg(grid + g_off);
    const float gy = __ldg(grid + g_off + 1u);
    const float ix = (p.align_corners != 0u)
                         ? ((gx + 1.0f) * 0.5f * static_cast<float>(p.iw > 0u ? p.iw - 1u : 0u))
                         : ((gx + 1.0f) * 0.5f * static_cast<float>(p.iw) - 0.5f);
    const float iy = (p.align_corners != 0u)
                         ? ((gy + 1.0f) * 0.5f * static_cast<float>(p.ih > 0u ? p.ih - 1u : 0u))
                         : ((gy + 1.0f) * 0.5f * static_cast<float>(p.ih) - 0.5f);
    const int ix0 = static_cast<int>(floorf(ix));
    const int iy0 = static_cast<int>(floorf(iy));
    const int ix1 = ix0 + 1;
    const int iy1 = iy0 + 1;
    const float wx1 = ix - static_cast<float>(ix0);
    const float wy1 = iy - static_cast<float>(iy0);
    const float wx0 = 1.0f - wx1;
    const float wy0 = 1.0f - wy1;
    const uint in_base = (b * p.c + ch) * p.ih * p.iw;

    float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
    if (iy0 >= 0 && static_cast<uint>(iy0) < p.ih) {
        if (ix0 >= 0 && static_cast<uint>(ix0) < p.iw)
            v00 = __ldg(inp + in_base + static_cast<uint>(iy0) * p.iw + static_cast<uint>(ix0));
        if (ix1 >= 0 && static_cast<uint>(ix1) < p.iw)
            v01 = __ldg(inp + in_base + static_cast<uint>(iy0) * p.iw + static_cast<uint>(ix1));
    }
    if (iy1 >= 0 && static_cast<uint>(iy1) < p.ih) {
        if (ix0 >= 0 && static_cast<uint>(ix0) < p.iw)
            v10 = __ldg(inp + in_base + static_cast<uint>(iy1) * p.iw + static_cast<uint>(ix0));
        if (ix1 >= 0 && static_cast<uint>(ix1) < p.iw)
            v11 = __ldg(inp + in_base + static_cast<uint>(iy1) * p.iw + static_cast<uint>(ix1));
    }
    dst[gid] = wy0 * wx0 * v00 + wy0 * wx1 * v01 + wy1 * wx0 * v10 + wy1 * wx1 * v11;
}

TENSA_KERNEL prim_grid_sample_2d_bwd_f32(
    TENSA_GRID_PARAM,
    const float* inp,
    const float* grid,
    const float* g_out,
    float* d_inp,
    float* d_grid,
    const ExtGridSampleParams p
) {
    const uint pixels = p.n * p.oh * p.ow;
    const uint gid = thread_position_in_grid().x;
    if (gid >= pixels) return;
    const uint ox = gid % p.ow;
    const uint tmp1 = gid / p.ow;
    const uint oy = tmp1 % p.oh;
    const uint b = tmp1 / p.oh;

    const uint g_off = gid * 2u;
    const float gx = __ldg(grid + g_off);
    const float gy = __ldg(grid + g_off + 1u);
    const float mult_x = (p.align_corners != 0u)
                             ? (0.5f * static_cast<float>(p.iw > 0u ? p.iw - 1u : 0u))
                             : (0.5f * static_cast<float>(p.iw));
    const float mult_y = (p.align_corners != 0u)
                             ? (0.5f * static_cast<float>(p.ih > 0u ? p.ih - 1u : 0u))
                             : (0.5f * static_cast<float>(p.ih));
    const float ix = (p.align_corners != 0u) ? ((gx + 1.0f) * mult_x) : ((gx + 1.0f) * mult_x - 0.5f);
    const float iy = (p.align_corners != 0u) ? ((gy + 1.0f) * mult_y) : ((gy + 1.0f) * mult_y - 0.5f);
    const int ix0 = static_cast<int>(floorf(ix));
    const int iy0 = static_cast<int>(floorf(iy));
    const int ix1 = ix0 + 1;
    const int iy1 = iy0 + 1;
    const float wx1 = ix - static_cast<float>(ix0);
    const float wy1 = iy - static_cast<float>(iy0);
    const float wx0 = 1.0f - wx1;
    const float wy0 = 1.0f - wy1;

    float gx_acc = 0.0f;
    float gy_acc = 0.0f;
    for (uint ch = 0u; ch < p.c; ++ch) {
        const float go = __ldg(g_out + ((b * p.c + ch) * p.oh + oy) * p.ow + ox);
        const uint in_base = (b * p.c + ch) * p.ih * p.iw;
        float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
        if (iy0 >= 0 && static_cast<uint>(iy0) < p.ih) {
            if (ix0 >= 0 && static_cast<uint>(ix0) < p.iw) {
                const uint idx = in_base + static_cast<uint>(iy0) * p.iw + static_cast<uint>(ix0);
                if (p.compute_d_input != 0u) atomicAdd(d_inp + idx, go * wy0 * wx0);
                v00 = __ldg(inp + idx);
            }
            if (ix1 >= 0 && static_cast<uint>(ix1) < p.iw) {
                const uint idx = in_base + static_cast<uint>(iy0) * p.iw + static_cast<uint>(ix1);
                if (p.compute_d_input != 0u) atomicAdd(d_inp + idx, go * wy0 * wx1);
                v01 = __ldg(inp + idx);
            }
        }
        if (iy1 >= 0 && static_cast<uint>(iy1) < p.ih) {
            if (ix0 >= 0 && static_cast<uint>(ix0) < p.iw) {
                const uint idx = in_base + static_cast<uint>(iy1) * p.iw + static_cast<uint>(ix0);
                if (p.compute_d_input != 0u) atomicAdd(d_inp + idx, go * wy1 * wx0);
                v10 = __ldg(inp + idx);
            }
            if (ix1 >= 0 && static_cast<uint>(ix1) < p.iw) {
                const uint idx = in_base + static_cast<uint>(iy1) * p.iw + static_cast<uint>(ix1);
                if (p.compute_d_input != 0u) atomicAdd(d_inp + idx, go * wy1 * wx1);
                v11 = __ldg(inp + idx);
            }
        }
        gx_acc += go * (wy0 * (v01 - v00) + wy1 * (v11 - v10));
        gy_acc += go * (wx0 * (v10 - v00) + wx1 * (v11 - v01));
    }
    d_grid[g_off] = gx_acc * mult_x;
    d_grid[g_off + 1u] = gy_acc * mult_y;
}

TENSA_KERNEL prim_im2col_3d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* col,
    const ExtIm2Col3dParams p
) {
    const uint k_vol = p.kd * p.kh * p.kw;
    const uint out_vol = p.d_out * p.h_out * p.w_out;
    const uint total = p.batch * p.c_in * k_vol * out_vol;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint o_flat = gid % out_vol;
    const uint tmp1 = gid / out_vol;
    const uint k_flat = tmp1 % k_vol;
    const uint tmp2 = tmp1 / k_vol;
    const uint ch = tmp2 % p.c_in;
    const uint b = tmp2 / p.c_in;

    const uint ow = o_flat % p.w_out;
    const uint oh = (o_flat / p.w_out) % p.h_out;
    const uint od = o_flat / (p.h_out * p.w_out);

    const uint kw = k_flat % p.kw;
    const uint kh = (k_flat / p.kw) % p.kh;
    const uint kd = k_flat / (p.kh * p.kw);

    const int id = static_cast<int>(od * p.sd + kd * p.dd) - static_cast<int>(p.pd);
    const int ih = static_cast<int>(oh * p.sh + kh * p.dh) - static_cast<int>(p.ph);
    const int iw = static_cast<int>(ow * p.sw + kw * p.dw) - static_cast<int>(p.pw);

    float val = 0.0f;
    if (id >= 0 && static_cast<uint>(id) < p.d_in &&
        ih >= 0 && static_cast<uint>(ih) < p.h_in &&
        iw >= 0 && static_cast<uint>(iw) < p.w_in) {
        const ulong x_idx = (((static_cast<ulong>(b) * p.c_in + ch) * p.d_in + static_cast<uint>(id)) * p.h_in +
                             static_cast<uint>(ih)) * p.w_in + static_cast<uint>(iw);
        val = __ldg(x + x_idx);
    }
    col[gid] = val;
}

TENSA_KERNEL prim_col2im_3d_f32(
    TENSA_GRID_PARAM,
    const float* col,
    float* dx,
    const ExtIm2Col3dParams p
) {
    const uint k_vol = p.kd * p.kh * p.kw;
    const uint out_vol = p.d_out * p.h_out * p.w_out;
    const uint total = p.batch * p.c_in * k_vol * out_vol;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint o_flat = gid % out_vol;
    const uint tmp1 = gid / out_vol;
    const uint k_flat = tmp1 % k_vol;
    const uint tmp2 = tmp1 / k_vol;
    const uint ch = tmp2 % p.c_in;
    const uint b = tmp2 / p.c_in;

    const uint ow = o_flat % p.w_out;
    const uint oh = (o_flat / p.w_out) % p.h_out;
    const uint od = o_flat / (p.h_out * p.w_out);

    const uint kw = k_flat % p.kw;
    const uint kh = (k_flat / p.kw) % p.kh;
    const uint kd = k_flat / (p.kh * p.kw);

    const int id = static_cast<int>(od * p.sd + kd * p.dd) - static_cast<int>(p.pd);
    const int ih = static_cast<int>(oh * p.sh + kh * p.dh) - static_cast<int>(p.ph);
    const int iw = static_cast<int>(ow * p.sw + kw * p.dw) - static_cast<int>(p.pw);

    if (id >= 0 && static_cast<uint>(id) < p.d_in &&
        ih >= 0 && static_cast<uint>(ih) < p.h_in &&
        iw >= 0 && static_cast<uint>(iw) < p.w_in) {
        const ulong x_idx = (((static_cast<ulong>(b) * p.c_in + ch) * p.d_in + static_cast<uint>(id)) * p.h_in +
                             static_cast<uint>(ih)) * p.w_in + static_cast<uint>(iw);
        atomicAdd(dx + x_idx, __ldg(col + gid));
    }
}

TENSA_KERNEL prim_rfft_1d_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const ExtFftParams p
) {
    const uint total = p.rows * p.freq_bins;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint k = gid % p.freq_bins;
    const uint row = gid / p.freq_bins;
    const ulong in_base = static_cast<ulong>(row) * p.n;

    double re = 0.0;
    double im = 0.0;
    for (uint j = 0u; j < p.n; ++j) {
        const float x = __ldg(src + in_base + j);
        const uint kj = static_cast<uint>((static_cast<ulong>(k) * static_cast<ulong>(j)) % static_cast<ulong>(p.n));
        const float ang = -6.28318530717958647692f * static_cast<float>(kj) / static_cast<float>(p.n);
        float s, c;
        sincosf(ang, &s, &c);
        re += static_cast<double>(x * c);
        im += static_cast<double>(x * s);
    }
    const ulong dst_off = static_cast<ulong>(gid) * 2u;
    dst[dst_off] = static_cast<float>(re);
    dst[dst_off + 1u] = static_cast<float>(im);
}

TENSA_KERNEL prim_irfft_1d_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const ExtFftParams p
) {
    const uint total = p.rows * p.n;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint j = gid % p.n;
    const uint row = gid / p.n;
    const ulong in_base = static_cast<ulong>(row) * p.freq_bins * 2u;

    const bool even_n = (p.n % 2u) == 0u;
    double acc = static_cast<double>(__ldg(src + in_base)); // k = 0 (DC real only)
    for (uint k = 1u; k < p.freq_bins; ++k) {
        const float re = __ldg(src + in_base + static_cast<ulong>(k) * 2u);
        const float im = (even_n && k == p.freq_bins - 1u) ? 0.0f : __ldg(src + in_base + static_cast<ulong>(k) * 2u + 1u);
        const uint kj = static_cast<uint>((static_cast<ulong>(k) * static_cast<ulong>(j)) % static_cast<ulong>(p.n));
        const float ang = 6.28318530717958647692f * static_cast<float>(kj) / static_cast<float>(p.n);
        float s, c;
        sincosf(ang, &s, &c);
        const double term = static_cast<double>(re * c - im * s);
        const double mult = (even_n && k == p.freq_bins - 1u) ? 1.0 : 2.0;
        acc += mult * term;
    }
    dst[gid] = static_cast<float>(acc / static_cast<double>(p.n));
}

TENSA_KERNEL prim_stft_frame_f32(
    TENSA_GRID_PARAM,
    const float* sig,
    const float* win,
    float* frames_out,
    const ExtStftFrameParams p
) {
    const uint total = p.batch * p.frames * p.n_fft;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint j = gid % p.n_fft;
    const uint tmp = gid / p.n_fft;
    const uint f = tmp % p.frames;
    const uint b = tmp / p.frames;
    const uint pos = f * p.hop_length + j;
    const float s = (pos < p.sig_len) ? __ldg(sig + static_cast<ulong>(b) * p.sig_len + pos) : 0.0f;
    frames_out[gid] = s * __ldg(win + j);
}

TENSA_KERNEL prim_overlap_add_1d_f32(
    TENSA_GRID_PARAM,
    const float* frame_grads,
    const float* win,
    float* dx,
    const ExtStftFrameParams p
) {
    const uint total = p.batch * p.frames * p.n_fft;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint j = gid % p.n_fft;
    const uint tmp = gid / p.n_fft;
    const uint f = tmp % p.frames;
    const uint b = tmp / p.frames;
    const uint pos = f * p.hop_length + j;
    if (pos < p.sig_len) {
        atomicAdd(dx + static_cast<ulong>(b) * p.sig_len + pos, __ldg(frame_grads + gid) * __ldg(win + j));
    }
}
