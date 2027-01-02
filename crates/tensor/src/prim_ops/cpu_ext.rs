//! Zero-`unsafe` CPU implementations for extended zero-fallback `PrimOps` kernels
//! (`clade:DES-545` §2.4, `clade:PLAN-125` PR-3.1).
#![forbid(unsafe_code)]

use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;
use tensa_core::PodElement;
use tensa_cpu::{CpuDispatchArgs, CpuLibraryBuilder};

use super::{
    ext::{
        ExtCatSliceParams, ExtCumsumParams, ExtFftParams, ExtGridSampleParams, ExtIm2Col3dParams,
        ExtPool2dParams, ExtScatterNdParams, ExtStftFrameParams, ExtTopkParams, ExtTriMaskParams,
    },
    params::StridedCopyParams,
};

fn full_slice<'a, T: PodElement>(
    args: &'a CpuDispatchArgs<'_>,
    idx: usize,
) -> tensa_core::Result<&'a [T]> {
    let n = args.buffer_bytes(idx)?.len() / std::mem::size_of::<T>();
    args.buffer_slice::<T>(idx, n)
}

fn full_slice_mut<'a, T: PodElement>(
    args: &'a CpuDispatchArgs<'_>,
    idx: usize,
) -> tensa_core::Result<&'a mut [T]> {
    let n = args.buffer_bytes(idx)?.len() / std::mem::size_of::<T>();
    args.buffer_mut_slice::<T>(idx, n)
}

pub(crate) fn register_cpu_ext_kernels(lib: &mut CpuLibraryBuilder) {
    lib.register("prim_strided_copy_u16", |args| {
        let p = args.bytes_as::<StridedCopyParams>(2)?;
        let src = full_slice::<u16>(args, 0)?;
        let dst = args.buffer_mut_slice::<u16>(1, p.numel as usize)?;
        for (gid, out) in dst.iter_mut().enumerate() {
            let mut rem = gid;
            let mut off = p.offset as usize;
            for d in (0..p.rank as usize).rev() {
                let dim = p.shape[d] as usize;
                let coord = rem % dim;
                rem /= dim;
                off += coord * (p.strides[d] as usize);
            }
            *out = src[off];
        }
        Ok(())
    });

    lib.register("prim_strided_copy_i32", |args| {
        let p = args.bytes_as::<StridedCopyParams>(2)?;
        let src = full_slice::<i32>(args, 0)?;
        let dst = args.buffer_mut_slice::<i32>(1, p.numel as usize)?;
        for (gid, out) in dst.iter_mut().enumerate() {
            let mut rem = gid;
            let mut off = p.offset as usize;
            for d in (0..p.rank as usize).rev() {
                let dim = p.shape[d] as usize;
                let coord = rem % dim;
                rem /= dim;
                off += coord * (p.strides[d] as usize);
            }
            *out = src[off];
        }
        Ok(())
    });

    lib.register("prim_cat_slice_i32", |args| {
        let p = args.bytes_as::<ExtCatSliceParams>(2)?;
        let outer = p.outer as usize;
        let src_dim = p.src_dim as usize;
        let dst_dim = p.dst_dim as usize;
        let dst_off = p.dst_offset as usize;
        let inner = p.inner as usize;
        let src = args.buffer_slice::<i32>(0, outer * src_dim * inner)?;
        let dst = args.buffer_mut_slice::<i32>(1, outer * dst_dim * inner)?;
        for o in 0..outer {
            let s0 = o * src_dim * inner;
            let d0 = (o * dst_dim + dst_off) * inner;
            dst[d0..d0 + src_dim * inner].copy_from_slice(&src[s0..s0 + src_dim * inner]);
        }
        Ok(())
    });

    lib.register("prim_cat_slice_u16", |args| {
        let p = args.bytes_as::<ExtCatSliceParams>(2)?;
        let outer = p.outer as usize;
        let src_dim = p.src_dim as usize;
        let dst_dim = p.dst_dim as usize;
        let dst_off = p.dst_offset as usize;
        let inner = p.inner as usize;
        let src = args.buffer_slice::<u16>(0, outer * src_dim * inner)?;
        let dst = args.buffer_mut_slice::<u16>(1, outer * dst_dim * inner)?;
        for o in 0..outer {
            let s0 = o * src_dim * inner;
            let d0 = (o * dst_dim + dst_off) * inner;
            dst[d0..d0 + src_dim * inner].copy_from_slice(&src[s0..s0 + src_dim * inner]);
        }
        Ok(())
    });

    lib.register("prim_triangular_mask_f32", |args| {
        let p = args.bytes_as::<ExtTriMaskParams>(2)?;
        let (batches, rows, cols) = (p.batches as usize, p.rows as usize, p.cols as usize);
        let total = batches * rows * cols;
        let src = args.buffer_slice::<f32>(0, total)?;
        let dst = args.buffer_mut_slice::<f32>(1, total)?;
        let lower = p.lower != 0;
        let diag = i64::from(p.diagonal);
        for b in 0..batches {
            let base = b * rows * cols;
            for r in 0..rows {
                for c in 0..cols {
                    let keep = if lower {
                        (c as i64) <= (r as i64) + diag
                    } else {
                        (c as i64) >= (r as i64) + diag
                    };
                    let idx = base + r * cols + c;
                    dst[idx] = if keep { src[idx] } else { 0.0 };
                }
            }
        }
        Ok(())
    });

    lib.register("prim_cast_f32_to_i32", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let src = args.buffer_slice::<f32>(0, count)?;
        let dst = args.buffer_mut_slice::<i32>(1, count)?;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            #[allow(clippy::cast_possible_truncation)]
            {
                *d = s as i32;
            }
        }
        Ok(())
    });

    lib.register("prim_cast_i32_to_f32", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let src = args.buffer_slice::<i32>(0, count)?;
        let dst = args.buffer_mut_slice::<f32>(1, count)?;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            #[allow(clippy::cast_precision_loss)]
            {
                *d = s as f32;
            }
        }
        Ok(())
    });

    lib.register("prim_cumsum_f32", |args| {
        let p = args.bytes_as::<ExtCumsumParams>(2)?;
        let (outer, len, inner) = (p.outer as usize, p.len as usize, p.inner as usize);
        let src = args.buffer_slice::<f32>(0, outer * len * inner)?;
        let dst = args.buffer_mut_slice::<f32>(1, outer * len * inner)?;
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0_f64;
                for r in 0..len {
                    let idx = (o * len + r) * inner + i;
                    acc += f64::from(src[idx]);
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        dst[idx] = acc as f32;
                    }
                }
            }
        }
        Ok(())
    });

    lib.register("prim_topk_f32", |args| {
        let p = args.bytes_as::<ExtTopkParams>(3)?;
        let (outer, len, inner, k) = (
            p.outer as usize,
            p.len as usize,
            p.inner as usize,
            p.k as usize,
        );
        let largest = p.largest != 0;
        let src = args.buffer_slice::<f32>(0, outer * len * inner)?;
        let out_vals = args.buffer_mut_slice::<f32>(1, outer * k * inner)?;
        let out_idxs = args.buffer_mut_slice::<i32>(2, outer * k * inner)?;
        let mut lane: Vec<(f32, usize)> = Vec::with_capacity(len);
        for o in 0..outer {
            for i in 0..inner {
                lane.clear();
                for r in 0..len {
                    lane.push((src[(o * len + r) * inner + i], r));
                }
                if largest {
                    lane.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                } else {
                    lane.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                }
                for (j, &(v, r)) in lane.iter().take(k).enumerate() {
                    let pos = (o * k + j) * inner + i;
                    out_vals[pos] = v;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    {
                        out_idxs[pos] = r as i32;
                    }
                }
            }
        }
        Ok(())
    });

    lib.register("prim_scatter_add_nd_f32", |args| {
        let p = args.bytes_as::<ExtScatterNdParams>(3)?;
        let (outer, dst_dim, idx_dim, inner) = (
            p.outer as usize,
            p.dst_dim as usize,
            p.idx_dim as usize,
            p.inner as usize,
        );
        let accumulate = p.accumulate != 0;
        let src = args.buffer_slice::<f32>(0, outer * idx_dim * inner)?;
        let indices = args.buffer_slice::<i32>(1, outer * idx_dim * inner)?;
        let dst = args.buffer_mut_slice::<f32>(2, outer * dst_dim * inner)?;
        for o in 0..outer {
            for k in 0..idx_dim {
                for i in 0..inner {
                    let pos = (o * idx_dim + k) * inner + i;
                    let d_idx = indices[pos];
                    if d_idx >= 0 && (d_idx as usize) < dst_dim {
                        let d_pos = (o * dst_dim + d_idx as usize) * inner + i;
                        if accumulate {
                            dst[d_pos] += src[pos];
                        } else {
                            dst[d_pos] = src[pos];
                        }
                    }
                }
            }
        }
        Ok(())
    });

    lib.register("prim_max_pool2d_fwd_f32", |args| {
        let p = args.bytes_as::<ExtPool2dParams>(3)?;
        let (n, c, h, w, oh, ow) = (
            p.n as usize,
            p.c as usize,
            p.h as usize,
            p.w as usize,
            p.oh as usize,
            p.ow as usize,
        );
        let (kh, kw, sh, sw, ph, pw) = (
            p.kh as usize,
            p.kw as usize,
            p.sh as usize,
            p.sw as usize,
            p.ph as isize,
            p.pw as isize,
        );
        let src = args.buffer_slice::<f32>(0, n * c * h * w)?;
        let dst = args.buffer_mut_slice::<f32>(1, n * c * oh * ow)?;
        let argmax = args.buffer_mut_slice::<i32>(2, n * c * oh * ow)?;
        for nc in 0..(n * c) {
            let in_base = nc * h * w;
            let out_base = nc * oh * ow;
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut best = f32::NEG_INFINITY;
                    let mut best_i = -1_i32;
                    let mut has_best = false;
                    for ky in 0..kh {
                        let iy = (oy * sh + ky) as isize - ph;
                        if iy < 0 || (iy as usize) >= h {
                            continue;
                        }
                        for kx in 0..kw {
                            let ix = (ox * sw + kx) as isize - pw;
                            if ix < 0 || (ix as usize) >= w {
                                continue;
                            }
                            let idx = in_base + (iy as usize) * w + (ix as usize);
                            if !has_best || src[idx] > best {
                                best = src[idx];
                                #[allow(
                                    clippy::cast_possible_truncation,
                                    clippy::cast_possible_wrap
                                )]
                                {
                                    best_i = idx as i32;
                                }
                                has_best = true;
                            }
                        }
                    }
                    let oidx = out_base + oy * ow + ox;
                    dst[oidx] = best;
                    argmax[oidx] = best_i;
                }
            }
        }
        Ok(())
    });

    lib.register("prim_max_pool2d_bwd_f32", |args| {
        let out_numel = args.bytes_as::<u32>(3)? as usize;
        let g_out = args.buffer_slice::<f32>(0, out_numel)?;
        let argmax = args.buffer_slice::<i32>(1, out_numel)?;
        let dx = full_slice_mut::<f32>(args, 2)?;
        for (&idx, &g) in argmax.iter().zip(g_out.iter()) {
            if idx >= 0 && (idx as usize) < dx.len() {
                dx[idx as usize] += g;
            }
        }
        Ok(())
    });

    lib.register("prim_avg_pool2d_fwd_f32", |args| {
        let p = args.bytes_as::<ExtPool2dParams>(2)?;
        let (n, c, h, w, oh, ow) = (
            p.n as usize,
            p.c as usize,
            p.h as usize,
            p.w as usize,
            p.oh as usize,
            p.ow as usize,
        );
        let (kh, kw, sh, sw, ph, pw) = (
            p.kh as usize,
            p.kw as usize,
            p.sh as usize,
            p.sw as usize,
            p.ph as isize,
            p.pw as isize,
        );
        let denom = (kh * kw) as f32;
        let src = args.buffer_slice::<f32>(0, n * c * h * w)?;
        let dst = args.buffer_mut_slice::<f32>(1, n * c * oh * ow)?;
        for nc in 0..(n * c) {
            let in_base = nc * h * w;
            let out_base = nc * oh * ow;
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = 0.0_f32;
                    for ky in 0..kh {
                        let iy = (oy * sh + ky) as isize - ph;
                        if iy < 0 || (iy as usize) >= h {
                            continue;
                        }
                        for kx in 0..kw {
                            let ix = (ox * sw + kx) as isize - pw;
                            if ix < 0 || (ix as usize) >= w {
                                continue;
                            }
                            sum += src[in_base + (iy as usize) * w + (ix as usize)];
                        }
                    }
                    dst[out_base + oy * ow + ox] = sum / denom;
                }
            }
        }
        Ok(())
    });

    lib.register("prim_avg_pool2d_bwd_f32", |args| {
        let p = args.bytes_as::<ExtPool2dParams>(2)?;
        let (n, c, h, w, oh, ow) = (
            p.n as usize,
            p.c as usize,
            p.h as usize,
            p.w as usize,
            p.oh as usize,
            p.ow as usize,
        );
        let (kh, kw, sh, sw, ph, pw) = (
            p.kh as usize,
            p.kw as usize,
            p.sh as usize,
            p.sw as usize,
            p.ph as isize,
            p.pw as isize,
        );
        let denom = (kh * kw) as f32;
        let g_out = args.buffer_slice::<f32>(0, n * c * oh * ow)?;
        let dx = args.buffer_mut_slice::<f32>(1, n * c * h * w)?;
        for nc in 0..(n * c) {
            let in_base = nc * h * w;
            let out_base = nc * oh * ow;
            for oy in 0..oh {
                for ox in 0..ow {
                    let share = g_out[out_base + oy * ow + ox] / denom;
                    for ky in 0..kh {
                        let iy = (oy * sh + ky) as isize - ph;
                        if iy < 0 || (iy as usize) >= h {
                            continue;
                        }
                        for kx in 0..kw {
                            let ix = (ox * sw + kx) as isize - pw;
                            if ix < 0 || (ix as usize) >= w {
                                continue;
                            }
                            dx[in_base + (iy as usize) * w + (ix as usize)] += share;
                        }
                    }
                }
            }
        }
        Ok(())
    });

    lib.register("prim_adaptive_avg_pool2d_fwd_f32", |args| {
        let p = args.bytes_as::<ExtPool2dParams>(2)?;
        let (n, c, h, w, oh, ow) = (
            p.n as usize,
            p.c as usize,
            p.h as usize,
            p.w as usize,
            p.oh as usize,
            p.ow as usize,
        );
        let src = args.buffer_slice::<f32>(0, n * c * h * w)?;
        let dst = args.buffer_mut_slice::<f32>(1, n * c * oh * ow)?;
        for nc in 0..(n * c) {
            let in_base = nc * h * w;
            let out_base = nc * oh * ow;
            for oy in 0..oh {
                let y0 = (oy * h) / oh;
                let y1 = ((oy + 1) * h).div_ceil(oh);
                for ox in 0..ow {
                    let x0 = (ox * w) / ow;
                    let x1 = ((ox + 1) * w).div_ceil(ow);
                    let mut sum = 0.0_f32;
                    for iy in y0..y1 {
                        for ix in x0..x1 {
                            sum += src[in_base + iy * w + ix];
                        }
                    }
                    dst[out_base + oy * ow + ox] = sum / (((y1 - y0) * (x1 - x0)) as f32);
                }
            }
        }
        Ok(())
    });

    lib.register("prim_adaptive_avg_pool2d_bwd_f32", |args| {
        let p = args.bytes_as::<ExtPool2dParams>(2)?;
        let (n, c, h, w, oh, ow) = (
            p.n as usize,
            p.c as usize,
            p.h as usize,
            p.w as usize,
            p.oh as usize,
            p.ow as usize,
        );
        let g_out = args.buffer_slice::<f32>(0, n * c * oh * ow)?;
        let dx = args.buffer_mut_slice::<f32>(1, n * c * h * w)?;
        for nc in 0..(n * c) {
            let in_base = nc * h * w;
            let out_base = nc * oh * ow;
            for oy in 0..oh {
                let y0 = (oy * h) / oh;
                let y1 = ((oy + 1) * h).div_ceil(oh);
                for ox in 0..ow {
                    let x0 = (ox * w) / ow;
                    let x1 = ((ox + 1) * w).div_ceil(ow);
                    let share = g_out[out_base + oy * ow + ox] / (((y1 - y0) * (x1 - x0)) as f32);
                    for iy in y0..y1 {
                        for ix in x0..x1 {
                            dx[in_base + iy * w + ix] += share;
                        }
                    }
                }
            }
        }
        Ok(())
    });

    lib.register("prim_grid_sample_2d_fwd_f32", |args| {
        let p = args.bytes_as::<ExtGridSampleParams>(3)?;
        let (n, c, ih, iw, oh, ow) = (
            p.n as usize,
            p.c as usize,
            p.ih as usize,
            p.iw as usize,
            p.oh as usize,
            p.ow as usize,
        );
        let align_corners = p.align_corners != 0;
        let inp = args.buffer_slice::<f32>(0, n * c * ih * iw)?;
        let grid = args.buffer_slice::<f32>(1, n * oh * ow * 2)?;
        let dst = args.buffer_mut_slice::<f32>(2, n * c * oh * ow)?;
        let unnorm = |coord: f32, size: usize| -> f32 {
            if align_corners {
                (coord + 1.0) * 0.5 * (size.saturating_sub(1) as f32)
            } else {
                (coord + 1.0) * 0.5 * (size as f32) - 0.5
            }
        };
        for b in 0..n {
            for oy in 0..oh {
                for ox in 0..ow {
                    let g_off = ((b * oh + oy) * ow + ox) * 2;
                    let ix = unnorm(grid[g_off], iw);
                    let iy = unnorm(grid[g_off + 1], ih);
                    if !ix.is_finite() || !iy.is_finite() {
                        for ch in 0..c {
                            dst[((b * c + ch) * oh + oy) * ow + ox] = 0.0;
                        }
                        continue;
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    let ix0 = ix.floor() as isize;
                    #[allow(clippy::cast_possible_truncation)]
                    let iy0 = iy.floor() as isize;
                    let ix1 = ix0 + 1;
                    let iy1 = iy0 + 1;
                    let wx1 = ix - (ix0 as f32);
                    let wy1 = iy - (iy0 as f32);
                    let wx0 = 1.0 - wx1;
                    let wy0 = 1.0 - wy1;
                    for ch in 0..c {
                        let in_base = (b * c + ch) * ih * iw;
                        let sample = |y: isize, x: isize| -> f32 {
                            if y >= 0 && (y as usize) < ih && x >= 0 && (x as usize) < iw {
                                inp[in_base + (y as usize) * iw + x as usize]
                            } else {
                                0.0
                            }
                        };
                        dst[((b * c + ch) * oh + oy) * ow + ox] = wy0 * wx0 * sample(iy0, ix0)
                            + wy0 * wx1 * sample(iy0, ix1)
                            + wy1 * wx0 * sample(iy1, ix0)
                            + wy1 * wx1 * sample(iy1, ix1);
                    }
                }
            }
        }
        Ok(())
    });

    lib.register("prim_grid_sample_2d_bwd_f32", |args| {
        let p = args.bytes_as::<ExtGridSampleParams>(5)?;
        let (n, c, ih, iw, oh, ow) = (
            p.n as usize,
            p.c as usize,
            p.ih as usize,
            p.iw as usize,
            p.oh as usize,
            p.ow as usize,
        );
        let align_corners = p.align_corners != 0;
        let compute_d_in = p.compute_d_input != 0;
        let inp = args.buffer_slice::<f32>(0, n * c * ih * iw)?;
        let grid = args.buffer_slice::<f32>(1, n * oh * ow * 2)?;
        let g_out = args.buffer_slice::<f32>(2, n * c * oh * ow)?;
        let d_inp = full_slice_mut::<f32>(args, 3)?;
        let d_grid = args.buffer_mut_slice::<f32>(4, n * oh * ow * 2)?;
        let unnorm = |coord: f32, size: usize| -> (f32, f32) {
            if align_corners {
                let mult = 0.5 * (size.saturating_sub(1) as f32);
                ((coord + 1.0) * mult, mult)
            } else {
                let mult = 0.5 * (size as f32);
                ((coord + 1.0) * mult - 0.5, mult)
            }
        };
        for b in 0..n {
            for oy in 0..oh {
                for ox in 0..ow {
                    let g_off = ((b * oh + oy) * ow + ox) * 2;
                    let (ix, d_ix) = unnorm(grid[g_off], iw);
                    let (iy, d_iy) = unnorm(grid[g_off + 1], ih);
                    if !ix.is_finite() || !iy.is_finite() {
                        d_grid[g_off] = 0.0;
                        d_grid[g_off + 1] = 0.0;
                        continue;
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    let ix0 = ix.floor() as isize;
                    #[allow(clippy::cast_possible_truncation)]
                    let iy0 = iy.floor() as isize;
                    let ix1 = ix0 + 1;
                    let iy1 = iy0 + 1;
                    let wx1 = ix - (ix0 as f32);
                    let wy1 = iy - (iy0 as f32);
                    let wx0 = 1.0 - wx1;
                    let wy0 = 1.0 - wy1;
                    let mut gx_acc = 0.0_f32;
                    let mut gy_acc = 0.0_f32;
                    for ch in 0..c {
                        let go = g_out[((b * c + ch) * oh + oy) * ow + ox];
                        let in_base = (b * c + ch) * ih * iw;
                        let mut get_v = |y: isize, x: isize, w_in: f32| -> f32 {
                            if y >= 0 && (y as usize) < ih && x >= 0 && (x as usize) < iw {
                                let idx = in_base + (y as usize) * iw + x as usize;
                                if compute_d_in {
                                    d_inp[idx] += go * w_in;
                                }
                                inp[idx]
                            } else {
                                0.0
                            }
                        };
                        let v00 = get_v(iy0, ix0, wy0 * wx0);
                        let v01 = get_v(iy0, ix1, wy0 * wx1);
                        let v10 = get_v(iy1, ix0, wy1 * wx0);
                        let v11 = get_v(iy1, ix1, wy1 * wx1);
                        gx_acc += go * (wy0 * (v01 - v00) + wy1 * (v11 - v10));
                        gy_acc += go * (wx0 * (v10 - v00) + wx1 * (v11 - v01));
                    }
                    d_grid[g_off] = gx_acc * d_ix;
                    d_grid[g_off + 1] = gy_acc * d_iy;
                }
            }
        }
        Ok(())
    });

    lib.register("prim_im2col_3d_f32", |args| {
        let p = args.bytes_as::<ExtIm2Col3dParams>(2)?;
        let (batch, c_in) = (p.batch as usize, p.c_in as usize);
        let (d_in, h_in, w_in) = (p.d_in as usize, p.h_in as usize, p.w_in as usize);
        let (kd, kh, kw) = (p.kd as usize, p.kh as usize, p.kw as usize);
        let (d_out, h_out, w_out) = (p.d_out as usize, p.h_out as usize, p.w_out as usize);
        let k_vol = kd * kh * kw;
        let out_vol = d_out * h_out * w_out;
        let x = args.buffer_slice::<f32>(0, batch * c_in * d_in * h_in * w_in)?;
        let col = args.buffer_mut_slice::<f32>(1, batch * c_in * k_vol * out_vol)?;
        for b in 0..batch {
            for ch in 0..c_in {
                for ikd in 0..kd {
                    for ikh in 0..kh {
                        for ikw in 0..kw {
                            let k_flat = (ikd * kh + ikh) * kw + ikw;
                            for od in 0..d_out {
                                let id = (od * p.sd as usize + ikd * p.dd as usize) as isize
                                    - p.pd as isize;
                                for oh in 0..h_out {
                                    let ih = (oh * p.sh as usize + ikh * p.dh as usize) as isize
                                        - p.ph as isize;
                                    for ow in 0..w_out {
                                        let iw = (ow * p.sw as usize + ikw * p.dw as usize)
                                            as isize
                                            - p.pw as isize;
                                        let o_flat = (od * h_out + oh) * w_out + ow;
                                        let c_idx =
                                            (((b * c_in + ch) * k_vol) + k_flat) * out_vol + o_flat;
                                        col[c_idx] = if id >= 0
                                            && (id as usize) < d_in
                                            && ih >= 0
                                            && (ih as usize) < h_in
                                            && iw >= 0
                                            && (iw as usize) < w_in
                                        {
                                            x[((((b * c_in + ch) * d_in + id as usize) * h_in
                                                + ih as usize)
                                                * w_in)
                                                + iw as usize]
                                        } else {
                                            0.0
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    });

    lib.register("prim_col2im_3d_f32", |args| {
        let p = args.bytes_as::<ExtIm2Col3dParams>(2)?;
        let (batch, c_in) = (p.batch as usize, p.c_in as usize);
        let (d_in, h_in, w_in) = (p.d_in as usize, p.h_in as usize, p.w_in as usize);
        let (kd, kh, kw) = (p.kd as usize, p.kh as usize, p.kw as usize);
        let (d_out, h_out, w_out) = (p.d_out as usize, p.h_out as usize, p.w_out as usize);
        let k_vol = kd * kh * kw;
        let out_vol = d_out * h_out * w_out;
        let col = args.buffer_slice::<f32>(0, batch * c_in * k_vol * out_vol)?;
        let dx = args.buffer_mut_slice::<f32>(1, batch * c_in * d_in * h_in * w_in)?;
        for b in 0..batch {
            for ch in 0..c_in {
                for ikd in 0..kd {
                    for ikh in 0..kh {
                        for ikw in 0..kw {
                            let k_flat = (ikd * kh + ikh) * kw + ikw;
                            for od in 0..d_out {
                                let id = (od * p.sd as usize + ikd * p.dd as usize) as isize
                                    - p.pd as isize;
                                if id < 0 || (id as usize) >= d_in {
                                    continue;
                                }
                                for oh in 0..h_out {
                                    let ih = (oh * p.sh as usize + ikh * p.dh as usize) as isize
                                        - p.ph as isize;
                                    if ih < 0 || (ih as usize) >= h_in {
                                        continue;
                                    }
                                    for ow in 0..w_out {
                                        let iw = (ow * p.sw as usize + ikw * p.dw as usize)
                                            as isize
                                            - p.pw as isize;
                                        if iw < 0 || (iw as usize) >= w_in {
                                            continue;
                                        }
                                        let o_flat = (od * h_out + oh) * w_out + ow;
                                        let c_idx =
                                            (((b * c_in + ch) * k_vol) + k_flat) * out_vol + o_flat;
                                        let x_idx = ((((b * c_in + ch) * d_in + id as usize)
                                            * h_in
                                            + ih as usize)
                                            * w_in)
                                            + iw as usize;
                                        dx[x_idx] += col[c_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    });

    lib.register("prim_rfft_1d_f32", |args| {
        let p = args.bytes_as::<ExtFftParams>(2)?;
        let (rows, n, freq_bins) = (p.rows as usize, p.n as usize, p.freq_bins as usize);
        let src = args.buffer_slice::<f32>(0, rows * n)?;
        let dst = args.buffer_mut_slice::<f32>(1, rows * freq_bins * 2)?;
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);
        let mut in_buf = vec![0.0_f32; n];
        let mut spec = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();
        for r in 0..rows {
            in_buf.copy_from_slice(&src[r * n..(r + 1) * n]);
            fft.process_with_scratch(&mut in_buf, &mut spec, &mut scratch)
                .map_err(|e| tensa_core::BackendError::Execution(format!("rfft failed: {e}")))?;
            let base = r * freq_bins * 2;
            for (k, c) in spec.iter().enumerate() {
                dst[base + 2 * k] = c.re;
                dst[base + 2 * k + 1] = c.im;
            }
        }
        Ok(())
    });

    lib.register("prim_irfft_1d_f32", |args| {
        let p = args.bytes_as::<ExtFftParams>(2)?;
        let (rows, n, freq_bins) = (p.rows as usize, p.n as usize, p.freq_bins as usize);
        let src = args.buffer_slice::<f32>(0, rows * freq_bins * 2)?;
        let dst = args.buffer_mut_slice::<f32>(1, rows * n)?;
        let mut planner = RealFftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(n);
        let mut spec = ifft.make_input_vec();
        let mut time = ifft.make_output_vec();
        let mut scratch = ifft.make_scratch_vec();
        let scale = 1.0_f32 / (n as f32);
        for r in 0..rows {
            let base = r * freq_bins * 2;
            for k in 0..freq_bins {
                spec[k] = Complex::new(src[base + 2 * k], src[base + 2 * k + 1]);
            }
            spec[0].im = 0.0;
            if n.is_multiple_of(2) {
                spec[freq_bins - 1].im = 0.0;
            }
            ifft.process_with_scratch(&mut spec, &mut time, &mut scratch)
                .map_err(|e| tensa_core::BackendError::Execution(format!("irfft failed: {e}")))?;
            let dbase = r * n;
            for (j, &v) in time.iter().enumerate() {
                dst[dbase + j] = v * scale;
            }
        }
        Ok(())
    });

    lib.register("prim_stft_frame_f32", |args| {
        let p = args.bytes_as::<ExtStftFrameParams>(3)?;
        let (batch, sig_len, frames, n_fft, hop) = (
            p.batch as usize,
            p.sig_len as usize,
            p.frames as usize,
            p.n_fft as usize,
            p.hop_length as usize,
        );
        let sig = args.buffer_slice::<f32>(0, batch * sig_len)?;
        let win = args.buffer_slice::<f32>(1, n_fft)?;
        let out = args.buffer_mut_slice::<f32>(2, batch * frames * n_fft)?;
        for b in 0..batch {
            for f in 0..frames {
                let dst_base = (b * frames + f) * n_fft;
                let s_off = f * hop;
                for j in 0..n_fft {
                    let s = if s_off + j < sig_len {
                        sig[b * sig_len + s_off + j]
                    } else {
                        0.0
                    };
                    out[dst_base + j] = s * win[j];
                }
            }
        }
        Ok(())
    });

    lib.register("prim_overlap_add_1d_f32", |args| {
        let p = args.bytes_as::<ExtStftFrameParams>(3)?;
        let (batch, sig_len, frames, n_fft, hop) = (
            p.batch as usize,
            p.sig_len as usize,
            p.frames as usize,
            p.n_fft as usize,
            p.hop_length as usize,
        );
        let fg = args.buffer_slice::<f32>(0, batch * frames * n_fft)?;
        let win = args.buffer_slice::<f32>(1, n_fft)?;
        let dx = args.buffer_mut_slice::<f32>(2, batch * sig_len)?;
        for b in 0..batch {
            for f in 0..frames {
                let f_off = (b * frames + f) * n_fft;
                let start = f * hop;
                for j in 0..n_fft {
                    if start + j < sig_len {
                        dx[b * sig_len + start + j] += fg[f_off + j] * win[j];
                    }
                }
            }
        }
        Ok(())
    });
}
