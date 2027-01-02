//! Extended zero-fallback primitive kernel descriptors and command encoders (`clade:DES-545`
//! §2.4, `clade:PLAN-125` PR-3.1).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{Backend, KernelEncoder, KernelLibrary};

pub(crate) use super::ext_params::{
    ExtCatSliceParams, ExtCumsumParams, ExtFftParams, ExtGridSampleParams, ExtIm2Col3dParams,
    ExtPool2dParams, ExtScatterNdParams, ExtStftFrameParams, ExtTopkParams, ExtTriMaskParams,
};
use super::params::{StridedCopyParams, pack_dims, to_u32};
use crate::{allocator::PooledBuffer, error::Result, layout::Layout};

/// Owned extended queued GPU/CPU primitive commands (`QueuedPrim::Ext`).
pub(crate) enum ExtQueuedPrim<B: Backend> {
    StridedCopyU16 {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        layout: Layout,
    },
    StridedCopyI32 {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        layout: Layout,
    },
    CatSliceI32 {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: ExtCatSliceParams,
    },
    CatSliceU16 {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: ExtCatSliceParams,
    },
    TriangularMask {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: ExtTriMaskParams,
    },
    CastF32ToI32 {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        count: usize,
    },
    CastI32ToF32 {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        count: usize,
    },
    Cumsum {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: ExtCumsumParams,
    },
    Topk {
        src: Arc<PooledBuffer<B>>,
        out_vals: Arc<PooledBuffer<B>>,
        out_idxs: Arc<PooledBuffer<B>>,
        params: ExtTopkParams,
    },
    ScatterNd {
        src: Arc<PooledBuffer<B>>,
        indices: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: ExtScatterNdParams,
    },
    MaxPool2dFwd {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        argmax_idx: Arc<PooledBuffer<B>>,
        params: ExtPool2dParams,
    },
    MaxPool2dBwd {
        g_out: Arc<PooledBuffer<B>>,
        argmax_idx: Arc<PooledBuffer<B>>,
        dx: Arc<PooledBuffer<B>>,
        out_numel: usize,
    },
    AvgPool2dFwd {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: ExtPool2dParams,
        adaptive: bool,
    },
    AvgPool2dBwd {
        g_out: Arc<PooledBuffer<B>>,
        dx: Arc<PooledBuffer<B>>,
        params: ExtPool2dParams,
        adaptive: bool,
    },
    GridSample2dFwd {
        inp: Arc<PooledBuffer<B>>,
        grid: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: ExtGridSampleParams,
    },
    GridSample2dBwd {
        inp: Arc<PooledBuffer<B>>,
        grid: Arc<PooledBuffer<B>>,
        g_out: Arc<PooledBuffer<B>>,
        d_inp: Arc<PooledBuffer<B>>,
        d_grid: Arc<PooledBuffer<B>>,
        params: ExtGridSampleParams,
    },
    Im2Col3d {
        x: Arc<PooledBuffer<B>>,
        col: Arc<PooledBuffer<B>>,
        params: ExtIm2Col3dParams,
    },
    Col2Im3d {
        col: Arc<PooledBuffer<B>>,
        dx: Arc<PooledBuffer<B>>,
        params: ExtIm2Col3dParams,
    },
    Rfft1d {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: ExtFftParams,
    },
    Irfft1d {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: ExtFftParams,
    },
    StftFrame {
        sig: Arc<PooledBuffer<B>>,
        win: Arc<PooledBuffer<B>>,
        frames_out: Arc<PooledBuffer<B>>,
        params: ExtStftFrameParams,
    },
    OverlapAdd1d {
        frame_grads: Arc<PooledBuffer<B>>,
        win: Arc<PooledBuffer<B>>,
        dx: Arc<PooledBuffer<B>>,
        params: ExtStftFrameParams,
    },
    /// Queue-sharing custom kernel dispatch (`CustomFunction` / `SharedTrainOps` / `SharedQatOps`)
    /// preserving exact RAW/WAW/WAR hazard ordering without forcing `commit_and_wait()`.
    Custom {
        reads: Vec<Arc<PooledBuffer<B>>>,
        writes: Vec<Arc<PooledBuffer<B>>>,
        encode: CustomBatchEncoder<B>,
    },
}

/// Type-erased backend batch encoder closure queued onto [`crate::tensor::Device::enqueue_custom`].
///
/// Receives materialized `reads` and `writes` buffer views derived directly from
/// [`ExtQueuedPrim::Custom`] so closures never capture duplicate `Arc<PooledBuffer<B>>` handles.
pub type CustomBatchEncoder<B> = Arc<
    dyn for<'a> Fn(
            &mut <B as Backend>::Batch,
            &[<B as Backend>::View<'a>],
            &[<B as Backend>::View<'a>],
        ) -> Result<()>
        + Send
        + Sync,
>;

impl<B: Backend> ExtQueuedPrim<B> {
    pub(crate) fn encode(&self, ext: &ExtPrimOps<B>, cmd: &mut B::Batch) -> Result<()> {
        match self {
            Self::StridedCopyU16 { src, dst, layout } => {
                ext.encode_strided_copy_u16(cmd, src.view()?, dst.view()?, layout)
            }
            Self::StridedCopyI32 { src, dst, layout } => {
                ext.encode_strided_copy_i32(cmd, src.view()?, dst.view()?, layout)
            }
            Self::CatSliceI32 { src, dst, params } => {
                ext.encode_cat_slice_i32(cmd, src.view()?, dst.view()?, *params)
            }
            Self::CatSliceU16 { src, dst, params } => {
                ext.encode_cat_slice_u16(cmd, src.view()?, dst.view()?, *params)
            }
            Self::TriangularMask { src, dst, params } => {
                ext.encode_triangular_mask_f32(cmd, src.view()?, dst.view()?, *params)
            }
            Self::CastF32ToI32 { src, dst, count } => {
                ext.encode_cast_f32_to_i32(cmd, src.view()?, dst.view()?, *count)
            }
            Self::CastI32ToF32 { src, dst, count } => {
                ext.encode_cast_i32_to_f32(cmd, src.view()?, dst.view()?, *count)
            }
            Self::Cumsum { src, dst, params } => {
                ext.encode_cumsum_f32(cmd, src.view()?, dst.view()?, *params)
            }
            Self::Topk {
                src,
                out_vals,
                out_idxs,
                params,
            } => ext.encode_topk_f32(
                cmd,
                src.view()?,
                out_vals.view()?,
                out_idxs.view()?,
                *params,
            ),
            Self::ScatterNd {
                src,
                indices,
                dst,
                params,
            } => ext.encode_scatter_add_nd_f32(
                cmd,
                src.view()?,
                indices.view()?,
                dst.view()?,
                *params,
            ),
            Self::MaxPool2dFwd {
                src,
                dst,
                argmax_idx,
                params,
            } => ext.encode_max_pool2d_fwd(
                cmd,
                src.view()?,
                dst.view()?,
                argmax_idx.view()?,
                *params,
            ),
            Self::MaxPool2dBwd {
                g_out,
                argmax_idx,
                dx,
                out_numel,
            } => ext.encode_max_pool2d_bwd(
                cmd,
                g_out.view()?,
                argmax_idx.view()?,
                dx.view()?,
                *out_numel,
            ),
            Self::AvgPool2dFwd {
                src,
                dst,
                params,
                adaptive,
            } => ext.encode_avg_pool2d_fwd(cmd, src.view()?, dst.view()?, *params, *adaptive),
            Self::AvgPool2dBwd {
                g_out,
                dx,
                params,
                adaptive,
            } => ext.encode_avg_pool2d_bwd(cmd, g_out.view()?, dx.view()?, *params, *adaptive),
            Self::GridSample2dFwd {
                inp,
                grid,
                dst,
                params,
            } => {
                ext.encode_grid_sample_2d_fwd(cmd, inp.view()?, grid.view()?, dst.view()?, *params)
            }
            Self::GridSample2dBwd {
                inp,
                grid,
                g_out,
                d_inp,
                d_grid,
                params,
            } => ext.encode_grid_sample_2d_bwd(
                cmd,
                inp.view()?,
                grid.view()?,
                g_out.view()?,
                d_inp.view()?,
                d_grid.view()?,
                *params,
            ),
            Self::Im2Col3d { x, col, params } => {
                ext.encode_im2col_3d(cmd, x.view()?, col.view()?, *params)
            }
            Self::Col2Im3d { col, dx, params } => {
                ext.encode_col2im_3d(cmd, col.view()?, dx.view()?, *params)
            }
            Self::Rfft1d { src, dst, params } => {
                ext.encode_rfft_1d(cmd, src.view()?, dst.view()?, *params)
            }
            Self::Irfft1d { src, dst, params } => {
                ext.encode_irfft_1d(cmd, src.view()?, dst.view()?, *params)
            }
            Self::StftFrame {
                sig,
                win,
                frames_out,
                params,
            } => ext.encode_stft_frame(cmd, sig.view()?, win.view()?, frames_out.view()?, *params),
            Self::OverlapAdd1d {
                frame_grads,
                win,
                dx,
                params,
            } => ext.encode_overlap_add_1d(
                cmd,
                frame_grads.view()?,
                win.view()?,
                dx.view()?,
                *params,
            ),
            Self::Custom {
                reads,
                writes,
                encode,
            } => {
                let mut rviews = Vec::with_capacity(reads.len());
                for b in reads {
                    rviews.push(b.view()?);
                }
                let mut wviews = Vec::with_capacity(writes.len());
                for b in writes {
                    wviews.push(b.view()?);
                }
                encode(cmd, &rviews, &wviews)
            }
        }
    }

    pub(crate) fn visit_hazards(
        &self,
        mut on_read: impl FnMut(usize),
        mut on_write: impl FnMut(usize),
    ) {
        let id = |b: &Arc<PooledBuffer<B>>| Arc::as_ptr(b) as usize;
        match self {
            Self::StridedCopyU16 { src, dst, .. }
            | Self::StridedCopyI32 { src, dst, .. }
            | Self::TriangularMask { src, dst, .. }
            | Self::CastF32ToI32 { src, dst, .. }
            | Self::CastI32ToF32 { src, dst, .. }
            | Self::Cumsum { src, dst, .. }
            | Self::AvgPool2dFwd { src, dst, .. }
            | Self::Rfft1d { src, dst, .. }
            | Self::Irfft1d { src, dst, .. } => {
                on_read(id(src));
                on_write(id(dst));
            }
            Self::Im2Col3d { x, col, .. } => {
                on_read(id(x));
                on_write(id(col));
            }
            Self::CatSliceI32 { src, dst, .. } | Self::CatSliceU16 { src, dst, .. } => {
                on_read(id(src));
                on_read(id(dst));
                on_write(id(dst));
            }
            Self::Topk {
                src,
                out_vals,
                out_idxs,
                ..
            } => {
                on_read(id(src));
                on_write(id(out_vals));
                on_write(id(out_idxs));
            }
            Self::ScatterNd {
                src, indices, dst, ..
            } => {
                on_read(id(src));
                on_read(id(indices));
                on_read(id(dst));
                on_write(id(dst));
            }
            Self::MaxPool2dFwd {
                src,
                dst,
                argmax_idx,
                ..
            } => {
                on_read(id(src));
                on_write(id(dst));
                on_write(id(argmax_idx));
            }
            Self::MaxPool2dBwd {
                g_out,
                argmax_idx,
                dx,
                ..
            } => {
                on_read(id(g_out));
                on_read(id(argmax_idx));
                on_read(id(dx));
                on_write(id(dx));
            }
            Self::AvgPool2dBwd { g_out, dx, .. } => {
                on_read(id(g_out));
                on_read(id(dx));
                on_write(id(dx));
            }
            Self::GridSample2dFwd { inp, grid, dst, .. } => {
                on_read(id(inp));
                on_read(id(grid));
                on_write(id(dst));
            }
            Self::GridSample2dBwd {
                inp,
                grid,
                g_out,
                d_inp,
                d_grid,
                ..
            } => {
                on_read(id(inp));
                on_read(id(grid));
                on_read(id(g_out));
                on_read(id(d_inp));
                on_write(id(d_inp));
                on_write(id(d_grid));
            }
            Self::Col2Im3d { col, dx, .. } => {
                on_read(id(col));
                on_read(id(dx));
                on_write(id(dx));
            }
            Self::StftFrame {
                sig,
                win,
                frames_out,
                ..
            } => {
                on_read(id(sig));
                on_read(id(win));
                on_write(id(frames_out));
            }
            Self::OverlapAdd1d {
                frame_grads,
                win,
                dx,
                ..
            } => {
                on_read(id(frame_grads));
                on_read(id(win));
                on_read(id(dx));
                on_write(id(dx));
            }
            Self::Custom { reads, writes, .. } => {
                for r in reads {
                    on_read(id(r));
                }
                for w in writes {
                    on_write(id(w));
                }
            }
        }
    }

    pub(crate) fn count_storage_refs(&self, target_id: usize) -> usize {
        let hit = |b: &Arc<PooledBuffer<B>>| usize::from(Arc::as_ptr(b) as usize == target_id);
        match self {
            Self::StridedCopyU16 { src, dst, .. }
            | Self::StridedCopyI32 { src, dst, .. }
            | Self::CatSliceI32 { src, dst, .. }
            | Self::CatSliceU16 { src, dst, .. }
            | Self::TriangularMask { src, dst, .. }
            | Self::CastF32ToI32 { src, dst, .. }
            | Self::CastI32ToF32 { src, dst, .. }
            | Self::Cumsum { src, dst, .. }
            | Self::AvgPool2dFwd { src, dst, .. }
            | Self::Rfft1d { src, dst, .. }
            | Self::Irfft1d { src, dst, .. } => hit(src) + hit(dst),
            Self::Im2Col3d { x, col, .. } => hit(x) + hit(col),
            Self::Col2Im3d { col, dx, .. } => hit(col) + hit(dx),
            Self::AvgPool2dBwd { g_out, dx, .. } => hit(g_out) + hit(dx),
            Self::Topk {
                src,
                out_vals,
                out_idxs,
                ..
            } => hit(src) + hit(out_vals) + hit(out_idxs),
            Self::ScatterNd {
                src, indices, dst, ..
            } => hit(src) + hit(indices) + hit(dst),
            Self::MaxPool2dFwd {
                src,
                dst,
                argmax_idx,
                ..
            } => hit(src) + hit(dst) + hit(argmax_idx),
            Self::MaxPool2dBwd {
                g_out,
                argmax_idx,
                dx,
                ..
            } => hit(g_out) + hit(argmax_idx) + hit(dx),
            Self::GridSample2dFwd { inp, grid, dst, .. } => hit(inp) + hit(grid) + hit(dst),
            Self::GridSample2dBwd {
                inp,
                grid,
                g_out,
                d_inp,
                d_grid,
                ..
            } => hit(inp) + hit(grid) + hit(g_out) + hit(d_inp) + hit(d_grid),
            Self::StftFrame {
                sig,
                win,
                frames_out,
                ..
            } => hit(sig) + hit(win) + hit(frames_out),
            Self::OverlapAdd1d {
                frame_grads,
                win,
                dx,
                ..
            } => hit(frame_grads) + hit(win) + hit(dx),
            Self::Custom { reads, writes, .. } => {
                reads.iter().map(hit).sum::<usize>() + writes.iter().map(hit).sum::<usize>()
            }
        }
    }
}

/// Loaded handles for all extended zero-fallback primitive kernels.
#[derive(Debug)]
pub(crate) struct ExtPrimOps<B: Backend> {
    strided_copy_u16: B::Kernel,
    strided_copy_i32: B::Kernel,
    cat_slice_i32: B::Kernel,
    cat_slice_u16: B::Kernel,
    triangular_mask_f32: B::Kernel,
    cast_f32_to_i32: B::Kernel,
    cast_i32_to_f32: B::Kernel,
    cumsum_f32: B::Kernel,
    topk_f32: B::Kernel,
    topk_row_f32: Option<B::Kernel>,
    scatter_add_nd_f32: B::Kernel,
    max_pool2d_fwd_f32: B::Kernel,
    max_pool2d_bwd_f32: B::Kernel,
    avg_pool2d_fwd_f32: B::Kernel,
    avg_pool2d_bwd_f32: B::Kernel,
    adaptive_avg_pool2d_fwd_f32: B::Kernel,
    adaptive_avg_pool2d_bwd_f32: B::Kernel,
    grid_sample_2d_fwd_f32: B::Kernel,
    grid_sample_2d_bwd_f32: B::Kernel,
    im2col_3d_f32: B::Kernel,
    col2im_3d_f32: B::Kernel,
    rfft_1d_f32: B::Kernel,
    irfft_1d_f32: B::Kernel,
    stft_frame_f32: B::Kernel,
    overlap_add_1d_f32: B::Kernel,
}

fn dispatch_1d<B: Backend>(cmd: &mut B::Batch, total: usize) -> Result<()> {
    let t = total.max(1);
    cmd.dispatch_threads((t, 1, 1), (256.min(t), 1, 1))?;
    Ok(())
}

impl<B: Backend> ExtPrimOps<B> {
    pub(crate) fn from_library(lib: &impl KernelLibrary<B>) -> Result<Self> {
        Ok(Self {
            strided_copy_u16: lib.kernel("prim_strided_copy_u16")?,
            strided_copy_i32: lib.kernel("prim_strided_copy_i32")?,
            cat_slice_i32: lib.kernel("prim_cat_slice_i32")?,
            cat_slice_u16: lib.kernel("prim_cat_slice_u16")?,
            triangular_mask_f32: lib.kernel("prim_triangular_mask_f32")?,
            cast_f32_to_i32: lib.kernel("prim_cast_f32_to_i32")?,
            cast_i32_to_f32: lib.kernel("prim_cast_i32_to_f32")?,
            cumsum_f32: lib.kernel("prim_cumsum_f32")?,
            topk_f32: lib.kernel("prim_topk_f32")?,
            topk_row_f32: lib.kernel("prim_topk_row_f32").ok(),
            scatter_add_nd_f32: lib.kernel("prim_scatter_add_nd_f32")?,
            max_pool2d_fwd_f32: lib.kernel("prim_max_pool2d_fwd_f32")?,
            max_pool2d_bwd_f32: lib.kernel("prim_max_pool2d_bwd_f32")?,
            avg_pool2d_fwd_f32: lib.kernel("prim_avg_pool2d_fwd_f32")?,
            avg_pool2d_bwd_f32: lib.kernel("prim_avg_pool2d_bwd_f32")?,
            adaptive_avg_pool2d_fwd_f32: lib.kernel("prim_adaptive_avg_pool2d_fwd_f32")?,
            adaptive_avg_pool2d_bwd_f32: lib.kernel("prim_adaptive_avg_pool2d_bwd_f32")?,
            grid_sample_2d_fwd_f32: lib.kernel("prim_grid_sample_2d_fwd_f32")?,
            grid_sample_2d_bwd_f32: lib.kernel("prim_grid_sample_2d_bwd_f32")?,
            im2col_3d_f32: lib.kernel("prim_im2col_3d_f32")?,
            col2im_3d_f32: lib.kernel("prim_col2im_3d_f32")?,
            rfft_1d_f32: lib.kernel("prim_rfft_1d_f32")?,
            irfft_1d_f32: lib.kernel("prim_irfft_1d_f32")?,
            stft_frame_f32: lib.kernel("prim_stft_frame_f32")?,
            overlap_add_1d_f32: lib.kernel("prim_overlap_add_1d_f32")?,
        })
    }

    pub(crate) fn encode_strided_copy_u16(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        layout: &Layout,
    ) -> Result<()> {
        let numel = layout.numel();
        if numel == 0 {
            return Ok(());
        }
        let p = StridedCopyParams {
            numel: to_u32(numel, "strided_copy_u16 numel")?,
            rank: to_u32(layout.rank(), "rank")?,
            offset: to_u32(layout.offset_elems(), "offset")?,
            _pad: 1,
            shape: pack_dims(layout.dims(), "shape")?,
            strides: pack_dims(layout.strides(), "strides")?,
        };
        cmd.set_kernel(&self.strided_copy_u16)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, numel)
    }

    pub(crate) fn encode_strided_copy_i32(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        layout: &Layout,
    ) -> Result<()> {
        let numel = layout.numel();
        if numel == 0 {
            return Ok(());
        }
        let p = StridedCopyParams {
            numel: to_u32(numel, "strided_copy_i32 numel")?,
            rank: to_u32(layout.rank(), "rank")?,
            offset: to_u32(layout.offset_elems(), "offset")?,
            _pad: 1,
            shape: pack_dims(layout.dims(), "shape")?,
            strides: pack_dims(layout.strides(), "strides")?,
        };
        cmd.set_kernel(&self.strided_copy_i32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, numel)
    }

    pub(crate) fn encode_cat_slice_i32(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        p: ExtCatSliceParams,
    ) -> Result<()> {
        let total = (p.outer as usize) * (p.src_dim as usize) * (p.inner as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.cat_slice_i32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_cat_slice_u16(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        p: ExtCatSliceParams,
    ) -> Result<()> {
        let total = (p.outer as usize) * (p.src_dim as usize) * (p.inner as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.cat_slice_u16)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_triangular_mask_f32(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        p: ExtTriMaskParams,
    ) -> Result<()> {
        let total = (p.batches as usize) * (p.rows as usize) * (p.cols as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.triangular_mask_f32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_cast_f32_to_i32(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c = to_u32(count, "cast_f32_to_i32 count")?;
        cmd.set_kernel(&self.cast_f32_to_i32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &c)?;
        dispatch_1d::<B>(cmd, count)
    }

    pub(crate) fn encode_cast_i32_to_f32(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c = to_u32(count, "cast_i32_to_f32 count")?;
        cmd.set_kernel(&self.cast_i32_to_f32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &c)?;
        dispatch_1d::<B>(cmd, count)
    }

    pub(crate) fn encode_cumsum_f32(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        p: ExtCumsumParams,
    ) -> Result<()> {
        let lanes = (p.outer as usize) * (p.inner as usize);
        if lanes == 0 || p.len == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.cumsum_f32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, lanes)
    }

    pub(crate) fn encode_topk_f32(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        out_vals: B::View<'_>,
        out_idxs: B::View<'_>,
        p: ExtTopkParams,
    ) -> Result<()> {
        let lanes = (p.outer as usize) * (p.inner as usize);
        if lanes == 0 || p.k == 0 {
            return Ok(());
        }
        if p.inner == 1
            && p.len >= 256
            && p.k <= 256
            && let Some(ref k_row) = self.topk_row_f32
        {
            cmd.set_kernel(k_row)?;
            cmd.set_buffer(0, src)?;
            cmd.set_buffer(1, out_vals)?;
            cmd.set_buffer(2, out_idxs)?;
            cmd.set_bytes(3, &p)?;
            cmd.dispatch_threadgroups((p.outer as usize, 1, 1), (256, 1, 1))?;
            return Ok(());
        }
        cmd.set_kernel(&self.topk_f32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, out_vals)?;
        cmd.set_buffer(2, out_idxs)?;
        cmd.set_bytes(3, &p)?;
        dispatch_1d::<B>(cmd, lanes)
    }

    pub(crate) fn encode_scatter_add_nd_f32(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        p: ExtScatterNdParams,
    ) -> Result<()> {
        let total = (p.outer as usize) * (p.idx_dim as usize) * (p.inner as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.scatter_add_nd_f32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, indices)?;
        cmd.set_buffer(2, dst)?;
        cmd.set_bytes(3, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_max_pool2d_fwd(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        argmax_idx: B::View<'_>,
        p: ExtPool2dParams,
    ) -> Result<()> {
        let total = (p.n as usize) * (p.c as usize) * (p.oh as usize) * (p.ow as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.max_pool2d_fwd_f32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_buffer(2, argmax_idx)?;
        cmd.set_bytes(3, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_max_pool2d_bwd(
        &self,
        cmd: &mut B::Batch,
        g_out: B::View<'_>,
        argmax_idx: B::View<'_>,
        dx: B::View<'_>,
        out_numel: usize,
    ) -> Result<()> {
        if out_numel == 0 {
            return Ok(());
        }
        let n = to_u32(out_numel, "max_pool2d_bwd out_numel")?;
        cmd.set_kernel(&self.max_pool2d_bwd_f32)?;
        cmd.set_buffer(0, g_out)?;
        cmd.set_buffer(1, argmax_idx)?;
        cmd.set_buffer(2, dx)?;
        cmd.set_bytes(3, &n)?;
        dispatch_1d::<B>(cmd, out_numel)
    }

    pub(crate) fn encode_avg_pool2d_fwd(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        p: ExtPool2dParams,
        adaptive: bool,
    ) -> Result<()> {
        let total = (p.n as usize) * (p.c as usize) * (p.oh as usize) * (p.ow as usize);
        if total == 0 {
            return Ok(());
        }
        let k = if adaptive {
            &self.adaptive_avg_pool2d_fwd_f32
        } else {
            &self.avg_pool2d_fwd_f32
        };
        cmd.set_kernel(k)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_avg_pool2d_bwd(
        &self,
        cmd: &mut B::Batch,
        g_out: B::View<'_>,
        dx: B::View<'_>,
        p: ExtPool2dParams,
        adaptive: bool,
    ) -> Result<()> {
        let total = (p.n as usize) * (p.c as usize) * (p.oh as usize) * (p.ow as usize);
        if total == 0 {
            return Ok(());
        }
        let k = if adaptive {
            &self.adaptive_avg_pool2d_bwd_f32
        } else {
            &self.avg_pool2d_bwd_f32
        };
        cmd.set_kernel(k)?;
        cmd.set_buffer(0, g_out)?;
        cmd.set_buffer(1, dx)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_grid_sample_2d_fwd(
        &self,
        cmd: &mut B::Batch,
        inp: B::View<'_>,
        grid: B::View<'_>,
        dst: B::View<'_>,
        p: ExtGridSampleParams,
    ) -> Result<()> {
        let total = (p.n as usize) * (p.c as usize) * (p.oh as usize) * (p.ow as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.grid_sample_2d_fwd_f32)?;
        cmd.set_buffer(0, inp)?;
        cmd.set_buffer(1, grid)?;
        cmd.set_buffer(2, dst)?;
        cmd.set_bytes(3, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_grid_sample_2d_bwd(
        &self,
        cmd: &mut B::Batch,
        inp: B::View<'_>,
        grid: B::View<'_>,
        g_out: B::View<'_>,
        d_inp: B::View<'_>,
        d_grid: B::View<'_>,
        p: ExtGridSampleParams,
    ) -> Result<()> {
        let pixels = (p.n as usize) * (p.oh as usize) * (p.ow as usize);
        if pixels == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.grid_sample_2d_bwd_f32)?;
        cmd.set_buffer(0, inp)?;
        cmd.set_buffer(1, grid)?;
        cmd.set_buffer(2, g_out)?;
        cmd.set_buffer(3, d_inp)?;
        cmd.set_buffer(4, d_grid)?;
        cmd.set_bytes(5, &p)?;
        dispatch_1d::<B>(cmd, pixels)
    }

    pub(crate) fn encode_im2col_3d(
        &self,
        cmd: &mut B::Batch,
        x: B::View<'_>,
        col: B::View<'_>,
        p: ExtIm2Col3dParams,
    ) -> Result<()> {
        let total = (p.batch as usize)
            * (p.c_in as usize)
            * (p.kd as usize)
            * (p.kh as usize)
            * (p.kw as usize)
            * (p.d_out as usize)
            * (p.h_out as usize)
            * (p.w_out as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.im2col_3d_f32)?;
        cmd.set_buffer(0, x)?;
        cmd.set_buffer(1, col)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_col2im_3d(
        &self,
        cmd: &mut B::Batch,
        col: B::View<'_>,
        dx: B::View<'_>,
        p: ExtIm2Col3dParams,
    ) -> Result<()> {
        let total = (p.batch as usize)
            * (p.c_in as usize)
            * (p.kd as usize)
            * (p.kh as usize)
            * (p.kw as usize)
            * (p.d_out as usize)
            * (p.h_out as usize)
            * (p.w_out as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.col2im_3d_f32)?;
        cmd.set_buffer(0, col)?;
        cmd.set_buffer(1, dx)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_rfft_1d(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        p: ExtFftParams,
    ) -> Result<()> {
        let total = (p.rows as usize) * (p.freq_bins as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.rfft_1d_f32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_irfft_1d(
        &self,
        cmd: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        p: ExtFftParams,
    ) -> Result<()> {
        let total = (p.rows as usize) * (p.n as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.irfft_1d_f32)?;
        cmd.set_buffer(0, src)?;
        cmd.set_buffer(1, dst)?;
        cmd.set_bytes(2, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_stft_frame(
        &self,
        cmd: &mut B::Batch,
        sig: B::View<'_>,
        win: B::View<'_>,
        frames_out: B::View<'_>,
        p: ExtStftFrameParams,
    ) -> Result<()> {
        let total = (p.batch as usize) * (p.frames as usize) * (p.n_fft as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.stft_frame_f32)?;
        cmd.set_buffer(0, sig)?;
        cmd.set_buffer(1, win)?;
        cmd.set_buffer(2, frames_out)?;
        cmd.set_bytes(3, &p)?;
        dispatch_1d::<B>(cmd, total)
    }

    pub(crate) fn encode_overlap_add_1d(
        &self,
        cmd: &mut B::Batch,
        frame_grads: B::View<'_>,
        win: B::View<'_>,
        dx: B::View<'_>,
        p: ExtStftFrameParams,
    ) -> Result<()> {
        let total = (p.batch as usize) * (p.frames as usize) * (p.n_fft as usize);
        if total == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.overlap_add_1d_f32)?;
        cmd.set_buffer(0, frame_grads)?;
        cmd.set_buffer(1, win)?;
        cmd.set_buffer(2, dx)?;
        cmd.set_bytes(3, &p)?;
        dispatch_1d::<B>(cmd, total)
    }
}
