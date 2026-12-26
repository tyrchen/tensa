//! Primitive kernel encoding and batch dispatch (`clade:DES-504`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DType, DeviceKind, KernelEncoder, KernelLibrary};

use super::{
    BinaryOp, PhiloxMode, PrimOps, QueuedPrim, ReduceOp, UnaryOp,
    fused::FusedOps,
    params::{
        BinaryBroadcastParams, GatherParams, IndexSelectParams, PhiloxParams, ReduceParams,
        SoftmaxParams, StridedCopyParams, UnaryParams, WhereParams, detect_binary_fast_mode,
        pack_dims, to_u32,
    },
};
use crate::{
    error::{Result, TensorError},
    layout::Layout,
    rng::PhiloxState,
};

impl<B: Backend> PrimOps<B> {
    /// Resolves all primitive tensor kernels from a loaded backend [`KernelLibrary`].
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Backend`] if any kernel symbol is missing.
    pub fn from_library(lib: &impl KernelLibrary<B>) -> Result<Self> {
        Ok(Self {
            strided_copy_f32: lib.kernel("prim_strided_copy_f32")?,
            unary_f32: lib.kernel("prim_unary_f32")?,
            binary_f32: lib.kernel("prim_binary_f32")?,
            reduce_f32: lib.kernel("prim_reduce_f32")?,
            reduce_inner1_f32: lib.kernel("prim_reduce_inner1_f32").ok(),
            reduce_col_f32: lib.kernel("prim_reduce_col_f32").ok(),
            softmax_f32: lib.kernel("prim_softmax_f32")?,
            where_f32: lib.kernel("prim_where_f32")?,
            cast_f32_to_bf16: lib.kernel("prim_cast_f32_to_bf16")?,
            cast_bf16_to_f32: lib.kernel("prim_cast_bf16_to_f32")?,
            cast_f32_to_f16: lib.kernel("prim_cast_f32_to_f16")?,
            cast_f16_to_f32: lib.kernel("prim_cast_f16_to_f32")?,
            philox_rng_f32: lib.kernel("prim_philox_rng_f32")?,
            index_select_f32: lib.kernel("prim_index_select_f32")?,
            scatter_add_f32: lib.kernel("prim_scatter_add_f32")?,
            gather_f32: lib.kernel("prim_gather_f32")?,
            bmm_f32: lib.kernel("prim_bmm_f32")?,
            bmm_nax_nn_f32: lib.kernel("prim_bmm_nax_nn_f32").ok(),
            bmm_nax_nt_f32: lib.kernel("prim_bmm_nax_nt_f32").ok(),
            bmm_nax_tn_f32: lib.kernel("prim_bmm_nax_tn_f32").ok(),
            bmm_nax_tt_f32: lib.kernel("prim_bmm_nax_tt_f32").ok(),
            bmm_nax32_nn_f32: lib.kernel("prim_bmm_nax32_nn_f32").ok(),
            bmm_nax32_nt_f32: lib.kernel("prim_bmm_nax32_nt_f32").ok(),
            bmm_nax32_tn_f32: lib.kernel("prim_bmm_nax32_tn_f32").ok(),
            bmm_nax32_tt_f32: lib.kernel("prim_bmm_nax32_tt_f32").ok(),
            bmm_nax_64x128_nn_f32: lib.kernel("prim_bmm_nax_64x128_nn_f32").ok(),
            bmm_nax_64x128_nt_f32: lib.kernel("prim_bmm_nax_64x128_nt_f32").ok(),
            bmm_nax_64x128_tn_f32: lib.kernel("prim_bmm_nax_64x128_tn_f32").ok(),
            bmm_nax_fast_nn_f32: lib.kernel("prim_bmm_nax_fast_nn_f32").ok(),
            bmm_nax_fast_nt_f32: lib.kernel("prim_bmm_nax_fast_nt_f32").ok(),
            bmm_nax_fast_tn_f32: lib.kernel("prim_bmm_nax_fast_tn_f32").ok(),
            bmm_nax_fast_acc_nn_f32: lib.kernel("prim_bmm_nax_fast_acc_nn_f32").ok(),
            bmm_nax_fast_acc_nt_f32: lib.kernel("prim_bmm_nax_fast_acc_nt_f32").ok(),
            bmm_nax_fast_acc_tn_f32: lib.kernel("prim_bmm_nax_fast_acc_tn_f32").ok(),
            bmm_nax_nt_bias_f32: lib.kernel("prim_bmm_nax_nt_bias_f32").ok(),
            bmm_nax32_nt_bias_f32: lib.kernel("prim_bmm_nax32_nt_bias_f32").ok(),
            bmm_nax_nt_bias_gelu_f32: lib.kernel("prim_bmm_nax_nt_bias_gelu_f32").ok(),
            bmm_nax32_nt_bias_gelu_f32: lib.kernel("prim_bmm_nax32_nt_bias_gelu_f32").ok(),
            bmm_nax_nt_bias_bf16_f32: lib.kernel("prim_bmm_nax_nt_bias_bf16_f32").ok(),
            bmm_nax32_nt_bias_bf16_f32: lib.kernel("prim_bmm_nax32_nt_bias_bf16_f32").ok(),
            bmm_nax_nt_bias_gelu_bf16_f32: lib.kernel("prim_bmm_nax_nt_bias_gelu_bf16_f32").ok(),
            bmm_nax32_nt_bias_gelu_bf16_f32: lib
                .kernel("prim_bmm_nax32_nt_bias_gelu_bf16_f32")
                .ok(),
            bmm_nt_bias_f32: lib.kernel("prim_bmm_nt_bias_f32")?,
            bmm_nt_bias_gelu_f32: lib.kernel("prim_bmm_nt_bias_gelu_f32").ok(),
            bmm_strided_f32: lib.kernel("prim_bmm_strided_f32")?,
            bmm_strided_nax_nn_f32: lib.kernel("prim_bmm_strided_nax_nn_f32").ok(),
            bmm_strided_nax_nt_f32: lib.kernel("prim_bmm_strided_nax_nt_f32").ok(),
            bmm_strided_nax_tn_f32: lib.kernel("prim_bmm_strided_nax_tn_f32").ok(),
            bmm_strided_nax64_nn_f32: lib.kernel("prim_bmm_strided_nax64_nn_f32").ok(),
            bmm_strided_nax64_nt_f32: lib.kernel("prim_bmm_strided_nax64_nt_f32").ok(),
            bmm_strided_nax64_tn_f32: lib.kernel("prim_bmm_strided_nax64_tn_f32").ok(),
            im2col_2d_f32: lib.kernel("prim_im2col_2d_f32")?,
            col2im_2d_f32: lib.kernel("prim_col2im_2d_f32")?,
            fused: FusedOps::from_library(lib)?,
        })
    }

    /// Encodes a [`QueuedPrim`] into an already-open command batch without committing.
    pub(crate) fn encode_queued(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        op: &QueuedPrim<B>,
    ) -> Result<()> {
        match op {
            QueuedPrim::StridedCopy { src, dst, layout } => {
                self.encode_strided_copy_f32(cmd, src.view()?, dst.view()?, layout)
            }
            QueuedPrim::Unary {
                src,
                dst,
                count,
                op,
                alpha,
                beta,
            } => self.encode_unary_f32(cmd, src.view()?, dst.view()?, *count, *op, *alpha, *beta),
            QueuedPrim::Binary {
                a,
                a_layout,
                b,
                b_layout,
                dst,
                op,
            } => self.encode_binary_f32(
                cmd,
                a.view()?,
                a_layout,
                b.view()?,
                b_layout,
                dst.view()?,
                *op,
            ),
            QueuedPrim::Reduce {
                src,
                dst,
                outer,
                reduce_len,
                inner,
                op,
            } => self.encode_reduce_f32(
                backend,
                cmd,
                src.view()?,
                dst.view()?,
                *outer,
                *reduce_len,
                *inner,
                *op,
            ),
            QueuedPrim::Softmax {
                src,
                dst,
                rows,
                cols,
                log_mode,
            } => self.encode_softmax_f32(cmd, src.view()?, dst.view()?, *rows, *cols, *log_mode),
            QueuedPrim::Where {
                cond,
                c_layout,
                a,
                a_layout,
                b,
                b_layout,
                dst,
            } => self.encode_where_f32(
                cmd,
                cond.view()?,
                c_layout,
                a.view()?,
                a_layout,
                b.view()?,
                b_layout,
                dst.view()?,
            ),
            QueuedPrim::Cast {
                src,
                src_dtype,
                dst,
                dst_dtype,
                count,
            } => self.encode_cast(
                cmd,
                src.view()?,
                *src_dtype,
                dst.view()?,
                *dst_dtype,
                *count,
            ),
            QueuedPrim::Philox {
                dst,
                count,
                mode,
                state,
                p0,
                p1,
            } => self.encode_philox_rng_f32(cmd, dst.view()?, *count, *mode, *state, *p0, *p1),
            QueuedPrim::IndexSelect {
                src,
                indices,
                dst,
                outer,
                src_dim,
                idx_len,
                inner,
            } => self.encode_index_select_f32(
                cmd,
                src.view()?,
                indices.view()?,
                dst.view()?,
                *outer,
                *src_dim,
                *idx_len,
                *inner,
            ),
            QueuedPrim::ScatterAdd {
                src,
                indices,
                dst,
                outer,
                dst_dim,
                idx_len,
                inner,
            } => self.encode_scatter_add_f32(
                cmd,
                src.view()?,
                indices.view()?,
                dst.view()?,
                *outer,
                *dst_dim,
                *idx_len,
                *inner,
            ),
            QueuedPrim::Gather {
                src,
                indices,
                dst,
                outer,
                src_dim,
                idx_dim,
                inner,
            } => self.encode_gather_f32(
                cmd,
                src.view()?,
                indices.view()?,
                dst.view()?,
                *outer,
                *src_dim,
                *idx_dim,
                *inner,
            ),
            QueuedPrim::Bmm {
                a,
                b,
                c,
                batch_size,
                m,
                n,
                k,
                trans_a,
                trans_b,
                alpha,
                beta,
            } => self.encode_bmm_f32(
                backend,
                cmd,
                a.view()?,
                b.view()?,
                c.view()?,
                *batch_size,
                *m,
                *n,
                *k,
                *trans_a,
                *trans_b,
                *alpha,
                *beta,
            ),
            QueuedPrim::BmmNtBias {
                a,
                b,
                bias,
                c,
                m,
                n,
                k,
            } => self.encode_bmm_nt_bias_f32(
                backend,
                cmd,
                a.view()?,
                b.view()?,
                bias.view()?,
                c.view()?,
                *m,
                *n,
                *k,
            ),
            QueuedPrim::BmmNtBiasGelu {
                a,
                b,
                bias,
                pre,
                act,
                m,
                n,
                k,
            } => self.encode_bmm_nt_bias_gelu_f32(
                cmd,
                a.view()?,
                b.view()?,
                bias.view()?,
                pre.view()?,
                act.view()?,
                *m,
                *n,
                *k,
            ),
            QueuedPrim::BmmStrided { a, b, c, params } => {
                self.encode_bmm_strided_f32(backend, cmd, a.view()?, b.view()?, c.view()?, *params)
            }
            QueuedPrim::Im2Col2d {
                x,
                col,
                batch,
                c_in,
                h_in,
                w_in,
                kh,
                kw,
                h_out,
                w_out,
                sh,
                sw,
                ph,
                pw,
                dh,
                dw,
            } => self.encode_im2col_2d_f32(
                cmd,
                x.view()?,
                col.view()?,
                *batch,
                *c_in,
                *h_in,
                *w_in,
                *kh,
                *kw,
                *h_out,
                *w_out,
                *sh,
                *sw,
                *ph,
                *pw,
                *dh,
                *dw,
            ),
            QueuedPrim::Col2Im2d {
                col,
                dx,
                batch,
                c_in,
                h_in,
                w_in,
                kh,
                kw,
                h_out,
                w_out,
                sh,
                sw,
                ph,
                pw,
                dh,
                dw,
            } => self.encode_col2im_2d_f32(
                cmd,
                col.view()?,
                dx.view()?,
                *batch,
                *c_in,
                *h_in,
                *w_in,
                *kh,
                *kw,
                *h_out,
                *w_out,
                *sh,
                *sw,
                *ph,
                *pw,
                *dh,
                *dw,
            ),
            other => self.encode_fused_queued(cmd, other),
        }
    }

    fn encode_strided_copy_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        layout: &Layout,
    ) -> Result<()> {
        let numel = layout.numel();
        if numel == 0 {
            return Ok(());
        }
        let dims = layout.dims();
        let strides = layout.strides();
        let mut inner_contig = 1_usize;
        let mut outer_rank = dims.len();
        for d in (0..dims.len()).rev() {
            if dims[d] == 1 {
                outer_rank = d;
                continue;
            }
            if strides[d] == inner_contig {
                inner_contig *= dims[d];
                outer_rank = d;
            } else {
                break;
            }
        }
        let params = if inner_contig > 1 {
            StridedCopyParams {
                numel: to_u32(numel, "numel")?,
                rank: to_u32(outer_rank, "rank")?,
                offset: to_u32(layout.offset_elems(), "offset")?,
                _pad: to_u32(inner_contig, "inner_contig")?,
                shape: pack_dims(&dims[..outer_rank], "shape")?,
                strides: pack_dims(&strides[..outer_rank], "strides")?,
            }
        } else {
            StridedCopyParams {
                numel: to_u32(numel, "numel")?,
                rank: to_u32(layout.rank(), "rank")?,
                offset: to_u32(layout.offset_elems(), "offset")?,
                _pad: 1,
                shape: pack_dims(dims, "shape")?,
                strides: pack_dims(strides, "strides")?,
            }
        };
        batch.set_kernel(&self.strided_copy_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((numel, 1, 1), (256.min(numel), 1, 1))?;
        Ok(())
    }

    /// Materializes a strided `f32` view into a dense contiguous destination buffer.
    ///
    /// # Errors
    ///
    /// Propagates rank/shape validation or command execution errors.
    pub fn strided_copy_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        dst: B::View<'_>,
        layout: &Layout,
    ) -> Result<()> {
        if layout.numel() == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_strided_copy_f32(&mut batch, src, dst, layout)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_unary_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
        op: UnaryOp,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let params = UnaryParams {
            count: to_u32(count, "count")?,
            op: op as u32,
            alpha,
            beta,
        };
        batch.set_kernel(&self.unary_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let n_threads = count.div_ceil(4);
        batch.dispatch_threads((n_threads, 1, 1), (256.min(n_threads), 1, 1))?;
        Ok(())
    }

    /// Executes an elementwise unary op over `count` contiguous `f32` elements.
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn unary_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
        op: UnaryOp,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_unary_f32(&mut batch, src, dst, count, op, alpha, beta)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_binary_f32(
        &self,
        batch: &mut B::Batch,
        a: B::View<'_>,
        a_layout: &Layout,
        b: B::View<'_>,
        b_layout: &Layout,
        dst: B::View<'_>,
        op: BinaryOp,
    ) -> Result<()> {
        let numel = a_layout.numel();
        if numel == 0 {
            return Ok(());
        }
        let mut b_strides = pack_dims(b_layout.strides(), "b_strides")?;
        let (mut fast_mode, pad0, pad1) =
            detect_binary_fast_mode(a_layout, b_layout, &mut b_strides);
        let a_off = a_layout.offset_elems();
        let b_off = b_layout.offset_elems();
        let use_vec4 = fast_mode == 1 && (a_off & 3) == 0 && (b_off & 3) == 0;
        if use_vec4 {
            fast_mode = 5;
        }
        let params = BinaryBroadcastParams {
            numel: to_u32(numel, "numel")?,
            rank: to_u32(a_layout.rank(), "rank")?,
            op: op as u32,
            is_contig_same: fast_mode,
            a_offset: to_u32(a_off, "a_offset")?,
            b_offset: to_u32(b_off, "b_offset")?,
            _pad0: pad0,
            _pad1: pad1,
            shape: pack_dims(a_layout.dims(), "shape")?,
            a_strides: pack_dims(a_layout.strides(), "a_strides")?,
            b_strides,
        };
        batch.set_kernel(&self.binary_f32)?;
        batch.set_buffer(0, a)?;
        batch.set_buffer(1, b)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        let n_threads = if use_vec4 { numel.div_ceil(4) } else { numel };
        batch.dispatch_threads((n_threads, 1, 1), (256.min(n_threads), 1, 1))?;
        Ok(())
    }

    /// Executes a broadcasted elementwise binary/comparison op over `f32` inputs.
    ///
    /// Both `a_layout` and `b_layout` must already be broadcast-aligned to the same output shape.
    ///
    /// # Errors
    ///
    /// Propagates rank/shape validation or command execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn binary_f32(
        &self,
        backend: &B,
        a: B::View<'_>,
        a_layout: &Layout,
        b: B::View<'_>,
        b_layout: &Layout,
        dst: B::View<'_>,
        op: BinaryOp,
    ) -> Result<()> {
        if a_layout.numel() == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_binary_f32(&mut batch, a, a_layout, b, b_layout, dst, op)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_reduce_f32(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        reduce_len: usize,
        inner: usize,
        op: ReduceOp,
    ) -> Result<()> {
        let total = outer.saturating_mul(inner);
        if total == 0 {
            return Ok(());
        }
        if reduce_len == 0 {
            return Err(TensorError::Shape(
                "cannot reduce along a zero-length dimension".to_owned(),
            ));
        }
        let params = ReduceParams {
            outer: to_u32(outer, "outer")?,
            reduce_len: to_u32(reduce_len, "reduce_len")?,
            inner: to_u32(inner, "inner")?,
            op: op as u32,
        };
        if inner == 1
            && reduce_len >= 32
            && backend.caps().kind != DeviceKind::Cpu
            && let Some(ref k_inner1) = self.reduce_inner1_f32
        {
            batch.set_kernel(k_inner1)?;
            batch.set_buffer(0, src)?;
            batch.set_buffer(1, dst)?;
            batch.set_bytes(2, &params)?;
            batch.dispatch_threadgroups((outer, 1, 1), (128, 1, 1))?;
            return Ok(());
        }
        if outer == 1
            && inner >= 16
            && reduce_len >= 32
            && matches!(op, ReduceOp::Sum | ReduceOp::Mean)
            && backend.caps().kind != DeviceKind::Cpu
            && let Some(ref k_col) = self.reduce_col_f32
        {
            batch.set_kernel(k_col)?;
            batch.set_buffer(0, src)?;
            batch.set_buffer(1, dst)?;
            batch.set_bytes(2, &params)?;
            batch.dispatch_threadgroups((inner.div_ceil(16), 1, 1), (128, 1, 1))?;
            return Ok(());
        }
        batch.set_kernel(&self.reduce_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Reduces a contiguous `f32` tensor shaped `[outer, reduce_len, inner]` along the middle axis.
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        reduce_len: usize,
        inner: usize,
        op: ReduceOp,
    ) -> Result<()> {
        if outer.saturating_mul(inner) == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_reduce_f32(backend, &mut batch, src, dst, outer, reduce_len, inner, op)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    fn encode_softmax_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        rows: usize,
        cols: usize,
        log_mode: bool,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = SoftmaxParams {
            rows: to_u32(rows, "rows")?,
            cols: to_u32(cols, "cols")?,
            log_mode: u32::from(log_mode),
            _pad: 0,
        };
        batch.set_kernel(&self.softmax_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))?;
        Ok(())
    }

    /// Computes row-wise `softmax` (`log_mode = false`) or `log_softmax` (`log_mode = true`) on a
    /// contiguous `[rows, cols]` `f32` buffer.
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    pub fn softmax_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        dst: B::View<'_>,
        rows: usize,
        cols: usize,
        log_mode: bool,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_softmax_f32(&mut batch, src, dst, rows, cols, log_mode)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_where_f32(
        &self,
        batch: &mut B::Batch,
        cond: B::View<'_>,
        c_layout: &Layout,
        a: B::View<'_>,
        a_layout: &Layout,
        b: B::View<'_>,
        b_layout: &Layout,
        dst: B::View<'_>,
    ) -> Result<()> {
        let numel = c_layout.numel();
        if numel == 0 {
            return Ok(());
        }
        let params = WhereParams {
            numel: to_u32(numel, "numel")?,
            rank: to_u32(c_layout.rank(), "rank")?,
            c_offset: to_u32(c_layout.offset_elems(), "c_offset")?,
            a_offset: to_u32(a_layout.offset_elems(), "a_offset")?,
            b_offset: to_u32(b_layout.offset_elems(), "b_offset")?,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            shape: pack_dims(c_layout.dims(), "shape")?,
            c_strides: pack_dims(c_layout.strides(), "c_strides")?,
            a_strides: pack_dims(a_layout.strides(), "a_strides")?,
            b_strides: pack_dims(b_layout.strides(), "b_strides")?,
        };
        batch.set_kernel(&self.where_f32)?;
        batch.set_buffer(0, cond)?;
        batch.set_buffer(1, a)?;
        batch.set_buffer(2, b)?;
        batch.set_buffer(3, dst)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((numel, 1, 1), (256.min(numel), 1, 1))?;
        Ok(())
    }

    /// Broadcasted elementwise ternary `where(cond != 0, a, b)`.
    ///
    /// # Errors
    ///
    /// Propagates rank/shape validation or command execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn where_f32(
        &self,
        backend: &B,
        cond: B::View<'_>,
        c_layout: &Layout,
        a: B::View<'_>,
        a_layout: &Layout,
        b: B::View<'_>,
        b_layout: &Layout,
        dst: B::View<'_>,
    ) -> Result<()> {
        if c_layout.numel() == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_where_f32(&mut batch, cond, c_layout, a, a_layout, b, b_layout, dst)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    fn encode_cast(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        src_dtype: DType,
        dst: B::View<'_>,
        dst_dtype: DType,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let kernel = match (src_dtype, dst_dtype) {
            (DType::F32, DType::BF16) => &self.cast_f32_to_bf16,
            (DType::BF16, DType::F32) => &self.cast_bf16_to_f32,
            (DType::F32, DType::F16) => &self.cast_f32_to_f16,
            (DType::F16, DType::F32) => &self.cast_f16_to_f32,
            _ => {
                return Err(TensorError::DType {
                    expected: "F32 <-> BF16 or F32 <-> F16 direct cast",
                    got: dst_dtype,
                });
            }
        };
        let count_u32 = to_u32(count, "count")?;
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &count_u32)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))?;
        Ok(())
    }

    /// Casts `count` contiguous elements between `F32`, `BF16`, and `F16`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DType`] for unsupported cast pairs or propagates backend errors.
    pub fn cast(
        &self,
        backend: &B,
        src: B::View<'_>,
        src_dtype: DType,
        dst: B::View<'_>,
        dst_dtype: DType,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_cast(&mut batch, src, src_dtype, dst, dst_dtype, count)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_philox_rng_f32(
        &self,
        batch: &mut B::Batch,
        dst: B::View<'_>,
        count: usize,
        mode: PhiloxMode,
        state: PhiloxState,
        p0: f32,
        p1: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let blocks = count.div_ceil(4);
        let params = PhiloxParams {
            count: to_u32(count, "count")?,
            mode: mode as u32,
            seed_lo: state.seed as u32,
            seed_hi: (state.seed >> 32) as u32,
            off_lo: state.offset as u32,
            off_hi: (state.offset >> 32) as u32,
            p0,
            p1,
        };
        batch.set_kernel(&self.philox_rng_f32)?;
        batch.set_buffer(0, dst)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((blocks, 1, 1), (256.min(blocks), 1, 1))?;
        Ok(())
    }

    /// Generates `count` deterministic Philox-4x32-10 `f32` samples on device.
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn philox_rng_f32(
        &self,
        backend: &B,
        dst: B::View<'_>,
        count: usize,
        mode: PhiloxMode,
        state: PhiloxState,
        p0: f32,
        p1: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_philox_rng_f32(&mut batch, dst, count, mode, state, p0, p1)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_index_select_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        src_dim: usize,
        idx_len: usize,
        inner: usize,
    ) -> Result<()> {
        let total = outer.saturating_mul(idx_len).saturating_mul(inner);
        if total == 0 {
            return Ok(());
        }
        let params = IndexSelectParams {
            outer: to_u32(outer, "outer")?,
            src_dim: to_u32(src_dim, "src_dim")?,
            idx_len: to_u32(idx_len, "idx_len")?,
            inner: to_u32(inner, "inner")?,
        };
        batch.set_kernel(&self.index_select_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Selects slices along an axis (`src[outer, src_dim, inner]`, `indices[idx_len]`).
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn index_select_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        src_dim: usize,
        idx_len: usize,
        inner: usize,
    ) -> Result<()> {
        if outer.saturating_mul(idx_len).saturating_mul(inner) == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_index_select_f32(
            &mut batch, src, indices, dst, outer, src_dim, idx_len, inner,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_scatter_add_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        dst_dim: usize,
        idx_len: usize,
        inner: usize,
    ) -> Result<()> {
        let total = outer.saturating_mul(inner);
        if total == 0 || idx_len == 0 {
            return Ok(());
        }
        let params = IndexSelectParams {
            outer: to_u32(outer, "outer")?,
            src_dim: to_u32(dst_dim, "dst_dim")?,
            idx_len: to_u32(idx_len, "idx_len")?,
            inner: to_u32(inner, "inner")?,
        };
        batch.set_kernel(&self.scatter_add_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Zero-atomic deterministic scatter-add along an axis (`src[outer, idx_len, inner]` into
    /// `dst[outer, dst_dim, inner]`).
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_add_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        dst_dim: usize,
        idx_len: usize,
        inner: usize,
    ) -> Result<()> {
        if outer.saturating_mul(inner) == 0 || idx_len == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_scatter_add_f32(
            &mut batch, src, indices, dst, outer, dst_dim, idx_len, inner,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gather_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        src_dim: usize,
        idx_dim: usize,
        inner: usize,
    ) -> Result<()> {
        let total = outer.saturating_mul(idx_dim).saturating_mul(inner);
        if total == 0 {
            return Ok(());
        }
        let params = GatherParams {
            outer: to_u32(outer, "outer")?,
            src_dim: to_u32(src_dim, "src_dim")?,
            idx_dim: to_u32(idx_dim, "idx_dim")?,
            inner: to_u32(inner, "inner")?,
        };
        batch.set_kernel(&self.gather_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Element-wise `gather` along an axis (`src[outer, src_dim, inner]`, `indices[outer, idx_dim,
    /// inner]`).
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        src_dim: usize,
        idx_dim: usize,
        inner: usize,
    ) -> Result<()> {
        if outer.saturating_mul(idx_dim).saturating_mul(inner) == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_gather_f32(
            &mut batch, src, indices, dst, outer, src_dim, idx_dim, inner,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }
}
