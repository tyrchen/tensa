//! Zero-sync extended `Tensor<B>` operations: N-D `scatter_add_nd` / `index_put`, 2D pooling,
//! bilinear `grid_sample_2d`, 3D `im2col_3d` / `col2im_3d`, STFT framing/overlap-add, and
//! `Complex64` (`[..., 2]`) algebra (`clade:DES-545` §2.4, `clade:PLAN-125` PR-3.1).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    prim_ops::{
        PrimBackend, QueuedPrim,
        ext::{
            ExtGridSampleParams, ExtIm2Col3dParams, ExtPool2dParams, ExtQueuedPrim,
            ExtScatterNdParams, ExtStftFrameParams,
        },
        to_u32,
    },
};

impl<B: PrimBackend> Tensor<B> {
    /// Zero-sync N-D `scatter_add` along `dim`: returns a copy of `self` with `src` accumulated
    /// into positions specified by `indices` (`I32`, same shape as `src`). Exact adjoint of
    /// [`Self::gather`].
    ///
    /// # Errors
    /// Propagates shape, dtype, or execution errors.
    pub fn scatter_add_nd(&self, dim: i32, indices: &Self, src: &Self) -> Result<Self> {
        self.scatter_nd_impl(dim, indices, src, true)
    }

    /// Zero-sync N-D `scatter_add` into a fresh zero-initialized tensor of `shape` and `dtype`
    /// along `dim` — exact single-allocation adjoint of [`Self::gather`] without an extra copy.
    ///
    /// # Errors
    /// Propagates shape, dtype, or execution errors.
    pub fn scatter_add_nd_zeros(
        device: &super::Device<B>,
        shape: impl Into<crate::layout::Shape>,
        dtype: DType,
        dim: i32,
        indices: &Self,
        src: &Self,
    ) -> Result<Self> {
        let shape = shape.into();
        let ax = shape.normalize_dim(dim)?;
        if indices.dtype() != DType::I32 {
            return Err(TensorError::DType {
                expected: "I32",
                got: indices.dtype(),
            });
        }
        if indices.dims() != src.dims() || indices.rank() != shape.rank() {
            return Err(TensorError::Shape(format!(
                "scatter_add_nd_zeros expects indices {:?} == src {:?} with rank {}",
                indices.dims(),
                src.dims(),
                shape.rank()
            )));
        }
        for d in 0..shape.rank() {
            if d != ax && indices.dims()[d] != shape.dims()[d] {
                return Err(TensorError::Shape(format!(
                    "scatter_add_nd_zeros dim {d} mismatch: indices {} vs dst {}",
                    indices.dims()[d],
                    shape.dims()[d]
                )));
            }
        }
        let dst = Self::zeros(device, shape.clone(), DType::F32)?;
        let src_c = if src.dtype() == DType::F32 {
            src.contiguous()?
        } else {
            src.to_dtype(DType::F32)?.contiguous()?
        };
        let idx_c = indices.contiguous()?;
        let outer: usize = shape.dims()[..ax].iter().product();
        let dst_dim = shape.dims()[ax];
        let idx_dim = indices.dims()[ax];
        let inner: usize = shape.dims()[ax + 1..].iter().product();
        device.enqueue(QueuedPrim::Ext(ExtQueuedPrim::ScatterNd {
            src: Arc::clone(&src_c.storage),
            indices: Arc::clone(&idx_c.storage),
            dst: Arc::clone(&dst.storage),
            params: ExtScatterNdParams {
                outer: to_u32(outer, "scatter_nd outer")?,
                dst_dim: to_u32(dst_dim, "scatter_nd dst_dim")?,
                idx_dim: to_u32(idx_dim, "scatter_nd idx_dim")?,
                inner: to_u32(inner, "scatter_nd inner")?,
                accumulate: 1,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        }))?;
        if dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(dtype)
        }
    }

    /// Zero-sync N-D `index_put` along `dim`: scatters `values` into `self` at `indices` (`I32`),
    /// either accumulating (`accumulate = true`) or overwriting (`accumulate = false`).
    ///
    /// # Errors
    /// Propagates shape, dtype, or execution errors.
    pub fn index_put(
        &self,
        dim: i32,
        indices: &Self,
        values: &Self,
        accumulate: bool,
    ) -> Result<Self> {
        self.scatter_nd_impl(dim, indices, values, accumulate)
    }

    fn scatter_nd_impl(
        &self,
        dim: i32,
        indices: &Self,
        src: &Self,
        accumulate: bool,
    ) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        if indices.dtype() != DType::I32 {
            return Err(TensorError::DType {
                expected: "I32",
                got: indices.dtype(),
            });
        }
        if indices.dims() != src.dims() || indices.rank() != self.rank() {
            return Err(TensorError::Shape(format!(
                "scatter_nd expects indices {:?} == src {:?} with rank {}",
                indices.dims(),
                src.dims(),
                self.rank()
            )));
        }
        for d in 0..self.rank() {
            if d != ax && indices.dims()[d] != self.dims()[d] {
                return Err(TensorError::Shape(format!(
                    "scatter_nd dim {d} mismatch: indices {} vs dst {}",
                    indices.dims()[d],
                    self.dims()[d]
                )));
            }
        }
        let orig_dtype = self.dtype();
        let dst = if orig_dtype == DType::F32 {
            self.contiguous()?.clone_deep()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let src_c = if src.dtype() == DType::F32 {
            src.contiguous()?
        } else {
            src.to_dtype(DType::F32)?.contiguous()?
        };
        let idx_c = indices.contiguous()?;
        let outer: usize = self.dims()[..ax].iter().product();
        let dst_dim = self.dims()[ax];
        let idx_dim = indices.dims()[ax];
        let inner: usize = self.dims()[ax + 1..].iter().product();

        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::ScatterNd {
                src: Arc::clone(&src_c.storage),
                indices: Arc::clone(&idx_c.storage),
                dst: Arc::clone(&dst.storage),
                params: ExtScatterNdParams {
                    outer: to_u32(outer, "scatter_nd outer")?,
                    dst_dim: to_u32(dst_dim, "scatter_nd dst_dim")?,
                    idx_dim: to_u32(idx_dim, "scatter_nd idx_dim")?,
                    inner: to_u32(inner, "scatter_nd inner")?,
                    accumulate: u32::from(accumulate),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            }))?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Deep copy of a contiguous F32 tensor on device (zero host sync).
    fn clone_deep(&self) -> Result<Self> {
        let src = self.contiguous()?;
        let dst = Self::alloc_uninit(&self.device, src.shape().clone(), src.dtype())?;
        self.device.enqueue(QueuedPrim::StridedCopy {
            src: Arc::clone(&src.storage),
            dst: Arc::clone(&dst.storage),
            layout: src.layout.clone(),
        })?;
        Ok(dst)
    }

    /// Zero-sync 2D max pooling forward returning `(output [N, C, OH, OW], argmax_idx I32)`.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn max_pool2d_fwd(
        &self,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        out_hw: (usize, usize),
    ) -> Result<(Self, Self)> {
        if self.rank() != 4 {
            return Err(TensorError::Shape(format!(
                "max_pool2d_fwd expects 4D NCHW input, got {:?}",
                self.dims()
            )));
        }
        if kernel.0 == 0 || kernel.1 == 0 || stride.0 == 0 || stride.1 == 0 {
            return Err(TensorError::InvalidArg(
                "max_pool2d_fwd kernel and stride must be non-zero".to_owned(),
            ));
        }
        let src = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let (n, c, h, w) = (src.dims()[0], src.dims()[1], src.dims()[2], src.dims()[3]);
        let (oh, ow) = out_hw;
        let dst = Self::alloc_uninit(&self.device, [n, c, oh, ow], DType::F32)?;
        let argmax = Self::alloc_uninit(&self.device, [n, c, oh, ow], DType::I32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::MaxPool2dFwd {
                src: Arc::clone(&src.storage),
                dst: Arc::clone(&dst.storage),
                argmax_idx: Arc::clone(&argmax.storage),
                params: ExtPool2dParams {
                    n: to_u32(n, "n")?,
                    c: to_u32(c, "c")?,
                    h: to_u32(h, "h")?,
                    w: to_u32(w, "w")?,
                    oh: to_u32(oh, "oh")?,
                    ow: to_u32(ow, "ow")?,
                    kh: to_u32(kernel.0, "kh")?,
                    kw: to_u32(kernel.1, "kw")?,
                    sh: to_u32(stride.0, "sh")?,
                    sw: to_u32(stride.1, "sw")?,
                    ph: to_u32(padding.0, "ph")?,
                    pw: to_u32(padding.1, "pw")?,
                },
            }))?;
        let out = if self.dtype() == DType::F32 {
            dst
        } else {
            dst.to_dtype(self.dtype())?
        };
        Ok((out, argmax))
    }

    /// Zero-sync 2D max pooling backward scattering `self` (`g_out`) into `in_dims` using
    /// device `argmax_idx`.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn max_pool2d_bwd(&self, argmax_idx: &Self, in_dims: &[usize]) -> Result<Self> {
        if argmax_idx.dtype() != DType::I32 {
            return Err(TensorError::DType {
                expected: "i32",
                got: argmax_idx.dtype(),
            });
        }
        if argmax_idx.numel() != self.numel() {
            return Err(TensorError::Shape(format!(
                "max_pool2d_bwd argmax_idx numel {} != grad_out numel {}",
                argmax_idx.numel(),
                self.numel()
            )));
        }
        let g = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let idx = argmax_idx.contiguous()?;
        let dx = Self::zeros(&self.device, in_dims, DType::F32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::MaxPool2dBwd {
                g_out: Arc::clone(&g.storage),
                argmax_idx: Arc::clone(&idx.storage),
                dx: Arc::clone(&dx.storage),
                out_numel: g.numel(),
            }))?;
        if self.dtype() == DType::F32 {
            Ok(dx)
        } else {
            dx.to_dtype(self.dtype())
        }
    }

    /// Zero-sync 2D average pooling (or adaptive average pooling when `adaptive = true`) forward.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn avg_pool2d_fwd(
        &self,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        out_hw: (usize, usize),
        adaptive: bool,
    ) -> Result<Self> {
        if self.rank() != 4 {
            return Err(TensorError::Shape(format!(
                "avg_pool2d_fwd expects 4D NCHW input, got {:?}",
                self.dims()
            )));
        }
        if !adaptive && (kernel.0 == 0 || kernel.1 == 0 || stride.0 == 0 || stride.1 == 0) {
            return Err(TensorError::InvalidArg(
                "avg_pool2d_fwd kernel and stride must be non-zero".to_owned(),
            ));
        }
        if adaptive
            && (out_hw.0 == 0 || out_hw.1 == 0 || self.dims()[2] == 0 || self.dims()[3] == 0)
        {
            return Err(TensorError::InvalidArg(
                "adaptive_avg_pool2d_fwd input and output spatial dims must be non-zero".to_owned(),
            ));
        }
        let src = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let (n, c, h, w) = (src.dims()[0], src.dims()[1], src.dims()[2], src.dims()[3]);
        let (oh, ow) = out_hw;
        let dst = Self::alloc_uninit(&self.device, [n, c, oh, ow], DType::F32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::AvgPool2dFwd {
                src: Arc::clone(&src.storage),
                dst: Arc::clone(&dst.storage),
                params: ExtPool2dParams {
                    n: to_u32(n, "n")?,
                    c: to_u32(c, "c")?,
                    h: to_u32(h, "h")?,
                    w: to_u32(w, "w")?,
                    oh: to_u32(oh, "oh")?,
                    ow: to_u32(ow, "ow")?,
                    kh: to_u32(kernel.0, "kh")?,
                    kw: to_u32(kernel.1, "kw")?,
                    sh: to_u32(stride.0, "sh")?,
                    sw: to_u32(stride.1, "sw")?,
                    ph: to_u32(padding.0, "ph")?,
                    pw: to_u32(padding.1, "pw")?,
                },
                adaptive,
            }))?;
        if self.dtype() == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(self.dtype())
        }
    }

    /// Zero-sync 2D average pooling (or adaptive average pooling) backward.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn avg_pool2d_bwd(
        &self,
        in_dims: &[usize],
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        adaptive: bool,
    ) -> Result<Self> {
        if self.rank() != 4 || in_dims.len() != 4 {
            return Err(TensorError::Shape(format!(
                "avg_pool2d_bwd expects 4D grad and in_dims, got {:?} and {:?}",
                self.dims(),
                in_dims
            )));
        }
        if !adaptive && (kernel.0 == 0 || kernel.1 == 0 || stride.0 == 0 || stride.1 == 0) {
            return Err(TensorError::InvalidArg(
                "avg_pool2d_bwd kernel and stride must be non-zero".to_owned(),
            ));
        }
        if adaptive
            && (self.dims()[2] == 0 || self.dims()[3] == 0 || in_dims[2] == 0 || in_dims[3] == 0)
        {
            return Err(TensorError::InvalidArg(
                "adaptive_avg_pool2d_bwd spatial dims must be non-zero".to_owned(),
            ));
        }
        let g = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let (n, c, h, w) = (in_dims[0], in_dims[1], in_dims[2], in_dims[3]);
        let (oh, ow) = (g.dims()[2], g.dims()[3]);
        let dx = Self::zeros(&self.device, in_dims, DType::F32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::AvgPool2dBwd {
                g_out: Arc::clone(&g.storage),
                dx: Arc::clone(&dx.storage),
                params: ExtPool2dParams {
                    n: to_u32(n, "n")?,
                    c: to_u32(c, "c")?,
                    h: to_u32(h, "h")?,
                    w: to_u32(w, "w")?,
                    oh: to_u32(oh, "oh")?,
                    ow: to_u32(ow, "ow")?,
                    kh: to_u32(kernel.0, "kh")?,
                    kw: to_u32(kernel.1, "kw")?,
                    sh: to_u32(stride.0, "sh")?,
                    sw: to_u32(stride.1, "sw")?,
                    ph: to_u32(padding.0, "ph")?,
                    pw: to_u32(padding.1, "pw")?,
                },
                adaptive,
            }))?;
        if self.dtype() == DType::F32 {
            Ok(dx)
        } else {
            dx.to_dtype(self.dtype())
        }
    }

    /// Zero-sync bilinear 2D `grid_sample` forward (`self: [N, C, IH, IW]`, `grid: [N, OH, OW,
    /// 2]`).
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn grid_sample_2d_fwd(&self, grid: &Self, align_corners: bool) -> Result<Self> {
        if self.rank() != 4
            || grid.rank() != 4
            || grid.dims()[0] != self.dims()[0]
            || grid.dims()[3] != 2
        {
            return Err(TensorError::Shape(format!(
                "grid_sample_2d_fwd expects [N,C,IH,IW] and [N,OH,OW,2], got {:?} and {:?}",
                self.dims(),
                grid.dims()
            )));
        }
        let inp = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let gr = if grid.dtype() == DType::F32 {
            grid.contiguous()?
        } else {
            grid.to_dtype(DType::F32)?.contiguous()?
        };
        let (n, c, ih, iw) = (inp.dims()[0], inp.dims()[1], inp.dims()[2], inp.dims()[3]);
        let (oh, ow) = (gr.dims()[1], gr.dims()[2]);
        let dst = Self::alloc_uninit(&self.device, [n, c, oh, ow], DType::F32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::GridSample2dFwd {
                inp: Arc::clone(&inp.storage),
                grid: Arc::clone(&gr.storage),
                dst: Arc::clone(&dst.storage),
                params: ExtGridSampleParams {
                    n: to_u32(n, "n")?,
                    c: to_u32(c, "c")?,
                    ih: to_u32(ih, "ih")?,
                    iw: to_u32(iw, "iw")?,
                    oh: to_u32(oh, "oh")?,
                    ow: to_u32(ow, "ow")?,
                    align_corners: u32::from(align_corners),
                    compute_d_input: 0,
                },
            }))?;
        if self.dtype() == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(self.dtype())
        }
    }

    /// Zero-sync bilinear 2D `grid_sample` backward returning `(d_input, d_grid)`.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn grid_sample_2d_bwd(
        &self,
        grid: &Self,
        g_out: &Self,
        align_corners: bool,
        compute_d_input: bool,
    ) -> Result<(Self, Self)> {
        if self.rank() != 4
            || grid.rank() != 4
            || g_out.rank() != 4
            || grid.dims()[0] != self.dims()[0]
            || grid.dims()[3] != 2
            || g_out.dims()
                != [
                    self.dims()[0],
                    self.dims()[1],
                    grid.dims()[1],
                    grid.dims()[2],
                ]
        {
            return Err(TensorError::Shape(format!(
                "grid_sample_2d_bwd shape mismatch: inp={:?}, grid={:?}, g_out={:?}",
                self.dims(),
                grid.dims(),
                g_out.dims()
            )));
        }
        let inp = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let gr = if grid.dtype() == DType::F32 {
            grid.contiguous()?
        } else {
            grid.to_dtype(DType::F32)?.contiguous()?
        };
        let go = if g_out.dtype() == DType::F32 {
            g_out.contiguous()?
        } else {
            g_out.to_dtype(DType::F32)?.contiguous()?
        };
        let (n, c, ih, iw) = (inp.dims()[0], inp.dims()[1], inp.dims()[2], inp.dims()[3]);
        let (oh, ow) = (gr.dims()[1], gr.dims()[2]);
        let d_inp = if compute_d_input {
            Self::zeros(&self.device, [n, c, ih, iw], DType::F32)?
        } else {
            Self::zeros(&self.device, [1], DType::F32)?
        };
        let d_grid = Self::alloc_uninit(&self.device, [n, oh, ow, 2], DType::F32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::GridSample2dBwd {
                inp: Arc::clone(&inp.storage),
                grid: Arc::clone(&gr.storage),
                g_out: Arc::clone(&go.storage),
                d_inp: Arc::clone(&d_inp.storage),
                d_grid: Arc::clone(&d_grid.storage),
                params: ExtGridSampleParams {
                    n: to_u32(n, "n")?,
                    c: to_u32(c, "c")?,
                    ih: to_u32(ih, "ih")?,
                    iw: to_u32(iw, "iw")?,
                    oh: to_u32(oh, "oh")?,
                    ow: to_u32(ow, "ow")?,
                    align_corners: u32::from(align_corners),
                    compute_d_input: u32::from(compute_d_input),
                },
            }))?;
        let d_inp_out = if self.dtype() == DType::F32 {
            d_inp
        } else {
            d_inp.to_dtype(self.dtype())?
        };
        let d_grid_out = if grid.dtype() == DType::F32 {
            d_grid
        } else {
            d_grid.to_dtype(grid.dtype())?
        };
        Ok((d_inp_out, d_grid_out))
    }

    /// Zero-sync 1D/2D/3D `im2col_3d` (`x: [N, C, D, H, W] -> col: [N, C*KD*KH*KW, DO*HO*WO]`).
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_3d(
        &self,
        in_dhw: (usize, usize, usize),
        kernel: (usize, usize, usize),
        out_dhw: (usize, usize, usize),
        stride: (usize, usize, usize),
        padding: (usize, usize, usize),
        dilation: (usize, usize, usize),
    ) -> Result<Self> {
        if self.rank() < 2 {
            return Err(TensorError::Shape(format!(
                "im2col_3d expects rank >= 2, got {:?}",
                self.dims()
            )));
        }
        let src = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let (batch, c_in) = (src.dims()[0], src.dims()[1]);
        let expected_numel = batch * c_in * in_dhw.0 * in_dhw.1 * in_dhw.2;
        if src.numel() != expected_numel {
            return Err(TensorError::Shape(format!(
                "im2col_3d numel {} != expected {expected_numel}",
                src.numel()
            )));
        }
        let k_vol = kernel.0 * kernel.1 * kernel.2;
        let out_vol = out_dhw.0 * out_dhw.1 * out_dhw.2;
        let col = Self::alloc_uninit(&self.device, [batch, c_in * k_vol, out_vol], DType::F32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::Im2Col3d {
                x: Arc::clone(&src.storage),
                col: Arc::clone(&col.storage),
                params: ExtIm2Col3dParams {
                    batch: to_u32(batch, "batch")?,
                    c_in: to_u32(c_in, "c_in")?,
                    d_in: to_u32(in_dhw.0, "d_in")?,
                    h_in: to_u32(in_dhw.1, "h_in")?,
                    w_in: to_u32(in_dhw.2, "w_in")?,
                    kd: to_u32(kernel.0, "kd")?,
                    kh: to_u32(kernel.1, "kh")?,
                    kw: to_u32(kernel.2, "kw")?,
                    d_out: to_u32(out_dhw.0, "d_out")?,
                    h_out: to_u32(out_dhw.1, "h_out")?,
                    w_out: to_u32(out_dhw.2, "w_out")?,
                    sd: to_u32(stride.0, "sd")?,
                    sh: to_u32(stride.1, "sh")?,
                    sw: to_u32(stride.2, "sw")?,
                    pd: to_u32(padding.0, "pd")?,
                    ph: to_u32(padding.1, "ph")?,
                    pw: to_u32(padding.2, "pw")?,
                    dd: to_u32(dilation.0, "dd")?,
                    dh: to_u32(dilation.1, "dh")?,
                    dw: to_u32(dilation.2, "dw")?,
                },
            }))?;
        if self.dtype() == DType::F32 {
            Ok(col)
        } else {
            col.to_dtype(self.dtype())
        }
    }

    /// Zero-sync 1D/2D/3D `col2im_3d` (`self: [N, C*KD*KH*KW, DO*HO*WO] -> dx: [N, C, D, H, W]`).
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn col2im_3d(
        &self,
        batch: usize,
        c_in: usize,
        in_dhw: (usize, usize, usize),
        kernel: (usize, usize, usize),
        out_dhw: (usize, usize, usize),
        stride: (usize, usize, usize),
        padding: (usize, usize, usize),
        dilation: (usize, usize, usize),
    ) -> Result<Self> {
        let col = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let dx = Self::zeros(
            &self.device,
            [batch, c_in, in_dhw.0, in_dhw.1, in_dhw.2],
            DType::F32,
        )?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::Col2Im3d {
                col: Arc::clone(&col.storage),
                dx: Arc::clone(&dx.storage),
                params: ExtIm2Col3dParams {
                    batch: to_u32(batch, "batch")?,
                    c_in: to_u32(c_in, "c_in")?,
                    d_in: to_u32(in_dhw.0, "d_in")?,
                    h_in: to_u32(in_dhw.1, "h_in")?,
                    w_in: to_u32(in_dhw.2, "w_in")?,
                    kd: to_u32(kernel.0, "kd")?,
                    kh: to_u32(kernel.1, "kh")?,
                    kw: to_u32(kernel.2, "kw")?,
                    d_out: to_u32(out_dhw.0, "d_out")?,
                    h_out: to_u32(out_dhw.1, "h_out")?,
                    w_out: to_u32(out_dhw.2, "w_out")?,
                    sd: to_u32(stride.0, "sd")?,
                    sh: to_u32(stride.1, "sh")?,
                    sw: to_u32(stride.2, "sw")?,
                    pd: to_u32(padding.0, "pd")?,
                    ph: to_u32(padding.1, "ph")?,
                    pw: to_u32(padding.2, "pw")?,
                    dd: to_u32(dilation.0, "dd")?,
                    dh: to_u32(dilation.1, "dh")?,
                    dw: to_u32(dilation.2, "dw")?,
                },
            }))?;
        if self.dtype() == DType::F32 {
            Ok(dx)
        } else {
            dx.to_dtype(self.dtype())
        }
    }

    /// Zero-sync overlap-add (`self: [B, frames, n_fft]`, `win: [n_fft]` -> `[B, sig_len]`).
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn overlap_add_1d(
        &self,
        win: &Self,
        batch: usize,
        frames: usize,
        n_fft: usize,
        hop_length: usize,
        sig_len: usize,
    ) -> Result<Self> {
        let fg = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let w = if win.dtype() == DType::F32 {
            win.contiguous()?
        } else {
            win.to_dtype(DType::F32)?.contiguous()?
        };
        let dx = Self::zeros(&self.device, [batch, sig_len], DType::F32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::OverlapAdd1d {
                frame_grads: Arc::clone(&fg.storage),
                win: Arc::clone(&w.storage),
                dx: Arc::clone(&dx.storage),
                params: ExtStftFrameParams {
                    batch: to_u32(batch, "batch")?,
                    sig_len: to_u32(sig_len, "sig_len")?,
                    frames: to_u32(frames, "frames")?,
                    n_fft: to_u32(n_fft, "n_fft")?,
                    hop_length: to_u32(hop_length, "hop_length")?,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            }))?;
        Ok(dx)
    }

    // ---- Complex64 (`[..., 2]` interleaved `(re, im)`) zero-sync GPU algebra ----

    /// Complex elementwise multiplication on `[..., 2]` `(re, im)` tensors (`(a+ib)(c+id)`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if trailing dim is not `2`.
    pub fn complex_mul(&self, other: &Self) -> Result<Self> {
        if self.rank() == 0
            || other.rank() == 0
            || *self.dims().last().unwrap_or(&0) != 2
            || *other.dims().last().unwrap_or(&0) != 2
        {
            return Err(TensorError::Shape(format!(
                "complex_mul expects trailing dim 2, got {:?} and {:?}",
                self.dims(),
                other.dims()
            )));
        }
        let a_re = self.narrow(-1, 0, 1)?;
        let a_im = self.narrow(-1, 1, 1)?;
        let b_re = other.narrow(-1, 0, 1)?;
        let b_im = other.narrow(-1, 1, 1)?;
        let out_re = a_re.mul(&b_re)?.sub(&a_im.mul(&b_im)?)?;
        let out_im = a_re.mul(&b_im)?.add(&a_im.mul(&b_re)?)?;
        Self::cat(&[&out_re, &out_im], -1)
    }

    /// Complex conjugate `(re, -im)` on `[..., 2]` tensor.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if trailing dim is not `2`.
    pub fn complex_conj(&self) -> Result<Self> {
        if self.rank() == 0 || *self.dims().last().unwrap_or(&0) != 2 {
            return Err(TensorError::Shape(format!(
                "complex_conj expects trailing dim 2, got {:?}",
                self.dims()
            )));
        }
        let last = (self.rank() - 1) as i32;
        let re = self.narrow(last, 0, 1)?;
        let im = self.narrow(last, 1, 1)?.neg()?;
        Self::cat(&[&re, &im], last)
    }

    /// Complex magnitude `sqrt(re^2 + im^2)` returning `[...]` (drops trailing `2`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if trailing dim is not `2`.
    pub fn complex_abs(&self) -> Result<Self> {
        if self.rank() == 0 || *self.dims().last().unwrap_or(&0) != 2 {
            return Err(TensorError::Shape(format!(
                "complex_abs expects trailing dim 2, got {:?}",
                self.dims()
            )));
        }
        self.square()?.sum_dim(-1, false)?.sqrt()
    }
}
