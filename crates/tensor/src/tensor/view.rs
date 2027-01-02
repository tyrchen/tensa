//! Zero-copy strided views, contiguity/dtype casting, and structural ops (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{Backend, DType};

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    layout::{Layout, Shape},
    prim_ops::{PrimBackend, QueuedPrim},
};

impl<B: Backend> Tensor<B> {
    // ---- Zero-copy view ops ----

    /// Zero-copy view into `new_shape` (requires contiguous layout).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if non-contiguous or element count differs.
    pub fn view(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let layout = self.layout.view(new_shape)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy swap of two dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DimOutOfRange`] on invalid axes.
    pub fn transpose(&self, dim0: i32, dim1: i32) -> Result<Self> {
        let layout = self.layout.transpose(dim0, dim1)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Shorthand 2D transpose (`transpose(0, 1)`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if rank is not 2.
    pub fn t(&self) -> Result<Self> {
        if self.rank() != 2 {
            return Err(TensorError::Shape(format!(
                "t() expects a 2D tensor, got rank {}",
                self.rank()
            )));
        }
        self.transpose(0, 1)
    }

    /// Zero-copy arbitrary axis permutation.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `order` is not a permutation of `0..rank`.
    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        let layout = self.layout.permute(order)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy insertion of a size-1 axis at `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DimOutOfRange`] if `dim` is out of bounds.
    pub fn unsqueeze(&self, dim: i32) -> Result<Self> {
        let layout = self.layout.unsqueeze(dim)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy removal of size-1 dimension `dim` (or all size-1 axes if `None`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if the requested axis does not have size `1`.
    pub fn squeeze(&self, dim: Option<i32>) -> Result<Self> {
        let layout = self.layout.squeeze(dim)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy slice `start..start + len` along `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] or [`TensorError::DimOutOfRange`] on invalid bounds.
    pub fn narrow(&self, dim: i32, start: usize, len: usize) -> Result<Self> {
        let layout = self.layout.narrow(dim, start, len)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy broadcast view onto `target`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn broadcast_to(&self, target: &[usize]) -> Result<Self> {
        let layout = self.layout.broadcast_to(target)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }
}

impl<B: PrimBackend> Tensor<B> {
    // ---- Contiguity, reshape, casting ----

    /// Returns the number of live references sharing this tensor's backing storage.
    #[must_use]
    pub fn storage_strong_count(&self) -> usize {
        Arc::strong_count(&self.storage)
    }

    /// Returns whether `self` and `other` share the exact same backing storage allocation.
    #[must_use]
    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    /// Opaque identity of the backing storage allocation (useful for zero-copy aliasing checks
    /// without bumping the storage reference count).
    #[must_use]
    pub fn storage_ptr_id(&self) -> usize {
        Arc::as_ptr(&self.storage) as usize
    }

    /// Returns the number of external (non-queue) references sharing this tensor's backing
    /// storage (`Arc::strong_count` minus references held exclusively by pending ops in the
    /// device's ordered lazy command queue, `clade:DES-539` §2B).
    #[must_use]
    pub fn storage_external_strong_count(&self) -> usize {
        let storage_id = self.storage_ptr_id();
        let queued = self.device.queued_storage_ref_count(storage_id);
        Arc::strong_count(&self.storage).saturating_sub(queued)
    }

    /// Returns a freshly allocated zero-offset contiguous copy of this tensor's elements,
    /// guaranteed to own unique backing storage (`storage_strong_count() == 1`).
    ///
    /// # Errors
    ///
    /// Propagates allocation or copy errors.
    pub fn deep_copy(&self) -> Result<Self> {
        let contig = self.contiguous()?;
        if contig.dtype == DType::F32 {
            let dst = Self::alloc_uninit(&self.device, contig.shape().clone(), DType::F32)?;
            self.device.enqueue(QueuedPrim::StridedCopy {
                src: Arc::clone(&contig.storage),
                dst: Arc::clone(&dst.storage),
                layout: contig.layout.clone(),
            })?;
            return Ok(dst);
        }
        if contig.dtype == DType::I32 {
            let dst = Self::alloc_uninit(&self.device, contig.shape().clone(), DType::I32)?;
            self.device.enqueue(QueuedPrim::Ext(
                crate::prim_ops::ext::ExtQueuedPrim::StridedCopyI32 {
                    src: Arc::clone(&contig.storage),
                    dst: Arc::clone(&dst.storage),
                    layout: contig.layout.clone(),
                },
            ))?;
            return Ok(dst);
        }
        if contig.dtype == DType::BF16 || contig.dtype == DType::F16 {
            return contig.to_dtype(DType::F32)?.to_dtype(contig.dtype);
        }
        let nbytes = contig.numel() * contig.dtype.byte_size();
        if nbytes == 0 {
            return Self::alloc_uninit(&self.device, contig.shape().clone(), contig.dtype);
        }
        self.device.flush()?;
        let mut tmp = vec![0_u8; nbytes];
        self.device
            .backend()
            .read_device_bytes_at(contig.storage.buffer(), 0, &mut tmp)?;
        let storage = Arc::new(
            self.device
                .allocator
                .from_slice(&tmp, self.device.placement)?,
        );
        Ok(Self {
            device: self.device.clone(),
            storage,
            layout: Layout::contiguous(contig.shape().clone()),
            dtype: contig.dtype,
        })
    }

    /// Returns a zero-offset contiguous copy if strided/offset, or a zero-copy clone if already
    /// zero-offset contiguous.
    ///
    /// # Errors
    ///
    /// Propagates allocation or strided-copy errors.
    pub fn contiguous(&self) -> Result<Self> {
        if self.layout.is_zero_offset_contiguous() {
            return Ok(self.clone());
        }
        if self.dtype == DType::F32 {
            let dst = Self::alloc_uninit(&self.device, self.shape().clone(), DType::F32)?;
            self.device.enqueue(QueuedPrim::StridedCopy {
                src: Arc::clone(&self.storage),
                dst: Arc::clone(&dst.storage),
                layout: self.layout.clone(),
            })?;
            return Ok(dst);
        }
        if self.dtype == DType::BF16 || self.dtype == DType::F16 {
            let dst = Self::alloc_uninit(&self.device, self.shape().clone(), self.dtype)?;
            self.device.enqueue(QueuedPrim::Ext(
                crate::prim_ops::ext::ExtQueuedPrim::StridedCopyU16 {
                    src: Arc::clone(&self.storage),
                    dst: Arc::clone(&dst.storage),
                    layout: self.layout.clone(),
                },
            ))?;
            return Ok(dst);
        }
        if self.dtype == DType::I32 || self.dtype == DType::U32 {
            let dst = Self::alloc_uninit(&self.device, self.shape().clone(), self.dtype)?;
            self.device.enqueue(QueuedPrim::Ext(
                crate::prim_ops::ext::ExtQueuedPrim::StridedCopyI32 {
                    src: Arc::clone(&self.storage),
                    dst: Arc::clone(&dst.storage),
                    layout: self.layout.clone(),
                },
            ))?;
            return Ok(dst);
        }
        Err(TensorError::DType {
            expected: "F32, BF16, F16, I32, or U32",
            got: self.dtype,
        })
    }

    /// Reshapes `self` to `new_shape`, avoiding copies whenever contiguous.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `new_shape.numel() != self.numel()`.
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = new_shape.into();
        if self.is_contiguous() {
            self.view(new_shape)
        } else {
            self.contiguous()?.view(new_shape)
        }
    }

    /// Flattens axes `start_dim..=end_dim` into a single axis.
    ///
    /// # Errors
    ///
    /// Propagates dimension validation errors.
    pub fn flatten(&self, start_dim: i32, end_dim: i32) -> Result<Self> {
        let s = self.shape().normalize_dim(start_dim)?;
        let e = self.shape().normalize_dim(end_dim)?;
        if s > e {
            return Err(TensorError::Shape(format!(
                "flatten start_dim {s} > end_dim {e}"
            )));
        }
        let mut new_dims = Vec::with_capacity(self.rank() - (e - s));
        new_dims.extend_from_slice(&self.dims()[..s]);
        let flat: usize = self.dims()[s..=e].iter().product();
        new_dims.push(flat);
        new_dims.extend_from_slice(&self.dims()[e + 1..]);
        self.reshape(new_dims)
    }

    /// Casts `self` to `target` dtype (`F32`, `BF16`, `F16`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DType`] on unsupported cast pairs.
    pub fn to_dtype(&self, target: DType) -> Result<Self> {
        if self.dtype == target {
            return Ok(self.clone());
        }
        let src = self.contiguous()?;
        match (src.dtype, target) {
            (DType::F32, DType::BF16 | DType::F16) | (DType::BF16 | DType::F16, DType::F32) => {
                let dst = Self::alloc_uninit(&self.device, src.shape().clone(), target)?;
                self.device.enqueue(QueuedPrim::Cast {
                    src: Arc::clone(&src.storage),
                    src_dtype: src.dtype,
                    dst: Arc::clone(&dst.storage),
                    dst_dtype: target,
                    count: src.numel(),
                })?;
                Ok(dst)
            }
            (DType::I32, DType::F32) => {
                let dst = Self::alloc_uninit(&self.device, src.shape().clone(), DType::F32)?;
                self.device.enqueue(QueuedPrim::Ext(
                    crate::prim_ops::ext::ExtQueuedPrim::CastI32ToF32 {
                        src: Arc::clone(&src.storage),
                        dst: Arc::clone(&dst.storage),
                        count: src.numel(),
                    },
                ))?;
                Ok(dst)
            }
            (DType::BF16, DType::F16) | (DType::F16, DType::BF16) => {
                src.to_dtype(DType::F32)?.to_dtype(target)
            }
            _ => Err(TensorError::DType {
                expected: "F32, BF16, F16, or I32->F32",
                got: target,
            }),
        }
    }

    // ---- Structural ops: cat, stack, split, chunk, pad, tril, triu ----

    /// Concatenates `tensors` along `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `tensors` is empty or non-concat axes mismatch.
    pub fn cat(tensors: &[&Self], dim: i32) -> Result<Self> {
        let first = *tensors.first().ok_or_else(|| {
            TensorError::InvalidArg("cat requires at least one tensor".to_owned())
        })?;
        let ax = first.shape().normalize_dim(dim)?;
        let rank = first.rank();
        let dtype = first.dtype;
        let mut total_ax = 0_usize;
        for t in tensors {
            if t.rank() != rank {
                return Err(TensorError::Shape(format!(
                    "cat rank mismatch: {} vs {}",
                    t.rank(),
                    rank
                )));
            }
            if t.dtype != dtype {
                return Err(TensorError::DType {
                    expected: "matching dtypes in cat",
                    got: t.dtype,
                });
            }
            for d in 0..rank {
                if d != ax && t.dims()[d] != first.dims()[d] {
                    return Err(TensorError::Shape(format!(
                        "cat dim {d} mismatch: {} vs {}",
                        t.dims()[d],
                        first.dims()[d]
                    )));
                }
            }
            total_ax += t.dims()[ax];
        }
        let mut out_dims = first.dims().to_vec();
        out_dims[ax] = total_ax;
        let outer: usize = out_dims[..ax].iter().product();
        let inner: usize = out_dims[ax + 1..].iter().product();
        let is_u16 = matches!(dtype, DType::BF16 | DType::F16);
        let is_u32 = matches!(dtype, DType::F32 | DType::I32 | DType::U32);
        if !is_u16 && !is_u32 {
            return Err(TensorError::DType {
                expected: "F32, BF16, F16, I32, or U32",
                got: dtype,
            });
        }

        // Zero-sync full-grid GPU slice copy (`CatSliceI32` for 32-bit, `CatSliceU16` for 16-bit)
        // in native dtype — zero BF16->F32 upcast, zero host index upload, full SM occupancy.
        let out = Self::alloc_uninit(&first.device, out_dims, dtype)?;
        let mut ax_cursor = 0_usize;
        for t in tensors {
            let t_ax = t.dims()[ax];
            if t_ax == 0 || outer == 0 || inner == 0 {
                ax_cursor += t_ax;
                continue;
            }
            let mut src_c = t.contiguous()?;
            if !first.device.same_backend(&src_c.device) {
                if dtype == DType::I32 {
                    let host = src_c.to_vec_i32()?;
                    src_c = Self::from_slice_i32(&first.device, &host, src_c.dims())?;
                } else {
                    let host = src_c.to_vec_f32()?;
                    src_c = Self::from_slice_f32(&first.device, &host, src_c.dims())?;
                    if dtype != DType::F32 {
                        src_c = src_c.to_dtype(dtype)?;
                    }
                }
            } else if !first.device.same_queue(&src_c.device) {
                src_c.device.flush()?;
            }
            let params = crate::prim_ops::ext::ExtCatSliceParams {
                outer: u32::try_from(outer).map_err(|_| {
                    TensorError::InvalidArg(format!("cat outer={outer} exceeds u32"))
                })?,
                src_dim: u32::try_from(t_ax).map_err(|_| {
                    TensorError::InvalidArg(format!("cat src_dim={t_ax} exceeds u32"))
                })?,
                dst_dim: u32::try_from(total_ax).map_err(|_| {
                    TensorError::InvalidArg(format!("cat dst_dim={total_ax} exceeds u32"))
                })?,
                dst_offset: u32::try_from(ax_cursor).map_err(|_| {
                    TensorError::InvalidArg(format!("cat dst_offset={ax_cursor} exceeds u32"))
                })?,
                inner: u32::try_from(inner).map_err(|_| {
                    TensorError::InvalidArg(format!("cat inner={inner} exceeds u32"))
                })?,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let prim = if is_u16 {
                crate::prim_ops::ext::ExtQueuedPrim::CatSliceU16 {
                    src: Arc::clone(&src_c.storage),
                    dst: Arc::clone(&out.storage),
                    params,
                }
            } else {
                crate::prim_ops::ext::ExtQueuedPrim::CatSliceI32 {
                    src: Arc::clone(&src_c.storage),
                    dst: Arc::clone(&out.storage),
                    params,
                }
            };
            first.device.enqueue(QueuedPrim::Ext(prim))?;
            ax_cursor += t_ax;
        }
        Ok(out)
    }

    /// Stacks equal-shaped `tensors` along a newly inserted axis `dim`.
    ///
    /// # Errors
    ///
    /// Propagates shape or dimension errors.
    pub fn stack(tensors: &[&Self], dim: i32) -> Result<Self> {
        let mut unsqueezed = Vec::with_capacity(tensors.len());
        for t in tensors {
            unsqueezed.push(t.unsqueeze(dim)?);
        }
        let refs: Vec<&Self> = unsqueezed.iter().collect();
        Self::cat(&refs, dim)
    }

    /// Splits `self` into zero-copy views of size `chunk_size` along `dim` (last chunk may be
    /// smaller).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidArg`] if `chunk_size == 0`.
    pub fn split(&self, chunk_size: usize, dim: i32) -> Result<Vec<Self>> {
        if chunk_size == 0 {
            return Err(TensorError::InvalidArg(
                "split chunk_size must be > 0".to_owned(),
            ));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let size = self.dims()[ax];
        let mut out = Vec::new();
        let mut start = 0;
        while start < size {
            let len = chunk_size.min(size - start);
            out.push(self.narrow(dim, start, len)?);
            start += len;
        }
        Ok(out)
    }

    /// Splits `self` into up to `chunks` roughly equal zero-copy views along `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidArg`] if `chunks == 0`.
    pub fn chunk(&self, chunks: usize, dim: i32) -> Result<Vec<Self>> {
        if chunks == 0 {
            return Err(TensorError::InvalidArg("chunks must be > 0".to_owned()));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let size = self.dims()[ax];
        let chunk_size = size.div_ceil(chunks).max(1);
        self.split(chunk_size, dim)
    }

    /// Constant N-D padding with `(before, after)` per axis (length must equal `self.rank()`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `pads.len() != self.rank()`.
    pub fn pad(&self, pads: &[(usize, usize)], value: f32) -> Result<Self> {
        if pads.len() != self.rank() {
            return Err(TensorError::Shape(format!(
                "pad len {} != rank {}",
                pads.len(),
                self.rank()
            )));
        }
        if pads.iter().all(|&(b, a)| b == 0 && a == 0) {
            return self.contiguous();
        }
        let orig_dtype = self.dtype;
        let is_u16 = matches!(orig_dtype, DType::BF16 | DType::F16);
        let is_u32 = matches!(orig_dtype, DType::F32 | DType::I32 | DType::U32);
        if !is_u16 && !is_u32 {
            return Err(TensorError::DType {
                expected: "F32, BF16, F16, I32, or U32",
                got: orig_dtype,
            });
        }
        // Zero-sync native-dtype GPU padding via full-grid `CatSliceI32` / `CatSliceU16`
        // (zero BF16->F32 upcast, zero host index upload, full SM occupancy).
        let mut cur = self.contiguous()?;
        for (ax, &(before, after)) in pads.iter().enumerate() {
            if before == 0 && after == 0 {
                continue;
            }
            let cur_len = cur.dims()[ax];
            let dst_dim = cur_len + before + after;
            let mut next_dims = cur.dims().to_vec();
            next_dims[ax] = dst_dim;
            let outer: usize = next_dims[..ax].iter().product();
            let inner: usize = next_dims[ax + 1..].iter().product();
            if value != 0.0 {
                let make_fill = |dims: Vec<usize>| -> Result<Self> {
                    if orig_dtype == DType::I32 {
                        let n: usize = dims.iter().product();
                        #[allow(clippy::cast_possible_truncation)]
                        let v = value as i32;
                        return Self::from_slice_i32(&self.device, &vec![v; n], dims);
                    }
                    let fill = Self::full(&self.device, dims, value)?;
                    if orig_dtype == DType::F32 {
                        Ok(fill)
                    } else {
                        fill.to_dtype(orig_dtype)
                    }
                };
                let mut pieces = Vec::with_capacity(3);
                if before > 0 {
                    let mut b_dims = cur.dims().to_vec();
                    b_dims[ax] = before;
                    pieces.push(make_fill(b_dims)?);
                }
                if cur_len > 0 {
                    pieces.push(cur);
                }
                if after > 0 {
                    let mut a_dims = next_dims.clone();
                    a_dims[ax] = after;
                    pieces.push(make_fill(a_dims)?);
                }
                let refs: Vec<&Self> = pieces.iter().collect();
                cur = Self::cat(&refs, ax as i32)?;
                continue;
            }
            let dst = Self::zeros(&self.device, next_dims, orig_dtype)?;
            if cur_len > 0 && outer > 0 && inner > 0 {
                let params = crate::prim_ops::ext::ExtCatSliceParams {
                    outer: u32::try_from(outer).map_err(|_| {
                        TensorError::InvalidArg(format!("pad outer={outer} exceeds u32"))
                    })?,
                    src_dim: u32::try_from(cur_len).map_err(|_| {
                        TensorError::InvalidArg(format!("pad src_dim={cur_len} exceeds u32"))
                    })?,
                    dst_dim: u32::try_from(dst_dim).map_err(|_| {
                        TensorError::InvalidArg(format!("pad dst_dim={dst_dim} exceeds u32"))
                    })?,
                    dst_offset: u32::try_from(before).map_err(|_| {
                        TensorError::InvalidArg(format!("pad dst_offset={before} exceeds u32"))
                    })?,
                    inner: u32::try_from(inner).map_err(|_| {
                        TensorError::InvalidArg(format!("pad inner={inner} exceeds u32"))
                    })?,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let prim = if is_u16 {
                    crate::prim_ops::ext::ExtQueuedPrim::CatSliceU16 {
                        src: Arc::clone(&cur.storage),
                        dst: Arc::clone(&dst.storage),
                        params,
                    }
                } else {
                    crate::prim_ops::ext::ExtQueuedPrim::CatSliceI32 {
                        src: Arc::clone(&cur.storage),
                        dst: Arc::clone(&dst.storage),
                        params,
                    }
                };
                self.device.enqueue(QueuedPrim::Ext(prim))?;
            }
            cur = dst;
        }
        Ok(cur)
    }

    /// Returns the lower triangular part of the last two matrix axes (`col <= row + diagonal`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `rank < 2`.
    pub fn tril(&self, diagonal: i32) -> Result<Self> {
        self.triangular_mask(diagonal, true)
    }

    /// Returns the upper triangular part of the last two matrix axes (`col >= row + diagonal`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `rank < 2`.
    pub fn triu(&self, diagonal: i32) -> Result<Self> {
        self.triangular_mask(diagonal, false)
    }

    fn triangular_mask(&self, diagonal: i32, lower: bool) -> Result<Self> {
        if self.rank() < 2 {
            return Err(TensorError::Shape(format!(
                "tril/triu requires rank >= 2, got {}",
                self.rank()
            )));
        }
        let rows = self.dims()[self.rank() - 2];
        let cols = self.dims()[self.rank() - 1];
        let batches: usize = self.dims()[..self.rank() - 2].iter().product();
        let src = if self.dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let dst = Self::alloc_uninit(&self.device, self.shape().clone(), DType::F32)?;
        self.device.enqueue(QueuedPrim::Ext(
            crate::prim_ops::ext::ExtQueuedPrim::TriangularMask {
                src: Arc::clone(&src.storage),
                dst: Arc::clone(&dst.storage),
                params: crate::prim_ops::ext::ExtTriMaskParams {
                    batches: batches as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    diagonal,
                    lower: u32::from(lower),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            },
        ))?;
        if self.dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(self.dtype)
        }
    }
}
