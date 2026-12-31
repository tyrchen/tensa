//! High-level backend-neutral [`Device`] and multi-dimensional [`Tensor`] (`clade:DES-497`,
//! `clade:DES-504`).
//!
//! Split by responsibility across focused submodules:
//! - [`device`]: device handle, lazy GPU command batching, and [`tensa_core::ResourceLifecycle`].
//! - [`creation`]: tensor constructors, Philox RNG sampling, and host readbacks.
//! - [`view`]: zero-copy strided views, contiguity/dtype conversion, and structural ops.
//! - [`ops_elementwise`]: unary, scalar, broadcast binary/comparison, and masking ops.
//! - [`ops_reduce_index`]: indexing (`index_select`/`index_add`/`gather`), reductions, softmax,
//!   cumsum, and topk.
//! - [`linalg`]: batched matmul, Einstein summation, Cholesky, and triangular solve.
//! - [`spectral`]: 1D real FFT / iFFT and STFT / iSTFT.
//! - [`io`]: 1:1 Safetensors serialization and loading.
#![forbid(unsafe_code)]

mod adamw_foreach;
mod affine_scan;
mod creation;
mod device;
mod ext_ops;
mod fused_ops;
mod fused_rope_conv;
mod io;
mod linalg;
mod linalg_bf16;
mod ops_elementwise;
mod ops_reduce_index;
mod spectral;
mod view;

use std::{fmt, sync::Arc};

pub use device::Device;
use tensa_core::{Backend, DType};

use crate::{
    allocator::PooledBuffer,
    error::{Result, TensorError},
    layout::{Layout, Shape},
};

pub(crate) fn fixed_elem_bytes(dtype: DType) -> Result<usize> {
    let sz = dtype.byte_size();
    if sz == 0 {
        return Err(TensorError::DType {
            expected: "fixed-width element dtype",
            got: dtype,
        });
    }
    Ok(sz)
}

/// [`Layout`], and [`DType`].
pub struct Tensor<B: Backend> {
    device: Device<B>,
    storage: Arc<PooledBuffer<B>>,
    layout: Layout,
    dtype: DType,
}

impl<B: Backend> Clone for Tensor<B> {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout: self.layout.clone(),
            dtype: self.dtype,
        }
    }
}

impl<B: Backend> fmt::Debug for Tensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", self.layout.shape())
            .field("strides", &self.layout.strides())
            .field("offset", &self.layout.offset_elems())
            .field("dtype", &self.dtype)
            .field("device", &self.device.backend.caps().kind)
            .finish()
    }
}

impl<B: Backend> Tensor<B> {
    /// Owning [`Device`].
    #[must_use]
    pub const fn device(&self) -> &Device<B> {
        &self.device
    }

    /// Tensor [`Shape`].
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// Dimension slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        self.layout.dims()
    }

    /// Rank (number of axes).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    /// Total logical element count (`1` for a 0D scalar).
    #[must_use]
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    /// Underlying strided [`Layout`].
    #[must_use]
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Element [`DType`].
    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns `true` if logical elements are contiguous in row-major order.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Underlying pooled storage buffer (for zero-copy interop with `tensa-ops` super-ops).
    #[must_use]
    pub const fn storage(&self) -> &Arc<PooledBuffer<B>> {
        &self.storage
    }

    /// Constructs a tensor directly from an existing [`PooledBuffer`], [`Layout`], and [`DType`].
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if storage is smaller than required by `layout`.
    pub fn from_storage(
        device: Device<B>,
        storage: Arc<PooledBuffer<B>>,
        layout: Layout,
        dtype: DType,
    ) -> Result<Self> {
        let elem_bytes = fixed_elem_bytes(dtype)?;
        let needed = layout
            .required_storage_elems()
            .checked_mul(elem_bytes)
            .ok_or_else(|| TensorError::Shape("tensor byte size overflow".to_owned()))?;
        if storage.logical_len() < needed {
            return Err(TensorError::Shape(format!(
                "storage len {} bytes < required {} bytes for layout {:?}",
                storage.logical_len(),
                needed,
                layout.dims()
            )));
        }
        Ok(Self {
            device,
            storage,
            layout,
            dtype,
        })
    }

    pub(crate) fn require_dtype(&self, expected: DType, desc: &'static str) -> Result<()> {
        if self.dtype != expected {
            return Err(TensorError::DType {
                expected: desc,
                got: self.dtype,
            });
        }
        Ok(())
    }
}
