//! Shared zero-`unsafe` model-level CUDA runtime primitives built directly on top of
//! [`tensa_core::ModelRuntime`] (`clade:RFC-109`).
//!
//! Mirrors [`tensa_metal::ModelMetalRuntime`] so every model crate can run natively on NVIDIA CUDA
//! using the exact same [`SharedBuffer`], [`BufferSlice`], [`AtomicScratchArena`],
//! [`ResidencyBuilder`], and [`ScopedBatch`] abstractions.
#![forbid(unsafe_code)]

use std::{ops::Deref, sync::Arc};

use tensa_core::{Backend, CudaSourceBundle, ModelRuntime, Result};

use crate::context::CudaContext;

/// Host-accessible CUDA buffer with bounds-checked host read/write helpers.
pub type SharedBuffer = tensa_core::SharedBuffer<CudaContext>;
/// Bounds-validated borrowed view into a CUDA [`SharedBuffer`] or [`AtomicScratchArena`].
pub type BufferSlice<'a> = tensa_core::BufferSlice<'a, CudaContext>;
/// Lock-free atomic bump-reset GPU scratch arena on CUDA.
pub type AtomicScratchArena = tensa_core::AtomicScratchArena<CudaContext>;
/// Incremental GPU residency builder prefetching CUDA weight buffers onto the device.
pub type ResidencyBuilder = tensa_core::ResidencyBuilder<CudaContext>;
/// Interior-mutable single-command-batch recorder on CUDA (with automatic CUDA Graph replay).
pub type ScopedBatch = tensa_core::ScopedBatch<CudaContext>;
/// In-flight asynchronous CUDA command batch.
pub type ScopedInflightBatch = tensa_core::ScopedInflightBatch<CudaContext>;

/// Shared NVIDIA CUDA GPU context paired with one namespace-isolated NVRTC-compiled
/// [`crate::CudaLibrary`].
#[derive(Debug)]
pub struct ModelCudaRuntime {
    inner: ModelRuntime<CudaContext>,
}

impl Deref for ModelCudaRuntime {
    type Target = ModelRuntime<CudaContext>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl ModelCudaRuntime {
    /// Opens the default CUDA device and compiles `bundle` via NVRTC.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if CUDA init or NVRTC compilation fails.
    pub fn open(bundle: &CudaSourceBundle) -> Result<Self> {
        let shared = Arc::new(CudaContext::open()?);
        Self::from_shared(shared, bundle)
    }

    /// Compiles and loads `bundle` onto an existing shared [`CudaContext`] owned by
    /// `tensa-runtime`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if NVRTC compilation or module loading fails.
    pub fn from_shared(shared: Arc<CudaContext>, bundle: &CudaSourceBundle) -> Result<Self> {
        let library = shared.load_source_bundle(bundle)?;
        Ok(Self {
            inner: ModelRuntime::new(shared, library),
        })
    }

    /// Compute capability `(major, minor)` of the backing NVIDIA GPU.
    #[must_use]
    pub fn compute_capability(&self) -> (i32, i32) {
        self.inner.backend().compute_capability()
    }

    /// Number of streaming multiprocessors on the backing NVIDIA GPU.
    #[must_use]
    pub fn sm_count(&self) -> u32 {
        self.inner.backend().sm_count()
    }
}
