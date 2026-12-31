//! Shared backend-generic GPU runtime, device-context, tier-selection, scratch-arena, and
//! `BackendError` classification helpers for Tensa model crates (`clade:RFC-109`).
//!
//! Consolidates the boilerplate previously duplicated across multimodal `metal_runtime/context.rs`
//! and `metal_runtime/error.rs` wrappers:
//! - [`RuntimeTier`]: unified Metal 4 NAX / Metal 3.1 / Metal 2.4 / NVIDIA CUDA shader tier enum.
//! - [`BackendErrorClass`] & [`classify_backend_error`]: canonical mapping from
//!   [`tensa_core::BackendError`] into model-specific error enums.
//! - [`BackendRuntime<B>`]: backend-generic (`B: tensa_core::Backend`) holder pairing a shared
//!   device context with an isolated kernel library and typed buffer/batch/residency/shared-ops
//!   helpers.
//! - On active GPU builds (Apple Metal or `--features cuda`): [`ModelGpuRuntime`],
//!   [`ModelGpuRuntimeWithBf16`], [`GpuScratchArena`], and canonical `Active*` type aliases so
//!   model crates need zero per-backend `#[cfg]` import boilerplate.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

pub use tensa_core::PodElement;
use tensa_core::{
    Backend, BackendError, BatchOptions, KernelLibrary, MetalTier, Placement, TieredMetallib,
};
#[cfg(feature = "cuda")]
pub use tensa_cuda::{
    AtomicScratchArena as ActiveScratchArena, BufferSlice as ActiveBufferSlice,
    CudaContext as ActiveDeviceContext, CudaKernel as ActiveKernel, CudaLibrary as ActiveLibrary,
    CudaResidencySet as ActiveBackendResidencySet, ModelCudaRuntime as ActiveModelRuntime,
    ResidencyBuilder as ActiveResidencySet, ScopedBatch as ActiveBatch,
    ScopedInflightBatch as ActiveInflightBatch, SharedBuffer as ActiveBuffer,
};
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
pub use tensa_metal::{
    AtomicScratchArena as ActiveScratchArena, BufferSlice as ActiveBufferSlice,
    ComputePipeline as ActiveKernel, MetalContext as ActiveDeviceContext,
    MetalLibrary as ActiveLibrary, MetalResidencySet as ActiveBackendResidencySet,
    ModelMetalRuntime as ActiveModelRuntime, ResidencyBuilder as ActiveResidencySet,
    ScopedBatch as ActiveBatch, ScopedInflightBatch as ActiveInflightBatch,
    SharedBuffer as ActiveBuffer, with_autoreleasepool,
};
use tensa_ops::{SharedDenseBf16Ops, SharedQuantOps};

/// No-op autorelease pool wrapper on CUDA (matches `tensa_metal::with_autoreleasepool`).
#[cfg(feature = "cuda")]
#[inline]
pub fn with_autoreleasepool<R, F: FnOnce() -> R>(f: F) -> R {
    f()
}

/// Active embedded GPU shader tier selected at runtime for the host GPU and OS version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RuntimeTier {
    /// Metal 4.0 NAX tensor matmul fast path (Apple M5+, macOS 26.0+).
    Metal4Nax,
    /// Metal 3.1 `simdgroup_matrix` acceleration (Apple M1–M5, macOS 14.0+).
    Metal3,
    /// Metal 2.4 `simdgroup_matrix` compatibility path (Apple M1–M5, macOS 12.0+).
    Metal2Compat,
    /// NVIDIA CUDA NVRTC compute backend (SM80+ Tensor Cores / fallback).
    Cuda,
}

impl RuntimeTier {
    /// Human-readable description of the active shader tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal4Nax => "Metal 4 NAX",
            Self::Metal3 => "Metal 3.1 (simdgroup_matrix)",
            Self::Metal2Compat => "Metal 2.4 (macOS 12/13 compat + simdgroup_matrix)",
            Self::Cuda => "NVIDIA CUDA (NVRTC)",
        }
    }
}

impl From<MetalTier> for RuntimeTier {
    fn from(tier: MetalTier) -> Self {
        match tier {
            MetalTier::Metal4 | MetalTier::Metal41 => Self::Metal4Nax,
            MetalTier::Metal3 => Self::Metal3,
            MetalTier::Metal2 => Self::Metal2Compat,
        }
    }
}

impl fmt::Display for RuntimeTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical classification of a [`BackendError`] for model-crate error adapters.
#[derive(Debug)]
#[non_exhaustive]
pub enum BackendErrorClass {
    /// No compatible GPU device was found.
    NoDevice,
    /// Device, queue, memory allocation, or library initialization failure.
    Init(String),
    /// Requested shader kernel function was missing or failed pipeline creation.
    MissingKernel(String),
    /// Command buffer / stream execution or unexpected host sync failure.
    Execution(String),
    /// Tensor dimensions, alignment, or buffer bounds violation.
    Shape(String),
    /// Underlying filesystem I/O error.
    Io(std::io::Error),
}

/// Classifies a [`BackendError`] into [`BackendErrorClass`] so model crates can map backend
/// errors without repeating variant-by-variant boilerplate.
///
/// When `missing_requires_not_found` is `true`, [`BackendError::Pipeline`] maps to
/// [`BackendErrorClass::MissingKernel`] only if `reason` contains `"not found"` and otherwise
/// maps to [`BackendErrorClass::Init`]; when `false`, all pipeline failures map to
/// [`BackendErrorClass::MissingKernel`] with `"{name}: {reason}"`.
#[must_use]
pub fn classify_backend_error(
    err: BackendError,
    missing_requires_not_found: bool,
) -> BackendErrorClass {
    match err {
        BackendError::NoDevice => BackendErrorClass::NoDevice,
        BackendError::CreationFailed(msg) | BackendError::Allocation(msg) => {
            BackendErrorClass::Init(msg)
        }
        BackendError::InsufficientMemory(info) => BackendErrorClass::Init(info.to_string()),
        BackendError::Pipeline { name, reason } => {
            if missing_requires_not_found {
                if reason.contains("not found") {
                    BackendErrorClass::MissingKernel(name)
                } else {
                    BackendErrorClass::Init(format!("{name}: {reason}"))
                }
            } else {
                BackendErrorClass::MissingKernel(format!("{name}: {reason}"))
            }
        }
        BackendError::InvalidArgs { kernel, reason } => {
            BackendErrorClass::Shape(format!("{kernel}: {reason}"))
        }
        BackendError::Execution(msg) => BackendErrorClass::Execution(msg),
        other @ BackendError::UnexpectedHostSync { .. } => {
            BackendErrorClass::Execution(other.to_string())
        }
        BackendError::Io(source) => BackendErrorClass::Io(source),
        other => BackendErrorClass::Execution(other.to_string()),
    }
}

/// Returns the byte length of the embedded payload selected from `metallib` for `tier`.
#[must_use]
pub fn selected_metallib_bytes(metallib: &TieredMetallib, tier: MetalTier) -> usize {
    match tier {
        MetalTier::Metal41 => metallib
            .metal41
            .or(metallib.metal4)
            .unwrap_or(metallib.metal3)
            .len(),
        MetalTier::Metal4 => metallib.metal4.unwrap_or(metallib.metal3).len(),
        MetalTier::Metal2 => metallib.metal2.unwrap_or(metallib.metal3).len(),
        MetalTier::Metal3 => metallib.metal3.len(),
    }
}

/// Backend-generic (`B: Backend`) runtime pairing a shared device context with an isolated
/// model shader library and typed buffer/batch/residency/shared-ops helpers.
pub struct BackendRuntime<B: Backend> {
    inner: Arc<B>,
    library: B::Library,
    library_bytes: usize,
}

impl<B: Backend> fmt::Debug for BackendRuntime<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BackendRuntime")
            .field("device_name", &self.inner.device_name())
            .field("library_bytes", &self.library_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BackendRuntime<B> {
    /// Constructs a [`BackendRuntime`] from an existing device context, compiled library, and
    /// embedded library payload size in bytes.
    #[must_use]
    pub const fn from_parts(inner: Arc<B>, library: B::Library, library_bytes: usize) -> Self {
        Self {
            inner,
            library,
            library_bytes,
        }
    }

    /// Underlying shared backend device context.
    #[must_use]
    pub const fn shared(&self) -> &Arc<B> {
        &self.inner
    }

    /// Isolated model kernel library bound to this runtime.
    #[must_use]
    pub const fn library(&self) -> &B::Library {
        &self.library
    }

    /// Host GPU / compute device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.inner.device_name()
    }

    /// Embedded shader library payload size in bytes.
    #[must_use]
    pub const fn library_bytes(&self) -> usize {
        self.library_bytes
    }

    /// Current memory allocated by this device in bytes.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.inner.current_allocated_bytes()
    }

    /// Recommended maximum GPU working-set size in bytes.
    #[must_use]
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.inner.recommended_max_working_set_bytes()
    }

    /// Allocates a device buffer of `len_bytes` with `placement`.
    ///
    /// # Errors
    ///
    /// Propagates backend allocation errors.
    pub fn alloc_buffer(
        &self,
        len_bytes: usize,
        placement: Placement,
    ) -> tensa_core::Result<B::Buffer> {
        self.inner.alloc_buffer(len_bytes, placement)
    }

    /// Allocates a host-accessible buffer populated from `data`.
    ///
    /// # Errors
    ///
    /// Propagates backend allocation or upload errors.
    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> tensa_core::Result<B::Buffer> {
        self.inner.buffer_from_slice(data)
    }

    /// Opens a single-encoder serial command batch.
    ///
    /// # Errors
    ///
    /// Propagates command batch creation failures.
    pub fn begin_batch(&self) -> tensa_core::Result<B::Batch> {
        self.inner.begin(BatchOptions::default())
    }

    /// Opens an unretained serial command batch (caller guarantees buffers outlive GPU execution).
    ///
    /// # Errors
    ///
    /// Propagates command batch creation failures.
    pub fn begin_unretained_batch(&self) -> tensa_core::Result<B::Batch> {
        self.inner.begin(BatchOptions {
            concurrent: false,
            caller_keeps_alive: true,
        })
    }

    /// Opens a single-encoder concurrent command batch with optional unretained references.
    ///
    /// # Errors
    ///
    /// Propagates command batch creation failures.
    pub fn begin_concurrent_batch(&self, unretained: bool) -> tensa_core::Result<B::Batch> {
        self.inner.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: unretained,
        })
    }

    /// Resolves a named compute kernel from this runtime's isolated shader library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if `name` is missing or fails compilation.
    pub fn kernel(&self, name: &str) -> tensa_core::Result<B::Kernel> {
        self.library.kernel(name)
    }

    /// Wires `buffers` onto a device residency set / prefetches them to device memory.
    ///
    /// # Errors
    ///
    /// Propagates residency wiring failures.
    pub fn wire_buffers(&self, buffers: &[&B::Buffer]) -> tensa_core::Result<B::Residency> {
        self.inner.wire_buffers(buffers)
    }

    /// Builds [`SharedDenseBf16Ops<B>`] from an already-loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or scratch allocation errors.
    pub fn load_dense_bf16_ops(
        &self,
        shared_ops_library: &B::Library,
    ) -> tensa_core::Result<SharedDenseBf16Ops<B>> {
        SharedDenseBf16Ops::from_library(self.inner.as_ref(), shared_ops_library)
    }

    /// Builds [`SharedQuantOps<B>`] from an already-loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or scratch allocation errors.
    pub fn load_quant_ops(
        &self,
        shared_ops_library: &B::Library,
    ) -> tensa_core::Result<SharedQuantOps<B>> {
        SharedQuantOps::from_library(self.inner.as_ref(), shared_ops_library)
    }
}

#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
impl BackendRuntime<ActiveDeviceContext> {
    /// Opens the default active GPU device context (`MetalContext::new` on macOS/iOS or
    /// `CudaContext::open` with `--features cuda`).
    ///
    /// # Errors
    ///
    /// Propagates device initialization failures.
    pub fn open_default_device() -> tensa_core::Result<Arc<ActiveDeviceContext>> {
        #[cfg(feature = "cuda")]
        {
            Ok(Arc::new(tensa_cuda::CudaContext::open()?))
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
        {
            Ok(Arc::new(tensa_metal::MetalContext::new()?))
        }
    }

    /// Loads an embedded Metal [`TieredMetallib`] onto a shared Metal device context.
    ///
    /// # Errors
    ///
    /// Propagates Metal library loading failures.
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    pub fn from_shared_metallib(
        shared: Arc<ActiveDeviceContext>,
        metallib: &TieredMetallib,
        model_label: &str,
    ) -> tensa_core::Result<Self> {
        let library = shared.load_tiered_library(metallib)?;
        let selected_bytes = selected_metallib_bytes(metallib, library.tier());
        tracing::info!(
            device = %shared.device_name(),
            tier = ?library.tier(),
            metallib_kb = selected_bytes / 1024,
            model = model_label,
            "initialized shared Metal AOT runtime"
        );
        Ok(Self::from_parts(shared, library, selected_bytes))
    }

    /// Loads an embedded CUDA [`tensa_core::CudaSourceBundle`] onto a shared CUDA device context.
    ///
    /// # Errors
    ///
    /// Propagates NVRTC compilation or module loading failures.
    #[cfg(feature = "cuda")]
    pub fn from_shared_cuda_bundle(
        shared: Arc<ActiveDeviceContext>,
        bundle: &tensa_core::CudaSourceBundle,
        model_label: &str,
    ) -> tensa_core::Result<Self> {
        let library = shared.load_source_bundle(bundle)?;
        let selected_bytes = library.library_bytes();
        tracing::info!(
            device = %shared.device_name(),
            compute_capability = ?shared.compute_capability(),
            source_kb = selected_bytes / 1024,
            model = model_label,
            "initialized shared CUDA NVRTC runtime"
        );
        Ok(Self::from_parts(shared, library, selected_bytes))
    }

    /// Returns `true` when Apple Silicon Metal 4 NAX tensor ops are available on this library.
    #[must_use]
    pub fn has_nax(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            false
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
        {
            self.library.tier() >= MetalTier::Metal4
        }
    }

    /// Loads `tensa-ops` shared dense BF16 and MLX-affine quantized pipelines on this device.
    ///
    /// # Errors
    ///
    /// Propagates shared shader library loading or pipeline resolution failures.
    pub fn load_shared_dense_and_quant_ops(
        &self,
    ) -> tensa_core::Result<(
        SharedDenseBf16Ops<ActiveDeviceContext>,
        SharedQuantOps<ActiveDeviceContext>,
    )> {
        let ops_lib = tensa_ops::SharedOpsLibrary::load(Arc::clone(&self.inner))?;
        let dense = self.load_dense_bf16_ops(ops_lib.library())?;
        let quant = self.load_quant_ops(ops_lib.library())?;
        Ok((dense, quant))
    }
}

/// Unified active-GPU model runtime wrapping [`ActiveModelRuntime`] (`ModelMetalRuntime` on
/// Apple Metal or `ModelCudaRuntime` on NVIDIA CUDA) with consistent cross-backend tier,
/// NAX/Tensor Core capability, library-size, residency, and `tensa-ops` helpers.
#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
#[derive(Debug)]
pub struct ModelGpuRuntime {
    rt: ActiveModelRuntime,
    #[cfg(feature = "cuda")]
    force_portable: bool,
}

#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
impl std::ops::Deref for ModelGpuRuntime {
    type Target = ActiveModelRuntime;

    fn deref(&self) -> &Self::Target {
        &self.rt
    }
}

#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
impl ModelGpuRuntime {
    /// Opens a standalone Apple Metal runtime with automatic tier detection.
    ///
    /// # Errors
    ///
    /// Propagates device initialization or `.metallib` loading failures.
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    pub fn open_metal(
        metallib: &TieredMetallib,
        nax_probe_kernel: &str,
        tier_env_var: Option<&str>,
    ) -> tensa_core::Result<Self> {
        Ok(Self {
            rt: ActiveModelRuntime::open(metallib, nax_probe_kernel, tier_env_var)?,
        })
    }

    /// Opens a standalone Apple Metal runtime forced to portable Metal 3.1.
    ///
    /// # Errors
    ///
    /// Propagates device initialization or `.metallib` loading failures.
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    pub fn open_metal3(
        metallib: &TieredMetallib,
        nax_probe_kernel: &str,
    ) -> tensa_core::Result<Self> {
        Ok(Self {
            rt: ActiveModelRuntime::open_metal3(metallib, nax_probe_kernel)?,
        })
    }

    /// Opens a standalone Apple Metal runtime forced to Metal 2.4 compatibility.
    ///
    /// # Errors
    ///
    /// Propagates device initialization or `.metallib` loading failures.
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    pub fn open_metal2(
        metallib: &TieredMetallib,
        nax_probe_kernel: &str,
    ) -> tensa_core::Result<Self> {
        Ok(Self {
            rt: ActiveModelRuntime::open_metal2(metallib, nax_probe_kernel)?,
        })
    }

    /// Binds an embedded Metal [`TieredMetallib`] onto an existing shared Metal context.
    ///
    /// # Errors
    ///
    /// Propagates `.metallib` loading failures.
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    pub fn from_shared_metal(
        shared: Arc<ActiveDeviceContext>,
        metallib: &TieredMetallib,
        nax_probe_kernel: &str,
    ) -> tensa_core::Result<Self> {
        Ok(Self {
            rt: ActiveModelRuntime::from_shared(shared, metallib, nax_probe_kernel)?,
        })
    }

    /// Opens a standalone NVIDIA CUDA NVRTC runtime from `bundle`.
    ///
    /// # Errors
    ///
    /// Propagates CUDA device initialization or NVRTC compilation failures.
    #[cfg(feature = "cuda")]
    pub fn open_cuda(bundle: &tensa_core::CudaSourceBundle) -> tensa_core::Result<Self> {
        Ok(Self {
            rt: ActiveModelRuntime::open(bundle)?,
            force_portable: false,
        })
    }

    /// Opens a standalone NVIDIA CUDA runtime with hardware matrix acceleration disabled
    /// (portable fallback path mirroring `open_metal3`).
    ///
    /// # Errors
    ///
    /// Propagates CUDA device initialization or NVRTC compilation failures.
    #[cfg(feature = "cuda")]
    pub fn open_cuda_portable(bundle: &tensa_core::CudaSourceBundle) -> tensa_core::Result<Self> {
        Ok(Self {
            rt: ActiveModelRuntime::open(bundle)?,
            force_portable: true,
        })
    }

    /// Binds an embedded CUDA [`tensa_core::CudaSourceBundle`] onto an existing shared CUDA
    /// context.
    ///
    /// # Errors
    ///
    /// Propagates NVRTC compilation or module loading failures.
    #[cfg(feature = "cuda")]
    pub fn from_shared_cuda(
        shared: Arc<ActiveDeviceContext>,
        bundle: &tensa_core::CudaSourceBundle,
    ) -> tensa_core::Result<Self> {
        Ok(Self {
            rt: ActiveModelRuntime::from_shared(shared, bundle)?,
            force_portable: false,
        })
    }

    /// Active embedded GPU shader tier.
    #[must_use]
    pub fn tier(&self) -> RuntimeTier {
        #[cfg(feature = "cuda")]
        {
            RuntimeTier::Cuda
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
        {
            RuntimeTier::from(self.rt.tier())
        }
    }

    /// Whether hardware matrix units (Apple Metal 4 NAX or NVIDIA SM80+ Tensor Cores) are active.
    #[must_use]
    pub fn supports_nax(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            !self.force_portable && self.rt.backend().caps().has_matrix_units
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
        {
            self.rt.supports_nax()
        }
    }

    /// Embedded shader library payload size in bytes.
    #[must_use]
    pub fn aot_metallib_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            self.rt.library_bytes()
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
        {
            self.rt.aot_metallib_bytes()
        }
    }

    /// Embedded shader library payload size in KiB.
    #[must_use]
    pub fn aot_metallib_kb(&self) -> usize {
        self.aot_metallib_bytes() / 1024
    }

    /// Underlying [`ActiveModelRuntime`].
    #[must_use]
    pub const fn inner(&self) -> &ActiveModelRuntime {
        &self.rt
    }

    /// Loads `tensa-ops` [`tensa_ops::SharedOpsLibrary`] bound to this runtime's shared device.
    ///
    /// # Errors
    ///
    /// Propagates shader library loading failures.
    pub fn load_shared_ops_library(&self) -> tensa_core::Result<tensa_ops::SharedOpsLibrary> {
        tensa_ops::SharedOpsLibrary::for_runtime(&self.rt)
    }

    /// Loads `tensa-ops` [`tensa_ops::SharedBf16Ops`] bound to this runtime's shared device.
    ///
    /// # Errors
    ///
    /// Propagates shader library loading or pipeline compilation failures.
    pub fn load_shared_bf16_ops(&self) -> tensa_core::Result<tensa_ops::SharedBf16Ops> {
        tensa_ops::SharedBf16Ops::for_runtime(&self.rt)
    }

    /// Loads `tensa-ops` [`tensa_ops::SharedF32Ops`] bound to this runtime's shared device.
    ///
    /// # Errors
    ///
    /// Propagates shader library loading or pipeline compilation failures.
    pub fn load_shared_f32_ops(&self) -> tensa_core::Result<tensa_ops::SharedF32Ops> {
        tensa_ops::SharedF32Ops::for_runtime(&self.rt)
    }

    /// Commits and attaches `residency` to the shared device queue.
    pub fn attach_residency_set(&self, residency: &mut ActiveResidencySet) {
        residency.commit();
    }

    /// Detaches and releases `residency` from the shared device queue.
    pub fn detach_residency_set(&self, residency: &mut ActiveResidencySet) {
        residency.end_residency();
    }
}

/// [`ModelGpuRuntime`] paired with pre-compiled [`tensa_ops::SharedBf16Ops`] pipelines.
#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
#[derive(Debug)]
pub struct ModelGpuRuntimeWithBf16 {
    rt: ModelGpuRuntime,
    shared_bf16: tensa_ops::SharedBf16Ops,
}

#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
impl std::ops::Deref for ModelGpuRuntimeWithBf16 {
    type Target = ModelGpuRuntime;

    fn deref(&self) -> &Self::Target {
        &self.rt
    }
}

#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
impl ModelGpuRuntimeWithBf16 {
    /// Pairs `rt` with pre-compiled [`tensa_ops::SharedBf16Ops`] on the same shared device.
    ///
    /// # Errors
    ///
    /// Propagates shared shader library loading or pipeline compilation failures.
    pub fn from_runtime(rt: ModelGpuRuntime) -> tensa_core::Result<Self> {
        let shared_bf16 = rt.load_shared_bf16_ops()?;
        Ok(Self { rt, shared_bf16 })
    }

    /// Pre-compiled shared BF16 compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_bf16(&self) -> &tensa_ops::SharedBf16Ops {
        &self.shared_bf16
    }

    /// Underlying [`ModelGpuRuntime`].
    #[must_use]
    pub const fn runtime(&self) -> &ModelGpuRuntime {
        &self.rt
    }
}

/// Lock-free atomic bump-reset GPU scratch arena returning [`ActiveBufferSlice`] views.
#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
#[derive(Debug)]
pub struct GpuScratchArena {
    inner: ActiveScratchArena,
}

#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
impl GpuScratchArena {
    /// Allocates a static GPU scratch arena of `capacity_bytes` bytes on `rt`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation failures.
    pub fn new(rt: &ActiveModelRuntime, capacity_bytes: usize) -> tensa_core::Result<Self> {
        Ok(Self {
            inner: ActiveScratchArena::new(rt, capacity_bytes)?,
        })
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&self) {
        self.inner.reset();
    }

    /// Allocates a 256-byte-aligned [`ActiveBufferSlice`] of `byte_len` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if capacity would be exceeded.
    pub fn alloc(&self, byte_len: usize) -> tensa_core::Result<ActiveBufferSlice<'_>> {
        self.inner.alloc_slice(byte_len)
    }

    /// Allocates a 256-byte-aligned [`ActiveBufferSlice`] for `count` elements of `T`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on overflow or capacity exceeded.
    pub fn alloc_elems<T: PodElement>(
        &self,
        count: usize,
    ) -> tensa_core::Result<ActiveBufferSlice<'_>> {
        self.inner.alloc_elems::<T>(count)
    }

    /// Current allocated byte watermark since the last [`Self::reset`].
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.inner.used_bytes()
    }

    /// Total byte capacity of the arena.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }
}
