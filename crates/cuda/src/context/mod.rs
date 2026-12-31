//! CUDA device context: driver context, stream, multi-module NVRTC loader, and the
//! [`tensa_core::Backend`] implementation (`clade:RFC-109`, `clade:DES-439`).

mod backend_impl;
mod cublas_api;
mod pinned;
mod primitives;
mod transfer;

use std::{
    fmt,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicUsize},
    },
};

use cudarc::driver::{CudaContext as DriverContext, CudaStream, result, sys};
use tensa_core::{BackendError, Result};

pub(crate) use self::primitives::BranchStreams;
pub use self::primitives::{
    CudaKernel, CudaLibrary, CudaResidencySet, CudaStreamEvent, StepCaptureGuard,
};
use self::{
    pinned::PinnedStagingRing,
    primitives::{CompletionEventPool, StreamSyncEvents},
};
use crate::{
    batch::BatchStorage,
    buffer::{Allocation, DirtyMirrorRegistry},
    cublaslt::CublasLtFp8,
    graph::{GraphCache, StepGraphPool},
};

/// Streaming multiprocessors at or above which a GPU counts as wide.
pub(super) const WIDE_GPU_SM_COUNT: u32 = 64;
/// Environment variable that disables CUDA graph replay when set to `0` (for A/B measurements).
const GRAPHS_ENV: &str = "TENSA_CUDA_GRAPHS";
/// Legacy environment variable checked if `TENSA_CUDA_GRAPHS` is unset.
const LEGACY_GRAPHS_ENV: &str = "QWEN4_CUDA_GRAPHS";
/// Environment variable disabling `cuBLASLt` training GEMM routing when set to `0`.
const CUBLASLT_ENV: &str = "TENSA_CUDA_CUBLASLT";
/// Environment variable controlling TF32 Tensor Cores for FP32 `cuBLASLt` GEMM.
/// Defaults to enabled on SM80+ (Ampere/Ada/Hopper/Blackwell); set to `0` or `false` to force
/// strict IEEE FP32 accumulation without TF32 input rounding.
const TF32_ENV: &str = "TENSA_CUDA_TF32";

/// Shared NVIDIA CUDA execution context: compute stream, dedicated async transfer stream,
/// `cuBLASLt` Tensor Core handle, pinned H2D staging ring, and CUDA graph cache.
pub struct CudaContext {
    // Dropped first: the cached graphs reference loaded modules' functions.
    graphs: Arc<Mutex<GraphCache>>,
    step_graphs: Mutex<StepGraphPool>,
    completion_events: Mutex<CompletionEventPool>,
    step_capturing: Arc<AtomicBool>,
    step_capture_rw_mirrors: Arc<Mutex<Vec<Weak<Allocation>>>>,
    batch_pool: Arc<Mutex<Option<BatchStorage>>>,
    cublaslt: Arc<Mutex<Option<CublasLtFp8>>>,
    dirty_mirrors: Arc<DirtyMirrorRegistry>,
    pinned_ring: Mutex<PinnedStagingRing>,
    sync_events: StreamSyncEvents,
    branch_streams: Arc<BranchStreams>,
    ctx: Arc<DriverContext>,
    stream: Arc<CudaStream>,
    transfer_stream: Arc<CudaStream>,
    ordinal: usize,
    cublaslt_enabled: bool,
    allow_tf32: bool,
    device_name: String,
    compute_capability: (i32, i32),
    sm_count: u32,
    max_optin_smem_bytes: usize,
    total_mem: usize,
    async_mem_pool: bool,
    allocated: Arc<AtomicUsize>,
    alloc_check_accum: AtomicUsize,
}

impl fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaContext")
            .field("device_name", &self.device_name)
            .field("compute_capability", &self.compute_capability)
            .field("sm_count", &self.sm_count)
            .field("graphs", &self.graphs)
            .finish_non_exhaustive()
    }
}

/// Maps a driver error from `op` to a creation failure.
pub(super) fn creation(op: &'static str) -> impl FnOnce(result::DriverError) -> BackendError {
    move |err| BackendError::CreationFailed(format!("{op} failed: {err}"))
}

impl CudaContext {
    /// Opens CUDA device `ordinal`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::NoDevice`] when the CUDA driver or NVRTC library is missing or the
    /// device does not exist, and [`BackendError::CreationFailed`] when the device cannot map
    /// pinned host memory into the CUDA virtual address space.
    pub fn with_ordinal(ordinal: usize) -> Result<Self> {
        // SAFETY: probing for the shared libraries only attempts to `dlopen` them.
        #[allow(unsafe_code)]
        let libraries_present = unsafe {
            cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
        };
        if !libraries_present {
            return Err(BackendError::NoDevice);
        }
        let count = DriverContext::device_count().map_err(|_| BackendError::NoDevice)?;
        if usize::try_from(count).map_or(true, |count| ordinal >= count) {
            return Err(BackendError::NoDevice);
        }
        let ctx = DriverContext::new(ordinal).map_err(creation("cuCtxCreate"))?;
        // SAFETY: no cudarc `CudaSlice` is ever created on this context.
        #[allow(unsafe_code)]
        unsafe {
            ctx.disable_event_tracking();
        }
        let attr = |a| ctx.attribute(a).map_err(creation("cuDeviceGetAttribute"));
        if attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)? == 0 {
            return Err(BackendError::CreationFailed(
                "device cannot map pinned host memory into CUDA address space \
                 (CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY == 0)"
                    .to_owned(),
            ));
        }
        let sm_count = u32::try_from(attr(
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?)
        .unwrap_or(1);
        let max_optin_smem_bytes =
            attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
                .ok()
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(48 * 1024);
        let device_name = ctx.name().map_err(creation("cuDeviceGetName"))?;
        let compute_capability = ctx
            .compute_capability()
            .map_err(creation("cuDeviceGetAttribute"))?;
        let total_mem = ctx.total_mem().map_err(creation("cuDeviceTotalMem"))?;
        let stream = ctx.new_stream().map_err(creation("cuStreamCreate"))?;
        let transfer_stream = ctx
            .new_stream()
            .map_err(creation("cuStreamCreate(transfer)"))?;
        let async_mem_pool =
            attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED)
                .is_ok_and(|v| v != 0);
        if async_mem_pool {
            // Retain pooled device memory across `cuStreamSynchronize` (`u64::MAX`, NVIDIA's
            // recommended setting for training loops; the driver still automatically reclaims on
            // memory pressure, and `with_autoreleasepool` trims the pool back to 0 on unload).
            let threshold: u64 = u64::MAX;
            // SAFETY: `ctx` is bound and its device supports default memory pools.
            #[allow(unsafe_code)]
            unsafe {
                if let Ok(pool) = result::device::get_default_mem_pool(ctx.cu_device()) {
                    let mut val = threshold;
                    let _ = result::mem_pool::set_attribute(
                        pool,
                        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                        std::ptr::addr_of_mut!(val).cast::<std::ffi::c_void>(),
                    );
                }
            }
        }
        tracing::info!(
            device = %device_name,
            compute_capability = ?compute_capability,
            sm_count,
            total_mem_mib = total_mem / (1024 * 1024),
            async_mem_pool,
            "opened tensa CUDA device"
        );
        let graphs_enabled = std::env::var(GRAPHS_ENV)
            .or_else(|_| std::env::var(LEGACY_GRAPHS_ENV))
            .map_or(true, |v| v != "0");
        let cublaslt_enabled = std::env::var(CUBLASLT_ENV).map_or(true, |v| v != "0");
        let allow_tf32 = match std::env::var(TF32_ENV) {
            Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
            Err(_) => compute_capability.0 >= 8,
        };
        let sync_events = StreamSyncEvents::new(Arc::clone(&ctx))?;
        let branch_streams = Arc::new(BranchStreams::new(Arc::clone(&ctx))?);
        let pinned_ring = Mutex::new(PinnedStagingRing::empty(Arc::clone(&ctx)));
        Ok(Self {
            graphs: Arc::new(Mutex::new(GraphCache::new(
                Arc::clone(&ctx),
                graphs_enabled,
            ))),
            step_graphs: Mutex::new(StepGraphPool::new(Arc::clone(&ctx))),
            completion_events: Mutex::new(CompletionEventPool::new(Arc::clone(&ctx))),
            step_capturing: Arc::new(AtomicBool::new(false)),
            step_capture_rw_mirrors: Arc::new(Mutex::new(Vec::new())),
            batch_pool: Arc::new(Mutex::new(None)),
            cublaslt: Arc::new(Mutex::new(None)),
            dirty_mirrors: Arc::new(DirtyMirrorRegistry::new()),
            pinned_ring,
            sync_events,
            branch_streams,
            ctx,
            stream,
            transfer_stream,
            ordinal,
            cublaslt_enabled,
            allow_tf32,
            device_name,
            compute_capability,
            sm_count,
            max_optin_smem_bytes,
            total_mem,
            async_mem_pool,
            allocated: Arc::new(AtomicUsize::new(0)),
            alloc_check_accum: AtomicUsize::new(0),
        })
    }

    /// Compute capability `(major, minor)` of the device.
    #[must_use]
    pub const fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// Synchronizes the compute stream and trims cached unused allocations in CUDA's default
    /// async memory pool back to the driver so `cuMemGetInfo` reflects real free VRAM.
    pub(super) fn trim_async_mem_pool(&self) {
        if self.async_mem_pool && self.ctx.bind_to_thread().is_ok() {
            let _ = self.stream.synchronize();
            // SAFETY: `ctx` is bound, `stream` is drained, and `cuMemPoolTrimTo(pool, 0)` safely
            // releases cached unused pool memory back to the CUDA driver.
            #[allow(unsafe_code)]
            unsafe {
                if let Ok(pool) = result::device::get_default_mem_pool(self.ctx.cu_device()) {
                    let _ = result::mem_pool::trim_to(pool, 0);
                }
            }
        }
    }

    /// Number of streaming multiprocessors.
    #[must_use]
    pub const fn sm_count(&self) -> u32 {
        self.sm_count
    }

    /// Whether the GPU supports native `F8E4M3` Tensor Cores (Ada Lovelace SM89+ / Hopper SM90+ /
    /// Blackwell SM120+).
    #[must_use]
    pub const fn supports_fp8_tensor_cores(&self) -> bool {
        let (major, minor) = self.compute_capability;
        major > 8 || (major == 8 && minor >= 9)
    }
}
