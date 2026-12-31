//! Native Apple Metal 2/3/4 device, command queue, multi-library pipeline cache, and
//! macOS 14-safe residency management (`clade:RFC-109`, `clade:DES-439`).

mod backend_impl;
mod library;
#[cfg(test)]
mod tests;
mod types;

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use dispatch2::DispatchData;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
    sel,
};
use objc2_foundation::{NSObjectProtocol, NSString};
use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};
use tensa_core::{Backend, BackendError, MetalTier, Result, TieredMetallib};

use self::library::PersistentArchive;
pub use self::{
    library::MetalLibrary,
    types::{ComputePipeline, GpuProfile, MetalResidencySet},
};
use crate::{buffer::MetalBuffer, mtl4::Mtl4Runtime};

/// Runs `f` inside an Objective-C `@autoreleasepool` so temporary Metal/Foundation objects and
/// dropped GPU allocations are released back to the OS immediately.
pub fn with_autoreleasepool<R>(f: impl FnOnce() -> R) -> R {
    autoreleasepool(|_| f())
}

/// Cumulative small-allocation byte stride that triggers a live memory telemetry check even when
/// individual buffers are below the `16 MiB` single-allocation guard (`clade:RFC-169`).
const CUMULATIVE_ALLOC_GUARD_STEP_BYTES: usize = 128 * 1024 * 1024;

/// Shared native Apple Metal execution context owning the GPU device and command queue.
///
/// One `MetalContext` can host any number of model-specific [`MetalLibrary`] instances and
/// [`MetalResidencySet`] handles simultaneously.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    mtl4: Option<Arc<Mtl4Runtime>>,
    device_name: String,
    gpu_profile: GpuProfile,
    supports_residency_sets: bool,
    alloc_check_accum: AtomicUsize,
}

impl fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalContext")
            .field("device_name", &self.device_name)
            .field("tier", &self.gpu_profile.tier)
            .field("has_mtl4_runtime", &self.mtl4.is_some())
            .field("supports_residency_sets", &self.supports_residency_sets)
            .finish()
    }
}

// SAFETY: `MTLDevice` and `MTLCommandQueue` are thread-safe Apple Metal objects.
#[allow(unsafe_code)]
unsafe impl Send for MetalContext {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalContext {}

impl MetalContext {
    /// Initializes the system default Apple Silicon Metal device and command queue.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if no Metal GPU is present or command queue creation fails.
    pub fn new() -> Result<Self> {
        Self::init(None)
    }

    /// Initializes the Metal device forced to Metal 4.0 mode (disabling Metal 4.1 multi-plane
    /// MXFP4/W4A8 shaders for A/B testing on macOS 27+ M5+ hosts).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if no Metal GPU is present or command queue creation fails.
    pub fn new_metal4() -> Result<Self> {
        Self::init(Some(MetalTier::Metal4))
    }

    /// Initializes the Metal device forced to portable Metal 3 mode (disabling Metal 4 NAX
    /// selection for compatibility testing on M5+ hosts).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if no Metal GPU is present or command queue creation fails.
    pub fn new_metal3() -> Result<Self> {
        Self::init(Some(MetalTier::Metal3))
    }

    /// Initializes the Metal device forced to Metal 2 compatibility mode (for testing Metal 2.4
    /// software-BF16 shader libraries on newer hosts).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if no Metal GPU is present or command queue creation fails.
    pub fn new_metal2() -> Result<Self> {
        Self::init(Some(MetalTier::Metal2))
    }

    fn init(max_tier: Option<MetalTier>) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or(BackendError::NoDevice)?;
        let device_name = device.name().to_string();
        let mut gpu_profile = GpuProfile::detect(&device, &device_name);
        let env_cap = std::env::var("TENSA_METAL_TIER").ok().and_then(|v| {
            match v.to_ascii_lowercase().as_str() {
                "metal2" | "2" => Some(MetalTier::Metal2),
                "metal3" | "3" => Some(MetalTier::Metal3),
                "metal4" | "4" | "4.0" => Some(MetalTier::Metal4),
                "metal41" | "metal4.1" | "4.1" => Some(MetalTier::Metal41),
                _ => None,
            }
        });
        let effective_cap = match (max_tier, env_cap) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let mtl4 = if gpu_profile.tier >= MetalTier::Metal4
            && effective_cap.is_none_or(|cap| cap >= MetalTier::Metal4)
        {
            Mtl4Runtime::try_create(&device)
        } else {
            None
        };
        if gpu_profile.tier == MetalTier::Metal4
            && mtl4.is_some()
            && effective_cap.is_none_or(|cap| cap >= MetalTier::Metal41)
        {
            // Upgrade logical tier to Metal41 on M5+ / Metal 4 runtime; `load_tiered_library`
            // safely falls back from `metal41` -> `metal4` if the host OS is macOS 26.x.
            gpu_profile.tier = MetalTier::Metal41;
        }
        match effective_cap {
            Some(MetalTier::Metal2) => gpu_profile = gpu_profile.downgraded_to_metal2(),
            Some(MetalTier::Metal3) => gpu_profile = gpu_profile.downgraded_to_metal3(),
            Some(MetalTier::Metal4) if gpu_profile.tier > MetalTier::Metal4 => {
                gpu_profile.tier = MetalTier::Metal4;
            }
            Some(MetalTier::Metal4 | MetalTier::Metal41) | None => {}
        }
        let queue = device.newCommandQueue().ok_or_else(|| {
            BackendError::CreationFailed("newCommandQueue returned nil".to_owned())
        })?;
        let supports_residency_sets =
            device.respondsToSelector(sel!(newResidencySetWithDescriptor:error:));

        tracing::info!(
            device = %device_name,
            tier = gpu_profile.tier.as_str(),
            has_nax = gpu_profile.has_nax,
            has_mtl4_runtime = mtl4.is_some(),
            has_native_bf16 = gpu_profile.has_native_bf16,
            is_wide_gpu = gpu_profile.is_wide_gpu,
            supports_residency_sets,
            "initialized tensa native Metal context"
        );
        Ok(Self {
            device,
            queue,
            mtl4,
            device_name,
            gpu_profile,
            supports_residency_sets,
            alloc_check_accum: AtomicUsize::new(0),
        })
    }

    fn maybe_guard_cumulative_alloc(&self, len_bytes: usize) -> Result<()> {
        let policy = tensa_core::MemoryPolicy::default();
        if len_bytes == 0 || (len_bytes as u64) >= policy.large_alloc_guard_bytes {
            // Single large allocations are checked directly inside `MetalBuffer::alloc`.
            return Ok(());
        }
        let prev = self
            .alloc_check_accum
            .fetch_add(len_bytes, Ordering::Relaxed);
        if prev.saturating_add(len_bytes) >= CUMULATIVE_ALLOC_GUARD_STEP_BYTES {
            self.alloc_check_accum.store(0, Ordering::Relaxed);
            if let Some(telemetry) = self.memory_telemetry() {
                policy.check_alloc(
                    &telemetry,
                    len_bytes as u64,
                    0,
                    "MetalContext::alloc_buffer (cumulative 128 MiB stride)",
                )?;
            }
        }
        Ok(())
    }

    /// Whether the native Metal 4 command queue (`MTL4CommandQueue` + `MTL4ArgumentTable` +
    /// `MTLSharedEvent` polling) is active on this context.
    #[must_use]
    pub const fn has_mtl4_runtime(&self) -> bool {
        self.mtl4.is_some()
    }

    /// Detected hardware capability profile for this GPU.
    #[must_use]
    pub const fn gpu_profile(&self) -> GpuProfile {
        self.gpu_profile
    }

    /// Whether the host macOS version supports `MTLResidencySet` (macOS 15+).
    #[must_use]
    pub const fn supports_residency_sets(&self) -> bool {
        self.supports_residency_sets
    }

    /// Raw `MTLDevice` protocol object.
    #[must_use]
    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    /// Raw `MTLCommandQueue` protocol object.
    #[must_use]
    pub fn queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.queue
    }

    /// Adopts a `+1` retained external `MTLStorageModeShared` `id<MTLBuffer>` (such as a zero-copy
    /// `IOSurface`-backed `newBufferWithBytesNoCopy:` buffer) created on [`Self::device`]
    /// (`clade:DES-566`).
    ///
    /// # Safety
    ///
    /// - `raw_mtl_buffer` must be a valid `+1` retained `id<MTLBuffer>` created on this context's
    ///   `MTLDevice` whose underlying memory stays valid until the Metal deallocator runs.
    /// - Callers sharing the backing pages with another hardware engine must synchronize GPU and
    ///   external access explicitly and must not create overlapping mutable host slices.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the buffer is null, non-shared, or smaller than
    /// `len_bytes`.
    #[allow(unsafe_code)]
    pub unsafe fn wrap_raw_shared_buffer(
        &self,
        raw_mtl_buffer: *mut std::ffi::c_void,
        len_bytes: usize,
    ) -> Result<MetalBuffer> {
        let tracker = self.mtl4.as_ref().map(|rt| rt.tracker());
        // SAFETY: caller upholds ownership, device affinity, and synchronization invariants.
        unsafe { MetalBuffer::from_raw_shared(raw_mtl_buffer, len_bytes, tracker) }
    }

    /// Loads a raw AOT-compiled `.metallib` byte slice into a dedicated [`MetalLibrary`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if Metal fails to load the library.
    pub fn load_metallib_bytes(
        &self,
        name: &str,
        bytes: &[u8],
        tier: MetalTier,
    ) -> Result<MetalLibrary> {
        let data = DispatchData::from_bytes(bytes);
        let library =
            self.device
                .newLibraryWithData_error(&data)
                .map_err(|err| BackendError::Pipeline {
                    name: name.to_owned(),
                    reason: err.localizedDescription().to_string(),
                })?;
        let archive =
            PersistentArchive::open_or_create(&self.device, name, &self.device_name, tier, bytes);
        Ok(MetalLibrary {
            name: name.to_owned(),
            device: self.device.clone(),
            library,
            tier,
            library_bytes: bytes.len(),
            archive,
            pipelines: RwLock::new(HashMap::new()),
        })
    }

    /// Loads the highest compatible tier from a [`TieredMetallib`] bundle (`Metal41` -> `Metal4`
    /// -> `Metal3` -> `Metal2`), gracefully falling back if an OS or device rejects a higher tier.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if all available tiers fail to load.
    pub fn load_tiered_library(&self, bundle: &TieredMetallib) -> Result<MetalLibrary> {
        let mut candidates: Vec<(MetalTier, &[u8])> = Vec::with_capacity(4);
        if self.gpu_profile.tier == MetalTier::Metal2 {
            if let Some(m2) = bundle.metal2 {
                candidates.push((MetalTier::Metal2, m2));
            }
            candidates.push((MetalTier::Metal3, bundle.metal3));
        } else {
            if self.gpu_profile.tier >= MetalTier::Metal41
                && let Some(m41) = bundle.metal41
            {
                candidates.push((MetalTier::Metal41, m41));
            }
            if self.gpu_profile.tier >= MetalTier::Metal4
                && let Some(m4) = bundle.metal4
            {
                candidates.push((MetalTier::Metal4, m4));
            }
            candidates.push((MetalTier::Metal3, bundle.metal3));
            if let Some(m2) = bundle.metal2 {
                candidates.push((MetalTier::Metal2, m2));
            }
        }

        let mut last_err: Option<BackendError> = None;
        for (tier, bytes) in candidates {
            match self.load_metallib_bytes(bundle.name, bytes, tier) {
                Ok(lib) => {
                    tracing::debug!(
                        library = bundle.name,
                        tier = tier.as_str(),
                        kb = bytes.len() / 1024,
                        "loaded AOT Metal library"
                    );
                    return Ok(lib);
                }
                Err(err) => {
                    tracing::warn!(
                        library = bundle.name,
                        tier = tier.as_str(),
                        error = %err,
                        "Metal library tier unavailable on this host, falling back"
                    );
                    last_err = Some(err);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| BackendError::Pipeline {
            name: bundle.name.to_owned(),
            reason: "no compatible metallib tier available".to_owned(),
        }))
    }

    /// Compiles inline Metal Shading Language source at runtime into a [`MetalLibrary`] (useful
    /// for unit tests and diagnostics).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if shader compilation fails.
    pub fn compile_source(&self, name: &str, source: &str) -> Result<MetalLibrary> {
        let ns_src = NSString::from_str(source);
        let library = self
            .device
            .newLibraryWithSource_options_error(&ns_src, None)
            .map_err(|err| BackendError::Pipeline {
                name: name.to_owned(),
                reason: err.localizedDescription().to_string(),
            })?;
        Ok(MetalLibrary {
            name: name.to_owned(),
            device: self.device.clone(),
            library,
            tier: self.gpu_profile.tier,
            library_bytes: source.len(),
            archive: None,
            pipelines: RwLock::new(HashMap::new()),
        })
    }
}
