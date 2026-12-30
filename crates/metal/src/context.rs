//! Native Apple Metal 2/3/4 device, command queue, multi-library pipeline cache, and
//! macOS 14-safe residency management (`clade:RFC-109`, `clade:DES-439`).

use std::{
    collections::HashMap,
    fmt,
    path::PathBuf,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use dispatch2::DispatchData;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
    sel,
};
use objc2_foundation::{NSArray, NSObjectProtocol, NSRange, NSString, NSURL};
use objc2_metal::{
    MTL4CommandQueue, MTLAllocation, MTLBinaryArchive, MTLBinaryArchiveDescriptor,
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputePipelineDescriptor, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily, MTLLibrary, MTLPipelineOption,
    MTLResidencySet, MTLResidencySetDescriptor,
};
use tensa_core::{
    Backend, BackendError, BatchOptions, DeviceBuffer, DeviceCaps, DeviceKind, KernelLibrary,
    MetalTier, Placement, ResidencySet, Result, TieredMetallib,
};

use crate::{
    buffer::{BufferView, MetalBuffer},
    encoder::CommandBatch,
    mtl4::Mtl4Runtime,
};

/// Runs `f` inside an Objective-C `@autoreleasepool` so temporary Metal/Foundation objects and
/// dropped GPU allocations are released back to the OS immediately.
pub fn with_autoreleasepool<R>(f: impl FnOnce() -> R) -> R {
    autoreleasepool(|_| f())
}

/// Cached compute pipeline handle (thin cloneable wrapper over
/// `Retained<MTLComputePipelineState>`).
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    max_threads_per_tg: usize,
    simd_width: usize,
}

impl fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComputePipeline")
            .field("max_threads_per_tg", &self.max_threads_per_tg)
            .field("simd_width", &self.simd_width)
            .finish()
    }
}

// SAFETY: `MTLComputePipelineState` is immutable after creation and safe to share across threads.
#[allow(unsafe_code)]
unsafe impl Send for ComputePipeline {}
#[allow(unsafe_code)]
unsafe impl Sync for ComputePipeline {}

impl ComputePipeline {
    /// Raw Objective-C pipeline state for binding to an `MTLComputeCommandEncoder`.
    #[must_use]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.raw
    }

    /// Hardware maximum total threads per threadgroup for this pipeline.
    #[must_use]
    pub const fn max_threads_per_tg(&self) -> usize {
        self.max_threads_per_tg
    }

    /// Hardware SIMD width (32 on Apple Silicon).
    #[must_use]
    pub const fn simd_width(&self) -> usize {
        self.simd_width
    }
}

/// Native Apple Metal GPU residency set keeping model weight buffers wired in the command queue's
/// GPU page tables (macOS 15+ / Metal 3.2+), degrading to a tracked no-op on macOS 14 hosts where
/// `MTLResidencySet` is unavailable.
pub struct MetalResidencySet {
    raw: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    mtl4_queue: Option<Retained<ProtocolObject<dyn MTL4CommandQueue>>>,
    allocated_bytes: u64,
    buffer_count: usize,
}

impl fmt::Debug for MetalResidencySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalResidencySet")
            .field("active", &self.raw.is_some())
            .field("buffer_count", &self.buffer_count)
            .field("allocated_mib", &(self.allocated_bytes / (1024 * 1024)))
            .finish()
    }
}

// SAFETY: `MTLResidencySet` and `MTLCommandQueue` are thread-safe Metal runtime objects.
#[allow(unsafe_code)]
unsafe impl Send for MetalResidencySet {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalResidencySet {}

impl Drop for MetalResidencySet {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            if let Some(q4) = self.mtl4_queue.take() {
                q4.removeResidencySet(&raw);
            }
            self.queue.removeResidencySet(&raw);
            raw.endResidency();
        }
    }
}

impl ResidencySet for MetalResidencySet {
    fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    fn buffer_count(&self) -> usize {
        self.buffer_count
    }
}

/// Detected Apple Silicon GPU hardware capability profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuProfile {
    /// Selected Metal language/runtime tier (`Metal2`, `Metal3`, or `Metal4`).
    pub tier: MetalTier,
    /// Whether the GPU supports Apple10 (M5+) hardware NAX tensor ops (`MTLGPUFamily::Apple10`).
    pub has_nax: bool,
    /// Whether the GPU has native hardware `bfloat16` ALU support (Apple8 / M2+ and newer).
    pub has_native_bf16: bool,
    /// Whether this is a wide-GPU die (`Max` or `Ultra`, 30–80 GPU cores).
    pub is_wide_gpu: bool,
    /// Whether this is an `Ultra` die.
    pub is_ultra: bool,
    /// Whether this is a `Max` die.
    pub is_max: bool,
}

impl GpuProfile {
    /// Pure capability classifier from Metal GPU family support flags and device brand string.
    #[must_use]
    pub fn from_device_caps(
        device_name: &str,
        supports_apple8: bool,
        supports_apple10: bool,
    ) -> Self {
        let upper = device_name.to_ascii_uppercase();
        let is_ultra = upper.contains("ULTRA");
        let is_max = upper.contains("MAX");
        let is_wide_gpu = is_ultra || is_max;
        let has_nax = supports_apple10 || upper.contains("M5") || upper.contains("M6");
        let has_native_bf16 = supports_apple8 || has_nax;
        let tier = if has_nax {
            MetalTier::Metal4
        } else if has_native_bf16 {
            MetalTier::Metal3
        } else {
            MetalTier::Metal2
        };
        Self {
            tier,
            has_nax,
            has_native_bf16,
            is_wide_gpu,
            is_ultra,
            is_max,
        }
    }

    /// Probes the live Metal device for Apple GPU family capabilities and die width.
    #[must_use]
    pub fn detect(device: &ProtocolObject<dyn MTLDevice>, device_name: &str) -> Self {
        // Apple GPU family raw enum values: Apple7=1007 (M1), Apple8=1008 (M2),
        // Apple9=1009 (M3/M4), Apple10=1010 (M5 with NAX).
        let supports_apple8 = device.supportsFamily(MTLGPUFamily::Apple8);
        let supports_apple10 = device.supportsFamily(MTLGPUFamily(1010));
        Self::from_device_caps(device_name, supports_apple8, supports_apple10)
    }

    /// Returns a copy downgraded to portable Metal 3 (disabling NAX fast paths for testing).
    #[must_use]
    pub const fn downgraded_to_metal3(mut self) -> Self {
        self.tier = MetalTier::Metal3;
        self.has_nax = false;
        self
    }

    /// Returns a copy downgraded to Metal 2 compatibility mode (disabling NAX and native BF16
    /// selection for older-macOS shader testing).
    #[must_use]
    pub const fn downgraded_to_metal2(mut self) -> Self {
        self.tier = MetalTier::Metal2;
        self.has_nax = false;
        self.has_native_bf16 = false;
        self
    }
}

static ARCHIVE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
// Apple's `MTLBinaryArchive` (`addComputePipelineFunctionsWithDescriptor` / `serializeToURL` ->
// `-[MTLCompiler generateMachOWithID:...]`) is not safe under concurrent in-process serialization
// and can dereference NULL when multiple threads flush archives simultaneously.
static ARCHIVE_IO_LOCK: Mutex<()> = Mutex::new(());

fn metal_archive_enabled() -> bool {
    std::env::var("TENSA_METAL_ARCHIVE")
        .ok()
        .is_none_or(|v| !matches!(v.trim(), "0" | "false" | "off" | "no"))
}

fn metal_archive_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("TENSA_METAL_ARCHIVE_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() && !trimmed.contains('\0') {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("tensa").join("metal-archives"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join("Library")
                    .join("Caches")
                    .join("tensa")
                    .join("metal-archives"),
            );
        }
    }
    None
}

// Synchronous on-disk MTLBinaryArchive persistence inside the non-Tokio Metal runtime.
#[allow(clippy::disallowed_methods)]
fn macos_build_fingerprint() -> Vec<u8> {
    std::fs::read("/System/Library/CoreServices/SystemVersion.plist").unwrap_or_default()
}

fn sanitize_archive_label(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    if clean.is_empty() {
        "lib".to_owned()
    } else {
        clean
    }
}

struct PersistentArchive {
    raw: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
    path: PathBuf,
    dirty: AtomicBool,
    loaded_from_disk: bool,
}

#[allow(clippy::disallowed_methods)]
impl PersistentArchive {
    fn open_or_create(
        device: &ProtocolObject<dyn MTLDevice>,
        lib_name: &str,
        device_name: &str,
        tier: MetalTier,
        metallib_bytes: &[u8],
    ) -> Option<Self> {
        if !metal_archive_enabled() {
            return None;
        }
        let dir = metal_archive_dir()?;
        Self::open_or_create_in_dir(device, &dir, lib_name, device_name, tier, metallib_bytes)
    }

    fn open_or_create_in_dir(
        device: &ProtocolObject<dyn MTLDevice>,
        dir: &std::path::Path,
        lib_name: &str,
        device_name: &str,
        tier: MetalTier,
        metallib_bytes: &[u8],
    ) -> Option<Self> {
        if std::fs::create_dir_all(dir).is_err() {
            return None;
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"tensa-mtl-archive-v1\0");
        hasher.update(lib_name.as_bytes());
        hasher.update(b"\0");
        hasher.update(device_name.as_bytes());
        hasher.update(b"\0");
        hasher.update(tier.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(&macos_build_fingerprint());
        hasher.update(b"\0");
        hasher.update(metallib_bytes);
        let digest = hasher.finalize().to_hex();
        let filename = format!(
            "{}-{}-{}.metallib.archive",
            sanitize_archive_label(lib_name),
            tier.as_str(),
            &digest[..16]
        );
        let path = dir.join(filename);

        let _io_guard = ARCHIVE_IO_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let desc = MTLBinaryArchiveDescriptor::new();
        let mut loaded_from_disk = false;
        let raw = if path.is_file() {
            let ns_path = NSString::from_str(&path.to_string_lossy());
            let url = NSURL::fileURLWithPath(&ns_path);
            desc.setUrl(Some(&url));
            match device.newBinaryArchiveWithDescriptor_error(&desc) {
                Ok(arch) => {
                    loaded_from_disk = true;
                    arch
                }
                Err(err) => {
                    tracing::debug!(
                        path = %path.display(),
                        error = %err.localizedDescription(),
                        "discarding stale or corrupt Metal binary archive and rebuilding"
                    );
                    let _ = std::fs::remove_file(&path);
                    desc.setUrl(None);
                    device.newBinaryArchiveWithDescriptor_error(&desc).ok()?
                }
            }
        } else {
            device.newBinaryArchiveWithDescriptor_error(&desc).ok()?
        };

        tracing::debug!(
            library = lib_name,
            tier = tier.as_str(),
            loaded_from_disk,
            path = %path.display(),
            "attached Metal binary pipeline archive"
        );
        Some(Self {
            raw,
            path,
            dirty: AtomicBool::new(false),
            loaded_from_disk,
        })
    }

    fn flush(&self) {
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return;
        }
        let _io_guard = ARCHIVE_IO_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = ARCHIVE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            "{}.tmp.{}.{}",
            self.path.file_name().map_or_else(
                || "archive".to_owned(),
                |n| n.to_string_lossy().into_owned()
            ),
            std::process::id(),
            seq
        );
        let tmp_path = self.path.with_file_name(tmp_name);
        let serialize_res = with_autoreleasepool(|| {
            let ns_tmp = NSString::from_str(&tmp_path.to_string_lossy());
            let tmp_url = NSURL::fileURLWithPath(&ns_tmp);
            self.raw
                .serializeToURL_error(&tmp_url)
                .map_err(|err| err.localizedDescription().to_string())
        });
        if let Err(err) = serialize_res {
            let _ = std::fs::remove_file(&tmp_path);
            tracing::debug!(
                path = %self.path.display(),
                error = %err,
                "failed to serialize Metal binary archive"
            );
            return;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
        }
        if let Err(err) = std::fs::rename(&tmp_path, &self.path) {
            let _ = std::fs::remove_file(&tmp_path);
            tracing::debug!(
                path = %self.path.display(),
                error = %err,
                "failed to atomically replace Metal binary archive"
            );
        }
    }
}

/// Namespace-isolated Metal shader library with its own compute pipeline cache and optional
/// cross-process on-disk `MTLBinaryArchive` (`clade:DES-478` V5-P3).
///
/// Each model crate loads its own `MetalLibrary` onto the shared [`MetalContext`], ensuring
/// identically named kernels across models never collide.
pub struct MetalLibrary {
    name: String,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    tier: MetalTier,
    library_bytes: usize,
    archive: Option<PersistentArchive>,
    pipelines: RwLock<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
}

impl Drop for MetalLibrary {
    fn drop(&mut self) {
        if let Some(ref arch) = self.archive {
            arch.flush();
        }
    }
}

impl fmt::Debug for MetalLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalLibrary")
            .field("name", &self.name)
            .field("tier", &self.tier)
            .field("library_kb", &(self.library_bytes / 1024))
            .finish()
    }
}

// SAFETY: `MTLDevice` and `MTLLibrary` are thread-safe Apple Metal objects; `pipelines` is guarded
// by `RwLock`.
#[allow(unsafe_code)]
unsafe impl Send for MetalLibrary {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalLibrary {}

impl MetalLibrary {
    /// Logical library name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Metal tier actually loaded for this library.
    #[must_use]
    pub const fn tier(&self) -> MetalTier {
        self.tier
    }

    /// Returns `true` if a shader function named `fn_name` exists in this library.
    #[must_use]
    pub fn has_function(&self, fn_name: &str) -> bool {
        let ns_name = NSString::from_str(fn_name);
        self.library.newFunctionWithName(&ns_name).is_some()
    }

    /// Returns `true` when this library attached an existing persisted on-disk `MTLBinaryArchive`.
    #[must_use]
    pub fn archive_loaded_from_disk(&self) -> bool {
        self.archive.as_ref().is_some_and(|a| a.loaded_from_disk)
    }

    /// Flushes any newly compiled compute pipelines to the on-disk `MTLBinaryArchive` atomically.
    pub fn flush_archive(&self) {
        if let Some(ref arch) = self.archive {
            arch.flush();
        }
    }

    /// Fetches (or lazily compiles and caches) a [`ComputePipeline`] for `fn_name`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if `fn_name` is missing or pipeline creation fails.
    pub fn pipeline(&self, fn_name: &str) -> Result<ComputePipeline> {
        if let Ok(guard) = self.pipelines.read()
            && let Some(cached) = guard.get(fn_name)
        {
            return Ok(ComputePipeline {
                max_threads_per_tg: cached.maxTotalThreadsPerThreadgroup(),
                simd_width: cached.threadExecutionWidth(),
                raw: cached.clone(),
            });
        }

        let ns_name = NSString::from_str(fn_name);
        let function =
            self.library
                .newFunctionWithName(&ns_name)
                .ok_or_else(|| BackendError::Pipeline {
                    name: format!("{}::{fn_name}", self.name),
                    reason: "kernel function not found in Metal library".to_owned(),
                })?;

        let state = if let Some(ref arch) = self.archive {
            let desc = MTLComputePipelineDescriptor::new();
            desc.setComputeFunction(Some(&function));
            let archives = NSArray::from_slice(&[&*arch.raw]);
            desc.setBinaryArchives(Some(&archives));
            let compiled = self
                .device
                .newComputePipelineStateWithDescriptor_options_reflection_error(
                    &desc,
                    MTLPipelineOption::None,
                    None,
                )
                .map_err(|err| BackendError::Pipeline {
                    name: format!("{}::{fn_name}", self.name),
                    reason: err.localizedDescription().to_string(),
                })?;
            let added = {
                let _io_guard = ARCHIVE_IO_LOCK
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                arch.raw
                    .addComputePipelineFunctionsWithDescriptor_error(&desc)
                    .is_ok()
            };
            if added {
                arch.dirty.store(true, Ordering::Release);
            }
            compiled
        } else {
            self.device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|err| BackendError::Pipeline {
                    name: format!("{}::{fn_name}", self.name),
                    reason: err.localizedDescription().to_string(),
                })?
        };

        let pipeline = ComputePipeline {
            max_threads_per_tg: state.maxTotalThreadsPerThreadgroup(),
            simd_width: state.threadExecutionWidth(),
            raw: state.clone(),
        };

        if let Ok(mut guard) = self.pipelines.write() {
            guard.insert(fn_name.to_owned(), state);
        }
        Ok(pipeline)
    }
}

impl KernelLibrary<MetalContext> for MetalLibrary {
    fn kernel(&self, name: &str) -> Result<ComputePipeline> {
        self.pipeline(name)
    }

    fn library_bytes(&self) -> usize {
        self.library_bytes
    }

    fn flush_pipeline_cache(&self) {
        self.flush_archive();
    }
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

impl Backend for MetalContext {
    type Buffer = MetalBuffer;
    type View<'a> = BufferView<'a>;
    type Batch = CommandBatch;
    type Kernel = ComputePipeline;
    type Library = MetalLibrary;
    type Residency = MetalResidencySet;

    const NAME: &'static str = "Metal";

    fn open() -> Result<Self> {
        Self::new()
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            kind: DeviceKind::Metal,
            metal_tier: Some(self.gpu_profile.tier),
            has_matrix_units: self.gpu_profile.has_nax,
            has_native_bf16: self.gpu_profile.has_native_bf16,
            is_wide_gpu: self.gpu_profile.is_wide_gpu,
            compute_units: 0,
            compute_capability: None,
        }
    }

    fn current_allocated_bytes(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    fn memory_telemetry(&self) -> Option<tensa_core::MemoryTelemetry> {
        crate::memory::sample_macos_memory_telemetry(&self.device)
    }

    fn map_readonly_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<MetalBuffer> {
        let tracker = self.mtl4.as_ref().map(|rt| rt.tracker());
        MetalBuffer::from_readonly_file(&self.device, path, offset, len_bytes, tracker)
    }

    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> Result<MetalBuffer> {
        self.maybe_guard_cumulative_alloc(len_bytes)?;
        let tracker = self.mtl4.as_ref().map(|rt| rt.tracker());
        MetalBuffer::alloc(&self.device, len_bytes, placement, tracker)
    }

    fn alloc_zeroed_buffer(&self, len_bytes: usize, placement: Placement) -> Result<MetalBuffer> {
        self.maybe_guard_cumulative_alloc(len_bytes)?;
        // Metal zero-initializes every new `MTLBuffer` allocation.
        let tracker = self.mtl4.as_ref().map(|rt| rt.tracker());
        MetalBuffer::alloc(&self.device, len_bytes, placement, tracker)
    }

    fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        self.maybe_guard_cumulative_alloc(std::mem::size_of_val(data))?;
        let tracker = self.mtl4.as_ref().map(|rt| rt.tracker());
        MetalBuffer::from_slice(&self.device, data, tracker)
    }

    fn write_device_slice<T: Copy>(&self, buf: &mut MetalBuffer, data: &[T]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if buf.placement() == Placement::Host {
            return buf.write_slice(data);
        }
        let len_bytes = std::mem::size_of_val(data);
        // SAFETY: `T: Copy` has a valid byte representation of `len_bytes` bytes borrowed for the
        // duration of `write_device_bytes_at`.
        #[allow(unsafe_code)]
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), len_bytes) };
        self.write_device_bytes_at(buf, 0, bytes)
    }

    fn write_device_bytes_at(
        &self,
        buf: &mut MetalBuffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MetalContext::write_device_bytes_at",
                reason: "byte range overflow".to_owned(),
            })?;
        if end > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalContext::write_device_bytes_at",
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {} bytes",
                    buf.len_bytes()
                ),
            });
        }
        if buf.placement() == Placement::Host {
            let bytes = buf.as_mut_bytes()?;
            let Some(slot) = bytes.get_mut(byte_offset..end) else {
                return Err(BackendError::InvalidArgs {
                    kernel: "MetalContext::write_device_bytes_at",
                    reason: format!("range {byte_offset}..{end} out of bounds"),
                });
            };
            slot.copy_from_slice(data);
            return Ok(());
        }
        let dst_off = buf.base_offset().checked_add(byte_offset).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: "MetalContext::write_device_bytes_at",
                reason: "MetalBuffer base_offset + byte_offset overflow".to_owned(),
            }
        })?;
        let mut stage = MetalBuffer::alloc(&self.device, data.len(), Placement::Host, None)?;
        stage.as_mut_bytes()?.copy_from_slice(data);
        with_autoreleasepool(|| -> Result<()> {
            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                BackendError::Execution("MTLCommandQueue::commandBuffer returned nil".to_owned())
            })?;
            let blit = cmd_buf.blitCommandEncoder().ok_or_else(|| {
                BackendError::Execution(
                    "MTLCommandBuffer::blitCommandEncoder returned nil".to_owned(),
                )
            })?;
            // SAFETY: `stage` owns `data.len()` bytes starting at offset 0 and `buf` owns
            // `dst_off..dst_off + data.len()` bytes; both live until `waitUntilCompleted` returns.
            #[allow(unsafe_code)]
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    stage.raw(),
                    stage.base_offset(),
                    buf.raw(),
                    dst_off,
                    data.len(),
                );
            }
            blit.endEncoding();
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            if cmd_buf.status() == MTLCommandBufferStatus::Error {
                return Err(BackendError::Execution(
                    "Metal blit upload failed".to_owned(),
                ));
            }
            Ok(())
        })
    }

    fn read_device_bytes_at(
        &self,
        buf: &MetalBuffer,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MetalContext::read_device_bytes_at",
                reason: "byte range overflow".to_owned(),
            })?;
        if end > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalContext::read_device_bytes_at",
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {} bytes",
                    buf.len_bytes()
                ),
            });
        }
        if buf.placement() == Placement::Host {
            let bytes = buf.as_bytes()?;
            let Some(slot) = bytes.get(byte_offset..end) else {
                return Err(BackendError::InvalidArgs {
                    kernel: "MetalContext::read_device_bytes_at",
                    reason: format!("range {byte_offset}..{end} out of bounds"),
                });
            };
            tensa_core::record_d2h_sync(dst.len(), "MetalContext::read_device_bytes_at")?;
            dst.copy_from_slice(slot);
            return Ok(());
        }
        let src_off = buf.base_offset().checked_add(byte_offset).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: "MetalContext::read_device_bytes_at",
                reason: "MetalBuffer base_offset + byte_offset overflow".to_owned(),
            }
        })?;
        tensa_core::record_d2h_sync(dst.len(), "MetalContext::read_device_bytes_at")?;
        let stage = MetalBuffer::alloc(&self.device, dst.len(), Placement::Host, None)?;
        with_autoreleasepool(|| -> Result<()> {
            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                BackendError::Execution("MTLCommandQueue::commandBuffer returned nil".to_owned())
            })?;
            let blit = cmd_buf.blitCommandEncoder().ok_or_else(|| {
                BackendError::Execution(
                    "MTLCommandBuffer::blitCommandEncoder returned nil".to_owned(),
                )
            })?;
            // SAFETY: `buf` owns `src_off..src_off + dst.len()` bytes and `stage` owns `dst.len()`
            // bytes; both live until `waitUntilCompleted` returns.
            #[allow(unsafe_code)]
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    buf.raw(),
                    src_off,
                    stage.raw(),
                    stage.base_offset(),
                    dst.len(),
                );
            }
            blit.endEncoding();
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            if cmd_buf.status() == MTLCommandBufferStatus::Error {
                return Err(BackendError::Execution(
                    "Metal blit download failed".to_owned(),
                ));
            }
            Ok(())
        })?;
        dst.copy_from_slice(stage.as_bytes()?);
        Ok(())
    }

    fn zero_buffer(&self, buf: &mut MetalBuffer) -> Result<()> {
        if buf.len_bytes() == 0 {
            return Ok(());
        }
        if buf.placement() == Placement::Host {
            buf.as_mut_bytes()?.fill(0);
            return Ok(());
        }
        let range = NSRange::new(buf.base_offset(), buf.len_bytes());
        with_autoreleasepool(|| -> Result<()> {
            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                BackendError::Execution("MTLCommandQueue::commandBuffer returned nil".to_owned())
            })?;
            let blit = cmd_buf.blitCommandEncoder().ok_or_else(|| {
                BackendError::Execution(
                    "MTLCommandBuffer::blitCommandEncoder returned nil".to_owned(),
                )
            })?;
            blit.fillBuffer_range_value(buf.raw(), range, 0);
            blit.endEncoding();
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            if cmd_buf.status() == MTLCommandBufferStatus::Error {
                return Err(BackendError::Execution(
                    "Metal blit zero_buffer failed".to_owned(),
                ));
            }
            Ok(())
        })
    }

    fn fill_u32_buffer(&self, buf: &mut MetalBuffer, value: u32) -> Result<()> {
        let byte_len = (buf.len_bytes() / 4) * 4;
        if byte_len == 0 {
            return Ok(());
        }
        let pattern = value.to_ne_bytes();
        if buf.placement() == Placement::Host {
            let bytes = buf.as_mut_bytes()?;
            for chunk in bytes.as_chunks_mut::<4>().0 {
                chunk.copy_from_slice(&pattern);
            }
            return Ok(());
        }
        if pattern[0] == pattern[1] && pattern[1] == pattern[2] && pattern[2] == pattern[3] {
            let range = NSRange::new(buf.base_offset(), byte_len);
            let fill_byte = pattern[0];
            return with_autoreleasepool(|| -> Result<()> {
                let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                    BackendError::Execution(
                        "MTLCommandQueue::commandBuffer returned nil".to_owned(),
                    )
                })?;
                let blit = cmd_buf.blitCommandEncoder().ok_or_else(|| {
                    BackendError::Execution(
                        "MTLCommandBuffer::blitCommandEncoder returned nil".to_owned(),
                    )
                })?;
                blit.fillBuffer_range_value(buf.raw(), range, fill_byte);
                blit.endEncoding();
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                if cmd_buf.status() == MTLCommandBufferStatus::Error {
                    return Err(BackendError::Execution(
                        "Metal blit fill_u32_buffer failed".to_owned(),
                    ));
                }
                Ok(())
            });
        }
        let mut staging = vec![0_u8; byte_len];
        for chunk in staging.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&pattern);
        }
        self.write_device_bytes_at(buf, 0, &staging)
    }

    fn begin(&self, opts: BatchOptions) -> Result<CommandBatch> {
        CommandBatch::with_options(
            &self.queue,
            self.mtl4.as_ref(),
            opts.concurrent,
            opts.caller_keeps_alive,
        )
    }

    fn wire_buffers(&self, buffers: &[&MetalBuffer]) -> Result<MetalResidencySet> {
        let mut seen_raw = std::collections::HashSet::with_capacity(buffers.len());
        let mut unique_bufs: Vec<&MetalBuffer> = Vec::with_capacity(buffers.len());
        let mut total_bytes = 0_u64;
        for &buf in buffers {
            let key = std::ptr::from_ref(buf.raw()) as usize;
            if seen_raw.insert(key) {
                unique_bufs.push(buf);
                total_bytes = total_bytes.saturating_add(buf.raw().length() as u64);
            }
        }
        if !self.supports_residency_sets {
            tracing::debug!(
                buffers = unique_bufs.len(),
                "MTLResidencySet unavailable on this macOS version; skipping residency wiring"
            );
            return Ok(MetalResidencySet {
                raw: None,
                queue: self.queue.clone(),
                mtl4_queue: None,
                allocated_bytes: total_bytes,
                buffer_count: unique_bufs.len(),
            });
        }
        if let Some(telemetry) = self.memory_telemetry()
            && let Err(err) =
                tensa_core::MemoryPolicy::default().check_wiring(&telemetry, total_bytes)
        {
            tracing::warn!(
                buffers = unique_bufs.len(),
                requested_mib = total_bytes / (1024 * 1024),
                error = %err,
                "skipping MTLResidencySet hard wiring to protect macOS wired memory headroom"
            );
            return Ok(MetalResidencySet {
                raw: None,
                queue: self.queue.clone(),
                mtl4_queue: None,
                allocated_bytes: 0,
                buffer_count: 0,
            });
        }

        let desc = MTLResidencySetDescriptor::new();
        let label = NSString::from_str("tensa_metal_weights");
        desc.setLabel(Some(&label));
        // SAFETY: `unique_bufs.len()` is a valid non-negative `NSUInteger` initial capacity hint.
        #[allow(unsafe_code)]
        unsafe {
            desc.setInitialCapacity(unique_bufs.len());
        }
        let set = self
            .device
            .newResidencySetWithDescriptor_error(&desc)
            .map_err(|err| {
                BackendError::CreationFailed(format!(
                    "newResidencySetWithDescriptor failed: {}",
                    err.localizedDescription()
                ))
            })?;
        for buf in &unique_bufs {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buf.raw());
            set.addAllocation(alloc);
        }
        set.commit();
        set.requestResidency();
        self.queue.addResidencySet(&set);
        let mtl4_queue = if let Some(rt) = &self.mtl4 {
            let q4 = rt.queue_retained();
            q4.addResidencySet(&set);
            Some(q4)
        } else {
            None
        };
        let allocated_bytes = set.allocatedSize();
        tracing::info!(
            buffers = unique_bufs.len(),
            wired_mib = allocated_bytes / (1024 * 1024),
            mtl4_attached = mtl4_queue.is_some(),
            "committed native Metal MTLResidencySet to command queue"
        );
        Ok(MetalResidencySet {
            raw: Some(set),
            queue: self.queue.clone(),
            mtl4_queue,
            allocated_bytes,
            buffer_count: unique_bufs.len(),
        })
    }

    fn reborrow<'short, 'long: 'short>(view: BufferView<'long>) -> BufferView<'short> {
        view
    }

    fn with_autoreleasepool<R>(&self, f: impl FnOnce() -> R) -> R {
        with_autoreleasepool(f)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod tests {
    use tensa_core::{Backend, MetalTier};

    use super::GpuProfile;

    #[test]
    fn test_should_classify_apple_silicon_gpu_profiles_accurately() {
        let m1_ultra = GpuProfile::from_device_caps("Apple M1 Ultra", false, false);
        assert_eq!(m1_ultra.tier, MetalTier::Metal2);
        assert!(!m1_ultra.has_nax);
        assert!(!m1_ultra.has_native_bf16);
        assert!(m1_ultra.is_wide_gpu);
        assert!(m1_ultra.is_ultra);

        let m2_max = GpuProfile::from_device_caps("Apple M2 Max", true, false);
        assert_eq!(m2_max.tier, MetalTier::Metal3);
        assert!(!m2_max.has_nax);
        assert!(m2_max.has_native_bf16);
        assert!(m2_max.is_wide_gpu);
        assert!(m2_max.is_max);

        let m5_pro = GpuProfile::from_device_caps("Apple M5 Pro", true, true);
        assert_eq!(m5_pro.tier, MetalTier::Metal4);
        assert!(m5_pro.has_nax);
        assert!(m5_pro.has_native_bf16);
        assert!(!m5_pro.is_wide_gpu);

        let m5_m3 = m5_pro.downgraded_to_metal3();
        assert_eq!(m5_m3.tier, MetalTier::Metal3);
        assert!(!m5_m3.has_nax);
    }

    #[test]
    fn test_should_persist_reload_and_recover_corrupt_metal_binary_archive() {
        let Ok(ctx) = super::MetalContext::new() else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("tensa-mtl-arch-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // Compile a tiny shader and attach a fresh binary archive in `dir`.
        let src = r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void v5_noop(device float* x [[buffer(0)]], uint id [[thread_position_in_grid]]) {
                if (id == 0u) x[0] = x[0] + 1.0f;
            }
        "#;
        let mut lib1 = ctx.compile_source("v5_arch_test", src).expect("compile");
        lib1.archive = super::PersistentArchive::open_or_create_in_dir(
            ctx.device(),
            &dir,
            "v5_arch_test",
            ctx.device_name(),
            ctx.gpu_profile().tier,
            src.as_bytes(),
        );
        assert!(lib1.archive.is_some());
        assert!(!lib1.archive_loaded_from_disk());
        let _ = lib1.pipeline("v5_noop").expect("compile pipeline 1");
        lib1.flush_archive();
        let arch_path = lib1.archive.as_ref().map(|a| a.path.clone()).expect("path");
        assert!(
            arch_path.is_file(),
            "binary archive must be persisted on disk"
        );
        drop(lib1);

        // Second load must attach the persisted binary archive cleanly from disk.
        let mut lib2 = ctx.compile_source("v5_arch_test", src).expect("compile 2");
        lib2.archive = super::PersistentArchive::open_or_create_in_dir(
            ctx.device(),
            &dir,
            "v5_arch_test",
            ctx.device_name(),
            ctx.gpu_profile().tier,
            src.as_bytes(),
        );
        assert!(lib2.archive_loaded_from_disk());
        let _ = lib2
            .pipeline("v5_noop")
            .expect("reload pipeline from archive");
        drop(lib2);

        // Corrupt the on-disk archive -> must silently recover & rebuild without failing!
        std::fs::write(&arch_path, b"corrupt-metal-archive-garbage").expect("write corrupt");
        let recovered = super::PersistentArchive::open_or_create_in_dir(
            ctx.device(),
            &dir,
            "v5_arch_test",
            ctx.device_name(),
            ctx.gpu_profile().tier,
            src.as_bytes(),
        );
        assert!(recovered.is_some());
        assert!(
            !recovered.as_ref().is_some_and(|a| a.loaded_from_disk),
            "corrupt archive must be discarded and rebuilt"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
