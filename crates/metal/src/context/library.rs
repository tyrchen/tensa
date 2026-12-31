//! Namespace-isolated Metal shader libraries and persistent on-disk `MTLBinaryArchive` caching.

use std::{
    collections::HashMap,
    fmt,
    path::PathBuf,
    sync::{
        Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLLibrary, MTLPipelineOption,
};
use tensa_core::{BackendError, KernelLibrary, MetalTier, Result};

use super::{ComputePipeline, MetalContext, with_autoreleasepool};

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

pub(super) struct PersistentArchive {
    pub(super) raw: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
    pub(super) path: PathBuf,
    pub(super) dirty: AtomicBool,
    pub(super) loaded_from_disk: bool,
}

#[allow(clippy::disallowed_methods)]
impl PersistentArchive {
    pub(super) fn open_or_create(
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

    pub(super) fn open_or_create_in_dir(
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

    pub(super) fn flush(&self) {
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
    pub(super) name: String,
    pub(super) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(super) library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pub(super) tier: MetalTier,
    pub(super) library_bytes: usize,
    pub(super) archive: Option<PersistentArchive>,
    pub(super) pipelines:
        RwLock<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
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
