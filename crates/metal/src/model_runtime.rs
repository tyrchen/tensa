//! Shared zero-`unsafe` model-level Metal runtime primitives built directly on top of
//! [`tensa_core::ModelRuntime`] (`clade:RFC-109`).
//!
//! All buffer slicing, atomic bump-reset scratch arena, incremental residency builder, and
//! interior-mutable single-batch encoding are shared generically with `tensa-cuda` in
//! [`tensa_core::model_runtime`]; this module adds Metal-specific tier selection (`metal2`,
//! `metal3`, `metal4` NAX) and backward-compatible type aliases.
#![forbid(unsafe_code)]

use std::{ops::Deref, sync::Arc};

use tensa_core::{MetalTier, ModelRuntime, Result, TieredMetallib};

use crate::context::MetalContext;

/// Unified-memory Metal buffer with bounds-checked host read/write helpers.
pub type SharedBuffer = tensa_core::SharedBuffer<MetalContext>;
/// Bounds-validated borrowed view into a Metal [`SharedBuffer`] or [`AtomicScratchArena`].
pub type BufferSlice<'a> = tensa_core::BufferSlice<'a, MetalContext>;
/// Lock-free atomic bump-reset GPU scratch arena on Metal.
pub type AtomicScratchArena = tensa_core::AtomicScratchArena<MetalContext>;
/// Incremental GPU residency builder wiring Metal weight buffers onto the command queue.
pub type ResidencyBuilder = tensa_core::ResidencyBuilder<MetalContext>;
/// Interior-mutable single-command-buffer batch recorder on Metal.
pub type ScopedBatch = tensa_core::ScopedBatch<MetalContext>;
/// In-flight asynchronous Metal command batch.
pub type ScopedInflightBatch = tensa_core::ScopedInflightBatch<MetalContext>;

/// Shared Apple Metal GPU context paired with one namespace-isolated model
/// [`crate::MetalLibrary`] and Metal 4 NAX capability detection.
#[derive(Debug)]
pub struct ModelMetalRuntime {
    inner: ModelRuntime<MetalContext>,
    supports_nax: bool,
}

impl Deref for ModelMetalRuntime {
    type Target = ModelRuntime<MetalContext>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl ModelMetalRuntime {
    /// Opens a standalone default [`MetalContext`] (optionally honoring `tier_env_var` such as
    /// `"VOXCPM_METAL_TIER"` or `"ITTS_METAL_TIER"`) and loads `bundle`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if Metal initialization or library loading fails.
    pub fn open(
        bundle: &TieredMetallib,
        nax_probe_kernel: &str,
        tier_env_var: Option<&str>,
    ) -> Result<Self> {
        let override_tier = tier_env_var
            .and_then(|k| std::env::var(k).ok())
            .or_else(|| std::env::var("TENSA_METAL_TIER").ok());
        let shared = match override_tier.as_deref().map(str::trim) {
            Some("metal3" | "3") => MetalContext::new_metal3()?,
            Some("metal2" | "2") => MetalContext::new_metal2()?,
            _ => MetalContext::new()?,
        };
        Self::from_shared(Arc::new(shared), bundle, nax_probe_kernel)
    }

    /// Opens a standalone Metal 3 context and loads `bundle`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if Metal initialization or library loading fails.
    pub fn open_metal3(bundle: &TieredMetallib, nax_probe_kernel: &str) -> Result<Self> {
        Self::from_shared(
            Arc::new(MetalContext::new_metal3()?),
            bundle,
            nax_probe_kernel,
        )
    }

    /// Opens a standalone Metal 2 compatibility context and loads `bundle`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if Metal initialization or library loading fails.
    pub fn open_metal2(bundle: &TieredMetallib, nax_probe_kernel: &str) -> Result<Self> {
        Self::from_shared(
            Arc::new(MetalContext::new_metal2()?),
            bundle,
            nax_probe_kernel,
        )
    }

    /// Loads `bundle` onto an existing shared [`MetalContext`] owned by `tensa-runtime`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if library loading fails.
    pub fn from_shared(
        shared: Arc<MetalContext>,
        bundle: &TieredMetallib,
        nax_probe_kernel: &str,
    ) -> Result<Self> {
        let library = shared.load_tiered_library(bundle)?;
        let supports_nax = library.tier() >= MetalTier::Metal4
            && (nax_probe_kernel.is_empty() || library.has_function(nax_probe_kernel));
        Ok(Self {
            inner: ModelRuntime::new(shared, library),
            supports_nax,
        })
    }

    /// Active Metal shader tier loaded for this model library.
    #[must_use]
    pub const fn tier(&self) -> MetalTier {
        self.inner.library().tier()
    }

    /// Embedded AOT `.metallib` size in bytes.
    #[must_use]
    pub fn aot_metallib_bytes(&self) -> usize {
        self.inner.library_bytes()
    }

    /// Embedded AOT `.metallib` size in KiB.
    #[must_use]
    pub fn aot_metallib_kb(&self) -> usize {
        self.inner.library_bytes() / 1024
    }

    /// Whether Metal 4 NAX acceleration is active for this library.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.supports_nax
    }

    /// Whether `MTLResidencySet` (macOS 15+) is available on this host.
    #[must_use]
    pub fn supports_residency_sets(&self) -> bool {
        self.inner.backend().supports_residency_sets()
    }
}
