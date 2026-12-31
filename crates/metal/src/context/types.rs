//! Metal compute pipeline, residency set, and Apple Silicon GPU capability profile types.

use std::fmt;

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTL4CommandQueue, MTLCommandQueue, MTLComputePipelineState, MTLDevice, MTLGPUFamily,
    MTLResidencySet,
};
use tensa_core::{MetalTier, ResidencySet};

/// Cached compute pipeline handle (thin cloneable wrapper over
/// `Retained<MTLComputePipelineState>`).
pub struct ComputePipeline {
    pub(super) raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) max_threads_per_tg: usize,
    pub(super) simd_width: usize,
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
    pub(super) raw: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    pub(super) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub(super) mtl4_queue: Option<Retained<ProtocolObject<dyn MTL4CommandQueue>>>,
    pub(super) allocated_bytes: u64,
    pub(super) buffer_count: usize,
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
