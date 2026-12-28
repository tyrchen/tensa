//! Unified native GPU runtime facade for `tensa` (`clade:RFC-109`).
//!
//! Re-exports [`tensa_core`] unconditionally, [`tensa_metal`] on macOS, and [`tensa_cuda`] when
//! the `cuda` feature is enabled.
#![forbid(unsafe_code)]

pub use tensa_autograd as autograd;
pub use tensa_core as core;
pub use tensa_core::{
    ARENA_ALIGN, AmpOpClass, ArenaSlot, AutocastEpoch, AutocastGuard, AutocastPolicy, Axis,
    Backend, BackendError, BatchOptions, ByteSize, CommandList, CudaSourceBundle, DeviceBuffer,
    DeviceCaps, DeviceKind, DeviceView, DomainValidationError, Epsilon, Fp8GemmDescriptor,
    GemmDescriptor, GemmLayout, KernelEncoder, KernelLibrary, LearningRate, LifecycleState,
    LiveResourceSnapshot, MetalTier, NonZeroDim, PendingWork, PinnedHostBuffer, PinnedHostStorage,
    Placement, PodElement, Probability, QuantView, QuantWeight, ResidencySet, ResourceLifecycle,
    Result, SYNC_AUDIT_ENV, SafetensorsRepo, ScratchArena, Seed, ShardTensorMeta, StepCount,
    SyncAuditGuard, SyncAuditMode, SyncAuditSnapshot, TieredMetallib, TrainPhase, WeightDecay,
    autocast, bump_autocast_epoch, current_autocast, current_autocast_epoch,
    current_sync_audit_mode, global_d2h_sync_snapshot, record_d2h_sync, thread_d2h_sync_snapshot,
};
pub use tensa_cpu as cpu;
#[cfg(feature = "cuda")]
pub use tensa_cuda as cuda;
pub use tensa_data as data;
pub use tensa_graph as graph;
pub use tensa_guidance as guidance;
pub use tensa_import as import;
#[cfg(target_os = "macos")]
pub use tensa_metal as metal;
pub use tensa_nn as nn;
pub use tensa_ops as ops;
pub use tensa_optim as optim;
pub use tensa_tensor as tensor;
pub use tensa_vision_train as vision_train;

/// Default platform GPU backend: Apple Metal on macOS when `cuda` feature is not active.
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub type DefaultBackend = tensa_metal::MetalContext;

/// Default platform GPU backend: NVIDIA CUDA whenever the `cuda` feature is enabled.
#[cfg(feature = "cuda")]
pub type DefaultBackend = tensa_cuda::CudaContext;
