//! Unified native GPU runtime facade for `tensa` (`clade:RFC-109`).
//!
//! Re-exports [`tensa_core`] unconditionally, [`tensa_metal`] on macOS, and [`tensa_cuda`] when
//! the `cuda` feature is enabled.
#![forbid(unsafe_code)]

pub use tensa_autograd as autograd;
pub use tensa_core as core;
pub use tensa_core::{
    ARENA_ALIGN, AmpOpClass, ArenaSlot, AutocastEpoch, AutocastGuard, AutocastPolicy, Axis,
    Backend, BackendError, BatchOptions, ByteSize, ChromeTraceDocument, ChromeTraceEvent,
    CommandList, CrossProcessMemoryGuard, CudaSourceBundle, DEFAULT_LARGE_ALLOC_GUARD_BYTES,
    DEFAULT_PROFILER_MAX_EVENTS, DEFAULT_SHARED_ARENA_MAX_BYTES, DeviceBuffer, DeviceCaps,
    DeviceKind, DeviceView, DomainValidationError, Epsilon, Fp8GemmDescriptor, GemmDescriptor,
    GemmLayout, HashingArenaWriter, InsufficientMemoryError, KernelEncoder, KernelLibrary,
    LearningRate, LifecycleState, LiveResourceSnapshot, MEMORY_GUARD_ENV, MacosVmCounters,
    MemoryPolicy, MemoryPressure, MemoryReservation, MemoryTelemetry, MetalTier, NonZeroDim,
    PeerReservationSummary, PendingWork, PinnedHostBuffer, PinnedHostStorage, Placement,
    PodElement, Probability, ProfilerSessionGuard, QuantView, QuantWeight, RUNTIME_DIR_ENV,
    ReservationRecord, ResidencySet, ResourceLifecycle, Result, SHARED_ARENA_DIR_ENV,
    SHARED_ARENA_ENABLED_ENV, SHARED_ARENA_MAX_GIB_ENV, SHARED_ARENA_PAGE_BYTES, SYNC_AUDIT_ENV,
    SafetensorsRepo, ScratchArena, Seed, ShardTensorMeta, SharedArenaCache, SharedArenaMeta,
    StepCount, SyncAuditGuard, SyncAuditMode, SyncAuditSnapshot, TieredMetallib, TraceSpan,
    TraceTrack, TrainPhase, WeightDecay, align_arena_file_len, autocast, bump_autocast_epoch,
    current_autocast, current_autocast_epoch, current_sync_audit_mode, format_gib,
    global_d2h_sync_snapshot, profiler_dropped_events, profiler_export_chrome_json,
    profiler_is_enabled, profiler_record_counter, profiler_record_span, profiler_snapshot_document,
    profiler_start, profiler_start_with_capacity, profiler_stop, record_d2h_sync,
    thread_d2h_sync_snapshot, trace_span, trace_span_cat, validate_arena_key,
};
pub use tensa_cpu as cpu;
#[cfg(feature = "cuda")]
pub use tensa_cuda as cuda;
pub use tensa_data as data;
pub use tensa_dist as dist;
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
