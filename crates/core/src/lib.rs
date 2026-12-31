//! Backend-neutral GPU device, buffer, command list, kernel library, scratch arena,
//! affine-quantized weight, and direct-`pread` safetensors contracts (`clade:RFC-109`,
//! `clade:DES-439`).
//!
//! All model crates and higher-level runtimes code against these traits with
//! `#![forbid(unsafe_code)]`; concrete backends (`tensa-metal`, `tensa-cuda`) isolate all `unsafe`
//! FFI code behind them.
#![forbid(unsafe_code)]

pub mod amp;
pub mod arena;
pub mod block_fp8;
pub mod bundles;
pub mod cuda_abi;
pub mod device;
pub mod error;
pub mod fp8;
pub mod gemm;
pub mod gguf;
pub mod gguf_dequant;
pub mod lifecycle;
pub mod macos_vm;
pub mod memory_guard;
pub mod model_runtime;
pub mod names;
pub mod pinned;
pub mod pod;
pub mod profiler;
pub mod quant;
pub mod shared_arena;
pub mod sleep_pool;
pub mod sync_audit;
pub mod types;
pub mod weight_arena;
pub mod weights;

pub use amp::{
    AmpOpClass, AutocastEpoch, AutocastGuard, AutocastPolicy, autocast, bump_autocast_epoch,
    current_autocast, current_autocast_epoch,
};
pub use arena::{ARENA_ALIGN, ArenaSlot, ScratchArena};
pub use block_fp8::{
    BlockFp8View, BlockFp8Weight, DEFAULT_FP8_BLOCK_SIZE, dequantize_block_fp8_e4m3_to_f32,
    quantize_f32_to_block_fp8_e4m3,
};
pub use cuda_abi::{CUDA_LAUNCH_PARAMS, cuda_launch_args};
pub use device::{
    Backend, BatchOptions, CommandList, CudaSourceBundle, DeviceBuffer, DeviceCaps, DeviceKind,
    DeviceView, Fp8GemmDescriptor, GemmDescriptor, GemmLayout, KernelEncoder, KernelLibrary,
    MetalTier, PendingWork, Placement, ResidencySet, StridedBmmDescriptor, TieredMetallib,
};
pub use error::{BackendError, InsufficientMemoryError, Result};
pub use fp8::{
    DType, F8E4M3_MAX, F8E4M3_MIN_SUBNORMAL, F8E5M2_MAX, F8E5M2_MIN_SUBNORMAL, FP4_E2M1_MAX,
    FP4_E2M1_TO_F32_LUT, Fp8ScaleGranularity, Fp8Weight, dequantize_f8e4m3_to_f32,
    dequantize_f8e5m2_to_f32, dequantize_mxfp8_block32_to_f32, dequantize_nvfp4_block16_to_f32,
    f8e4m3_to_bf16, f8e4m3_to_f32, f8e5m2_to_bf16, f8e5m2_to_f32, f32_to_f8e4m3, f32_to_f8e5m2,
    f32_to_f8e5m2_sat, f32_to_fp4_e2m1, f32_to_ue8m0_ceil, fp4_e2m1_to_f32,
    quantize_f32_to_f8e4m3_per_tensor, quantize_f32_to_f8e5m2_per_tensor, ue8m0_to_f32,
};
pub use gguf::{GgufRepo, GgufTensorInfo, GgufValue};
pub use gguf_dequant::{
    GgmlType, KVALUES_IQ4NL, dequantize_gguf_bytes_to_f32, dequantize_iq4_nl_block,
    dequantize_iq4_xs_block, dequantize_q3_k_block, dequantize_q4_0_block, dequantize_q4_1_block,
    dequantize_q4_k_block, dequantize_q5_k_block, dequantize_q6_k_block, dequantize_q8_0_block,
    unpack_q3_k_scales, unpack_q4_k_scale_min,
};
pub use lifecycle::{LifecycleState, LiveResourceSnapshot, ResourceLifecycle};
pub use macos_vm::MacosVmCounters;
pub use memory_guard::{
    CrossProcessMemoryGuard, DEFAULT_LARGE_ALLOC_GUARD_BYTES, MEMORY_GUARD_ENV, MemoryPolicy,
    MemoryPressure, MemoryReservation, MemoryTelemetry, PeerReservationSummary, RUNTIME_DIR_ENV,
    ReservationRecord, format_gib,
};
pub use model_runtime::{
    AtomicScratchArena, BufferSlice, ModelRuntime, ResidencyBuilder, ScopedBatch,
    ScopedInflightBatch, SharedBuffer,
};
pub use names::{
    CheckpointRoot, FileName, MAX_PATH_SEGMENT_BYTES, MAX_REPO_PATH_BYTES, MAX_SHARD_INDEX_BYTES,
    PathNameError, PathNameErrorKind, PathNameKind, RepoPath, ShardIndex, format_escaped_name,
};
pub use pinned::{PinnedHostBuffer, PinnedHostStorage};
pub use pod::PodElement;
pub use profiler::{
    ChromeTraceDocument, ChromeTraceEvent, DEFAULT_PROFILER_MAX_EVENTS, ProfilerSessionGuard,
    TraceSpan, TraceTrack, profiler_dropped_events, profiler_export_chrome_json,
    profiler_is_enabled, profiler_record_counter, profiler_record_span, profiler_snapshot_document,
    profiler_start, profiler_start_with_capacity, profiler_stop, trace_span, trace_span_cat,
};
pub use quant::{QuantView, QuantWeight, dequantize_mlx_affine_f32, quantize_bf16_mlx_affine};
pub use shared_arena::{
    DEFAULT_SHARED_ARENA_MAX_BYTES, HashingArenaWriter, SHARED_ARENA_DIR_ENV,
    SHARED_ARENA_ENABLED_ENV, SHARED_ARENA_MAX_GIB_ENV, SHARED_ARENA_PAGE_BYTES, SharedArenaCache,
    SharedArenaMeta, align_arena_file_len, validate_arena_key,
};
pub use sleep_pool::{
    PoolTag, SleepLevel, SleepPool, SleepPoolState, SleepReport, WakeReport, fnv1a_64,
};
pub use sync_audit::{
    SYNC_AUDIT_ENV, SyncAuditGuard, SyncAuditMode, SyncAuditSnapshot, current_sync_audit_mode,
    global_d2h_sync_snapshot, record_d2h_sync, thread_d2h_sync_snapshot,
};
pub use types::{
    Axis, ByteSize, DomainValidationError, Epsilon, LearningRate, NonZeroDim, Probability, Seed,
    StepCount, TrainPhase, WeightDecay,
};
pub use weight_arena::{ArenaWeightSpan, UnifiedArenaBuilder};
pub use weights::{SafetensorsRepo, ShardTensorMeta, allowed_checkpoint_roots};
