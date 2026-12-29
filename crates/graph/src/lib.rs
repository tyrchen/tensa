//! Shape-polymorphic Lazy IR, Elementwise + Reduction Fusion, Parameterized JIT Compiler
//! (Metal MSL, CUDA NVRTC, CPU L1-Tiled SIMD), Static Liveness Buffer Planning, Budget-Driven
//! Activation Checkpointing, Single-GPU CPU Offload, and AMP (`clade:DES-497`, M2-PR1 & M2-PR2).
#![forbid(unsafe_code)]

pub mod amp;
pub mod checkpoint;
pub mod codegen;
pub mod error;
pub mod fusion;
pub mod ir;
pub mod jit;
pub mod memory;
pub mod offload;
pub mod region;
pub mod step_capture;

pub use amp::{
    AmpOpClass, AutocastEpoch, AutocastGuard, AutocastPolicy, Fp8DelayedScaler, GradScaler,
    autocast, bump_autocast_epoch, current_autocast, current_autocast_epoch,
};
pub use checkpoint::{LayerCost, RematBudgetPlanner, RematPlan, checkpoint, checkpoint_multi};
pub use codegen::{
    CpuFusedProgram, FusedUniforms, emit_cuda_source, emit_cuda_source_for_dtype, emit_metal_msl,
    emit_metal_msl_for_dtype,
};
pub use error::{GraphError, Result};
pub use fusion::{
    FusedKernelKind, FusedKernelSpec, FusedStage, FusionPlan, MAX_FUSED_INPUTS, build_fusion_plan,
};
pub use ir::{
    Graph, GraphBinaryOp, GraphBuilder, GraphReduceOp, GraphUnaryOp, Node, NodeId, OpKind,
};
pub use jit::{CompiledGraph, JitBackend, JitCacheStats, JitCompiler};
pub use memory::{BufferSlot, LivenessPlan, MemoryPlanner};
pub use offload::{
    ActivationOffloadRing, ActivationRingStats, AsyncOffloadedTensor, CpuOffloadManager,
    InFlightPrefetch, OffloadStats, OffloadedTensor,
};
pub use region::{RegionCompiler, compile_region};
pub use step_capture::{
    BackendStepGraphDriver, CudaGraphMode, DEFAULT_MAX_STEP_GRAPH_BUCKETS, DeviceGradScaler,
    StepBucketKey, StepGraphDriver, StepGraphStats, StepRunner, StepTelemetry,
};
