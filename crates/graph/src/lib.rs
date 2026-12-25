//! Shape-polymorphic Lazy IR, Elementwise + Reduction Fusion, and Parameterized JIT Compiler
//! (Metal MSL, CUDA NVRTC, CPU L1-Tiled Single-Pass) (`clade:DES-497`, M2-PR1).
#![forbid(unsafe_code)]

pub mod codegen;
pub mod error;
pub mod fusion;
pub mod ir;
pub mod jit;

pub use codegen::{CpuFusedProgram, FusedUniforms, emit_cuda_source, emit_metal_msl};
pub use error::{GraphError, Result};
pub use fusion::{
    FusedKernelKind, FusedKernelSpec, FusedStage, FusionPlan, MAX_FUSED_INPUTS, build_fusion_plan,
};
pub use ir::{
    Graph, GraphBinaryOp, GraphBuilder, GraphReduceOp, GraphUnaryOp, Node, NodeId, OpKind,
};
pub use jit::{CompiledGraph, JitBackend, JitCacheStats, JitCompiler};
