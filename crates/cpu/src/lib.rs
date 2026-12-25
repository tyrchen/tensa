//! High-performance multi-core SIMD/AMX CPU compute runtime for `tensa` (`clade:DES-497`).
//!
//! Implements the [`tensa_core::Backend`] contract on host CPUs using:
//! - 256-byte cache-line/SIMD aligned allocations (`CpuBuffer` / `CpuView`)
//! - Rust's `faer` 0.24 (`pulp` AVX-512 / AVX2+FMA / NEON micro-kernels + `rayon` work-stealing)
//! - Adaptive Apple Accelerate `cblas_sgemm` routing on macOS Apple Silicon (hardware AMX)
//! - Runtime-dispatched `pulp` SIMD kernels for reductions, norms, activations, and AdamW

pub mod batch;
pub mod buffer;
pub mod context;
pub mod gemm;
pub mod simd;

pub use batch::{CpuCommandBatch, CpuPendingWork};
pub use buffer::{CpuBuffer, CpuView};
pub use context::{
    CpuContext, CpuDispatchArgs, CpuKernel, CpuLibrary, CpuLibraryBuilder, CpuResidencySet,
};
pub use gemm::{
    GemmEngine, bf16_gemm_nn, bf16_gemm_nt, bf16_gemm_tn_f32, sgemm_f32, sgemm_f32_with_engine,
    sgemm_strided_f32,
};
