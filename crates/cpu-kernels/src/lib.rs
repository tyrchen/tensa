//! Zero-dependency, zero-`libm`, `#![forbid(unsafe_code)]` pure-slice CPU & `wasm32+simd128`
//! compute microkernels shared by `tensa-cpu`, `tensa-ops`, and edge/browser engines
//! (`clade:DES-605`).
//!
//! # Design Contract
//!
//! - **Zero mandatory dependencies**: `default = []` compiles with zero external crates and zero
//!   `libm` symbols so `wasm32-unknown-unknown` targets stay ultra-compact (`~36–66 KB` engines).
//! - **Optional native runtime SIMD (`pulp`)**: host runtimes such as `tensa-cpu` can enable the
//!   `pulp` feature for runtime AVX-512 / AVX2+FMA / NEON dispatch without adding any weight to
//!   `wasm32` builds.
//! - **Single-threaded row/tile granularity**: outer-loop multithreading (`rayon`) and large-GEMM
//!   BLAS/AMX routing remain in `tensa-cpu`; every kernel here operates directly on plain slices so
//!   LLVM LTO dead-code elimination removes unused operators completely.

#![forbid(unsafe_code)]

pub mod attn;
pub mod audio;
mod audio_whisper;
pub mod binary;
pub mod conv;
mod conv_prepacked;
mod conv_transpose;
mod conv_winograd;
pub mod math;
pub mod norm;
mod packed_gemm;
pub mod quant;
mod quant_i8;
mod quant_packed;
mod quant_packed_batch;
mod quant_q4_split16;
mod quant_sdot;
pub mod rnn;
pub mod simd;
mod simd_act;
pub mod vision;
