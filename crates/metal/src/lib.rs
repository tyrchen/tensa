//! Native Apple Metal 2/3/4 runtime for `tensa` (`clade:RFC-109`, `clade:DES-439`).
//!
//! This crate is the isolated `unsafe` FFI boundary over `objc2-metal`, exposing
//! bounds-validated safe Rust APIs so all model crates and higher-level runtimes enforce
//! `#![forbid(unsafe_code)]`.
//!
//! Key capabilities shared across all tensa models:
//! - One shared [`MetalContext`] hosting multiple namespace-isolated [`MetalLibrary`] instances
//!   (each with its own compute pipeline cache so kernel names never collide across models).
//! - Automatic Metal 2 / Metal 3 / Metal 4 tier selection with `MetalContext::new_metal3()` for
//!   compatibility testing.
//! - macOS 14 `MTLResidencySet` capability guard (graceful no-op when unsupported).
//! - Explicit [`with_autoreleasepool`] reclamation scope for clean model unloading.

pub mod buffer;
pub mod context;
pub mod encoder;
pub mod model_runtime;
mod mtl4;

pub use buffer::{BufferView, MetalBuffer};
pub use context::{
    ComputePipeline, GpuProfile, MetalContext, MetalLibrary, MetalResidencySet,
    with_autoreleasepool,
};
pub use encoder::{CommandBatch, CommittedBatch};
pub use model_runtime::{
    AtomicScratchArena, BufferSlice, ModelMetalRuntime, ResidencyBuilder, ScopedBatch,
    ScopedInflightBatch, SharedBuffer,
};
