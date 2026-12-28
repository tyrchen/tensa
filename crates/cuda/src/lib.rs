//! Shared NVIDIA CUDA backend for `tensa` (`clade:RFC-109`, `clade:DES-439`): implements the
//! [`tensa_core::Backend`] contract on the CUDA driver API with multi-module NVRTC compilation.
//!
//! - Model crates supply their CUDA C++ sources as a [`tensa_core::CudaSourceBundle`] and load an
//!   isolated [`CudaLibrary`] onto a shared [`CudaContext`].
//! - [`tensa_core::Placement::Host`] buffers are CUDA managed memory, giving models the same
//!   CPU-visible weight and readback buffers used on Apple unified memory.
//! - Command lists record launches and submit them in order on one stream at commit; recurring
//!   batches are replayed as CUDA graphs with only changed parameters rewritten.
//!
//! The driver and NVRTC libraries are loaded at runtime, so this crate builds on any host;
//! [`tensa_core::Backend::open`] reports [`tensa_core::BackendError::NoDevice`] where CUDA is
//! unavailable. This crate is the isolated `unsafe` FFI boundary over `cudarc`.

mod batch;
mod buffer;
mod context;
mod cublaslt;
mod graph;
mod library;
pub mod model_runtime;

pub use batch::{CommandBatch, CommittedBatch};
pub use buffer::{CudaBuffer, CudaView};
pub use context::{
    CudaContext, CudaKernel, CudaLibrary, CudaResidencySet, CudaStreamEvent, StepCaptureGuard,
};
pub use model_runtime::{
    AtomicScratchArena, BufferSlice, ModelCudaRuntime, ResidencyBuilder, ScopedBatch,
    ScopedInflightBatch, SharedBuffer,
};
