//! Zero-MLX native GPU runtime (Apple Metal 3/4 AOT & NVIDIA CUDA) for `unlimited-svg` built on
//! `tensa-metal` / `tensa-cuda` and `tensa-core` (`clade:DES-401`, `clade:RFC-109`).
//!
//! All GPU FFI stays strictly inside `tensa-metal` / `tensa-cuda`; this crate enforces
//! `#![forbid(unsafe_code)]`.
pub mod arena;
pub mod buffer;
pub mod context;
pub mod encoder;
pub mod error;
pub mod loader;
pub mod ops;
pub mod quant;

pub use arena::{ARENA_ALIGN, ArenaSlot, ScratchArena};
pub use buffer::{BufferView, DeviceBuffer, DeviceView, MetalBuffer, StorageMode};
pub use context::{ComputePipeline, DeviceContext, MetalContext, MetalResidencySet, ResidencySet};
pub use encoder::{CommandBatch, CommandList, KernelEncoder};
pub use error::{MetalError, Result};
pub use loader::{SafetensorsReader, TensorInfo};
pub use quant::{QUANT_GROUP_SIZE, WeightMatrix};
