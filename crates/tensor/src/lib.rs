//! Backend-neutral multi-dimensional [`Tensor`], size-class [`CachingAllocator`], deterministic
//! Philox-4x32-10 RNG, and 45+ [`PrimOps`] across CPU (AMX / `faer` / `pulp`), Apple Metal 2/3/4,
//! and NVIDIA CUDA (`clade:DES-497`, M1-PR1).
#![forbid(unsafe_code)]

pub mod allocator;
pub mod error;
pub mod layout;
pub mod prim_ops;
pub mod rng;
pub mod tensor;

pub use allocator::{
    AllocatorStats, CachingAllocator, MAX_CACHE_MB_ENV, PooledBuffer, default_max_cached_bytes,
    size_class_bytes,
};
pub use error::{Result, TensorError};
pub use layout::{Layout, MAX_RANK, Shape};
pub use prim_ops::{
    BinaryOp, PhiloxMode, PrimBackend, PrimOps, ReduceOp, UnaryOp, build_cpu_prim_library,
};
pub use rng::{
    PhiloxState, philox_normal4, philox_uniform4, philox4x32_10, u32_to_uniform_open0_closed1,
};
pub use tensor::{Device, Tensor};
