//! Single-encoder GPU command batch recorder delegated to `tensa-metal` / `tensa-cuda`.

pub use tensa_core::{CommandList, KernelEncoder};
#[cfg(feature = "cuda")]
pub use tensa_cuda::CommandBatch;
#[cfg(not(feature = "cuda"))]
pub use tensa_metal::CommandBatch;
