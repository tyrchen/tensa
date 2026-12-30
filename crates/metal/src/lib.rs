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
mod memory;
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

/// Enables macOS `F_NOCACHE` (`fcntl(fd, F_NOCACHE, 1)`) on `file` so bulk NVMe KV spill I/O
/// bypasses the unified-memory OS page cache and never evicts wired GPU model weights
/// (`clade:DES-476` P5).
///
/// Isolated inside `tensa-metal` so higher-level crates (`qwen4-rs-engine`, `tensa-server`) keep
/// `#![forbid(unsafe_code)]`.
///
/// # Errors
///
/// Returns the underlying OS error if `fcntl` fails.
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[allow(unsafe_code)]
pub fn set_file_nocache(file: &impl std::os::fd::AsRawFd) -> std::io::Result<()> {
    // Darwin `sys/fcntl.h`: `#define F_NOCACHE 48`
    const F_NOCACHE: i32 = 48;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    // SAFETY: `file.as_raw_fd()` is a live open file descriptor owned by `file` for the duration
    // of this call, and `F_NOCACHE` takes a single `c_int` boolean argument (`1`).
    let rc = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1_i32) };
    if rc == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}
