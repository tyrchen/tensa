//! Launch ABI shared by every CUDA kernel and the CUDA runtime (`clade:DES-439`).
//!
//! `tensa-cuda` passes a fixed set of leading arguments to every kernel, before the buffers and
//! uniforms bound through [`crate::KernelEncoder`]. A kernel that declares a different number of
//! leading parameters reads every later argument from the wrong slot, so code that generates kernel
//! source must take the declarations from [`CUDA_LAUNCH_PARAMS`], and the runtime must take the
//! values from [`cuda_launch_args`]. The two share one length and cannot drift apart.

/// Declarations of the leading parameters of every CUDA kernel, in order.
///
/// Matches `TENSA_GRID_PARAM` in `crates/ops/cuda/common.cuh`.
///
/// # Examples
///
/// ```
/// use tensa_core::CUDA_LAUNCH_PARAMS;
///
/// let signature = format!(
///     "extern \"C\" __global__ void fill({}, float* out)",
///     CUDA_LAUNCH_PARAMS.join(", ")
/// );
/// assert!(signature.contains("tensa_block_offset, float* out"));
/// ```
pub const CUDA_LAUNCH_PARAMS: [&str; 2] = [
    "const uint3 tensa_threads_per_grid",
    "const uint3 tensa_block_offset",
];

/// Values of the [`CUDA_LAUNCH_PARAMS`] for one launch, each a `uint3` padded to 16 bytes.
///
/// # Examples
///
/// ```
/// use tensa_core::{CUDA_LAUNCH_PARAMS, cuda_launch_args};
///
/// let args = cuda_launch_args([1000, 1, 1], [0, 0, 0]);
/// assert_eq!(args.len(), CUDA_LAUNCH_PARAMS.len());
/// assert_eq!(args[0], [1000, 1, 1, 0]);
/// ```
#[inline]
#[must_use]
pub const fn cuda_launch_args(
    threads_per_grid: [u32; 3],
    block_offset: [u32; 3],
) -> [[u32; 4]; CUDA_LAUNCH_PARAMS.len()] {
    let [tx, ty, tz] = threads_per_grid;
    let [bx, by, bz] = block_offset;
    [[tx, ty, tz, 0], [bx, by, bz, 0]]
}
