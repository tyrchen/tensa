//! Backend-neutral error type shared by every GPU runtime (`clade:DES-439`, `clade:RFC-109`).

use thiserror::Error;

/// Result alias for GPU backend operations.
pub type Result<T> = std::result::Result<T, BackendError>;

/// Errors returned by device initialization, kernel library loading, memory allocation,
/// checkpoint loading, or kernel dispatch on any GPU backend.
#[derive(Debug, Error)]
pub enum BackendError {
    /// No usable GPU device was detected on the host.
    #[error("no GPU device available on this host")]
    NoDevice,

    /// Failed to create a device object (queue, stream, command buffer, encoder, graph).
    #[error("GPU object creation failed: {0}")]
    CreationFailed(String),

    /// Failed to load a kernel library or create a kernel pipeline.
    #[error("GPU kernel/pipeline error for '{name}': {reason}")]
    Pipeline {
        /// Kernel or library name.
        name: String,
        /// Underlying driver diagnostic.
        reason: String,
    },

    /// Buffer allocation or arena reservation failed or overflowed.
    #[error("GPU buffer allocation failed: {0}")]
    Allocation(String),

    /// Invalid tensor shape, alignment, quantization spec, or dispatch parameter.
    #[error("invalid GPU kernel argument ({kernel}): {reason}")]
    InvalidArgs {
        /// Kernel or operation name.
        kernel: &'static str,
        /// Human-readable validation failure.
        reason: String,
    },

    /// Submitted GPU work failed during execution.
    #[error("GPU command execution failed: {0}")]
    Execution(String),

    /// An unexpected device-to-host synchronization occurred inside a zero-sync audit scope
    /// (`clade:DES-545` §2.1, `clade:RFC-164`).
    #[error(
        "unexpected device-to-host synchronization at '{caller}' ({calls} call(s), {bytes} bytes)"
    )]
    UnexpectedHostSync {
        /// Function or backend site that performed the readback.
        caller: &'static str,
        /// Bytes copied from device to host.
        bytes: usize,
        /// Number of host readback calls observed.
        calls: u64,
    },

    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
