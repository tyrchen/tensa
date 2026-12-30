//! Backend-neutral error type shared by every GPU runtime (`clade:DES-439`, `clade:RFC-109`).

use thiserror::Error;

/// Result alias for GPU backend operations.
pub type Result<T> = std::result::Result<T, BackendError>;

/// Detailed telemetry payload for [`BackendError::InsufficientMemory`], boxed inside the enum to
/// keep `size_of::<BackendError>()` small on hot paths (`clade:RFC-169`, `clade:DES-577`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsufficientMemoryError {
    /// Bytes requested by the caller.
    pub needed_bytes: u64,
    /// Safe available bytes remaining after OS/wired reserves and peer reservations.
    pub available_bytes: u64,
    /// Total physical RAM (unified memory) or GPU VRAM in bytes.
    pub total_bytes: u64,
    /// Global wired memory bytes (`0` on non-unified backends).
    pub wired_bytes: u64,
    /// Effective wired memory ceiling in bytes (`0` when not applicable).
    pub wired_limit_bytes: u64,
    /// Human-readable OS memory pressure tier (`normal`, `warning`, `critical`).
    pub pressure: String,
    /// Caller operation or model identifier.
    pub reason: String,
}

impl std::fmt::Display for InsufficientMemoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const GIB: f64 = 1_073_741_824.0;
        write!(
            f,
            "insufficient memory for '{}': need {:.2} GiB, safe available {:.2} GiB (total {:.2} \
             GiB, wired {:.2}/{:.2} GiB, pressure={})",
            self.reason,
            (self.needed_bytes as f64) / GIB,
            (self.available_bytes as f64) / GIB,
            (self.total_bytes as f64) / GIB,
            (self.wired_bytes as f64) / GIB,
            (self.wired_limit_bytes as f64) / GIB,
            self.pressure,
        )
    }
}

/// Errors returned by device initialization, kernel library loading, memory allocation,
/// checkpoint loading, or kernel dispatch on any GPU backend.
#[derive(Debug, Error)]
#[non_exhaustive]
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

    /// Host or device available memory / wired headroom / memory pressure cannot safely satisfy
    /// the requested allocation (`clade:RFC-169`, `clade:DES-577`).
    #[error("{0}")]
    InsufficientMemory(Box<InsufficientMemoryError>),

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
