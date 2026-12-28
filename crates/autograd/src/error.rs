//! Domain error types for `tensa-autograd` (`clade:DES-497`, M1-PR2).
#![forbid(unsafe_code)]

use tensa_core::BackendError;
use tensa_tensor::TensorError;
use thiserror::Error;

/// Fallible result type for autograd operations.
pub type Result<T> = std::result::Result<T, AutogradError>;

/// Errors returned by `tensa-autograd`.
#[derive(Debug, Error)]
pub enum AutogradError {
    /// Underlying tensor operation error.
    #[error("tensor error: {0}")]
    Tensor(#[from] TensorError),

    /// Underlying backend error (from fused `CustomFunction` super-ops).
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Invalid differentiation request (e.g., non-scalar `backward()` without `grad_output`,
    /// or input not reachable from output when `allow_unused == false`).
    #[error("autograd error: {0}")]
    InvalidGrad(String),

    /// Non-finite (`NaN`/`Inf`) activation or gradient caught by `--detect-anomaly`.
    #[error(
        "autograd anomaly detected in `{op_name}` ({stage}, var_id={var_id}) at {forward_site}: \
         {detail}"
    )]
    AnomalyDetected {
        /// Operator name that produced or backpropagated the non-finite value.
        op_name: String,
        /// Runtime [`crate::VarId`] of the offending variable.
        var_id: u64,
        /// Execution stage (`"forward"` or `"backward"`).
        stage: String,
        /// Element index, value kind, and tensor shape detail.
        detail: String,
        /// Captured Rust source location (`file:line:col`) where the forward op was created.
        forward_site: String,
    },
}
