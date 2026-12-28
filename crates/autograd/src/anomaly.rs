//! Thread-local `--detect-anomaly` runtime guard for pinpointing the exact operator and
//! forward call-site (`file:line:col`) responsible for the first `NaN`/`Inf` tensor or gradient
//! (`clade:DES-545` §5.3, `clade:PLAN-125` PR-8.2).
//!
//! When disabled (default), [`is_anomaly_detection_enabled`] is a single thread-local `Cell<bool>`
//! read with zero allocation and zero synchronization overhead.
#![forbid(unsafe_code)]

use std::cell::Cell;

use tensa_tensor::{PrimBackend, Tensor};

use crate::error::{AutogradError, Result};

thread_local! {
    static DETECT_ANOMALY: Cell<bool> = const { Cell::new(false) };
}

/// Returns `true` if anomaly detection (`--detect-anomaly`) is currently active on this thread.
#[inline]
#[must_use]
pub fn is_anomaly_detection_enabled() -> bool {
    DETECT_ANOMALY.with(Cell::get)
}

/// Explicitly toggles thread-local anomaly detection, returning the previous value.
pub fn set_anomaly_detection(enabled: bool) -> bool {
    DETECT_ANOMALY.with(|c| {
        let prev = c.get();
        c.set(enabled);
        prev
    })
}

/// RAII guard enabling `--detect-anomaly` for the current lexical scope and restoring the prior
/// setting on [`Drop`] (panic-safe).
#[derive(Debug)]
pub struct AnomalyDetectGuard {
    prev: bool,
}

impl Drop for AnomalyDetectGuard {
    fn drop(&mut self) {
        set_anomaly_detection(self.prev);
    }
}

/// Enables thread-local anomaly detection for the lifetime of the returned [`AnomalyDetectGuard`].
#[must_use]
pub fn detect_anomaly() -> AnomalyDetectGuard {
    let prev = set_anomaly_detection(true);
    AnomalyDetectGuard { prev }
}

/// Scans a floating-point [`Tensor`] for the first `NaN` or `Inf` value and returns an
/// [`AutogradError::AnomalyDetected`] with full diagnostic context if found.
///
/// # Errors
/// Returns [`AutogradError::AnomalyDetected`] if any element is `NaN` or `Inf`, or propagates
/// tensor readback errors.
pub fn check_tensor_finite<B: PrimBackend>(
    tensor: &Tensor<B>,
    op_name: &'static str,
    var_id: u64,
    stage: &'static str,
    forward_site: Option<&'static std::panic::Location<'static>>,
) -> Result<()> {
    if !tensor.dtype().is_floating() || tensor.numel() == 0 {
        return Ok(());
    }
    let vals = tensor.to_vec_f32()?;
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            let kind = if v.is_nan() { "NaN" } else { "Inf" };
            let site_str = forward_site.map_or_else(
                || "<unknown forward site>".to_owned(),
                |loc| format!("{}:{}:{}", loc.file(), loc.line(), loc.column()),
            );
            return Err(AutogradError::AnomalyDetected {
                op_name: op_name.to_owned(),
                var_id,
                stage: stage.to_owned(),
                detail: format!(
                    "first non-finite value {kind} ({v}) at flat index {idx} in tensor shape {:?}",
                    tensor.dims()
                ),
                forward_site: site_str,
            });
        }
    }
    Ok(())
}
