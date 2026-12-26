//! Device setup shared by host integration tests.

use std::sync::Arc;

use tensa::{Backend as _, BackendError, DefaultBackend};
use tensa_server::host::Backend;

/// CUDA builds also run on CPU-only CI. Skip only when no device is available,
/// preserving initialization errors before the host converts them to strings.
pub fn open_backend_or_skip() -> Result<Option<Backend>, BackendError> {
    match DefaultBackend::open() {
        Ok(device) => Ok(Some(Arc::new(device).into())),
        Err(BackendError::NoDevice) => Ok(None),
        Err(err) => Err(err),
    }
}
