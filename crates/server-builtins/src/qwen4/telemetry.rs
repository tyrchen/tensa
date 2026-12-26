//! Tracing subscriber setup for the server.

use anyhow::{Error, Result};
use tracing_subscriber::{EnvFilter, fmt};

/// Filter used when `RUST_LOG` is not set.
const DEFAULT_FILTER: &str = "info,tower_http=info";

/// Installs the global tracing subscriber. `RUST_LOG` overrides the default filter.
///
/// When `json_format` is `true`, emits structured JSON log lines suitable for production
/// collectors; otherwise emits human-readable logs for local development.
///
/// # Errors
///
/// Returns an error if the filter directive is invalid or a global subscriber is already set.
pub fn init(json_format: bool) -> Result<()> {
    let filter =
        EnvFilter::try_from_default_env().or_else(|_| EnvFilter::try_new(DEFAULT_FILTER))?;
    if json_format {
        fmt()
            .json()
            .with_env_filter(filter)
            .try_init()
            .map_err(Error::from_boxed)
    } else {
        fmt()
            .with_env_filter(filter)
            .try_init()
            .map_err(Error::from_boxed)
    }
}
