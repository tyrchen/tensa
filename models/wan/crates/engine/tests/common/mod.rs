//! Shared integration test fixtures and helpers for `tensa-wan`.

#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::unwrap_used
)]

pub mod ckpt;
pub mod cpu_ref;
pub mod dit_umt5;
pub mod gpu;
pub mod vae;

/// Convenience result type shared across integration test suites.
pub type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;
