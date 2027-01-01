//! Training recipe v1/v2 (`init`, `run`, `sweep`, `runs`) CLI runners.
#![forbid(unsafe_code)]

mod run;
mod sweep;
#[cfg(test)]
mod tests;

pub(super) use run::{run_train_from_config, run_train_init};
pub(super) use sweep::{run_train_runs, run_train_sweep};
