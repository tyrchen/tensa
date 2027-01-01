//! Causal LM SFT, Full Fine-Tuning, Group-STE QAT, and Zero-Init DUS CLI runners.
#![forbid(unsafe_code)]

mod full;
mod sft;

pub(super) use full::{run_train_dus, run_train_full, run_train_full_with_overrides};
pub(super) use sft::run_train_sft;
