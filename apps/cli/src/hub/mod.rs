//! Zero-Python Hugging Face Hub model resolver and resumable downloader compatible with the
//! standard `~/.cache/huggingface/hub` layout.
//!
//! - Reuses any existing local snapshots downloaded by `hf`, `mlx-lm`, or `oMLX` with zero network
//!   traffic.
//! - Automatically downloads missing weights + companion tokenizer (`tokenizer.json` &
//!   `chat_template.jinja`) with `indicatif` progress bars, atomic `.part` -> final renames, HTTP
//!   Range resume, `HF_TOKEN` auth (`secrecy::SecretString`), and `HF_ENDPOINT` mirrors.
#![forbid(unsafe_code)]

mod catalog;
mod resolve;
#[cfg(test)]
mod tests;

pub use catalog::*;
pub use resolve::*;
pub use tensa_hub::{DEFAULT_HF_ENDPOINT, HubOptions};
