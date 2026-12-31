//! `#![forbid(unsafe_code)]` Native GPU DFlash2 Parallel Block Speculative Draft Model
//! (`clade:RES-236`).
//!
//! Loads a local HuggingFace / MLX SafeTensors DFlash2 checkpoint (`config.json` +
//! `model.safetensors`), uploads the 5-layer draft transformer in BF16 or on-load quantized
//! `MXFP4` / `Q4Affine` / `Q8Affine` weights into GPU memory, keeps the large predecessor /
//! successor candidate-selector codebooks file-backed via `SafetensorsRepo::read_slice_at`
//! (`pread` of only `1 + top_k <= 17` tiny rows per draft position), and shares the target
//! `Qwen4Model`'s `embed_tokens` and `lm_head`.
//!
//! All proposed tokens are non-authoritative hints verified losslessly by the target model.

mod config;
mod controller;
mod graph;
mod model;
mod propose;
mod quant;
mod session;
mod tree;

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::expect_used)]
mod tests;

pub use config::{DFlash2Config, DFlash2Stats, DFlash2WeightFormat};
pub use controller::{AdaptiveDFlash2Controller, DFlash2DepthModel};
pub use model::DFlash2Model;
pub use session::DFlash2Session;
pub use tree::{DraftProposal, DraftTreeW8, build_best_first_tree_w8};

/// Maximum block size supported by DFlash2 GPU kernels (`1` anchor + up to `7` drafted tokens).
pub const DFLASH2_MAX_BLOCK: usize = 8;
/// Sparse draft distribution width emitted by `dflash_selector_walk_i8` (`<= 64`, matches
/// `selector_top_k <= 16`).
pub const DFLASH2_SPARSE_M: usize = 16;
/// Maximum number of GPU Top-K tiles used by `dflash_topk_tiles_bf16`.
pub(super) const DFLASH2_TOPK_TILES: u32 = 256;

/// Reads optional `TENSA_DFLASH2_DIR` env var pointing to a local DFlash2 checkpoint directory.
#[must_use]
pub fn dflash2_dir_from_env() -> Option<std::path::PathBuf> {
    std::env::var_os("TENSA_DFLASH2_DIR")
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}
