//! Zero-PyTorch pure-Rust static 35-layer LoRA training engine for Gemma 4 Strands Decider v2
//! (`clade:DES-466`, Phase 2).
//!
//! Architecture & first-principles invariants:
//! - **Frozen BF16 base weights**: reused directly from [`StrandsDeciderModel`] with zero copies.
//! - **FP32 LoRA master weights + FP32 AdamW moments + FP32 gradient accumulators + synced BF16
//!   compute copies** (`A [r, in]`, `B [out, r]`, exact HuggingFace PEFT layout, zero transposes).
//! - **Exact last-token slicing at `first_kv_shared_layer`**:
//!   - Non-shared layers `0..first_shared`: activation-checkpointed (store `x_l [S, D]` only),
//!     recomputed layer-by-layer in a single static scratchpad during backward.
//!   - KV-shared layers `first_shared..num_layers`: run on `S_eff = 1` (last token only) with full
//!     forward activation caching (~2.4 MB total for all 20 E2B Double-Wide MLP layers -> **zero
//!     recomputation**!) and exact FP32 `dK_shared / dV_shared` gradient accumulation folded back
//!     into the two KV-anchor layers (`13` sliding, `14` full).
//! - **Single-command-batch execution**: each `forward_backward` encodes embedding, 35 forward
//!   layers, readout + softcap + loss backward, and 35 backward layers into ONE GPU command batch
//!   with zero mid-step CPU-GPU synchronizations.
//! - **Standard PEFT + `tensa.artifact/1` export**: writes `adapter_model.safetensors`,
//!   `adapter_config.json`, and `manifest.json` (BLAKE3 + `prompt_sha256`).

mod backward;
mod backward_ops;
mod config;
mod forward;
mod peft;
mod state;
#[cfg(all(test, any(target_os = "macos", feature = "cuda")))]
pub(crate) mod test_helpers;
#[cfg(all(test, any(target_os = "macos", feature = "cuda")))]
mod tests;
mod trainer;

pub use config::{
    LoraConfig, LoraEvalOutput, LoraExample, LoraStepStats, LoraTarget, OptimStepStats,
};
pub use trainer::LoraTrainer;
