//! Dataset loaders for Causal LM SFT (with assistant-only loss masking), DPO preference pairs,
//! and generative GRPO/RLOO prompt-verifier records.
#![forbid(unsafe_code)]

mod dpo_grpo;
mod parquet_io;
mod preview;
mod sft;
#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests;
mod types;

pub use dpo_grpo::{load_dpo_dataset, load_dpo_jsonl, load_grpo_dataset, load_grpo_jsonl};
pub use parquet_io::count_parquet_rows;
pub use preview::{detect_dataset_kind, preview_dataset_samples};
pub(crate) use sft::{extract_raw_sft_json_rows, tokenize_raw_json_value};
pub use sft::{
    load_sft_dataset, load_sft_jsonl, load_sft_jsonl_with_template, tokenize_chat_messages,
};
pub use types::{
    CausalExample, ChatMessage, DatasetSamplePreview, DetectedDatasetKind, DpoExample,
    GrpoPromptExample, pack_examples_by_token_budget, pack_indices_by_token_budget,
};
