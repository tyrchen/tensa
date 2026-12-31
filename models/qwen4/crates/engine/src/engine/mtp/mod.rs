//! Embedded 1-layer Lightning MTP (Multi-Token Prediction) draft head, 3-bit `151,680` shortlist
//! projection, 6-gram Prompt Lookup hybrid drafter, and GPU sampling configuration
//! (`clade:DES-398` Phase M3).

mod batched;
mod controllers;
mod head;
mod types;

#[cfg(test)]
mod tests;

pub use controllers::{AdaptiveDraftVocab, AdaptiveMtpController, DinkelbachDepthModel};
pub use head::MtpHead;
pub use tensa_guidance::{GrammarDriver, MaskAction};
pub(crate) use types::matched_draft_len;
pub use types::{
    DRAFT_SHORTLIST_VOCAB, DegenerateLoopDetector, MtpReport, PROMPT_LOOKUP_MAX_NGRAM,
    PROMPT_LOOKUP_MIN_NGRAM, PromptLookupDrafter, SamplingConfig, StreamGenerationStats,
};
