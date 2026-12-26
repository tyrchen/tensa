//! Native Metal 4 / CUDA `google/embeddinggemma-2` multimodal (text + vision) bidirectional
//! embedding engine built on `gemma4-backbone` (`clade:DES-512`).
#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod model;
pub mod weights;

pub use config::{
    EmbeddingGemma2Config, EmbeddingGemma2TextConfig, PerLayerAttentionOverride,
    SentenceTransformersConfig, builtin_prompts,
};
pub use error::{EmbeddingGemma2Error, Result};
pub use model::{
    EmbedBatchOutput, EmbedInput, EmbedLoadOptions, EmbedOptions, EmbedPart, EmbeddingGemma2Model,
    MAX_SEQ_LEN, cosine_similarity, l2_normalize_inplace, mean_pool_truncate_normalize,
};
pub use weights::{EmbeddingGemma2Weights, EncoderLayerWeights};
