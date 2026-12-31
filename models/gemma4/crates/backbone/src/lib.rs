//! Shared native Metal 4 / CUDA Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) text & vision
//! backbone (`clade:DES-479`, `clade:RFC-135`, `clade:RFC-137`).
#![forbid(unsafe_code)]

pub mod backbone;
pub mod batch_decode;
pub mod config;
pub mod error;
pub mod kernels;
pub mod kv_cache;
pub mod params;
pub mod speculative;
pub mod vision;
pub mod weights;

pub use backbone::{Gemma4Backbone, LoadOptions, PREFILL_CHUNK_SIZE, RopeCache, SamplingParams};
pub use batch_decode::MAX_BATCH_DECODE;
pub use config::{
    Gemma4ModelConfig, Gemma4RopeParameters, Gemma4TextConfig, Gemma4VisionConfig,
    LayerAttentionType, QuantizationConfig, RopeParams, SingleOrVecU32, TopLevelModelConfig,
};
pub use error::{Gemma4Error, Result};
pub use kernels::{
    Gemma4Backend, Gemma4Kernels, HISTOGRAM_BYTES, MAX_SDPA_SPLITS, sdpa_split_partial_bytes,
};
pub use kv_cache::{CacheToken, KvCache, TruncateOutcome};
pub use speculative::{
    Gemma4KvSnapshot, MAX_GEMMA4_SPEC_DRAFTS, NgramSpecDrafter, SpeculativeDecoderConfig,
    SpeculativeError, SpeculativeRng, SpeculativeSamplingMode, SpeculativeStats,
    SpeculativeVerifyOutcome,
};
pub use vision::{
    MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, MAX_IMAGE_SIDE, PreparedImage, VisionScratch, VisionTower,
    decode_and_prepare_image, resized_size, soft_tokens,
};
pub use weights::{
    AttnProj, BaseQuantMode, Gemma4Layer, Gemma4Weights, LayerPleWeights, LinearWeight, PleWeights,
    detect_text_prefix, load_bf16_buf, load_bf16_vec,
};
