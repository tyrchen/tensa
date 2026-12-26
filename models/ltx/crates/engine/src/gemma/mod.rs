//! Pure-Metal Gemma 4 12B INT8-ConvRot text encoder and `FeatureExtractorV2` for LTX-2.5
//! (`clade:DES-419`, Phase 2 of `clade:PLAN-93`).

pub mod config;
pub mod model;

pub use config::{Gemma4TextConfig, GemmaError, LayerAttentionType, RopeParams};
pub use model::{EncodedPrompt, GemmaTextEncoder};
