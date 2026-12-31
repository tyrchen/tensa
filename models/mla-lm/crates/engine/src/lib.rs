//! Backend-generic native Multi-Head Latent Attention (MLA) + DeepSeekMoE inference engine
//! (`clade:RFC-176`, `clade:DES-604`).
//!
//! Supports DeepSeek-V2-Lite, Moonlight-16B-A3B (`q_lora_rank = None`, Softmax routing), and
//! DeepSeek-V3 / R1 (`q_lora_rank = Some(1536)`, Sigmoid + `e_score_correction_bias` routing)
//! across SafeTensors BF16, 2D `BlockFp8 (128x128)`, and GGUF `deepseek2` checkpoints with zero
//! model-private GPU shaders.
#![forbid(unsafe_code)]

pub mod config;
#[cfg(feature = "cpu")]
mod cpu_ops;
pub mod error;
pub mod model;
mod moe;
pub mod ops;
pub mod weights;

pub use config::{MlaLmConfig, ScoringFunc};
pub use error::{MlaLmError, Result};
pub use model::MlaLmModel;
pub use ops::{MlaLmBackend, MlaLmOps};
pub use weights::{
    DenseSwiGlu, MlaAttentionWeights, MlaEmbedding, MlaLayerWeights, MlaLinear, MlaLmWeights,
    MlaMlpWeights, MlaQueryWeights, MlaRoutedExperts, split_kv_b_proj_bf16,
};
