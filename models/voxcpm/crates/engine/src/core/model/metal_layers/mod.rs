//! Pure Apple Metal neural network layers for VoxCPM2 (`clade:DES-418`):
//! - [`MetalLinear`] (BF16 + MLX affine 4/8-bit quantized + runtime LoRA)
//! - [`MetalEmbedding`] (BF16 + MLX affine 4/8-bit quantized)
//! - [`MetalMiniCpmModel`] (MiniCPM-4 with LongRoPE, GQA, pre-allocated KV cache, muP)
//! - [`MetalLocEnc`] (local audio patch encoder)
//! - [`MetalFsq`] (Finite Scalar Quantization bottleneck)
//! - [`MetalLocDiTV2`] & [`MetalUnifiedCfm`] (Local Diffusion Transformer + FP32 Euler CFG-Zero\*)

mod attention;
mod cfm;
mod kv_cache;
mod loc_enc;
mod minicpm;
mod primitives;
mod rope;
#[cfg(test)]
mod tests;

pub use cfm::{CfmSampleOptions, MetalLocDiTV2, MetalUnifiedCfm};
pub use kv_cache::{MetalLayerKvCache, MetalModelKvCache};
pub use loc_enc::{MetalFsq, MetalLocEnc};
pub use minicpm::MetalMiniCpmModel;
pub use primitives::{MetalEmbedding, MetalLinear, MetalRmsNorm};
pub use rope::MetalLongRoPe;
