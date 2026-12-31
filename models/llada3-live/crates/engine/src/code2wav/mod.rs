//! Native Metal / CUDA 12 Hz -> 24 kHz causal streaming `Code2Wav` neural vocoder
//! (`clade:RFC-175`, `clade:DES-598`, `clade:PLAN-147`).
//!
//! Executes SplitRVQ -> `pre_conv(k=3)` -> 8-layer Sliding-Window Pre-Transformer (`sw=72`,
//! LayerScale) -> 2x `(CausalTransConv(2,2) + ConvNeXt(k=7))` -> 4-stage Causal BigVGAN
//! (`SnakeBeta` + overlap-add `CausalTransConv1d` + 3x dilated `CausalConv1d` residual units) ->
//! `final_conv(k=7)` in a single GPU submission with exact streaming-vs-batch parity (`< 1e-4`).
#![forbid(unsafe_code)]

mod decoder;
mod loader;
mod stages;
mod state;
mod weights;

pub use decoder::Code2WavDecoder;
pub use state::Code2WavStreamState;
pub use weights::{
    BigVganBlockWeights, BigVganResUnitWeights, CausalConv1dWeights, CausalTransConv1dWeights,
    Code2WavWeights, ConvNeXtWeights, PreTransformerLayerWeights, SnakeBetaWeights,
    SplitRvqHostWeights,
};
