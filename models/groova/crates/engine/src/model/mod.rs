//! Native Metal / CUDA neural network modules for GroovaMusic Producer + MSVAE BigVGAN v2.

pub mod bigvgan;
pub mod encoder;
pub mod engine;
pub mod flow_dit;
pub mod qwen_lm;
pub mod sampling;

pub use bigvgan::{
    MsvaeBigVganDecoder, StreamingMsvaeState, kaiser_sinc_filter12, strip_ckpt_prefixes,
};
pub use encoder::{AudioFeatureEncoder, EncoderScratch};
pub use engine::GroovaEngine;
pub use flow_dit::{CfmSolveOptions, FlowDiTScratch, FlowHeadDiT, append_sinusoidal_emb};
pub use qwen_lm::{Qwen25KvCache, Qwen25Layer, Qwen25Lm, Qwen25Scratch, RopeTables};
pub use sampling::sample_abc_token;
