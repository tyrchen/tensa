//! VoxCPM2 native Apple Metal neural network layers and full model implementation
//! (`clade:DES-418`).

pub mod metal_layers;
pub mod metal_vae;
pub mod voxcpm2;

pub use voxcpm2::{
    AudioChunk, GenerationStats, MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES, SynthesisRequest, VoicePrompt,
    VoxCpm2Model,
};
