//! PyTorch-ergonomic neural network modules, [`Parameter`]/[`StateDict`] Safetensors mapping,
//! Philox weight initializers, and reusable Transformer / ResNet / DiT / UNet blocks
//! (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

pub mod error;
pub mod init;
pub mod layers;
pub mod module;

pub use error::{NnError, Result};
pub use layers::{
    BatchNorm, Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, DiTBlock, Dropout,
    Embedding, GroupNorm, LayerNorm, Linear, MultiheadAttention, ResNetBlock, RmsNorm,
    TransformerBlock, UNetBlock,
};
pub use module::{Module, Parameter, StateDict, join_prefix};
