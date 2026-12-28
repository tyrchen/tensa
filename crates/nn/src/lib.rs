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
    AdaIn1d, BatchNorm, Conv1d, Conv2d, Conv3d, ConvNeXtV2Block, ConvTranspose1d, ConvTranspose2d,
    DiTBlock, DoraLinearLayer, Dropout, Embedding, GlobalResponseNorm, GroupNorm, LayerNorm,
    Linear, LoraConfig, LoraLinear, MelSpectrogram, MultiResStftLoss, MultiheadAttention,
    ResNetBlock, RmsNorm, SinusoidalTimeEmbedding, Snake1d, TransformerBlock, UNetBlock,
};
pub use module::{Module, Parameter, StateDict, join_prefix};
pub use tensa_autograd::MelSpecConfig;
