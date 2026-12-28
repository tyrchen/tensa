//! Standard PyTorch neural network layers and reusable architecture blocks (`clade:DES-497`,
//! `clade:DES-504`).
#![forbid(unsafe_code)]

mod attention;
mod audio;
mod blocks;
mod conv;
mod linear;
mod norm;

pub use attention::MultiheadAttention;
pub use audio::{AdaIn1d, MelSpectrogram, MultiResStftLoss, Snake1d};
pub use blocks::{
    ConvNeXtV2Block, DiTBlock, GlobalResponseNorm, ResNetBlock, SinusoidalTimeEmbedding,
    TransformerBlock, UNetBlock,
};
pub use conv::{Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d};
pub use linear::{DoraLinearLayer, Embedding, Linear, LoraConfig, LoraLinear};
pub use norm::{BatchNorm, Dropout, GroupNorm, LayerNorm, RmsNorm};
