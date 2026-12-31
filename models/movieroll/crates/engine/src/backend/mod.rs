//! Backend primitives, quantized/BF16 linear layers, 3D axial RoPE, and FBCA/dense attention
//! for `tensa-movieroll` (`clade:DES-578` §4).

pub mod attention;
pub mod linear;

pub use attention::{
    AttentionPolicy, DenseReason, KvChunk, apply_rope_3d_interleaved, block_causal_attention,
    multi_head_sdpa,
};
pub use linear::{
    MovieRollLinear, WeightStorage, adaln_modulate, apply_gated_residual, gelu_tanh,
    layer_norm_affine, layer_norm_no_affine, rms_norm, silu,
};
