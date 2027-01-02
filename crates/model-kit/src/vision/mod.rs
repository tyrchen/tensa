//! Shared composable Vision Transformer towers (`SigLIP2`, `Qwen-NaViT`, `Pixtral-ViT`),
//! pure-Rust [`ImagePreprocessor`], multimodal [`VisionProjector<B>`], and
//! [`BlueprintVlmModel<B>`] built on `tensa-ops` with zero custom shaders.
#![forbid(unsafe_code)]

mod config;
mod cpu_exec;
mod exec;
mod preprocess;
mod tower;
mod vlm;
mod weights;

pub use config::{
    VisionArchitecture, VisionMlpKind, VisionNormKind, VisionProjectorActivation,
    VisionProjectorKind, VisionTowerConfig,
};
pub use preprocess::{
    ImagePreprocessor, ImagePreprocessorConfig, PreprocessedImages, PreprocessedNchwImage,
    RawImage, ResizeFilter, ResizeMode, smart_resize,
};
pub use tower::{
    PixtralVitTower, QwenNaViTTower, Siglip2Tower, VisionEmbeddings, VisionOpsBackend,
    VisionProjector, VisionTower,
};
pub use vlm::{BlueprintVlmModel, PreparedVlmInputs};
