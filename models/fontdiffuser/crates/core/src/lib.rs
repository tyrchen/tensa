//! Pure-Rust, zero-PyTorch FontDiffuser + Rank-32 LoRA + 12-step `DPM-Solver++` +
//! `UniversalBladeSR512` calligraphy generation engine on `tensa-core` + `tensa-ops`
//! (`clade:DES-491`).
#![forbid(unsafe_code)]

pub mod config;
pub mod dpm_solver;
pub mod encoders;
pub mod error;
pub mod handwriting;
pub mod pipeline;
pub mod sr512;
pub mod train;
pub mod unet;
pub mod weights;

pub use config::{FontDiffuserConfig, GenerateConfig};
pub use dpm_solver::{NoiseScheduleVP, deterministic_randn};
pub use encoders::{ContentEncoder, ContentFeatures, StyleEncoder};
pub use error::{FontDiffuserError, Result};
pub use handwriting::{
    DEFAULT_CALIBRATION_CHARS, ExtractedGlyph, PixelBox, ScanOptions, ScannedHandwritingPage,
    generate_calibration_sheet, load_content_font, render_content_glyph_96, scan_handwriting_page,
};
pub use pipeline::{CachedStyleBank, FontDiffuserPipeline, u8_gray_to_norm_rgb_nchw};
pub use sr512::UniversalBladeSR512;
pub use train::{
    FontDiffuserLoraTrainer, GlyphPair, LoraTrainConfig, LoraTrainDataset, LoraTrainStepReport,
};
pub use unet::FontDiffuserUNet;
pub use weights::{CpuTensor, GpuConv2d, GpuGroupNorm, GpuLayerNorm, GpuLinear, WeightStore};
