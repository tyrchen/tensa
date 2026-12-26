//! Zero-MLX Native Apple Metal 4 image-to-SVG inference engine for `baidu/Unlimited-SVG`
//! (`clade:DES-401`).
//!
//! # Quick Start
//!
//! ```no_run
//! use std::path::Path;
//! use tensa_unlimited_svg::engine::{EngineConfig, SvgEngine, TraceOptions};
//!
//! # fn main() -> tensa_unlimited_svg::engine::Result<()> {
//! let mut engine = SvgEngine::from_local(EngineConfig::default())?;
//! let result = engine.trace_file(Path::new("logo.png"), &TraceOptions::default())?;
//! if let Some(svg) = result.svg {
//!     std::fs::write("logo.svg", svg)?;
//! }
//! # Ok(())
//! # }
//! ```

pub mod bicubic;
#[allow(clippy::module_inception)]
pub mod engine;
pub mod error;
pub mod hub;
pub mod llm;
pub mod vision;

pub use engine::{EngineConfig, EngineDiagnostics, SvgEngine};
pub use error::{EngineError, Result};

pub use crate::core::{
    CANVAS_SIZE, DEFAULT_MODEL_REPO, Precision, PreprocessedImage, StreamEvent, SvgStats,
    TraceMetrics, TraceOptions, TraceResult, extract_and_validate_svg, extract_svg,
    preprocess_bytes, preprocess_file, validate_and_analyze_svg,
};
