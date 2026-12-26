//! Core domain types, image preprocessing, and SVG extraction/validation for `unlimited-svg-rs`.

pub mod error;
pub mod preprocess;
pub mod svg;
pub mod types;

pub use error::{CoreError, Result};
pub use preprocess::{
    PreprocessedImage, preprocess_bytes, preprocess_dynamic_image, preprocess_file,
};
pub use svg::{extract_and_validate_svg, extract_svg, validate_and_analyze_svg};
pub use types::{
    CANVAS_SIZE, DEFAULT_MODEL_REPO, Precision, StreamEvent, SvgStats, TraceMetrics, TraceOptions,
    TraceResult,
};
