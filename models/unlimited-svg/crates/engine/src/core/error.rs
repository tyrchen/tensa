//! Error types for `unlimited-svg-core`.

use thiserror::Error;

/// Domain error for preprocessing, configuration, and SVG validation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CoreError {
    /// Failed to decode or read an input image.
    #[error("failed to decode image: {0}")]
    ImageDecode(#[from] image::ImageError),

    /// Input image dimensions are invalid (e.g., zero width or height).
    #[error("invalid image dimensions: {width}x{height}")]
    InvalidImageDimensions {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },

    /// Generated text did not contain a complete `<svg ...>...</svg>` element.
    #[error("incomplete SVG output: missing closing </svg> tag")]
    IncompleteSvg,

    /// Extracted SVG markup failed XML parsing.
    #[error("invalid SVG XML: {0}")]
    InvalidSvgXml(String),

    /// Invalid generation parameter value.
    #[error("invalid generation parameter: {0}")]
    InvalidParameter(String),

    /// I/O failure while reading or writing image/SVG files.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `unlimited-svg-core`.
pub type Result<T> = std::result::Result<T, CoreError>;
