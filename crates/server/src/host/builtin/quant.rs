//! Supported base quantization for dense checkpoints.

use super::HostError;

/// Dense weight format. Pre-quantized Gemma checkpoints retain their native packing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Quant {
    /// Keep full BF16 weights.
    #[default]
    Bf16,
    /// Quantize to eight bits.
    Q8 {
        /// Number of input elements per group (32, 64 or 128).
        group_size: u32,
    },
    /// Quantize to four bits.
    Q4 {
        /// Number of input elements per group (32, 64 or 128).
        group_size: u32,
    },
}

impl Quant {
    pub(super) fn validate(self) -> Result<(), HostError> {
        match self {
            Self::Bf16
            | Self::Q4 {
                group_size: 32 | 64 | 128,
            }
            | Self::Q8 {
                group_size: 32 | 64 | 128,
            } => Ok(()),
            _ => Err(HostError::InvalidConfiguration(
                "quantization group size must be 32, 64 or 128".into(),
            )),
        }
    }
}

#[cfg(feature = "gemma4")]
pub use Quant as GemmaQuant;
#[cfg(feature = "train")]
pub use Quant as LmQuant;
