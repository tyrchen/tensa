//! First-class training precision selection (`TrainPrecision`) and live Delayed-Scaling FP8
//! step telemetry (`Fp8StepTelemetry`) shared across `tensa-lm-train`, CLI, and `tensa-server`.
#![forbid(unsafe_code)]

use std::str::FromStr;

use serde::{Deserialize, Serialize};
use tensa_core::{DeviceCaps, DeviceKind};

use super::{Fp8TrainConfig, Fp8TrainPath, Fp8TrainStats};
use crate::{
    error::{LmTrainError, Result},
    model::BaseQuantMode,
};

/// Canonical first-class training precision option (`--precision bf16|fp8|q4|q8`, recipe YAML
/// `precision: fp8`, and HTTP `/v1/train/jobs` `precision: "fp8"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum TrainPrecision {
    /// Native BF16 base weights & GEMMs.
    Bf16,
    /// Delayed-Scaling FP8 (`E4M3` forward × `E5M2 × E4M3` backward) over BF16 base weights
    /// with strict `first_last_bf16` guard (`embed_tokens` and `lm_head` always BF16/FP32).
    Fp8Delayed(Fp8TrainConfig),
    /// Zero-materialization 8-bit group-quantized base weights (`Q8` QLoRA).
    Q8 {
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: u32,
    },
    /// Zero-materialization 4-bit group-quantized base weights (`Q4` QLoRA).
    Q4 {
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: u32,
    },
    /// Dynamic mixed-precision Q4 (sensitive projections stay BF16).
    DynamicQ4 {
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: u32,
    },
}

impl Default for TrainPrecision {
    fn default() -> Self {
        Self::Q4 { group_size: 64 }
    }
}

impl TrainPrecision {
    /// Returns `TrainPrecision::Fp8Delayed` with Transformer Engine defaults (`amax_history_len =
    /// 16`, `margin = 0`, `max_nan_strikes = 3`, `fast_accum = true`, `first_last_bf16 = true`).
    #[must_use]
    pub const fn fp8_default() -> Self {
        Self::Fp8Delayed(Fp8TrainConfig::enabled_default())
    }

    /// Parses a user-facing precision string with explicit group size and optional FP8
    /// delayed-scaling hyperparameter overrides.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] for unrecognized precision tokens, invalid `group_size`,
    /// or invalid FP8 delayed-scaling hyperparameters.
    pub fn parse_with_options(
        raw: &str,
        group_size: u32,
        amax_history_len: Option<usize>,
        margin: Option<i32>,
    ) -> Result<Self> {
        if !matches!(group_size, 32 | 64 | 128) {
            return Err(LmTrainError::Config(format!(
                "invalid `--group-size` quantization group_size: must be 32, 64, or 128, got \
                 {group_size}"
            )));
        }
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp8" | "fp8_delayed" | "fp8-delayed" | "fp8_e4m3" | "fp8-e4m3" => {
                let mut cfg = Fp8TrainConfig::enabled_default();
                if let Some(h) = amax_history_len {
                    cfg.amax_history_len = h;
                }
                if let Some(m) = margin {
                    cfg.margin = m;
                }
                cfg.validate()?;
                Ok(Self::Fp8Delayed(cfg))
            }
            "q8" => Ok(Self::Q8 { group_size }),
            "q4" => Ok(Self::Q4 { group_size }),
            "dynamic_q4" | "dq4" => Ok(Self::DynamicQ4 { group_size }),
            other => Err(LmTrainError::Config(format!(
                "unsupported `--precision`/`--quant` training precision `{other}` (expected \
                 `bf16`, `fp8`, `q8`, `q4`, or `dynamic_q4`)"
            ))),
        }
    }

    /// Canonical CLI/HTTP string representation (`"bf16"`, `"fp8"`, `"q8"`, `"q4"`,
    /// `"dynamic_q4"`).
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8Delayed(_) => "fp8",
            Self::Q8 { .. } => "q8",
            Self::Q4 { .. } => "q4",
            Self::DynamicQ4 { .. } => "dynamic_q4",
        }
    }

    /// Base weight quantization mode required by [`crate::CausalLmModel::load_with_quant`].
    ///
    /// Delayed-Scaling FP8 always loads BF16 base weights so the 7 transformer projections
    /// quantize dynamically to E4M3/E5M2 while `embed_tokens` and `lm_head` stay BF16.
    #[must_use]
    pub const fn base_quant_mode(&self) -> BaseQuantMode {
        match *self {
            Self::Bf16 | Self::Fp8Delayed(_) => BaseQuantMode::Bf16,
            Self::Q8 { group_size } => BaseQuantMode::Q8 { group_size },
            Self::Q4 { group_size } => BaseQuantMode::Q4 { group_size },
            Self::DynamicQ4 { group_size } => BaseQuantMode::DynamicQ4 { group_size },
        }
    }

    /// Effective [`Fp8TrainConfig`] for trainers (`enabled == true` iff `Fp8Delayed`).
    #[must_use]
    pub const fn fp8_config(&self) -> Fp8TrainConfig {
        match *self {
            Self::Fp8Delayed(cfg) => cfg,
            Self::Bf16 | Self::Q8 { .. } | Self::Q4 { .. } | Self::DynamicQ4 { .. } => {
                Fp8TrainConfig {
                    enabled: false,
                    amax_history_len: 16,
                    margin: 0,
                    max_nan_strikes: 3,
                    fast_accum: true,
                    first_last_bf16: true,
                }
            }
        }
    }

    /// Returns `true` when Delayed-Scaling FP8 is active.
    #[must_use]
    pub const fn is_fp8(&self) -> bool {
        matches!(self, Self::Fp8Delayed(cfg) if cfg.enabled)
    }

    /// Validates this precision against the active device capabilities and returns the expected
    /// [`Fp8TrainPath`].
    ///
    /// - On CUDA SM89+ (Ada / Hopper SM90 / Blackwell SM100/SM120): returns
    ///   [`Fp8TrainPath::HardwareTensorCore`].
    /// - On CUDA SM80 (A100), Apple Metal, or CPU: returns [`Fp8TrainPath::EmulatedDequant`] when
    ///   `allow_emulated` is `true`, or a clear diagnostic [`LmTrainError::Config`] when strict
    ///   hardware-only FP8 is required (`allow_emulated == false`).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] on invalid FP8 parameters or when `allow_emulated ==
    /// false` on a non-SM89+ device.
    pub fn validate_for_device(
        &self,
        caps: &DeviceCaps,
        allow_emulated: bool,
    ) -> Result<Fp8TrainPath> {
        match *self {
            Self::Fp8Delayed(cfg) => {
                cfg.validate()?;
                let hw_fp8 = caps.kind == DeviceKind::Cuda
                    && caps.compute_capability.is_some_and(|cc| cc >= (8, 9));
                if hw_fp8 {
                    Ok(Fp8TrainPath::HardwareTensorCore)
                } else if allow_emulated {
                    Ok(Fp8TrainPath::EmulatedDequant)
                } else {
                    Err(LmTrainError::Config(format!(
                        "native hardware FP8 Tensor Cores require CUDA sm_89+ \
                         (Ada/Hopper/Blackwell), got {:?} (cc={:?}); enable deterministic \
                         emulated FP8 parity mode or select `--precision bf16` / `--precision q4`",
                        caps.kind, caps.compute_capability
                    )))
                }
            }
            Self::Bf16 | Self::Q8 { .. } | Self::Q4 { .. } | Self::DynamicQ4 { .. } => {
                Ok(Fp8TrainPath::Disabled)
            }
        }
    }
}

impl FromStr for TrainPrecision {
    type Err = LmTrainError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_with_options(s, 64, None, None)
    }
}

/// Live step-level FP8 telemetry surfaced in `TrainJobEvent::Step`, `MetricRecord`,
/// `@@colt-metric`, `TrainJobInfo`, and Tensa Studio UI pills.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Fp8StepTelemetry {
    /// Active FP8 execution path (`hardware_tensor_core`, `emulated_dequant`,
    /// `bf16_circuit_breaker`, or `disabled`).
    pub active_path: Fp8TrainPath,
    /// Whether the attached GPU supports native SM89+ hardware FP8 Tensor Cores.
    pub hardware_fp8_supported: bool,
    /// Cumulative native SM89+ hardware FP8 Tensor Core GEMM launches.
    pub fp8_gemms: u64,
    /// Cumulative deterministic emulated FP8 GEMM launches (SM80 / Metal / CPU).
    pub fp8_emulated_gemms: u64,
    /// Cumulative FP8 overflow / circuit-breaker fallback count (`nan_strikes` + BF16 fallbacks).
    pub fp8_overflow_count: u64,
    /// Maximum finite `amax` observed across tracked FP8 projections (sampled on audit/log steps
    /// with zero hot-path D2H overhead).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp8_amax_max: Option<f32>,
}

impl Fp8StepTelemetry {
    /// Constructs a live [`Fp8StepTelemetry`] snapshot from [`Fp8TrainStats`] and optional
    /// audit-step `(overflow_strikes, max_amax)`.
    #[must_use]
    pub const fn from_stats(
        stats: Fp8TrainStats,
        overflow_strikes: u64,
        amax_max: Option<f32>,
    ) -> Self {
        Self {
            active_path: stats.active_path,
            hardware_fp8_supported: stats.hardware_fp8_supported,
            fp8_gemms: stats.hw_fp8_gemms,
            fp8_emulated_gemms: stats.emulated_fp8_gemms,
            fp8_overflow_count: stats.bf16_fallback_calls.saturating_add(overflow_strikes),
            fp8_amax_max: amax_max,
        }
    }

    /// Total FP8 GEMMs executed across both hardware and emulated paths.
    #[must_use]
    pub const fn total_fp8_gemms(&self) -> u64 {
        self.fp8_gemms.saturating_add(self.fp8_emulated_gemms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_train_precision_parsing_and_device_validation() {
        let fp8: TrainPrecision = "fp8".parse().expect("parse fp8");
        assert!(fp8.is_fp8());
        assert_eq!(fp8.as_str(), "fp8");
        assert_eq!(fp8.base_quant_mode(), BaseQuantMode::Bf16);
        assert_eq!(fp8.fp8_config().amax_history_len, 16);

        let custom = TrainPrecision::parse_with_options("fp8_e4m3", 64, Some(32), Some(1))
            .expect("parse custom fp8");
        assert_eq!(custom.fp8_config().amax_history_len, 32);
        assert_eq!(custom.fp8_config().margin, 1);

        assert!(TrainPrecision::parse_with_options("fp8", 64, Some(0), None).is_err());
        assert!(TrainPrecision::parse_with_options("invalid", 64, None, None).is_err());

        let base_caps = tensa_core::DeviceCaps {
            kind: DeviceKind::Cpu,
            metal_tier: None,
            has_matrix_units: false,
            has_native_bf16: true,
            is_wide_gpu: false,
            compute_units: 1,
            compute_capability: None,
        };
        let sm120 = DeviceCaps {
            kind: DeviceKind::Cuda,
            compute_capability: Some((12, 0)),
            ..base_caps
        };
        assert_eq!(
            fp8.validate_for_device(&sm120, false).expect("sm120"),
            Fp8TrainPath::HardwareTensorCore
        );

        let sm80 = DeviceCaps {
            kind: DeviceKind::Cuda,
            compute_capability: Some((8, 0)),
            ..base_caps
        };
        assert_eq!(
            fp8.validate_for_device(&sm80, true).expect("sm80 emulated"),
            Fp8TrainPath::EmulatedDequant
        );
        assert!(fp8.validate_for_device(&sm80, false).is_err());

        let metal = DeviceCaps {
            kind: DeviceKind::Metal,
            ..base_caps
        };
        assert_eq!(
            fp8.validate_for_device(&metal, true)
                .expect("metal emulated"),
            Fp8TrainPath::EmulatedDequant
        );
    }
}
