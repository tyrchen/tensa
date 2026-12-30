//! Strongly-typed zero-cost domain primitives enforcing training & tensor invariants at
//! construction and deserialization boundaries (`clade:DES-504`).
//!
//! All scalar wrappers are `#[repr(transparent)]`, `Copy`, and validate invariants once at the
//! boundary so downstream modules cannot mix up `(lr, weight_decay)`, pass `NaN`/`<= 0` learning
//! rates, divide by zero dimensions, or pass out-of-range probabilities.
#![forbid(unsafe_code)]

use std::{fmt, num::NonZeroUsize};

use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

/// Error returned when constructing a strongly-typed domain primitive from an out-of-domain value.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DomainValidationError {
    /// Value violated a numeric domain constraint.
    #[error("invalid {name}: {reason}")]
    OutOfRange {
        /// Domain primitive name.
        name: &'static str,
        /// Human-readable reason.
        reason: String,
    },
}

/// Strictly positive, finite learning rate (`0.0 < lr < inf`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct LearningRate(f32);

impl LearningRate {
    /// Validates and constructs a [`LearningRate`].
    ///
    /// # Errors
    /// Returns [`DomainValidationError::OutOfRange`] if `val` is non-finite or `<= 0.0`.
    pub fn new(val: f32) -> Result<Self, DomainValidationError> {
        if val.is_finite() && val > 0.0 {
            Ok(Self(val))
        } else {
            Err(DomainValidationError::OutOfRange {
                name: "LearningRate",
                reason: format!("expected finite value > 0.0, got {val}"),
            })
        }
    }

    /// Underlying `f32` value.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<f32> for LearningRate {
    type Error = DomainValidationError;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl<'de> Deserialize<'de> for LearningRate {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = f32::deserialize(deserializer)?;
        Self::new(v).map_err(serde::de::Error::custom)
    }
}

/// Finite non-negative decoupled weight decay (`0.0 <= wd < inf`).
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd, Serialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct WeightDecay(f32);

impl WeightDecay {
    /// Zero weight decay constant.
    pub const ZERO: Self = Self(0.0);

    /// Validates and constructs a [`WeightDecay`].
    ///
    /// # Errors
    /// Returns [`DomainValidationError::OutOfRange`] if `val` is non-finite or `< 0.0`.
    pub fn new(val: f32) -> Result<Self, DomainValidationError> {
        if val.is_finite() && val >= 0.0 {
            Ok(Self(val))
        } else {
            Err(DomainValidationError::OutOfRange {
                name: "WeightDecay",
                reason: format!("expected finite value >= 0.0, got {val}"),
            })
        }
    }

    /// Underlying `f32` value.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<f32> for WeightDecay {
    type Error = DomainValidationError;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl<'de> Deserialize<'de> for WeightDecay {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = f32::deserialize(deserializer)?;
        Self::new(v).map_err(serde::de::Error::custom)
    }
}

/// Strictly positive, finite numerical stability epsilon (e.g. `1e-5` for LayerNorm / RMSNorm).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct Epsilon(f32);

impl Epsilon {
    /// Common default epsilon (`1e-5`).
    pub const DEFAULT_NORM: Self = Self(1e-5);
    /// Common optimizer epsilon (`1e-8`).
    pub const DEFAULT_OPTIM: Self = Self(1e-8);

    /// Validates and constructs an [`Epsilon`].
    ///
    /// # Errors
    /// Returns [`DomainValidationError::OutOfRange`] if `val` is non-finite or `<= 0.0`.
    pub fn new(val: f32) -> Result<Self, DomainValidationError> {
        if val.is_finite() && val > 0.0 {
            Ok(Self(val))
        } else {
            Err(DomainValidationError::OutOfRange {
                name: "Epsilon",
                reason: format!("expected finite value > 0.0, got {val}"),
            })
        }
    }

    /// Underlying `f32` value.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl<'de> Deserialize<'de> for Epsilon {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = f32::deserialize(deserializer)?;
        Self::new(v).map_err(serde::de::Error::custom)
    }
}

/// Half-open probability or decay factor in `[0.0, 1.0)` (for dropout rate or EMA decay).
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd, Serialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct Probability(f32);

impl Probability {
    /// Zero probability (`0.0`).
    pub const ZERO: Self = Self(0.0);

    /// Validates and constructs a [`Probability`] in `[0.0, 1.0)`.
    ///
    /// # Errors
    /// Returns [`DomainValidationError::OutOfRange`] if outside `[0.0, 1.0)`.
    pub fn new(val: f32) -> Result<Self, DomainValidationError> {
        if val.is_finite() && (0.0..1.0).contains(&val) {
            Ok(Self(val))
        } else {
            Err(DomainValidationError::OutOfRange {
                name: "Probability",
                reason: format!("expected finite value in [0.0, 1.0), got {val}"),
            })
        }
    }

    /// Underlying `f32` value.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl<'de> Deserialize<'de> for Probability {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = f32::deserialize(deserializer)?;
        Self::new(v).map_err(serde::de::Error::custom)
    }
}

/// Signed tensor axis supporting PyTorch negative indexing (`-1` = last axis).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct Axis(pub i32);

impl Axis {
    /// Resolves this signed axis against a tensor `rank`, returning `0..rank`.
    ///
    /// # Errors
    /// Returns [`DomainValidationError::OutOfRange`] if out of `[-rank, rank - 1]`.
    pub fn resolve(self, rank: usize) -> Result<usize, DomainValidationError> {
        let r = i64::try_from(rank).unwrap_or(i64::MAX);
        let raw = i64::from(self.0);
        let norm = if raw < 0 { raw + r } else { raw };
        if norm >= 0 && norm < r {
            Ok(norm as usize)
        } else {
            Err(DomainValidationError::OutOfRange {
                name: "Axis",
                reason: format!("axis {} out of bounds for rank {rank}", self.0),
            })
        }
    }
}

impl From<i32> for Axis {
    #[inline]
    fn from(v: i32) -> Self {
        Self(v)
    }
}

/// Strictly non-zero tensor / batch / head / group dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct NonZeroDim(NonZeroUsize);

impl NonZeroDim {
    /// Constructs a [`NonZeroDim`] from `n`, rejecting `0`.
    ///
    /// # Errors
    /// Returns [`DomainValidationError::OutOfRange`] if `n == 0`.
    pub fn new(n: usize) -> Result<Self, DomainValidationError> {
        NonZeroUsize::new(n)
            .map(Self)
            .ok_or_else(|| DomainValidationError::OutOfRange {
                name: "NonZeroDim",
                reason: "dimension must be >= 1".to_owned(),
            })
    }

    /// Underlying `usize` value (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

impl TryFrom<usize> for NonZeroDim {
    type Error = DomainValidationError;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// Typed byte count with alignment and human-readable unit helpers.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(transparent)]
pub struct ByteSize(pub usize);

impl ByteSize {
    /// Zero bytes.
    pub const ZERO: Self = Self(0);

    /// Constructs from mebibytes (`MiB`).
    #[must_use]
    pub const fn from_mib(mib: usize) -> Self {
        Self(mib.saturating_mul(1024 * 1024))
    }

    /// Constructs from gibibytes (`GiB`).
    #[must_use]
    pub const fn from_gib(gib: usize) -> Self {
        Self(gib.saturating_mul(1024 * 1024 * 1024))
    }

    /// Raw byte count.
    #[inline]
    #[must_use]
    pub const fn bytes(self) -> usize {
        self.0
    }

    /// Rounds up to the next multiple of `align` (no-op if `align <= 1`).
    #[inline]
    #[must_use]
    pub const fn align_up(self, align: usize) -> Self {
        if align <= 1 {
            self
        } else {
            Self(self.0.next_multiple_of(align))
        }
    }

    /// Size expressed in MiB.
    #[inline]
    #[must_use]
    pub fn as_mib(self) -> f64 {
        (self.0 as f64) / (1024.0 * 1024.0)
    }

    /// Size expressed in GiB.
    #[inline]
    #[must_use]
    pub fn as_gib(self) -> f64 {
        (self.0 as f64) / (1024.0 * 1024.0 * 1024.0)
    }
}

impl fmt::Display for ByteSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 >= 1024 * 1024 * 1024 {
            write!(f, "{:.2} GiB", self.as_gib())
        } else if self.0 >= 1024 * 1024 {
            write!(f, "{:.2} MiB", self.as_mib())
        } else {
            write!(f, "{} B", self.0)
        }
    }
}

/// Deterministic PRNG seed newtype.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct Seed(pub u64);

/// Monotonically increasing training optimization step counter.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(transparent)]
pub struct StepCount(pub u64);

impl StepCount {
    /// Increments the step counter saturating on overflow and returns the new value.
    #[inline]
    pub fn next_step(&mut self) -> Self {
        self.0 = self.0.saturating_add(1);
        *self
    }

    /// Underlying `u64` step count.
    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Explicit module execution phase replacing ambiguous `bool` `training` flags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrainPhase {
    /// Training mode (dropout active, BatchNorm updates running statistics).
    #[default]
    Train,
    /// Evaluation / inference mode (dropout identity, BatchNorm uses frozen statistics).
    Eval,
}

impl TrainPhase {
    /// Returns `true` when in [`Self::Train`].
    #[inline]
    #[must_use]
    pub const fn is_train(self) -> bool {
        matches!(self, Self::Train)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_enforce_domain_primitive_invariants() {
        assert!(LearningRate::new(1e-3).is_ok());
        assert!(LearningRate::new(0.0).is_err());
        assert!(LearningRate::new(-1e-4).is_err());
        assert!(LearningRate::new(f32::NAN).is_err());
        assert!(LearningRate::new(f32::INFINITY).is_err());

        assert!(WeightDecay::new(0.0).is_ok());
        assert!(WeightDecay::new(0.01).is_ok());
        assert!(WeightDecay::new(-0.01).is_err());

        assert!(Probability::new(0.0).is_ok());
        assert!(Probability::new(0.9999).is_ok());
        assert!(Probability::new(1.0).is_err());
        assert!(Probability::new(-0.1).is_err());

        assert_eq!(Axis(-1).resolve(4).ok(), Some(3));
        assert_eq!(Axis(0).resolve(4).ok(), Some(0));
        assert!(Axis(4).resolve(4).is_err());
        assert!(Axis(-5).resolve(4).is_err());

        assert!(NonZeroDim::new(0).is_err());
        assert_eq!(NonZeroDim::new(16).ok().map(NonZeroDim::get), Some(16));

        assert_eq!(ByteSize(1).align_up(256), ByteSize(256));
        assert_eq!(ByteSize::from_mib(2).bytes(), 2 * 1024 * 1024);

        // Deserialization must also reject invalid values
        let bad_lr: Result<LearningRate, _> = serde_json::from_str("-0.1");
        assert!(bad_lr.is_err());
        let good_lr: Result<LearningRate, _> = serde_json::from_str("0.001");
        assert!(good_lr.is_ok());
    }
}
