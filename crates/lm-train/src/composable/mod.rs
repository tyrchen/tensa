//! Unified composable training framework bridging Track A (high-throughput LM trainers) and
//! Track B (`tensa-autograd` / `tensa-optim` custom modules) (`clade:DES-545` §4.1,
//! `clade:PLAN-125` PR-2.1).
//!
//! Provides 100% domain-agnostic building blocks:
//! - [`QatRecipe`] & [`ParamGroupRule`] for per-module mixed-precision Group-STE QAT and
//!   differentiated learning-rate / weight-decay schedules
//! - [`LossTerm`] & [`CompositeLoss`] for arbitrary weighted loss compositions (`SftCceLoss`,
//!   `LogZAnchorLoss`, `PairwiseMarginLoss`, `WeightedDpoLoss`, `SimPoLoss`, `OrpoLoss`, `KtoLoss`)
//! - [`VocabIndexMap`], [`SubspaceWeightTable`], and [`TeacherProvider`] for memory-bounded
//!   cross-vocabulary / weighted-subspace distillation.
#![forbid(unsafe_code)]

pub mod distill;
pub mod losses;
pub mod qat;

use std::{collections::BTreeMap, fmt, path::Path};

pub use distill::{
    AnchorSelfKlLoss, ChunkedTopkKdLoss, OfflineTopkCacheTeacher, OfflineTopkRecord,
    OnlineChunkedTeacher,
};
pub use losses::{
    CompositeLoss, KtoLoss, LogZAnchorLoss, LossContext, LossOutput, LossTerm, OrpoLoss,
    PairwiseMarginLoss, SftCceLoss, SimPoLoss, WeightedDpoLoss,
};
pub use qat::{
    ParamGroupRule, QatModuleRule, QatModuleSpec, QatRecipe, QatRuleAction, QatSchemeConfig,
    ResolvedParamGroupPolicy, glob_match,
};
use serde::{Deserialize, Serialize};
use tensa_tensor::{PrimBackend, Tensor};

use crate::error::{LmTrainError, Result};

/// Generic 1-to-1 student-to-teacher vocabulary index mapping (`student_id -> teacher_id`),
/// enabling online/offline distillation across models with different tokenizers or vocabulary
/// sizes without hardcoding any domain vocabulary (`clade:DES-545` §4.1).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VocabIndexMap {
    /// Student vocabulary size `V_s`.
    pub student_vocab_size: usize,
    /// Teacher vocabulary size `V_t`.
    pub teacher_vocab_size: usize,
    /// Maps each student token id `0..V_s` to an optional teacher token id `< V_t` (`None` if
    /// unmapped / excluded from KL alignment).
    pub student_to_teacher: Vec<Option<u32>>,
}

impl VocabIndexMap {
    /// Identity mapping when student and teacher share the same vocabulary of size `vocab_size`.
    #[must_use]
    pub fn identity(vocab_size: usize) -> Self {
        let student_to_teacher = (0..vocab_size).map(|i| u32::try_from(i).ok()).collect();
        Self {
            student_vocab_size: vocab_size,
            teacher_vocab_size: vocab_size,
            student_to_teacher,
        }
    }

    /// Loads and validates a JSON [`VocabIndexMap`] from `path`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid JSON or out-of-range teacher token ids.
    #[allow(clippy::disallowed_methods)]
    pub fn load_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let map: Self = serde_json::from_str(&raw)
            .map_err(|e| LmTrainError::Config(format!("invalid VocabIndexMap JSON: {e}")))?;
        map.validate()?;
        Ok(map)
    }

    /// Validates mapping length and index bounds.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on length mismatch or out-of-bounds teacher ids.
    pub fn validate(&self) -> Result<()> {
        if self.student_to_teacher.len() != self.student_vocab_size {
            return Err(LmTrainError::Config(format!(
                "VocabIndexMap length {} != student_vocab_size {}",
                self.student_to_teacher.len(),
                self.student_vocab_size
            )));
        }
        for (sid, &tid_opt) in self.student_to_teacher.iter().enumerate() {
            if let Some(tid) = tid_opt
                && (tid as usize) >= self.teacher_vocab_size
            {
                return Err(LmTrainError::Config(format!(
                    "VocabIndexMap student id {sid} maps to teacher id {tid} >= \
                     teacher_vocab_size {}",
                    self.teacher_vocab_size
                )));
            }
        }
        Ok(())
    }

    /// Converts into dense `Vec<u32>` using `u32::MAX` sentinel for unmapped student ids.
    #[must_use]
    pub fn to_dense_u32(&self) -> Vec<u32> {
        self.student_to_teacher
            .iter()
            .map(|opt| opt.unwrap_or(u32::MAX))
            .collect()
    }

    /// Builds the inverse `teacher_id -> student_id` lookup table (`len = teacher_vocab_size`,
    /// `u32::MAX` for unmapped teacher ids) used by 1 MiB chunked teacher Top-K extraction.
    #[must_use]
    pub fn to_teacher_to_student_u32(&self) -> Vec<u32> {
        let mut t2s = vec![u32::MAX; self.teacher_vocab_size];
        for (sid, &tid_opt) in self.student_to_teacher.iter().enumerate() {
            if let Some(tid) = tid_opt
                && (tid as usize) < self.teacher_vocab_size
                && let Ok(sid_u32) = u32::try_from(sid)
            {
                t2s[tid as usize] = sid_u32;
            }
        }
        t2s
    }
}

/// One weighted vocabulary subspace group (e.g., structural tokens, rare tokens, or high-salience
/// symbols) in [`SubspaceWeightTable`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SubspaceWeightGroup {
    /// Human-readable group label for telemetry.
    #[serde(default)]
    pub name: String,
    /// Token IDs assigned `weight` during loss/KL aggregation.
    pub token_ids: Vec<u32>,
    /// Positive finite multiplier (`1.0` = default weight).
    pub weight: f32,
}

/// Generic per-token loss weight lookup table loaded from external JSON (`{ "groups": [...] }`),
/// keeping `tensa` 100% free of domain-specific token lists (`clade:DES-545` §4.1).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SubspaceWeightTable {
    /// Default weight for tokens not listed in any group (defaults to `1.0`).
    #[serde(default = "default_one")]
    pub default_weight: f32,
    /// Ordered list of token groups; later groups override earlier ones if a token appears twice.
    #[serde(default)]
    pub groups: Vec<SubspaceWeightGroup>,
}

const fn default_one() -> f32 {
    1.0
}

impl SubspaceWeightTable {
    /// Loads and validates a [`SubspaceWeightTable`] from JSON.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid JSON or non-finite/negative weights.
    #[allow(clippy::disallowed_methods)]
    pub fn load_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let table: Self = serde_json::from_str(&raw)
            .map_err(|e| LmTrainError::Config(format!("invalid SubspaceWeightTable JSON: {e}")))?;
        table.validate()?;
        Ok(table)
    }

    /// Validates all weights are finite and non-negative.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid weights.
    pub fn validate(&self) -> Result<()> {
        if !self.default_weight.is_finite() || self.default_weight < 0.0 {
            return Err(LmTrainError::Config(format!(
                "SubspaceWeightTable default_weight must be finite >= 0, got {}",
                self.default_weight
            )));
        }
        for (idx, g) in self.groups.iter().enumerate() {
            if !g.weight.is_finite() || g.weight < 0.0 {
                return Err(LmTrainError::Config(format!(
                    "SubspaceWeightTable group {idx} ('{}') weight must be finite >= 0, got {}",
                    g.name, g.weight
                )));
            }
        }
        Ok(())
    }

    /// Expands into a dense `[vocab_size]` FP32 per-token weight vector ready for GPU upload.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if any token id is `>= vocab_size`.
    pub fn materialize_weights(&self, vocab_size: usize) -> Result<Vec<f32>> {
        self.validate()?;
        let mut weights = vec![self.default_weight; vocab_size];
        for g in &self.groups {
            for &tid in &g.token_ids {
                let idx = tid as usize;
                if idx >= vocab_size {
                    return Err(LmTrainError::Config(format!(
                        "SubspaceWeightTable token id {tid} >= vocab_size {vocab_size}"
                    )));
                }
                weights[idx] = g.weight;
            }
        }
        Ok(weights)
    }
}

/// Sparse Top-K teacher log-probability batch produced by a [`TeacherProvider`] (`[T, K]`).
#[derive(Debug, Clone)]
pub struct TeacherTopKBatch<B: PrimBackend> {
    /// Teacher top-K token indices mapped to student vocabulary (`I32 [T, K]`).
    pub topk_ids: Tensor<B>,
    /// Teacher log-probabilities (or softmax probabilities) at temperature `T` (`F32 [T, K]`).
    pub topk_logprobs: Tensor<B>,
    /// Distillation temperature `T` used to compute `topk_logprobs`.
    pub temperature: f32,
    /// Optional metadata diagnostics (e.g., cache hit ratio or teacher forward time).
    pub metrics: BTreeMap<String, f64>,
}

/// Abstraction supplying sparse Top-K teacher distributions for online co-located/offloaded
/// distillation or offline precomputed teacher caches (`clade:DES-545` §4.1).
pub trait TeacherProvider<B: PrimBackend>: Send + Sync + fmt::Debug {
    /// Computes or fetches `[T, top_k]` teacher log-probabilities for the packed token sequence.
    ///
    /// # Errors
    /// Propagates device execution, cache I/O, or shape errors.
    fn topk_logprobs(
        &mut self,
        input_ids: &[u32],
        cu_seqlens: &[u32],
        top_k: usize,
        temperature: f32,
        vocab_map: Option<&VocabIndexMap>,
    ) -> Result<TeacherTopKBatch<B>>;
}
