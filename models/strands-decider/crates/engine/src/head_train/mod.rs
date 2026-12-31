//! Pure-Rust frozen-backbone residual head trainer & calibrated inference (`clade:DES-466`, Phase
//! 0).
//!
//! Trains lightweight per-question heads directly on cached frozen-backbone features `(h, z)`
//! extracted by [`crate::StrandsDeciderModel::extract_features`]:
//! - **`TempOnly`**: scalar temperature calibration `T` on base logits (1 parameter).
//! - **`LinearResidual`**: `logits = alpha * b + W @ LN(h) + bias` (`alpha_0 = 1, W_0 = 0`, exact
//!   zero-shot start, low variance for small datasets).
//! - **`MlpResidual(H)`**: `logits = alpha * b + W2 @ Dropout(GELU_erf(W1 @ LN(h) + b1)) + b2`,
//!   supporting both `residual` (`alpha_0 = 1, W2_0 = 0`) and `cold` (`alpha = 0` frozen) starts.
//!
//! Epoch 0 (exact zero-shot) always competes on the selection fold so fitted heads are
//! monotonically non-degrading on selection loss.

mod fit;
mod io;
mod optim;
#[cfg(test)]
mod tests;

pub use fit::{evaluate_zero_shot, fit_head};
pub use optim::compute_metrics;
use serde::{Deserialize, Serialize};

use crate::request::QuestionKind;

const LAYER_NORM_EPS: f32 = 1e-5;
const EMD_WEIGHT: f32 = 0.5;
const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
const MAX_HEAD_ABS: f32 = 1e4;
const MAX_JSON_BYTES: usize = 16 * 1024 * 1024;
const MAX_WEIGHT_BYTES: usize = 64 * 1024 * 1024;

/// Frozen-backbone features extracted for a single question at its answer readout token.
#[derive(Debug, Clone)]
pub struct QuestionFeatures {
    /// Question name from the request.
    pub name: String,
    /// Question type (`noul` / `choice` / `score`).
    pub kind: QuestionKind,
    /// Option labels in rendered order (`["false", "true"]` for `noul`).
    pub options: Vec<String>,
    /// Post-final-norm hidden state `h` at the answer readout position (`f32`, length `D`).
    pub hidden: Vec<f32>,
    /// Softcapped base logits `tanh(z_raw / c) * c` (`f32`, length `K`), prior to temperature
    /// division.
    pub capped_logits: Vec<f32>,
    /// Base model's configured readout temperature (`decision_config.json:temperature`).
    pub base_temperature: f32,
}

/// Supervised target label for one question example.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeadTarget {
    /// Discrete class or ordinal level index `0..K` (`choice` or `score`).
    Class(usize),
    /// Binary probability target in `[0.0, 1.0]` (`noul`, where `1.0` = `true`).
    Noul(f32),
}

/// One cached training or evaluation example `(h, capped_logits, target)`.
#[derive(Debug, Clone)]
pub struct HeadExample {
    /// Frozen backbone hidden state `h` (`[D]`).
    pub hidden: Vec<f32>,
    /// Frozen backbone softcapped logits (`[K]`).
    pub capped_logits: Vec<f32>,
    /// Ground-truth label.
    pub target: HeadTarget,
}

/// Initialization strategy for residual heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum HeadInit {
    /// Starts identically at zero-shot (`alpha = 1`, output projection weights/bias = `0`).
    Residual,
    /// Ignores base logits (`alpha = 0` frozen) and trains from random MLP weights.
    Cold,
}

/// Candidate head architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum HeadArch {
    /// Pure temperature calibration on base logits (1 scalar parameter).
    TempOnly,
    /// Low-variance linear residual adapter: `alpha * b + W @ LN(h) + bias`.
    LinearResidual,
    /// Two-layer residual MLP: `alpha * b + W2 @ Dropout(GELU_erf(W1 @ LN(h) + b1)) + b2`.
    MlpResidual {
        /// Hidden width `H` (e.g. `64` or `256`).
        hidden_dim: usize,
        /// Training dropout probability in `[0.0, 0.9)`.
        dropout: f32,
        /// Residual (zero-shot identity) or cold initialization.
        init: HeadInit,
    },
}

/// Training hyperparameters and candidate search grid for [`fit_head`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HeadTrainConfig {
    /// Question type (`noul`, `choice`, or `score`).
    pub kind: QuestionKind,
    /// Option names in trained order (`["false", "true"]` for `noul`).
    pub options: Vec<String>,
    /// Base model readout temperature (`decision_config.json:temperature`).
    pub base_temperature: f32,
    /// Candidate architectures competed on the selection fold.
    pub candidates: Vec<HeadArch>,
    /// Learning-rate grid for AdamW.
    pub lrs: Vec<f32>,
    /// Decoupled weight decay applied to matrix weights (`W`, `W1`, `W2`).
    pub weight_decay: f32,
    /// Minibatch size.
    pub batch_size: usize,
    /// Maximum training epochs per `(arch, lr)` trial.
    pub max_epochs: usize,
    /// Early-stopping patience on selection-fold loss.
    pub patience: usize,
    /// Global L2 gradient clipping threshold.
    pub grad_clip_norm: f32,
    /// Whether to fit a post-hoc temperature scalar on the selection fold.
    pub fit_temperature: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl HeadTrainConfig {
    /// Builds a default configuration covering `TempOnly`, `LinearResidual`, and `MlpResidual`
    /// (`H=64` and `H=256`).
    #[must_use]
    pub fn default_for(kind: QuestionKind, options: Vec<String>, base_temperature: f32) -> Self {
        Self {
            kind,
            options,
            base_temperature,
            candidates: vec![
                HeadArch::TempOnly,
                HeadArch::LinearResidual,
                HeadArch::MlpResidual {
                    hidden_dim: 64,
                    dropout: 0.20,
                    init: HeadInit::Residual,
                },
                HeadArch::MlpResidual {
                    hidden_dim: 256,
                    dropout: 0.15,
                    init: HeadInit::Residual,
                },
                HeadArch::MlpResidual {
                    hidden_dim: 256,
                    dropout: 0.15,
                    init: HeadInit::Cold,
                },
            ],
            lrs: vec![3e-4, 1e-3],
            weight_decay: 1e-2,
            batch_size: 32,
            max_epochs: 80,
            patience: 12,
            grad_clip_norm: 1.0,
            fit_temperature: true,
            seed: 42,
        }
    }
}

/// Standard evaluation metrics for a single question.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalMetrics {
    /// Number of evaluated examples.
    pub count: usize,
    /// Top-1 accuracy (threshold 0.5 for `noul`).
    pub accuracy: f64,
    /// Macro-averaged F1 across classes present in ground truth.
    pub macro_f1: f64,
    /// Mean negative log-likelihood (cross-entropy in nats).
    pub nll: f64,
    /// Mean multi-class Brier score (`sum_k (p_k - y_k)^2`).
    pub brier: f64,
    /// 10-bin Expected Calibration Error (ECE).
    pub ece: f64,
}

/// Summary report returned alongside a fitted [`TrainedHead`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeadFitReport {
    /// Winning architecture selected on the selection fold.
    pub best_arch: HeadArch,
    /// Winning learning rate (`None` for `TempOnly` or step-0 zero-shot).
    pub best_lr: Option<f32>,
    /// Epoch at which the winning checkpoint occurred (`0` = zero-shot).
    pub best_epoch: usize,
    /// Zero-shot loss on the selection fold (before temperature calibration).
    pub zero_shot_select_loss: Option<f64>,
    /// Winning pre-calibration loss on the selection fold.
    pub best_select_loss: Option<f64>,
    /// Post-hoc temperature scalar fitted on the selection fold (`1.0` if skipped).
    pub fitted_temperature: f32,
    /// Wall-clock fitting duration in milliseconds.
    pub elapsed_ms: f64,
    /// Total `(arch, lr)` trials evaluated.
    pub trials_evaluated: usize,
}

/// Serializable weights of one trained per-question head.
#[derive(Debug, Clone)]
pub enum HeadWeights {
    /// Identity on base logits (scaled only by `TrainedHead::temperature`).
    TempOnly,
    /// Linear residual adapter on `LayerNorm(h)`.
    Linear {
        /// Residual gate on base logits (`[1]`).
        alpha: f32,
        /// LayerNorm scale (`[D]`).
        norm_weight: Vec<f32>,
        /// LayerNorm bias (`[D]`).
        norm_bias: Vec<f32>,
        /// Projection matrix (`[out_dim, D]`, row-major).
        weight: Vec<f32>,
        /// Projection bias (`[out_dim]`).
        bias: Vec<f32>,
    },
    /// Two-layer residual MLP on `LayerNorm(h)`.
    Mlp {
        /// Residual gate on base logits (`[1]`).
        alpha: f32,
        /// Whether `alpha` was trainable (`Residual`) or fixed at `0` (`Cold`).
        train_alpha: bool,
        /// Hidden width `H`.
        hidden_dim: usize,
        /// LayerNorm scale (`[D]`).
        norm_weight: Vec<f32>,
        /// LayerNorm bias (`[D]`).
        norm_bias: Vec<f32>,
        /// First linear layer weights (`[H, D]`, row-major).
        fc1_weight: Vec<f32>,
        /// First linear layer bias (`[H]`).
        fc1_bias: Vec<f32>,
        /// Second linear layer weights (`[out_dim, H]`, row-major).
        fc2_weight: Vec<f32>,
        /// Second linear layer bias (`[out_dim]`).
        fc2_bias: Vec<f32>,
    },
}

/// A trained, calibrated per-question residual head ready for inference or serialization.
#[derive(Debug, Clone)]
pub struct TrainedHead {
    /// Question name this head serves.
    pub name: String,
    /// Question type (`noul`, `choice`, or `score`).
    pub kind: QuestionKind,
    /// Trained option order (`["false", "true"]` for `noul`).
    pub options: Vec<String>,
    /// Backbone hidden dimension `D`.
    pub hidden_size: usize,
    /// Backbone base readout temperature used during feature extraction.
    pub base_temperature: f32,
    /// Post-hoc calibration temperature `T` applied to head logits.
    pub temperature: f32,
    /// Selected architecture metadata.
    pub arch: HeadArch,
    /// Optional prompt template fingerprint (`blake3` hex) verified on load.
    pub prompt_sha256: Option<String>,
    /// Trained F32 weights.
    pub weights: HeadWeights,
}
