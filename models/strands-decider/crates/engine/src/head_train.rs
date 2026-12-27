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

use std::{
    collections::BTreeMap,
    f64::consts::{FRAC_2_SQRT_PI, PI, SQRT_2},
    path::Path,
    time::Instant,
};

use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};

use crate::{
    error::{Result, StrandsDeciderError},
    request::QuestionKind,
};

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

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct HeadBundleManifest {
    schema: String,
    name: String,
    kind: QuestionKind,
    options: Vec<String>,
    hidden_size: usize,
    base_temperature: f32,
    temperature: f32,
    arch: HeadArch,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompt_sha256: Option<String>,
    weights_file: String,
    weights_blake3: String,
}

impl TrainedHead {
    /// Output logit width (`1` for `noul`, `options.len()` for `choice`/`score`).
    #[must_use]
    pub fn out_dim(&self) -> usize {
        out_dim_for(self.kind, self.options.len())
    }

    /// Computes unscaled head logits (`[out_dim]`) from frozen `(hidden, capped_logits)`.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError::InvalidRequest`] on dimension mismatch.
    pub fn predict_logits(&self, hidden: &[f32], capped_logits: &[f32]) -> Result<Vec<f64>> {
        if hidden.len() != self.hidden_size {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "hidden length {} does not match head hidden_size {}",
                hidden.len(),
                self.hidden_size
            )));
        }
        let base = base_logits_vec(
            self.kind,
            self.options.len(),
            capped_logits,
            self.base_temperature,
        )?;
        let logits_f32 = forward_eval(&self.weights, hidden, &base);
        Ok(logits_f32.into_iter().map(f64::from).collect())
    }

    /// Computes calibrated option probabilities (`[options.len()]`, summing to 1.0) matching
    /// [`crate::readout::format_answer`] conventions (`[p_false, p_true]` for `noul`).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError::InvalidRequest`] on dimension mismatch.
    pub fn predict_probs(&self, hidden: &[f32], capped_logits: &[f32]) -> Result<Vec<f64>> {
        let logits = self.predict_logits(hidden, capped_logits)?;
        Ok(logits_to_probs(
            self.kind,
            &logits,
            f64::from(self.temperature),
        ))
    }

    /// Evaluates this head over a slice of labeled examples.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError::InvalidRequest`] if examples are empty or mismatched.
    pub fn evaluate(&self, examples: &[HeadExample]) -> Result<EvalMetrics> {
        if examples.is_empty() {
            return Err(StrandsDeciderError::InvalidRequest(
                "cannot evaluate on empty dataset".to_owned(),
            ));
        }
        let mut probs_list = Vec::with_capacity(examples.len());
        let mut targets = Vec::with_capacity(examples.len());
        for ex in examples {
            probs_list.push(self.predict_probs(&ex.hidden, &ex.capped_logits)?);
            targets.push(ex.target);
        }
        Ok(compute_metrics(
            self.kind,
            self.options.len(),
            &probs_list,
            &targets,
        ))
    }

    /// Persists the head as a safe, BLAKE3-verified bundle (`manifest.json` + `head.safetensors`).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if weights are non-finite or file I/O fails.
    #[allow(clippy::disallowed_methods)]
    pub fn save_bundle(&self, dir: &Path) -> Result<()> {
        validate_weights_finite(&self.weights)?;
        std::fs::create_dir_all(dir)?;

        let weights_file = "head.safetensors";
        let weights_path = dir.join(weights_file);

        let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        match &self.weights {
            HeadWeights::TempOnly => {
                raw_tensors.push((
                    "alpha".to_owned(),
                    vec![1],
                    f32_slice_to_le_bytes(&[1.0_f32]),
                ));
            }
            HeadWeights::Linear {
                alpha,
                norm_weight,
                norm_bias,
                weight,
                bias,
            } => {
                let d = self.hidden_size;
                let k = self.out_dim();
                raw_tensors.push((
                    "alpha".to_owned(),
                    vec![1],
                    f32_slice_to_le_bytes(&[*alpha]),
                ));
                raw_tensors.push((
                    "norm.weight".to_owned(),
                    vec![d],
                    f32_slice_to_le_bytes(norm_weight),
                ));
                raw_tensors.push((
                    "norm.bias".to_owned(),
                    vec![d],
                    f32_slice_to_le_bytes(norm_bias),
                ));
                raw_tensors.push((
                    "weight".to_owned(),
                    vec![k, d],
                    f32_slice_to_le_bytes(weight),
                ));
                raw_tensors.push(("bias".to_owned(), vec![k], f32_slice_to_le_bytes(bias)));
            }
            HeadWeights::Mlp {
                alpha,
                hidden_dim,
                norm_weight,
                norm_bias,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
                ..
            } => {
                let d = self.hidden_size;
                let h = *hidden_dim;
                let k = self.out_dim();
                raw_tensors.push((
                    "alpha".to_owned(),
                    vec![1],
                    f32_slice_to_le_bytes(&[*alpha]),
                ));
                raw_tensors.push((
                    "norm.weight".to_owned(),
                    vec![d],
                    f32_slice_to_le_bytes(norm_weight),
                ));
                raw_tensors.push((
                    "norm.bias".to_owned(),
                    vec![d],
                    f32_slice_to_le_bytes(norm_bias),
                ));
                raw_tensors.push((
                    "fc1.weight".to_owned(),
                    vec![h, d],
                    f32_slice_to_le_bytes(fc1_weight),
                ));
                raw_tensors.push((
                    "fc1.bias".to_owned(),
                    vec![h],
                    f32_slice_to_le_bytes(fc1_bias),
                ));
                raw_tensors.push((
                    "fc2.weight".to_owned(),
                    vec![k, h],
                    f32_slice_to_le_bytes(fc2_weight),
                ));
                raw_tensors.push((
                    "fc2.bias".to_owned(),
                    vec![k],
                    f32_slice_to_le_bytes(fc2_bias),
                ));
            }
        }

        let mut view_map: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (name, shape, bytes) in &raw_tensors {
            let view = TensorView::new(Dtype::F32, shape.clone(), bytes).map_err(|e| {
                StrandsDeciderError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            view_map.insert(name.clone(), view);
        }
        let st_bytes =
            safetensors::serialize(&view_map, None).map_err(|e| StrandsDeciderError::Weight {
                name: weights_file.to_owned(),
                reason: e.to_string(),
            })?;
        let digest = blake3::hash(&st_bytes).to_hex().to_string();
        std::fs::write(&weights_path, &st_bytes)?;

        let manifest = HeadBundleManifest {
            schema: "tensa.head/1".to_owned(),
            name: self.name.clone(),
            kind: self.kind,
            options: self.options.clone(),
            hidden_size: self.hidden_size,
            base_temperature: self.base_temperature,
            temperature: self.temperature,
            arch: self.arch,
            prompt_sha256: self.prompt_sha256.clone(),
            weights_file: weights_file.to_owned(),
            weights_blake3: digest,
        };
        let manifest_json = serde_json::to_string_pretty(&manifest)?;
        std::fs::write(dir.join("manifest.json"), manifest_json)?;
        Ok(())
    }

    /// Loads and verifies a persisted head bundle, enforcing BLAKE3 digest, finite bounds, and
    /// optional `expected_prompt_sha256` match.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on tampered checksum, prompt drift, or invalid shapes.
    #[allow(clippy::disallowed_methods)]
    pub fn load_bundle(dir: &Path, expected_prompt_sha256: Option<&str>) -> Result<Self> {
        let allowed_roots = tensa_core::allowed_checkpoint_roots(dir)?;
        let manifest_path = dir.join("manifest.json");
        let canonical_manifest = std::fs::canonicalize(&manifest_path)?;
        if !allowed_roots
            .iter()
            .any(|root| canonical_manifest.starts_with(root))
        {
            return Err(StrandsDeciderError::Config(
                "manifest.json resolves outside allowed checkpoint roots".to_owned(),
            ));
        }
        let manifest_bytes = read_bounded(
            &canonical_manifest,
            MAX_JSON_BYTES,
            "head manifest exceeds 16 MiB safety cap",
        )?;
        let manifest: HeadBundleManifest = serde_json::from_slice(&manifest_bytes)?;
        if manifest.schema != "tensa.head/1" {
            return Err(StrandsDeciderError::Config(format!(
                "unsupported head bundle schema `{}`",
                manifest.schema
            )));
        }
        if let Some(expected) = expected_prompt_sha256
            && manifest.prompt_sha256.as_deref() != Some(expected)
        {
            return Err(StrandsDeciderError::Config(format!(
                "head `{}` prompt fingerprint mismatch (bundle={:?}, expected={expected})",
                manifest.name, manifest.prompt_sha256
            )));
        }
        let is_plain_filename = !manifest.weights_file.is_empty()
            && !manifest.weights_file.contains('\0')
            && !manifest.weights_file.contains('/')
            && !manifest.weights_file.contains('\\')
            && {
                let mut comps = Path::new(&manifest.weights_file).components();
                matches!(
                    (comps.next(), comps.next()),
                    (Some(std::path::Component::Normal(_)), None)
                )
            };
        if !is_plain_filename {
            return Err(StrandsDeciderError::Config(format!(
                "unsafe weights_file path `{}`",
                manifest.weights_file
            )));
        }
        let weights_path = dir.join(&manifest.weights_file);
        let canonical_weights = std::fs::canonicalize(&weights_path)?;
        if !allowed_roots
            .iter()
            .any(|root| canonical_weights.starts_with(root))
        {
            return Err(StrandsDeciderError::Config(format!(
                "weights_file `{}` resolves outside allowed checkpoint roots",
                manifest.weights_file
            )));
        }
        let weights_bytes = read_bounded(
            &canonical_weights,
            MAX_WEIGHT_BYTES,
            "head weights exceed 64 MiB safety cap",
        )?;
        let actual_digest = blake3::hash(&weights_bytes).to_hex().to_string();
        if actual_digest != manifest.weights_blake3 {
            return Err(StrandsDeciderError::Weight {
                name: manifest.weights_file,
                reason: format!(
                    "blake3 mismatch (expected {}, got {actual_digest})",
                    manifest.weights_blake3
                ),
            });
        }

        let st =
            SafeTensors::deserialize(&weights_bytes).map_err(|e| StrandsDeciderError::Weight {
                name: manifest.weights_file.clone(),
                reason: e.to_string(),
            })?;
        let d = manifest.hidden_size;
        let k = out_dim_for(manifest.kind, manifest.options.len());
        let weights = match manifest.arch {
            HeadArch::TempOnly => HeadWeights::TempOnly,
            HeadArch::LinearResidual => {
                let alpha = read_f32_tensor(&st, "alpha", &[1])?[0];
                let norm_weight = read_f32_tensor(&st, "norm.weight", &[d])?;
                let norm_bias = read_f32_tensor(&st, "norm.bias", &[d])?;
                let weight = read_f32_tensor(&st, "weight", &[k, d])?;
                let bias = read_f32_tensor(&st, "bias", &[k])?;
                HeadWeights::Linear {
                    alpha,
                    norm_weight,
                    norm_bias,
                    weight,
                    bias,
                }
            }
            HeadArch::MlpResidual {
                hidden_dim, init, ..
            } => {
                let alpha = read_f32_tensor(&st, "alpha", &[1])?[0];
                let norm_weight = read_f32_tensor(&st, "norm.weight", &[d])?;
                let norm_bias = read_f32_tensor(&st, "norm.bias", &[d])?;
                let fc1_weight = read_f32_tensor(&st, "fc1.weight", &[hidden_dim, d])?;
                let fc1_bias = read_f32_tensor(&st, "fc1.bias", &[hidden_dim])?;
                let fc2_weight = read_f32_tensor(&st, "fc2.weight", &[k, hidden_dim])?;
                let fc2_bias = read_f32_tensor(&st, "fc2.bias", &[k])?;
                HeadWeights::Mlp {
                    alpha,
                    train_alpha: init == HeadInit::Residual,
                    hidden_dim,
                    norm_weight,
                    norm_bias,
                    fc1_weight,
                    fc1_bias,
                    fc2_weight,
                    fc2_bias,
                }
            }
        };
        validate_weights_finite(&weights)?;
        if !manifest.temperature.is_finite() || manifest.temperature <= 0.0 {
            return Err(StrandsDeciderError::Config(format!(
                "invalid head temperature {}",
                manifest.temperature
            )));
        }

        Ok(Self {
            name: manifest.name,
            kind: manifest.kind,
            options: manifest.options,
            hidden_size: manifest.hidden_size,
            base_temperature: manifest.base_temperature,
            temperature: manifest.temperature,
            arch: manifest.arch,
            prompt_sha256: manifest.prompt_sha256,
            weights,
        })
    }
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn read_bounded(path: &Path, max_bytes: usize, limit_err: &str) -> Result<Vec<u8>> {
    use std::io::Read as _;

    let file = std::fs::File::open(path)?;
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(StrandsDeciderError::Config(limit_err.to_owned()));
    }
    Ok(bytes)
}

/// Evaluates raw zero-shot probabilities directly from cached [`HeadExample`]s.
///
/// # Errors
///
/// Returns [`StrandsDeciderError::InvalidRequest`] if examples are empty or mismatched.
pub fn evaluate_zero_shot(
    kind: QuestionKind,
    num_options: usize,
    base_temperature: f32,
    examples: &[HeadExample],
) -> Result<EvalMetrics> {
    if examples.is_empty() {
        return Err(StrandsDeciderError::InvalidRequest(
            "cannot evaluate zero-shot on empty dataset".to_owned(),
        ));
    }
    let mut probs_list = Vec::with_capacity(examples.len());
    let mut targets = Vec::with_capacity(examples.len());
    for ex in examples {
        let base = base_logits_vec(kind, num_options, &ex.capped_logits, base_temperature)?;
        let base_f64: Vec<f64> = base.into_iter().map(f64::from).collect();
        probs_list.push(logits_to_probs(kind, &base_f64, 1.0));
        targets.push(ex.target);
    }
    Ok(compute_metrics(kind, num_options, &probs_list, &targets))
}

/// Trains a per-question head on `train` using `select` for architecture/LR/early-stopping and
/// post-hoc temperature calibration.
///
/// Epoch 0 (exact zero-shot) always enters the selection-fold competition so the returned head
/// never regresses selection loss below zero-shot.
///
/// # Errors
///
/// Returns [`StrandsDeciderError::InvalidRequest`] on empty inputs, invalid dimensions, or invalid
/// hyperparameters.
pub fn fit_head(
    question_name: impl Into<String>,
    train: &[HeadExample],
    select: Option<&[HeadExample]>,
    config: &HeadTrainConfig,
) -> Result<(TrainedHead, HeadFitReport)> {
    let t0 = Instant::now();
    if train.is_empty() {
        return Err(StrandsDeciderError::InvalidRequest(
            "train split must be non-empty".to_owned(),
        ));
    }
    if config.options.len() < 2 {
        return Err(StrandsDeciderError::InvalidRequest(
            "question must have at least 2 options".to_owned(),
        ));
    }
    if !config.base_temperature.is_finite() || config.base_temperature <= 0.0 {
        return Err(StrandsDeciderError::InvalidRequest(
            "base_temperature must be finite and positive".to_owned(),
        ));
    }
    let hidden_size = train[0].hidden.len();
    if hidden_size == 0 {
        return Err(StrandsDeciderError::InvalidRequest(
            "hidden vector cannot be empty".to_owned(),
        ));
    }
    let num_options = config.options.len();
    let out_dim = out_dim_for(config.kind, num_options);

    let train_prep = prepare_examples(
        train,
        hidden_size,
        config.kind,
        num_options,
        config.base_temperature,
    )?;
    let sel_prep = match select {
        Some(s) if !s.is_empty() => Some(prepare_examples(
            s,
            hidden_size,
            config.kind,
            num_options,
            config.base_temperature,
        )?),
        _ => None,
    };

    // Evaluate fair calibrated selection baseline: TempOnly with MAP temperature scaling.
    let (temp_only_t, temp_only_losses) = match sel_prep.as_deref() {
        Some(sel) => {
            let t = if config.fit_temperature {
                fit_temperature_on_examples(&HeadWeights::TempOnly, config.kind, sel)
            } else {
                1.0
            };
            (
                t,
                eval_losses_per_example(&HeadWeights::TempOnly, config.kind, sel, t),
            )
        }
        None => (1.0, Vec::new()),
    };
    let temp_only_mean_loss = if temp_only_losses.is_empty() {
        None
    } else {
        Some(temp_only_losses.iter().sum::<f64>() / (temp_only_losses.len() as f64))
    };
    let zero_shot_select_loss = sel_prep
        .as_ref()
        .map(|s| eval_loss(&HeadWeights::TempOnly, config.kind, s));

    let candidates: &[HeadArch] = if config.candidates.is_empty() {
        &[HeadArch::TempOnly]
    } else {
        &config.candidates
    };
    let has_temp_only_candidate = candidates.contains(&HeadArch::TempOnly);

    // Seed best candidate with TempOnly when included (or when comparing against zero-shot).
    let mut best_weights = HeadWeights::TempOnly;
    let mut best_arch = HeadArch::TempOnly;
    let mut best_lr: Option<f32> = None;
    let mut best_epoch = 0_usize;
    let mut best_temperature = temp_only_t;
    let mut best_loss = if has_temp_only_candidate {
        temp_only_mean_loss.unwrap_or(f64::INFINITY)
    } else {
        f64::INFINITY
    };
    let mut trials_evaluated = 0_usize;

    for (cand_idx, &arch) in candidates.iter().enumerate() {
        match arch {
            HeadArch::TempOnly => {
                trials_evaluated += 1;
            }
            HeadArch::LinearResidual | HeadArch::MlpResidual { .. } => {
                let lrs: &[f32] = if config.lrs.is_empty() {
                    &[1e-3]
                } else {
                    &config.lrs
                };
                for (lr_idx, &lr) in lrs.iter().enumerate() {
                    trials_evaluated += 1;
                    let trial_seed = config
                        .seed
                        .wrapping_add((cand_idx as u64).wrapping_mul(1009))
                        .wrapping_add((lr_idx as u64).wrapping_mul(101));
                    let (w, epoch, raw_loss) = train_single_trial(
                        arch,
                        hidden_size,
                        out_dim,
                        config.kind,
                        &train_prep,
                        sel_prep.as_deref(),
                        lr,
                        config,
                        trial_seed,
                    )?;
                    if let Some(sel) = sel_prep.as_deref() {
                        let cand_t = if config.fit_temperature {
                            fit_temperature_on_examples(&w, config.kind, sel)
                        } else {
                            1.0
                        };
                        let cand_losses = eval_losses_per_example(&w, config.kind, sel, cand_t);
                        let cand_mean =
                            cand_losses.iter().sum::<f64>() / (cand_losses.len().max(1) as f64);

                        // First-principles 1-SE paired-difference guard: when TempOnly is in the
                        // candidate pool, a high-dimensional head must beat calibrated TempOnly by
                        // more than 1 standard error (and >= 0.01 nats) to prevent selection-fold
                        // overfitting on small folds.
                        let passes_guard = if has_temp_only_candidate {
                            paired_beats_by_one_se(&temp_only_losses, &cand_losses, 0.01)
                        } else {
                            true
                        };
                        if passes_guard && cand_mean < best_loss {
                            best_loss = cand_mean;
                            best_weights = w;
                            best_arch = arch;
                            best_lr = Some(lr);
                            best_epoch = epoch;
                            best_temperature = cand_t;
                        }
                    } else if trials_evaluated == 1 || raw_loss < best_loss {
                        best_loss = raw_loss;
                        best_weights = w;
                        best_arch = arch;
                        best_lr = Some(lr);
                        best_epoch = epoch;
                        best_temperature = 1.0;
                    }
                }
            }
        }
    }

    let fitted_temperature = best_temperature;

    let head = TrainedHead {
        name: question_name.into(),
        kind: config.kind,
        options: config.options.clone(),
        hidden_size,
        base_temperature: config.base_temperature,
        temperature: fitted_temperature,
        arch: best_arch,
        prompt_sha256: None,
        weights: best_weights,
    };
    let report = HeadFitReport {
        best_arch,
        best_lr,
        best_epoch,
        zero_shot_select_loss,
        best_select_loss: sel_prep.is_some().then_some(best_loss),
        fitted_temperature,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        trials_evaluated,
    };
    Ok((head, report))
}

// ---------------------------------------------------------------------------
// Internal math, autograd-free forward/backward, AdamW, and calibration
// ---------------------------------------------------------------------------

struct PreparedExample<'a> {
    hidden: &'a [f32],
    base: Vec<f32>,
    target: HeadTarget,
}

fn out_dim_for(kind: QuestionKind, num_options: usize) -> usize {
    match kind {
        QuestionKind::Noul => 1,
        QuestionKind::Choice | QuestionKind::Score => num_options,
    }
}

fn base_logits_vec(
    kind: QuestionKind,
    num_options: usize,
    capped_logits: &[f32],
    base_temperature: f32,
) -> Result<Vec<f32>> {
    if capped_logits.len() < num_options {
        return Err(StrandsDeciderError::InvalidRequest(format!(
            "capped_logits length {} < num_options {num_options}",
            capped_logits.len()
        )));
    }
    let inv_t = 1.0_f32 / base_temperature;
    match kind {
        QuestionKind::Noul => {
            if num_options != 2 {
                return Err(StrandsDeciderError::InvalidRequest(format!(
                    "noul question requires 2 options [false, true], got {num_options}"
                )));
            }
            // `strands-decider` orders noul options as `["false", "true"]` (`readout.rs:124`).
            Ok(vec![(capped_logits[1] - capped_logits[0]) * inv_t])
        }
        QuestionKind::Choice | QuestionKind::Score => Ok(capped_logits[..num_options]
            .iter()
            .map(|&z| z * inv_t)
            .collect()),
    }
}

fn prepare_examples<'a>(
    examples: &'a [HeadExample],
    hidden_size: usize,
    kind: QuestionKind,
    num_options: usize,
    base_temperature: f32,
) -> Result<Vec<PreparedExample<'a>>> {
    let mut out = Vec::with_capacity(examples.len());
    for (idx, ex) in examples.iter().enumerate() {
        if ex.hidden.len() != hidden_size {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "example {idx}: hidden length {} != {hidden_size}",
                ex.hidden.len()
            )));
        }
        match (kind, ex.target) {
            (QuestionKind::Noul, HeadTarget::Noul(y)) if (0.0..=1.0).contains(&y) => {}
            (QuestionKind::Choice | QuestionKind::Score, HeadTarget::Class(c))
                if c < num_options => {}
            _ => {
                return Err(StrandsDeciderError::InvalidRequest(format!(
                    "example {idx}: target {:?} incompatible with kind {:?} \
                     (num_options={num_options})",
                    ex.target, kind
                )));
            }
        }
        let base = base_logits_vec(kind, num_options, &ex.capped_logits, base_temperature)?;
        out.push(PreparedExample {
            hidden: &ex.hidden,
            base,
            target: ex.target,
        });
    }
    Ok(out)
}

/// Deterministic SplitMix64 PRNG for reproducible weight init, shuffling, and dropout.
#[derive(Debug, Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1) using top 24 bits.
        ((self.next_u64() >> 40) as f32) * (1.0_f32 / ((1u32 << 24) as f32))
    }

    fn uniform_range(&mut self, bound: f32) -> f32 {
        (self.next_f32() * 2.0_f32 - 1.0_f32) * bound
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Pure-Rust `erf(x)` accurate to `< 1.5e-7` (Abramowitz & Stegun 7.1.26).
#[inline]
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
fn gelu_erf_and_grad(x: f32) -> (f32, f32) {
    let xf = f64::from(x);
    let cdf = 0.5 * (1.0 + erf_f64(xf / SQRT_2));
    let pdf = (FRAC_2_SQRT_PI / (2.0 * SQRT_2)) * (-0.5 * xf * xf).exp();
    let y = xf * cdf;
    let dy = cdf + xf * pdf;
    let _ = PI;
    (y as f32, dy as f32)
}

#[inline]
fn layer_norm_forward(h: &[f32], gamma: &[f32], beta: &[f32], x_hat: &mut [f32], y: &mut [f32]) {
    let d = h.len() as f64;
    let mut sum = 0.0_f64;
    for &v in h {
        sum += f64::from(v);
    }
    let mean = sum / d;
    let mut var_sum = 0.0_f64;
    for &v in h {
        let diff = f64::from(v) - mean;
        var_sum += diff * diff;
    }
    let inv_std = (var_sum / d + f64::from(LAYER_NORM_EPS)).sqrt().recip();
    for i in 0..h.len() {
        let xh = ((f64::from(h[i]) - mean) * inv_std) as f32;
        x_hat[i] = xh;
        y[i] = xh * gamma[i] + beta[i];
    }
}

fn init_weights(arch: HeadArch, d: usize, out_dim: usize, rng: &mut Rng) -> HeadWeights {
    match arch {
        HeadArch::TempOnly => HeadWeights::TempOnly,
        HeadArch::LinearResidual => HeadWeights::Linear {
            alpha: 1.0,
            norm_weight: vec![1.0; d],
            norm_bias: vec![0.0; d],
            weight: vec![0.0; out_dim * d],
            bias: vec![0.0; out_dim],
        },
        HeadArch::MlpResidual {
            hidden_dim, init, ..
        } => {
            let bound1 = (1.0_f32 / (d as f32)).sqrt();
            let fc1_weight: Vec<f32> = (0..hidden_dim * d)
                .map(|_| rng.uniform_range(bound1))
                .collect();
            let fc1_bias: Vec<f32> = (0..hidden_dim).map(|_| rng.uniform_range(bound1)).collect();
            let (alpha, train_alpha, fc2_weight, fc2_bias) = match init {
                HeadInit::Residual => (
                    1.0,
                    true,
                    vec![0.0; out_dim * hidden_dim],
                    vec![0.0; out_dim],
                ),
                HeadInit::Cold => {
                    let bound2 = (1.0_f32 / (hidden_dim as f32)).sqrt();
                    let w2 = (0..out_dim * hidden_dim)
                        .map(|_| rng.uniform_range(bound2))
                        .collect();
                    let b2 = (0..out_dim).map(|_| rng.uniform_range(bound2)).collect();
                    (0.0, false, w2, b2)
                }
            };
            HeadWeights::Mlp {
                alpha,
                train_alpha,
                hidden_dim,
                norm_weight: vec![1.0; d],
                norm_bias: vec![0.0; d],
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
            }
        }
    }
}

fn forward_eval(weights: &HeadWeights, hidden: &[f32], base: &[f32]) -> Vec<f32> {
    match weights {
        HeadWeights::TempOnly => base.to_vec(),
        HeadWeights::Linear {
            alpha,
            norm_weight,
            norm_bias,
            weight,
            bias,
        } => {
            let d = hidden.len();
            let out_dim = bias.len();
            let mut x_hat = vec![0.0_f32; d];
            let mut x_ln = vec![0.0_f32; d];
            layer_norm_forward(hidden, norm_weight, norm_bias, &mut x_hat, &mut x_ln);
            let mut logits = Vec::with_capacity(out_dim);
            for o in 0..out_dim {
                let row = &weight[o * d..(o + 1) * d];
                let mut acc = f64::from(*alpha) * f64::from(base[o]) + f64::from(bias[o]);
                for i in 0..d {
                    acc += f64::from(row[i]) * f64::from(x_ln[i]);
                }
                logits.push(acc as f32);
            }
            logits
        }
        HeadWeights::Mlp {
            alpha,
            hidden_dim,
            norm_weight,
            norm_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            ..
        } => {
            let d = hidden.len();
            let h_dim = *hidden_dim;
            let out_dim = fc2_bias.len();
            let mut x_hat = vec![0.0_f32; d];
            let mut x_ln = vec![0.0_f32; d];
            layer_norm_forward(hidden, norm_weight, norm_bias, &mut x_hat, &mut x_ln);
            let mut act = vec![0.0_f32; h_dim];
            for j in 0..h_dim {
                let row = &fc1_weight[j * d..(j + 1) * d];
                let mut acc = f64::from(fc1_bias[j]);
                for i in 0..d {
                    acc += f64::from(row[i]) * f64::from(x_ln[i]);
                }
                act[j] = gelu_erf_and_grad(acc as f32).0;
            }
            let mut logits = Vec::with_capacity(out_dim);
            for o in 0..out_dim {
                let row = &fc2_weight[o * h_dim..(o + 1) * h_dim];
                let mut acc = f64::from(*alpha) * f64::from(base[o]) + f64::from(fc2_bias[o]);
                for j in 0..h_dim {
                    acc += f64::from(row[j]) * f64::from(act[j]);
                }
                logits.push(acc as f32);
            }
            logits
        }
    }
}

/// Computes per-example loss and exact gradient `d_loss / d_logits`.
fn loss_and_grad_single(
    kind: QuestionKind,
    logits: &[f32],
    target: HeadTarget,
    d_logits: &mut [f32],
) -> f64 {
    match (kind, target) {
        (QuestionKind::Noul, HeadTarget::Noul(y)) => {
            let z = f64::from(logits[0]);
            let yf = f64::from(y);
            // Numerically stable BCE with logits: max(z, 0) - z * y + ln(1 + exp(-|z|))
            let loss = z.max(0.0) - z * yf + (-z.abs()).exp().ln_1p();
            let p = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            };
            d_logits[0] = (p - yf) as f32;
            loss
        }
        (QuestionKind::Choice, HeadTarget::Class(y)) => {
            let k = logits.len();
            let max_z = logits
                .iter()
                .copied()
                .map(f64::from)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum_exp = 0.0_f64;
            let mut probs = vec![0.0_f64; k];
            for (i, &z) in logits.iter().enumerate() {
                let e = (f64::from(z) - max_z).exp();
                probs[i] = e;
                sum_exp += e;
            }
            for p in &mut probs {
                *p /= sum_exp;
            }
            let loss = -(f64::from(logits[y]) - max_z - sum_exp.ln());
            for i in 0..k {
                let indicator = if i == y { 1.0 } else { 0.0 };
                d_logits[i] = (probs[i] - indicator) as f32;
            }
            loss
        }
        (QuestionKind::Score, HeadTarget::Class(y)) => {
            let k = logits.len();
            let max_z = logits
                .iter()
                .copied()
                .map(f64::from)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum_exp = 0.0_f64;
            let mut probs = vec![0.0_f64; k];
            for (i, &z) in logits.iter().enumerate() {
                let e = (f64::from(z) - max_z).exp();
                probs[i] = e;
                sum_exp += e;
            }
            for p in &mut probs {
                *p /= sum_exp;
            }
            let ce = -(f64::from(logits[y]) - max_z - sum_exp.ln());

            // Squared Earth Mover's Distance between CDFs:
            // L_emd = EMD_WEIGHT * mean_j (F_j - T_j)^2, where F_j = sum_{i<=j} p_i, T_j = 1[j >=
            // y].
            let mut cdf = 0.0_f64;
            let mut g_cdf = vec![0.0_f64; k];
            let mut emd_sq_sum = 0.0_f64;
            for j in 0..k {
                cdf += probs[j];
                let truth = if j >= y { 1.0 } else { 0.0 };
                let diff = cdf - truth;
                emd_sq_sum += diff * diff;
                // d(EMD_WEIGHT * mean((F_j - T_j)^2)) / dF_j = (2 * EMD_WEIGHT / k) * (F_j - T_j)
                g_cdf[j] = (2.0 * f64::from(EMD_WEIGHT) / (k as f64)) * diff;
            }
            let emd_loss = f64::from(EMD_WEIGHT) * (emd_sq_sum / (k as f64));

            // Suffix sum S_i = sum_{j=i}^{k-1} g_cdf[j] = dL_emd / dp_i.
            let mut suffix = vec![0.0_f64; k];
            let mut acc = 0.0_f64;
            for i in (0..k).rev() {
                acc += g_cdf[i];
                suffix[i] = acc;
            }
            let dot_p_s: f64 = probs.iter().zip(&suffix).map(|(&p, &s)| p * s).sum();
            for i in 0..k {
                let indicator = if i == y { 1.0 } else { 0.0 };
                let d_ce = probs[i] - indicator;
                let d_emd = probs[i] * (suffix[i] - dot_p_s);
                d_logits[i] = (d_ce + d_emd) as f32;
            }
            ce + emd_loss
        }
        _ => 0.0,
    }
}

fn eval_loss(weights: &HeadWeights, kind: QuestionKind, data: &[PreparedExample<'_>]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut total = 0.0_f64;
    let mut d_dummy = Vec::new();
    for ex in data {
        let logits = forward_eval(weights, ex.hidden, &ex.base);
        d_dummy.resize(logits.len(), 0.0);
        total += loss_and_grad_single(kind, &logits, ex.target, &mut d_dummy);
    }
    total / (data.len() as f64)
}

fn eval_losses_per_example(
    weights: &HeadWeights,
    kind: QuestionKind,
    data: &[PreparedExample<'_>],
    temperature: f32,
) -> Vec<f64> {
    let inv_t = 1.0_f32 / temperature;
    let mut out = Vec::with_capacity(data.len());
    let mut d_dummy = Vec::new();
    for ex in data {
        let mut logits = forward_eval(weights, ex.hidden, &ex.base);
        for z in &mut logits {
            *z *= inv_t;
        }
        d_dummy.resize(logits.len(), 0.0);
        out.push(loss_and_grad_single(kind, &logits, ex.target, &mut d_dummy));
    }
    out
}

/// Returns `true` iff `candidate` beats `baseline` on paired per-example losses by more than
/// 1 standard error AND at least `min_delta` nats.
fn paired_beats_by_one_se(baseline: &[f64], candidate: &[f64], min_delta: f64) -> bool {
    let n = baseline.len().min(candidate.len());
    if n == 0 {
        return false;
    }
    let diffs: Vec<f64> = baseline
        .iter()
        .zip(candidate)
        .map(|(&b, &c)| b - c)
        .collect();
    let mean = diffs.iter().sum::<f64>() / (n as f64);
    if mean <= min_delta {
        return false;
    }
    if n < 2 {
        return true;
    }
    let var = diffs.iter().map(|&d| (d - mean) * (d - mean)).sum::<f64>() / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    mean > se
}

struct GradAccum {
    d_alpha: f32,
    d_norm_weight: Vec<f32>,
    d_norm_bias: Vec<f32>,
    d_w1: Vec<f32>,
    d_b1: Vec<f32>,
    d_w2: Vec<f32>,
    d_b2: Vec<f32>,
}

impl GradAccum {
    fn for_weights(weights: &HeadWeights) -> Self {
        match weights {
            HeadWeights::TempOnly => Self {
                d_alpha: 0.0,
                d_norm_weight: Vec::new(),
                d_norm_bias: Vec::new(),
                d_w1: Vec::new(),
                d_b1: Vec::new(),
                d_w2: Vec::new(),
                d_b2: Vec::new(),
            },
            HeadWeights::Linear {
                norm_weight,
                weight,
                bias,
                ..
            } => Self {
                d_alpha: 0.0,
                d_norm_weight: vec![0.0; norm_weight.len()],
                d_norm_bias: vec![0.0; norm_weight.len()],
                d_w1: vec![0.0; weight.len()],
                d_b1: vec![0.0; bias.len()],
                d_w2: Vec::new(),
                d_b2: Vec::new(),
            },
            HeadWeights::Mlp {
                norm_weight,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
                ..
            } => Self {
                d_alpha: 0.0,
                d_norm_weight: vec![0.0; norm_weight.len()],
                d_norm_bias: vec![0.0; norm_weight.len()],
                d_w1: vec![0.0; fc1_weight.len()],
                d_b1: vec![0.0; fc1_bias.len()],
                d_w2: vec![0.0; fc2_weight.len()],
                d_b2: vec![0.0; fc2_bias.len()],
            },
        }
    }

    fn zero(&mut self) {
        self.d_alpha = 0.0;
        self.d_norm_weight.fill(0.0);
        self.d_norm_bias.fill(0.0);
        self.d_w1.fill(0.0);
        self.d_b1.fill(0.0);
        self.d_w2.fill(0.0);
        self.d_b2.fill(0.0);
    }

    fn scale(&mut self, factor: f32) {
        self.d_alpha *= factor;
        for v in &mut self.d_norm_weight {
            *v *= factor;
        }
        for v in &mut self.d_norm_bias {
            *v *= factor;
        }
        for v in &mut self.d_w1 {
            *v *= factor;
        }
        for v in &mut self.d_b1 {
            *v *= factor;
        }
        for v in &mut self.d_w2 {
            *v *= factor;
        }
        for v in &mut self.d_b2 {
            *v *= factor;
        }
    }

    fn l2_norm(&self) -> f32 {
        let mut s = f64::from(self.d_alpha) * f64::from(self.d_alpha);
        for slice in [
            &self.d_norm_weight,
            &self.d_norm_bias,
            &self.d_w1,
            &self.d_b1,
            &self.d_w2,
            &self.d_b2,
        ] {
            for &g in slice {
                s += f64::from(g) * f64::from(g);
            }
        }
        s.sqrt() as f32
    }
}

struct AdamWState {
    m_alpha: f32,
    v_alpha: f32,
    m_nw: Vec<f32>,
    v_nw: Vec<f32>,
    m_nb: Vec<f32>,
    v_nb: Vec<f32>,
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: Vec<f32>,
    v_b1: Vec<f32>,
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
    m_b2: Vec<f32>,
    v_b2: Vec<f32>,
    step: u64,
}

impl AdamWState {
    fn for_weights(weights: &HeadWeights) -> Self {
        let g = GradAccum::for_weights(weights);
        Self {
            m_alpha: 0.0,
            v_alpha: 0.0,
            m_nw: vec![0.0; g.d_norm_weight.len()],
            v_nw: vec![0.0; g.d_norm_weight.len()],
            m_nb: vec![0.0; g.d_norm_bias.len()],
            v_nb: vec![0.0; g.d_norm_bias.len()],
            m_w1: vec![0.0; g.d_w1.len()],
            v_w1: vec![0.0; g.d_w1.len()],
            m_b1: vec![0.0; g.d_b1.len()],
            v_b1: vec![0.0; g.d_b1.len()],
            m_w2: vec![0.0; g.d_w2.len()],
            v_w2: vec![0.0; g.d_w2.len()],
            m_b2: vec![0.0; g.d_b2.len()],
            v_b2: vec![0.0; g.d_b2.len()],
            step: 0,
        }
    }

    fn apply(&mut self, weights: &mut HeadWeights, grads: &GradAccum, lr: f32, weight_decay: f32) {
        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0_f32 - ADAM_BETA1.powi(t);
        let bc2 = 1.0_f32 - ADAM_BETA2.powi(t);

        #[derive(Clone, Copy)]
        struct StepCfg {
            lr: f32,
            wd: f32,
            bc1: f32,
            bc2: f32,
        }

        #[inline]
        fn update_slice(
            params: &mut [f32],
            grads: &[f32],
            m: &mut [f32],
            v: &mut [f32],
            cfg: StepCfg,
        ) {
            for i in 0..params.len() {
                let g = grads[i];
                let mi = ADAM_BETA1 * m[i] + (1.0 - ADAM_BETA1) * g;
                let vi = ADAM_BETA2 * v[i] + (1.0 - ADAM_BETA2) * g * g;
                m[i] = mi;
                v[i] = vi;
                let m_hat = mi / cfg.bc1;
                let v_hat = vi / cfg.bc2;
                let mut p = params[i];
                if cfg.wd > 0.0 {
                    p -= cfg.lr * cfg.wd * p;
                }
                p -= cfg.lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
                params[i] = p;
            }
        }

        let no_decay = StepCfg {
            lr,
            wd: 0.0,
            bc1,
            bc2,
        };
        let with_decay = StepCfg {
            lr,
            wd: weight_decay,
            bc1,
            bc2,
        };

        match weights {
            HeadWeights::TempOnly => {}
            HeadWeights::Linear {
                alpha,
                norm_weight,
                norm_bias,
                weight,
                bias,
            } => {
                let mut a_arr = [*alpha];
                let mut ma_arr = [self.m_alpha];
                let mut va_arr = [self.v_alpha];
                update_slice(
                    &mut a_arr,
                    &[grads.d_alpha],
                    &mut ma_arr,
                    &mut va_arr,
                    no_decay,
                );
                *alpha = a_arr[0];
                self.m_alpha = ma_arr[0];
                self.v_alpha = va_arr[0];
                update_slice(
                    norm_weight,
                    &grads.d_norm_weight,
                    &mut self.m_nw,
                    &mut self.v_nw,
                    no_decay,
                );
                update_slice(
                    norm_bias,
                    &grads.d_norm_bias,
                    &mut self.m_nb,
                    &mut self.v_nb,
                    no_decay,
                );
                update_slice(
                    weight,
                    &grads.d_w1,
                    &mut self.m_w1,
                    &mut self.v_w1,
                    with_decay,
                );
                update_slice(bias, &grads.d_b1, &mut self.m_b1, &mut self.v_b1, no_decay);
            }
            HeadWeights::Mlp {
                alpha,
                train_alpha,
                norm_weight,
                norm_bias,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
                ..
            } => {
                if *train_alpha {
                    let mut a_arr = [*alpha];
                    let mut ma_arr = [self.m_alpha];
                    let mut va_arr = [self.v_alpha];
                    update_slice(
                        &mut a_arr,
                        &[grads.d_alpha],
                        &mut ma_arr,
                        &mut va_arr,
                        no_decay,
                    );
                    *alpha = a_arr[0];
                    self.m_alpha = ma_arr[0];
                    self.v_alpha = va_arr[0];
                }
                update_slice(
                    norm_weight,
                    &grads.d_norm_weight,
                    &mut self.m_nw,
                    &mut self.v_nw,
                    no_decay,
                );
                update_slice(
                    norm_bias,
                    &grads.d_norm_bias,
                    &mut self.m_nb,
                    &mut self.v_nb,
                    no_decay,
                );
                update_slice(
                    fc1_weight,
                    &grads.d_w1,
                    &mut self.m_w1,
                    &mut self.v_w1,
                    with_decay,
                );
                update_slice(
                    fc1_bias,
                    &grads.d_b1,
                    &mut self.m_b1,
                    &mut self.v_b1,
                    no_decay,
                );
                update_slice(
                    fc2_weight,
                    &grads.d_w2,
                    &mut self.m_w2,
                    &mut self.v_w2,
                    with_decay,
                );
                update_slice(
                    fc2_bias,
                    &grads.d_b2,
                    &mut self.m_b2,
                    &mut self.v_b2,
                    no_decay,
                );
            }
        }
    }
}

/// Forward + exact backward for one example, accumulating into `grads`.
/// Because `h` is frozen, LayerNorm only computes `d_gamma` and `d_beta` (no `d_h` needed).
fn forward_backward_example(
    weights: &HeadWeights,
    kind: QuestionKind,
    ex: &PreparedExample<'_>,
    dropout: f32,
    rng: &mut Rng,
    grads: &mut GradAccum,
) -> f64 {
    match weights {
        HeadWeights::TempOnly => 0.0,
        HeadWeights::Linear {
            alpha,
            norm_weight,
            norm_bias,
            weight,
            bias,
        } => {
            let d = ex.hidden.len();
            let out_dim = bias.len();
            let mut x_hat = vec![0.0_f32; d];
            let mut x_ln = vec![0.0_f32; d];
            layer_norm_forward(ex.hidden, norm_weight, norm_bias, &mut x_hat, &mut x_ln);

            let mut logits = vec![0.0_f32; out_dim];
            for o in 0..out_dim {
                let row = &weight[o * d..(o + 1) * d];
                let mut acc = f64::from(*alpha) * f64::from(ex.base[o]) + f64::from(bias[o]);
                for i in 0..d {
                    acc += f64::from(row[i]) * f64::from(x_ln[i]);
                }
                logits[o] = acc as f32;
            }

            let mut d_logits = vec![0.0_f32; out_dim];
            let loss = loss_and_grad_single(kind, &logits, ex.target, &mut d_logits);

            let mut d_x_ln = vec![0.0_f32; d];
            for o in 0..out_dim {
                let dl = d_logits[o];
                grads.d_alpha += dl * ex.base[o];
                grads.d_b1[o] += dl;
                let w_row = &weight[o * d..(o + 1) * d];
                let dw_row = &mut grads.d_w1[o * d..(o + 1) * d];
                for i in 0..d {
                    dw_row[i] += dl * x_ln[i];
                    d_x_ln[i] += dl * w_row[i];
                }
            }
            for i in 0..d {
                grads.d_norm_weight[i] += d_x_ln[i] * x_hat[i];
                grads.d_norm_bias[i] += d_x_ln[i];
            }
            loss
        }
        HeadWeights::Mlp {
            alpha,
            train_alpha,
            hidden_dim,
            norm_weight,
            norm_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
        } => {
            let d = ex.hidden.len();
            let h_dim = *hidden_dim;
            let out_dim = fc2_bias.len();

            let mut x_hat = vec![0.0_f32; d];
            let mut x_ln = vec![0.0_f32; d];
            layer_norm_forward(ex.hidden, norm_weight, norm_bias, &mut x_hat, &mut x_ln);

            let keep_prob = 1.0_f32 - dropout;
            let drop_scale = if dropout > 0.0 {
                1.0_f32 / keep_prob
            } else {
                1.0_f32
            };

            let mut act_dropped = vec![0.0_f32; h_dim];
            let mut gelu_grad_masked = vec![0.0_f32; h_dim];
            for j in 0..h_dim {
                let row = &fc1_weight[j * d..(j + 1) * d];
                let mut acc = f64::from(fc1_bias[j]);
                for i in 0..d {
                    acc += f64::from(row[i]) * f64::from(x_ln[i]);
                }
                let (g_val, g_der) = gelu_erf_and_grad(acc as f32);
                let kept = dropout <= 0.0 || rng.next_f32() < keep_prob;
                if kept {
                    act_dropped[j] = g_val * drop_scale;
                    gelu_grad_masked[j] = g_der * drop_scale;
                }
            }

            let mut logits = vec![0.0_f32; out_dim];
            for o in 0..out_dim {
                let row = &fc2_weight[o * h_dim..(o + 1) * h_dim];
                let mut acc = f64::from(*alpha) * f64::from(ex.base[o]) + f64::from(fc2_bias[o]);
                for j in 0..h_dim {
                    acc += f64::from(row[j]) * f64::from(act_dropped[j]);
                }
                logits[o] = acc as f32;
            }

            let mut d_logits = vec![0.0_f32; out_dim];
            let loss = loss_and_grad_single(kind, &logits, ex.target, &mut d_logits);

            let mut d_act = vec![0.0_f32; h_dim];
            for o in 0..out_dim {
                let dl = d_logits[o];
                if *train_alpha {
                    grads.d_alpha += dl * ex.base[o];
                }
                grads.d_b2[o] += dl;
                let w2_row = &fc2_weight[o * h_dim..(o + 1) * h_dim];
                let dw2_row = &mut grads.d_w2[o * h_dim..(o + 1) * h_dim];
                for j in 0..h_dim {
                    dw2_row[j] += dl * act_dropped[j];
                    d_act[j] += dl * w2_row[j];
                }
            }

            let mut d_x_ln = vec![0.0_f32; d];
            for j in 0..h_dim {
                let dh = d_act[j] * gelu_grad_masked[j];
                if dh == 0.0 {
                    continue;
                }
                grads.d_b1[j] += dh;
                let w1_row = &fc1_weight[j * d..(j + 1) * d];
                let dw1_row = &mut grads.d_w1[j * d..(j + 1) * d];
                for i in 0..d {
                    dw1_row[i] += dh * x_ln[i];
                    d_x_ln[i] += dh * w1_row[i];
                }
            }
            for i in 0..d {
                grads.d_norm_weight[i] += d_x_ln[i] * x_hat[i];
                grads.d_norm_bias[i] += d_x_ln[i];
            }
            loss
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn train_single_trial(
    arch: HeadArch,
    hidden_size: usize,
    out_dim: usize,
    kind: QuestionKind,
    train: &[PreparedExample<'_>],
    select: Option<&[PreparedExample<'_>]>,
    lr: f32,
    config: &HeadTrainConfig,
    seed: u64,
) -> Result<(HeadWeights, usize, f64)> {
    let mut rng = Rng::new(seed);
    let mut weights = init_weights(arch, hidden_size, out_dim, &mut rng);
    let mut grads = GradAccum::for_weights(&weights);
    let mut adam = AdamWState::for_weights(&weights);

    let dropout = match arch {
        HeadArch::MlpResidual { dropout, .. } => dropout.clamp(0.0, 0.9),
        HeadArch::TempOnly | HeadArch::LinearResidual => 0.0,
    };

    let mut best_weights = weights.clone();
    let mut best_epoch = 0_usize;
    let mut best_loss = match select {
        Some(sel) => eval_loss(&weights, kind, sel),
        None => eval_loss(&weights, kind, train),
    };
    let mut stale_epochs = 0_usize;

    let batch_size = config.batch_size.max(1).min(train.len());
    let mut order: Vec<usize> = (0..train.len()).collect();

    for epoch in 1..=config.max_epochs {
        rng.shuffle(&mut order);
        // Cosine decay from `lr` to `0.05 * lr`.
        let progress = (epoch.saturating_sub(1)) as f64 / config.max_epochs.max(1) as f64;
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        let epoch_lr = (f64::from(lr) * (0.05 + 0.95 * cosine)) as f32;

        for chunk in order.chunks(batch_size) {
            grads.zero();
            for &idx in chunk {
                forward_backward_example(
                    &weights,
                    kind,
                    &train[idx],
                    dropout,
                    &mut rng,
                    &mut grads,
                );
            }
            grads.scale(1.0_f32 / (chunk.len() as f32));
            let norm = grads.l2_norm();
            if !norm.is_finite() {
                return Err(StrandsDeciderError::InvalidRequest(
                    "non-finite gradient encountered during head training".to_owned(),
                ));
            }
            if config.grad_clip_norm > 0.0 && norm > config.grad_clip_norm {
                grads.scale(config.grad_clip_norm / norm);
            }
            adam.apply(&mut weights, &grads, epoch_lr, config.weight_decay);
        }

        let val_loss = match select {
            Some(sel) => eval_loss(&weights, kind, sel),
            None => eval_loss(&weights, kind, train),
        };
        if val_loss < best_loss - 1e-6 {
            best_loss = val_loss;
            best_weights = weights.clone();
            best_epoch = epoch;
            stale_epochs = 0;
        } else {
            stale_epochs += 1;
            if select.is_some() && config.patience > 0 && stale_epochs >= config.patience {
                break;
            }
        }
    }

    Ok((best_weights, best_epoch, best_loss))
}

/// Fits a post-hoc temperature scalar `T in [0.25, 5.0]` minimizing Bayesian MAP NLL on the
/// selection fold:
/// `mean_NLL(z / T) + (PRIOR_PREC / (2 * N)) * (ln T)^2`, where `PRIOR_PREC = 4.0`
/// (`log T ~ N(0, 0.5^2)`).
///
/// Asymptotically matches exact MLE as `N -> inf`, while preventing degenerate `T -> 0`
/// overconfidence collapse when a small selection fold has zero misclassifications.
fn fit_temperature_on_examples(
    weights: &HeadWeights,
    kind: QuestionKind,
    select: &[PreparedExample<'_>],
) -> f32 {
    const PRIOR_PREC: f64 = 4.0;
    if select.is_empty() {
        return 1.0;
    }
    let cached: Vec<(Vec<f32>, HeadTarget)> = select
        .iter()
        .map(|ex| (forward_eval(weights, ex.hidden, &ex.base), ex.target))
        .collect();
    let n = cached.len() as f64;
    let reg = PRIOR_PREC / (2.0 * n);

    let obj_at = |log_t: f64| -> f64 {
        let inv_t = (-log_t).exp();
        let mut total = 0.0_f64;
        for (logits, target) in &cached {
            let scaled: Vec<f64> = logits.iter().map(|&z| f64::from(z) * inv_t).collect();
            let probs = logits_to_probs(kind, &scaled, 1.0);
            total += example_nll(kind, &probs, *target);
        }
        (total / n) + reg * log_t * log_t
    };

    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut a = 0.25_f64.ln();
    let mut b = 5.0_f64.ln();
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = obj_at(c);
    let mut fd = obj_at(d);

    for _ in 0..48 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = obj_at(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = obj_at(d);
        }
    }
    let best_log_t = 0.5 * (a + b);
    let best_t = best_log_t.exp();
    // Only deviate from 1.0 when MAP objective genuinely improves.
    if obj_at(best_log_t) + 1e-6 < obj_at(0.0) {
        best_t as f32
    } else {
        1.0
    }
}

fn logits_to_probs(kind: QuestionKind, logits: &[f64], temperature: f64) -> Vec<f64> {
    let inv_t = 1.0 / temperature;
    match kind {
        QuestionKind::Noul => {
            let z = logits[0] * inv_t;
            let p_true = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            };
            // `strands-decider` orders `noul` probabilities as `[p_false, p_true]`.
            vec![1.0 - p_true, p_true]
        }
        QuestionKind::Choice | QuestionKind::Score => {
            let max_s = logits
                .iter()
                .map(|&z| z * inv_t)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut exps = Vec::with_capacity(logits.len());
            let mut sum = 0.0_f64;
            for &z in logits {
                let e = (z * inv_t - max_s).exp();
                sum += e;
                exps.push(e);
            }
            exps.into_iter().map(|e| e / sum).collect()
        }
    }
}

fn example_nll(kind: QuestionKind, probs: &[f64], target: HeadTarget) -> f64 {
    const EPS: f64 = 1e-12;
    match (kind, target) {
        (QuestionKind::Noul, HeadTarget::Noul(y)) => {
            let yf = f64::from(y);
            let p_true = probs[1].clamp(EPS, 1.0 - EPS);
            -(yf * p_true.ln() + (1.0 - yf) * (1.0 - p_true).ln())
        }
        (QuestionKind::Choice | QuestionKind::Score, HeadTarget::Class(c)) => {
            -(probs[c].clamp(EPS, 1.0)).ln()
        }
        _ => 0.0,
    }
}

/// Computes Accuracy, Macro-F1, NLL, Brier score, and 10-bin ECE over predicted probability
/// vectors.
#[must_use]
pub fn compute_metrics(
    kind: QuestionKind,
    num_options: usize,
    probs_list: &[Vec<f64>],
    targets: &[HeadTarget],
) -> EvalMetrics {
    let n = probs_list.len().min(targets.len());
    if n == 0 {
        return EvalMetrics {
            count: 0,
            accuracy: 0.0,
            macro_f1: 0.0,
            nll: 0.0,
            brier: 0.0,
            ece: 0.0,
        };
    }

    let mut correct = 0_usize;
    let mut nll_sum = 0.0_f64;
    let mut brier_sum = 0.0_f64;
    let mut tp = vec![0_usize; num_options];
    let mut fp = vec![0_usize; num_options];
    let mut fn_cnt = vec![0_usize; num_options];
    let mut support = vec![0_usize; num_options];

    const BINS: usize = 10;
    let mut bin_count = [0_usize; BINS];
    let mut bin_conf = [0.0_f64; BINS];
    let mut bin_acc = [0.0_f64; BINS];

    for (probs, &target) in probs_list.iter().zip(targets.iter()) {
        nll_sum += example_nll(kind, probs, target);
        let (true_cls, pred_cls, conf) = match (kind, target) {
            (QuestionKind::Noul, HeadTarget::Noul(y)) => {
                let p_true = probs[1];
                let t = usize::from(y >= 0.5);
                let p = usize::from(p_true >= 0.5);
                let diff = p_true - f64::from(y);
                brier_sum += diff * diff;
                (t, p, if p == 1 { p_true } else { 1.0 - p_true })
            }
            (QuestionKind::Choice | QuestionKind::Score, HeadTarget::Class(c)) => {
                let mut best_i = 0_usize;
                let mut best_p = f64::NEG_INFINITY;
                for (i, &p) in probs.iter().enumerate() {
                    if p > best_p {
                        best_p = p;
                        best_i = i;
                    }
                    let y_i = if i == c { 1.0 } else { 0.0 };
                    let diff = p - y_i;
                    brier_sum += diff * diff;
                }
                (c, best_i, best_p)
            }
            _ => (0, 0, 0.0),
        };
        let is_right = pred_cls == true_cls;
        if is_right {
            correct += 1;
            tp[true_cls] += 1;
        } else {
            fp[pred_cls] += 1;
            fn_cnt[true_cls] += 1;
        }
        support[true_cls] += 1;

        let bin = ((conf * (BINS as f64)).floor() as usize).min(BINS - 1);
        bin_count[bin] += 1;
        bin_conf[bin] += conf;
        if is_right {
            bin_acc[bin] += 1.0;
        }
    }

    let mut f1_sum = 0.0_f64;
    let mut active_classes = 0_usize;
    for c in 0..num_options {
        if support[c] == 0 {
            continue;
        }
        active_classes += 1;
        let denom = 2 * tp[c] + fp[c] + fn_cnt[c];
        if denom > 0 {
            f1_sum += (2 * tp[c]) as f64 / (denom as f64);
        }
    }
    let macro_f1 = if active_classes > 0 {
        f1_sum / (active_classes as f64)
    } else {
        0.0
    };

    let mut ece = 0.0_f64;
    for b in 0..BINS {
        if bin_count[b] > 0 {
            let avg_conf = bin_conf[b] / (bin_count[b] as f64);
            let avg_acc = bin_acc[b] / (bin_count[b] as f64);
            ece += ((bin_count[b] as f64) / (n as f64)) * (avg_conf - avg_acc).abs();
        }
    }

    EvalMetrics {
        count: n,
        accuracy: (correct as f64) / (n as f64),
        macro_f1,
        nll: nll_sum / (n as f64),
        brier: brier_sum / (n as f64),
        ece,
    }
}

fn validate_weights_finite(weights: &HeadWeights) -> Result<()> {
    let check = |name: &str, xs: &[f32]| -> Result<()> {
        for &v in xs {
            if !v.is_finite() || v.abs() > MAX_HEAD_ABS {
                return Err(StrandsDeciderError::Weight {
                    name: name.to_owned(),
                    reason: format!("value {v} violates finite / |x| <= {MAX_HEAD_ABS} invariant"),
                });
            }
        }
        Ok(())
    };
    match weights {
        HeadWeights::TempOnly => Ok(()),
        HeadWeights::Linear {
            alpha,
            norm_weight,
            norm_bias,
            weight,
            bias,
        } => {
            check("alpha", &[*alpha])?;
            check("norm.weight", norm_weight)?;
            check("norm.bias", norm_bias)?;
            check("weight", weight)?;
            check("bias", bias)
        }
        HeadWeights::Mlp {
            alpha,
            norm_weight,
            norm_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            ..
        } => {
            check("alpha", &[*alpha])?;
            check("norm.weight", norm_weight)?;
            check("norm.bias", norm_bias)?;
            check("fc1.weight", fc1_weight)?;
            check("fc1.bias", fc1_bias)?;
            check("fc2.weight", fc2_weight)?;
            check("fc2.bias", fc2_bias)
        }
    }
}

fn f32_slice_to_le_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let view = st.tensor(name).map_err(|e| StrandsDeciderError::Weight {
        name: name.to_owned(),
        reason: e.to_string(),
    })?;
    if view.dtype() != Dtype::F32 {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("expected F32, got {:?}", view.dtype()),
        });
    }
    if view.shape() != expected_shape {
        return Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("expected shape {expected_shape:?}, got {:?}", view.shape()),
        });
    }
    let data = view.data();
    let (chunks, _) = data.as_chunks::<4>();
    let mut out = Vec::with_capacity(chunks.len());
    for &chunk in chunks {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::readout::code_probabilities;

    #[test]
    fn test_should_match_zero_shot_at_step_zero() {
        let d = 16;
        let hidden = vec![0.25_f32; d];
        let raw_logits = [2.4_f32, -1.1, 0.8, 3.1];
        let softcap = 30.0_f32;
        let base_t = 1.5456_f32;
        let capped: Vec<f32> = raw_logits
            .iter()
            .map(|&z| (z / softcap).tanh() * softcap)
            .collect();

        // Choice (4 options)
        let ref_choice = code_probabilities(&raw_logits, softcap, base_t);
        for arch in [
            HeadArch::TempOnly,
            HeadArch::LinearResidual,
            HeadArch::MlpResidual {
                hidden_dim: 8,
                dropout: 0.15,
                init: HeadInit::Residual,
            },
        ] {
            let mut rng = Rng::new(7);
            let weights = init_weights(arch, d, 4, &mut rng);
            let head = TrainedHead {
                name: "route".to_owned(),
                kind: QuestionKind::Choice,
                options: vec!["a".into(), "b".into(), "c".into(), "d".into()],
                hidden_size: d,
                base_temperature: base_t,
                temperature: 1.0,
                arch,
                prompt_sha256: None,
                weights,
            };
            let probs = head.predict_probs(&hidden, &capped).unwrap();
            for (p, r) in probs.iter().zip(&ref_choice) {
                assert!((p - r).abs() < 1e-6, "choice mismatch: {p} vs {r}");
            }
        }

        // Noul (`["false", "true"]` option order)
        let ref_noul = code_probabilities(&raw_logits[..2], softcap, base_t);
        let mut rng = Rng::new(11);
        let weights = init_weights(HeadArch::LinearResidual, d, 1, &mut rng);
        let head = TrainedHead {
            name: "urgent".to_owned(),
            kind: QuestionKind::Noul,
            options: vec!["false".into(), "true".into()],
            hidden_size: d,
            base_temperature: base_t,
            temperature: 1.0,
            arch: HeadArch::LinearResidual,
            prompt_sha256: None,
            weights,
        };
        let probs = head.predict_probs(&hidden, &capped[..2]).unwrap();
        for (p, r) in probs.iter().zip(&ref_noul) {
            assert!((p - r).abs() < 1e-6, "noul mismatch: {p} vs {r}");
        }
    }

    fn check_finite_diff(
        arch: HeadArch,
        kind: QuestionKind,
        num_options: usize,
        target: HeadTarget,
    ) {
        let d = 6;
        let out_dim = out_dim_for(kind, num_options);
        let mut rng = Rng::new(123);
        let mut weights = init_weights(arch, d, out_dim, &mut rng);
        // Perturb zero-initialized output weights so all gradient paths are active.
        match &mut weights {
            HeadWeights::Linear {
                alpha,
                norm_weight,
                norm_bias,
                weight,
                bias,
            } => {
                *alpha = 0.85;
                for x in norm_weight
                    .iter_mut()
                    .chain(norm_bias)
                    .chain(weight)
                    .chain(bias)
                {
                    *x = rng.uniform_range(0.3);
                }
            }
            HeadWeights::Mlp {
                alpha,
                norm_weight,
                norm_bias,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
                ..
            } => {
                *alpha = 0.85;
                for x in norm_weight
                    .iter_mut()
                    .chain(norm_bias)
                    .chain(fc1_weight)
                    .chain(fc1_bias)
                    .chain(fc2_weight)
                    .chain(fc2_bias)
                {
                    *x = rng.uniform_range(0.3);
                }
            }
            HeadWeights::TempOnly => {}
        }

        let hidden: Vec<f32> = (0..d).map(|_| rng.uniform_range(1.5)).collect();
        let base: Vec<f32> = (0..out_dim).map(|_| rng.uniform_range(1.5)).collect();
        let ex = PreparedExample {
            hidden: &hidden,
            base,
            target,
        };

        let mut grads = GradAccum::for_weights(&weights);
        let mut drop_rng = Rng::new(999);
        forward_backward_example(&weights, kind, &ex, 0.0, &mut drop_rng, &mut grads);

        let eps = 1e-3_f32;
        let eval_one = |w: &HeadWeights| -> f64 {
            let logits = forward_eval(w, ex.hidden, &ex.base);
            let mut dummy = vec![0.0_f32; logits.len()];
            loss_and_grad_single(kind, &logits, ex.target, &mut dummy)
        };

        let check_scalar = |name: &str, analytical: f32, f_plus: f64, f_minus: f64| {
            let numerical = ((f_plus - f_minus) / (2.0 * f64::from(eps))) as f32;
            let diff = (analytical - numerical).abs();
            let tol = 5e-3_f32.max(1e-2 * numerical.abs());
            assert!(
                diff <= tol,
                "{name}: analytical={analytical} vs numerical={numerical} (diff={diff})"
            );
        };

        // Check alpha
        let orig_a = match &weights {
            HeadWeights::Linear { alpha, .. } | HeadWeights::Mlp { alpha, .. } => *alpha,
            HeadWeights::TempOnly => 0.0,
        };
        let set_alpha = |w: &mut HeadWeights, v: f32| match w {
            HeadWeights::Linear { alpha, .. } | HeadWeights::Mlp { alpha, .. } => *alpha = v,
            HeadWeights::TempOnly => {}
        };
        set_alpha(&mut weights, orig_a + eps);
        let fp = eval_one(&weights);
        set_alpha(&mut weights, orig_a - eps);
        let fm = eval_one(&weights);
        set_alpha(&mut weights, orig_a);
        check_scalar("alpha", grads.d_alpha, fp, fm);

        match arch {
            HeadArch::LinearResidual => {
                for idx in 0..grads.d_w1.len() {
                    let orig = match &weights {
                        HeadWeights::Linear { weight, .. } => weight[idx],
                        _ => unreachable!(),
                    };
                    if let HeadWeights::Linear { weight, .. } = &mut weights {
                        weight[idx] = orig + eps;
                    }
                    let fp = eval_one(&weights);
                    if let HeadWeights::Linear { weight, .. } = &mut weights {
                        weight[idx] = orig - eps;
                    }
                    let fm = eval_one(&weights);
                    if let HeadWeights::Linear { weight, .. } = &mut weights {
                        weight[idx] = orig;
                    }
                    check_scalar(&format!("weight[{idx}]"), grads.d_w1[idx], fp, fm);
                }
                for idx in 0..grads.d_norm_weight.len() {
                    let orig = match &weights {
                        HeadWeights::Linear { norm_weight, .. } => norm_weight[idx],
                        _ => unreachable!(),
                    };
                    if let HeadWeights::Linear { norm_weight, .. } = &mut weights {
                        norm_weight[idx] = orig + eps;
                    }
                    let fp = eval_one(&weights);
                    if let HeadWeights::Linear { norm_weight, .. } = &mut weights {
                        norm_weight[idx] = orig - eps;
                    }
                    let fm = eval_one(&weights);
                    if let HeadWeights::Linear { norm_weight, .. } = &mut weights {
                        norm_weight[idx] = orig;
                    }
                    check_scalar(
                        &format!("norm.weight[{idx}]"),
                        grads.d_norm_weight[idx],
                        fp,
                        fm,
                    );
                }
            }
            HeadArch::MlpResidual { .. } => {
                for idx in 0..grads.d_w2.len() {
                    let orig = match &weights {
                        HeadWeights::Mlp { fc2_weight, .. } => fc2_weight[idx],
                        _ => unreachable!(),
                    };
                    if let HeadWeights::Mlp { fc2_weight, .. } = &mut weights {
                        fc2_weight[idx] = orig + eps;
                    }
                    let fp = eval_one(&weights);
                    if let HeadWeights::Mlp { fc2_weight, .. } = &mut weights {
                        fc2_weight[idx] = orig - eps;
                    }
                    let fm = eval_one(&weights);
                    if let HeadWeights::Mlp { fc2_weight, .. } = &mut weights {
                        fc2_weight[idx] = orig;
                    }
                    check_scalar(&format!("fc2.weight[{idx}]"), grads.d_w2[idx], fp, fm);
                }
                for idx in 0..grads.d_w1.len() {
                    let orig = match &weights {
                        HeadWeights::Mlp { fc1_weight, .. } => fc1_weight[idx],
                        _ => unreachable!(),
                    };
                    if let HeadWeights::Mlp { fc1_weight, .. } = &mut weights {
                        fc1_weight[idx] = orig + eps;
                    }
                    let fp = eval_one(&weights);
                    if let HeadWeights::Mlp { fc1_weight, .. } = &mut weights {
                        fc1_weight[idx] = orig - eps;
                    }
                    let fm = eval_one(&weights);
                    if let HeadWeights::Mlp { fc1_weight, .. } = &mut weights {
                        fc1_weight[idx] = orig;
                    }
                    check_scalar(&format!("fc1.weight[{idx}]"), grads.d_w1[idx], fp, fm);
                }
                for idx in 0..grads.d_norm_bias.len() {
                    let orig = match &weights {
                        HeadWeights::Mlp { norm_bias, .. } => norm_bias[idx],
                        _ => unreachable!(),
                    };
                    if let HeadWeights::Mlp { norm_bias, .. } = &mut weights {
                        norm_bias[idx] = orig + eps;
                    }
                    let fp = eval_one(&weights);
                    if let HeadWeights::Mlp { norm_bias, .. } = &mut weights {
                        norm_bias[idx] = orig - eps;
                    }
                    let fm = eval_one(&weights);
                    if let HeadWeights::Mlp { norm_bias, .. } = &mut weights {
                        norm_bias[idx] = orig;
                    }
                    check_scalar(&format!("norm.bias[{idx}]"), grads.d_norm_bias[idx], fp, fm);
                }
            }
            HeadArch::TempOnly => {}
        }
    }

    #[test]
    fn test_should_match_finite_difference_gradients_all_losses() {
        check_finite_diff(
            HeadArch::LinearResidual,
            QuestionKind::Choice,
            3,
            HeadTarget::Class(1),
        );
        check_finite_diff(
            HeadArch::MlpResidual {
                hidden_dim: 5,
                dropout: 0.0,
                init: HeadInit::Residual,
            },
            QuestionKind::Choice,
            3,
            HeadTarget::Class(2),
        );
        check_finite_diff(
            HeadArch::MlpResidual {
                hidden_dim: 5,
                dropout: 0.0,
                init: HeadInit::Residual,
            },
            QuestionKind::Noul,
            2,
            HeadTarget::Noul(0.75),
        );
        check_finite_diff(
            HeadArch::MlpResidual {
                hidden_dim: 5,
                dropout: 0.0,
                init: HeadInit::Residual,
            },
            QuestionKind::Score,
            4,
            HeadTarget::Class(1),
        );
    }

    #[test]
    fn test_should_improve_separable_data_and_roundtrip_bundle() {
        let mut rng = Rng::new(77);
        let d = 16;
        let mut make_split = |n: usize| -> Vec<HeadExample> {
            (0..n)
                .map(|i| {
                    let cls = i % 3;
                    let mut h: Vec<f32> = (0..d).map(|_| rng.uniform_range(0.2)).collect();
                    h[cls * 4] += 2.5;
                    h[cls * 4 + 1] -= 1.8;
                    HeadExample {
                        hidden: h,
                        // Deliberately uninformative zero-shot logits so the head must learn from
                        // `h`.
                        capped_logits: vec![0.0, 0.0, 0.0],
                        target: HeadTarget::Class(cls),
                    }
                })
                .collect()
        };
        let train = make_split(60);
        let select = make_split(24);
        let test = make_split(30);

        let cfg = HeadTrainConfig::default_for(
            QuestionKind::Choice,
            vec!["a".into(), "b".into(), "c".into()],
            1.0,
        );
        let (mut head, report) = fit_head("cls", &train, Some(&select), &cfg).unwrap();
        head.prompt_sha256 = Some("deadbeef".to_owned());

        let zs = evaluate_zero_shot(QuestionKind::Choice, 3, 1.0, &test).unwrap();
        let fitted = head.evaluate(&test).unwrap();
        assert!(
            fitted.accuracy > 0.95,
            "expected >95% acc, got {}",
            fitted.accuracy
        );
        assert!(
            fitted.nll < zs.nll * 0.25,
            "expected large NLL drop: {} vs {}",
            fitted.nll,
            zs.nll
        );
        assert!(report.best_select_loss.unwrap() <= report.zero_shot_select_loss.unwrap());

        let tmp = tempfile::tempdir().unwrap();
        head.save_bundle(tmp.path()).unwrap();
        let reloaded = TrainedHead::load_bundle(tmp.path(), Some("deadbeef")).unwrap();
        let reloaded_metrics = reloaded.evaluate(&test).unwrap();
        assert!((reloaded_metrics.nll - fitted.nll).abs() < 1e-6);

        // Prompt mismatch must be rejected loudly.
        let err = TrainedHead::load_bundle(tmp.path(), Some("wrong_hash"));
        assert!(err.is_err());
    }

    #[test]
    fn test_should_not_collapse_temperature_on_zero_error_small_selection_fold() {
        // 12 perfectly separated examples: unregularized MLE drives T -> 0, whereas Bayesian MAP
        // keeps T safely bounded and well-calibrated.
        let hidden = vec![0.0_f32; 4];
        let select: Vec<PreparedExample<'_>> = (0..12)
            .map(|i| {
                let c = i % 3;
                let mut base = vec![-0.5_f32; 3];
                base[c] = 1.5;
                PreparedExample {
                    hidden: &hidden,
                    base,
                    target: HeadTarget::Class(c),
                }
            })
            .collect();
        let t = fit_temperature_on_examples(&HeadWeights::TempOnly, QuestionKind::Choice, &select);
        assert!(t > 0.45, "temperature collapsed on small 0-error fold: {t}");
        assert!(t <= 1.0, "expected modest sharpening <= 1.0, got {t}");
    }

    #[test]
    fn test_should_keep_temp_only_when_high_dim_head_only_fits_noise() {
        // Pure-noise hidden states + already accurate base logits: 1-SE paired guard must keep
        // TempOnly rather than overfitting a high-dimensional head on a small selection fold.
        let mut rng = Rng::new(31415);
        let d = 32;
        let mut make_split = |n: usize| -> Vec<HeadExample> {
            (0..n)
                .map(|i| {
                    let cls = i % 3;
                    let hidden: Vec<f32> = (0..d).map(|_| rng.uniform_range(1.0)).collect();
                    let mut capped = vec![-0.8_f32; 3];
                    capped[cls] = 2.2;
                    HeadExample {
                        hidden,
                        capped_logits: capped,
                        target: HeadTarget::Class(cls),
                    }
                })
                .collect()
        };
        let train = make_split(48);
        let select = make_split(18);
        let cfg = HeadTrainConfig::default_for(
            QuestionKind::Choice,
            vec!["a".into(), "b".into(), "c".into()],
            1.5,
        );
        let (_head, report) = fit_head("noise_test", &train, Some(&select), &cfg).unwrap();
        assert_eq!(report.best_arch, HeadArch::TempOnly);
    }
}
