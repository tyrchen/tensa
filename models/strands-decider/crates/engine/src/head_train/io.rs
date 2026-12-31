//! Inference, validation, and safetensors/manifest persistence for [`TrainedHead`].

use std::{collections::BTreeMap, path::Path};

use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};

use super::{
    EvalMetrics, HeadArch, HeadExample, HeadInit, HeadWeights, MAX_HEAD_ABS, MAX_JSON_BYTES,
    MAX_WEIGHT_BYTES, TrainedHead,
    fit::{base_logits_vec, forward_eval, out_dim_for},
    optim::{compute_metrics, logits_to_probs},
};
use crate::{
    error::{Result, StrandsDeciderError},
    request::QuestionKind,
};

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
    weights_file: tensa_core::FileName,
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
            weights_file: tensa_core::FileName::parse(weights_file)
                .map_err(|e| StrandsDeciderError::Config(e.to_string()))?,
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
        let root = tensa_core::CheckpointRoot::open(dir)
            .map_err(|e| StrandsDeciderError::Config(e.to_string()))?;
        let canonical_manifest =
            tensa_model_kit::resolve_required_file(&root, dir, "manifest.json")
                .map_err(|e| StrandsDeciderError::Config(e.to_string()))?;
        let manifest_bytes = read_bounded(
            &canonical_manifest,
            MAX_JSON_BYTES,
            "head manifest exceeds 16 MiB safety cap",
        )?;
        let manifest: HeadBundleManifest =
            serde_json::from_slice(&manifest_bytes).map_err(|e| {
                let msg = e.to_string();
                if e.is_data() && msg.contains("invalid file name") {
                    StrandsDeciderError::Config(format!("unsafe weights_file: {msg}"))
                } else {
                    StrandsDeciderError::Json(e)
                }
            })?;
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
        let canonical_weights = root
            .resolve_file(&manifest.weights_file)
            .map_err(|e| match e {
                tensa_core::BackendError::Io(io) => StrandsDeciderError::Io(io),
                tensa_core::BackendError::InvalidArgs { ref reason, .. }
                    if reason.contains("dangling symlink") =>
                {
                    StrandsDeciderError::Io(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        reason.clone(),
                    ))
                }
                other => StrandsDeciderError::Config(other.to_string()),
            })?;
        let weights_bytes = read_bounded(
            &canonical_weights,
            MAX_WEIGHT_BYTES,
            "head weights exceed 64 MiB safety cap",
        )?;
        let actual_digest = blake3::hash(&weights_bytes).to_hex().to_string();
        if actual_digest != manifest.weights_blake3 {
            return Err(StrandsDeciderError::Weight {
                name: manifest.weights_file.into_string(),
                reason: format!(
                    "blake3 mismatch (expected {}, got {actual_digest})",
                    manifest.weights_blake3
                ),
            });
        }

        let st =
            SafeTensors::deserialize(&weights_bytes).map_err(|e| StrandsDeciderError::Weight {
                name: manifest.weights_file.as_str().to_owned(),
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

pub(super) fn validate_weights_finite(weights: &HeadWeights) -> Result<()> {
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
