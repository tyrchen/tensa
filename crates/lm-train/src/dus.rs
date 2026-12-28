//! Generic Layer Interpolation / Zero-Init Depth Up-Scaling (`DUS`) initializer with Step-0
//! identity verification (`clade:DES-545` §4.2, `clade:PLAN-125` PR-2.1).
//!
//! Expands an `N`-layer transformer checkpoint into an `M`-layer (`M >= N`) HuggingFace
//! Safetensors checkpoint where newly inserted layers either copy an existing source layer or
//! zero-initialize residual output projections (`o_proj`, `down_proj`, etc.) so the expanded
//! model produces identical logits to the base model at step 0 (`max_abs_diff <= 1e-3`).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_core::Backend;

use crate::{
    checkpoint::write_atomic_dir_with,
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::CausalLoraTrainer,
    model::{BaseQuantMode, CausalLmModel},
};

const METADATA_FILES: &[&str] = &[
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
];

/// Source rule for a single target transformer layer in [`DusSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", tag = "kind", deny_unknown_fields)]
pub enum DusLayerSource {
    /// Copy all tensors verbatim from source layer `src_idx`.
    CopyFrom {
        /// 0-based layer index in the base checkpoint.
        src_idx: usize,
    },
    /// Copy from `copy_from`, then zero-initialize residual output projections listed in
    /// `zero_projections` (default: `["o_proj", "down_proj"]`) so the layer acts as an exact
    /// residual identity (`x + 0 = x`) at step 0.
    ZeroInitResidual {
        /// 0-based source layer index whose norms/QKV/gate/up weights seed the new layer.
        copy_from: usize,
        /// Sub-module projection names whose weights & biases are zero-initialized.
        #[serde(default = "default_zero_projections")]
        zero_projections: Vec<String>,
    },
}

fn default_zero_projections() -> Vec<String> {
    vec!["o_proj".to_owned(), "down_proj".to_owned()]
}

/// Declarative Depth Up-Scaling (`DUS`) specification (`clade:DES-545` §4.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DusSpec {
    /// Target layer map; `layer_map.len()` becomes the expanded `num_hidden_layers`.
    pub layer_map: Vec<DusLayerSource>,
    /// Optional layer prefix (defaults to `"model.layers."`).
    #[serde(default = "default_layer_prefix")]
    pub layer_prefix: String,
    /// When `true`, enforce Step-0 logit identity verification (`max_abs_diff <=
    /// max_identity_diff`).
    #[serde(default = "default_true")]
    pub verify_step0_identity: bool,
}

fn default_layer_prefix() -> String {
    "model.layers.".to_owned()
}

const fn default_true() -> bool {
    true
}

impl DusSpec {
    /// Builds an even-stride zero-init layer-interpolation schedule expanding `src_layers` into
    /// `target_layers` (`target_layers >= src_layers`) while preserving Step-0 identity.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if `src_layers == 0` or `target_layers < src_layers`.
    pub fn interleaved_zero_init(src_layers: usize, target_layers: usize) -> Result<Self> {
        if src_layers == 0 || target_layers < src_layers {
            return Err(LmTrainError::Config(format!(
                "invalid DUS expansion {src_layers} -> {target_layers}"
            )));
        }
        let extra = target_layers - src_layers;
        let mut layer_map = Vec::with_capacity(target_layers);
        let mut inserted = 0usize;
        for s in 0..src_layers {
            layer_map.push(DusLayerSource::CopyFrom { src_idx: s });
            // Spread `extra` zero-init layers evenly across `0..src_layers`.
            let desired_total_inserted = ((s + 1) * extra) / src_layers;
            while inserted < desired_total_inserted {
                layer_map.push(DusLayerSource::ZeroInitResidual {
                    copy_from: s,
                    zero_projections: default_zero_projections(),
                });
                inserted += 1;
            }
        }
        Ok(Self {
            layer_map,
            layer_prefix: default_layer_prefix(),
            verify_step0_identity: true,
        })
    }

    /// Validates `layer_map` against `src_num_layers`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on empty map or out-of-bounds source indices.
    pub fn validate(&self, src_num_layers: usize) -> Result<()> {
        if self.layer_map.is_empty() {
            return Err(LmTrainError::Config(
                "DusSpec layer_map cannot be empty".to_owned(),
            ));
        }
        if self.layer_prefix.is_empty() {
            return Err(LmTrainError::Config(
                "DusSpec layer_prefix cannot be empty".to_owned(),
            ));
        }
        for (dst, src) in self.layer_map.iter().enumerate() {
            let src_idx = match src {
                DusLayerSource::CopyFrom { src_idx } => *src_idx,
                DusLayerSource::ZeroInitResidual { copy_from, .. } => *copy_from,
            };
            if src_idx >= src_num_layers {
                return Err(LmTrainError::Config(format!(
                    "DusSpec target layer {dst} references src_idx={src_idx} >= \
                     src_num_layers={src_num_layers}"
                )));
            }
        }
        Ok(())
    }
}

/// Summary returned by [`apply_dus_to_safetensors`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DusReport {
    /// Original layer count.
    pub src_num_layers: usize,
    /// Expanded layer count.
    pub dst_num_layers: usize,
    /// Number of newly zero-initialized residual layers.
    pub zero_init_layers: usize,
    /// Total tensors written to output checkpoint.
    pub total_tensors: usize,
    /// Number of safetensors shards written.
    pub shards_written: usize,
}

fn parse_layer_tensor<'a>(name: &'a str, prefix: &str) -> Option<(usize, &'a str)> {
    let rest = name.strip_prefix(prefix)?;
    let dot = rest.find('.')?;
    let idx: usize = rest[..dot].parse().ok()?;
    Some((idx, &rest[dot + 1..]))
}

fn should_zero_projection(suffix: &str, zero_projs: &[String]) -> bool {
    for proj in zero_projs {
        // Match `.o_proj.weight`, `.o_proj.bias`, or exact `o_proj.weight`.
        if suffix == proj
            || suffix.starts_with(&format!("{proj}."))
            || suffix.contains(&format!(".{proj}."))
            || suffix.ends_with(&format!(".{proj}"))
        {
            return true;
        }
    }
    false
}

/// Expands a HuggingFace Safetensors checkpoint directory according to `spec`, writing an atomic
/// expanded checkpoint (updating `config.json`'s `num_hidden_layers` and sharding cleanly when
/// exceeding `4 GiB` per shard).
///
/// # Errors
/// Propagates filesystem, JSON, validation, or safetensors serialization errors.
#[allow(clippy::disallowed_methods)]
pub fn apply_dus_to_safetensors(
    base_model_dir: &Path,
    out_dir: &Path,
    spec: &DusSpec,
) -> Result<DusReport> {
    let cfg_path = base_model_dir.join("config.json");
    let mut cfg_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)
        .map_err(|e| LmTrainError::Config(format!("invalid base config.json: {e}")))?;
    let src_num_layers = cfg_val
        .get("num_hidden_layers")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            LmTrainError::Config("base config.json missing num_hidden_layers".to_owned())
        })? as usize;
    spec.validate(src_num_layers)?;

    // Discover source safetensors shard(s) via RFC-159 CheckpointRoot + ShardIndex.
    let (shard_files, _) = crate::merge::discover_base_shards(base_model_dir)?;

    type TensorRecord = (String, StDtype, Vec<usize>, Vec<u8>);
    // Load source tensors: non-layer tensors pass through; layer tensors index by `src_idx`.
    let mut passthrough: Vec<TensorRecord> = Vec::new();
    let mut by_layer: BTreeMap<usize, Vec<TensorRecord>> = BTreeMap::new();
    for shard in &shard_files {
        let bytes = std::fs::read(base_model_dir.join(shard))?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| LmTrainError::Weight {
            name: shard.clone(),
            reason: e.to_string(),
        })?;
        for (name, view) in st.tensors() {
            let dtype = view.dtype();
            let shape = view.shape().to_vec();
            let data = view.data().to_vec();
            if let Some((layer_idx, suffix)) = parse_layer_tensor(&name, &spec.layer_prefix) {
                by_layer.entry(layer_idx).or_default().push((
                    suffix.to_owned(),
                    dtype,
                    shape,
                    data,
                ));
            } else {
                passthrough.push((name, dtype, shape, data));
            }
        }
    }

    // Build expanded tensor stream.
    let mut expanded: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = passthrough;
    let mut zero_init_layers = 0usize;
    for (dst_idx, rule) in spec.layer_map.iter().enumerate() {
        let (src_idx, zero_projs) = match rule {
            DusLayerSource::CopyFrom { src_idx } => (*src_idx, None),
            DusLayerSource::ZeroInitResidual {
                copy_from,
                zero_projections,
            } => {
                zero_init_layers += 1;
                (*copy_from, Some(zero_projections.as_slice()))
            }
        };
        let src_tensors = by_layer.get(&src_idx).ok_or_else(|| {
            LmTrainError::Config(format!(
                "base checkpoint has no tensors under '{}{src_idx}.*'",
                spec.layer_prefix
            ))
        })?;
        for (suffix, dtype, shape, data) in src_tensors {
            let dst_name = format!("{}{dst_idx}.{suffix}", spec.layer_prefix);
            let out_data = if let Some(projs) = zero_projs
                && should_zero_projection(suffix, projs)
            {
                vec![0u8; data.len()]
            } else {
                data.clone()
            };
            expanded.push((dst_name, *dtype, shape.clone(), out_data));
        }
    }

    // Update `num_hidden_layers` in config.json.
    if let Some(obj) = cfg_val.as_object_mut() {
        obj.insert(
            "num_hidden_layers".to_owned(),
            serde_json::Value::from(spec.layer_map.len() as u64),
        );
        // If `layer_types` exists (e.g., hybrid sliding/full attention), remap it identically.
        if let Some(serde_json::Value::Array(orig_types)) = obj.get("layer_types").cloned()
            && orig_types.len() == src_num_layers
        {
            let new_types: Vec<serde_json::Value> = spec
                .layer_map
                .iter()
                .map(|r| {
                    let s = match r {
                        DusLayerSource::CopyFrom { src_idx } => *src_idx,
                        DusLayerSource::ZeroInitResidual { copy_from, .. } => *copy_from,
                    };
                    orig_types[s].clone()
                })
                .collect();
            obj.insert(
                "layer_types".to_owned(),
                serde_json::Value::Array(new_types),
            );
        }
    }

    // Write expanded checkpoint atomically, sharding at 4 GiB if needed.
    let max_shard_bytes: usize = 4 * 1024 * 1024 * 1024;
    let total_tensors = expanded.len();
    let mut shards_written = 0usize;
    write_atomic_dir_with(out_dir, |stage| {
        let total_bytes: usize = expanded.iter().map(|(_, _, _, d)| d.len()).sum();
        if total_bytes <= max_shard_bytes {
            let mut views = Vec::with_capacity(expanded.len());
            for (name, dtype, shape, data) in &expanded {
                let tv = TensorView::new(*dtype, shape.clone(), data).map_err(|e| {
                    LmTrainError::Weight {
                        name: name.clone(),
                        reason: e.to_string(),
                    }
                })?;
                views.push((name.as_str(), tv));
            }
            let encoded =
                safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
                    name: "model.safetensors".to_owned(),
                    reason: e.to_string(),
                })?;
            std::fs::write(stage.join("model.safetensors"), encoded)?;
            shards_written = 1;
        } else {
            let mut chunks: Vec<Vec<usize>> = vec![Vec::new()];
            let mut cur_bytes = 0usize;
            for (idx, (_, _, _, d)) in expanded.iter().enumerate() {
                if cur_bytes > 0 && cur_bytes + d.len() > max_shard_bytes {
                    chunks.push(Vec::new());
                    cur_bytes = 0;
                }
                if let Some(last) = chunks.last_mut() {
                    last.push(idx);
                }
                cur_bytes += d.len();
            }
            let n_shards = chunks.len();
            let mut weight_map = BTreeMap::new();
            for (si, idxs) in chunks.iter().enumerate() {
                let fname = format!("model-{:05}-of-{:05}.safetensors", si + 1, n_shards);
                let mut views = Vec::with_capacity(idxs.len());
                for &i in idxs {
                    let (name, dtype, shape, data) = &expanded[i];
                    let tv = TensorView::new(*dtype, shape.clone(), data).map_err(|e| {
                        LmTrainError::Weight {
                            name: name.clone(),
                            reason: e.to_string(),
                        }
                    })?;
                    views.push((name.as_str(), tv));
                    weight_map.insert(name.clone(), fname.clone());
                }
                let encoded =
                    safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
                        name: fname.clone(),
                        reason: e.to_string(),
                    })?;
                std::fs::write(stage.join(&fname), encoded)?;
            }
            let index = serde_json::json!({
                "metadata": { "total_size": total_bytes },
                "weight_map": weight_map,
            });
            std::fs::write(
                stage.join("model.safetensors.index.json"),
                serde_json::to_vec_pretty(&index)?,
            )?;
            shards_written = n_shards;
        }

        std::fs::write(
            stage.join("config.json"),
            serde_json::to_vec_pretty(&cfg_val)?,
        )?;
        for &meta_name in METADATA_FILES {
            let src = base_model_dir.join(meta_name);
            if src.is_file() {
                std::fs::copy(&src, stage.join(meta_name))?;
            }
        }
        Ok(())
    })?;

    Ok(DusReport {
        src_num_layers,
        dst_num_layers: spec.layer_map.len(),
        zero_init_layers,
        total_tensors,
        shards_written,
    })
}

/// Step-0 identity gate (`clade:DES-545` §4.2): verifies that a Zero-Init DUS checkpoint produces
/// matching per-token NLL / log-probabilities against the original base checkpoint on `probe_ids`
/// (`max_abs_diff <= tolerance`, recommended `1e-3` for BF16).
///
/// # Errors
/// Returns [`LmTrainError::Config`] if the expanded checkpoint diverges beyond `tolerance`.
pub fn verify_dus_step0_identity<B: Backend + tensa_ops::TrainBackend>(
    dev: std::sync::Arc<B>,
    base_dir: &Path,
    expanded_dir: &Path,
    probe_ids: &[u32],
    tolerance: f32,
) -> Result<f32> {
    if probe_ids.len() < 2 {
        return Err(LmTrainError::Config(
            "verify_dus_step0_identity requires at least 2 probe token ids".to_owned(),
        ));
    }
    let targets: Vec<u32> = probe_ids
        .iter()
        .skip(1)
        .copied()
        .chain(std::iter::once(tensa_ops::CCE_IGNORE_INDEX))
        .collect();
    let ex = CausalExample {
        input_ids: probe_ids.to_vec(),
        targets,
    };
    let base_model = CausalLmModel::load_with_quant(dev.clone(), base_dir, BaseQuantMode::Bf16)?;
    let exp_model = CausalLmModel::load_with_quant(dev, expanded_dir, BaseQuantMode::Bf16)?;
    let mut base_tr = CausalLoraTrainer::new(
        std::sync::Arc::new(base_model),
        crate::lora::CausalLoraConfig::default(),
    )?;
    let mut exp_tr = CausalLoraTrainer::new(
        std::sync::Arc::new(exp_model),
        crate::lora::CausalLoraConfig::default(),
    )?;
    let base_out = base_tr.forward_logprobs(&ex, false)?;
    let exp_out = exp_tr.forward_logprobs(&ex, false)?;
    let mut diff = 0.0_f32;
    for (idx, &tgt) in ex.targets.iter().enumerate() {
        if tgt == tensa_ops::CCE_IGNORE_INDEX {
            continue;
        }
        let d = (base_out.logprobs[idx] - exp_out.logprobs[idx]).abs();
        if !d.is_finite() {
            diff = f32::INFINITY;
            break;
        }
        diff = diff.max(d);
    }
    if diff > tolerance || !diff.is_finite() {
        return Err(LmTrainError::Config(format!(
            "DUS Step-0 identity check failed: base_nll={:.6}, expanded_nll={:.6}, \
             max_abs_logprob_diff={diff:.6} > tol={tolerance}",
            base_out.mean_nll, exp_out.mean_nll
        )));
    }
    Ok(diff)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use half::bf16;

    use super::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect()
    }

    #[test]
    fn test_should_apply_zero_init_dus_and_update_config() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let base = tmp.path().join("base");
        let out = tmp.path().join("dus");
        std::fs::create_dir_all(&base)?;

        let w = bf16_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let mut views = BTreeMap::new();
        views.insert(
            "model.embed_tokens.weight".to_owned(),
            TensorView::new(StDtype::BF16, vec![2, 2], &w)
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
        );
        for l in 0..2 {
            views.insert(
                format!("model.layers.{l}.self_attn.q_proj.weight"),
                TensorView::new(StDtype::BF16, vec![2, 2], &w)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?,
            );
            views.insert(
                format!("model.layers.{l}.self_attn.o_proj.weight"),
                TensorView::new(StDtype::BF16, vec![2, 2], &w)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?,
            );
            views.insert(
                format!("model.layers.{l}.mlp.down_proj.weight"),
                TensorView::new(StDtype::BF16, vec![2, 2], &w)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?,
            );
        }
        let st = safetensors::serialize(&views, None)
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        std::fs::write(base.join("model.safetensors"), st)?;
        std::fs::write(
            base.join("config.json"),
            r#"{"model_type":"qwen2","num_hidden_layers":2,"layer_types":["full","sliding"]}"#,
        )?;

        let spec = DusSpec::interleaved_zero_init(2, 4)?;
        let report = apply_dus_to_safetensors(&base, &out, &spec)?;
        assert_eq!(report.src_num_layers, 2);
        assert_eq!(report.dst_num_layers, 4);
        assert_eq!(report.zero_init_layers, 2);

        let new_cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("config.json"))?)?;
        assert_eq!(new_cfg["num_hidden_layers"], 4);

        let bytes = std::fs::read(out.join("model.safetensors"))?;
        let parsed =
            SafeTensors::deserialize(&bytes).map_err(|e| LmTrainError::Config(e.to_string()))?;
        // Layer 1 is a ZeroInitResidual copy of src layer 0: o_proj & down_proj must be all zeros,
        // while q_proj stays preserved.
        let o1 = parsed
            .tensor("model.layers.1.self_attn.o_proj.weight")
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        assert!(o1.data().iter().all(|&b| b == 0));
        let d1 = parsed
            .tensor("model.layers.1.mlp.down_proj.weight")
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        assert!(d1.data().iter().all(|&b| b == 0));
        let q1 = parsed
            .tensor("model.layers.1.self_attn.q_proj.weight")
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        assert_eq!(q1.data(), w.as_slice());
        Ok(())
    }
}
