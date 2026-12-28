//! Streaming multi-checkpoint weight merging (`Model Soup`, `TIES`, `DARE`) (`clade:DES-545`
//! §4.2, `clade:PLAN-125` PR-2.1).
//!
//! Operates shard-by-shard in FP32 with zero GPU VRAM requirement, preserving original tensor
//! dtypes (`BF16`/`F16`/`F32`) and writing output directories atomically via [`write_atomic_dir`].
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};

use crate::{
    checkpoint::write_atomic_dir_with,
    error::{LmTrainError, Result},
};

const METADATA_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
];

/// Report returned by [`merge_model_soup`], [`merge_ties`], and [`merge_dare`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnsembleMergeReport {
    /// Merge algorithm (`soup` | `ties` | `dare`).
    pub method: String,
    /// Number of input checkpoints merged.
    pub checkpoints_merged: usize,
    /// Number of safetensors shards written.
    pub shards_written: usize,
    /// Total tensors written across all shards.
    pub total_tensors: usize,
    /// Total serialized bytes written.
    pub total_bytes: u64,
}

/// Configuration for `TIES-Merging` (Yadav et al., 2023).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TiesConfig {
    /// Fraction of largest-magnitude task-vector entries kept per tensor (`0.0 < density <= 1.0`,
    /// e.g. `0.2` keeps top 20%).
    pub density: f32,
    /// Per-checkpoint scaling weights (same length as `checkpoints`).
    pub weights: Vec<f32>,
    /// Global scaling multiplier applied to the elected disjoint mean before adding to base.
    pub lambda: f32,
}

/// Configuration for `DARE` (Drop And REscale, Yu et al., 2024).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DareConfig {
    /// Drop probability `p ∈ [0.0, 1.0)` (kept entries are rescaled by `1 / (1 - p)`).
    pub drop_rate: f32,
    /// Per-checkpoint linear weights (same length as `checkpoints`).
    pub weights: Vec<f32>,
    /// Deterministic PRNG seed for reproducible Bernoulli drop masks.
    pub seed: u64,
}

fn discover_shards(dir: &Path) -> Result<(Vec<String>, Option<Vec<u8>>)> {
    crate::merge::discover_base_shards(dir)
}

/// Builds a map from tensor name -> shard path inside `dir`.
#[allow(clippy::disallowed_methods)]
fn index_checkpoint_tensors(dir: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let (shards, _) = discover_shards(dir)?;
    let mut map = BTreeMap::new();
    for s in shards {
        let p = dir.join(&s);
        let bytes = std::fs::read(&p)?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| LmTrainError::Weight {
            name: s,
            reason: e.to_string(),
        })?;
        for name in st.names() {
            map.insert((*name).to_owned(), p.clone());
        }
    }
    Ok(map)
}

fn decode_view_f32(view: &TensorView<'_>, name: &str) -> Result<Vec<f32>> {
    match view.dtype() {
        StDtype::BF16 => Ok(view
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect()),
        StDtype::F16 => Ok(view
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()),
        StDtype::F32 => Ok(view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        other => Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported merge dtype {other:?}"),
        }),
    }
}

fn encode_f32(vals: &[f32], dtype: StDtype, name: &str) -> Result<Vec<u8>> {
    match dtype {
        StDtype::BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        StDtype::F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        StDtype::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("cannot encode merged dtype {other:?}"),
        }),
    }
}

/// Loads one tensor's FP32 values from a checkpoint directory using a simple per-shard byte cache.
#[allow(clippy::disallowed_methods)]
fn load_tensor_f32(
    index: &BTreeMap<String, PathBuf>,
    cache: &mut BTreeMap<PathBuf, Vec<u8>>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let path = index.get(name).ok_or_else(|| LmTrainError::Weight {
        name: name.to_owned(),
        reason: "missing tensor in checkpoint during merge".to_owned(),
    })?;
    if !cache.contains_key(path) {
        let bytes = std::fs::read(path)?;
        cache.insert(path.clone(), bytes);
    }
    let bytes = &cache[path];
    let st = SafeTensors::deserialize(bytes).map_err(|e| LmTrainError::Weight {
        name: name.to_owned(),
        reason: e.to_string(),
    })?;
    let view = st.tensor(name).map_err(|e| LmTrainError::Weight {
        name: name.to_owned(),
        reason: e.to_string(),
    })?;
    if view.shape() != expected_shape {
        return Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!(
                "shape mismatch across checkpoints: expected {expected_shape:?}, got {:?}",
                view.shape()
            ),
        });
    }
    decode_view_f32(&view, name)
}

#[allow(clippy::disallowed_methods)]
fn stream_merge_checkpoints(
    method: &str,
    template_dir: &Path,
    checkpoints: &[&Path],
    out_dir: &Path,
    mut merge_fn: impl FnMut(&str, &[f32], &[Vec<f32>]) -> Result<Vec<f32>>,
) -> Result<EnsembleMergeReport> {
    if checkpoints.is_empty() {
        return Err(LmTrainError::Config(
            "ensemble merge requires at least one checkpoint".to_owned(),
        ));
    }
    let (shards, idx_bytes) = discover_shards(template_dir)?;
    let ckpt_indices: Vec<BTreeMap<String, PathBuf>> = checkpoints
        .iter()
        .map(|p| index_checkpoint_tensors(p))
        .collect::<Result<_>>()?;

    let mut total_tensors = 0usize;
    let mut total_bytes = 0u64;
    let shards_written = shards.len();

    write_atomic_dir_with(out_dir, |stage| {
        for shard in &shards {
            let tpl_bytes = std::fs::read(template_dir.join(shard))?;
            let tpl_st =
                SafeTensors::deserialize(&tpl_bytes).map_err(|e| LmTrainError::Weight {
                    name: shard.clone(),
                    reason: e.to_string(),
                })?;
            let mut shard_caches: Vec<BTreeMap<PathBuf, Vec<u8>>> =
                (0..checkpoints.len()).map(|_| BTreeMap::new()).collect();

            let mut out_entries: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
            for (name, view) in tpl_st.tensors() {
                let dtype = view.dtype();
                let shape = view.shape().to_vec();
                let encoded_data = if matches!(dtype, StDtype::BF16 | StDtype::F16 | StDtype::F32) {
                    let base_vals = decode_view_f32(&view, &name)?;
                    let mut ckpt_vals = Vec::with_capacity(checkpoints.len());
                    for (ci, idx_map) in ckpt_indices.iter().enumerate() {
                        ckpt_vals.push(load_tensor_f32(
                            idx_map,
                            &mut shard_caches[ci],
                            &name,
                            &shape,
                        )?);
                    }
                    let merged = merge_fn(&name, &base_vals, &ckpt_vals)?;
                    encode_f32(&merged, dtype, &name)?
                } else {
                    view.data().to_vec()
                };
                out_entries.push((name, dtype, shape, encoded_data));
            }

            let mut views = Vec::with_capacity(out_entries.len());
            for (name, dtype, shape, data) in &out_entries {
                let tv = TensorView::new(*dtype, shape.clone(), data).map_err(|e| {
                    LmTrainError::Weight {
                        name: name.clone(),
                        reason: e.to_string(),
                    }
                })?;
                views.push((name.as_str(), tv));
            }
            let ser = safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
                name: shard.clone(),
                reason: e.to_string(),
            })?;
            total_tensors += out_entries.len();
            total_bytes += ser.len() as u64;
            std::fs::write(stage.join(shard), ser)?;
        }

        if let Some(ref idx) = idx_bytes {
            std::fs::write(stage.join("model.safetensors.index.json"), idx)?;
        }
        for &meta in METADATA_FILES {
            let src = template_dir.join(meta);
            if src.is_file() {
                std::fs::copy(&src, stage.join(meta))?;
            }
        }
        Ok(())
    })?;

    Ok(EnsembleMergeReport {
        method: method.to_owned(),
        checkpoints_merged: checkpoints.len(),
        shards_written,
        total_tensors,
        total_bytes,
    })
}

/// Linear **Model Soup** merging: `theta_out = sum_i (w_i * theta_i) / sum_i w_i` (when
/// `normalize_weights = true`, else raw linear combination `sum_i w_i * theta_i`).
///
/// # Errors
/// Returns [`LmTrainError::Config`] on mismatched lengths, non-finite weights, or I/O errors.
pub fn merge_model_soup(
    checkpoints: &[&Path],
    weights: &[f32],
    normalize_weights: bool,
    out_dir: &Path,
) -> Result<EnsembleMergeReport> {
    if checkpoints.is_empty() || checkpoints.len() != weights.len() {
        return Err(LmTrainError::Config(
            "merge_model_soup requires non-empty checkpoints matching weights length".to_owned(),
        ));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(LmTrainError::Config(
            "merge_model_soup weights must be finite".to_owned(),
        ));
    }
    let eff_weights: Vec<f32> = if normalize_weights {
        let sum: f32 = weights.iter().sum();
        if sum.abs() < 1e-12 {
            return Err(LmTrainError::Config(
                "merge_model_soup normalized weight sum cannot be zero".to_owned(),
            ));
        }
        weights.iter().map(|&w| w / sum).collect()
    } else {
        weights.to_vec()
    };

    stream_merge_checkpoints(
        "soup",
        checkpoints[0],
        checkpoints,
        out_dir,
        |_, _, ckpts| {
            let n = ckpts[0].len();
            let mut acc = vec![0.0_f32; n];
            for (ci, vals) in ckpts.iter().enumerate() {
                let w = eff_weights[ci];
                for (o, &v) in acc.iter_mut().zip(vals.iter()) {
                    *o = w.mul_add(v, *o);
                }
            }
            Ok(acc)
        },
    )
}

/// **TIES-Merging** (Trim, Elect Sign, Disjoint Merge) relative to `base_dir`:
/// 1. Compute task vectors `tau_k = theta_k - theta_base`.
/// 2. Trim each `tau_k` to its top-`density` fraction by magnitude.
/// 3. Elect aggregate sign per coordinate by `sign(sum_k w_k * tau_k)`.
/// 4. Disjoint average only trimmed task vectors agreeing with the elected sign, then apply
///    `theta_base + lambda * elected_mean`.
///
/// # Errors
/// Propagates validation or I/O errors.
pub fn merge_ties(
    base_dir: &Path,
    checkpoints: &[&Path],
    cfg: &TiesConfig,
    out_dir: &Path,
) -> Result<EnsembleMergeReport> {
    if checkpoints.is_empty() || checkpoints.len() != cfg.weights.len() {
        return Err(LmTrainError::Config(
            "merge_ties requires non-empty checkpoints matching cfg.weights length".to_owned(),
        ));
    }
    if !(0.0 < cfg.density && cfg.density <= 1.0) || !cfg.lambda.is_finite() {
        return Err(LmTrainError::Config(format!(
            "merge_ties requires 0 < density <= 1 and finite lambda, got density={}, lambda={}",
            cfg.density, cfg.lambda
        )));
    }
    if cfg.weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(LmTrainError::Config(
            "merge_ties requires finite non-negative weights".to_owned(),
        ));
    }
    stream_merge_checkpoints("ties", base_dir, checkpoints, out_dir, |_, base, ckpts| {
        let n = base.len();
        let mut trimmed: Vec<Vec<f32>> = Vec::with_capacity(ckpts.len());
        for vals in ckpts {
            let mut tau: Vec<f32> = vals.iter().zip(base.iter()).map(|(&c, &b)| c - b).collect();
            if cfg.density < 1.0 && n > 0 {
                let mut mags: Vec<f32> = tau.iter().map(|v| v.abs()).collect();
                let keep = ((n as f64) * f64::from(cfg.density)).ceil() as usize;
                let drop_idx = n.saturating_sub(keep.clamp(1, n));
                let (_, thresh, _) = mags.select_nth_unstable_by(drop_idx, |a, b| a.total_cmp(b));
                let t_val = *thresh;
                for v in &mut tau {
                    if v.abs() < t_val {
                        *v = 0.0;
                    }
                }
            }
            trimmed.push(tau);
        }

        let mut out = base.to_vec();
        for i in 0..n {
            let mut signed_mass = 0.0_f32;
            for (k, tau) in trimmed.iter().enumerate() {
                signed_mass += cfg.weights[k] * tau[i];
            }
            if signed_mass == 0.0 {
                continue;
            }
            let elected_pos = signed_mass > 0.0;
            let mut num = 0.0_f32;
            let mut den = 0.0_f32;
            for (k, tau) in trimmed.iter().enumerate() {
                let v = tau[i];
                if (elected_pos && v > 0.0) || (!elected_pos && v < 0.0) {
                    let w = cfg.weights[k].abs();
                    num += w * v;
                    den += w;
                }
            }
            if den > 0.0 {
                out[i] += cfg.lambda * (num / den);
            }
        }
        Ok(out)
    })
}

/// **DARE** (Drop And REscale) merging relative to `base_dir`:
/// Drops each task-vector coordinate independently with probability `drop_rate` using a
/// deterministic SplitMix64 PRNG seeded by `(cfg.seed, tensor_name, ckpt_idx)`, rescales kept
/// deltas by `1 / (1 - drop_rate)`, and combines with `cfg.weights`.
///
/// # Errors
/// Propagates validation or I/O errors.
pub fn merge_dare(
    base_dir: &Path,
    checkpoints: &[&Path],
    cfg: &DareConfig,
    out_dir: &Path,
) -> Result<EnsembleMergeReport> {
    if checkpoints.is_empty() || checkpoints.len() != cfg.weights.len() {
        return Err(LmTrainError::Config(
            "merge_dare requires non-empty checkpoints matching cfg.weights length".to_owned(),
        ));
    }
    if !(0.0..1.0).contains(&cfg.drop_rate) {
        return Err(LmTrainError::Config(format!(
            "merge_dare requires drop_rate in [0, 1), got {}",
            cfg.drop_rate
        )));
    }
    if cfg.weights.iter().any(|w| !w.is_finite()) {
        return Err(LmTrainError::Config(
            "merge_dare requires finite weights".to_owned(),
        ));
    }
    let rescale = 1.0 / (1.0 - cfg.drop_rate);
    let drop_thresh = (f64::from(cfg.drop_rate) * (u64::MAX as f64)) as u64;

    stream_merge_checkpoints(
        "dare",
        base_dir,
        checkpoints,
        out_dir,
        |name, base, ckpts| {
            let n = base.len();
            let mut out = base.to_vec();
            let name_hash = blake3::hash(name.as_bytes());
            let name_seed = u64::from_le_bytes([
                name_hash.as_bytes()[0],
                name_hash.as_bytes()[1],
                name_hash.as_bytes()[2],
                name_hash.as_bytes()[3],
                name_hash.as_bytes()[4],
                name_hash.as_bytes()[5],
                name_hash.as_bytes()[6],
                name_hash.as_bytes()[7],
            ]);
            for (ci, vals) in ckpts.iter().enumerate() {
                let w = cfg.weights[ci];
                let mut rng_state = cfg
                    .seed
                    .wrapping_add(name_seed)
                    .wrapping_add((ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                for i in 0..n {
                    rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = rng_state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    if z >= drop_thresh {
                        let delta = vals[i] - base[i];
                        out[i] += w * delta * rescale;
                    }
                }
            }
            Ok(out)
        },
    )
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    fn write_ckpt(dir: &Path, vals: &[f32]) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut views = BTreeMap::new();
        views.insert(
            "model.layers.0.mlp.down_proj.weight".to_owned(),
            TensorView::new(StDtype::F32, vec![2, 2], &raw)
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
        );
        let ser = safetensors::serialize(&views, None)
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        std::fs::write(dir.join("model.safetensors"), ser)?;
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen2"}"#)?;
        Ok(())
    }

    fn read_w(dir: &Path) -> Result<Vec<f32>> {
        let bytes = std::fs::read(dir.join("model.safetensors"))?;
        let st =
            SafeTensors::deserialize(&bytes).map_err(|e| LmTrainError::Config(e.to_string()))?;
        let v = st
            .tensor("model.layers.0.mlp.down_proj.weight")
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        decode_view_f32(&v, "w")
    }

    #[test]
    fn test_should_merge_model_soup_ties_and_dare() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let base = tmp.path().join("base");
        let c1 = tmp.path().join("c1");
        let c2 = tmp.path().join("c2");
        write_ckpt(&base, &[1.0, 2.0, 3.0, 4.0])?;
        write_ckpt(&c1, &[2.0, 4.0, 3.0, 4.0])?;
        write_ckpt(&c2, &[4.0, 2.0, 5.0, 0.0])?;

        // Soup (0.25 * c1 + 0.75 * c2)
        let soup_out = tmp.path().join("soup");
        let rep = merge_model_soup(&[&c1, &c2], &[1.0, 3.0], true, &soup_out)?;
        assert_eq!(rep.method, "soup");
        let sw = read_w(&soup_out)?;
        assert!((sw[0] - 3.5).abs() < 1e-5);
        assert!((sw[1] - 2.5).abs() < 1e-5);
        assert!((sw[2] - 4.5).abs() < 1e-5);
        assert!((sw[3] - 1.0).abs() < 1e-5);

        // TIES (density=1.0, lambda=1.0)
        let ties_out = tmp.path().join("ties");
        let rep_t = merge_ties(
            &base,
            &[&c1, &c2],
            &TiesConfig {
                density: 1.0,
                weights: vec![1.0, 1.0],
                lambda: 1.0,
            },
            &ties_out,
        )?;
        assert_eq!(rep_t.method, "ties");
        let tw = read_w(&ties_out)?;
        // Coord 0: tau1=+1, tau2=+3 -> both positive -> mean +2 -> base 1+2 = 3.0
        assert!((tw[0] - 3.0).abs() < 1e-5);

        // DARE (drop_rate=0.0 => exact linear task-vector sum)
        let dare_out = tmp.path().join("dare");
        let rep_d = merge_dare(
            &base,
            &[&c1, &c2],
            &DareConfig {
                drop_rate: 0.0,
                weights: vec![0.5, 0.5],
                seed: 42,
            },
            &dare_out,
        )?;
        assert_eq!(rep_d.method, "dare");
        let dw = read_w(&dare_out)?;
        assert!((dw[0] - 3.0).abs() < 1e-5);
        Ok(())
    }
}
