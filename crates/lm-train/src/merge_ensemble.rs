//! Streaming multi-checkpoint weight merging (`Model Soup`, `TIES`, `DARE`, and
//! `Nullspace Orthogonal Grafting`) (`clade:DES-545` §4.2, `clade:PLAN-125` PR-2.1,
//! `clade:RES-316`).
//!
//! Operates shard-by-shard in FP32 with zero GPU VRAM requirement, preserving original tensor
//! dtypes (`BF16`/`F16`/`F32`) and writing output directories atomically via [`write_atomic_dir`].
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use faer::Mat;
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

/// Report returned by [`merge_model_soup`], [`merge_ties`], [`merge_dare`], and
/// [`merge_nullspace_graft`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnsembleMergeReport {
    /// Merge algorithm (`soup` | `ties` | `dare` | `nullspace-graft`).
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

/// Configuration for **Nullspace-Protected Orthogonal Grafting** (`clade:RES-316`).
///
/// Merges two specialist checkpoints (`primary` and `secondary`) trained from a common `base`
/// without destructive interference on the primary specialist's dominant input subspace:
/// - For 2D `[m, n]` and 3D `[b, m, n]` weight matrices, computes the top-`rank_k` right singular
///   vectors `V_k` of `delta_primary = primary - base` via deterministic randomized SVD (or exact
///   thin SVD for small matrices), projects `delta_secondary = secondary - base` onto the
///   orthogonal complement `I - V_k V_k^T`, and combines `base + primary_scale * delta_primary +
///   secondary_scale * delta_secondary_orth`.
/// - For 1D tensors and sensitive bus/router/norm/adapter parameters, applies Polyak EMA
///   `bus_ema_weight * primary + (1 - bus_ema_weight) * secondary`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NullspaceGraftConfig {
    /// Number of top right singular vectors of the primary delta protected (`>= 1`, default `16`).
    pub rank_k: usize,
    /// Randomized-SVD oversampling width (default `4`).
    pub oversample: usize,
    /// Number of subspace power iterations for randomized SVD (default `2`).
    pub niter: usize,
    /// Scale multiplier on the primary specialist delta (default `1.0`).
    pub primary_scale: f32,
    /// Scale multiplier on the nullspace-projected secondary specialist delta (default `1.0`).
    pub secondary_scale: f32,
    /// Polyak EMA primary weight for 1D / norm / router / adapter bus tensors in `[0.0, 1.0]`
    /// (default `0.75`).
    pub bus_ema_weight: f32,
    /// Deterministic PRNG seed for randomized-SVD Gaussian sketching (default `42`).
    pub seed: u64,
}

impl Default for NullspaceGraftConfig {
    fn default() -> Self {
        Self {
            rank_k: 16,
            oversample: 4,
            niter: 2,
            primary_scale: 1.0,
            secondary_scale: 1.0,
            bus_ema_weight: 0.75,
            seed: 42,
        }
    }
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
    mut merge_fn: impl FnMut(&str, &[usize], &[f32], &[Vec<f32>]) -> Result<Vec<f32>>,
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
                    let merged = merge_fn(&name, &shape, &base_vals, &ckpt_vals)?;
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
        |_, _, _, ckpts| {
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
    stream_merge_checkpoints(
        "ties",
        base_dir,
        checkpoints,
        out_dir,
        |_, _, base, ckpts| {
            let n = base.len();
            let mut trimmed: Vec<Vec<f32>> = Vec::with_capacity(ckpts.len());
            for vals in ckpts {
                let mut tau: Vec<f32> =
                    vals.iter().zip(base.iter()).map(|(&c, &b)| c - b).collect();
                if cfg.density < 1.0 && n > 0 {
                    let mut mags: Vec<f32> = tau.iter().map(|v| v.abs()).collect();
                    let keep = ((n as f64) * f64::from(cfg.density)).ceil() as usize;
                    let drop_idx = n.saturating_sub(keep.clamp(1, n));
                    let (_, thresh, _) =
                        mags.select_nth_unstable_by(drop_idx, |a, b| a.total_cmp(b));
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
        },
    )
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
        |name, _, base, ckpts| {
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

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic Box-Muller standard normal sample in FP32 driven by SplitMix64.
fn splitmix64_normal_f32(state: &mut u64) -> f32 {
    // Map u64 to (0, 1] using top 53 bits so ln(u1) is always finite.
    let u1_raw = (splitmix64_next(state) >> 11) as f64 / ((1_u64 << 53) as f64);
    let u2_raw = (splitmix64_next(state) >> 11) as f64 / ((1_u64 << 53) as f64);
    let u1 = u1_raw.max(1e-15);
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = std::f64::consts::TAU * u2_raw;
    (r * theta.cos()) as f32
}

/// Computes the top-`k` right singular vectors `V_k` (`[n, k_eff]`) of an `[m, n]` FP32 matrix
/// via exact thin SVD (when `k + oversample >= min(m, n)`) or Halko-Martinsson-Tropp randomized
/// SVD with `niter` subspace power iterations.
fn top_right_singular_vectors_2d(
    a: &Mat<f32>,
    k: usize,
    oversample: usize,
    niter: usize,
    seed: u64,
) -> Result<Option<Mat<f32>>> {
    let m = a.nrows();
    let n = a.ncols();
    let min_dim = m.min(n);
    if min_dim == 0 || k == 0 {
        return Ok(None);
    }
    let mut frob_sq = 0.0_f64;
    for r in 0..m {
        for c in 0..n {
            let v = f64::from(a[(r, c)]);
            frob_sq += v * v;
        }
    }
    if frob_sq.sqrt() <= 1e-10 {
        return Ok(None);
    }

    let q_dim = k.saturating_add(oversample).min(min_dim);
    let k_eff = k.min(q_dim);
    if q_dim >= min_dim {
        let svd = a.thin_svd().map_err(|err| LmTrainError::Weight {
            name: "nullspace_graft".to_owned(),
            reason: format!("thin SVD failed to converge: {err:?}"),
        })?;
        let v = svd.V();
        return Ok(Some(Mat::<f32>::from_fn(n, k_eff, |r, c| v[(r, c)])));
    }

    let mut rng = seed;
    let omega = Mat::<f32>::from_fn(m, q_dim, |_, _| splitmix64_normal_f32(&mut rng));
    let y0 = a.transpose() * &omega;
    let mut q_mat = y0.qr().compute_thin_Q();
    for _ in 0..niter {
        let z = a * &q_mat;
        let qz = z.qr().compute_thin_Q();
        let y = a.transpose() * &qz;
        q_mat = y.qr().compute_thin_Q();
    }
    let b_mat = a * &q_mat; // [m, q_dim]
    let svd = b_mat.thin_svd().map_err(|err| LmTrainError::Weight {
        name: "nullspace_graft".to_owned(),
        reason: format!("randomized thin SVD failed to converge: {err:?}"),
    })?;
    let v_b = svd.V(); // [q_dim, q_dim]
    let v_b_k = Mat::<f32>::from_fn(q_dim, k_eff, |r, c| v_b[(r, c)]);
    Ok(Some(&q_mat * &v_b_k))
}

/// Applies nullspace-protected orthogonal grafting to a single row-major 2D `[m, n]` matrix.
///
/// Computes `base + primary_scale * d_pri + secondary_scale * (d_sec - (d_sec @ V_k) @ V_k^T)`,
/// where `V_k` spans the top-`cfg.rank_k` right singular input subspace of `d_pri = pri - base`.
///
/// # Errors
/// Returns [`LmTrainError::Config`] on dimension mismatch or [`LmTrainError::Weight`] if SVD
/// fails to converge.
pub fn nullspace_orthogonal_graft_matrix(
    base: &[f32],
    primary: &[f32],
    secondary: &[f32],
    rows: usize,
    cols: usize,
    cfg: &NullspaceGraftConfig,
    seed: u64,
) -> Result<Vec<f32>> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| LmTrainError::Config(format!("matrix dimensions {rows}x{cols} overflow")))?;
    if base.len() != expected || primary.len() != expected || secondary.len() != expected {
        return Err(LmTrainError::Config(format!(
            "nullspace_orthogonal_graft_matrix length mismatch for {rows}x{cols}: base={}, \
             primary={}, secondary={}",
            base.len(),
            primary.len(),
            secondary.len()
        )));
    }
    let d_pri = Mat::<f32>::from_fn(rows, cols, |r, c| {
        let idx = r * cols + c;
        primary[idx] - base[idx]
    });
    let d_sec = Mat::<f32>::from_fn(rows, cols, |r, c| {
        let idx = r * cols + c;
        secondary[idx] - base[idx]
    });

    let d_sec_orth = if let Some(v_k) =
        top_right_singular_vectors_2d(&d_pri, cfg.rank_k, cfg.oversample, cfg.niter, seed)?
    {
        let coeff = &d_sec * &v_k; // [rows, k_eff]
        let proj = &coeff * v_k.transpose(); // [rows, cols]
        Mat::<f32>::from_fn(rows, cols, |r, c| d_sec[(r, c)] - proj[(r, c)])
    } else {
        d_sec
    };

    let mut out = Vec::with_capacity(expected);
    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            out.push(
                base[idx]
                    + cfg.primary_scale * d_pri[(r, c)]
                    + cfg.secondary_scale * d_sec_orth[(r, c)],
            );
        }
    }
    Ok(out)
}

fn is_bus_or_sensitive_tensor(name: &str, shape: &[usize]) -> bool {
    if shape.len() < 2 {
        return true;
    }
    let lname = name.to_ascii_lowercase();
    lname.contains("norm")
        || lname.contains("router")
        || lname.contains(".gate.")
        || lname.ends_with("gate.weight")
        || lname.contains("shared_expert_gate")
        || lname.contains("linear_attn")
        || lname.contains("adapter.")
        || lname.contains("blend_params")
}

/// **Nullspace-Protected Orthogonal Grafting** (`clade:RES-316`): merges a `primary` and
/// `secondary` specialist checkpoint trained from a common `base_dir` while projecting
/// `secondary`'s weight deltas onto the orthogonal complement of `primary`'s top-`rank_k` right
/// singular subspace, and blending 1D/norm/router/bus tensors via Polyak EMA.
///
/// # Errors
/// Propagates validation, SVD, or I/O errors.
pub fn merge_nullspace_graft(
    base_dir: &Path,
    primary_dir: &Path,
    secondary_dir: &Path,
    cfg: &NullspaceGraftConfig,
    out_dir: &Path,
) -> Result<EnsembleMergeReport> {
    if cfg.rank_k == 0 {
        return Err(LmTrainError::Config(
            "merge_nullspace_graft requires rank_k >= 1".to_owned(),
        ));
    }
    if !cfg.primary_scale.is_finite() || !cfg.secondary_scale.is_finite() {
        return Err(LmTrainError::Config(
            "merge_nullspace_graft requires finite primary_scale and secondary_scale".to_owned(),
        ));
    }
    if !cfg.bus_ema_weight.is_finite() || !(0.0..=1.0).contains(&cfg.bus_ema_weight) {
        return Err(LmTrainError::Config(format!(
            "merge_nullspace_graft requires bus_ema_weight in [0, 1], got {}",
            cfg.bus_ema_weight
        )));
    }

    let checkpoints = [primary_dir, secondary_dir];
    stream_merge_checkpoints(
        "nullspace-graft",
        base_dir,
        &checkpoints,
        out_dir,
        |name, shape, base, ckpts| {
            let pri = &ckpts[0];
            let sec = &ckpts[1];
            if is_bus_or_sensitive_tensor(name, shape) {
                let w_p = cfg.bus_ema_weight;
                let w_s = 1.0 - w_p;
                return Ok(pri
                    .iter()
                    .zip(sec.iter())
                    .map(|(&p, &s)| w_p.mul_add(p, w_s * s))
                    .collect());
            }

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
            let base_seed = cfg.seed.wrapping_add(name_seed);

            match *shape {
                [m, n] => nullspace_orthogonal_graft_matrix(base, pri, sec, m, n, cfg, base_seed),
                [b, m, n] => {
                    let stride = m.checked_mul(n).ok_or_else(|| {
                        LmTrainError::Config(format!("3D tensor {name} shape {shape:?} overflow"))
                    })?;
                    let mut out = Vec::with_capacity(base.len());
                    for bi in 0..b {
                        let start = bi * stride;
                        let end = start + stride;
                        let slice_seed =
                            base_seed.wrapping_add((bi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        let grafted = nullspace_orthogonal_graft_matrix(
                            &base[start..end],
                            &pri[start..end],
                            &sec[start..end],
                            m,
                            n,
                            cfg,
                            slice_seed,
                        )?;
                        out.extend_from_slice(&grafted);
                    }
                    Ok(out)
                }
                _ => Ok(base
                    .iter()
                    .zip(pri.iter())
                    .zip(sec.iter())
                    .map(|((&b, &p), &s)| {
                        b + cfg.primary_scale * (p - b) + cfg.secondary_scale * (s - b)
                    })
                    .collect()),
            }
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

    #[test]
    fn test_should_nullspace_graft_protect_primary_subspace_and_ema_bus() -> Result<()> {
        // Construct a 4x4 weight where primary delta acts strictly on input basis e_0 (rank-1)
        // and secondary delta has both a conflicting component along e_0 and an orthogonal
        // component along e_2.
        let base = vec![0.0_f32; 16];
        let mut pri = vec![0.0_f32; 16];
        let mut sec = vec![0.0_f32; 16];
        // d_pri = [[2, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]] => V_1 = e_0
        pri[0] = 2.0;
        pri[4] = 1.0;
        // d_sec = [[-5, 0, 3, 0], [4, 0, 2, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
        sec[0] = -5.0;
        sec[2] = 3.0;
        sec[4] = 4.0;
        sec[6] = 2.0;
        sec[10] = 1.0;

        let cfg = NullspaceGraftConfig {
            rank_k: 1,
            oversample: 0,
            niter: 2,
            primary_scale: 1.0,
            secondary_scale: 1.0,
            bus_ema_weight: 0.75,
            seed: 42,
        };
        let merged = nullspace_orthogonal_graft_matrix(&base, &pri, &sec, 4, 4, &cfg, 42)?;
        // Column 0 (protected primary input subspace) must keep primary untouched (sec col 0
        // zeroed)
        assert!((merged[0] - 2.0).abs() < 1e-4, "col0 row0={}", merged[0]);
        assert!((merged[4] - 1.0).abs() < 1e-4, "col0 row1={}", merged[4]);
        // Column 2 (orthogonal to e_0) must retain secondary delta in full
        assert!((merged[2] - 3.0).abs() < 1e-4, "col2 row0={}", merged[2]);
        assert!((merged[6] - 2.0).abs() < 1e-4, "col2 row1={}", merged[6]);
        assert!((merged[10] - 1.0).abs() < 1e-4, "col2 row2={}", merged[10]);

        // Exercise randomized SVD path (q_dim = 2 + 2 = 4 < min(12, 12) = 12)
        let (m, n) = (12, 12);
        let b12 = vec![0.0_f32; m * n];
        let mut p12 = vec![0.0_f32; m * n];
        let mut s12 = vec![0.0_f32; m * n];
        for r in 0..m {
            // Primary modifies columns 0 and 1
            p12[r * n] = (r + 1) as f32;
            p12[r * n + 1] = ((r % 3) as f32) - 1.0;
            // Secondary modifies column 0 (conflict) and column 7 (orthogonal)
            s12[r * n] = -10.0;
            s12[r * n + 7] = 2.5;
        }
        let rcfg = NullspaceGraftConfig {
            rank_k: 2,
            oversample: 2,
            niter: 2,
            ..NullspaceGraftConfig::default()
        };
        let m12 = nullspace_orthogonal_graft_matrix(&b12, &p12, &s12, m, n, &rcfg, 7)?;
        for r in 0..m {
            assert!(
                (m12[r * n] - p12[r * n]).abs() < 1e-3,
                "randomized SVD failed to protect col0 at row {r}: got {}, expected {}",
                m12[r * n],
                p12[r * n]
            );
            assert!(
                (m12[r * n + 7] - 2.5).abs() < 1e-3,
                "randomized SVD disturbed orthogonal col7 at row {r}: got {}",
                m12[r * n + 7]
            );
        }

        // End-to-end checkpoint merge with 2D linear + 3D MoE experts + 1D norm + router bus
        let tmp = tempfile::tempdir()?;
        let write_multi =
            |dir: &Path, w2d: &[f32], w3d: &[f32], norm: &[f32], gate: &[f32]| -> Result<()> {
                std::fs::create_dir_all(dir)?;
                let raw_2d: Vec<u8> = w2d.iter().flat_map(|v| v.to_le_bytes()).collect();
                let raw_3d: Vec<u8> = w3d.iter().flat_map(|v| v.to_le_bytes()).collect();
                let raw_n: Vec<u8> = norm.iter().flat_map(|v| v.to_le_bytes()).collect();
                let raw_g: Vec<u8> = gate.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut views = BTreeMap::new();
                views.insert(
                    "model.layers.0.mlp.down_proj.weight".to_owned(),
                    TensorView::new(StDtype::F32, vec![4, 4], &raw_2d)
                        .map_err(|e| LmTrainError::Config(e.to_string()))?,
                );
                views.insert(
                    "model.layers.0.mlp.experts.w_down".to_owned(),
                    TensorView::new(StDtype::F32, vec![2, 4, 4], &raw_3d)
                        .map_err(|e| LmTrainError::Config(e.to_string()))?,
                );
                views.insert(
                    "model.layers.0.input_layernorm.weight".to_owned(),
                    TensorView::new(StDtype::F32, vec![4], &raw_n)
                        .map_err(|e| LmTrainError::Config(e.to_string()))?,
                );
                views.insert(
                    "model.layers.0.mlp.gate.weight".to_owned(),
                    TensorView::new(StDtype::F32, vec![2, 4], &raw_g)
                        .map_err(|e| LmTrainError::Config(e.to_string()))?,
                );
                let ser = safetensors::serialize(&views, None)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?;
                std::fs::write(dir.join("model.safetensors"), ser)?;
                std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen2"}"#)?;
                Ok(())
            };

        let mut base3 = vec![0.0_f32; 32];
        base3[0] = 0.0;
        let mut pri3 = pri.clone();
        pri3.extend_from_slice(&pri);
        let mut sec3 = sec.clone();
        sec3.extend_from_slice(&sec);

        let b_dir = tmp.path().join("ns_base");
        let p_dir = tmp.path().join("ns_pri");
        let s_dir = tmp.path().join("ns_sec");
        let o_dir = tmp.path().join("ns_out");
        write_multi(&b_dir, &base, &base3, &[1.0; 4], &[0.0; 8])?;
        write_multi(&p_dir, &pri, &pri3, &[2.0; 4], &[4.0; 8])?;
        write_multi(&s_dir, &sec, &sec3, &[6.0; 4], &[0.0; 8])?;

        let rep = merge_nullspace_graft(&b_dir, &p_dir, &s_dir, &cfg, &o_dir)?;
        assert_eq!(rep.method, "nullspace-graft");
        assert_eq!(rep.checkpoints_merged, 2);

        let out_bytes = std::fs::read(o_dir.join("model.safetensors"))?;
        let out_st = SafeTensors::deserialize(&out_bytes)
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let out_2d = decode_view_f32(
            &out_st
                .tensor("model.layers.0.mlp.down_proj.weight")
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
            "w2d",
        )?;
        assert!((out_2d[0] - 2.0).abs() < 1e-4);
        assert!((out_2d[2] - 3.0).abs() < 1e-4);
        let out_3d = decode_view_f32(
            &out_st
                .tensor("model.layers.0.mlp.experts.w_down")
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
            "w3d",
        )?;
        assert!((out_3d[16] - 2.0).abs() < 1e-4);
        assert!((out_3d[18] - 3.0).abs() < 1e-4);
        // Norm & router gate must use Polyak EMA (0.75 * pri + 0.25 * sec)
        let out_norm = decode_view_f32(
            &out_st
                .tensor("model.layers.0.input_layernorm.weight")
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
            "norm",
        )?;
        assert!((out_norm[0] - 3.0).abs() < 1e-5);
        let out_gate = decode_view_f32(
            &out_st
                .tensor("model.layers.0.mlp.gate.weight")
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
            "gate",
        )?;
        assert!((out_gate[0] - 3.0).abs() < 1e-5);
        Ok(())
    }
}
