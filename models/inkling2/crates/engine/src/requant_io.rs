//! Manifest validation, official-expert host dequant/requant, and atomic safetensors checkpoint
//! serialization for Apache-2.0 `tensa-inkling2-q2-eora-v1` checkpoints (`clade:PLAN-121` Phase
//! 4.2).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, fs, path::Path};

use safetensors::{Dtype as StDtype, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_core::{
    SafetensorsRepo, dequantize_mxfp8_block32_to_f32, dequantize_nvfp4_block16_to_f32,
};
use tensa_ops::quantize_matrix_q2_eora_cpu;

use crate::{
    config::{Inkling2Config, Inkling2TextConfig},
    error::{Inkling2Error, Result},
    requant::{REQUANT_FORMAT_TAG, RequantConfig},
    weights_io::{load_positive_f32_scalar, resolve_name},
};

const MAX_REQUANT_META_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RequantManifestFile {
    pub(crate) format: String,
    pub(crate) config: RequantConfig,
}

/// Reads and validates `requant_config.json` in `dir` when present.
///
/// Returns `Ok(None)` if `requant_config.json` does not exist; returns `Err` when the manifest
/// exists but is malformed, oversized, uses an unknown format tag, or violates `cfg` invariants.
///
/// # Errors
///
/// Propagates I/O, JSON deserialization, or [`Inkling2Error::InvalidConfig`] errors.
#[allow(clippy::disallowed_methods)]
pub fn load_requant_manifest_config(
    dir: &Path,
    cfg: &Inkling2TextConfig,
) -> Result<Option<RequantConfig>> {
    let meta_path = dir.join("requant_config.json");
    if !meta_path.is_file() {
        return Ok(None);
    }
    let file_len = fs::metadata(&meta_path)
        .map_err(|source| Inkling2Error::Io {
            path: meta_path.clone(),
            source,
        })?
        .len();
    if file_len == 0 || file_len > MAX_REQUANT_META_BYTES {
        return Err(Inkling2Error::InvalidConfig(format!(
            "requant_config.json size {file_len} out of bounds"
        )));
    }
    let raw = fs::read_to_string(&meta_path).map_err(|source| Inkling2Error::Io {
        path: meta_path.clone(),
        source,
    })?;
    let env: RequantManifestFile =
        serde_json::from_str(&raw).map_err(|source| Inkling2Error::Json {
            path: meta_path,
            source,
        })?;
    if env.format != REQUANT_FORMAT_TAG {
        return Err(Inkling2Error::InvalidConfig(format!(
            "unsupported requant format {:?} (expected {REQUANT_FORMAT_TAG:?})",
            env.format
        )));
    }
    env.config.validate(cfg)?;
    Ok(Some(env.config))
}

pub(crate) struct RequantizedLayerHost {
    pub(crate) w13_q2: Vec<u8>,
    pub(crate) w13_scales: Vec<u16>,
    pub(crate) w13_zeros: Vec<u16>,
    pub(crate) w13_eora_a: Vec<u16>,
    pub(crate) w13_eora_b: Vec<u16>,
    pub(crate) w2_q2: Vec<u8>,
    pub(crate) w2_scales: Vec<u16>,
    pub(crate) w2_zeros: Vec<u16>,
    pub(crate) w2_eora_a: Vec<u16>,
    pub(crate) w2_eora_b: Vec<u16>,
}

fn require_tensor_shape_dtype(
    repo: &SafetensorsRepo,
    name: &str,
    expected_dtype: StDtype,
    expected_shape: &[usize],
) -> Result<()> {
    let meta = repo.meta(name).ok_or_else(|| Inkling2Error::WeightFormat {
        name: name.to_owned(),
        reason: "missing tensor".to_owned(),
    })?;
    if meta.dtype != expected_dtype || meta.shape != expected_shape {
        return Err(Inkling2Error::WeightFormat {
            name: name.to_owned(),
            reason: format!(
                "expected ({expected_dtype:?}, {expected_shape:?}), got ({:?}, {:?})",
                meta.dtype, meta.shape
            ),
        });
    }
    Ok(())
}

fn load_expert_amax_checked(
    repo: &SafetensorsRepo,
    name: &str,
    expected_experts: usize,
) -> Result<Vec<f32>> {
    let amax = repo.load_f32_vec(name)?;
    if amax.len() != expected_experts || !amax.iter().all(|v| v.is_finite()) {
        return Err(Inkling2Error::WeightFormat {
            name: name.to_owned(),
            reason: format!(
                "expected {expected_experts} finite amax entries, got len {}",
                amax.len()
            ),
        });
    }
    Ok(amax)
}

fn dequant_expert_matrix(
    repo: &SafetensorsRepo,
    prefix: &str,
    tag: &str,
    e: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<Vec<f32>>> {
    let w_name = format!("{prefix}.{tag}_weight");
    let ws_name = format!("{prefix}.{tag}_weight_scale");
    let meta = repo
        .meta(&w_name)
        .ok_or_else(|| Inkling2Error::WeightFormat {
            name: w_name.clone(),
            reason: format!("missing {tag}_weight"),
        })?;

    match meta.dtype {
        StDtype::U8 => {
            require_tensor_shape_dtype(repo, &w_name, StDtype::U8, &[e, rows, cols / 2])?;
            require_tensor_shape_dtype(repo, &ws_name, StDtype::F8_E4M3, &[e, rows, cols / 16])?;
            let (_, raw_w) = repo.read_vec(&w_name)?;
            let (_, raw_ws) = repo.read_vec(&ws_name)?;
            let amax = load_expert_amax_checked(repo, &format!("{prefix}.{tag}_weight_amax"), e)?;
            let denom = load_positive_f32_scalar(
                repo,
                &format!("{prefix}.{tag}_weight_outer_scale_denominator"),
            )?;

            let w_stride = rows * (cols / 2);
            let s_stride = rows * (cols / 16);
            let mut mats = Vec::with_capacity(e);
            for (exp_idx, &a) in amax.iter().enumerate() {
                let w_sl = raw_w
                    .get(exp_idx * w_stride..(exp_idx + 1) * w_stride)
                    .ok_or_else(|| Inkling2Error::WeightFormat {
                        name: w_name.clone(),
                        reason: format!("truncated NVFP4 {tag}"),
                    })?;
                let s_sl = raw_ws
                    .get(exp_idx * s_stride..(exp_idx + 1) * s_stride)
                    .ok_or_else(|| Inkling2Error::WeightFormat {
                        name: ws_name.clone(),
                        reason: format!("truncated NVFP4 {tag} scales"),
                    })?;
                mats.push(dequantize_nvfp4_block16_to_f32(
                    w_sl,
                    s_sl,
                    a / denom,
                    rows,
                    cols,
                )?);
            }
            Ok(mats)
        }
        StDtype::F8_E4M3 => {
            require_tensor_shape_dtype(repo, &w_name, StDtype::F8_E4M3, &[e, rows, cols])?;
            require_tensor_shape_dtype(repo, &ws_name, StDtype::U8, &[e, rows, cols / 32])?;
            let (_, raw_w) = repo.read_vec(&w_name)?;
            let (_, raw_ws) = repo.read_vec(&ws_name)?;

            let w_stride = rows * cols;
            let s_stride = rows * (cols / 32);
            let mut mats = Vec::with_capacity(e);
            for exp_idx in 0..e {
                let w_sl = raw_w
                    .get(exp_idx * w_stride..(exp_idx + 1) * w_stride)
                    .ok_or_else(|| Inkling2Error::WeightFormat {
                        name: w_name.clone(),
                        reason: format!("truncated MXFP8 {tag}"),
                    })?;
                let s_sl = raw_ws
                    .get(exp_idx * s_stride..(exp_idx + 1) * s_stride)
                    .ok_or_else(|| Inkling2Error::WeightFormat {
                        name: ws_name.clone(),
                        reason: format!("truncated MXFP8 {tag} scales"),
                    })?;
                mats.push(dequantize_mxfp8_block32_to_f32(w_sl, s_sl, rows, cols)?);
            }
            Ok(mats)
        }
        other => Err(Inkling2Error::WeightFormat {
            name: w_name,
            reason: format!("unsupported source expert dtype {other:?}"),
        }),
    }
}

pub(crate) fn requantize_official_layer_host(
    repo: &SafetensorsRepo,
    cfg: &Inkling2TextConfig,
    layer_idx: usize,
    rcfg: &RequantConfig,
) -> Result<RequantizedLayerHost> {
    let raw_p = format!("model.llm.layers.{layer_idx}.mlp.experts");
    let hf_p = format!("model.layers.{layer_idx}.mlp.experts");
    let raw_w13 = format!("{raw_p}.w13_weight");
    let hf_w13 = format!("{hf_p}.w13_weight");
    let resolved_w13 = resolve_name(repo, &[&raw_w13, &hf_w13])?;
    let prefix = resolved_w13.strip_suffix(".w13_weight").unwrap_or(&raw_p);

    let e = cfg.n_routed_experts;
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let two_inter = 2 * inter;

    let f13_all = dequant_expert_matrix(repo, prefix, "w13", e, two_inter, d)?;
    let f2_all = dequant_expert_matrix(repo, prefix, "w2", e, d, inter)?;

    let mut out = RequantizedLayerHost {
        w13_q2: Vec::with_capacity(e * two_inter * (d / 4)),
        w13_scales: Vec::with_capacity(e * two_inter * (d / rcfg.group_size)),
        w13_zeros: Vec::with_capacity(e * two_inter * (d / rcfg.group_size)),
        w13_eora_a: Vec::with_capacity(e * rcfg.eora_rank * d),
        w13_eora_b: Vec::with_capacity(e * two_inter * rcfg.eora_rank),
        w2_q2: Vec::with_capacity(e * d * (inter / 4)),
        w2_scales: Vec::with_capacity(e * d * (inter / rcfg.group_size)),
        w2_zeros: Vec::with_capacity(e * d * (inter / rcfg.group_size)),
        w2_eora_a: Vec::with_capacity(e * rcfg.eora_rank * inter),
        w2_eora_b: Vec::with_capacity(e * d * rcfg.eora_rank),
    };

    for (f13, f2) in f13_all.iter().zip(f2_all.iter()) {
        let q13 = quantize_matrix_q2_eora_cpu(
            f13,
            two_inter,
            d,
            rcfg.mode.to_ops(),
            rcfg.group_size,
            rcfg.hadamard_block_size,
            rcfg.hadamard_seed,
            rcfg.eora_rank,
        )?;
        out.w13_q2.extend_from_slice(&q13.w_q2);
        out.w13_scales.extend_from_slice(&q13.w_scales_f16);
        out.w13_zeros.extend_from_slice(&q13.w_zeros_f16);
        out.w13_eora_a.extend_from_slice(&q13.eora_a_bf16);
        out.w13_eora_b.extend_from_slice(&q13.eora_b_bf16);

        let q2 = quantize_matrix_q2_eora_cpu(
            f2,
            d,
            inter,
            rcfg.mode.to_ops(),
            rcfg.group_size,
            rcfg.hadamard_block_size,
            rcfg.hadamard_seed,
            rcfg.eora_rank,
        )?;
        out.w2_q2.extend_from_slice(&q2.w_q2);
        out.w2_scales.extend_from_slice(&q2.w_scales_f16);
        out.w2_zeros.extend_from_slice(&q2.w_zeros_f16);
        out.w2_eora_a.extend_from_slice(&q2.eora_a_bf16);
        out.w2_eora_b.extend_from_slice(&q2.eora_b_bf16);
    }

    Ok(out)
}

fn u16_slice_to_le_bytes(src: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Offline Apache-2.0 converter: transforms an official `Inkling-2` safetensors checkpoint in
/// `src_dir` into a self-contained `tensa-inkling2-q2-eora-v1` checkpoint in `dst_dir`.
///
/// Copies `config.json`, `tokenizer.json` (if present), `mtp.safetensors` (if present), and
/// `vision.safetensors` (if present), atomically writes `model.safetensors` (via temp file +
/// rename), and commits `requant_config.json` **last** (via temp file + rename) so partial
/// failures never leave a directory that looks auto-detectable.
///
/// Rejects destination directories that alias `src_dir` (including via symlinks) before performing
/// any filesystem writes so source checkpoint files can never be truncated in place.
///
/// # Errors
///
/// Propagates config, safetensors, quantization, or filesystem errors.
#[allow(clippy::disallowed_methods)]
pub fn save_requantized_checkpoint(
    src_dir: &Path,
    dst_dir: &Path,
    rcfg: RequantConfig,
) -> Result<()> {
    let canon_src = fs::canonicalize(src_dir).map_err(|source| Inkling2Error::Io {
        path: src_dir.to_path_buf(),
        source,
    })?;
    if dst_dir.exists() {
        let canon_dst = fs::canonicalize(dst_dir).map_err(|source| Inkling2Error::Io {
            path: dst_dir.to_path_buf(),
            source,
        })?;
        if canon_dst == canon_src {
            return Err(Inkling2Error::InvalidArgs(format!(
                "requantization destination `{}` aliases source directory `{}`",
                dst_dir.display(),
                src_dir.display()
            )));
        }
    }

    let full_cfg = Inkling2Config::load_from_dir(src_dir)?;
    let tc = &full_cfg.text_config;
    rcfg.validate(tc)?;

    let repo = SafetensorsRepo::open(src_dir)?;
    let mut owned_tensors: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();

    // Preserve all non-expert tensors verbatim
    let names: Vec<String> = repo.tensor_names().map(str::to_owned).collect();
    for name in names {
        if name.contains(".mlp.experts.") {
            continue;
        }
        let (meta, bytes) = repo.read_vec(&name)?;
        owned_tensors.insert(name, (meta.dtype, meta.shape.clone(), bytes));
    }

    // Requantize each layer's MoE experts
    let e = tc.n_routed_experts;
    let d = tc.hidden_size;
    let inter = tc.intermediate_size;
    let gs = rcfg.group_size;
    let r = rcfg.eora_rank;
    for l in 0..tc.num_hidden_layers {
        let host = requantize_official_layer_host(&repo, tc, l, &rcfg)?;
        let p = format!("model.llm.layers.{l}.mlp.experts");
        owned_tensors.insert(
            format!("{p}.w13_q2"),
            (StDtype::U8, vec![e, 2 * inter, d / 4], host.w13_q2),
        );
        owned_tensors.insert(
            format!("{p}.w13_scales_f16"),
            (
                StDtype::F16,
                vec![e, 2 * inter, d / gs],
                u16_slice_to_le_bytes(&host.w13_scales),
            ),
        );
        owned_tensors.insert(
            format!("{p}.w13_zeros_f16"),
            (
                StDtype::F16,
                vec![e, 2 * inter, d / gs],
                u16_slice_to_le_bytes(&host.w13_zeros),
            ),
        );
        if r > 0 {
            owned_tensors.insert(
                format!("{p}.w13_eora_a"),
                (
                    StDtype::BF16,
                    vec![e, r, d],
                    u16_slice_to_le_bytes(&host.w13_eora_a),
                ),
            );
            owned_tensors.insert(
                format!("{p}.w13_eora_b"),
                (
                    StDtype::BF16,
                    vec![e, 2 * inter, r],
                    u16_slice_to_le_bytes(&host.w13_eora_b),
                ),
            );
        }

        owned_tensors.insert(
            format!("{p}.w2_q2"),
            (StDtype::U8, vec![e, d, inter / 4], host.w2_q2),
        );
        owned_tensors.insert(
            format!("{p}.w2_scales_f16"),
            (
                StDtype::F16,
                vec![e, d, inter / gs],
                u16_slice_to_le_bytes(&host.w2_scales),
            ),
        );
        owned_tensors.insert(
            format!("{p}.w2_zeros_f16"),
            (
                StDtype::F16,
                vec![e, d, inter / gs],
                u16_slice_to_le_bytes(&host.w2_zeros),
            ),
        );
        if r > 0 {
            owned_tensors.insert(
                format!("{p}.w2_eora_a"),
                (
                    StDtype::BF16,
                    vec![e, r, inter],
                    u16_slice_to_le_bytes(&host.w2_eora_a),
                ),
            );
            owned_tensors.insert(
                format!("{p}.w2_eora_b"),
                (
                    StDtype::BF16,
                    vec![e, d, r],
                    u16_slice_to_le_bytes(&host.w2_eora_b),
                ),
            );
        }
    }

    fs::create_dir_all(dst_dir).map_err(|source| Inkling2Error::Io {
        path: dst_dir.to_path_buf(),
        source,
    })?;
    let canon_dst = fs::canonicalize(dst_dir).map_err(|source| Inkling2Error::Io {
        path: dst_dir.to_path_buf(),
        source,
    })?;
    if canon_dst == canon_src {
        return Err(Inkling2Error::InvalidArgs(format!(
            "requantization destination `{}` aliases source directory `{}`",
            dst_dir.display(),
            src_dir.display()
        )));
    }
    for file in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "mtp.safetensors",
        "vision.safetensors",
    ] {
        let src_f = src_dir.join(file);
        if src_f.is_file() {
            let dst_f = dst_dir.join(file);
            fs::copy(&src_f, &dst_f).map_err(|source| Inkling2Error::Io {
                path: dst_f,
                source,
            })?;
        }
    }

    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(owned_tensors.len());
    for (name, (dtype, shape, bytes)) in &owned_tensors {
        let tv = TensorView::new(*dtype, shape.clone(), bytes).map_err(|err| {
            Inkling2Error::WeightFormat {
                name: name.clone(),
                reason: err.to_string(),
            }
        })?;
        views.push((name.clone(), tv));
    }

    // Atomic model write: temp file -> rename
    let tmp_model = dst_dir.join("model.safetensors.tmp");
    let out_model = dst_dir.join("model.safetensors");
    safetensors::serialize_to_file(views, None, &tmp_model).map_err(|err| {
        let _ = fs::remove_file(&tmp_model);
        Inkling2Error::WeightFormat {
            name: tmp_model.display().to_string(),
            reason: err.to_string(),
        }
    })?;
    fs::rename(&tmp_model, &out_model).map_err(|source| Inkling2Error::Io {
        path: out_model,
        source,
    })?;

    // Commit manifest LAST via temp file -> rename so incomplete dirs are never auto-detected
    let manifest = RequantManifestFile {
        format: REQUANT_FORMAT_TAG.to_owned(),
        config: rcfg,
    };
    let tmp_manifest = dst_dir.join("requant_config.json.tmp");
    let out_manifest = dst_dir.join("requant_config.json");
    let manifest_json =
        serde_json::to_string_pretty(&manifest).map_err(|source| Inkling2Error::Json {
            path: out_manifest.clone(),
            source,
        })?;
    fs::write(&tmp_manifest, manifest_json).map_err(|source| Inkling2Error::Io {
        path: tmp_manifest.clone(),
        source,
    })?;
    fs::rename(&tmp_manifest, &out_manifest).map_err(|source| Inkling2Error::Io {
        path: out_manifest,
        source,
    })?;
    Ok(())
}
