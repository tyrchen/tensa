//! HuggingFace `Qwen3-ASR` (`thinker.*`) Safetensors weight loading, FP32 LoRA folding, and
//! clean unwrapped FP16/BF16 or `tensa-qwen3-asr` LoRA export.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_tensor::{PrimBackend, Tensor};

use super::{
    map_t,
    plan::{AutAsrExportDtype, AutAsrExportReport, AutAsrTrainConfig},
    spec::AutAsrModelSpec,
};
use crate::{
    checkpoint::write_atomic_dir_with,
    error::{LmTrainError, Result},
    multimodal::NamedOptimParam,
    recipe_v2::SubmodulePolicy,
};

/// Verification summary returned by [`fold_lora_into_parameters`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoraFoldReport {
    /// Number of LoRA target modules folded into base weights.
    pub matched_modules: usize,
    /// Total number of LoRA modules present in the adapter file (always equals `matched_modules`).
    pub expected_modules: usize,
    /// LoRA rank `r` of the folded adapter.
    pub rank: usize,
    /// Effective LoRA scaling factor (`alpha / r`) applied during folding.
    pub scale: f32,
}

#[derive(Debug, Default, Deserialize)]
struct AdapterMetaJson {
    scale: Option<f32>,
    alpha: Option<f32>,
    lora_alpha: Option<f32>,
    rank: Option<usize>,
    r: Option<usize>,
}

/// Maps an internal `AutAsrTrainer` parameter name to its canonical HuggingFace `Qwen3-ASR`
/// `thinker.*` safetensors key.
#[must_use]
pub fn internal_to_hf_full_key(internal: &str) -> String {
    if let Some(rest) = internal.strip_prefix("audio_tower.conv1.") {
        return format!("thinker.audio_tower.conv2d1.{rest}");
    }
    if let Some(rest) = internal.strip_prefix("audio_tower.conv2.") {
        return format!("thinker.audio_tower.conv2d2.{rest}");
    }
    if let Some(rest) = internal.strip_prefix("audio_tower.conv3.") {
        return format!("thinker.audio_tower.conv2d3.{rest}");
    }
    if let Some(rest) = internal.strip_prefix("projector.") {
        return format!("thinker.audio_tower.{rest}");
    }
    if let Some(rest) = internal.strip_prefix("audio_tower.layers.")
        && let Some((idx, tail)) = rest.split_once('.')
    {
        if let Some(ln_sfx) = tail.strip_prefix("ln1.") {
            return format!("thinker.audio_tower.layers.{idx}.self_attn_layer_norm.{ln_sfx}");
        }
        if let Some(ln_sfx) = tail.strip_prefix("ln2.") {
            return format!("thinker.audio_tower.layers.{idx}.final_layer_norm.{ln_sfx}");
        }
    }
    if internal.starts_with("thinker.") {
        internal.to_owned()
    } else {
        format!("thinker.{internal}")
    }
}

/// Maps an internal trainable adapter parameter name to the `tensa-qwen3-asr` LoRA safetensors
/// key convention (`audio_tower.layers.*.lora_{A,B}.weight`, `model.layers.*.lora_{A,B}.weight`).
#[must_use]
pub fn internal_to_adapter_key(internal: &str) -> String {
    let base = if let Some(rest) = internal.strip_prefix("projector.") {
        format!("audio_tower.{rest}")
    } else {
        internal.to_owned()
    };
    if let Some(pfx) = base.strip_suffix(".lora_a") {
        format!("{pfx}.lora_A.weight")
    } else if let Some(pfx) = base.strip_suffix(".lora_b") {
        format!("{pfx}.lora_B.weight")
    } else {
        base
    }
}

fn candidate_load_keys(internal: &str) -> Vec<String> {
    let hf = internal_to_hf_full_key(internal);
    let hf_stripped = hf.strip_prefix("thinker.").unwrap_or(&hf).to_owned();
    let adapter = internal_to_adapter_key(internal);
    let adapter_thinker = format!("thinker.{adapter}");
    let mut keys = vec![
        hf,
        hf_stripped,
        adapter,
        adapter_thinker,
        internal.to_owned(),
        format!("thinker.{internal}"),
    ];
    if let Some(no_at) = internal.strip_prefix("audio_tower.") {
        keys.push(no_at.to_owned());
    }
    keys
}

/// Discovers safetensors files from a single file path or checkpoint directory.
#[allow(clippy::disallowed_methods)]
fn discover_safetensors_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    for name in [
        "adapter_model.safetensors",
        "lora.safetensors",
        "model.safetensors",
    ] {
        let candidate = path.join(name);
        if candidate.is_file() {
            files.push(candidate);
            return Ok(files);
        }
    }
    if path.is_dir() {
        for entry in std::fs::read_dir(path)?.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            {
                files.push(p);
            }
        }
        files.sort();
    }
    Ok(files)
}

/// Loads matching base or adapter tensors from `dir` (`model.safetensors`,
/// `adapter_model.safetensors`, or sharded `*.safetensors`) into `params`, supporting full
/// HuggingFace `thinker.*`, unwrapped `audio_tower.*`/`model.*`, and `tensa-qwen3-asr` adapter
/// key conventions.
///
/// When `strict` is true:
/// - Fails if 0 tensors matched.
/// - For base checkpoints (non-adapter `model.safetensors` or sharded `*.safetensors`), asserts
///   100% of base (non-`.lora_`/non-`.dora_`) model parameters were loaded with zero silent skips.
///
/// # Errors
/// Returns [`LmTrainError::Weight`] on shape mismatch or when `strict` is true and required
/// tensors are missing.
#[allow(clippy::disallowed_methods)]
pub fn load_aut_asr_safetensors_dir<B: PrimBackend>(
    params: &BTreeMap<String, Parameter<B>>,
    dir: &Path,
    strict: bool,
) -> Result<usize> {
    let files = discover_safetensors_files(dir)?;
    if files.is_empty() {
        if strict {
            return Err(LmTrainError::Weight {
                name: dir.display().to_string(),
                reason: "no .safetensors file found in directory".to_owned(),
            });
        }
        return Ok(0);
    }

    let is_adapter_bundle = files.iter().all(|p| {
        p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            let lower = n.to_ascii_lowercase();
            lower.contains("adapter") || lower.contains("lora")
        })
    });

    let mut loaded_keys: HashSet<String> = HashSet::new();
    for file_path in &files {
        let raw = std::fs::read(file_path)?;
        let st = SafeTensors::deserialize(&raw).map_err(|e| LmTrainError::Weight {
            name: file_path.display().to_string(),
            reason: e.to_string(),
        })?;
        for (name, param) in params {
            let candidates = candidate_load_keys(name);
            let tv_opt = candidates.iter().find_map(|k| st.tensor(k).ok());
            let Some(tv) = tv_opt else {
                continue;
            };
            let expected_shape = param.data().dims().to_vec();
            if tv.shape() != expected_shape.as_slice() {
                return Err(LmTrainError::Weight {
                    name: name.clone(),
                    reason: format!(
                        "shape mismatch: file {:?} vs model {expected_shape:?}",
                        tv.shape()
                    ),
                });
            }
            let f32_vals = decode_safetensor_to_f32(name, &tv)?;
            let dev = param.data().device().clone();
            let new_t = Tensor::from_slice_f32(&dev, &f32_vals, expected_shape).map_err(map_t)?;
            param.set_data(new_t);
            loaded_keys.insert(name.clone());
        }
    }

    // Refresh DoRA magnitude vectors from newly loaded base weights when loading a base
    // checkpoint (and `.dora_magnitude` was not itself stored in the checkpoint).
    if !is_adapter_bundle {
        for (name, mag_param) in params {
            if let Some(prefix) = name.strip_suffix(".dora_magnitude")
                && !loaded_keys.contains(name)
            {
                let w_key = format!("{prefix}.weight");
                if loaded_keys.contains(&w_key)
                    && let Some(w_param) = params.get(&w_key)
                {
                    let row_norm = w_param
                        .data()
                        .square()
                        .map_err(map_t)?
                        .sum_dim(1, true)
                        .map_err(map_t)?
                        .clamp(1e-12, f32::MAX)
                        .map_err(map_t)?
                        .sqrt()
                        .map_err(map_t)?;
                    mag_param.set_data(row_norm);
                }
            }
        }
    }

    if strict && loaded_keys.is_empty() {
        return Err(LmTrainError::Weight {
            name: dir.display().to_string(),
            reason: "strict load matched 0 tensors in adapter/checkpoint".to_owned(),
        });
    }
    if strict && !is_adapter_bundle {
        let missing_base: Vec<&str> = params
            .keys()
            .filter(|k| !k.contains(".lora_") && !k.contains(".dora_") && !loaded_keys.contains(*k))
            .map(String::as_str)
            .collect();
        if !missing_base.is_empty() {
            let preview = &missing_base[..missing_base.len().min(8)];
            return Err(LmTrainError::Weight {
                name: dir.display().to_string(),
                reason: format!(
                    "strict base checkpoint load missed {} tensor(s) (first {}): {preview:?}",
                    missing_base.len(),
                    preview.len()
                ),
            });
        }
    }
    Ok(loaded_keys.len())
}

fn parse_lora_key(key: &str) -> Option<(String, bool)> {
    let mut k = key;
    for strip in ["base_model.model.", "thinker."] {
        if let Some(rest) = k.strip_prefix(strip) {
            k = rest;
        }
    }
    for (suffix, is_b) in [
        (".lora_A.weight", false),
        (".lora_B.weight", true),
        (".lora_a.weight", false),
        (".lora_b.weight", true),
        (".lora_A", false),
        (".lora_B", true),
        (".lora_a", false),
        (".lora_b", true),
    ] {
        if let Some(prefix) = k.strip_suffix(suffix) {
            return Some((prefix.to_owned(), is_b));
        }
    }
    None
}

#[allow(clippy::disallowed_methods)]
fn read_adapter_meta(st_file: &Path) -> AdapterMetaJson {
    let sidecar = st_file.with_extension("json");
    let parent = st_file.parent().unwrap_or_else(|| Path::new("."));
    for candidate in [
        sidecar,
        parent.join("adapter_config.json"),
        parent.join("lora_config.json"),
    ] {
        if candidate.is_file()
            && let Ok(raw) = std::fs::read_to_string(&candidate)
            && let Ok(meta) = serde_json::from_str::<AdapterMetaJson>(&raw)
        {
            return meta;
        }
    }
    AdapterMetaJson::default()
}

fn resolve_lora_target_param<'a, B: PrimBackend>(
    params: &'a BTreeMap<String, Parameter<B>>,
    prefix: &str,
) -> Option<(&'a str, &'a Parameter<B>)> {
    let mut candidates = vec![format!("{prefix}.weight")];
    if let Some(rest) = prefix.strip_prefix("audio_tower.proj") {
        candidates.push(format!("projector.proj{rest}.weight"));
    }
    if let Some(rest) = prefix.strip_prefix("projector.") {
        candidates.push(format!("audio_tower.{rest}.weight"));
    }
    for key in candidates {
        if let Some((k, p)) = params.get_key_value(&key) {
            return Some((k.as_str(), p));
        }
    }
    None
}

/// Folds a LoRA safetensors adapter (`.safetensors` file or adapter directory) in FP32 directly
/// into `params` (`W_new = W + scale * (B @ A)`), asserting 100% matched target modules.
///
/// # Errors
/// Returns [`LmTrainError::Weight`] if no LoRA pairs are found, any A/B matrix is unpaired, any
/// target module is missing from `params`, or shapes are incompatible.
#[allow(clippy::disallowed_methods, clippy::cast_precision_loss)]
pub fn fold_lora_into_parameters<B: PrimBackend>(
    params: &BTreeMap<String, Parameter<B>>,
    lora_path: &Path,
) -> Result<LoraFoldReport> {
    let files = discover_safetensors_files(lora_path)?;
    if files.is_empty() {
        return Err(LmTrainError::Weight {
            name: lora_path.display().to_string(),
            reason: "no LoRA .safetensors file found".to_owned(),
        });
    }

    let mut total_expected = 0_usize;
    let mut total_matched = 0_usize;
    let mut last_rank = 0_usize;
    let mut last_scale = 1.0_f32;

    for file_path in files {
        let meta = read_adapter_meta(&file_path);
        let raw = std::fs::read(&file_path)?;
        let st = SafeTensors::deserialize(&raw).map_err(|e| LmTrainError::Weight {
            name: file_path.display().to_string(),
            reason: e.to_string(),
        })?;

        let mut pairs: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
        for name in st.names() {
            if let Some((prefix, is_b)) = parse_lora_key(name) {
                let entry = pairs.entry(prefix).or_insert((None, None));
                if is_b {
                    entry.1 = Some((*name).to_owned());
                } else {
                    entry.0 = Some((*name).to_owned());
                }
            }
        }
        let mut prefixes: Vec<String> = pairs.keys().cloned().collect();
        prefixes.sort();
        total_expected += prefixes.len();

        for prefix in prefixes {
            let (Some(ak), Some(bk)) = pairs.remove(&prefix).unwrap_or((None, None)) else {
                return Err(LmTrainError::Weight {
                    name: prefix,
                    reason: "unpaired LoRA A/B tensor in teacher adapter".to_owned(),
                });
            };
            let Some((target_name, param)) = resolve_lora_target_param(params, &prefix) else {
                return Err(LmTrainError::Weight {
                    name: prefix,
                    reason: "teacher LoRA target module not found in model parameters".to_owned(),
                });
            };
            let tv_a = st.tensor(&ak).map_err(|e| LmTrainError::Weight {
                name: ak.clone(),
                reason: e.to_string(),
            })?;
            let tv_b = st.tensor(&bk).map_err(|e| LmTrainError::Weight {
                name: bk.clone(),
                reason: e.to_string(),
            })?;
            let a_shape = tv_a.shape();
            let b_shape = tv_b.shape();
            let w_shape = param.data().dims().to_vec();
            if a_shape.len() != 2
                || b_shape.len() != 2
                || w_shape.len() != 2
                || a_shape[0] == 0
                || a_shape[0] != b_shape[1]
                || b_shape[0] != w_shape[0]
                || a_shape[1] != w_shape[1]
            {
                return Err(LmTrainError::Weight {
                    name: target_name.to_owned(),
                    reason: format!(
                        "teacher LoRA shape mismatch: A={a_shape:?}, B={b_shape:?}, \
                         base={w_shape:?}"
                    ),
                });
            }

            let rank = a_shape[0];
            let in_dim = a_shape[1];
            let out_dim = b_shape[0];
            let alpha = meta.lora_alpha.or(meta.alpha);
            let meta_r = meta.r.or(meta.rank).unwrap_or(rank).max(1);
            let scale = meta
                .scale
                .unwrap_or_else(|| alpha.map_or(1.0, |al| al / (meta_r as f32)));

            let a_f32 = decode_safetensor_to_f32(&ak, &tv_a)?;
            let b_f32 = decode_safetensor_to_f32(&bk, &tv_b)?;
            let mut w_f32 = param.data().to_vec_f32().map_err(map_t)?;

            // Exact FP32 delta fold: W[o, i] += scale * sum_r B[o, r] * A[r, i]
            for o in 0..out_dim {
                let b_row = &b_f32[o * rank..(o + 1) * rank];
                let w_row = &mut w_f32[o * in_dim..(o + 1) * in_dim];
                for (r_idx, &b_val) in b_row.iter().enumerate() {
                    let sb = scale * b_val;
                    if sb == 0.0 {
                        continue;
                    }
                    let a_row = &a_f32[r_idx * in_dim..(r_idx + 1) * in_dim];
                    for (w_dst, &a_val) in w_row.iter_mut().zip(a_row.iter()) {
                        *w_dst += sb * a_val;
                    }
                }
            }

            let dev = param.data().device().clone();
            let folded = Tensor::from_slice_f32(&dev, &w_f32, w_shape).map_err(map_t)?;
            param.set_data(folded);

            total_matched += 1;
            last_rank = rank;
            last_scale = scale;
        }
    }

    if total_expected == 0 || total_matched != total_expected {
        return Err(LmTrainError::Weight {
            name: lora_path.display().to_string(),
            reason: format!(
                "teacher LoRA fold incomplete: matched {total_matched}/{total_expected} modules"
            ),
        });
    }

    Ok(LoraFoldReport {
        matched_modules: total_matched,
        expected_modules: total_expected,
        rank: last_rank,
        scale: last_scale,
    })
}

fn encode_f32_to_st_bytes(vals: &[f32], dtype: AutAsrExportDtype) -> (StDtype, Vec<u8>) {
    match dtype {
        AutAsrExportDtype::F16 => {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            (StDtype::F16, bytes)
        }
        AutAsrExportDtype::Bf16 => {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            (StDtype::BF16, bytes)
        }
        AutAsrExportDtype::F32 => {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            (StDtype::F32, bytes)
        }
    }
}

/// Exports trained `AuT` ASR weights atomically to `out_dir`:
/// - For all-`Full`/`Qat` policies: clean unwrapped FP16/BF16 `model.safetensors` using HF
///   `thinker.*` keys (zero wrapper/QAT prefixes, zero duplicate `lm_head.weight` when
///   `tie_word_embeddings == true`) plus `config.json`.
/// - For `Lora`/`DoRA`/mixed policies: standard `adapter_model.safetensors` using `tensa-qwen3-asr`
///   LoRA keys (`audio_tower.layers.*.lora_{A,B}.weight`, `model.layers.*.lora_{A,B}.weight`) plus
///   `adapter_config.json`.
///
/// # Errors
/// Propagates tensor readback, serialization, or filesystem errors.
#[allow(clippy::disallowed_methods, clippy::cast_precision_loss)]
pub fn export_aut_asr_safetensors<B: PrimBackend + TrainBackend>(
    spec: &AutAsrModelSpec,
    config: &AutAsrTrainConfig,
    all_params: &BTreeMap<String, Parameter<B>>,
    optim_params: &[NamedOptimParam<B>],
    out_dir: &Path,
) -> Result<AutAsrExportReport> {
    let is_full_model = matches!(
        (
            config.wrapper.encoder_policy,
            config.wrapper.projector_policy,
            config.wrapper.llm_policy,
        ),
        (
            SubmodulePolicy::Full | SubmodulePolicy::Qat,
            SubmodulePolicy::Full | SubmodulePolicy::Qat,
            SubmodulePolicy::Full | SubmodulePolicy::Qat,
        )
    );
    let weights_file = if is_full_model {
        "model.safetensors".to_owned()
    } else {
        "adapter_model.safetensors".to_owned()
    };

    let mut export_entries: Vec<(String, Parameter<B>)> = Vec::new();
    if is_full_model {
        for (name, param) in all_params {
            // Never serialize adapter/wrapper artifacts or duplicate tied `lm_head`.
            if name.contains(".lora_") || name.contains(".dora_") {
                continue;
            }
            if spec.tie_word_embeddings
                && (name == "lm_head.weight" || name.ends_with(".lm_head.weight"))
            {
                continue;
            }
            export_entries.push((internal_to_hf_full_key(name), param.clone()));
        }
    } else {
        for entry in optim_params {
            export_entries.push((internal_to_adapter_key(&entry.name), entry.param.clone()));
        }
    }
    export_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let effective_dtype = if is_full_model {
        config.export_dtype
    } else {
        AutAsrExportDtype::F32
    };

    let mut raw_bufs: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> =
        Vec::with_capacity(export_entries.len());
    let mut total_params = 0_usize;
    for (key, param) in &export_entries {
        let t = param.data();
        let shape = t.dims().to_vec();
        let vals = t.to_vec_f32().map_err(map_t)?;
        total_params += vals.len();
        let (st_dtype, bytes) = encode_f32_to_st_bytes(&vals, effective_dtype);
        raw_bufs.push((key.clone(), st_dtype, shape, bytes));
    }

    let mut views = Vec::with_capacity(raw_bufs.len());
    for (name, st_dtype, shape, bytes) in &raw_bufs {
        let tv =
            TensorView::new(*st_dtype, shape.clone(), bytes).map_err(|e| LmTrainError::Weight {
                name: name.clone(),
                reason: e.to_string(),
            })?;
        views.push((name.as_str(), tv));
    }
    let st_bytes = safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
        name: weights_file.clone(),
        reason: e.to_string(),
    })?;
    let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
    let tensor_count = raw_bufs.len();

    let rank = config.wrapper.adapter_rank.max(1);
    let alpha = config.wrapper.adapter_alpha;
    let scale = alpha / (rank as f32);
    let meta_json = serde_json::json!({
        "arch": "aut-asr",
        "model_type": spec.model_type,
        "weights_file": weights_file,
        "r": rank,
        "rank": rank,
        "lora_alpha": alpha,
        "alpha": alpha,
        "scale": scale,
        "encoder_policy": config.wrapper.encoder_policy,
        "projector_policy": config.wrapper.projector_policy,
        "llm_policy": config.wrapper.llm_policy,
        "encoder_qat_bits": config.wrapper.effective_encoder_qat_bits(),
        "embed_qat_bits": config.wrapper.effective_embed_qat_bits(),
        "llm_qat_bits": config.wrapper.effective_llm_qat_bits(),
        "qat_group_size": config.wrapper.qat_group_size,
        "qat_start_step": config.wrapper.qat_start_step,
        "tie_word_embeddings": spec.tie_word_embeddings,
        "spec": spec,
        "tensor_count": tensor_count,
        "total_params": total_params,
        "blake3": blake3_hex,
    });
    let meta_bytes = serde_json::to_vec_pretty(&meta_json)?;
    let hf_cfg_bytes = if is_full_model {
        Some(serde_json::to_vec_pretty(&spec.to_hf_config_json())?)
    } else {
        None
    };
    let weights_file_clone = weights_file.clone();

    write_atomic_dir_with(out_dir, |staging| {
        std::fs::write(staging.join(&weights_file_clone), &st_bytes)?;
        std::fs::write(staging.join("adapter_config.json"), &meta_bytes)?;
        if let Some(ref cfg_b) = hf_cfg_bytes {
            std::fs::write(staging.join("config.json"), cfg_b)?;
        }
        Ok(())
    })?;

    Ok(AutAsrExportReport {
        weights_file,
        tensor_count,
        total_params,
        blake3_hex,
    })
}

pub(crate) fn decode_safetensor_to_f32(name: &str, tv: &TensorView<'_>) -> Result<Vec<f32>> {
    match tv.dtype() {
        StDtype::F32 => Ok(tv
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        StDtype::BF16 => Ok(tv
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect()),
        StDtype::F16 => Ok(tv
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()),
        other => Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported safetensors dtype {other:?} (expected F32/BF16/F16)"),
        }),
    }
}
