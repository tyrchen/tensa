//! Streaming, zero-GPU-VRAM offline PEFT LoRA merger (`tensa train merge`).
//!
//! Fuses a standard HuggingFace PEFT LoRA adapter (`adapter_config.json` +
//! `adapter_model.safetensors`, optional BLAKE3 verification via `manifest.json`) into a dense
//! Causal LM checkpoint (`model.safetensors` or sharded `model.safetensors.index.json`),
//! preserving each tensor's original dtype (`BF16`, `F16`, or `F32`) and copying tokenizer/config
//! metadata into an atomically written output directory ready for inference or export.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    path::{Path, PathBuf},
};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};

use crate::error::{LmTrainError, Result};

const MAX_ADAPTER_BYTES: u64 = 4 * 1024 * 1024 * 1024;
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

/// Summary returned by [`merge_peft_to_safetensors`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MergeReport {
    /// Number of safetensors shard files written.
    pub shards_written: usize,
    /// Number of `(lora_A, lora_B)` projection matrices fused into base weights.
    pub fused_projections: usize,
    /// Total tensors written across all shards.
    pub total_tensors: usize,
    /// Total serialized safetensors bytes written.
    pub total_bytes: u64,
    /// Effective LoRA scaling factor `lora_alpha / r`.
    pub scale: f32,
    /// LoRA rank `r`.
    pub rank: usize,
}

#[derive(Debug)]
struct LoraPairCpu {
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    /// `[rank, in_dim]` in FP32 row-major.
    a: Vec<f32>,
    /// `[out_dim, rank]` in FP32 row-major.
    b: Vec<f32>,
    /// Optional DoRA per-row magnitude vector `[out_dim]` (`W_eff = m * (W + s*B@A) / ||W +
    /// s*B@A||_row`).
    dora_magnitude: Option<Vec<f32>>,
}

impl LoraPairCpu {
    /// Applies LoRA (`W + scale * (B @ A)`) and optional DoRA row normalization
    /// (`m_i * row / sqrt(||row||_2^2 + 1e-8)`) in-place onto `dst` (`[out_dim, in_dim]` FP32).
    fn apply_to_base(&self, dst: &mut [f32], scale: f32) {
        let r = self.rank;
        let k_in = self.in_dim;
        for row in 0..self.out_dim {
            let b_row = &self.b[row * r..(row + 1) * r];
            let d_row = &mut dst[row * k_in..(row + 1) * k_in];
            for (p, &b_val) in b_row.iter().enumerate() {
                let coeff = b_val * scale;
                if coeff == 0.0 {
                    continue;
                }
                let a_row = &self.a[p * k_in..(p + 1) * k_in];
                for (d, &a_val) in d_row.iter_mut().zip(a_row.iter()) {
                    *d += coeff * a_val;
                }
            }
            if let Some(ref mag) = self.dora_magnitude {
                let sum_sq: f64 = d_row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let inv_norm = (f64::from(mag[row]) / (sum_sq + 1e-8).sqrt()) as f32;
                for d in d_row.iter_mut() {
                    *d *= inv_norm;
                }
            }
        }
    }
}

fn decode_f32_tensor(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let t = st.tensor(name).map_err(|e| LmTrainError::Weight {
        name: name.to_owned(),
        reason: e.to_string(),
    })?;
    let shape = t.shape().to_vec();
    let vals = match t.dtype() {
        StDtype::BF16 => t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect(),
        StDtype::F16 => t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect(),
        StDtype::F32 => t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        other => {
            return Err(LmTrainError::Weight {
                name: name.to_owned(),
                reason: format!("unsupported LoRA tensor dtype {other:?}; expected BF16/F16/F32"),
            });
        }
    };
    Ok((shape, vals))
}

fn encode_f32_as_dtype(vals: &[f32], dtype: StDtype, name: &str) -> Result<Vec<u8>> {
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
            reason: format!("cannot merge LoRA into base tensor with dtype {other:?}"),
        }),
    }
}

/// Normalizes a PEFT tensor prefix such as
/// `base_model.model.model.layers.0.self_attn.q_proj` into the canonical base weight tensor name
/// `model.layers.0.self_attn.q_proj.weight`.
fn canonical_base_weight_name(peft_prefix: &str) -> String {
    let stripped = peft_prefix
        .strip_prefix("base_model.model.")
        .unwrap_or(peft_prefix);
    if stripped.starts_with("model.") {
        format!("{stripped}.weight")
    } else if stripped.starts_with("layers.") {
        format!("model.{stripped}.weight")
    } else {
        format!("{stripped}.weight")
    }
}

#[allow(clippy::disallowed_methods)]
fn load_peft_pairs(adapter_dir: &Path) -> Result<(usize, f32, BTreeMap<String, LoraPairCpu>)> {
    let cfg_text = std::fs::read_to_string(adapter_dir.join("adapter_config.json"))?;
    let cfg_val: serde_json::Value = serde_json::from_str(&cfg_text)?;
    let rank_u64 = cfg_val
        .get("r")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            LmTrainError::Config("adapter_config.json missing positive integer `r`".to_owned())
        })?;
    let rank = usize::try_from(rank_u64)
        .map_err(|_| LmTrainError::Config(format!("adapter rank overflow: {rank_u64}")))?;
    if rank == 0 || rank > 4096 {
        return Err(LmTrainError::Config(format!(
            "adapter_config.json `r` must be in 1..=4096, got {rank}"
        )));
    }
    #[allow(clippy::cast_possible_truncation)]
    let alpha = cfg_val
        .get("lora_alpha")
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32)
        .ok_or_else(|| {
            LmTrainError::Config("adapter_config.json missing numeric `lora_alpha`".to_owned())
        })?;
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(LmTrainError::Config(format!(
            "adapter_config.json `lora_alpha` must be finite and > 0, got {alpha}"
        )));
    }
    #[allow(clippy::cast_precision_loss)]
    let scale = alpha / (rank as f32);
    let use_dora = cfg_val
        .get("use_dora")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);

    let st_path = adapter_dir.join("adapter_model.safetensors");
    let st_meta = std::fs::metadata(&st_path)?;
    if !st_meta.is_file() || st_meta.len() > MAX_ADAPTER_BYTES {
        return Err(LmTrainError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: "adapter file missing or exceeds 4 GiB safety cap".to_owned(),
        });
    }
    let st_bytes = std::fs::read(&st_path)?;

    let manifest_path = adapter_dir.join("manifest.json");
    if manifest_path.is_file() {
        let m_text = std::fs::read_to_string(&manifest_path)?;
        let m_val: serde_json::Value = serde_json::from_str(&m_text)?;
        if let Some(expected) = m_val.get("adapter_blake3").and_then(|v| v.as_str()) {
            let actual = blake3::hash(&st_bytes).to_hex().to_string();
            if actual != expected {
                return Err(LmTrainError::Weight {
                    name: "adapter_model.safetensors".to_owned(),
                    reason: format!("BLAKE3 checksum mismatch: expected {expected}, got {actual}"),
                });
            }
        }
    }

    let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
        name: "adapter_model.safetensors".to_owned(),
        reason: e.to_string(),
    })?;

    let mut prefixes = BTreeSet::new();
    for name in st.names() {
        if let Some(p) = name.strip_suffix(".lora_A.weight") {
            prefixes.insert(p.to_owned());
        }
    }

    let mut pairs = BTreeMap::new();
    for prefix in prefixes {
        let a_name = format!("{prefix}.lora_A.weight");
        let b_name = format!("{prefix}.lora_B.weight");
        let (a_shape, a) = decode_f32_tensor(&st, &a_name)?;
        let (b_shape, b) = decode_f32_tensor(&st, &b_name)?;
        if a_shape.len() != 2 || b_shape.len() != 2 {
            return Err(LmTrainError::Weight {
                name: a_name,
                reason: format!("expected 2D LoRA tensors, got A={a_shape:?} B={b_shape:?}"),
            });
        }
        if a_shape[0] != rank || b_shape[1] != rank {
            return Err(LmTrainError::Weight {
                name: a_name,
                reason: format!(
                    "rank mismatch against adapter_config.json (r={rank}): A={a_shape:?} \
                     B={b_shape:?}"
                ),
            });
        }
        let mag_candidates = [
            format!("{prefix}.lora_magnitude_vector"),
            format!("{prefix}.lora_magnitude_vector.weight"),
            format!("{prefix}.lora_magnitude_vector.default.weight"),
            format!("{prefix}.magnitude"),
        ];
        let mut dora_magnitude = None;
        for cand in &mag_candidates {
            if st.tensor(cand).is_ok() {
                let (m_shape, m_vals) = decode_f32_tensor(&st, cand)?;
                if m_vals.len() != b_shape[0] {
                    return Err(LmTrainError::Weight {
                        name: cand.clone(),
                        reason: format!(
                            "DoRA magnitude shape {m_shape:?} (len={}) does not match out_dim={}",
                            m_vals.len(),
                            b_shape[0]
                        ),
                    });
                }
                dora_magnitude = Some(m_vals);
                break;
            }
        }
        if use_dora && dora_magnitude.is_none() {
            return Err(LmTrainError::Weight {
                name: format!("{prefix}.lora_magnitude_vector"),
                reason: "adapter_config.json has `use_dora: true` but matching magnitude tensor \
                         is missing in adapter_model.safetensors"
                    .to_owned(),
            });
        }
        let target_weight = canonical_base_weight_name(&prefix);
        pairs.insert(
            target_weight,
            LoraPairCpu {
                out_dim: b_shape[0],
                in_dim: a_shape[1],
                rank,
                a,
                b,
                dora_magnitude,
            },
        );
    }

    if pairs.is_empty() {
        return Err(LmTrainError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: "no `.lora_A.weight` / `.lora_B.weight` tensor pairs found".to_owned(),
        });
    }

    Ok((rank, scale, pairs))
}

#[allow(clippy::disallowed_methods)]
pub(crate) fn discover_base_shards(
    base_model_dir: &Path,
) -> Result<(Vec<String>, Option<Vec<u8>>)> {
    let root =
        tensa_core::CheckpointRoot::open(base_model_dir).map_err(|e| LmTrainError::Weight {
            name: base_model_dir.display().to_string(),
            reason: e.to_string(),
        })?;
    let single_name = tensa_core::FileName::parse(tensa_core::ShardIndex::SINGLE_FILE_NAME)
        .map_err(|e| LmTrainError::Weight {
            name: tensa_core::ShardIndex::SINGLE_FILE_NAME.to_owned(),
            reason: e.to_string(),
        })?;
    if let Some(single) =
        root.resolve_optional_file(&single_name)
            .map_err(|e| LmTrainError::Weight {
                name: tensa_core::ShardIndex::SINGLE_FILE_NAME.to_owned(),
                reason: e.to_string(),
            })?
        && single.is_file()
    {
        return Ok((vec!["model.safetensors".to_owned()], None));
    }
    if let Some((parsed, idx_bytes)) =
        tensa_core::ShardIndex::load_with_bytes_in(&root).map_err(|e| LmTrainError::Weight {
            name: tensa_core::ShardIndex::INDEX_FILE_NAME.to_owned(),
            reason: e.to_string(),
        })?
    {
        let shards = parsed.into_unique_shards();
        let mut names = Vec::with_capacity(shards.len());
        for shard in shards {
            // Verify each referenced shard stays within allowed checkpoint roots.
            let _ = root
                .resolve_file(&shard)
                .map_err(|e| LmTrainError::Weight {
                    name: shard.as_str().to_owned(),
                    reason: e.to_string(),
                })?;
            names.push(shard.into_string());
        }
        return Ok((names, Some(idx_bytes)));
    }
    Err(LmTrainError::Weight {
        name: "model.safetensors".to_owned(),
        reason: format!(
            "neither `model.safetensors` nor `model.safetensors.index.json` found in `{}`",
            base_model_dir.display()
        ),
    })
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn write_file_synced(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

#[allow(clippy::disallowed_methods)]
fn atomic_replace_dir(stage_dir: &Path, out_dir: &Path) -> Result<()> {
    let backup_dir = out_dir.with_file_name(format!(
        ".{}.bak.{}",
        out_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("merged"),
        std::process::id()
    ));
    if backup_dir.exists() {
        let _ = std::fs::remove_dir_all(&backup_dir);
    }
    if out_dir.exists() {
        std::fs::rename(out_dir, &backup_dir)?;
    }
    if let Err(err) = std::fs::rename(stage_dir, out_dir) {
        if backup_dir.exists() {
            let _ = std::fs::rename(&backup_dir, out_dir);
        }
        return Err(err.into());
    }
    if backup_dir.exists() {
        let _ = std::fs::remove_dir_all(&backup_dir);
    }
    Ok(())
}

/// Merges a HuggingFace PEFT LoRA adapter (`adapter_dir`) into a base Causal LM checkpoint
/// (`base_model_dir`) and writes a complete standalone HuggingFace model directory to `out_dir`
/// without allocating GPU memory. Shards are streamed to a staging directory one at a time so
/// peak RAM stays bounded by a single shard regardless of model size.
///
/// # Errors
///
/// Returns [`LmTrainError`] on missing files, checksum mismatch, shape mismatch, or IO failure.
#[allow(clippy::disallowed_methods)]
pub fn merge_peft_to_safetensors(
    base_model_dir: &Path,
    adapter_dir: &Path,
    out_dir: &Path,
) -> Result<MergeReport> {
    let (rank, scale, pairs) = load_peft_pairs(adapter_dir)?;
    let (shards, index_bytes) = discover_base_shards(base_model_dir)?;

    if let Some(parent) = out_dir.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let stage_dir: PathBuf = out_dir.with_file_name(format!(
        ".{}.staging.{}",
        out_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("merged"),
        std::process::id()
    ));
    if stage_dir.exists() {
        std::fs::remove_dir_all(&stage_dir)?;
    }
    std::fs::create_dir_all(&stage_dir)?;

    let res = (|| -> Result<MergeReport> {
        let mut fused_projections = 0_usize;
        let mut total_tensors = 0_usize;
        let mut total_bytes = 0_u64;

        for shard_name in &shards {
            let shard_bytes = std::fs::read(base_model_dir.join(shard_name))?;
            let st = SafeTensors::deserialize(&shard_bytes).map_err(|e| LmTrainError::Weight {
                name: shard_name.clone(),
                reason: e.to_string(),
            })?;

            let mut merged_buffers: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> =
                BTreeMap::new();
            for name in st.names() {
                let t = st.tensor(name).map_err(|e| LmTrainError::Weight {
                    name: name.to_owned(),
                    reason: e.to_string(),
                })?;
                let dtype = t.dtype();
                let shape = t.shape().to_vec();
                total_tensors += 1;

                if let Some(pair) = pairs.get(name).or_else(|| {
                    name.strip_prefix("language_model.")
                        .and_then(|s| pairs.get(s))
                }) {
                    if shape != [pair.out_dim, pair.in_dim] {
                        return Err(LmTrainError::Weight {
                            name: name.to_owned(),
                            reason: format!(
                                "base shape {shape:?} does not match LoRA [{}, {}]",
                                pair.out_dim, pair.in_dim
                            ),
                        });
                    }
                    let (_, mut base_f32) = decode_f32_tensor(&st, name)?;
                    pair.apply_to_base(&mut base_f32, scale);
                    let out_bytes = encode_f32_as_dtype(&base_f32, dtype, name)?;
                    merged_buffers.insert(name.to_owned(), (dtype, shape, out_bytes));
                    fused_projections += 1;
                } else {
                    merged_buffers.insert(name.to_owned(), (dtype, shape, t.data().to_vec()));
                }
            }

            let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
            for (name, (dtype, shape, bytes)) in &merged_buffers {
                let view = TensorView::new(*dtype, shape.clone(), bytes).map_err(|e| {
                    LmTrainError::Weight {
                        name: name.clone(),
                        reason: e.to_string(),
                    }
                })?;
                views.insert(name.clone(), view);
            }
            let serialized =
                safetensors::serialize(&views, None).map_err(|e| LmTrainError::Weight {
                    name: shard_name.clone(),
                    reason: e.to_string(),
                })?;
            total_bytes += serialized.len() as u64;
            write_file_synced(&stage_dir.join(shard_name), &serialized)?;
        }

        if fused_projections == 0 {
            return Err(LmTrainError::Weight {
                name: "adapter_model.safetensors".to_owned(),
                reason: "adapter did not match any base model projection weights".to_owned(),
            });
        }

        if let Some(idx_bytes) = index_bytes {
            write_file_synced(&stage_dir.join("model.safetensors.index.json"), &idx_bytes)?;
        }

        for &meta_name in METADATA_FILES {
            let src = base_model_dir.join(meta_name);
            if src.is_file() {
                let bytes = std::fs::read(&src)?;
                write_file_synced(&stage_dir.join(meta_name), &bytes)?;
            }
        }

        let model_type = std::fs::read_to_string(base_model_dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| {
                v.get("model_type")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "causal_lm".to_owned());
        let chat_template = crate::template::ChatTemplate::load_from_dir(&stage_dir);
        let base_id = base_model_dir.display().to_string();
        let tok_path = stage_dir.join("tokenizer.json");
        let _ = crate::artifact::seal_artifact_dir(
            &stage_dir,
            &crate::artifact::SealArtifactParams {
                kind: crate::artifact::ArtifactKind::MergedModel,
                model_type: &model_type,
                base_model_id: Some(&base_id),
                base_model_revision: None,
                chat_template: &chat_template,
                tokenizer: None,
                tokenizer_json_path: tok_path.is_file().then_some(tok_path.as_path()),
                step: 0,
                trainable_params: None,
                eval_summary: None,
            },
        )?;

        atomic_replace_dir(&stage_dir, out_dir)?;
        Ok(MergeReport {
            shards_written: shards.len(),
            fused_projections,
            total_tensors,
            total_bytes,
            scale,
            rank,
        })
    })();

    if res.is_err() && stage_dir.exists() {
        let _ = std::fs::remove_dir_all(&stage_dir);
    }
    res
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    #[test]
    fn test_should_merge_peft_lora_into_safetensors_and_preserve_metadata() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base_dir = tmp.path().join("base");
        let adapter_dir = tmp.path().join("adapter");
        let out_dir = tmp.path().join("merged");
        std::fs::create_dir_all(&base_dir).expect("base");
        std::fs::create_dir_all(&adapter_dir).expect("adapter");

        // Base weight [2, 3]: [[1, 2, 3], [4, 5, 6]], plus passthrough embed [2, 2]
        let w_base = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let w_bytes = bf16_bytes(&w_base);
        let e_bytes = bf16_bytes(&[0.5, -0.5, 0.25, -0.25]);
        let mut base_views = BTreeMap::new();
        base_views.insert(
            "model.layers.0.self_attn.q_proj.weight".to_owned(),
            TensorView::new(StDtype::BF16, vec![2, 3], &w_bytes).expect("view"),
        );
        base_views.insert(
            "model.embed_tokens.weight".to_owned(),
            TensorView::new(StDtype::BF16, vec![2, 2], &e_bytes).expect("view"),
        );
        let base_st = safetensors::serialize(&base_views, None).expect("ser base");
        std::fs::write(base_dir.join("model.safetensors"), &base_st).expect("write base");
        std::fs::write(base_dir.join("config.json"), r#"{"model_type":"qwen2"}"#).expect("cfg");

        // LoRA rank=2, alpha=4.0 -> scale = 2.0
        // A [2, 3] = [[1, 0, -1], [0, 1, 1]], B [2, 2] = [[0.5, 1.0], [-1.0, 0.5]]
        // B @ A = [[0.5, 1.0, 0.5], [-1.0, 0.5, 1.5]]
        // scale * (B @ A) = [[1.0, 2.0, 1.0], [-2.0, 1.0, 3.0]]
        // W_merged = [[2.0, 4.0, 4.0], [2.0, 6.0, 9.0]]
        let a_bytes = bf16_bytes(&[1.0, 0.0, -1.0, 0.0, 1.0, 1.0]);
        let b_bytes = bf16_bytes(&[0.5, 1.0, -1.0, 0.5]);
        let mut lora_views = BTreeMap::new();
        lora_views.insert(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight".to_owned(),
            TensorView::new(StDtype::BF16, vec![2, 3], &a_bytes).expect("a"),
        );
        lora_views.insert(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight".to_owned(),
            TensorView::new(StDtype::BF16, vec![2, 2], &b_bytes).expect("b"),
        );
        let lora_st = safetensors::serialize(&lora_views, None).expect("ser lora");
        let blake = blake3::hash(&lora_st).to_hex().to_string();
        std::fs::write(adapter_dir.join("adapter_model.safetensors"), &lora_st).expect("w lora");
        std::fs::write(
            adapter_dir.join("adapter_config.json"),
            r#"{"r":2,"lora_alpha":4.0}"#,
        )
        .expect("w cfg");
        std::fs::write(
            adapter_dir.join("manifest.json"),
            format!(r#"{{"adapter_blake3":"{blake}"}}"#),
        )
        .expect("w man");

        let report = merge_peft_to_safetensors(&base_dir, &adapter_dir, &out_dir).expect("merge");
        assert_eq!(report.shards_written, 1);
        assert_eq!(report.fused_projections, 1);
        assert_eq!(report.total_tensors, 2);
        assert!((report.scale - 2.0).abs() < 1e-6);
        assert!(out_dir.join("config.json").is_file());

        let merged_bytes = std::fs::read(out_dir.join("model.safetensors")).expect("read merged");
        let st = SafeTensors::deserialize(&merged_bytes).expect("deser");
        let (shape, got) =
            decode_f32_tensor(&st, "model.layers.0.self_attn.q_proj.weight").expect("decode");
        assert_eq!(shape, vec![2, 3]);
        let expected = [2.0_f32, 4.0, 4.0, 2.0, 6.0, 9.0];
        for (g, e) in got.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 1e-2, "got {g}, expected {e}");
        }
    }

    #[test]
    fn test_should_reject_corrupted_adapter_checksum_during_merge() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base_dir = tmp.path().join("base");
        let adapter_dir = tmp.path().join("adapter");
        let out_dir = tmp.path().join("merged");
        std::fs::create_dir_all(&base_dir).expect("base");
        std::fs::create_dir_all(&adapter_dir).expect("adapter");

        let a_bytes = bf16_bytes(&[1.0, 0.0]);
        let mut lora_views = BTreeMap::new();
        lora_views.insert(
            "model.layers.0.self_attn.q_proj.lora_A.weight".to_owned(),
            TensorView::new(StDtype::BF16, vec![1, 2], &a_bytes).expect("a"),
        );
        let lora_st = safetensors::serialize(&lora_views, None).expect("ser");
        std::fs::write(adapter_dir.join("adapter_model.safetensors"), &lora_st).expect("w");
        std::fs::write(
            adapter_dir.join("adapter_config.json"),
            r#"{"r":1,"lora_alpha":2.0}"#,
        )
        .expect("w");
        std::fs::write(
            adapter_dir.join("manifest.json"),
            r#"{"adapter_blake3":"0000000000000000000000000000000000000000000000000000000000000000"}"#,
        )
        .expect("w");

        let err = merge_peft_to_safetensors(&base_dir, &adapter_dir, &out_dir).unwrap_err();
        assert!(err.to_string().contains("BLAKE3 checksum mismatch"));
    }

    #[test]
    fn test_should_merge_peft_dora_with_row_magnitude_normalization() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base_dir = tmp.path().join("base");
        let adapter_dir = tmp.path().join("adapter");
        let out_dir = tmp.path().join("merged");
        std::fs::create_dir_all(&base_dir).expect("base");
        std::fs::create_dir_all(&adapter_dir).expect("adapter");

        let w_bytes = bf16_bytes(&[3.0, 4.0, 0.0, 5.0]); // row norms: 5.0, 5.0
        let mut base_views = BTreeMap::new();
        base_views.insert(
            "model.layers.0.self_attn.q_proj.weight".to_owned(),
            TensorView::new(StDtype::BF16, vec![2, 2], &w_bytes).expect("view"),
        );
        std::fs::write(
            base_dir.join("model.safetensors"),
            safetensors::serialize(&base_views, None).expect("ser"),
        )
        .expect("w");
        std::fs::write(base_dir.join("config.json"), r#"{"model_type":"qwen3"}"#).expect("cfg");

        // Zero B so W_combined = W_base; magnitude = [10.0, 2.5] -> row 0 scaled 2x, row 1 0.5x.
        let a_bytes = bf16_bytes(&[1.0, 0.0]);
        let b_bytes = bf16_bytes(&[0.0, 0.0]);
        let m_bytes = bf16_bytes(&[10.0, 2.5]);
        let mut lora_views = BTreeMap::new();
        lora_views.insert(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight".to_owned(),
            TensorView::new(StDtype::BF16, vec![1, 2], &a_bytes).expect("a"),
        );
        lora_views.insert(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight".to_owned(),
            TensorView::new(StDtype::BF16, vec![2, 1], &b_bytes).expect("b"),
        );
        lora_views.insert(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector".to_owned(),
            TensorView::new(StDtype::BF16, vec![2], &m_bytes).expect("m"),
        );
        std::fs::write(
            adapter_dir.join("adapter_model.safetensors"),
            safetensors::serialize(&lora_views, None).expect("ser"),
        )
        .expect("w");
        std::fs::write(
            adapter_dir.join("adapter_config.json"),
            r#"{"r":1,"lora_alpha":2.0}"#,
        )
        .expect("cfg");

        let report = merge_peft_to_safetensors(&base_dir, &adapter_dir, &out_dir).expect("merge");
        assert_eq!(report.fused_projections, 1);
        let merged = std::fs::read(out_dir.join("model.safetensors")).expect("read");
        let st = SafeTensors::deserialize(&merged).expect("deser");
        let (_, got) = decode_f32_tensor(&st, "model.layers.0.self_attn.q_proj.weight").expect("d");
        let expected = [6.0_f32, 8.0, 0.0, 2.5];
        for (g, e) in got.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 0.05, "DoRA merge got {g}, expected {e}");
        }
    }
}
