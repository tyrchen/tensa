//! Native GGUF loader for Qwen4-35B-A3B checkpoints (`unsloth/Qwen4-35B-A3B-GGUF` `UD-*`,
//! `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, etc., `clade:RFC-176`, `clade:DES-602`).
//!
//! Hybrid architecture designed to keep both quality and peak single-GPU efficiency:
//! - **Shard 2 PLE (`per_layer_token_embd.weight`, e.g. 10.73 GiB `IQ4_NL`)**: stays 100% on disk
//!   via [`DiskPleTable::from_gguf_repo`] (0 GiB GPU VRAM, QD=16 `pread` + 512 MiB hot row cache).
//! - **256-expert routed MoE (`blk.{i}.ffn_{gate,up,down}_exps.weight`, ~85% of Shard 1)**: kept
//!   natively in packed 3D GGUF blocks (`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL`, `Q4_0`,
//!   `Q8_0`) and executed directly through `tensa-ops` [`tensa_qwen4_backend::SharedGgufMoeOps`]
//!   with zero re-quantization loss and full heterogeneous per-tensor precision preservation!
//! - **Dense projections (`token_embd`, `output`, `hc_*`, `attn_*`, `ssm_*`, `ple_{key,value}`,
//!   `ffn_*_shexp`)**: converted cleanly to native [`QuantWeight`] (`Q8` g64 or `Q4` g64, plus
//!   optional SM80+ Marlin repack) so all fused Qwen4 kernels (`hc_up_post_mix`,
//!   `moe_shared_fused`, `lm_head_argmax`, LoRA, PrefixCache, Tree Verify) run unchanged.

use std::path::{Path, PathBuf};

use tensa_qwen4_backend::GgufRepo;

use crate::engine::{
    config::{
        DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID, DEFAULT_VISION_END_TOKEN_ID,
        DEFAULT_VISION_START_TOKEN_ID, Qwen4Config, RopeParams, TextConfig,
    },
    error::{EngineError, Result},
};

/// Companion GGUF artifacts discovered alongside the main Qwen4 GGUF checkpoint shards.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufCompanions {
    /// Main model shard paths in sorted order (e.g. `*-00001-of-00002.gguf`,
    /// `*-00002-of-00002.gguf`).
    pub main_shards: Vec<PathBuf>,
    /// Optional multimodal projector (`mmproj-*.gguf`) discovered in the same directory.
    pub mmproj_path: Option<PathBuf>,
    /// Optional standalone MTP draft GGUF (`MTP/mtp*.gguf` or `mtp*.gguf`).
    pub mtp_path: Option<PathBuf>,
    /// Optional DFlash2 draft GGUF (`MTP/dflash*.gguf` or `dflash*.gguf`).
    pub dflash_path: Option<PathBuf>,
}

/// Returns `true` when `path` points to a `.gguf` file or a directory containing GGUF checkpoint
/// shards (and no `config.json` + `.safetensors` primary checkpoint).
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn is_gguf_model_path(path: &Path) -> bool {
    if path.is_file() {
        return path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    }
    if !path.is_dir() {
        return false;
    }
    if path.join("config.json").is_file() {
        // Prefer SafeTensors when a directory explicitly holds a SafeTensors checkpoint.
        if let Ok(rd) = std::fs::read_dir(path) {
            for entry in rd.flatten() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.ends_with(".safetensors"))
                {
                    return false;
                }
            }
        }
    }
    discover_gguf_files(path).is_ok_and(|c| !c.main_shards.is_empty())
}

/// Classifies `.gguf` files in `path` (directory or single `.gguf` file) into main model shards
/// vs companion `mmproj` / `mtp` / `dflash` files.
///
/// When `path` is a single sharded `.gguf` file (matching `*-00001-of-0000N.gguf`), sibling
/// shards with the same stem prefix in the parent directory are automatically discovered so
/// Shard 2 (`per_layer_token_embd.weight`) is attached seamlessly.
///
/// # Errors
///
/// Returns [`EngineError::InvalidConfig`] if no main `.gguf` shard is found.
#[allow(clippy::disallowed_methods)]
pub fn discover_gguf_files(path: &Path) -> Result<GgufCompanions> {
    let mut out = GgufCompanions::default();
    if path.is_file() {
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            return Err(EngineError::InvalidConfig(format!(
                "invalid GGUF file path: {}",
                path.display()
            )));
        };
        if !fname.ends_with(".gguf") {
            return Err(EngineError::InvalidConfig(format!(
                "expected .gguf file, got {}",
                path.display()
            )));
        }
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        if let Some((prefix, _)) = split_shard_stem(fname) {
            if let Ok(rd) = std::fs::read_dir(parent) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if !p.is_file() {
                        continue;
                    }
                    let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                        continue;
                    };
                    if name.ends_with(".gguf")
                        && split_shard_stem(&name).is_some_and(|(pfx, _)| pfx == prefix)
                    {
                        out.main_shards.push(p);
                    }
                }
            }
            out.main_shards.sort();
        }
        if out.main_shards.is_empty() {
            out.main_shards.push(path.to_path_buf());
        }
        scan_companions_in_dir(parent, &mut out);
        return Ok(out);
    }

    if !path.is_dir() {
        return Err(EngineError::InvalidConfig(format!(
            "GGUF path does not exist: {}",
            path.display()
        )));
    }
    let mut main = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !name.ends_with(".gguf") {
            continue;
        }
        let low = name.to_ascii_lowercase();
        if low.starts_with("mmproj") {
            if out.mmproj_path.is_none() {
                out.mmproj_path = Some(p);
            }
        } else if low.starts_with("dflash") {
            if out.dflash_path.is_none() {
                out.dflash_path = Some(p);
            }
        } else if low.starts_with("mtp") {
            if out.mtp_path.is_none() {
                out.mtp_path = Some(p);
            }
        } else {
            main.push(p);
        }
    }
    main.sort();
    out.main_shards = main;
    scan_companions_in_dir(path, &mut out);

    if out.main_shards.is_empty() {
        return Err(EngineError::InvalidConfig(format!(
            "no main .gguf model shards found in {}",
            path.display()
        )));
    }
    Ok(out)
}

#[allow(clippy::disallowed_methods)]
fn scan_companions_in_dir(dir: &Path, out: &mut GgufCompanions) {
    let scan_dirs = [dir.to_path_buf(), dir.join("MTP"), dir.join("mtp")];
    for d in &scan_dirs {
        let Ok(rd) = std::fs::read_dir(d) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if !p.is_file() {
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let low = name.to_ascii_lowercase();
            if !low.ends_with(".gguf") {
                continue;
            }
            if low.starts_with("mmproj") && out.mmproj_path.is_none() {
                out.mmproj_path = Some(p);
            } else if low.starts_with("dflash") && out.dflash_path.is_none() {
                out.dflash_path = Some(p);
            } else if low.starts_with("mtp") && out.mtp_path.is_none() {
                out.mtp_path = Some(p);
            }
        }
    }
}

/// Splits `Foo-00001-of-00002.gguf` into `Some(("Foo", 1))`.
fn split_shard_stem(filename: &str) -> Option<(&str, u32)> {
    let stem = filename.strip_suffix(".gguf")?;
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, idx_str) = before_of.rsplit_once('-')?;
    if idx_str.len() != 5 || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: u32 = idx_str.parse().ok()?;
    Some((prefix, idx))
}

fn req_u32(repo: &GgufRepo, key: &str) -> Result<u32> {
    repo.get_u32(key).ok_or_else(|| {
        EngineError::InvalidConfig(format!("missing required GGUF metadata key `{key}`"))
    })
}

/// Builds a [`Qwen4Config`] from `qwen4exp.*` (or `qwen4.*`) GGUF header metadata and tensor
/// shapes.
///
/// # Errors
///
/// Returns [`EngineError::InvalidConfig`] if `general.architecture` is not Qwen4 or required
/// architectural dimensions are missing.
pub fn config_from_gguf(repo: &GgufRepo) -> Result<Qwen4Config> {
    let arch = repo.architecture().unwrap_or("qwen4exp");
    if !matches!(arch, "qwen4exp" | "qwen4") {
        return Err(EngineError::InvalidConfig(format!(
            "unsupported GGUF architecture `{arch}` for tensa-qwen4 (expected `qwen4exp` or \
             `qwen4`)"
        )));
    }
    let k = |suffix: &str| format!("{arch}.{suffix}");

    let raw_blocks = req_u32(repo, &k("block_count"))? as usize;
    let nextn = repo.get_u32(&k("nextn_predict_layers")).unwrap_or(0) as usize;
    let num_hidden_layers = if nextn > 0
        && raw_blocks > nextn
        && repo.contains(&format!("blk.{}.nextn.eh_proj.weight", raw_blocks - nextn))
    {
        raw_blocks - nextn
    } else {
        raw_blocks
    };
    if num_hidden_layers == 0 {
        return Err(EngineError::InvalidConfig(
            "GGUF block_count resolved to 0 decoder layers".to_owned(),
        ));
    }

    let hidden_size = req_u32(repo, &k("embedding_length"))?;
    let vocab_size = if let Some(tok_meta) = repo.meta("token_embd.weight") {
        let shape = tok_meta.row_major_shape();
        u32::try_from(*shape.first().unwrap_or(&0)).map_err(|_| {
            EngineError::InvalidConfig("token_embd.weight vocab_size exceeds u32".to_owned())
        })?
    } else {
        req_u32(repo, &k("vocab_size"))?
    };

    let num_attention_heads = req_u32(repo, &k("attention.head_count"))?;
    let num_key_value_heads = req_u32(repo, &k("attention.head_count_kv"))?;
    let head_dim = repo.get_u32(&k("attention.key_length")).unwrap_or(256);
    let rms_norm_eps = repo
        .get_f32(&k("attention.layer_norm_rms_epsilon"))
        .unwrap_or(1e-6);
    let hc_count = repo.get_u32(&k("hyper_connection.count")).unwrap_or(4);
    let hc_lowrank_dim = repo.get_u32(&k("hyper_connection.low_rank")).unwrap_or(256);

    let num_experts = req_u32(repo, &k("expert_count"))?;
    let num_experts_per_tok = req_u32(repo, &k("expert_used_count"))?;
    let moe_intermediate_size = req_u32(repo, &k("expert_feed_forward_length"))?;
    let shared_expert_intermediate_size = repo
        .get_u32(&k("expert_shared_feed_forward_length"))
        .unwrap_or(moe_intermediate_size);

    let linear_num_key_heads = repo.get_u32(&k("ssm.group_count")).unwrap_or(16);
    let linear_num_value_heads = repo.get_u32(&k("ssm.time_step_rank")).unwrap_or(32);
    let linear_key_head_dim = repo.get_u32(&k("ssm.state_size")).unwrap_or(128);
    let linear_value_head_dim = repo
        .get_u32(&k("ssm.inner_size"))
        .map_or(linear_key_head_dim, |inner| {
            inner / linear_num_value_heads.max(1)
        });
    let linear_conv_kernel_dim = repo.get_u32(&k("ssm.conv_kernel")).unwrap_or(4);

    let full_attn_interval = repo
        .get_u32(&k("full_attention_interval"))
        .unwrap_or(4)
        .max(1) as usize;
    let mut layer_types = Vec::with_capacity(num_hidden_layers);
    let mut ple_layer_ids = Vec::new();
    for i in 0..num_hidden_layers {
        let is_qsa = if repo.contains(&format!("blk.{i}.attn_q.weight")) {
            true
        } else if repo.contains(&format!("blk.{i}.ssm_a"))
            || repo.contains(&format!("blk.{i}.attn_qkv_gate.weight"))
        {
            false
        } else {
            (i + 1).is_multiple_of(full_attn_interval)
        };
        layer_types.push(if is_qsa {
            "full_attention".to_owned()
        } else {
            "linear_attention".to_owned()
        });
        if repo.contains(&format!("blk.{i}.ple_key.weight")) {
            ple_layer_ids.push(i + 1);
        }
    }

    let rope_theta = repo.get_f32(&k("rope.freq_base")).unwrap_or(10_000_000.0);
    let rotary_dim = repo.get_u32(&k("rope.dimension_count")).unwrap_or(64);
    #[allow(clippy::cast_precision_loss)]
    let partial_rotary_factor = (rotary_dim as f32) / (head_dim.max(1) as f32);

    let ngram_size = repo.get_u32(&k("ple.ngram_size")).unwrap_or(3) as usize;
    let heads_per_ngram = repo.get_u32(&k("ple.heads_per_ngram")).unwrap_or(8) as usize;
    let ple_conv_kernel_size = repo.get_u32(&k("ple.conv_kernel")).unwrap_or(4);
    let ngram_vocab_size_base = repo
        .get_u64(&k("ple.ngram_vocab_size_base"))
        .unwrap_or(10_000_000);
    let seed = repo.get_u64(&k("ple.seed")).unwrap_or(1234);

    let indexer_n_heads = repo
        .get_u32(&k("attention.indexer.head_count"))
        .unwrap_or(4);
    let indexer_head_dim = repo
        .get_u32(&k("attention.indexer.key_length"))
        .unwrap_or(128);
    let indexer_budget = repo.get_u32(&k("attention.indexer.top_k")).unwrap_or(2048);
    let indexer_compress_ratio = repo
        .get_u32(&k("attention.indexer.compress_ratio"))
        .unwrap_or(4);

    let mut eos_list = Vec::new();
    for eos_key in ["tokenizer.ggml.eos_token_id", &k("ple.eos_token_id")] {
        if let Some(id) = repo.get_u32(eos_key)
            && !eos_list.contains(&id)
        {
            eos_list.push(id);
        }
    }
    let eos_val = if eos_list.is_empty() {
        None
    } else {
        Some(serde_json::Value::Array(
            eos_list
                .into_iter()
                .map(|id| serde_json::Value::Number(id.into()))
                .collect(),
        ))
    };

    let image_token_id = repo
        .get_u32(&k("ple.image_token_id"))
        .unwrap_or(DEFAULT_IMAGE_TOKEN_ID);
    let tie_word_embeddings = !repo.contains("output.weight");

    Ok(Qwen4Config {
        text_config: TextConfig {
            hidden_size,
            num_hidden_layers,
            vocab_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            hc_count,
            hc_lowrank_dim,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            linear_output_gate: None,
            hidden_act: "silu".to_owned(),
            layer_types,
            rope_parameters: RopeParams {
                rope_theta,
                partial_rotary_factor,
                ..RopeParams::default()
            },
            eos_token_id: eos_val.clone(),
            ple_layer_ids,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            seed,
            ple_conv_kernel_size,
            tie_word_embeddings,
            indexer_n_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
        },
        vision_config: None,
        quantization: None,
        eos_token_id: eos_val,
        vision_start_token_id: DEFAULT_VISION_START_TOKEN_ID,
        vision_end_token_id: DEFAULT_VISION_END_TOKEN_ID,
        image_token_id,
        video_token_id: DEFAULT_VIDEO_TOKEN_ID,
    })
}

mod companions;
#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]
mod tests;
mod weights;

pub use companions::load_gguf_mmproj_vision_config;
pub(crate) use weights::load_qwen4_from_gguf;
