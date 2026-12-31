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

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use half::bf16;
use tensa_qwen4_backend::{
    Backend, CommandList, GgmlType, GgufMoeWeight, GgufRepo, QuantWeight, Qwen4Backend,
    Qwen4Kernels, Qwen4QuantExt, SafetensorsRepo,
};

use crate::{
    core::DenseBits,
    engine::{
        accelerator::PrefillAcceleratorFactory,
        config::{
            DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID, DEFAULT_VISION_END_TOKEN_ID,
            DEFAULT_VISION_START_TOKEN_ID, NgramLayout, Qwen4Config, RopeParams, TextConfig,
        },
        dflash2::{DFlash2Config, DFlash2Model, dflash2_dir_from_env},
        disk_ple::DiskPleTable,
        error::{EngineError, Result},
        model::{
            GatedResidual, Gdn, Layer, LinearWeight, Mixer, Moe, MoeRoutedWeights, Ple, PleTable,
            Qsa, Qwen4Model,
        },
        vocab::{ModelLoadOptions, VocabProjectionMap, build_zh_en_vocab_keep_ids},
    },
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

fn choose_dense_bits_and_gs(
    ggml_type: GgmlType,
    in_dim: usize,
    dense_bits: DenseBits,
) -> Result<(u32, u32)> {
    let gs = if in_dim.is_multiple_of(64) {
        64
    } else if in_dim.is_multiple_of(32) {
        32
    } else {
        return Err(EngineError::InvalidConfig(format!(
            "GGUF dense projection in_dim={in_dim} must be a multiple of 32"
        )));
    };
    let bits = match dense_bits {
        DenseBits::Bits4 => 4,
        DenseBits::Native | DenseBits::Bits6 => match ggml_type {
            GgmlType::Q4_0 | GgmlType::Q4K | GgmlType::Iq4Nl | GgmlType::Iq4Xs | GgmlType::Q3K => 4,
            _ => 8,
        },
    };
    Ok((bits, gs))
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn load_gguf_bf16_buf<B: Backend>(ctx: &B, repo: &GgufRepo, name: &str) -> Result<B::Buffer> {
    let (_, vals) = repo.load_f32_vec(name)?;
    let bytes = f32_to_bf16_bytes(&vals);
    Ok(ctx.device_buffer_from_slice(&bytes)?)
}

fn load_gguf_ssm_a_log<B: Backend>(ctx: &B, repo: &GgufRepo, name: &str) -> Result<B::Buffer> {
    let (_, vals) = repo.load_f32_vec(name)?;
    // GGUF `ssm_a` stores `-exp(A_log)` (strictly negative), whereas Qwen4's GDN kernel computes
    // `a_exp = exp(a_log[h])` and `g = exp(-a_exp * softplus(a + dt_bias))`.
    let a_log: Vec<f32> = vals.into_iter().map(|v| (-v).max(1e-30).ln()).collect();
    Ok(ctx.device_buffer_from_slice(&a_log)?)
}

fn load_gguf_quant_linear<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    name: &str,
    expected_in_dim: u32,
    dense_bits: DenseBits,
) -> Result<QuantWeight<B>> {
    let (info, vals) = repo.load_f32_vec(name)?;
    let shape = info.row_major_shape();
    let (out_dim, in_dim) = match shape.as_slice() {
        &[rows, cols] => (rows, cols),
        &[cols] => (1_usize, cols),
        other => {
            return Err(EngineError::InvalidConfig(format!(
                "GGUF linear `{name}` expected 1D/2D shape, got {other:?}"
            )));
        }
    };
    if in_dim != expected_in_dim as usize {
        return Err(EngineError::InvalidConfig(format!(
            "GGUF linear `{name}` in_dim={in_dim} != expected {expected_in_dim}"
        )));
    }
    let (bits, gs) = choose_dense_bits_and_gs(info.ggml_type, in_dim, dense_bits)?;
    let bytes = f32_to_bf16_bytes(&vals);
    Ok(QuantWeight::from_bf16_bytes(
        ctx, &bytes, out_dim, in_dim, bits, gs,
    )?)
}

fn load_gguf_quant_concat<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    names: &[&str],
    expected_in_dim: u32,
    dense_bits: DenseBits,
) -> Result<(QuantWeight<B>, Vec<u32>)> {
    let in_dim = expected_in_dim as usize;
    let mut total_rows = 0_usize;
    let mut part_rows = Vec::with_capacity(names.len());
    let mut bf16_all = Vec::new();
    let mut highest_bits = 4_u32;
    let mut gs = 64_u32;

    for &name in names {
        let (info, vals) = repo.load_f32_vec(name)?;
        let shape = info.row_major_shape();
        let (rows, cols) = match shape.as_slice() {
            &[r, c] => (r, c),
            &[c] => (1_usize, c),
            other => {
                return Err(EngineError::InvalidConfig(format!(
                    "GGUF linear `{name}` expected 1D/2D shape, got {other:?}"
                )));
            }
        };
        if cols != in_dim {
            return Err(EngineError::InvalidConfig(format!(
                "GGUF linear `{name}` in_dim={cols} != expected {in_dim}"
            )));
        }
        let (b, g) = choose_dense_bits_and_gs(info.ggml_type, in_dim, dense_bits)?;
        highest_bits = highest_bits.max(b);
        gs = g;
        total_rows = total_rows.checked_add(rows).ok_or_else(|| {
            EngineError::InvalidConfig("concatenated GGUF out_dim overflow".to_owned())
        })?;
        part_rows.push(u32::try_from(rows).map_err(|_| {
            EngineError::InvalidConfig("concatenated GGUF part out_dim exceeds u32".to_owned())
        })?);
        bf16_all.reserve(vals.len().saturating_mul(2));
        for v in vals {
            bf16_all.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
    }

    let qw = QuantWeight::from_bf16_bytes(ctx, &bf16_all, total_rows, in_dim, highest_bits, gs)?;
    Ok((qw, part_rows))
}

#[allow(clippy::too_many_arguments)]
fn load_gguf_hc<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    norm_key: &str,
    down_key: &str,
    up_key: &str,
    tc: &TextConfig,
    emit_inject: bool,
    dense_bits: DenseBits,
) -> Result<GatedResidual<B>> {
    let hc_d = tc
        .hc_count
        .checked_mul(tc.hidden_size)
        .ok_or_else(|| EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned()))?;
    let hc_norm = load_gguf_bf16_buf(ctx, repo, norm_key)?;
    let down = load_gguf_quant_linear(ctx, repo, down_key, hc_d, dense_bits)?;
    let up = load_gguf_quant_linear(ctx, repo, up_key, tc.hc_lowrank_dim, dense_bits)?;
    Ok(GatedResidual {
        hc_norm,
        down: LinearWeight::Raw(down),
        up: LinearWeight::Raw(up),
        emit_inject,
    })
}

fn load_gguf_gdn<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    layer_idx: usize,
    tc: &TextConfig,
    dense_bits: DenseBits,
) -> Result<Gdn<B>> {
    let d = tc.hidden_size;
    let qkv_gate_k = format!("blk.{layer_idx}.attn_qkv_gate.weight");
    let ba_k = format!("blk.{layer_idx}.ssm_beta_alpha.weight");
    let (in_proj, _part_rows) =
        load_gguf_quant_concat(ctx, repo, &[&qkv_gate_k, &ba_k], d, dense_bits)?;

    let conv_dim = (2 * tc.linear_num_key_heads + tc.linear_num_value_heads)
        .checked_mul(tc.linear_key_head_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN conv_dim overflow".to_owned()))?;
    let z_dim = tc
        .linear_num_value_heads
        .checked_mul(tc.linear_value_head_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN z_dim overflow".to_owned()))?;
    let s1 = conv_dim
        .checked_add(z_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN split1 overflow".to_owned()))?;
    let s2 = s1
        .checked_add(tc.linear_num_value_heads)
        .ok_or_else(|| EngineError::InvalidConfig("GDN split2 overflow".to_owned()))?;
    let expected_total = s2
        .checked_add(tc.linear_num_value_heads)
        .ok_or_else(|| EngineError::InvalidConfig("GDN total in_proj overflow".to_owned()))?;
    if in_proj.out_dim != expected_total {
        return Err(EngineError::InvalidConfig(format!(
            "layer {layer_idx} GDN in_proj out_dim={} != expected {expected_total}",
            in_proj.out_dim
        )));
    }

    let conv_w = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ssm_conv1d.weight"))?;
    let a_log = load_gguf_ssm_a_log(ctx, repo, &format!("blk.{layer_idx}.ssm_a"))?;
    let dt_bias = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ssm_dt.bias"))?;
    let norm_w = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ssm_norm.weight"))?;
    let out_proj = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ssm_out.weight"),
        z_dim,
        dense_bits,
    )?;

    Ok(Gdn {
        in_proj: LinearWeight::Raw(in_proj),
        splits: [conv_dim, s1, s2],
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out_proj: LinearWeight::Raw(out_proj),
        lora_in: None,
        lora_out: None,
    })
}

fn load_gguf_qsa<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    layer_idx: usize,
    tc: &TextConfig,
    dense_bits: DenseBits,
) -> Result<Qsa<B>> {
    let d = tc.hidden_size;
    let q_k = format!("blk.{layer_idx}.attn_q.weight");
    let k_k = format!("blk.{layer_idx}.attn_k.weight");
    let v_k = format!("blk.{layer_idx}.attn_v.weight");
    let iq_k = format!("blk.{layer_idx}.indexer.q_proj.weight");
    let ik_k = format!("blk.{layer_idx}.indexer.k_proj.weight");

    let (in_proj, part_rows) =
        load_gguf_quant_concat(ctx, repo, &[&q_k, &k_k, &v_k, &iq_k, &ik_k], d, dense_bits)?;
    let s0 = part_rows[0];
    let s1 = s0
        .checked_add(part_rows[1])
        .ok_or_else(|| EngineError::InvalidConfig("QSA split1 overflow".to_owned()))?;
    let s2 = s1
        .checked_add(part_rows[2])
        .ok_or_else(|| EngineError::InvalidConfig("QSA split2 overflow".to_owned()))?;

    let q_norm = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.attn_q_norm.weight"))?;
    let k_norm = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.attn_k_norm.weight"))?;
    let idx_q_norm =
        load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.indexer.q_norm.weight"))?;
    let idx_k_norm =
        load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.indexer.k_norm.weight"))?;
    let o_in_dim = tc
        .num_attention_heads
        .checked_mul(tc.head_dim)
        .ok_or_else(|| EngineError::InvalidConfig("QSA o_proj in_dim overflow".to_owned()))?;
    let o_proj = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.attn_output.weight"),
        o_in_dim,
        dense_bits,
    )?;

    Ok(Qsa {
        in_proj: LinearWeight::Raw(in_proj),
        splits: [s0, s1, s2],
        q_norm,
        k_norm,
        idx_q_norm,
        idx_k_norm,
        o_proj: LinearWeight::Raw(o_proj),
        lora_in: None,
        lora_o: None,
    })
}

fn load_gguf_moe<B: Backend>(
    ctx: &B,
    repo: &GgufRepo,
    layer_idx: usize,
    tc: &TextConfig,
    dense_bits: DenseBits,
) -> Result<Moe<B>> {
    let d = tc.hidden_size;
    let gate_w = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ffn_gate_inp.weight"))?;

    let gate =
        GgufMoeWeight::from_gguf_repo(ctx, repo, &format!("blk.{layer_idx}.ffn_gate_exps.weight"))?;
    let up =
        GgufMoeWeight::from_gguf_repo(ctx, repo, &format!("blk.{layer_idx}.ffn_up_exps.weight"))?;
    let down =
        GgufMoeWeight::from_gguf_repo(ctx, repo, &format!("blk.{layer_idx}.ffn_down_exps.weight"))?;

    if gate.num_experts != tc.num_experts
        || gate.out_dim != tc.moe_intermediate_size
        || gate.in_dim != d
        || down.num_experts != tc.num_experts
        || down.out_dim != d
        || down.in_dim != tc.moe_intermediate_size
    {
        return Err(EngineError::InvalidConfig(format!(
            "layer {layer_idx} GGUF MoE 3D shape mismatch: gate=({}, {}, {}), down=({}, {}, {}), \
             expected E={}, I={}, D={}",
            gate.num_experts,
            gate.out_dim,
            gate.in_dim,
            down.num_experts,
            down.out_dim,
            down.in_dim,
            tc.num_experts,
            tc.moe_intermediate_size,
            d
        )));
    }

    let sh_g_k = format!("blk.{layer_idx}.ffn_gate_shexp.weight");
    let sh_u_k = format!("blk.{layer_idx}.ffn_up_shexp.weight");
    let (shared_gate_up, _) =
        load_gguf_quant_concat(ctx, repo, &[&sh_g_k, &sh_u_k], d, dense_bits)?;
    let shared_down = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ffn_down_shexp.weight"),
        tc.shared_expert_intermediate_size,
        dense_bits,
    )?;
    let shared_gate = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"),
        d,
        dense_bits,
    )?;

    Ok(Moe {
        gate_w,
        routed: MoeRoutedWeights::Gguf { gate, up, down },
        shared_gate_up: LinearWeight::Raw(shared_gate_up),
        shared_down: LinearWeight::Raw(shared_down),
        shared_gate,
        lora_shared_gate_up: None,
        lora_shared_down: None,
    })
}

fn load_gguf_ple<B: Backend>(
    ctx: &B,
    repo: &Arc<GgufRepo>,
    layer_idx: usize,
    ple_idx: usize,
    tc: &TextConfig,
    dense_bits: DenseBits,
) -> Result<Ple<B>> {
    let layout = NgramLayout::build(
        tc.vocab_size as usize,
        tc.ngram_size,
        tc.heads_per_ngram,
        tc.ngram_vocab_size_base,
        tc.seed,
        ple_idx,
    );
    let num_heads = u32::try_from(layout.ngram_heads).unwrap_or(16);
    let head_dim = tc.hidden_size / num_heads.max(1);

    if !repo.contains("per_layer_token_embd.weight") {
        return Err(EngineError::InvalidConfig(
            "missing GGUF PLE tensor `per_layer_token_embd.weight`: ensure Shard 2 \
             (`*-00002-of-00002.gguf`) is placed in the same directory as Shard 1"
                .to_owned(),
        ));
    }
    let disk = DiskPleTable::from_gguf_repo(
        ctx,
        Arc::clone(repo),
        "per_layer_token_embd.weight",
        &layout,
        head_dim,
        tc.ngram_size,
        tc.heads_per_ngram,
    )?;

    let key_proj = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ple_key.weight"),
        tc.hidden_size,
        dense_bits,
    )?;
    let value_proj = load_gguf_quant_linear(
        ctx,
        repo,
        &format!("blk.{layer_idx}.ple_value.weight"),
        tc.hidden_size,
        dense_bits,
    )?;
    let norm_key = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ple_norm_key.weight"))?;
    let norm_query =
        load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ple_norm_query.weight"))?;
    let norm_conv =
        load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ple_norm_conv.weight"))?;
    let conv_w = load_gguf_bf16_buf(ctx, repo, &format!("blk.{layer_idx}.ple_conv1d.weight"))?;

    Ok(Ple {
        table: PleTable::Disk(disk),
        head_dim,
        bits: 4,
        group_size: 32,
        num_heads,
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv_w,
    })
}

/// Loads a Qwen4-35B-A3B model from a GGUF checkpoint directory (or shard `.gguf` file path).
///
/// # Errors
///
/// Returns [`EngineError`] on missing shards, unsupported GGUF architecture/types, or GPU
/// allocation/kernel loading failures.
#[allow(clippy::too_many_lines)]
pub(crate) fn load_qwen4_from_gguf<B: Qwen4Backend>(
    ctx: Arc<B>,
    model_path: &Path,
    opts: &ModelLoadOptions,
    accel_factory: Option<Arc<dyn PrefillAcceleratorFactory<B>>>,
) -> Result<Qwen4Model<B>> {
    let t0 = Instant::now();
    let companions = discover_gguf_files(model_path)?;
    let repo = Arc::new(GgufRepo::open_files(&companions.main_shards)?);
    let config = config_from_gguf(&repo)?;
    let tc = &config.text_config;

    let pending_accel = accel_factory.as_deref().map(|factory| {
        (
            factory.name().to_owned(),
            factory.spawn_load(model_path, &config, opts),
        )
    });

    // Exclude Shard 2 PLE (`per_layer_token_embd.weight`) from GPU preflight reservation since
    // GGUF PLE is served directly from disk via `DiskPleTable` (0 GiB GPU VRAM).
    let ple_bytes = repo
        .meta("per_layer_token_embd.weight")
        .map_or(0, |m| m.byte_len);
    let est_gpu_bytes = repo.total_file_bytes().saturating_sub(ple_bytes);
    let _load_reservation =
        SafetensorsRepo::preflight_bytes(ctx.as_ref(), est_gpu_bytes, "qwen4-gguf")?;

    let pipes = Qwen4Kernels::load_with_gguf_moe(ctx.as_ref(), true)?;
    let dense_bits = opts.dense_bits;

    let eos_ids = config.all_eos_token_ids();
    let eos_token_id =
        i32::try_from(eos_ids.first().copied().unwrap_or(248_046)).unwrap_or(248_046);

    let embed = load_gguf_quant_linear(
        &*ctx,
        &repo,
        "token_embd.weight",
        tc.hidden_size,
        dense_bits,
    )?;
    let lm_head_key = if repo.contains("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };

    let (vocab_map, mut lm_head) = match opts.vocab_filter {
        crate::core::VocabFilter::All => (
            None,
            load_gguf_quant_linear(&*ctx, &repo, lm_head_key, tc.hidden_size, dense_bits)?,
        ),
        crate::core::VocabFilter::ZhEn => {
            let base_dir = if model_path.is_file() {
                model_path.parent().unwrap_or(model_path)
            } else {
                model_path
            };
            let tok_path = opts
                .tokenizer_path
                .clone()
                .unwrap_or_else(|| base_dir.join("tokenizer.json"));
            let keep_ids = build_zh_en_vocab_keep_ids(&tok_path, tc.vocab_size, &eos_ids)?;
            let vm = VocabProjectionMap::from_keep_ids(&*ctx, &keep_ids, tc.vocab_size)?;
            let (info, all_vals) = repo.load_f32_vec(lm_head_key)?;
            let d = tc.hidden_size as usize;
            let (bits, gs) = choose_dense_bits_and_gs(info.ggml_type, d, dense_bits)?;
            let mut kept_bf16 =
                Vec::with_capacity(keep_ids.len().saturating_mul(d).saturating_mul(2));
            for &id in &keep_ids {
                let row_start = (id as usize).saturating_mul(d);
                let row_slice = all_vals.get(row_start..row_start + d).ok_or_else(|| {
                    EngineError::InvalidConfig(format!(
                        "vocab_filter keep_id {id} out of range for `{lm_head_key}`"
                    ))
                })?;
                for &v in row_slice {
                    kept_bf16.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
            let compacted =
                QuantWeight::from_bf16_bytes(&*ctx, &kept_bf16, keep_ids.len(), d, bits, gs)?;
            (Some(Arc::new(vm)), compacted)
        }
    };

    let mut layers = Vec::with_capacity(tc.num_hidden_layers);
    let mut moe_type_tag = String::new();
    for i in 0..tc.num_hidden_layers {
        let ple = if let Some(ple_idx) = tc.ple_index_for_layer(i) {
            Some(load_gguf_ple(&*ctx, &repo, i, ple_idx, tc, dense_bits)?)
        } else {
            None
        };
        let attn_hc = load_gguf_hc(
            &*ctx,
            &repo,
            &format!("blk.{i}.hc_attn_norm.weight"),
            &format!("blk.{i}.hc_attn_down_inject.weight"),
            &format!("blk.{i}.hc_attn_up.weight"),
            tc,
            true,
            dense_bits,
        )?;
        let mixer = if tc.is_full_attention(i) {
            Mixer::Qsa(load_gguf_qsa(&*ctx, &repo, i, tc, dense_bits)?)
        } else {
            Mixer::Gdn(load_gguf_gdn(&*ctx, &repo, i, tc, dense_bits)?)
        };
        let mlp_hc = load_gguf_hc(
            &*ctx,
            &repo,
            &format!("blk.{i}.hc_ffn_norm.weight"),
            &format!("blk.{i}.hc_ffn_down_inject.weight"),
            &format!("blk.{i}.hc_ffn_up.weight"),
            tc,
            true,
            dense_bits,
        )?;
        let mlp = load_gguf_moe(&*ctx, &repo, i, tc, dense_bits)?;
        if i == 0
            && let MoeRoutedWeights::Gguf { gate, down, .. } = &mlp.routed
        {
            moe_type_tag = format!("{}+{}", gate.ggml_type.name(), down.ggml_type.name());
        }
        layers.push(Layer {
            ple,
            attn_hc,
            mixer,
            mlp_hc,
            mlp,
        });
    }

    let mut final_hc = load_gguf_hc(
        &*ctx,
        &repo,
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        tc,
        false,
        dense_bits,
    )?;

    // Optional SM80+ Marlin repack on converted dense weights + `lm_head`.
    if pipes.has_marlin() {
        let repack_lw = |lw: &mut LinearWeight<B>| -> Result<()> {
            if let LinearWeight::Raw(q) = lw
                && matches!(q.bits, 4 | 6 | 8)
                && matches!(q.group_size, 64 | 128)
                && q.in_dim.is_multiple_of(64)
            {
                let mut batch = ctx.begin_batch()?;
                let m = pipes.marlin_repack_linear(&*ctx, &mut batch, q)?;
                batch.commit_and_wait()?;
                *lw = LinearWeight::Marlin(m);
            }
            Ok(())
        };
        for l in &mut layers {
            repack_lw(&mut l.attn_hc.down)?;
            repack_lw(&mut l.attn_hc.up)?;
            repack_lw(&mut l.mlp_hc.down)?;
            repack_lw(&mut l.mlp_hc.up)?;
            match &mut l.mixer {
                Mixer::Gdn(g) => {
                    repack_lw(&mut g.in_proj)?;
                    repack_lw(&mut g.out_proj)?;
                }
                Mixer::Qsa(qsa) => {
                    repack_lw(&mut qsa.in_proj)?;
                    repack_lw(&mut qsa.o_proj)?;
                }
            }
            repack_lw(&mut l.mlp.shared_gate_up)?;
            repack_lw(&mut l.mlp.shared_down)?;
        }
        repack_lw(&mut final_hc.down)?;
        repack_lw(&mut final_hc.up)?;
    }

    let lm_head_target = opts
        .lm_head_bits
        .target_bits()
        .or_else(|| (dense_bits == DenseBits::Bits4).then_some(4));
    if let Some(target_bits) = lm_head_target
        && lm_head.bits > target_bits
    {
        lm_head = lm_head.requantize(&*ctx, &pipes, target_bits)?;
    }
    let lm_head = if pipes.has_marlin()
        && matches!(lm_head.bits, 4 | 6 | 8)
        && matches!(lm_head.group_size, 64 | 128)
        && lm_head.in_dim.is_multiple_of(64)
    {
        let mut batch = ctx.begin_batch()?;
        let m = pipes.marlin_repack_linear(&*ctx, &mut batch, &lm_head)?;
        batch.commit_and_wait()?;
        LinearWeight::Marlin(m)
    } else {
        LinearWeight::Raw(lm_head)
    };

    let (dflash2_dir_eff, dflash2_fmt_eff) = if let Some(dir) = opts.dflash2_dir.clone() {
        (Some(dir), opts.dflash2_format)
    } else {
        (
            dflash2_dir_from_env(),
            crate::engine::dflash2::DFlash2WeightFormat::from_env(),
        )
    };
    let dflash2 = if let Some(df_dir) = dflash2_dir_eff
        && pipes.has_dflash2()
    {
        let df_cfg = DFlash2Config::from_dir(&df_dir, tc)?;
        let mut mask_emb = vec![0.0_f32; tc.hidden_size as usize];
        let (_, tok_vals) = repo.load_f32_vec("token_embd.weight")?;
        let d = tc.hidden_size as usize;
        let off = (df_cfg.mask_token_id as usize).saturating_mul(d);
        if let Some(src) = tok_vals.get(off..off + d) {
            mask_emb.copy_from_slice(src);
        }
        Some(Arc::new(DFlash2Model::load(
            &*ctx,
            &df_dir,
            tc,
            mask_emb,
            dflash2_fmt_eff,
        )?))
    } else {
        None
    };

    let has_embedded_mtp = repo.contains(&format!(
        "blk.{}.nextn.eh_proj.weight",
        tc.num_hidden_layers
    ));
    if companions.mmproj_path.is_some()
        || companions.mtp_path.is_some()
        || companions.dflash_path.is_some()
        || has_embedded_mtp
    {
        tracing::info!(
            mmproj = ?companions.mmproj_path,
            mtp = ?companions.mtp_path,
            dflash = ?companions.dflash_path,
            has_embedded_mtp,
            "detected optional Qwen4 GGUF companion / embedded MTP artifacts"
        );
    }

    Qwen4Model::assemble_from_gguf_parts(
        ctx,
        pipes,
        config,
        embed,
        layers,
        final_hc,
        lm_head,
        vocab_map,
        dflash2,
        eos_token_id,
        model_path,
        opts,
        pending_accel,
        t0,
        &moe_type_tag,
    )
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]
mod tests {
    use std::io::Write as _;

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    use half::f16;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    use tensa_qwen4_backend::dequantize_iq4_nl_block;
    use tensa_qwen4_backend::{GgmlType, GgufRepo};

    use super::*;

    enum TestKv<'a> {
        Str(&'a str),
        U32(u32),
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        U64(u64),
        F32(f32),
    }

    struct TestTensor<'a> {
        name: &'a str,
        gguf_dims: Vec<u64>,
        ggml_type: GgmlType,
        bytes: Vec<u8>,
    }

    fn write_gguf_file(path: &Path, kvs: &[(&str, TestKv<'_>)], tensors: &[TestTensor<'_>]) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3_u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
            hdr.extend_from_slice(k.as_bytes());
            match v {
                TestKv::Str(s) => {
                    hdr.extend_from_slice(&8_u32.to_le_bytes());
                    hdr.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    hdr.extend_from_slice(s.as_bytes());
                }
                TestKv::U32(x) => {
                    hdr.extend_from_slice(&4_u32.to_le_bytes());
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
                #[cfg(all(target_os = "macos", not(feature = "cuda")))]
                TestKv::U64(x) => {
                    hdr.extend_from_slice(&10_u32.to_le_bytes());
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
                TestKv::F32(x) => {
                    hdr.extend_from_slice(&6_u32.to_le_bytes());
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
        }

        let align = 32_u64;
        let mut rel_off = 0_u64;
        let mut rel_offs = Vec::with_capacity(tensors.len());
        for t in tensors {
            rel_offs.push(rel_off);
            let next = rel_off + (t.bytes.len() as u64);
            rel_off = next.div_ceil(align) * align;
        }
        for (t, &off) in tensors.iter().zip(&rel_offs) {
            hdr.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(t.name.as_bytes());
            hdr.extend_from_slice(&(t.gguf_dims.len() as u32).to_le_bytes());
            for &d in &t.gguf_dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&(t.ggml_type.as_u32()).to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        let pad = (align as usize - (hdr.len() % align as usize)) % align as usize;
        hdr.resize(hdr.len() + pad, 0);

        let mut f = std::fs::File::create(path).expect("create test gguf");
        f.write_all(&hdr).expect("write header");
        for (t, &off) in tensors.iter().zip(&rel_offs) {
            f.write_all(&t.bytes).expect("write tensor");
            let end = off + t.bytes.len() as u64;
            let next = end.div_ceil(align) * align;
            let tpad = (next - end) as usize;
            if tpad > 0 {
                f.write_all(&vec![0_u8; tpad]).expect("write align pad");
            }
        }
        f.flush().expect("flush test gguf");
    }

    fn make_f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    fn make_iq4_nl_row(seed: u32, cols: usize) -> Vec<u8> {
        let nb = cols / 32;
        let mut out = Vec::with_capacity(nb * 18);
        for b in 0..nb {
            let d = f16::from_f32(0.01 * ((seed + b as u32) % 7 + 1) as f32);
            out.extend_from_slice(&d.to_le_bytes());
            for j in 0..16_u8 {
                let lo = ((seed as u8).wrapping_add(j).wrapping_add(b as u8)) & 0x0F;
                let hi = ((seed as u8).wrapping_mul(3).wrapping_add(j)) & 0x0F;
                out.push(lo | (hi << 4));
            }
        }
        out
    }

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    fn make_q8_0_tensor(rows: usize, cols: usize, scale: f32, val: i8) -> Vec<u8> {
        let nb = rows * (cols / 32);
        let mut out = Vec::with_capacity(nb * 34);
        let d = f16::from_f32(scale).to_le_bytes();
        for _ in 0..nb {
            out.extend_from_slice(&d);
            out.extend_from_slice(&[val as u8; 32]);
        }
        out
    }

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    fn make_q5_k_tensor(rows: usize, cols: usize, d_val: f32) -> Vec<u8> {
        let nb = rows * (cols / 256);
        let mut out = Vec::with_capacity(nb * 176);
        let d = f16::from_f32(d_val).to_le_bytes();
        let dmin = f16::from_f32(0.0).to_le_bytes();
        for b in 0..nb {
            out.extend_from_slice(&d);
            out.extend_from_slice(&dmin);
            // scales[12]: low 6 bits = 1 for first 4 groups
            let mut scales = [1_u8; 12];
            scales[4..8].fill(0);
            out.extend_from_slice(&scales);
            // qh[32]
            out.extend_from_slice(&[0_u8; 32]);
            // qs[128]
            let fill = ((b % 5) as u8 + 1) | (((b % 5) as u8 + 1) << 4);
            out.extend_from_slice(&[fill; 128]);
        }
        out
    }

    #[test]
    fn test_should_parse_qwen4exp_config_and_discover_2shard_companions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let s1 = dir.path().join("Qwen4-Test-00001-of-00002.gguf");
        let s2 = dir.path().join("Qwen4-Test-00002-of-00002.gguf");
        let mm = dir.path().join("mmproj-BF16.gguf");
        std::fs::create_dir_all(dir.path().join("MTP")).expect("mkdir MTP");
        let df = dir.path().join("MTP/dflash-BF16.gguf");

        let kvs = [
            ("general.architecture", TestKv::Str("qwen4exp")),
            ("qwen4exp.block_count", TestKv::U32(41)),
            ("qwen4exp.nextn_predict_layers", TestKv::U32(1)),
            ("qwen4exp.embedding_length", TestKv::U32(2048)),
            ("qwen4exp.attention.head_count", TestKv::U32(16)),
            ("qwen4exp.attention.head_count_kv", TestKv::U32(2)),
            ("qwen4exp.attention.key_length", TestKv::U32(256)),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                TestKv::F32(1e-6),
            ),
            ("qwen4exp.hyper_connection.count", TestKv::U32(4)),
            ("qwen4exp.hyper_connection.low_rank", TestKv::U32(256)),
            ("qwen4exp.expert_count", TestKv::U32(256)),
            ("qwen4exp.expert_used_count", TestKv::U32(8)),
            ("qwen4exp.expert_feed_forward_length", TestKv::U32(512)),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                TestKv::U32(512),
            ),
            ("qwen4exp.ssm.group_count", TestKv::U32(16)),
            ("qwen4exp.ssm.time_step_rank", TestKv::U32(32)),
            ("qwen4exp.ssm.state_size", TestKv::U32(128)),
            ("qwen4exp.ssm.inner_size", TestKv::U32(4096)),
            ("qwen4exp.ssm.conv_kernel", TestKv::U32(4)),
            ("qwen4exp.full_attention_interval", TestKv::U32(4)),
            ("qwen4exp.rope.freq_base", TestKv::F32(10_000_000.0)),
            ("qwen4exp.rope.dimension_count", TestKv::U32(64)),
            ("qwen4exp.attention.indexer.head_count", TestKv::U32(4)),
            ("qwen4exp.attention.indexer.key_length", TestKv::U32(128)),
            ("qwen4exp.attention.indexer.top_k", TestKv::U32(2048)),
            ("qwen4exp.ple.ngram_size", TestKv::U32(3)),
            ("qwen4exp.ple.heads_per_ngram", TestKv::U32(8)),
            ("qwen4exp.ple.conv_kernel", TestKv::U32(4)),
            ("qwen4exp.ple.eos_token_id", TestKv::U32(248_044)),
            ("tokenizer.ggml.eos_token_id", TestKv::U32(248_046)),
        ];
        let t1 = [
            TestTensor {
                name: "token_embd.weight",
                gguf_dims: vec![64, 16],
                ggml_type: GgmlType::F32,
                bytes: make_f32_bytes(&vec![0.0; 64 * 16]),
            },
            TestTensor {
                name: "blk.1.ple_key.weight",
                gguf_dims: vec![64, 64],
                ggml_type: GgmlType::F32,
                bytes: make_f32_bytes(&vec![0.0; 64 * 64]),
            },
            TestTensor {
                name: "blk.40.nextn.eh_proj.weight",
                gguf_dims: vec![64, 64],
                ggml_type: GgmlType::F32,
                bytes: make_f32_bytes(&vec![0.0; 64 * 64]),
            },
        ];
        write_gguf_file(&s1, &kvs, &t1);
        write_gguf_file(&s2, &[], &[]);
        std::fs::write(&mm, b"GGUF").expect("mmproj stub");
        std::fs::write(&df, b"GGUF").expect("dflash stub");

        assert!(is_gguf_model_path(dir.path()));
        assert!(is_gguf_model_path(&s1));
        let comp = discover_gguf_files(dir.path()).expect("discover");
        assert_eq!(comp.main_shards.len(), 2);
        assert_eq!(comp.mmproj_path, Some(mm));
        assert_eq!(comp.dflash_path, Some(df));

        // Passing shard 1 directly must also auto-discover shard 2!
        let comp_from_file = discover_gguf_files(&s1).expect("discover from shard 1");
        assert_eq!(comp_from_file.main_shards.len(), 2);

        let repo = GgufRepo::open_files(&comp.main_shards).expect("open repo");
        let cfg = config_from_gguf(&repo).expect("config_from_gguf");
        let tc = &cfg.text_config;
        assert_eq!(tc.num_hidden_layers, 40);
        assert_eq!(tc.hidden_size, 2048);
        assert_eq!(tc.num_experts, 256);
        assert_eq!(tc.num_experts_per_tok, 8);
        assert_eq!(tc.ple_layer_ids, vec![2]);
        assert!(tc.is_full_attention(3));
        assert!(!tc.is_full_attention(0));
        assert_eq!(tc.rotary_dim(), 64);
        assert_eq!(cfg.all_eos_token_ids(), vec![248_046, 248_044]);
    }

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[test]
    fn test_should_lookup_gguf_iq4_nl_disk_ple_matching_dequantizer() {
        let Ok(ctx) = tensa_metal::MetalContext::new() else {
            return;
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let shard = dir.path().join("ple_test.gguf");

        let layout = NgramLayout::build(64, 3, 2, 11, 1234, 0);
        let head_dim = 64_usize;
        let total_rows: usize = layout
            .head_vocab_sizes
            .iter()
            .map(|&s| usize::try_from(s).expect("positive"))
            .sum();

        let mut table_bytes = Vec::with_capacity(total_rows * (head_dim / 32) * 18);
        for r in 0..total_rows {
            table_bytes.extend_from_slice(&make_iq4_nl_row(r as u32 + 1, head_dim));
        }
        write_gguf_file(
            &shard,
            &[],
            &[TestTensor {
                name: "per_layer_token_embd.weight",
                gguf_dims: vec![head_dim as u64, total_rows as u64],
                ggml_type: GgmlType::Iq4Nl,
                bytes: table_bytes.clone(),
            }],
        );

        let repo = Arc::new(GgufRepo::open_file(&shard).expect("open ple gguf"));
        let disk = DiskPleTable::from_gguf_repo(
            &ctx,
            repo,
            "per_layer_token_embd.weight",
            &layout,
            head_dim as u32,
            3,
            2,
        )
        .expect("DiskPleTable::from_gguf_repo");

        let prev_tail = [3_i32, 7_i32];
        let token_ids = [11_i32, 23_i32];
        let mut out_bf16 = vec![0_u16; token_ids.len() * layout.ngram_heads * head_dim];
        let mut new_tail = [0_i32; 2];
        disk.lookup_bf16(&prev_tail, &token_ids, 2, 1.0, &mut out_bf16, &mut new_tail)
            .expect("lookup_bf16");
        assert_eq!(new_tail, [11, 23]);

        // Verify row (s=0, h=0) bit-exact against `dequantize_iq4_nl_block`.
        let mixed = i64::from(token_ids[0]).wrapping_mul(layout.multipliers[0])
            ^ i64::from(prev_tail[1]).wrapping_mul(layout.multipliers[1]);
        let row0 =
            usize::try_from(layout.head_offsets[0] + mixed.rem_euclid(layout.head_vocab_sizes[0]))
                .expect("row0");
        let row_bytes = (head_dim / 32) * 18;
        let raw_row = &table_bytes[row0 * row_bytes..(row0 + 1) * row_bytes];
        let mut expected = [0.0_f32; 64];
        let (chunks, _) = raw_row.as_chunks::<18>();
        let mut b0 = [0.0_f32; 32];
        let mut b1 = [0.0_f32; 32];
        dequantize_iq4_nl_block(&chunks[0], &mut b0);
        dequantize_iq4_nl_block(&chunks[1], &mut b1);
        expected[0..32].copy_from_slice(&b0);
        expected[32..64].copy_from_slice(&b1);
        for (i, &exp_f) in expected.iter().enumerate() {
            assert_eq!(out_bf16[i], bf16::from_f32(exp_f).to_bits());
        }
    }

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[test]
    fn test_should_load_and_run_tiny_2shard_qwen4_gguf_forward_on_gpu() {
        let Ok(ctx) = tensa_metal::MetalContext::new() else {
            return;
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let shard1 = dir.path().join("TinyQwen4-00001-of-00002.gguf");
        let shard2 = dir.path().join("TinyQwen4-00002-of-00002.gguf");

        // Tiny valid 3-layer Qwen4: Layer 0 = GDN, Layer 1 = GDN + PLE, Layer 2 = QSA;
        // D=256, HC=4, LR=64, E=32, top_k=8, I=256, V=64.
        let d = 256_usize;
        let hc = 4_usize;
        let hc_d = hc * d; // 1024
        let lr = 64_usize;
        let vocab = 64_usize;
        let num_experts = 32_usize;
        let top_k = 8_usize;
        let moe_inter = 256_usize;
        let sh_inter = 256_usize;
        // GDN: HK=2, HV=4, Dk=128, Dv=128 -> conv_dim = (4+4)*128 = 1024, z_dim = 512
        let gdn_hk = 2_usize;
        let gdn_hv = 4_usize;
        let gdn_dk = 128_usize;
        let gdn_dv = 128_usize;
        let gdn_conv = (2 * gdn_hk + gdn_hv) * gdn_dk; // 1024
        let gdn_z = gdn_hv * gdn_dv; // 512
        // QSA: HQ=4, HKV=2, Dh=64 -> q=256 (x2 gate = 512), k=128, v=128; idx: nh=2, hd=64 ->
        // iq=128, ik=64
        let qsa_hq = 4_usize;
        let qsa_hkv = 2_usize;
        let qsa_dh = 64_usize;
        let idx_nh = 2_usize;
        let idx_hd = 64_usize;
        // PLE: ngram=3, heads_per_ngram=2 -> 4 heads, head_dim = 256/4 = 64
        let ple_ngram = 3_usize;
        let ple_hpn = 2_usize;
        let ple_base = 11_u64;
        let ple_layout = NgramLayout::build(vocab, ple_ngram, ple_hpn, ple_base, 1234, 0);
        let ple_head_dim = d / ple_layout.ngram_heads; // 64
        let ple_rows: usize = ple_layout
            .head_vocab_sizes
            .iter()
            .map(|&s| usize::try_from(s).expect("pos"))
            .sum();

        let kvs = [
            ("general.architecture", TestKv::Str("qwen4exp")),
            ("qwen4exp.block_count", TestKv::U32(3)),
            ("qwen4exp.embedding_length", TestKv::U32(d as u32)),
            ("qwen4exp.attention.head_count", TestKv::U32(qsa_hq as u32)),
            (
                "qwen4exp.attention.head_count_kv",
                TestKv::U32(qsa_hkv as u32),
            ),
            ("qwen4exp.attention.key_length", TestKv::U32(qsa_dh as u32)),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                TestKv::F32(1e-6),
            ),
            ("qwen4exp.hyper_connection.count", TestKv::U32(hc as u32)),
            ("qwen4exp.hyper_connection.low_rank", TestKv::U32(lr as u32)),
            ("qwen4exp.expert_count", TestKv::U32(num_experts as u32)),
            ("qwen4exp.expert_used_count", TestKv::U32(top_k as u32)),
            (
                "qwen4exp.expert_feed_forward_length",
                TestKv::U32(moe_inter as u32),
            ),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                TestKv::U32(sh_inter as u32),
            ),
            ("qwen4exp.ssm.group_count", TestKv::U32(gdn_hk as u32)),
            ("qwen4exp.ssm.time_step_rank", TestKv::U32(gdn_hv as u32)),
            ("qwen4exp.ssm.state_size", TestKv::U32(gdn_dk as u32)),
            ("qwen4exp.ssm.inner_size", TestKv::U32(gdn_z as u32)),
            ("qwen4exp.ssm.conv_kernel", TestKv::U32(4)),
            ("qwen4exp.full_attention_interval", TestKv::U32(3)),
            ("qwen4exp.rope.freq_base", TestKv::F32(10_000_000.0)),
            ("qwen4exp.rope.dimension_count", TestKv::U32(32)),
            (
                "qwen4exp.attention.indexer.head_count",
                TestKv::U32(idx_nh as u32),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                TestKv::U32(idx_hd as u32),
            ),
            ("qwen4exp.attention.indexer.top_k", TestKv::U32(64)),
            ("qwen4exp.ple.ngram_size", TestKv::U32(ple_ngram as u32)),
            ("qwen4exp.ple.heads_per_ngram", TestKv::U32(ple_hpn as u32)),
            ("qwen4exp.ple.ngram_vocab_size_base", TestKv::U64(ple_base)),
            ("qwen4exp.ple.conv_kernel", TestKv::U32(4)),
            ("tokenizer.ggml.eos_token_id", TestKv::U32(2)),
        ];

        let mut t1: Vec<TestTensor<'_>> = Vec::new();
        fn push_f32<'a>(dst: &mut Vec<TestTensor<'a>>, name: &'a str, dims: Vec<u64>, val: f32) {
            let n: usize = dims.iter().map(|&x| x as usize).product();
            dst.push(TestTensor {
                name,
                gguf_dims: dims,
                ggml_type: GgmlType::F32,
                bytes: make_f32_bytes(&vec![val; n]),
            });
        }
        fn push_q8<'a>(
            dst: &mut Vec<TestTensor<'a>>,
            name: &'a str,
            in_d: usize,
            out_d: usize,
            val: i8,
        ) {
            dst.push(TestTensor {
                name,
                gguf_dims: vec![in_d as u64, out_d as u64],
                ggml_type: GgmlType::Q8_0,
                bytes: make_q8_0_tensor(out_d, in_d, 0.01, val),
            });
        }

        let mut tok_emb = vec![0.0_f32; vocab * d];
        for r in 0..vocab {
            for c in 0..d {
                tok_emb[r * d + c] = 0.02 * (((r + c) % 11) as f32 - 5.0);
            }
        }
        t1.push(TestTensor {
            name: "token_embd.weight",
            gguf_dims: vec![d as u64, vocab as u64],
            ggml_type: GgmlType::F32,
            bytes: make_f32_bytes(&tok_emb),
        });
        let mut out_w = vec![0.0_f32; vocab * d];
        for r in 0..vocab {
            let scale = if r == 17 {
                0.5
            } else {
                0.01 * ((r % 5) as f32 - 2.0)
            };
            for c in 0..d {
                out_w[r * d + c] = scale;
            }
        }
        t1.push(TestTensor {
            name: "output.weight",
            gguf_dims: vec![d as u64, vocab as u64],
            ggml_type: GgmlType::F32,
            bytes: make_f32_bytes(&out_w),
        });
        push_f32(&mut t1, "output_hc_norm.weight", vec![hc_d as u64], 1.0);
        push_q8(&mut t1, "output_hc_down.weight", hc_d, lr, 1);
        push_q8(&mut t1, "output_hc_up.weight", lr, hc_d, 1);

        // Layer 0 (GDN + heterogeneous Q8_0 gate/up + Q5_K down MoE)
        push_f32(&mut t1, "blk.0.hc_attn_norm.weight", vec![hc_d as u64], 1.0);
        push_q8(
            &mut t1,
            "blk.0.hc_attn_down_inject.weight",
            hc_d,
            lr + hc,
            1,
        );
        push_q8(&mut t1, "blk.0.hc_attn_up.weight", lr, hc_d, 1);
        push_q8(
            &mut t1,
            "blk.0.attn_qkv_gate.weight",
            d,
            gdn_conv + gdn_z,
            1,
        );
        push_q8(&mut t1, "blk.0.ssm_beta_alpha.weight", d, 2 * gdn_hv, 1);
        push_f32(
            &mut t1,
            "blk.0.ssm_conv1d.weight",
            vec![4, gdn_conv as u64],
            0.25,
        );
        push_f32(&mut t1, "blk.0.ssm_a", vec![gdn_hv as u64], -1.5);
        push_f32(&mut t1, "blk.0.ssm_dt.bias", vec![gdn_hv as u64], -0.5);
        push_f32(&mut t1, "blk.0.ssm_norm.weight", vec![gdn_dv as u64], 1.0);
        push_q8(&mut t1, "blk.0.ssm_out.weight", gdn_z, d, 1);
        push_f32(&mut t1, "blk.0.hc_ffn_norm.weight", vec![hc_d as u64], 1.0);
        push_q8(&mut t1, "blk.0.hc_ffn_down_inject.weight", hc_d, lr + hc, 1);
        push_q8(&mut t1, "blk.0.hc_ffn_up.weight", lr, hc_d, 1);
        push_f32(
            &mut t1,
            "blk.0.ffn_gate_inp.weight",
            vec![d as u64, num_experts as u64],
            0.05,
        );
        t1.push(TestTensor {
            name: "blk.0.ffn_gate_exps.weight",
            gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
            ggml_type: GgmlType::Q8_0,
            bytes: make_q8_0_tensor(num_experts * moe_inter, d, 0.005, 1),
        });
        t1.push(TestTensor {
            name: "blk.0.ffn_up_exps.weight",
            gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
            ggml_type: GgmlType::Q8_0,
            bytes: make_q8_0_tensor(num_experts * moe_inter, d, 0.005, 1),
        });
        t1.push(TestTensor {
            name: "blk.0.ffn_down_exps.weight",
            gguf_dims: vec![moe_inter as u64, d as u64, num_experts as u64],
            ggml_type: GgmlType::Q5K,
            bytes: make_q5_k_tensor(num_experts * d, moe_inter, 0.005),
        });
        push_q8(&mut t1, "blk.0.ffn_gate_shexp.weight", d, sh_inter, 1);
        push_q8(&mut t1, "blk.0.ffn_up_shexp.weight", d, sh_inter, 1);
        push_q8(&mut t1, "blk.0.ffn_down_shexp.weight", sh_inter, d, 1);
        push_f32(
            &mut t1,
            "blk.0.ffn_gate_inp_shexp.weight",
            vec![d as u64],
            0.01,
        );

        // Layer 1 (PLE + GDN + Q5_K MoE)
        push_q8(&mut t1, "blk.1.ple_key.weight", d, hc_d, 1);
        push_q8(&mut t1, "blk.1.ple_value.weight", d, d, 1);
        push_f32(&mut t1, "blk.1.ple_norm_key.weight", vec![hc_d as u64], 1.0);
        push_f32(
            &mut t1,
            "blk.1.ple_norm_query.weight",
            vec![hc_d as u64],
            1.0,
        );
        push_f32(
            &mut t1,
            "blk.1.ple_norm_conv.weight",
            vec![hc_d as u64],
            1.0,
        );
        push_f32(
            &mut t1,
            "blk.1.ple_conv1d.weight",
            vec![4, hc_d as u64],
            0.25,
        );
        push_f32(&mut t1, "blk.1.hc_attn_norm.weight", vec![hc_d as u64], 1.0);
        push_q8(
            &mut t1,
            "blk.1.hc_attn_down_inject.weight",
            hc_d,
            lr + hc,
            1,
        );
        push_q8(&mut t1, "blk.1.hc_attn_up.weight", lr, hc_d, 1);
        push_q8(
            &mut t1,
            "blk.1.attn_qkv_gate.weight",
            d,
            gdn_conv + gdn_z,
            1,
        );
        push_q8(&mut t1, "blk.1.ssm_beta_alpha.weight", d, 2 * gdn_hv, 1);
        push_f32(
            &mut t1,
            "blk.1.ssm_conv1d.weight",
            vec![4, gdn_conv as u64],
            0.25,
        );
        push_f32(&mut t1, "blk.1.ssm_a", vec![gdn_hv as u64], -1.5);
        push_f32(&mut t1, "blk.1.ssm_dt.bias", vec![gdn_hv as u64], -0.5);
        push_f32(&mut t1, "blk.1.ssm_norm.weight", vec![gdn_dv as u64], 1.0);
        push_q8(&mut t1, "blk.1.ssm_out.weight", gdn_z, d, 1);
        push_f32(&mut t1, "blk.1.hc_ffn_norm.weight", vec![hc_d as u64], 1.0);
        push_q8(&mut t1, "blk.1.hc_ffn_down_inject.weight", hc_d, lr + hc, 1);
        push_q8(&mut t1, "blk.1.hc_ffn_up.weight", lr, hc_d, 1);
        push_f32(
            &mut t1,
            "blk.1.ffn_gate_inp.weight",
            vec![d as u64, num_experts as u64],
            0.05,
        );
        t1.push(TestTensor {
            name: "blk.1.ffn_gate_exps.weight",
            gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
            ggml_type: GgmlType::Q5K,
            bytes: make_q5_k_tensor(num_experts * moe_inter, d, 0.005),
        });
        t1.push(TestTensor {
            name: "blk.1.ffn_up_exps.weight",
            gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
            ggml_type: GgmlType::Q5K,
            bytes: make_q5_k_tensor(num_experts * moe_inter, d, 0.005),
        });
        t1.push(TestTensor {
            name: "blk.1.ffn_down_exps.weight",
            gguf_dims: vec![moe_inter as u64, d as u64, num_experts as u64],
            ggml_type: GgmlType::Q5K,
            bytes: make_q5_k_tensor(num_experts * d, moe_inter, 0.005),
        });
        push_q8(&mut t1, "blk.1.ffn_gate_shexp.weight", d, sh_inter, 1);
        push_q8(&mut t1, "blk.1.ffn_up_shexp.weight", d, sh_inter, 1);
        push_q8(&mut t1, "blk.1.ffn_down_shexp.weight", sh_inter, d, 1);
        push_f32(
            &mut t1,
            "blk.1.ffn_gate_inp_shexp.weight",
            vec![d as u64],
            0.01,
        );

        // Layer 2 (QSA + Q5_K MoE)
        push_f32(&mut t1, "blk.2.hc_attn_norm.weight", vec![hc_d as u64], 1.0);
        push_q8(
            &mut t1,
            "blk.2.hc_attn_down_inject.weight",
            hc_d,
            lr + hc,
            1,
        );
        push_q8(&mut t1, "blk.2.hc_attn_up.weight", lr, hc_d, 1);
        push_q8(&mut t1, "blk.2.attn_q.weight", d, 2 * qsa_hq * qsa_dh, 1);
        push_q8(&mut t1, "blk.2.attn_k.weight", d, qsa_hkv * qsa_dh, 1);
        push_q8(&mut t1, "blk.2.attn_v.weight", d, qsa_hkv * qsa_dh, 1);
        push_q8(
            &mut t1,
            "blk.2.indexer.q_proj.weight",
            d,
            idx_nh * idx_hd,
            1,
        );
        push_q8(&mut t1, "blk.2.indexer.k_proj.weight", d, idx_hd, 1);
        push_f32(
            &mut t1,
            "blk.2.attn_q_norm.weight",
            vec![qsa_dh as u64],
            1.0,
        );
        push_f32(
            &mut t1,
            "blk.2.attn_k_norm.weight",
            vec![qsa_dh as u64],
            1.0,
        );
        push_f32(
            &mut t1,
            "blk.2.indexer.q_norm.weight",
            vec![idx_hd as u64],
            1.0,
        );
        push_f32(
            &mut t1,
            "blk.2.indexer.k_norm.weight",
            vec![idx_hd as u64],
            1.0,
        );
        push_q8(&mut t1, "blk.2.attn_output.weight", qsa_hq * qsa_dh, d, 1);
        push_f32(&mut t1, "blk.2.hc_ffn_norm.weight", vec![hc_d as u64], 1.0);
        push_q8(&mut t1, "blk.2.hc_ffn_down_inject.weight", hc_d, lr + hc, 1);
        push_q8(&mut t1, "blk.2.hc_ffn_up.weight", lr, hc_d, 1);
        push_f32(
            &mut t1,
            "blk.2.ffn_gate_inp.weight",
            vec![d as u64, num_experts as u64],
            0.05,
        );
        t1.push(TestTensor {
            name: "blk.2.ffn_gate_exps.weight",
            gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
            ggml_type: GgmlType::Q5K,
            bytes: make_q5_k_tensor(num_experts * moe_inter, d, 0.005),
        });
        t1.push(TestTensor {
            name: "blk.2.ffn_up_exps.weight",
            gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
            ggml_type: GgmlType::Q5K,
            bytes: make_q5_k_tensor(num_experts * moe_inter, d, 0.005),
        });
        t1.push(TestTensor {
            name: "blk.2.ffn_down_exps.weight",
            gguf_dims: vec![moe_inter as u64, d as u64, num_experts as u64],
            ggml_type: GgmlType::Q5K,
            bytes: make_q5_k_tensor(num_experts * d, moe_inter, 0.005),
        });
        push_q8(&mut t1, "blk.2.ffn_gate_shexp.weight", d, sh_inter, 1);
        push_q8(&mut t1, "blk.2.ffn_up_shexp.weight", d, sh_inter, 1);
        push_q8(&mut t1, "blk.2.ffn_down_shexp.weight", sh_inter, d, 1);
        push_f32(
            &mut t1,
            "blk.2.ffn_gate_inp_shexp.weight",
            vec![d as u64],
            0.01,
        );

        write_gguf_file(&shard1, &kvs, &t1);

        // Shard 2: IQ4_NL `per_layer_token_embd.weight`
        let mut ple_bytes = Vec::with_capacity(ple_rows * (ple_head_dim / 32) * 18);
        for r in 0..ple_rows {
            ple_bytes.extend_from_slice(&make_iq4_nl_row(r as u32 + 1, ple_head_dim));
        }
        write_gguf_file(
            &shard2,
            &[],
            &[TestTensor {
                name: "per_layer_token_embd.weight",
                gguf_dims: vec![ple_head_dim as u64, ple_rows as u64],
                ggml_type: GgmlType::Iq4Nl,
                bytes: ple_bytes,
            }],
        );

        let opts = ModelLoadOptions {
            startup_page_in: false,
            ..ModelLoadOptions::default()
        };
        let model = Qwen4Model::from_dir_on(Arc::new(ctx), dir.path(), &opts)
            .expect("load tiny 2-shard Qwen4 GGUF model");
        let report = model
            .generate_greedy(&[5, 9, 13], 3, &[2])
            .expect("greedy generate on GGUF Qwen4");
        assert_eq!(report.token_ids.len(), 3);
        for &tok in &report.token_ids {
            assert!(
                (tok as usize) < vocab,
                "generated token {tok} >= vocab {vocab}"
            );
        }
    }
}
