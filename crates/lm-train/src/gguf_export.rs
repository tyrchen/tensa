//! Pure-Rust, zero-Python 2-pass streaming GGUF v3 binary exporter (`clade:DES-560` §3,
//! `clade:PLAN-131` Phase 3.3).
//!
//! Converts a dense HuggingFace Safetensors checkpoint (`model.safetensors` or sharded
//! `model.safetensors.index.json` + `config.json`) directly into a 32-byte-aligned GGUF v3 file
//! compatible with `llama.cpp`, `Ollama`, and `LM Studio` (`F16`, `Q8_0`, or `Q4_0`):
//! - **Pass 1** parses only safetensors JSON headers to compute exact tensor names, shapes, target
//!   types, and 32-byte-aligned offsets without holding model weights in RAM.
//! - **Pass 2** streams shard-by-shard / tensor-by-tensor directly through quantization into a
//!   buffered sibling temp file + streaming BLAKE3 hasher, calls `sync_all()`, and atomically
//!   renames into place.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    str::FromStr,
    sync::atomic::{AtomicU64, Ordering},
};

use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use tensa_core::ShardIndex;

use crate::{
    config::{CausalLmConfig, CausalLmFamily},
    error::{LmTrainError, Result},
};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const GGUF_ALIGNMENT: usize = 32;
const Q_BLOCK_SIZE: usize = 32;
const MAX_ST_HEADER_BYTES: usize = 64 * 1024 * 1024;
const MAX_GGUF_NDIMS: usize = 16;
const MAX_GGUF_KV_COUNT: u64 = 100_000;
const MAX_GGUF_TENSOR_COUNT: u64 = 1_000_000;

// Standard GGUF metadata value type tags.
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_STRING: u32 = 8;

// Standard GGML tensor type IDs.
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q8_0: u32 = 8;

static GGUF_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Target weight quantization format for [`export_safetensors_to_gguf`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GgufQuantType {
    /// IEEE-754 16-bit floating point (`file_type = 1`).
    F16,
    /// Block-32 symmetric 8-bit integer (`f16 scale + 32×i8`, `34 B / 32 elems`, `file_type = 7`).
    #[default]
    Q8_0,
    /// Block-32 symmetric 4-bit integer (`f16 scale + 16×u8 nibbles`, `18 B / 32 elems`,
    /// `file_type = 2`).
    Q4_0,
}

impl GgufQuantType {
    /// GGUF `general.file_type` enum code.
    #[must_use]
    pub const fn file_type_id(self) -> u32 {
        match self {
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 7,
        }
    }

    /// Lowercase CLI / API identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

impl FromStr for GgufQuantType {
    type Err = LmTrainError;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            other => Err(LmTrainError::InvalidInput(format!(
                "invalid GGUF quant `{other}`: expected `f16`, `q8_0`, or `q4_0`"
            ))),
        }
    }
}

/// Configuration for [`export_safetensors_to_gguf`].
#[derive(Debug, Clone)]
pub struct GgufExportConfig {
    /// Source HuggingFace checkpoint directory containing `config.json` and `*.safetensors`.
    pub model_dir: PathBuf,
    /// Destination `.gguf` file path (written atomically via sibling temp file).
    pub out_file: PathBuf,
    /// Target GGUF quantization type (`F16`, `Q8_0`, or `Q4_0`).
    pub quant: GgufQuantType,
    /// Optional human-readable model name recorded in `general.name`.
    pub model_name: Option<String>,
}

/// Summary returned by [`export_safetensors_to_gguf`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufExportReport {
    /// Destination `.gguf` file path.
    pub out_file: String,
    /// GGUF `general.architecture` identifier.
    pub architecture: String,
    /// Applied quantization format (`"f16"`, `"q8_0"`, or `"q4_0"`).
    pub quant: String,
    /// Total tensors written to the GGUF container.
    pub tensor_count: usize,
    /// Number of 2D tensors quantized in `Q8_0` or `Q4_0`.
    pub quantized_tensors: usize,
    /// Number of 1D / norm / non-32-aligned tensors preserved in `F16` / `F32`.
    pub unquantized_tensors: usize,
    /// Total GGUF file size in bytes.
    pub total_bytes: u64,
    /// BLAKE3 hex digest of the exported `.gguf` file.
    pub blake3_hex: String,
}

/// Parsed GGUF v3 header summary returned by [`parse_gguf_header`] for validation & testing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufHeaderSummary {
    /// Container format version (`3`).
    pub version: u32,
    /// Number of tensors declared in the header.
    pub tensor_count: u64,
    /// Number of metadata KV entries declared in the header.
    pub kv_count: u64,
    /// Decoded metadata key names.
    pub kv_keys: Vec<String>,
    /// Decoded tensor descriptors `(name, dims_gguf_order, ggml_type, rel_offset)`.
    pub tensors: Vec<(String, Vec<u64>, u32, u64)>,
    /// Byte offset where the 32-byte-aligned tensor data section starts.
    pub data_section_offset: u64,
}

#[derive(Debug, Clone)]
enum GgufMetaValue {
    U32(u32),
    F32(f32),
    Str(String),
}

/// Maps a standard HuggingFace Causal LM tensor name to its canonical GGUF tensor name.
#[must_use]
pub fn map_hf_name_to_gguf(hf_name: &str) -> String {
    let trimmed = hf_name.strip_prefix("language_model.").unwrap_or(hf_name);
    match trimmed {
        "model.embed_tokens.weight" => "token_embd.weight".to_owned(),
        "model.norm.weight" => "output_norm.weight".to_owned(),
        "lm_head.weight" => "output.weight".to_owned(),
        _ => {
            if let Some(rest) = trimmed.strip_prefix("model.layers.")
                && let Some((layer_str, suffix)) = rest.split_once('.')
            {
                let mapped = match suffix {
                    "input_layernorm.weight" => Some("attn_norm.weight"),
                    "post_attention_layernorm.weight" => Some("ffn_norm.weight"),
                    "pre_feedforward_layernorm.weight" => Some("ffn_norm.weight"),
                    "post_feedforward_layernorm.weight" => Some("post_ffw_norm.weight"),
                    "self_attn.q_proj.weight" => Some("attn_q.weight"),
                    "self_attn.q_proj.bias" => Some("attn_q.bias"),
                    "self_attn.k_proj.weight" => Some("attn_k.weight"),
                    "self_attn.k_proj.bias" => Some("attn_k.bias"),
                    "self_attn.v_proj.weight" => Some("attn_v.weight"),
                    "self_attn.v_proj.bias" => Some("attn_v.bias"),
                    "self_attn.o_proj.weight" => Some("attn_output.weight"),
                    "self_attn.o_proj.bias" => Some("attn_output.bias"),
                    "self_attn.q_norm.weight" => Some("attn_q_norm.weight"),
                    "self_attn.k_norm.weight" => Some("attn_k_norm.weight"),
                    "mlp.gate_proj.weight" => Some("ffn_gate.weight"),
                    "mlp.up_proj.weight" => Some("ffn_up.weight"),
                    "mlp.down_proj.weight" => Some("ffn_down.weight"),
                    _ => None,
                };
                if let Some(m) = mapped {
                    return format!("blk.{layer_str}.{m}");
                }
            }
            trimmed.to_owned()
        }
    }
}

/// Quantizes `src` FP32 values (length MUST be a multiple of 32) into llama.cpp `Q8_0` blocks
/// (`f16 scale (2B) + 32 × i8 (32B) = 34 B` per 32 elements).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn quantize_q8_0_blocks(src: &[f32]) -> Vec<u8> {
    let n_blocks = src.len() / Q_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * 34);
    for blk in src.as_chunks::<Q_BLOCK_SIZE>().0 {
        let mut amax = 0.0_f32;
        for &v in blk {
            let a = v.abs();
            if a.is_finite() && a > amax {
                amax = a;
            }
        }
        let d_f16 = f16::from_f32(amax / 127.0);
        let d_quant = d_f16.to_f32();
        let inv_d = if d_quant > 0.0 { 1.0 / d_quant } else { 0.0 };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in blk {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q.to_ne_bytes()[0]);
        }
    }
    out
}

/// Quantizes `src` FP32 values (length MUST be a multiple of 32) into llama.cpp `Q4_0` blocks
/// (`f16 scale (2B) + 16 × u8 packed nibbles (low = [0..16], high = [16..32], offset +8) = 18 B`).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn quantize_q4_0_blocks(src: &[f32]) -> Vec<u8> {
    let n_blocks = src.len() / Q_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * 18);
    for blk in src.as_chunks::<Q_BLOCK_SIZE>().0 {
        let mut amax = 0.0_f32;
        let mut signed_max = 0.0_f32;
        for &v in blk {
            let a = v.abs();
            if a.is_finite() && a > amax {
                amax = a;
                signed_max = v;
            }
        }
        let d_f16 = f16::from_f32(signed_max / -8.0);
        let d_quant = d_f16.to_f32();
        let inv_d = if d_quant.abs() > 0.0 {
            1.0 / d_quant
        } else {
            0.0
        };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for j in 0..16 {
            let q0 = ((blk[j] * inv_d + 8.5).floor().clamp(0.0, 15.0)) as u8;
            let q1 = ((blk[j + 16] * inv_d + 8.5).floor().clamp(0.0, 15.0)) as u8;
            out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
enum RawStDtype {
    F32,
    BF16,
    F16,
}

impl RawStDtype {
    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            other => Err(LmTrainError::InvalidInput(format!(
                "unsupported safetensors dtype `{other}` for GGUF export"
            ))),
        }
    }
}

fn decode_raw_to_f32(dtype: RawStDtype, data: &[u8]) -> Vec<f32> {
    match dtype {
        RawStDtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        RawStDtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect(),
        RawStDtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect(),
    }
}

fn encode_f16_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn encode_f32_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_gguf_str(w: &mut impl Write, s: &str) -> Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn align_up(offset: u64, align: u64) -> u64 {
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset.saturating_add(align - rem)
    }
}

fn gguf_arch_name(cfg: &CausalLmConfig) -> &'static str {
    match cfg.family {
        CausalLmFamily::Llama | CausalLmFamily::Mistral | CausalLmFamily::Hunyuan => "llama",
        CausalLmFamily::Qwen2 => "qwen2",
        CausalLmFamily::Qwen3 => "qwen3",
        CausalLmFamily::Gemma => "gemma",
        CausalLmFamily::Gemma2 => "gemma2",
        CausalLmFamily::Gemma3 => "gemma3",
        CausalLmFamily::Gemma4 => "gemma4",
    }
}

#[allow(clippy::disallowed_methods)]
fn ensure_non_symlink_file(path: &Path) -> Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(LmTrainError::Config(format!(
            "shard `{}` must be a regular non-symlink file",
            path.display()
        )));
    }
    Ok(())
}

#[allow(clippy::disallowed_methods)]
fn discover_safetensor_shards(model_dir: &Path) -> Result<Vec<PathBuf>> {
    let index_path = model_dir.join(ShardIndex::INDEX_FILE_NAME);
    if index_path.is_file() {
        ensure_non_symlink_file(&index_path)?;
        let idx = ShardIndex::load_from_path(&index_path)?;
        let mut names = BTreeSet::new();
        for fname in idx.weight_map.values() {
            names.insert(fname.as_str().to_owned());
        }
        let mut paths = Vec::with_capacity(names.len());
        for name in names {
            let p = model_dir.join(name);
            ensure_non_symlink_file(&p)?;
            paths.push(p);
        }
        return Ok(paths);
    }
    let single = model_dir.join(ShardIndex::SINGLE_FILE_NAME);
    if single.is_file() {
        ensure_non_symlink_file(&single)?;
        return Ok(vec![single]);
    }
    Err(LmTrainError::Config(format!(
        "no {} or {} found in `{}`",
        ShardIndex::SINGLE_FILE_NAME,
        ShardIndex::INDEX_FILE_NAME,
        model_dir.display()
    )))
}

struct PlannedTensor {
    shard_idx: usize,
    gguf_name: String,
    dims_gguf: Vec<u64>,
    ggml_type: u32,
    raw_dtype: RawStDtype,
    file_offset: u64,
    src_byte_len: usize,
    out_byte_len: u64,
    gguf_rel_offset: u64,
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn read_safetensors_header(
    shard_path: &Path,
) -> Result<(u64, serde_json::Map<String, serde_json::Value>)> {
    let mut file = File::open(shard_path)?;
    let mut len_buf = [0_u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len =
        usize::try_from(u64::from_le_bytes(len_buf)).map_err(|_| LmTrainError::Weight {
            name: shard_path.display().to_string(),
            reason: "safetensors header length overflow".to_owned(),
        })?;
    if header_len == 0 || header_len > MAX_ST_HEADER_BYTES {
        return Err(LmTrainError::Weight {
            name: shard_path.display().to_string(),
            reason: format!("safetensors header size {header_len} exceeds 64 MiB safety limit"),
        });
    }
    let mut header_bytes = vec![0_u8; header_len];
    file.read_exact(&mut header_bytes)?;
    let parsed: serde_json::Value = serde_json::from_slice(&header_bytes)?;
    let obj = parsed
        .as_object()
        .cloned()
        .ok_or_else(|| LmTrainError::Weight {
            name: shard_path.display().to_string(),
            reason: "safetensors header root must be a JSON object".to_owned(),
        })?;
    Ok((8_u64 + (header_len as u64), obj))
}

/// Exports a HuggingFace Safetensors checkpoint directory to a 32-byte-aligned GGUF v3 binary
/// file using bounded-RAM 2-pass streaming (`clade:DES-560` §3).
///
/// # Errors
/// Returns [`LmTrainError`] on missing `config.json`/shards, symlinked shards, unsupported tensor
/// dtypes, invalid output path, or I/O failure.
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_possible_truncation
)]
pub fn export_safetensors_to_gguf(cfg: &GgufExportConfig) -> Result<GgufExportReport> {
    if cfg.out_file.as_os_str().is_empty()
        || cfg.out_file.file_name().is_none()
        || cfg.out_file.is_dir()
    {
        return Err(LmTrainError::InvalidInput(format!(
            "GGUF output path `{}` must be a valid file path",
            cfg.out_file.display()
        )));
    }
    let lm_cfg = CausalLmConfig::from_file(&cfg.model_dir.join("config.json"))?;
    let arch = gguf_arch_name(&lm_cfg);
    let shards = discover_safetensor_shards(&cfg.model_dir)?;

    // Pass 1: header-only metadata scan across all shards (O(KB) RAM regardless of model size).
    let mut planned: Vec<PlannedTensor> = Vec::new();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();
    let mut quantized_tensors = 0_usize;
    let mut unquantized_tensors = 0_usize;
    let mut rel_offset = 0_u64;

    for (shard_idx, shard_path) in shards.iter().enumerate() {
        let (data_base, header_map) = read_safetensors_header(shard_path)?;
        let mut names: Vec<String> = header_map
            .keys()
            .filter(|k| k.as_str() != "__metadata__")
            .cloned()
            .collect();
        names.sort();

        for hf_name in names {
            let entry = header_map
                .get(&hf_name)
                .and_then(|v| v.as_object())
                .ok_or_else(|| LmTrainError::Weight {
                    name: hf_name.clone(),
                    reason: "invalid safetensors tensor metadata entry".to_owned(),
                })?;
            let raw_dtype = RawStDtype::parse(
                entry
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .unwrap_or("UNKNOWN"),
            )?;
            let shape: Vec<usize> = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| LmTrainError::Weight {
                    name: hf_name.clone(),
                    reason: "missing shape array".to_owned(),
                })?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| LmTrainError::Weight {
                            name: hf_name.clone(),
                            reason: "invalid dimension in shape".to_owned(),
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            let offsets = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| LmTrainError::Weight {
                    name: hf_name.clone(),
                    reason: "missing data_offsets [start, end]".to_owned(),
                })?;
            let off_start = offsets[0].as_u64().ok_or_else(|| LmTrainError::Weight {
                name: hf_name.clone(),
                reason: "invalid data_offsets[0]".to_owned(),
            })?;
            let off_end = offsets[1].as_u64().ok_or_else(|| LmTrainError::Weight {
                name: hf_name.clone(),
                reason: "invalid data_offsets[1]".to_owned(),
            })?;
            let src_byte_len =
                usize::try_from(off_end.saturating_sub(off_start)).map_err(|_| {
                    LmTrainError::Weight {
                        name: hf_name.clone(),
                        reason: "tensor byte size overflow".to_owned(),
                    }
                })?;

            let gguf_name = map_hf_name_to_gguf(&hf_name);
            if !seen_names.insert(gguf_name.clone()) {
                return Err(LmTrainError::Weight {
                    name: gguf_name,
                    reason: "duplicate tensor name across shards".to_owned(),
                });
            }

            let numel: usize = shape
                .iter()
                .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| LmTrainError::Weight {
                    name: hf_name.clone(),
                    reason: "tensor numel overflow".to_owned(),
                })?;
            let dims_gguf: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
            let is_1d = shape.len() <= 1;
            let inner_dim = shape.last().copied().unwrap_or(0);
            let can_quant = !is_1d
                && inner_dim > 0
                && inner_dim.is_multiple_of(Q_BLOCK_SIZE)
                && numel.is_multiple_of(Q_BLOCK_SIZE);

            let (ggml_type, out_byte_len) = if is_1d {
                unquantized_tensors += 1;
                (GGML_TYPE_F32, (numel as u64) * 4)
            } else {
                match cfg.quant {
                    GgufQuantType::F16 => {
                        unquantized_tensors += 1;
                        (GGML_TYPE_F16, (numel as u64) * 2)
                    }
                    GgufQuantType::Q8_0 if can_quant => {
                        quantized_tensors += 1;
                        (GGML_TYPE_Q8_0, ((numel / Q_BLOCK_SIZE) as u64) * 34)
                    }
                    GgufQuantType::Q4_0 if can_quant => {
                        quantized_tensors += 1;
                        (GGML_TYPE_Q4_0, ((numel / Q_BLOCK_SIZE) as u64) * 18)
                    }
                    GgufQuantType::Q8_0 | GgufQuantType::Q4_0 => {
                        unquantized_tensors += 1;
                        (GGML_TYPE_F16, (numel as u64) * 2)
                    }
                }
            };

            rel_offset = align_up(rel_offset, GGUF_ALIGNMENT as u64);
            planned.push(PlannedTensor {
                shard_idx,
                gguf_name,
                dims_gguf,
                ggml_type,
                raw_dtype,
                file_offset: data_base.saturating_add(off_start),
                src_byte_len,
                out_byte_len,
                gguf_rel_offset: rel_offset,
            });
            rel_offset = rel_offset.saturating_add(out_byte_len);
        }
    }

    // Build canonical GGUF metadata KV map (including Qwen3/Gemma key/value head dims).
    let model_name = cfg.model_name.clone().unwrap_or_else(|| {
        cfg.model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tensa-model")
            .to_owned()
    });
    let mut kv = BTreeMap::new();
    kv.insert(
        "general.architecture".to_owned(),
        GgufMetaValue::Str(arch.to_owned()),
    );
    kv.insert("general.name".to_owned(), GgufMetaValue::Str(model_name));
    kv.insert(
        "general.file_type".to_owned(),
        GgufMetaValue::U32(cfg.quant.file_type_id()),
    );
    kv.insert(
        "general.quantization_version".to_owned(),
        GgufMetaValue::U32(2),
    );
    kv.insert(
        "general.alignment".to_owned(),
        GgufMetaValue::U32(GGUF_ALIGNMENT as u32),
    );
    kv.insert(
        format!("{arch}.block_count"),
        GgufMetaValue::U32(lm_cfg.num_hidden_layers as u32),
    );
    kv.insert(
        format!("{arch}.embedding_length"),
        GgufMetaValue::U32(lm_cfg.hidden_size as u32),
    );
    kv.insert(
        format!("{arch}.feed_forward_length"),
        GgufMetaValue::U32(lm_cfg.intermediate_size as u32),
    );
    kv.insert(
        format!("{arch}.context_length"),
        GgufMetaValue::U32(lm_cfg.max_position_embeddings as u32),
    );
    kv.insert(
        format!("{arch}.attention.head_count"),
        GgufMetaValue::U32(lm_cfg.num_attention_heads as u32),
    );
    kv.insert(
        format!("{arch}.attention.head_count_kv"),
        GgufMetaValue::U32(lm_cfg.num_key_value_heads as u32),
    );
    kv.insert(
        format!("{arch}.attention.key_length"),
        GgufMetaValue::U32(lm_cfg.head_dim as u32),
    );
    kv.insert(
        format!("{arch}.attention.value_length"),
        GgufMetaValue::U32(lm_cfg.head_dim as u32),
    );
    kv.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        GgufMetaValue::F32(lm_cfg.rms_norm_eps),
    );
    kv.insert(
        format!("{arch}.rope.freq_base"),
        GgufMetaValue::F32(lm_cfg.rope_theta as f32),
    );

    // Serialize header + tensor info table.
    let mut header_buf = Vec::new();
    header_buf.write_all(GGUF_MAGIC)?;
    header_buf.write_all(&GGUF_VERSION.to_le_bytes())?;
    header_buf.write_all(&(planned.len() as u64).to_le_bytes())?;
    header_buf.write_all(&(kv.len() as u64).to_le_bytes())?;

    for (k, v) in &kv {
        write_gguf_str(&mut header_buf, k)?;
        match v {
            GgufMetaValue::U32(x) => {
                header_buf.write_all(&GGUF_TYPE_UINT32.to_le_bytes())?;
                header_buf.write_all(&x.to_le_bytes())?;
            }
            GgufMetaValue::F32(x) => {
                header_buf.write_all(&GGUF_TYPE_FLOAT32.to_le_bytes())?;
                header_buf.write_all(&x.to_le_bytes())?;
            }
            GgufMetaValue::Str(s) => {
                header_buf.write_all(&GGUF_TYPE_STRING.to_le_bytes())?;
                write_gguf_str(&mut header_buf, s)?;
            }
        }
    }

    for t in &planned {
        write_gguf_str(&mut header_buf, &t.gguf_name)?;
        header_buf.write_all(&(t.dims_gguf.len() as u32).to_le_bytes())?;
        for &d in &t.dims_gguf {
            header_buf.write_all(&d.to_le_bytes())?;
        }
        header_buf.write_all(&t.ggml_type.to_le_bytes())?;
        header_buf.write_all(&t.gguf_rel_offset.to_le_bytes())?;
    }

    let aligned_header_len = align_up(header_buf.len() as u64, GGUF_ALIGNMENT as u64) as usize;
    header_buf.resize(aligned_header_len, 0_u8);

    // Pass 2: stream tensor-by-tensor directly into sibling temp file + BLAKE3 + sync_all.
    if let Some(parent) = cfg.out_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let seq = GGUF_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp_os = cfg.out_file.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{}.{seq}", std::process::id()));
    let tmp_file = PathBuf::from(tmp_os);

    let write_res = (|| -> Result<(u64, String)> {
        let mut hasher = blake3::Hasher::new();
        let file = File::create(&tmp_file)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        writer.write_all(&header_buf)?;
        hasher.update(&header_buf);

        let mut written_data = 0_u64;
        let zero_pad = [0_u8; GGUF_ALIGNMENT];
        let mut open_shard: Option<(usize, File)> = None;
        let mut raw_scratch: Vec<u8> = Vec::new();

        for t in &planned {
            let pad = t.gguf_rel_offset.saturating_sub(written_data) as usize;
            if pad > 0 {
                writer.write_all(&zero_pad[..pad])?;
                hasher.update(&zero_pad[..pad]);
                written_data += pad as u64;
            }
            if open_shard
                .as_ref()
                .is_none_or(|(idx, _)| *idx != t.shard_idx)
            {
                open_shard = Some((t.shard_idx, File::open(&shards[t.shard_idx])?));
            }
            let Some((_, ref mut shard_file)) = open_shard else {
                return Err(LmTrainError::Io(std::io::Error::other(
                    "failed to open safetensors shard",
                )));
            };
            shard_file.seek(SeekFrom::Start(t.file_offset))?;
            raw_scratch.resize(t.src_byte_len, 0);
            shard_file.read_exact(&mut raw_scratch)?;

            let f32_vals = decode_raw_to_f32(t.raw_dtype, &raw_scratch);
            let out_bytes = match t.ggml_type {
                GGML_TYPE_F32 => encode_f32_bytes(&f32_vals),
                GGML_TYPE_F16 => encode_f16_bytes(&f32_vals),
                GGML_TYPE_Q8_0 => quantize_q8_0_blocks(&f32_vals),
                GGML_TYPE_Q4_0 => quantize_q4_0_blocks(&f32_vals),
                other => {
                    return Err(LmTrainError::InvalidInput(format!(
                        "internal error: unsupported ggml type {other}"
                    )));
                }
            };
            debug_assert_eq!(out_bytes.len() as u64, t.out_byte_len);
            writer.write_all(&out_bytes)?;
            hasher.update(&out_bytes);
            written_data += out_bytes.len() as u64;
        }
        writer.flush()?;
        let inner_file = writer
            .into_inner()
            .map_err(|e| LmTrainError::Io(e.into_error()))?;
        inner_file.sync_all()?;
        let total_bytes = (header_buf.len() as u64).saturating_add(written_data);
        Ok((total_bytes, hasher.finalize().to_hex().to_string()))
    })();

    let (total_bytes, blake3_hex) = match write_res {
        Ok(res) => res,
        Err(err) => {
            let _ = std::fs::remove_file(&tmp_file);
            return Err(err);
        }
    };
    if let Err(err) = std::fs::rename(&tmp_file, &cfg.out_file) {
        let _ = std::fs::remove_file(&tmp_file);
        return Err(LmTrainError::Io(err));
    }

    Ok(GgufExportReport {
        out_file: cfg.out_file.display().to_string(),
        architecture: arch.to_owned(),
        quant: cfg.quant.as_str().to_owned(),
        tensor_count: planned.len(),
        quantized_tensors,
        unquantized_tensors,
        total_bytes,
        blake3_hex,
    })
}

fn read_u32_le(r: &mut impl Read) -> Result<u32> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(r: &mut impl Read) -> Result<u64> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_str(r: &mut impl Read) -> Result<String> {
    let len = usize::try_from(read_u64_le(r)?)
        .map_err(|_| LmTrainError::InvalidInput("GGUF string length overflow".to_owned()))?;
    if len > 1024 * 1024 {
        return Err(LmTrainError::InvalidInput(
            "GGUF string exceeds 1 MiB safety limit".to_owned(),
        ));
    }
    let mut buf = vec![0_u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| LmTrainError::InvalidInput(format!("invalid UTF-8 in GGUF string: {e}")))
}

/// Parses and validates a GGUF v3 file header & tensor directory by streaming only the header
/// bytes via [`BufReader`] (`clade:DES-560` §3).
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on invalid magic, version, oversized counts, or
/// truncated header.
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_possible_truncation
)]
pub fn parse_gguf_header(path: &Path) -> Result<GgufHeaderSummary> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut magic = [0_u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(LmTrainError::InvalidInput(
            "invalid GGUF magic header".to_owned(),
        ));
    }
    let version = read_u32_le(&mut reader)?;
    if version != GGUF_VERSION {
        return Err(LmTrainError::InvalidInput(format!(
            "unsupported GGUF version {version} (expected {GGUF_VERSION})"
        )));
    }
    let tensor_count = read_u64_le(&mut reader)?;
    let kv_count = read_u64_le(&mut reader)?;
    if tensor_count > MAX_GGUF_TENSOR_COUNT || kv_count > MAX_GGUF_KV_COUNT {
        return Err(LmTrainError::InvalidInput(format!(
            "GGUF header counts exceed safety bounds (tensors={tensor_count}, kv={kv_count})"
        )));
    }

    let mut kv_keys = Vec::with_capacity(kv_count.min(1024) as usize);
    for _ in 0..kv_count {
        let key = read_gguf_str(&mut reader)?;
        let ty = read_u32_le(&mut reader)?;
        match ty {
            GGUF_TYPE_UINT32 | GGUF_TYPE_FLOAT32 => {
                let _ = read_u32_le(&mut reader)?;
            }
            GGUF_TYPE_STRING => {
                let _ = read_gguf_str(&mut reader)?;
            }
            other => {
                return Err(LmTrainError::InvalidInput(format!(
                    "unsupported GGUF metadata type {other} for key `{key}`"
                )));
            }
        }
        kv_keys.push(key);
    }

    let mut tensors = Vec::with_capacity(tensor_count.min(4096) as usize);
    for _ in 0..tensor_count {
        let name = read_gguf_str(&mut reader)?;
        let ndims = read_u32_le(&mut reader)? as usize;
        if ndims > MAX_GGUF_NDIMS {
            return Err(LmTrainError::InvalidInput(format!(
                "GGUF tensor `{name}` has {ndims} dims (max {MAX_GGUF_NDIMS})"
            )));
        }
        let mut dims = Vec::with_capacity(ndims);
        for _ in 0..ndims {
            dims.push(read_u64_le(&mut reader)?);
        }
        let ggml_type = read_u32_le(&mut reader)?;
        let rel_offset = read_u64_le(&mut reader)?;
        tensors.push((name, dims, ggml_type, rel_offset));
    }

    let pos = reader.stream_position()?;
    let data_section_offset = align_up(pos, GGUF_ALIGNMENT as u64);
    Ok(GgufHeaderSummary {
        version,
        tensor_count,
        kv_count,
        kv_keys,
        tensors,
        data_section_offset,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use safetensors::{Dtype as StDtype, tensor::TensorView};

    use super::*;

    fn dequant_q8_0(bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::new();
        for blk in bytes.as_chunks::<34>().0 {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            for &b in &blk[2..34] {
                let q = i8::from_ne_bytes([b]);
                out.push(f32::from(q) * d);
            }
        }
        out
    }

    fn dequant_q4_0(bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::new();
        for blk in bytes.as_chunks::<18>().0 {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let mut vals = [0.0_f32; 32];
            for j in 0..16 {
                let packed = blk[2 + j];
                let q0 = i32::from(packed & 0x0F) - 8;
                let q1 = i32::from(packed >> 4) - 8;
                vals[j] = (q0 as f32) * d;
                vals[j + 16] = (q1 as f32) * d;
            }
            out.extend_from_slice(&vals);
        }
        out
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_gguf_export_roundtrip_f16_q8_0_and_q4_0_with_accuracy() {
        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.05).collect();
        let q8 = quantize_q8_0_blocks(&src);
        assert_eq!(q8.len(), 2 * 34);
        let rec8 = dequant_q8_0(&q8);
        let max_err8 = src
            .iter()
            .zip(&rec8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err8 < 0.02, "Q8_0 max_err too large: {max_err8}");

        let q4 = quantize_q4_0_blocks(&src);
        assert_eq!(q4.len(), 2 * 18);
        let rec4 = dequant_q4_0(&q4);
        let max_err4 = src
            .iter()
            .zip(&rec4)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err4 < 0.25, "Q4_0 max_err too large: {max_err4}");

        let dir = tempfile::tempdir().expect("tempdir");
        let model_dir = dir.path().join("tiny_qwen3");
        std::fs::create_dir_all(&model_dir).expect("mkdir");
        std::fs::write(
            model_dir.join("config.json"),
            r#"{
                "model_type": "qwen3",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 32,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0
            }"#,
        )
        .expect("write config");

        let w_bytes: Vec<u8> = (0..(32 * 32))
            .flat_map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.05).to_le_bytes())
            .collect();
        let norm_bytes: Vec<u8> = (0..32)
            .flat_map(|_| bf16::from_f32(1.0).to_le_bytes())
            .collect();
        let mut tensors = HashMap::new();
        tensors.insert(
            "model.embed_tokens.weight",
            TensorView::new(StDtype::BF16, vec![32, 32], &w_bytes).expect("emb"),
        );
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight",
            TensorView::new(StDtype::BF16, vec![32, 32], &w_bytes).expect("q"),
        );
        tensors.insert(
            "model.norm.weight",
            TensorView::new(StDtype::BF16, vec![32], &norm_bytes).expect("norm"),
        );
        let serialized = safetensors::serialize(&tensors, None).expect("serialize");
        std::fs::write(model_dir.join("model.safetensors"), serialized).expect("write st");

        for (quant, expected_2d_type) in [
            (GgufQuantType::F16, GGML_TYPE_F16),
            (GgufQuantType::Q8_0, GGML_TYPE_Q8_0),
            (GgufQuantType::Q4_0, GGML_TYPE_Q4_0),
        ] {
            let out_file = dir.path().join(format!("out_{}.gguf", quant.as_str()));
            let rep = export_safetensors_to_gguf(&GgufExportConfig {
                model_dir: model_dir.clone(),
                out_file: out_file.clone(),
                quant,
                model_name: Some("tiny-test".to_owned()),
            })
            .expect("export gguf");
            assert_eq!(rep.architecture, "qwen3");
            assert_eq!(rep.tensor_count, 3);
            assert_eq!(rep.blake3_hex.len(), 64);

            let hdr = parse_gguf_header(&out_file).expect("parse gguf");
            assert_eq!(hdr.version, 3);
            assert_eq!(hdr.tensor_count, 3);
            assert_eq!(hdr.data_section_offset % (GGUF_ALIGNMENT as u64), 0);
            assert!(hdr.kv_keys.contains(&"general.architecture".to_owned()));
            assert!(
                hdr.kv_keys
                    .contains(&"qwen3.attention.key_length".to_owned())
            );
            assert!(
                hdr.kv_keys
                    .contains(&"qwen3.attention.value_length".to_owned())
            );
            let q_entry = hdr
                .tensors
                .iter()
                .find(|t| t.0 == "blk.0.attn_q.weight")
                .expect("mapped attn_q");
            assert_eq!(q_entry.2, expected_2d_type);
            assert_eq!(q_entry.3 % (GGUF_ALIGNMENT as u64), 0);
            let norm_entry = hdr
                .tensors
                .iter()
                .find(|t| t.0 == "output_norm.weight")
                .expect("mapped output_norm");
            assert_eq!(norm_entry.2, GGML_TYPE_F32);
        }
    }
}
