//! Safetensors checkpoint loader supporting both canonical multi-file `tensa` bundles and
//! single-file `mlx-community/Fun-CosyVoice3-0.5B-2512-*` packs (`clade:DES-526` §4.1).
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fs::File,
    io::Read as _,
    path::{Path, PathBuf},
};

use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use tensa_ops::CampTensor;

use crate::{
    config::CosyVoice3Config,
    error::{CosyVoice3Error, Result},
};

/// Canonical multi-file Safetensors names produced by `convert_weights.py`.
pub const CANONICAL_WEIGHT_FILES: &[&str] = &[
    "llm.safetensors",
    "flow.safetensors",
    "hift.safetensors",
    "campplus.safetensors",
    "speech_tokenizer_v3.safetensors",
];

/// Decoded FP32 tensor with explicit shape metadata.
#[derive(Debug, Clone)]
pub struct F32Tensor {
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Row-major `f32` values.
    pub data: Vec<f32>,
}

/// Decoded 2D linear weight matrix preserved in its native dense or packed affine-quantized
/// representation so GPU backends upload quantized weights directly without host dequantization.
#[derive(Debug, Clone)]
pub enum RawLinear {
    /// Dense FP32 `[out_features, in_features]` weights.
    Dense(Vec<f32>),
    /// Packed MLX affine quantized weights (`4` or `8` bits) ready for GPU `SharedInferOps`.
    Quantized(QuantizedMatrix),
}

impl RawLinear {
    /// Materializes a dense FP32 `[out_features, in_features]` matrix (for CPU reference paths).
    #[must_use]
    pub fn into_f32(self) -> Vec<f32> {
        match self {
            Self::Dense(v) => v,
            Self::Quantized(qm) => qm.dequantize_f32(),
        }
    }
}

/// Decoded MLX-compatible affine quantized linear layer (`weight` u32 + `scales` + `biases`).
#[derive(Debug, Clone)]
pub struct QuantizedMatrix {
    /// Packed `u32` weights `[out_features, in_features / (32 / bits)]`.
    pub packed: Vec<u32>,
    /// Per-group scales `[out_features, in_features / group_size]`.
    pub scales: Vec<f32>,
    /// Per-group zero-point biases `[out_features, in_features / group_size]`.
    pub biases: Vec<f32>,
    /// Output rows.
    pub out_features: usize,
    /// Unpacked input columns.
    pub in_features: usize,
    /// Bit width (`4` or `8`).
    pub bits: u8,
    /// Quantization group size (typically `64`).
    pub group_size: usize,
}

impl QuantizedMatrix {
    /// Dequantizes into a dense FP32 `[out_features, in_features]` matrix.
    #[must_use]
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let vals_per_u32 = 32 / usize::from(self.bits);
        let mask = (1u32 << self.bits) - 1;
        let groups_per_row = self.in_features / self.group_size;
        let packed_cols = self.in_features / vals_per_u32;
        let mut out = vec![0.0_f32; self.out_features * self.in_features];
        for r in 0..self.out_features {
            let p_row = &self.packed[r * packed_cols..(r + 1) * packed_cols];
            let s_row = &self.scales[r * groups_per_row..(r + 1) * groups_per_row];
            let b_row = &self.biases[r * groups_per_row..(r + 1) * groups_per_row];
            let dst = &mut out[r * self.in_features..(r + 1) * self.in_features];
            for (pc, &word) in p_row.iter().enumerate() {
                for slot in 0..vals_per_u32 {
                    let c = pc * vals_per_u32 + slot;
                    let g = c / self.group_size;
                    let q = ((word >> (slot * usize::from(self.bits))) & mask) as f32;
                    dst[c] = q.mul_add(s_row[g], b_row[g]);
                }
            }
        }
        out
    }
}

/// Pre-parsed Safetensors tensor location inside a loaded shard (O(1) slice lookup without
/// re-parsing JSON headers on every tensor read).
#[derive(Debug, Clone)]
struct TensorEntry {
    shard_idx: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    data_start: usize,
    data_end: usize,
}

/// Multi-shard or single-file Fun-CosyVoice 3.0 weight store.
#[derive(Debug)]
pub struct WeightStore {
    root: PathBuf,
    shards: Vec<Vec<u8>>,
    index: HashMap<String, TensorEntry>,
}

fn index_shard(
    bytes: &[u8],
    shard_name: &str,
    shard_idx: usize,
    index: &mut HashMap<String, TensorEntry>,
) -> Result<()> {
    let (header_size, meta) = SafeTensors::read_metadata(bytes)
        .map_err(|e| CosyVoice3Error::weight(shard_name, format!("invalid safetensors: {e}")))?;
    let data_base = 8usize
        .checked_add(header_size)
        .ok_or_else(|| CosyVoice3Error::weight(shard_name, "safetensors header overflow"))?;
    for (name, info) in meta.tensors() {
        let start = data_base
            .checked_add(info.data_offsets.0)
            .ok_or_else(|| CosyVoice3Error::weight(&name, "tensor start offset overflow"))?;
        let end = data_base
            .checked_add(info.data_offsets.1)
            .ok_or_else(|| CosyVoice3Error::weight(&name, "tensor end offset overflow"))?;
        if end < start || end > bytes.len() {
            return Err(CosyVoice3Error::weight(
                &name,
                format!(
                    "tensor byte range {start}..{end} out of shard bounds {}",
                    bytes.len()
                ),
            ));
        }
        index.insert(
            name,
            TensorEntry {
                shard_idx,
                dtype: info.dtype,
                shape: info.shape.clone(),
                data_start: start,
                data_end: end,
            },
        );
    }
    Ok(())
}

impl WeightStore {
    /// Opens a Fun-CosyVoice 3.0 checkpoint directory and indexes every tensor across its shards.
    ///
    /// Supports both:
    /// - Canonical multi-file layout (`llm.safetensors`, `flow.safetensors`, `hift.safetensors`,
    ///   `campplus.safetensors`, `speech_tokenizer_v3.safetensors`)
    /// - Community MLX single-file layout (`model.safetensors`, plus optional
    ///   `speech_tokenizer_v3.safetensors`)
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] or [`CosyVoice3Error::Io`] if required shards are
    /// missing or corrupted.
    #[allow(clippy::disallowed_types)]
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let root = dir.as_ref().to_path_buf();
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        if root.join("llm.safetensors").is_file() {
            for &name in CANONICAL_WEIGHT_FILES {
                let p = root.join(name);
                if p.is_file() {
                    shard_paths.push(p);
                }
            }
        } else if root.join("model.safetensors").is_file() {
            shard_paths.push(root.join("model.safetensors"));
            if root.join("speech_tokenizer_v3.safetensors").is_file() {
                shard_paths.push(root.join("speech_tokenizer_v3.safetensors"));
            } else if root.join("s3tokenizer").join("model.safetensors").is_file() {
                shard_paths.push(root.join("s3tokenizer").join("model.safetensors"));
            } else if let Some(s3_path) = discover_companion_s3_tokenizer_v3(&root) {
                shard_paths.push(s3_path);
            }
        } else {
            return Err(CosyVoice3Error::weight(
                root.display().to_string(),
                "directory contains neither llm.safetensors nor model.safetensors",
            ));
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut index = HashMap::new();
        for path in shard_paths {
            let mut f = File::open(&path).map_err(|e| CosyVoice3Error::io(&path, e))?;
            let mut bytes = Vec::new();
            f.read_to_end(&mut bytes)
                .map_err(|e| CosyVoice3Error::io(&path, e))?;
            let shard_idx = shards.len();
            let display_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.safetensors");
            index_shard(&bytes, display_name, shard_idx, &mut index)?;
            shards.push(bytes);
        }

        Ok(Self {
            root,
            shards,
            index,
        })
    }

    /// Opens a single Safetensors file directly (e.g. for golden reference verification).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Io`] or [`CosyVoice3Error::Weight`] on failure.
    #[allow(clippy::disallowed_types)]
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut f = File::open(path).map_err(|e| CosyVoice3Error::io(path, e))?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)
            .map_err(|e| CosyVoice3Error::io(path, e))?;
        let mut index = HashMap::new();
        index_shard(&bytes, &path.display().to_string(), 0, &mut index)?;
        Ok(Self {
            root: path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf(),
            shards: vec![bytes],
            index,
        })
    }

    /// Returns the checkpoint root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns total bytes across all loaded weight shards.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.len() as u64).sum()
    }

    /// Returns `true` if `key` is indexed in any loaded shard.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    /// Returns all indexed tensor names.
    #[must_use]
    pub fn keys(&self) -> Vec<&str> {
        self.index.keys().map(String::as_str).collect()
    }

    fn lookup_raw(&self, key: &str) -> Result<(&TensorEntry, &[u8])> {
        let entry = self
            .index
            .get(key)
            .ok_or_else(|| CosyVoice3Error::weight(key, "missing tensor"))?;
        let shard = self
            .shards
            .get(entry.shard_idx)
            .ok_or_else(|| CosyVoice3Error::weight(key, "invalid shard index"))?;
        let raw = shard
            .get(entry.data_start..entry.data_end)
            .ok_or_else(|| CosyVoice3Error::weight(key, "tensor byte range out of bounds"))?;
        Ok((entry, raw))
    }

    /// Loads any FP32/FP16/BF16 tensor as dense FP32.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] if the key is missing or has an unsupported dtype.
    pub fn get_f32(&self, key: &str) -> Result<F32Tensor> {
        let (entry, raw) = self.lookup_raw(key)?;
        let shape = entry.shape.clone();
        let data = match entry.dtype {
            Dtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            Dtype::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b).to_f32())
                .collect(),
            Dtype::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
                .collect(),
            other => {
                return Err(CosyVoice3Error::weight(
                    key,
                    format!("expected floating dtype (F32/F16/BF16), got {other:?}"),
                ));
            }
        };
        Ok(F32Tensor { shape, data })
    }

    /// Loads an `I32` tensor (used for golden discrete index verification).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] if missing or not `I32`.
    pub fn get_i32(&self, key: &str) -> Result<(Vec<usize>, Vec<i32>)> {
        let (entry, raw) = self.lookup_raw(key)?;
        if entry.dtype != Dtype::I32 {
            return Err(CosyVoice3Error::weight(
                key,
                format!("expected I32, got {:?}", entry.dtype),
            ));
        }
        let data = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| i32::from_le_bytes(b))
            .collect();
        Ok((entry.shape.clone(), data))
    }

    /// Loads a `U32` packed quantization tensor.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] if missing or not `U32`.
    pub fn get_u32(&self, key: &str) -> Result<(Vec<usize>, Vec<u32>)> {
        let (entry, raw) = self.lookup_raw(key)?;
        if entry.dtype != Dtype::U32 {
            return Err(CosyVoice3Error::weight(
                key,
                format!("expected U32, got {:?}", entry.dtype),
            ));
        }
        let data = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        Ok((entry.shape.clone(), data))
    }

    /// Loads a 2D linear matrix in its native dense or packed quantized representation without
    /// forced host dequantization.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] on missing keys or shape mismatch.
    pub fn get_linear_raw(
        &self,
        prefix: &str,
        out_features: usize,
        in_features: usize,
        cfg: &CosyVoice3Config,
    ) -> Result<RawLinear> {
        let w_key = format!("{prefix}.weight");
        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        if self.contains(&s_key) && self.contains(&b_key) {
            let quant = cfg.quantization.as_ref().ok_or_else(|| {
                CosyVoice3Error::weight(
                    &w_key,
                    "found quantized scales/biases without quantization metadata in config.json",
                )
            })?;
            if quant.bits != 4 && quant.bits != 8 {
                return Err(CosyVoice3Error::weight(
                    &w_key,
                    format!("unsupported quantization bit width {}", quant.bits),
                ));
            }
            let vals_per_u32 = 32 / usize::from(quant.bits);
            if quant.group_size == 0
                || !in_features.is_multiple_of(vals_per_u32)
                || !in_features.is_multiple_of(quant.group_size)
            {
                return Err(CosyVoice3Error::weight(
                    &w_key,
                    format!(
                        "in_features={in_features} incompatible with bits={} group_size={}",
                        quant.bits, quant.group_size
                    ),
                ));
            }
            let (p_shape, packed) = self.get_u32(&w_key)?;
            let scales = self.get_f32(&s_key)?;
            let biases = self.get_f32(&b_key)?;
            let expected_packed = [out_features, in_features / vals_per_u32];
            if p_shape != expected_packed {
                return Err(CosyVoice3Error::weight(
                    &w_key,
                    format!("expected packed shape {expected_packed:?}, got {p_shape:?}"),
                ));
            }
            let expected_groups = [out_features, in_features / quant.group_size];
            if scales.shape != expected_groups {
                return Err(CosyVoice3Error::weight(
                    &s_key,
                    format!(
                        "expected scales shape {expected_groups:?}, got {:?}",
                        scales.shape
                    ),
                ));
            }
            if biases.shape != expected_groups {
                return Err(CosyVoice3Error::weight(
                    &b_key,
                    format!(
                        "expected biases shape {expected_groups:?}, got {:?}",
                        biases.shape
                    ),
                ));
            }
            return Ok(RawLinear::Quantized(QuantizedMatrix {
                packed,
                scales: scales.data,
                biases: biases.data,
                out_features,
                in_features,
                bits: quant.bits,
                group_size: quant.group_size,
            }));
        }
        let t = self.get_f32(&w_key)?;
        if t.shape != [out_features, in_features] {
            return Err(CosyVoice3Error::weight(
                &w_key,
                format!(
                    "expected shape [{out_features}, {in_features}], got {:?}",
                    t.shape
                ),
            ));
        }
        Ok(RawLinear::Dense(t.data))
    }

    /// Loads a 2D linear matrix that may be dense FP32/FP16/BF16 or MLX affine quantized
    /// (`{prefix}.weight` + `{prefix}.scales` + `{prefix}.biases`), returning dense FP32 `[out,
    /// in]`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] on missing keys or shape mismatch.
    pub fn get_linear_f32(
        &self,
        prefix: &str,
        out_features: usize,
        in_features: usize,
        cfg: &CosyVoice3Config,
    ) -> Result<Vec<f32>> {
        self.get_linear_raw(prefix, out_features, in_features, cfg)
            .map(RawLinear::into_f32)
    }

    /// Loads a Conv1d tensor and normalizes to PyTorch `[C_out, C_in, K]` layout, automatically
    /// handling MLX `[C_out, K, C_in]` layout.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] on missing keys or shape mismatch.
    pub fn get_conv1d_oik(
        &self,
        key: &str,
        c_out: usize,
        c_in: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let t = self.get_f32(key)?;
        if t.shape == [c_out, c_in, k] {
            return Ok(t.data);
        }
        if t.shape == [c_out, k, c_in] {
            let mut out = vec![0.0_f32; c_out * c_in * k];
            for o in 0..c_out {
                for ki in 0..k {
                    for i in 0..c_in {
                        out[(o * c_in + i) * k + ki] = t.data[(o * k + ki) * c_in + i];
                    }
                }
            }
            return Ok(out);
        }
        Err(CosyVoice3Error::weight(
            key,
            format!(
                "expected [{c_out}, {c_in}, {k}] or [{c_out}, {k}, {c_in}], got {:?}",
                t.shape
            ),
        ))
    }

    /// Exports all `CAMPPlus` tensors (`head.*`, `xvector.*`, or `campplus.*`) into a map
    /// accepted by [`tensa_ops::CampPlus::from_tensors`].
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] if any matched tensor fails FP32 decoding.
    pub fn export_campplus_tensors(&self) -> Result<HashMap<String, CampTensor>> {
        let mut out = HashMap::new();
        for key in self.keys() {
            if key.starts_with("campplus.")
                || key.starts_with("head.")
                || key.starts_with("xvector.")
            {
                let t = self.get_f32(key)?;
                let normalized = key
                    .strip_prefix("campplus.xvector.")
                    .map(|rest| format!("xvector.{rest}"))
                    .unwrap_or_else(|| key.to_owned());
                out.insert(
                    normalized,
                    CampTensor {
                        shape: t.shape,
                        data: t.data,
                    },
                );
            }
        }
        Ok(out)
    }
}

/// Discovers a companion `mlx-community/S3TokenizerV3` snapshot in the local Hugging Face hub
/// cache when loading an MLX single-file CosyVoice3 checkpoint (mirroring `mlx-audio-plus`).
#[allow(clippy::disallowed_methods)]
fn discover_companion_s3_tokenizer_v3(model_root: &Path) -> Option<PathBuf> {
    // Only auto-attach from Hugging Face cache when `model_root` itself lives inside a hub cache
    // (or when `TENSA_S3_TOKENIZER_V3_PATH` is explicitly configured), keeping synthetic unit-test
    // tempdirs strictly isolated.
    if let Ok(explicit) = std::env::var("TENSA_S3_TOKENIZER_V3_PATH") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
        if p.join("model.safetensors").is_file() {
            return Some(p.join("model.safetensors"));
        }
    }
    let hub_root = model_root.ancestors().find(|a| {
        a.file_name().and_then(|s| s.to_str()) == Some("hub")
            && a.join("models--mlx-community--S3TokenizerV3").is_dir()
    })?;
    let s3_repo = hub_root.join("models--mlx-community--S3TokenizerV3");
    let snaps = s3_repo.join("snapshots");
    if let Ok(main_rev) = std::fs::read_to_string(s3_repo.join("refs").join("main"))
        && let Ok(rev) = tensa_core::FileName::parse(main_rev.trim())
    {
        let cand = rev.join_to(&snaps).join("model.safetensors");
        if cand.is_file() {
            return Some(cand);
        }
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&snaps)
        .ok()?
        .filter_map(std::result::Result::ok)
        .map(|e| e.path().join("model.safetensors"))
        .filter(|p| p.is_file())
        .collect();
    entries.sort();
    entries.into_iter().next()
}
