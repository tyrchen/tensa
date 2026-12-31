//! Multi-shard HuggingFace Safetensors reader, BF16 decoding, and MLX affine quantized tensor
//! upload helpers (`clade:RFC-159`).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors};
use tensa_core::{Backend, QuantWeight};

use super::weights::{BaseQuantMode, LinearWeight};
use crate::error::{LmTrainError, Result};

/// Multi-shard safetensors reader supporting both single `model.safetensors` and HuggingFace
/// `model.safetensors.index.json` checkpoints (`clade:RFC-159`).
pub(super) struct ShardedSafeTensors {
    shard_bytes: Vec<Vec<u8>>,
    weight_map: HashMap<String, usize>,
}

impl ShardedSafeTensors {
    #[allow(clippy::disallowed_methods)]
    pub(super) fn open(model_dir: &Path) -> Result<Self> {
        let root =
            tensa_core::CheckpointRoot::open(model_dir).map_err(|e| LmTrainError::Weight {
                name: model_dir.display().to_string(),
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
            let bytes = std::fs::read(&single)?;
            let st = SafeTensors::deserialize(&bytes).map_err(|e| LmTrainError::Weight {
                name: "model.safetensors".to_owned(),
                reason: e.to_string(),
            })?;
            let mut weight_map = HashMap::new();
            for name in st.names() {
                weight_map.insert((*name).to_owned(), 0);
            }
            return Ok(Self {
                shard_bytes: vec![bytes],
                weight_map,
            });
        }
        let Some(idx) =
            tensa_core::ShardIndex::load_in(&root).map_err(|e| LmTrainError::Weight {
                name: tensa_core::ShardIndex::INDEX_FILE_NAME.to_owned(),
                reason: e.to_string(),
            })?
        else {
            return Err(LmTrainError::Weight {
                name: model_dir.display().to_string(),
                reason: "neither `model.safetensors` nor `model.safetensors.index.json` found"
                    .to_owned(),
            });
        };
        let mut shard_id_by_file: BTreeMap<tensa_core::FileName, usize> = BTreeMap::new();
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        let mut weight_map = HashMap::with_capacity(idx.weight_map.len());
        for (tensor_name, filename) in idx.weight_map {
            let sid = if let Some(&existing) = shard_id_by_file.get(&filename) {
                existing
            } else {
                let resolved = root
                    .resolve_file(&filename)
                    .map_err(|e| LmTrainError::Weight {
                        name: filename.as_str().to_owned(),
                        reason: e.to_string(),
                    })?;
                let next = shard_paths.len();
                shard_id_by_file.insert(filename, next);
                shard_paths.push(resolved);
                next
            };
            weight_map.insert(tensor_name, sid);
        }
        let mut shard_bytes = Vec::with_capacity(shard_paths.len());
        for p in &shard_paths {
            shard_bytes.push(std::fs::read(p)?);
        }
        Ok(Self {
            shard_bytes,
            weight_map,
        })
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    pub(super) fn load_bf16_bytes(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<u8>> {
        let Some(&sid) = self.weight_map.get(name) else {
            return Err(LmTrainError::Weight {
                name: name.to_owned(),
                reason: "tensor missing from checkpoint".to_owned(),
            });
        };
        let bytes = self
            .shard_bytes
            .get(sid)
            .ok_or_else(|| LmTrainError::Weight {
                name: name.to_owned(),
                reason: format!("invalid shard index {sid}"),
            })?;
        let st = SafeTensors::deserialize(bytes).map_err(|e| LmTrainError::Weight {
            name: name.to_owned(),
            reason: e.to_string(),
        })?;
        decode_bf16_bytes(&st, name, expected_shape)
    }

    /// Returns `true` when `prefix` is stored in pre-quantized MLX affine format
    /// (`{prefix}.weight` + `{prefix}.scales` + `{prefix}.biases`).
    pub(super) fn is_mlx_quantized(&self, prefix: &str) -> bool {
        self.contains(&format!("{prefix}.weight"))
            && self.contains(&format!("{prefix}.scales"))
            && self.contains(&format!("{prefix}.biases"))
    }

    fn load_raw_tensor(&self, name: &str) -> Result<(StDtype, Vec<usize>, Vec<u8>)> {
        let Some(&sid) = self.weight_map.get(name) else {
            return Err(LmTrainError::Weight {
                name: name.to_owned(),
                reason: "tensor missing from checkpoint".to_owned(),
            });
        };
        let bytes = self
            .shard_bytes
            .get(sid)
            .ok_or_else(|| LmTrainError::Weight {
                name: name.to_owned(),
                reason: format!("invalid shard index {sid}"),
            })?;
        let st = SafeTensors::deserialize(bytes).map_err(|e| LmTrainError::Weight {
            name: name.to_owned(),
            reason: e.to_string(),
        })?;
        let t = st.tensor(name).map_err(|e| LmTrainError::Weight {
            name: name.to_owned(),
            reason: e.to_string(),
        })?;
        Ok((t.dtype(), t.shape().to_vec(), t.data().to_vec()))
    }

    /// Directly uploads a pre-quantized MLX affine 4-bit or 8-bit linear projection onto the GPU
    /// with zero dequantization or re-quantization overhead.
    fn load_mlx_quant_linear<B: Backend>(
        &self,
        dev: &B,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<LinearWeight<B>> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");

        let (w_dtype, w_shape, w_bytes) = self.load_raw_tensor(&w_name)?;
        if w_dtype != StDtype::U32 || w_shape.len() != 2 || w_shape[0] != out_dim {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!(
                    "expected U32 [{out_dim}, packed] MLX weight, got {w_dtype:?} {w_shape:?}"
                ),
            });
        }
        let packed_cols = w_shape[1];
        let total_bits = packed_cols * 32;
        if packed_cols == 0 || !total_bits.is_multiple_of(in_dim) {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!(
                    "packed columns {packed_cols} do not divide logical in_dim {in_dim}"
                ),
            });
        }
        let bits = u32::try_from(total_bits / in_dim).unwrap_or(0);
        if !matches!(bits, 4 | 8) {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!("unsupported MLX quantization bit-width {bits}; expected 4 or 8"),
            });
        }

        let (s_dtype, s_shape, _) = self.load_raw_tensor(&s_name)?;
        if s_shape.len() != 2 || s_shape[0] != out_dim || s_shape[1] == 0 {
            return Err(LmTrainError::Weight {
                name: s_name,
                reason: format!(
                    "expected [{out_dim}, n_groups] MLX scales, got {s_dtype:?} {s_shape:?}"
                ),
            });
        }
        let n_groups = s_shape[1];
        if !in_dim.is_multiple_of(n_groups) {
            return Err(LmTrainError::Weight {
                name: s_name,
                reason: format!("n_groups {n_groups} does not divide in_dim {in_dim}"),
            });
        }
        let group_size = u32::try_from(in_dim / n_groups).unwrap_or(0);
        if !matches!(group_size, 32 | 64 | 128) {
            return Err(LmTrainError::Weight {
                name: s_name,
                reason: format!("unsupported MLX group_size {group_size}; expected 32, 64, or 128"),
            });
        }

        let scales_bf16 = self.load_bf16_bytes(&s_name, &[out_dim, n_groups])?;
        let biases_bf16 = self.load_bf16_bytes(&b_name, &[out_dim, n_groups])?;

        let w_u32: Vec<u32> = w_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        let w_q = dev.device_buffer_from_slice(&w_u32)?;
        let scales = upload_bf16_bytes(dev, &scales_bf16)?;
        let biases = upload_bf16_bytes(dev, &biases_bf16)?;

        Ok(LinearWeight::Quant(QuantWeight {
            w_q,
            scales,
            biases,
            out_dim: u32::try_from(out_dim).unwrap_or(u32::MAX),
            in_dim: u32::try_from(in_dim).unwrap_or(u32::MAX),
            bits,
            group_size,
        }))
    }

    /// Loads either a dense BF16/F16/F32 matrix or dequantizes a pre-quantized MLX 4-bit/8-bit
    /// embedding / LM-head matrix into BF16 bytes `[out_dim, in_dim]`.
    pub(super) fn load_bf16_or_dequant_mlx(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Vec<u8>> {
        if !self.is_mlx_quantized(prefix) {
            return self.load_bf16_bytes(&format!("{prefix}.weight"), &[out_dim, in_dim]);
        }
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");
        let (w_dtype, w_shape, w_bytes) = self.load_raw_tensor(&w_name)?;
        if w_dtype != StDtype::U32 || w_shape.len() != 2 || w_shape[0] != out_dim {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!("invalid MLX quantized table shape {w_dtype:?} {w_shape:?}"),
            });
        }
        let packed_cols = w_shape[1];
        let bits = (packed_cols * 32) / in_dim.max(1);
        if !matches!(bits, 4 | 8) || packed_cols * 32 != in_dim * bits {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!("unsupported MLX table bits={bits}"),
            });
        }
        let (_, s_shape, _) = self.load_raw_tensor(&s_name)?;
        if s_shape.len() != 2 || s_shape[0] != out_dim || s_shape[1] == 0 {
            return Err(LmTrainError::Weight {
                name: s_name,
                reason: format!("invalid MLX scales shape {s_shape:?}"),
            });
        }
        let n_groups = s_shape[1];
        let group_size = in_dim / n_groups;
        let scales_bytes = self.load_bf16_bytes(&s_name, &[out_dim, n_groups])?;
        let biases_bytes = self.load_bf16_bytes(&b_name, &[out_dim, n_groups])?;

        let scales: Vec<f32> = scales_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect();
        let biases: Vec<f32> = biases_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect();
        let words: Vec<u32> = w_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();

        let vals_per_word = 32 / bits;
        let mask = (1_u32 << bits) - 1;
        let mut out = Vec::with_capacity(out_dim * in_dim * 2);
        #[allow(clippy::cast_precision_loss)]
        for r in 0..out_dim {
            let row_words = &words[r * packed_cols..(r + 1) * packed_cols];
            let row_scales = &scales[r * n_groups..(r + 1) * n_groups];
            let row_biases = &biases[r * n_groups..(r + 1) * n_groups];
            for c in 0..in_dim {
                let w = row_words[c / vals_per_word];
                let shift = (c % vals_per_word) * bits;
                let q = ((w >> shift) & mask) as f32;
                let g = c / group_size;
                let v = q * row_scales[g] + row_biases[g];
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        Ok(out)
    }

    /// Loads one transformer linear projection: directly uploads pre-quantized MLX 4-bit/8-bit
    /// triples when present, otherwise loads BF16/F16/F32 and applies `quant_mode`.
    pub(super) fn load_linear<B: Backend>(
        &self,
        dev: &B,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        quant_mode: BaseQuantMode,
    ) -> Result<LinearWeight<B>> {
        if self.is_mlx_quantized(prefix) {
            self.load_mlx_quant_linear(dev, prefix, out_dim, in_dim)
        } else {
            let bytes = self.load_bf16_bytes(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
            upload_linear(dev, &bytes, out_dim, in_dim, quant_mode)
        }
    }
}

pub(crate) fn decode_bf16_bytes(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<u8>> {
    let view = st.tensor(name).map_err(|e| LmTrainError::Weight {
        name: name.to_owned(),
        reason: e.to_string(),
    })?;
    if view.shape() != expected_shape {
        return Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("expected shape {expected_shape:?}, got {:?}", view.shape()),
        });
    }
    match view.dtype() {
        StDtype::BF16 => Ok(view.data().to_vec()),
        StDtype::F16 => {
            let mut out = Vec::with_capacity(view.data().len());
            for &b in view.data().as_chunks::<2>().0 {
                let v = half::f16::from_le_bytes(b).to_f32();
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        StDtype::F32 => {
            let mut out = Vec::with_capacity(view.data().len() / 2);
            for &b in view.data().as_chunks::<4>().0 {
                let v = f32::from_le_bytes(b);
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?}"),
        }),
    }
}

pub(super) fn upload_bf16_bytes<B: Backend>(dev: &B, bytes: &[u8]) -> Result<B::Buffer> {
    let vals: Vec<bf16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_le_bytes(b))
        .collect();
    Ok(dev.device_buffer_from_slice(&vals)?)
}

pub(super) fn upload_bf16_scaled<B: Backend>(
    dev: &B,
    bytes: &[u8],
    scale: f32,
) -> Result<B::Buffer> {
    let vals: Vec<bf16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_f32(bf16::from_le_bytes(b).to_f32() * scale))
        .collect();
    Ok(dev.device_buffer_from_slice(&vals)?)
}

pub(super) fn upload_norm_bf16<B: Backend>(
    dev: &B,
    bytes: &[u8],
    unit_offset: bool,
) -> Result<B::Buffer> {
    if !unit_offset {
        return upload_bf16_bytes(dev, bytes);
    }
    let vals: Vec<bf16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_f32(bf16::from_le_bytes(b).to_f32() + 1.0))
        .collect();
    Ok(dev.device_buffer_from_slice(&vals)?)
}

fn upload_linear<B: Backend>(
    dev: &B,
    bf16_bytes: &[u8],
    out_dim: usize,
    in_dim: usize,
    quant_mode: BaseQuantMode,
) -> Result<LinearWeight<B>> {
    match quant_mode {
        BaseQuantMode::Bf16 => Ok(LinearWeight::Bf16(upload_bf16_bytes(dev, bf16_bytes)?)),
        BaseQuantMode::Q8 { group_size }
        | BaseQuantMode::Q4 { group_size }
        | BaseQuantMode::DynamicQ4 { group_size } => {
            let bits = if matches!(
                quant_mode,
                BaseQuantMode::Q4 { .. } | BaseQuantMode::DynamicQ4 { .. }
            ) {
                4
            } else {
                8
            };
            if in_dim.is_multiple_of(group_size as usize) {
                Ok(LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                    dev, bf16_bytes, out_dim, in_dim, bits, group_size,
                )?))
            } else {
                Ok(LinearWeight::Bf16(upload_bf16_bytes(dev, bf16_bytes)?))
            }
        }
    }
}
