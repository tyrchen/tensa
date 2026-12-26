//! Direct-`pread` `.safetensors` loader targeting unified-memory [`MetalBuffer`] allocations
//! with native ComfyUI `.comfy_quant` (`int8_tensorwise` + `convrot`) parsing (`clade:DES-419`).

use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
};

use half::bf16;
use serde::{Deserialize, Serialize};
use tensa_core::SafetensorsRepo;

use crate::{
    core::QuantFormat,
    metal_runtime::{
        MetalError,
        context::{MetalBuffer, MetalContext, MetalResidencySet},
    },
};

/// Parsed `.comfy_quant` per-layer quantization descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComfyQuantConfig {
    /// Format identifier (e.g. `"int8_tensorwise"`, `"float8_e4m3fn"`).
    pub format: String,
    /// Whether orthogonal block-Hadamard rotation (`convrot`) was applied to input channels.
    #[serde(default)]
    pub convrot: bool,
    /// Hadamard block group size (default 256 when `convrot` is true).
    #[serde(default)]
    pub convrot_groupsize: Option<usize>,
    /// Legacy alias for group size used by some converters.
    #[serde(default)]
    pub group_size: Option<usize>,
}

impl ComfyQuantConfig {
    /// Resolves this descriptor into a normalized [`QuantFormat`].
    ///
    /// # Errors
    /// Returns [`MetalError::Safetensors`] if `convrot` group size is not a supported power of 2.
    pub fn to_quant_format(&self) -> Result<QuantFormat, MetalError> {
        let fmt = self.format.to_ascii_lowercase();
        if fmt.contains("int8") {
            if self.convrot {
                let g = self.convrot_groupsize.or(self.group_size).unwrap_or(256);
                if !g.is_power_of_two() || !(2..=1024).contains(&g) {
                    return Err(MetalError::Safetensors(format!(
                        "unsupported convrot group_size {g} (expected power of 2 in 2..=1024)"
                    )));
                }
                Ok(QuantFormat::Int8ConvRot { group_size: g })
            } else {
                Ok(QuantFormat::Int8Rowwise)
            }
        } else if fmt.contains("float8") || fmt.contains("fp8") {
            Ok(QuantFormat::Fp8E4M3)
        } else {
            Ok(QuantFormat::Bf16)
        }
    }
}

/// Metadata for a tensor stored in one of the opened `.safetensors` files.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Safetensors dtype tag (e.g. `"I8"`, `"BF16"`, `"F32"`, `"U8"`, `"F8_E4M3"`).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Raw byte length of the tensor payload.
    pub byte_len: usize,
}

/// High-level inspection summary of a `.safetensors` checkpoint.
#[derive(Debug, Clone, Serialize)]
pub struct CheckpointSummary {
    /// Total tensor count (excluding `__metadata__`).
    pub total_tensors: usize,
    /// Total tensor payload size in bytes.
    pub total_bytes: u64,
    /// Breakdown of `(dtype -> (tensor_count, total_bytes))`.
    pub dtype_breakdown: BTreeMap<String, (usize, u64)>,
    /// Number of `.comfy_quant` layer metadata tensors found.
    pub comfy_quant_layers: usize,
    /// Distinct `.comfy_quant` format summaries (`format/convrot/group_size -> count`).
    pub quant_formats: BTreeMap<String, usize>,
    /// Top-level `__metadata__` keys present in the safetensors header.
    pub metadata_keys: Vec<String>,
}

/// Loaded GPU linear layer weight supporting dense BF16, INT8 rowwise, and INT8-ConvRot.
#[derive(Debug)]
pub enum LinearWeight {
    /// Unquantized BF16 weight `[out_features, in_features]` + optional BF16 bias `[out_features]`.
    Bf16 {
        /// Weight matrix `[out_features, in_features]` in BF16.
        weight: MetalBuffer,
        /// Optional bias `[out_features]` in BF16.
        bias: Option<MetalBuffer>,
        /// Number of input features (`K`).
        in_features: usize,
        /// Number of output features (`N`).
        out_features: usize,
    },
    /// Quantized INT8 weight `[out_features, in_features]` + per-row FP32 `scale[out_features]`
    /// + optional block-Hadamard rotation (`convrot_group_size`).
    Int8 {
        /// Signed INT8 weight matrix `[out_features, in_features]`.
        weight: MetalBuffer,
        /// Per-output-row FP32 scale `[out_features]` (scalar scales broadcast on load).
        scale: MetalBuffer,
        /// Optional bias `[out_features]` in BF16.
        bias: Option<MetalBuffer>,
        /// Number of input features (`K`).
        in_features: usize,
        /// Number of output features (`N`).
        out_features: usize,
        /// If `Some(g)`, activations must be rotated by Block-FWHT(`g`) before matmul.
        convrot_group_size: Option<usize>,
    },
}

impl LinearWeight {
    /// Input feature dimension (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Bf16 { in_features, .. } | Self::Int8 { in_features, .. } => *in_features,
        }
    }

    /// Output feature dimension (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Bf16 { out_features, .. } | Self::Int8 { out_features, .. } => *out_features,
        }
    }

    /// ConvRot Hadamard group size, if this layer uses ConvRot quantization.
    #[must_use]
    pub const fn convrot_group_size(&self) -> Option<usize> {
        match self {
            Self::Bf16 { .. } => None,
            Self::Int8 {
                convrot_group_size, ..
            } => *convrot_group_size,
        }
    }

    /// Total GPU buffer bytes occupied by this layer's weights, scales, and bias.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { weight, bias, .. } => {
                weight.byte_len()
                    + match bias {
                        Some(b) => b.byte_len(),
                        None => 0,
                    }
            }
            Self::Int8 {
                weight,
                scale,
                bias,
                ..
            } => {
                weight.byte_len()
                    + scale.byte_len()
                    + match bias {
                        Some(b) => b.byte_len(),
                        None => 0,
                    }
            }
        }
    }

    /// Registers all GPU buffers belonging to this linear layer into a [`MetalResidencySet`].
    pub fn add_to_residency(&self, residency: &mut MetalResidencySet) {
        match self {
            Self::Bf16 { weight, bias, .. } => {
                residency.add_buffer(weight);
                if let Some(b) = bias {
                    residency.add_buffer(b);
                }
            }
            Self::Int8 {
                weight,
                scale,
                bias,
                ..
            } => {
                residency.add_buffer(weight);
                residency.add_buffer(scale);
                if let Some(b) = bias {
                    residency.add_buffer(b);
                }
            }
        }
    }
}

/// Direct-`pread` safetensors reader supporting single-file and sharded LTX-2.5 checkpoints
/// backed by [`tensa_core::SafetensorsRepo`].
pub struct SafetensorsReader {
    repo: SafetensorsRepo,
    tensors: HashMap<String, TensorInfo>,
}

impl std::fmt::Debug for SafetensorsReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafetensorsReader")
            .field("num_tensors", &self.tensors.len())
            .finish()
    }
}

impl SafetensorsReader {
    /// Opens a single `.safetensors` file.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the file cannot be read or has an invalid header.
    pub fn open_file(path: &Path) -> Result<Self, MetalError> {
        Self::open_files(&[path.to_path_buf()])
    }

    /// Opens one or more `.safetensors` files and parses their headers without loading payloads.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any file cannot be opened or contains malformed metadata.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self, MetalError> {
        let repo = SafetensorsRepo::open_files(paths)?;
        let mut tensors = HashMap::with_capacity(repo.len());
        for name in repo.tensor_names() {
            if let Some(meta) = repo.meta(name) {
                tensors.insert(
                    name.to_owned(),
                    TensorInfo {
                        dtype: meta.dtype_str().to_owned(),
                        shape: meta.shape.clone(),
                        byte_len: meta.len_bytes,
                    },
                );
            }
        }
        Ok(Self { repo, tensors })
    }

    /// Returns metadata for tensor `name`, if present.
    #[must_use]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Returns all parsed `__metadata__` entries.
    #[must_use]
    pub const fn metadata(&self) -> &HashMap<String, serde_json::Value> {
        self.repo.metadata()
    }

    /// Reads raw bytes for tensor `name` via `pread`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if tensor is missing or `pread` fails.
    pub fn read_raw_bytes(&self, name: &str) -> Result<Vec<u8>, MetalError> {
        let (_, bytes) = self.repo.read_vec(name)?;
        Ok(bytes)
    }

    /// Directly `pread`s tensor `name` into a freshly allocated unified-memory [`MetalBuffer`]
    /// with zero intermediate heap copy.
    ///
    /// # Errors
    /// Returns [`MetalError`] if tensor is missing, allocation fails, or `pread` fails.
    pub fn load_buffer_raw(
        &self,
        ctx: &MetalContext,
        name: &str,
    ) -> Result<(MetalBuffer, TensorInfo), MetalError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?
            .clone();
        let mut buf = ctx.alloc_buffer(info.byte_len)?;
        if info.byte_len > 0 {
            let dst = buf
                .as_mut_bytes()?
                .get_mut(..info.byte_len)
                .ok_or_else(|| {
                    MetalError::Shape("buffer shorter than tensor payload".to_owned())
                })?;
            self.repo.read_into(name, dst)?;
        }
        Ok((buf, info))
    }

    /// Parses a `.comfy_quant` descriptor for layer `prefix` (checking both `<prefix>.comfy_quant`
    /// U8 tensor and `__metadata__["_quantization_metadata"]`).
    ///
    /// # Errors
    /// Returns [`MetalError::Safetensors`] if a `.comfy_quant` payload exists but is invalid JSON.
    pub fn parse_comfy_quant(&self, prefix: &str) -> Result<Option<ComfyQuantConfig>, MetalError> {
        let tensor_key = format!("{prefix}.comfy_quant");
        if self.tensors.contains_key(&tensor_key) {
            let bytes = self.read_raw_bytes(&tensor_key)?;
            let cfg: ComfyQuantConfig = serde_json::from_slice(&bytes).map_err(|e| {
                MetalError::Safetensors(format!("invalid JSON in '{tensor_key}': {e}"))
            })?;
            return Ok(Some(cfg));
        }

        if let Some(qmeta_val) = self.metadata().get("_quantization_metadata") {
            let parsed = if let Some(s) = qmeta_val.as_str() {
                serde_json::from_str::<serde_json::Value>(s).ok()
            } else {
                Some(qmeta_val.clone())
            };
            if let Some(layer_val) = parsed
                .as_ref()
                .and_then(|v| v.get("layers"))
                .and_then(|l| l.get(prefix))
            {
                let cfg: ComfyQuantConfig =
                    serde_json::from_value(layer_val.clone()).map_err(|e| {
                        MetalError::Safetensors(format!(
                            "invalid _quantization_metadata entry for '{prefix}': {e}"
                        ))
                    })?;
                return Ok(Some(cfg));
            }
        }

        Ok(None)
    }

    /// Loads a linear layer at `prefix` (`<prefix>.weight`, optional `<prefix>.bias`,
    /// `<prefix>.weight_scale`, `<prefix>.comfy_quant`) directly into GPU memory.
    ///
    /// # Errors
    /// Returns [`MetalError`] if weights are missing, malformed, or unsupported.
    pub fn load_linear(
        &self,
        ctx: &MetalContext,
        prefix: &str,
    ) -> Result<LinearWeight, MetalError> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let (weight_buf, w_info) = self.load_buffer_raw(ctx, &w_key)?;
        if w_info.shape.len() != 2 {
            return Err(MetalError::Safetensors(format!(
                "linear weight '{w_key}' expected 2D shape, got {:?}",
                w_info.shape
            )));
        }
        let out_features = w_info.shape[0];
        let in_features = w_info.shape[1];

        let bias = if self.tensors.contains_key(&b_key) {
            Some(self.load_bf16_tensor(ctx, &b_key)?)
        } else {
            None
        };

        match w_info.dtype.as_str() {
            "BF16" => Ok(LinearWeight::Bf16 {
                weight: weight_buf,
                bias,
                in_features,
                out_features,
            }),
            "I8" => {
                let scale_key = format!("{prefix}.weight_scale");
                let scale_buf = self.load_rowwise_scale_f32(ctx, &scale_key, out_features)?;
                let convrot_group_size = match self.parse_comfy_quant(prefix)? {
                    Some(cfg) => match cfg.to_quant_format()? {
                        QuantFormat::Int8ConvRot { group_size } => Some(group_size),
                        _ => None,
                    },
                    None => None,
                };
                Ok(LinearWeight::Int8 {
                    weight: weight_buf,
                    scale: scale_buf,
                    bias,
                    in_features,
                    out_features,
                    convrot_group_size,
                })
            }
            other => Err(MetalError::Safetensors(format!(
                "unsupported linear weight dtype '{other}' for '{w_key}'"
            ))),
        }
    }

    /// Loads a BF16 tensor (auto-converting F32 to BF16 if needed) into a [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if missing or incompatible dtype.
    pub fn load_bf16_tensor(
        &self,
        ctx: &MetalContext,
        name: &str,
    ) -> Result<MetalBuffer, MetalError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        match info.dtype.as_str() {
            "BF16" => Ok(self.load_buffer_raw(ctx, name)?.0),
            "F32" => {
                let raw = self.read_raw_bytes(name)?;
                let vals: Vec<bf16> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| bf16::from_f32(f32::from_le_bytes(c)))
                    .collect();
                Ok(ctx.buffer_from_slice(&vals)?)
            }
            other => Err(MetalError::Safetensors(format!(
                "cannot convert tensor '{name}' dtype '{other}' to BF16"
            ))),
        }
    }

    /// Loads a 3x3x3 5D Conv3D weight `[C_out, C_in, 3, 3, 3]` + optional bias `[C_out]` in BF16
    /// and permutes the weight to Channels-Last `[C_out, 27 * C_in]` (`(dt, dh, dw, c_in)` inner
    /// order) as a [`LinearWeight::Bf16`] ready for `im2col_3d_nhwc_bf16` + Metal 4 NAX BF16 GEMM.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the tensor is missing, not 5D 3x3x3, or incompatible dtype.
    pub fn load_conv3d_nhwc_bf16(
        &self,
        ctx: &MetalContext,
        prefix: &str,
    ) -> Result<LinearWeight, MetalError> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let info = self
            .tensors
            .get(&w_key)
            .ok_or_else(|| MetalError::Safetensors(format!("missing conv3d weight '{w_key}'")))?;
        if info.shape.len() != 5 || info.shape[2] != 3 || info.shape[3] != 3 || info.shape[4] != 3 {
            return Err(MetalError::Safetensors(format!(
                "load_conv3d_nhwc_bf16 expects [C_out, C_in, 3, 3, 3] for '{w_key}', got {:?}",
                info.shape
            )));
        }
        let c_out = info.shape[0];
        let c_in = info.shape[1];
        let raw = self.read_raw_bytes(&w_key)?;
        let src_bf16: Vec<bf16> = match info.dtype.as_str() {
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_bits(u16::from_le_bytes(c)))
                .collect(),
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| bf16::from_f32(f32::from_le_bytes(c)))
                .collect(),
            other => {
                return Err(MetalError::Safetensors(format!(
                    "unsupported conv3d dtype '{other}' for '{w_key}'"
                )));
            }
        };

        // Permute [C_out, C_in, 27] -> [C_out, 27, C_in]
        let k_dim = 27 * c_in;
        let mut perm = vec![bf16::ZERO; c_out * k_dim];
        for oc in 0..c_out {
            let src_oc = oc * c_in * 27;
            let dst_oc = oc * k_dim;
            for ic in 0..c_in {
                let src_ic = src_oc + ic * 27;
                for tap in 0..27 {
                    perm[dst_oc + tap * c_in + ic] = src_bf16[src_ic + tap];
                }
            }
        }
        let weight = ctx.buffer_from_slice(&perm)?;
        let bias = if self.tensors.contains_key(&b_key) {
            Some(self.load_bf16_tensor(ctx, &b_key)?)
        } else {
            None
        };
        Ok(LinearWeight::Bf16 {
            weight,
            bias,
            in_features: k_dim,
            out_features: c_out,
        })
    }

    /// Loads an FP32 `Vec<f32>` from a tensor (auto-converting BF16 to F32 if needed).
    ///
    /// # Errors
    /// Returns [`MetalError`] if missing or incompatible dtype.
    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, MetalError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        let raw = self.read_raw_bytes(name)?;
        match info.dtype.as_str() {
            "F32" => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            "BF16" => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_bits(u16::from_le_bytes(c)).to_f32())
                .collect()),
            other => Err(MetalError::Safetensors(format!(
                "cannot convert tensor '{name}' dtype '{other}' to F32"
            ))),
        }
    }

    /// Loads an FP32 [`MetalBuffer`] from a tensor (auto-converting BF16 to F32 if needed).
    ///
    /// # Errors
    /// Returns [`MetalError`] if missing or incompatible dtype.
    pub fn load_f32_tensor(
        &self,
        ctx: &MetalContext,
        name: &str,
    ) -> Result<MetalBuffer, MetalError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        if info.dtype == "F32" {
            return Ok(self.load_buffer_raw(ctx, name)?.0);
        }
        let vals = self.read_f32_vec(name)?;
        Ok(ctx.buffer_from_slice(&vals)?)
    }

    /// Returns whether tensor `name` exists in the opened safetensors file(s).
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn load_rowwise_scale_f32(
        &self,
        ctx: &MetalContext,
        scale_key: &str,
        out_features: usize,
    ) -> Result<MetalBuffer, MetalError> {
        let info = self.tensors.get(scale_key).ok_or_else(|| {
            MetalError::Safetensors(format!("missing scale tensor '{scale_key}'"))
        })?;
        let raw = self.read_raw_bytes(scale_key)?;
        let raw_f32: Vec<f32> = match info.dtype.as_str() {
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_bits(u16::from_le_bytes(c)).to_f32())
                .collect(),
            other => {
                return Err(MetalError::Safetensors(format!(
                    "unsupported scale dtype '{other}' for '{scale_key}'"
                )));
            }
        };

        let normalized = if raw_f32.len() == 1 {
            vec![raw_f32[0]; out_features]
        } else if raw_f32.len() == out_features {
            raw_f32
        } else {
            return Err(MetalError::Safetensors(format!(
                "scale '{scale_key}' has {} elements, expected 1 or {out_features}",
                raw_f32.len()
            )));
        };
        Ok(ctx.buffer_from_slice(&normalized)?)
    }

    /// Produces a human- and JSON-friendly summary of the opened checkpoint(s).
    ///
    /// # Errors
    /// Returns [`MetalError`] if reading a `.comfy_quant` tensor fails.
    pub fn inspect_summary(&self) -> Result<CheckpointSummary, MetalError> {
        let mut total_bytes = 0u64;
        let mut dtype_breakdown: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        let mut comfy_quant_layers = 0usize;
        let mut quant_formats: BTreeMap<String, usize> = BTreeMap::new();

        for (name, info) in &self.tensors {
            total_bytes = total_bytes.saturating_add(info.byte_len as u64);
            let entry = dtype_breakdown.entry(info.dtype.clone()).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(info.byte_len as u64);

            if let Some(prefix) = name.strip_suffix(".comfy_quant") {
                comfy_quant_layers += 1;
                if let Some(cfg) = self.parse_comfy_quant(prefix)? {
                    let key = if cfg.convrot {
                        format!(
                            "{} (convrot, G={})",
                            cfg.format,
                            cfg.convrot_groupsize.or(cfg.group_size).unwrap_or(256)
                        )
                    } else {
                        cfg.format
                    };
                    *quant_formats.entry(key).or_insert(0) += 1;
                }
            }
        }

        let mut metadata_keys: Vec<String> = self.metadata().keys().cloned().collect();
        metadata_keys.sort();

        Ok(CheckpointSummary {
            total_tensors: self.tensors.len(),
            total_bytes,
            dtype_breakdown,
            comfy_quant_layers,
            quant_formats,
            metadata_keys,
        })
    }
}
