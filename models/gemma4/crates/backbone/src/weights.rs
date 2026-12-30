//! Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) GPU-resident weights and unified BF16 / MLX
//! affine Q4/Q5/Q6/Q8 checkpoint loader (`clade:DES-479`, `clade:RFC-135`).

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, DeviceBuffer, QuantWeight, SafetensorsRepo};
use tensa_ops::quant_ops::{MarlinAffineWeight, should_repack_affine_marlin};

use crate::{
    config::{Gemma4ModelConfig, LayerAttentionType, QuantizationConfig},
    error::{Gemma4Error, Result},
};

/// Storage precision requested when loading a BF16 Gemma 4 checkpoint (`clade:RES-233`,
/// `clade:DES-479`).
///
/// Pre-quantized MLX checkpoints ignore this setting. All affine weights retain their native
/// packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BaseQuantMode {
    /// Native BF16 dense weights (default).
    #[default]
    Bf16,
    /// MLX-compatible affine 8-bit quantized linear projections (~2× linear VRAM reduction).
    Q8 {
        /// Group size along the input dimension (`32`, `64`, or `128`).
        group_size: u32,
    },
    /// MLX-compatible affine 4-bit quantized linear projections (~3.5× linear VRAM reduction).
    Q4 {
        /// Group size along the input dimension (`32`, `64`, or `128`).
        group_size: u32,
    },
}

/// A 2D projection or embedding matrix resident in GPU memory as dense BF16, MLX affine
/// `Q4`/`Q5`/`Q6`/`Q8`, or load-time Marlin-repacked `Q4`/`Q8`.
#[derive(Debug)]
pub enum LinearWeight<B: Backend> {
    /// Row-major BF16 matrix `[out_dim, in_dim]`.
    Bf16(B::Buffer),
    /// MLX affine quantized matrix (`bits` in `{4, 5, 6, 8}`, `group_size` in `{32, 64, 128}`).
    Quant(QuantWeight<B>),
    /// Load-time Marlin-repacked affine `Q4`/`Q8` matrix for Tensor Core GEMM/GEMV.
    Marlin(MarlinAffineWeight<B>),
    /// Row-concatenated projections with different native widths (inference only).
    Mixed(Vec<QuantWeight<B>>),
}

impl<B: Backend> LinearWeight<B> {
    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16(b) => b.len_bytes(),
            Self::Quant(q) => q.memory_bytes(),
            Self::Marlin(m) => m.memory_bytes(),
            Self::Mixed(parts) => parts.iter().map(QuantWeight::memory_bytes).sum(),
        }
    }

    /// Appends all underlying device buffers for residency pinning.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::Bf16(b) => out.push(b),
            Self::Quant(q) => out.extend([&q.w_q, &q.scales, &q.biases]),
            Self::Marlin(m) => out.extend([&m.w_marlin, &m.sb_marlin]),
            Self::Mixed(parts) => {
                for q in parts {
                    out.extend([&q.w_q, &q.scales, &q.biases]);
                }
            }
        }
    }

    /// Returns the dense BF16 buffer if this weight is stored in BF16.
    #[must_use]
    pub const fn as_bf16(&self) -> Option<&B::Buffer> {
        match self {
            Self::Bf16(b) => Some(b),
            Self::Quant(_) | Self::Marlin(_) | Self::Mixed(_) => None,
        }
    }

    /// Quantizes row-major BF16 weight bytes `[out_dim, in_dim]` and repacks them into a
    /// load-time [`MarlinAffineWeight`] (`bits` in `{4, 8}`, `group_size` in `{32, 64, 128}`).
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid shape/quantization spec or GPU upload failure.
    pub fn from_bf16_marlin(
        dev: &B,
        bf16_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<Self> {
        let bf16_vals: Vec<bf16> = bf16_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect();
        Ok(Self::Marlin(MarlinAffineWeight::from_bf16_slice(
            dev, &bf16_vals, out_dim, in_dim, bits, group_size,
        )?))
    }
}

/// Shared Per-Layer Embedding (PLE) projection weights (`E2B` / `E4B`).
#[derive(Debug)]
pub struct PleWeights<B: Backend> {
    /// Token PLE table `[vocab_ple, num_layers * ple_dim]`.
    pub embed_tokens_per_layer: LinearWeight<B>,
    /// Context PLE projection `[num_layers * ple_dim, hidden_size]`.
    pub per_layer_model_projection: LinearWeight<B>,
    /// Per-layer projection RMSNorm weight `[ple_dim]`.
    pub per_layer_projection_norm: B::Buffer,
}

impl<B: Backend> PleWeights<B> {
    /// Total device memory bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.embed_tokens_per_layer.memory_bytes()
            + self.per_layer_model_projection.memory_bytes()
            + self.per_layer_projection_norm.len_bytes()
    }

    /// Appends all underlying device buffers for residency pinning.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        self.embed_tokens_per_layer.collect_buffers(out);
        self.per_layer_model_projection.collect_buffers(out);
        out.push(&self.per_layer_projection_norm);
    }
}

/// Per-layer PLE gate, projection, and post-norm weights.
#[derive(Debug)]
pub struct LayerPleWeights<B: Backend> {
    /// Gate projection `[ple_dim, hidden_size]`.
    pub input_gate: LinearWeight<B>,
    /// Output projection `[hidden_size, ple_dim]`.
    pub projection: LinearWeight<B>,
    /// Post-PLE RMSNorm weight `[hidden_size]`.
    pub post_norm: B::Buffer,
}

/// Attention projection weights for one transformer layer.
#[derive(Debug)]
pub enum AttnProj<B: Backend> {
    /// Non-KV-shared layer: fused `[q_proj; k_proj (; v_proj)]` weight + `k_norm`.
    FusedQkv {
        /// Fused QKV matrix.
        qkv_proj: LinearWeight<B>,
        /// Per-head key RMSNorm weight `[head_dim]`.
        k_norm: B::Buffer,
        /// `true` when `V = K` before norms (`12B` / `31B` full layers).
        k_eq_v: bool,
    },
    /// KV-shared layer (`l >= first_kv_shared_layer`): Q projection only.
    SharedQOnly {
        /// Query projection matrix `[n_heads * head_dim, hidden_size]`.
        q_proj: LinearWeight<B>,
    },
}

/// One GPU-resident Gemma 4 decoder layer.
#[derive(Debug)]
pub struct Gemma4Layer<B: Backend> {
    /// Sliding or full attention schedule for this layer.
    pub attn_type: LayerAttentionType,
    /// Per-head dimension (`256` sliding, `512` full).
    pub head_dim: usize,
    /// KV head count for this layer.
    pub kv_heads: usize,
    /// MLP intermediate dimension (doubled on double-wide KV-shared layers).
    pub inter_dim: usize,
    /// Whether this layer supplies shared KV to trailing KV-shared layers.
    pub stores_shared_kv: bool,
    /// Pre-attention RMSNorm `[D]`.
    pub input_layernorm: B::Buffer,
    /// QKV or shared-Q projection.
    pub attn_proj: AttnProj<B>,
    /// Per-head query RMSNorm `[head_dim]`.
    pub q_norm: B::Buffer,
    /// Attention output projection `[D, n_heads * head_dim]`.
    pub o_proj: LinearWeight<B>,
    /// Post-attention RMSNorm `[D]`.
    pub post_attention_layernorm: B::Buffer,
    /// Pre-MLP RMSNorm `[D]`.
    pub pre_feedforward_layernorm: B::Buffer,
    /// Load-time fused `[gate_proj; up_proj]` (`[2 * inter_dim, D]`).
    pub gate_up_proj: LinearWeight<B>,
    /// MLP down projection `[D, inter_dim]`.
    pub down_proj: LinearWeight<B>,
    /// Post-MLP RMSNorm `[D]`.
    pub post_feedforward_layernorm: B::Buffer,
    /// Optional per-layer PLE weights.
    pub ple: Option<LayerPleWeights<B>>,
    /// Multiplicative layer output scalar (`layer_scalar`, default `1.0`).
    pub layer_scalar: f32,
}

impl<B: Backend> Gemma4Layer<B> {
    /// Bytes occupied by linear projection weights in this layer.
    #[must_use]
    pub fn linear_memory_bytes(&self) -> usize {
        let proj_bytes = match &self.attn_proj {
            AttnProj::FusedQkv { qkv_proj, .. } => qkv_proj.memory_bytes(),
            AttnProj::SharedQOnly { q_proj } => q_proj.memory_bytes(),
        };
        let mut total = proj_bytes
            + self.o_proj.memory_bytes()
            + self.gate_up_proj.memory_bytes()
            + self.down_proj.memory_bytes();
        if let Some(ple) = &self.ple {
            total += ple.input_gate.memory_bytes() + ple.projection.memory_bytes();
        }
        total
    }

    /// Total bytes occupied by all weights in this layer.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let k_norm_bytes = match &self.attn_proj {
            AttnProj::FusedQkv { k_norm, .. } => k_norm.len_bytes(),
            AttnProj::SharedQOnly { .. } => 0,
        };
        let ple_norm_bytes = self.ple.as_ref().map_or(0, |p| p.post_norm.len_bytes());
        self.linear_memory_bytes()
            + self.input_layernorm.len_bytes()
            + k_norm_bytes
            + self.q_norm.len_bytes()
            + self.post_attention_layernorm.len_bytes()
            + self.pre_feedforward_layernorm.len_bytes()
            + self.post_feedforward_layernorm.len_bytes()
            + ple_norm_bytes
    }

    /// Appends all device buffers in this layer for residency pinning.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.push(&self.input_layernorm);
        match &self.attn_proj {
            AttnProj::FusedQkv {
                qkv_proj, k_norm, ..
            } => {
                qkv_proj.collect_buffers(out);
                out.push(k_norm);
            }
            AttnProj::SharedQOnly { q_proj } => q_proj.collect_buffers(out),
        }
        out.push(&self.q_norm);
        self.o_proj.collect_buffers(out);
        out.push(&self.post_attention_layernorm);
        out.push(&self.pre_feedforward_layernorm);
        self.gate_up_proj.collect_buffers(out);
        self.down_proj.collect_buffers(out);
        out.push(&self.post_feedforward_layernorm);
        if let Some(ple) = &self.ple {
            ple.input_gate.collect_buffers(out);
            ple.projection.collect_buffers(out);
            out.push(&ple.post_norm);
        }
    }
}

/// Complete GPU-resident text decoder weights for Gemma 4 Dense models.
#[derive(Debug)]
pub struct Gemma4Weights<B: Backend> {
    /// Input token embedding table `[vocab_size, hidden_size]`.
    pub embed_tokens: LinearWeight<B>,
    /// Optional separate LM head `[vocab_size, hidden_size]` (`None` when `tie_word_embeddings`).
    pub lm_head: Option<LinearWeight<B>>,
    /// Optional shared PLE weights (`E2B` / `E4B`).
    pub ple: Option<PleWeights<B>>,
    /// All decoder layers `0..num_hidden_layers`.
    pub layers: Vec<Gemma4Layer<B>>,
    /// Final RMSNorm `[hidden_size]`.
    pub final_norm: B::Buffer,
}

impl<B: Backend> Gemma4Weights<B> {
    /// Returns the LM head weight (either untied `lm_head` or tied `embed_tokens`).
    #[must_use]
    pub fn readout_weight(&self) -> &LinearWeight<B> {
        self.lm_head.as_ref().unwrap_or(&self.embed_tokens)
    }

    /// Total GPU weight footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.embed_tokens.memory_bytes() + self.final_norm.len_bytes();
        if let Some(h) = &self.lm_head {
            total += h.memory_bytes();
        }
        if let Some(p) = &self.ple {
            total += p.memory_bytes();
        }
        for layer in &self.layers {
            total += layer.memory_bytes();
        }
        total
    }

    /// Appends all GPU weight buffers for residency pinning.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        self.embed_tokens.collect_buffers(out);
        if let Some(h) = &self.lm_head {
            h.collect_buffers(out);
        }
        if let Some(p) = &self.ple {
            p.collect_buffers(out);
        }
        for layer in &self.layers {
            layer.collect_buffers(out);
        }
        out.push(&self.final_norm);
    }

    /// Loads all text decoder weights from a safetensors checkpoint directory.
    ///
    /// Automatically detects tensor prefix (`model.language_model`, `language_model.model`, or
    /// `model`) and loads pre-quantized MLX affine tensors when present, or
    /// applies `quant_mode` online quantization to BF16/F32 checkpoints.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on missing tensors, mismatched shapes, or GPU upload failures.
    pub fn load(
        dev: &B,
        repo: &SafetensorsRepo,
        config: &Gemma4ModelConfig,
        quant_mode: BaseQuantMode,
    ) -> Result<Self> {
        let pfx = detect_text_prefix(repo);
        let tc = &config.text;
        let ckpt_q = config.quantization;

        let embed_tokens = load_embed_weight(
            dev,
            repo,
            &format!("{pfx}.embed_tokens.weight"),
            ckpt_q,
            quant_mode,
        )?;
        let lm_head = if tc.tie_word_embeddings {
            None
        } else {
            let candidates = [
                format!("{pfx}.lm_head.weight"),
                "language_model.lm_head.weight".to_owned(),
                "lm_head.weight".to_owned(),
            ];
            let found = candidates.iter().find(|k| repo.contains(k));
            match found {
                Some(key) => Some(load_linear_weight_with_marlin(
                    dev, repo, key, ckpt_q, quant_mode, false,
                )?),
                None => None,
            }
        };

        let ple = if tc.hidden_size_per_layer_input > 0 {
            Some(PleWeights {
                embed_tokens_per_layer: load_embed_weight(
                    dev,
                    repo,
                    &format!("{pfx}.embed_tokens_per_layer.weight"),
                    ckpt_q,
                    quant_mode,
                )?,
                per_layer_model_projection: load_linear_weight(
                    dev,
                    repo,
                    &format!("{pfx}.per_layer_model_projection.weight"),
                    ckpt_q,
                    quant_mode,
                )?,
                per_layer_projection_norm: load_bf16_buf(
                    dev,
                    repo,
                    &format!("{pfx}.per_layer_projection_norm.weight"),
                )?,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let lp = format!("{pfx}.layers.{l}");
            let attn_type = tc.layer_types[l];
            let (head_dim, kv_heads, k_eq_v) = tc.layer_attn_dims(l);
            let inter_dim = tc.layer_intermediate_size(l);
            let is_shared = tc.is_kv_shared_layer(l);
            let stores_shared_kv = tc.stores_shared_kv(l);

            let input_layernorm =
                load_bf16_buf(dev, repo, &format!("{lp}.input_layernorm.weight"))?;
            let q_norm = load_bf16_buf(dev, repo, &format!("{lp}.self_attn.q_norm.weight"))?;
            let attn_proj = if is_shared {
                AttnProj::SharedQOnly {
                    q_proj: load_linear_weight(
                        dev,
                        repo,
                        &format!("{lp}.self_attn.q_proj.weight"),
                        ckpt_q,
                        quant_mode,
                    )?,
                }
            } else {
                let q_name = format!("{lp}.self_attn.q_proj.weight");
                let k_name = format!("{lp}.self_attn.k_proj.weight");
                let qkv_proj = if k_eq_v {
                    load_concat_linear_weight(dev, repo, &[&q_name, &k_name], ckpt_q, quant_mode)?
                } else {
                    let v_name = format!("{lp}.self_attn.v_proj.weight");
                    load_concat_linear_weight(
                        dev,
                        repo,
                        &[&q_name, &k_name, &v_name],
                        ckpt_q,
                        quant_mode,
                    )?
                };
                let k_norm = load_bf16_buf(dev, repo, &format!("{lp}.self_attn.k_norm.weight"))?;
                AttnProj::FusedQkv {
                    qkv_proj,
                    k_norm,
                    k_eq_v,
                }
            };

            let o_proj = load_linear_weight(
                dev,
                repo,
                &format!("{lp}.self_attn.o_proj.weight"),
                ckpt_q,
                quant_mode,
            )?;
            let post_attention_layernorm =
                load_bf16_buf(dev, repo, &format!("{lp}.post_attention_layernorm.weight"))?;
            let pre_feedforward_layernorm =
                load_bf16_buf(dev, repo, &format!("{lp}.pre_feedforward_layernorm.weight"))?;
            let gate_name = format!("{lp}.mlp.gate_proj.weight");
            let up_name = format!("{lp}.mlp.up_proj.weight");
            let gate_up_proj =
                load_concat_linear_weight(dev, repo, &[&gate_name, &up_name], ckpt_q, quant_mode)?;
            let down_proj = load_linear_weight(
                dev,
                repo,
                &format!("{lp}.mlp.down_proj.weight"),
                ckpt_q,
                quant_mode,
            )?;
            let post_feedforward_layernorm = load_bf16_buf(
                dev,
                repo,
                &format!("{lp}.post_feedforward_layernorm.weight"),
            )?;

            let layer_ple = if tc.hidden_size_per_layer_input > 0 {
                Some(LayerPleWeights {
                    input_gate: load_linear_weight(
                        dev,
                        repo,
                        &format!("{lp}.per_layer_input_gate.weight"),
                        ckpt_q,
                        quant_mode,
                    )?,
                    projection: load_linear_weight(
                        dev,
                        repo,
                        &format!("{lp}.per_layer_projection.weight"),
                        ckpt_q,
                        quant_mode,
                    )?,
                    post_norm: load_bf16_buf(
                        dev,
                        repo,
                        &format!("{lp}.post_per_layer_input_norm.weight"),
                    )?,
                })
            } else {
                None
            };

            let layer_scalar =
                load_scalar_f32_opt(repo, &format!("{lp}.layer_scalar"))?.unwrap_or(1.0);

            layers.push(Gemma4Layer {
                attn_type,
                head_dim,
                kv_heads,
                inter_dim,
                stores_shared_kv,
                input_layernorm,
                attn_proj,
                q_norm,
                o_proj,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                gate_up_proj,
                down_proj,
                post_feedforward_layernorm,
                ple: layer_ple,
                layer_scalar,
            });
        }

        let final_norm = load_bf16_buf(dev, repo, &format!("{pfx}.norm.weight"))?;
        Ok(Self {
            embed_tokens,
            lm_head,
            ple,
            layers,
            final_norm,
        })
    }
}

/// Detects the safetensors tensor-name prefix for Gemma 4 text weights.
#[must_use]
pub fn detect_text_prefix(repo: &SafetensorsRepo) -> &'static str {
    if repo.contains("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else if repo.contains("language_model.model.embed_tokens.weight") {
        "language_model.model"
    } else {
        "model"
    }
}

fn scales_and_biases_names(weight_name: &str) -> Option<(String, String)> {
    let base = weight_name.strip_suffix(".weight")?;
    Some((format!("{base}.scales"), format!("{base}.biases")))
}

pub(crate) fn infer_mlx_quant_spec(
    repo: &SafetensorsRepo,
    name: &str,
    preferred_group_size: Option<u32>,
) -> Result<Option<(usize, usize, u32, u32)>> {
    let meta = repo.meta(name).ok_or_else(|| Gemma4Error::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    if meta.dtype != StDtype::U32 {
        return Ok(None);
    }
    let Some((s_name, b_name)) = scales_and_biases_names(name) else {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "U32 quantized tensor missing `.weight` suffix".to_owned(),
        });
    };
    let s_meta = repo.meta(&s_name).ok_or_else(|| Gemma4Error::Weight {
        name: s_name.clone(),
        reason: "missing `.scales` tensor for MLX quantized weight".to_owned(),
    })?;
    if repo.meta(&b_name).is_none_or(|b| b.shape != s_meta.shape) {
        return Err(Gemma4Error::Weight {
            name: b_name,
            reason: "missing or mismatched `.biases` tensor for MLX quantized weight".to_owned(),
        });
    }
    if meta.shape.len() != 2 || s_meta.shape.len() != 2 || meta.shape[0] != s_meta.shape[0] {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: format!(
                "invalid MLX quantized shape {:?} vs scales {:?}",
                meta.shape, s_meta.shape
            ),
        });
    }
    let out_dim = meta.shape[0];
    let packed_u32_cols = meta.shape[1];
    let num_groups = s_meta.shape[1];
    if out_dim == 0
        || packed_u32_cols == 0
        || num_groups == 0
        || out_dim
            .checked_mul(packed_u32_cols)
            .and_then(|n| n.checked_mul(4))
            != Some(meta.len_bytes)
    {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "invalid packed MLX weight dimensions or byte count".to_owned(),
        });
    }
    let (bits, group_size) =
        infer_bits_group_from_ratio(name, packed_u32_cols, num_groups, preferred_group_size)?;
    let in_dim =
        num_groups
            .checked_mul(group_size as usize)
            .ok_or_else(|| Gemma4Error::Weight {
                name: name.to_owned(),
                reason: "MLX input width overflow".to_owned(),
            })?;
    Ok(Some((out_dim, in_dim, bits, group_size)))
}

fn infer_bits_group_from_ratio(
    name: &str,
    packed_u32_cols: usize,
    num_groups: usize,
    preferred_group_size: Option<u32>,
) -> Result<(u32, u32)> {
    // A mixed checkpoint can override the global bit width on individual tensors.
    // Prefer its group size to disambiguate e.g. Q8/32 from Q4/64.
    let preferred = preferred_group_size
        .filter(|size| matches!(size, 32 | 64 | 128))
        .unwrap_or(64);
    for group_size in [preferred, 64, 32, 128] {
        for bits in [4_u32, 5, 6, 8] {
            let words = (group_size / 32) * bits;
            if num_groups.checked_mul(words as usize) == Some(packed_u32_cols) {
                return Ok((bits, group_size));
            }
        }
    }
    Err(Gemma4Error::Weight {
        name: name.to_owned(),
        reason: format!(
            "cannot infer Q4/Q5/Q6/Q8 quantization spec from packed_u32_cols={packed_u32_cols}, \
             num_groups={num_groups}"
        ),
    })
}

fn read_bf16_matrix_bytes(repo: &SafetensorsRepo, name: &str) -> Result<(usize, usize, Vec<u8>)> {
    let (meta, raw) = repo.read_vec(name)?;
    if meta.shape.len() != 2 {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: format!("expected 2D matrix weight, got shape {:?}", meta.shape),
        });
    }
    let (out_dim, in_dim) = (meta.shape[0], meta.shape[1]);
    let bytes = convert_raw_to_bf16_bytes(name, meta.dtype, raw)?;
    Ok((out_dim, in_dim, bytes))
}

fn convert_raw_to_bf16_bytes(name: &str, dtype: StDtype, raw: Vec<u8>) -> Result<Vec<u8>> {
    match dtype {
        StDtype::BF16 => Ok(raw),
        StDtype::F16 => {
            let mut out = Vec::with_capacity(raw.len());
            for &b in raw.as_chunks::<2>().0 {
                out.extend_from_slice(
                    &bf16::from_f32(half::f16::from_le_bytes(b).to_f32())
                        .to_bits()
                        .to_le_bytes(),
                );
            }
            Ok(out)
        }
        StDtype::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &b in raw.as_chunks::<4>().0 {
                out.extend_from_slice(
                    &bf16::from_f32(f32::from_le_bytes(b))
                        .to_bits()
                        .to_le_bytes(),
                );
            }
            Ok(out)
        }
        other => Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?} (expected BF16, F16, or F32)"),
        }),
    }
}

/// Loads an embedding table: preserves pre-quantized MLX values, otherwise stays BF16
/// (preserving full embedding fidelity unless the checkpoint itself is pre-quantized).
fn load_embed_weight<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    ckpt_q: Option<QuantizationConfig>,
    _quant_mode: BaseQuantMode,
) -> Result<LinearWeight<B>> {
    if let Some((out_dim, in_dim, bits, group_size)) =
        infer_mlx_quant_spec(repo, name, ckpt_q.map(|q| q.group_size))?
    {
        return load_mlx_quant_single(dev, repo, name, out_dim, in_dim, bits, group_size)
            .map(LinearWeight::Quant);
    }
    Ok(LinearWeight::Bf16(load_bf16_buf(dev, repo, name)?))
}

pub(super) fn load_mlx_quant_single<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
) -> Result<QuantWeight<B>> {
    let (s_name, b_name) = scales_and_biases_names(name).ok_or_else(|| Gemma4Error::Weight {
        name: name.to_owned(),
        reason: "missing `.weight` suffix".to_owned(),
    })?;
    let (_, w_q) = repo.load_buffer(dev, name)?;
    let scales = load_bf16_buf(dev, repo, &s_name)?;
    let biases = load_bf16_buf(dev, repo, &b_name)?;
    Ok(QuantWeight {
        w_q,
        scales,
        biases,
        out_dim: u32::try_from(out_dim).map_err(|_| Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "out_dim exceeds u32".to_owned(),
        })?,
        in_dim: u32::try_from(in_dim).map_err(|_| Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "in_dim exceeds u32".to_owned(),
        })?,
        bits,
        group_size,
    })
}

fn load_linear_weight<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    ckpt_q: Option<QuantizationConfig>,
    quant_mode: BaseQuantMode,
) -> Result<LinearWeight<B>> {
    load_linear_weight_with_marlin(dev, repo, name, ckpt_q, quant_mode, true)
}

fn load_linear_weight_with_marlin<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    ckpt_q: Option<QuantizationConfig>,
    quant_mode: BaseQuantMode,
    allow_marlin: bool,
) -> Result<LinearWeight<B>> {
    let want_marlin = allow_marlin && should_repack_affine_marlin(dev);
    if let Some((out_dim, in_dim, bits, group_size)) =
        infer_mlx_quant_spec(repo, name, ckpt_q.map(|q| q.group_size))?
    {
        if want_marlin && matches!(bits, 4 | 8) {
            let (s_name, b_name) =
                scales_and_biases_names(name).ok_or_else(|| Gemma4Error::Weight {
                    name: name.to_owned(),
                    reason: "missing `.weight` suffix".to_owned(),
                })?;
            let (_, w_raw) = repo.read_vec(name)?;
            let (s_meta, s_raw) = repo.read_vec(&s_name)?;
            let (b_meta, b_raw) = repo.read_vec(&b_name)?;
            let s_bf16 = convert_raw_to_bf16_bytes(&s_name, s_meta.dtype, s_raw)?;
            let b_bf16 = convert_raw_to_bf16_bytes(&b_name, b_meta.dtype, b_raw)?;
            let s_u16: Vec<u16> = s_bf16
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            let b_u16: Vec<u16> = b_bf16
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            return Ok(LinearWeight::Marlin(
                MarlinAffineWeight::from_mlx_quant_bytes(
                    dev, &w_raw, &s_u16, &b_u16, out_dim, in_dim, bits, group_size,
                )?,
            ));
        }
        return load_mlx_quant_single(dev, repo, name, out_dim, in_dim, bits, group_size)
            .map(LinearWeight::Quant);
    }
    match quant_mode {
        BaseQuantMode::Bf16 => Ok(LinearWeight::Bf16(load_bf16_buf(dev, repo, name)?)),
        BaseQuantMode::Q8 { group_size } | BaseQuantMode::Q4 { group_size } => {
            let bits = if matches!(quant_mode, BaseQuantMode::Q4 { .. }) {
                4
            } else {
                8
            };
            let (out_dim, in_dim, bytes) = read_bf16_matrix_bytes(repo, name)?;
            if in_dim.is_multiple_of(group_size as usize) {
                if want_marlin {
                    LinearWeight::from_bf16_marlin(dev, &bytes, out_dim, in_dim, bits, group_size)
                } else {
                    Ok(LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                        dev, &bytes, out_dim, in_dim, bits, group_size,
                    )?))
                }
            } else {
                Ok(LinearWeight::Bf16(dev.device_buffer_from_slice(&bytes)?))
            }
        }
    }
}

fn load_concat_linear_weight<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    names: &[&str],
    ckpt_q: Option<QuantizationConfig>,
    quant_mode: BaseQuantMode,
) -> Result<LinearWeight<B>> {
    let first = *names.first().ok_or_else(|| Gemma4Error::Weight {
        name: "<concat>".to_owned(),
        reason: "empty concat list".to_owned(),
    })?;
    if let Some((_, in_dim0, bits0, gs0)) =
        infer_mlx_quant_spec(repo, first, ckpt_q.map(|q| q.group_size))?
    {
        let mut specs = Vec::with_capacity(names.len());
        let mut total_out = 0_usize;
        let mut w_all = Vec::new();
        let mut s_all = Vec::new();
        let mut b_all = Vec::new();
        for &name in names {
            let Some((o, i, bits, gs)) =
                infer_mlx_quant_spec(repo, name, ckpt_q.map(|q| q.group_size))?
            else {
                return Err(Gemma4Error::Weight {
                    name: name.to_owned(),
                    reason: "mixed quantized and dense tensors in fused concat".to_owned(),
                });
            };
            if i != in_dim0 || gs != gs0 {
                return Err(Gemma4Error::Weight {
                    name: name.to_owned(),
                    reason: format!(
                        "mismatched quantized concat spec ({i},{bits},{gs}) vs \
                         ({in_dim0},{bits0},{gs0})"
                    ),
                });
            }
            specs.push((name, o, bits));
        }
        // A single kernel can only interpret one packing. Keep heterogeneous
        // projections separate rather than padding their codes to the widest one.
        if specs.iter().any(|&(_, _, bits)| bits != bits0) {
            let parts = specs
                .into_iter()
                .map(|(name, o, bits)| {
                    load_mlx_quant_single(dev, repo, name, o, in_dim0, bits, gs0)
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(LinearWeight::Mixed(parts));
        }
        for (name, o, _) in specs {
            let (s_name, b_name) =
                scales_and_biases_names(name).ok_or_else(|| Gemma4Error::Weight {
                    name: name.to_owned(),
                    reason: "missing `.weight` suffix".to_owned(),
                })?;
            w_all.extend(repo.read_vec(name)?.1);
            let (s_meta, s_raw) = repo.read_vec(&s_name)?;
            let (b_meta, b_raw) = repo.read_vec(&b_name)?;
            total_out += o;
            s_all.extend_from_slice(&convert_raw_to_bf16_bytes(&s_name, s_meta.dtype, s_raw)?);
            b_all.extend_from_slice(&convert_raw_to_bf16_bytes(&b_name, b_meta.dtype, b_raw)?);
        }
        if should_repack_affine_marlin(dev) && matches!(bits0, 4 | 8) {
            let s_u16: Vec<u16> = s_all
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            let b_u16: Vec<u16> = b_all
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            return Ok(LinearWeight::Marlin(
                MarlinAffineWeight::from_mlx_quant_bytes(
                    dev, &w_all, &s_u16, &b_u16, total_out, in_dim0, bits0, gs0,
                )?,
            ));
        }
        return Ok(LinearWeight::Quant(QuantWeight {
            w_q: dev.device_buffer_from_slice(&w_all)?,
            scales: dev.device_buffer_from_slice(&s_all)?,
            biases: dev.device_buffer_from_slice(&b_all)?,
            out_dim: u32::try_from(total_out).map_err(|_| Gemma4Error::Weight {
                name: first.to_owned(),
                reason: "concat out_dim exceeds u32".to_owned(),
            })?,
            in_dim: u32::try_from(in_dim0).map_err(|_| Gemma4Error::Weight {
                name: first.to_owned(),
                reason: "concat in_dim exceeds u32".to_owned(),
            })?,
            bits: bits0,
            group_size: gs0,
        }));
    }

    match quant_mode {
        BaseQuantMode::Bf16 => Ok(LinearWeight::Bf16(load_concat_bf16_buf(dev, repo, names)?)),
        BaseQuantMode::Q8 { group_size } | BaseQuantMode::Q4 { group_size } => {
            let bits = if matches!(quant_mode, BaseQuantMode::Q4 { .. }) {
                4
            } else {
                8
            };
            let mut total_out = 0_usize;
            let mut in_dim = 0_usize;
            let mut combined = Vec::new();
            for &name in names {
                let (o, i, bytes) = read_bf16_matrix_bytes(repo, name)?;
                if in_dim == 0 {
                    in_dim = i;
                } else if i != in_dim {
                    return Err(Gemma4Error::Weight {
                        name: name.to_owned(),
                        reason: format!("mismatched concat in_dim ({i} != {in_dim})"),
                    });
                }
                total_out += o;
                combined.extend_from_slice(&bytes);
            }
            if in_dim.is_multiple_of(group_size as usize) {
                if should_repack_affine_marlin(dev) {
                    LinearWeight::from_bf16_marlin(
                        dev, &combined, total_out, in_dim, bits, group_size,
                    )
                } else {
                    Ok(LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                        dev, &combined, total_out, in_dim, bits, group_size,
                    )?))
                }
            } else {
                Ok(LinearWeight::Bf16(dev.device_buffer_from_slice(&combined)?))
            }
        }
    }
}

/// Loads a BF16 or F32 tensor from `repo` onto GPU memory as BF16.
///
/// # Errors
///
/// Returns [`Gemma4Error::Weight`] if the tensor is missing or has an unsupported dtype.
pub fn load_bf16_buf<B: Backend>(dev: &B, repo: &SafetensorsRepo, name: &str) -> Result<B::Buffer> {
    let meta = repo.meta(name).ok_or_else(|| Gemma4Error::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    match meta.dtype {
        StDtype::BF16 => Ok(repo.load_buffer(dev, name)?.1),
        StDtype::F16 => {
            let (_, raw) = repo.read_vec(name)?;
            let out: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_f32(half::f16::from_le_bytes(b).to_f32()).to_bits())
                .collect();
            Ok(dev.buffer_from_slice(&out)?)
        }
        StDtype::F32 => {
            let (_, raw) = repo.read_vec(name)?;
            let out: Vec<u16> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| bf16::from_f32(f32::from_le_bytes(b)).to_bits())
                .collect();
            Ok(dev.buffer_from_slice(&out)?)
        }
        other => Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?} (expected BF16, F16, or F32)"),
        }),
    }
}

fn load_concat_bf16_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    names: &[&str],
) -> Result<B::Buffer> {
    let mut total_bytes = 0_usize;
    for &name in names {
        let meta = repo.meta(name).ok_or_else(|| Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "tensor not found".to_owned(),
        })?;
        let elems: usize = meta.shape.iter().product();
        total_bytes += elems * 2;
    }
    let mut combined = Vec::with_capacity(total_bytes);
    for &name in names {
        let (meta, raw) = repo.read_vec(name)?;
        combined.extend_from_slice(&convert_raw_to_bf16_bytes(name, meta.dtype, raw)?);
    }
    Ok(dev.device_buffer_from_slice(&combined)?)
}

/// Loads a BF16/F32 tensor into host `Vec<bf16>`.
///
/// # Errors
///
/// Returns [`Gemma4Error::Weight`] if the tensor is missing or has an unsupported dtype.
pub fn load_bf16_vec(repo: &SafetensorsRepo, name: &str) -> Result<Vec<bf16>> {
    let (meta, raw) = repo.read_vec(name)?;
    match meta.dtype {
        StDtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect()),
        StDtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_f32(half::f16::from_le_bytes(b).to_f32()))
            .collect()),
        StDtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| bf16::from_f32(f32::from_le_bytes(b)))
            .collect()),
        other => Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?} (expected BF16, F16, or F32)"),
        }),
    }
}

fn load_scalar_f32_opt(repo: &SafetensorsRepo, name: &str) -> Result<Option<f32>> {
    let Some(meta) = repo.meta(name) else {
        return Ok(None);
    };
    let (_, raw) = repo.read_vec(name)?;
    let val = match meta.dtype {
        StDtype::BF16 if raw.len() >= 2 => bf16::from_le_bytes([raw[0], raw[1]]).to_f32(),
        StDtype::F16 if raw.len() >= 2 => half::f16::from_le_bytes([raw[0], raw[1]]).to_f32(),
        StDtype::F32 if raw.len() >= 4 => f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        other => {
            return Err(Gemma4Error::Weight {
                name: name.to_owned(),
                reason: format!("unsupported scalar dtype {other:?}"),
            });
        }
    };
    Ok(Some(val))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_mixed_widths_and_reject_invalid_ratios() -> Result<()> {
        for group_size in [32, 64, 128] {
            let config = Some(group_size);
            for bits in [4, 5, 6, 8] {
                let cols = (bits * group_size / 32) as usize * 3;
                assert_eq!(
                    infer_bits_group_from_ratio("w", cols, 3, config)?,
                    (bits, group_size)
                );
            }
        }
        assert!(infer_bits_group_from_ratio("w", 14, 2, None).is_err());
        assert!(infer_bits_group_from_ratio("w", 11, 2, None).is_err());
        Ok(())
    }

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    #[test]
    fn load_mixed_mlx_embedding_and_fused_projections() -> Result<()> {
        use std::io::Write;

        use tensa_core::{CommandList, Placement};

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, bits) in [("a", 4), ("b", 5), ("c", 6), ("d", 8)] {
            let start = data.len();
            data.extend(std::iter::repeat_n(255_u8, bits * 4));
            header.insert(
                format!("{name}.weight"),
                serde_json::json!({
                    "dtype":"U32", "shape":[1, bits], "data_offsets":[start, data.len()]
                }),
            );
            for (key, value) in [("scales", 0.5_f32), ("biases", -1.0)] {
                let start = data.len();
                data.extend(bf16::from_f32(value).to_le_bytes());
                header.insert(
                    format!("{name}.{key}"),
                    serde_json::json!({
                        "dtype":"BF16", "shape":[1, 1], "data_offsets":[start, data.len()]
                    }),
                );
            }
        }
        let header = serde_json::to_vec(&header)?;
        let mut tmp = tempfile::NamedTempFile::new()?;
        tmp.write_all(&(header.len() as u64).to_le_bytes())?;
        tmp.write_all(&header)?;
        tmp.write_all(&data)?;
        let repo = SafetensorsRepo::open_file(tmp.path())?;
        #[cfg(feature = "cuda")]
        let dev = tensa_cuda::CudaContext::with_ordinal(0)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let dev = tensa_metal::MetalContext::new()?;
        let read_bytes = |buf: &_| -> Result<Vec<u8>> {
            let mut out = vec![0_u8; DeviceBuffer::len_bytes(buf)];
            dev.read_device_bytes_at(buf, 0, &mut out)?;
            Ok(out)
        };
        let cfg = Some(QuantizationConfig {
            bits: 4,
            group_size: 32,
        });
        let mode = BaseQuantMode::Bf16;
        let LinearWeight::Quant(embed) = load_embed_weight(&dev, &repo, "c.weight", cfg, mode)?
        else {
            return Err(Gemma4Error::Config("expected quantized embedding".into()));
        };
        assert_eq!(embed.bits, 6);
        assert_eq!(read_bytes(&embed.w_q)?, &[255; 24]);
        let vision = crate::vision::load_vision_projection(&dev, &repo, "b.weight", 1, 32)?;
        assert!(matches!(vision, LinearWeight::Quant(q) if q.bits == 5 && q.w_q.len_bytes() == 20));
        for (name, bits) in [("b.weight", 5), ("c.weight", 6)] {
            let LinearWeight::Quant(q) =
                load_concat_linear_weight(&dev, &repo, &[name, name], cfg, mode)?
            else {
                return Err(Gemma4Error::Config("expected fused projection".into()));
            };
            assert_eq!(
                (q.out_dim, q.in_dim, q.bits, q.group_size),
                (2, 32, bits, 32)
            );
            assert_eq!(read_bytes(&q.w_q)?, vec![255; bits as usize * 8]);
            assert_eq!(
                read_bytes(&q.scales)?,
                bf16::from_f32(0.5).to_le_bytes().repeat(2)
            );
            assert_eq!(
                read_bytes(&q.biases)?,
                bf16::from_f32(-1.0).to_le_bytes().repeat(2)
            );
        }
        let names = ["a.weight", "b.weight", "c.weight", "d.weight"];
        let mixed = load_concat_linear_weight(&dev, &repo, &names, cfg, mode)?;
        let LinearWeight::Mixed(parts) = &mixed else {
            return Err(Gemma4Error::Config("expected mixed projection".into()));
        };
        assert_eq!(
            parts.iter().map(|q| q.bits).collect::<Vec<_>>(),
            [4, 5, 6, 8]
        );
        assert_eq!(mixed.memory_bytes(), (4 + 5 + 6 + 8) * 4 + 4 * 4);
        let kernels = crate::kernels::Gemma4Kernels::load(&dev)?;
        let expected: Vec<_> = [15., 31., 63., 255.]
            .into_iter()
            .flat_map(|q| bf16::from_f32((q * 0.5 - 1.0) * 32.0).to_le_bytes())
            .collect();
        for m in [1_u32, 2, 35] {
            let x = dev.device_buffer_from_slice(&vec![bf16::ONE.to_bits(); m as usize * 32])?;
            let y = dev.alloc_buffer(m as usize * 8, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            kernels.linear_weight_fwd(&mut batch, x.view(), &mixed, y.view(), m, 4, 32)?;
            batch.commit_and_wait()?;
            assert_eq!(y.as_bytes()?, expected.repeat(m as usize));
        }
        Ok(())
    }
}
