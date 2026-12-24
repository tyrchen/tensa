//! Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) GPU-resident weights and unified BF16 / MLX
//! affine `Q8`/`Q4` checkpoint loader (`clade:DES-479`, `clade:RFC-135`).

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, DeviceBuffer, QuantWeight, SafetensorsRepo};

use crate::{
    config::{Gemma4ModelConfig, LayerAttentionType, QuantizationConfig},
    error::{Gemma4Error, Result},
};

/// Storage precision requested when loading a BF16 Gemma 4 checkpoint (`clade:RES-233`,
/// `clade:DES-479`).
///
/// Pre-quantized MLX affine `Q4`/`Q8` checkpoints are always loaded directly in their native
/// packed representation regardless of this setting.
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

/// A 2D projection or embedding matrix resident in GPU memory as either dense BF16 or MLX affine
/// `Q4`/`Q8`.
#[derive(Debug)]
pub enum LinearWeight<B: Backend> {
    /// Row-major BF16 matrix `[out_dim, in_dim]`.
    Bf16(B::Buffer),
    /// MLX affine quantized matrix (`bits` in `{4, 8}`, `group_size` in `{32, 64, 128}`).
    Quant(QuantWeight<B>),
}

impl<B: Backend> LinearWeight<B> {
    /// Device memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16(b) => b.len_bytes(),
            Self::Quant(q) => q.memory_bytes(),
        }
    }

    /// Appends all underlying device buffers for residency pinning.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::Bf16(b) => out.push(b),
            Self::Quant(q) => {
                out.push(&q.w_q);
                out.push(&q.scales);
                out.push(&q.biases);
            }
        }
    }

    /// Returns the dense BF16 buffer if this weight is stored in BF16.
    #[must_use]
    pub const fn as_bf16(&self) -> Option<&B::Buffer> {
        match self {
            Self::Bf16(b) => Some(b),
            Self::Quant(_) => None,
        }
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
    /// `model`) and loads pre-quantized MLX affine `Q4`/`Q8` tensors directly when present, or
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
                Some(key) => Some(load_linear_weight(dev, repo, key, ckpt_q, quant_mode)?),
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

fn infer_mlx_quant_spec(
    repo: &SafetensorsRepo,
    name: &str,
    ckpt_q: Option<QuantizationConfig>,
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
    if !repo.contains(&b_name) {
        return Err(Gemma4Error::Weight {
            name: b_name,
            reason: "missing `.biases` tensor for MLX quantized weight".to_owned(),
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
    if num_groups == 0 {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "zero quantization groups".to_owned(),
        });
    }
    // Derive `(bits, group_size)` from `config.quantization` or infer from packed ratio.
    let (bits, group_size) = if let Some(q) = ckpt_q {
        let in_dim_from_groups = num_groups.saturating_mul(q.group_size as usize);
        if packed_u32_cols.saturating_mul(32) == in_dim_from_groups.saturating_mul(q.bits as usize)
        {
            (q.bits, q.group_size)
        } else {
            infer_bits_group_from_ratio(name, packed_u32_cols, num_groups)?
        }
    } else {
        infer_bits_group_from_ratio(name, packed_u32_cols, num_groups)?
    };
    let in_dim = num_groups.saturating_mul(group_size as usize);
    Ok(Some((out_dim, in_dim, bits, group_size)))
}

fn infer_bits_group_from_ratio(
    name: &str,
    packed_u32_cols: usize,
    num_groups: usize,
) -> Result<(u32, u32)> {
    // Check common MLX affine combinations (`bits` in {4, 8}, `group_size` in {64, 32, 128}).
    for group_size in [64_u32, 32_u32, 128_u32] {
        for bits in [4_u32, 8_u32] {
            let in_dim = num_groups.saturating_mul(group_size as usize);
            if packed_u32_cols.saturating_mul(32) == in_dim.saturating_mul(bits as usize) {
                return Ok((bits, group_size));
            }
        }
    }
    Err(Gemma4Error::Weight {
        name: name.to_owned(),
        reason: format!(
            "cannot infer Q4/Q8 quantization spec from packed_u32_cols={packed_u32_cols}, \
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

/// Loads an embedding table: preserves pre-quantized MLX Q4/Q8 directly, otherwise stays BF16
/// (preserving full embedding fidelity unless the checkpoint itself is pre-quantized).
fn load_embed_weight<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    ckpt_q: Option<QuantizationConfig>,
    _quant_mode: BaseQuantMode,
) -> Result<LinearWeight<B>> {
    if let Some((out_dim, in_dim, bits, group_size)) = infer_mlx_quant_spec(repo, name, ckpt_q)? {
        return load_mlx_quant_single(dev, repo, name, out_dim, in_dim, bits, group_size);
    }
    Ok(LinearWeight::Bf16(load_bf16_buf(dev, repo, name)?))
}

fn load_mlx_quant_single<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
) -> Result<LinearWeight<B>> {
    let (s_name, b_name) = scales_and_biases_names(name).ok_or_else(|| Gemma4Error::Weight {
        name: name.to_owned(),
        reason: "missing `.weight` suffix".to_owned(),
    })?;
    let (_, w_q) = repo.load_buffer(dev, name)?;
    let scales = load_bf16_buf(dev, repo, &s_name)?;
    let biases = load_bf16_buf(dev, repo, &b_name)?;
    Ok(LinearWeight::Quant(QuantWeight {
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
    }))
}

fn load_linear_weight<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    ckpt_q: Option<QuantizationConfig>,
    quant_mode: BaseQuantMode,
) -> Result<LinearWeight<B>> {
    if let Some((out_dim, in_dim, bits, group_size)) = infer_mlx_quant_spec(repo, name, ckpt_q)? {
        return load_mlx_quant_single(dev, repo, name, out_dim, in_dim, bits, group_size);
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
                Ok(LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                    dev, &bytes, out_dim, in_dim, bits, group_size,
                )?))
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
    if let Some((_, in_dim0, bits0, gs0)) = infer_mlx_quant_spec(repo, first, ckpt_q)? {
        let mut total_out = 0_usize;
        let mut w_all = Vec::new();
        let mut s_all = Vec::new();
        let mut b_all = Vec::new();
        for &name in names {
            let Some((o, i, bits, gs)) = infer_mlx_quant_spec(repo, name, ckpt_q)? else {
                return Err(Gemma4Error::Weight {
                    name: name.to_owned(),
                    reason: "mixed quantized and dense tensors in fused concat".to_owned(),
                });
            };
            if i != in_dim0 || bits != bits0 || gs != gs0 {
                return Err(Gemma4Error::Weight {
                    name: name.to_owned(),
                    reason: format!(
                        "mismatched quantized concat spec ({i},{bits},{gs}) vs \
                         ({in_dim0},{bits0},{gs0})"
                    ),
                });
            }
            let (s_name, b_name) =
                scales_and_biases_names(name).ok_or_else(|| Gemma4Error::Weight {
                    name: name.to_owned(),
                    reason: "missing `.weight` suffix".to_owned(),
                })?;
            let (_, w_raw) = repo.read_vec(name)?;
            let (s_meta, s_raw) = repo.read_vec(&s_name)?;
            let (b_meta, b_raw) = repo.read_vec(&b_name)?;
            total_out += o;
            w_all.extend_from_slice(&w_raw);
            s_all.extend_from_slice(&convert_raw_to_bf16_bytes(&s_name, s_meta.dtype, s_raw)?);
            b_all.extend_from_slice(&convert_raw_to_bf16_bytes(&b_name, b_meta.dtype, b_raw)?);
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
                Ok(LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                    dev, &combined, total_out, in_dim, bits, group_size,
                )?))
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
