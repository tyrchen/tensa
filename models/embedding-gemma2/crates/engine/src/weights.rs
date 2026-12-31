//! GPU-resident BF16 weight loader for `google/embeddinggemma-2` (`clade:DES-512`).
//!
//! Loads the 24-layer bidirectional text backbone (with load-time fused `qkv_proj` and
//! `gate_up_proj`), projection-only PLE weights, final RMSNorm, `embedding_projection`
//! (`512 -> 768`), and optional Gemma 4 Vision Tower (`vision_tower` + `embed_vision`).

use tensa_core::{Backend, DeviceBuffer};
use tensa_gemma4_backbone::{
    Gemma4Backend, Gemma4Error, LayerAttentionType, VisionTower, load_bf16_vec,
};
use tensa_model_kit::{ModelKitError, ModelWeightLoader};

use crate::{
    config::EmbeddingGemma2Config,
    error::{EmbeddingGemma2Error, Result},
};

/// One GPU-resident `EmbeddingGemma2EncoderLayer` (`clade:DES-512`).
#[derive(Debug)]
pub struct EncoderLayerWeights<B: Backend> {
    /// Attention pattern (`SlidingAttention` or `FullAttention`).
    pub layer_type: LayerAttentionType,
    /// Per-head dimension (`256` sliding, `512` full).
    pub head_dim: usize,
    /// KV head count (`2` sliding, `1` full).
    pub kv_heads: usize,
    /// Pre-attention RMSNorm weight `[hidden_size]`.
    pub input_layernorm: B::Buffer,
    /// Load-time fused `[q_proj; k_proj; v_proj]` (`[(n_heads + 2 * kv_heads) * head_dim, D]`).
    pub qkv_proj: B::Buffer,
    /// Output projection `[D, n_heads * head_dim]`.
    pub o_proj: B::Buffer,
    /// Per-head query RMSNorm weight `[head_dim]`.
    pub q_norm: B::Buffer,
    /// Per-head key RMSNorm weight `[head_dim]`.
    pub k_norm: B::Buffer,
    /// Post-attention RMSNorm weight `[D]`.
    pub post_attention_layernorm: B::Buffer,
    /// Pre-MLP RMSNorm weight `[D]`.
    pub pre_feedforward_layernorm: B::Buffer,
    /// Load-time fused `[gate_proj; up_proj]` (`[2 * intermediate_size, D]`).
    pub gate_up_proj: B::Buffer,
    /// MLP down projection `[D, intermediate_size]`.
    pub down_proj: B::Buffer,
    /// Post-MLP RMSNorm weight `[D]`.
    pub post_feedforward_layernorm: B::Buffer,
    /// Per-layer embedding gate projection `[ple_dim, D]`.
    pub ple_input_gate: B::Buffer,
    /// Per-layer embedding output projection `[D, ple_dim]`.
    pub ple_projection: B::Buffer,
    /// Post-PLE RMSNorm weight `[D]`.
    pub post_ple_norm: B::Buffer,
    /// Residual layer output scalar (`layer_scalar`).
    pub layer_scalar: f32,
}

impl<B: Backend> EncoderLayerWeights<B> {
    /// Total device memory bytes held by this encoder layer.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.input_layernorm.len_bytes()
            + self.qkv_proj.len_bytes()
            + self.o_proj.len_bytes()
            + self.q_norm.len_bytes()
            + self.k_norm.len_bytes()
            + self.post_attention_layernorm.len_bytes()
            + self.pre_feedforward_layernorm.len_bytes()
            + self.gate_up_proj.len_bytes()
            + self.down_proj.len_bytes()
            + self.post_feedforward_layernorm.len_bytes()
            + self.ple_input_gate.len_bytes()
            + self.ple_projection.len_bytes()
            + self.post_ple_norm.len_bytes()
    }

    /// Appends all GPU buffers in this layer for residency pinning.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.extend([
            &self.input_layernorm,
            &self.qkv_proj,
            &self.o_proj,
            &self.q_norm,
            &self.k_norm,
            &self.post_attention_layernorm,
            &self.pre_feedforward_layernorm,
            &self.gate_up_proj,
            &self.down_proj,
            &self.post_feedforward_layernorm,
            &self.ple_input_gate,
            &self.ple_projection,
            &self.post_ple_norm,
        ]);
    }
}

/// All GPU-resident weights for `google/embeddinggemma-2`.
#[derive(Debug)]
pub struct EmbeddingGemma2Weights<B: Backend> {
    /// Scaled token embedding table `[vocab_size, hidden_size]` BF16.
    pub embed_tokens: B::Buffer,
    /// Projection-only PLE matrix `[num_layers * ple_dim, hidden_size]` BF16.
    pub ple_model_projection: B::Buffer,
    /// Projection-only PLE RMSNorm weight `[ple_dim]` BF16.
    pub ple_projection_norm: B::Buffer,
    /// All bidirectional encoder layers.
    pub layers: Vec<EncoderLayerWeights<B>>,
    /// Final RMSNorm weight `[hidden_size]` BF16.
    pub final_norm: B::Buffer,
    /// Output embedding linear projection `[embedding_dim, hidden_size]` BF16.
    pub embedding_projection: B::Buffer,
    /// Optional Gemma 4 Vision Tower (`vision_tower` + `embed_vision`).
    pub vision: Option<VisionTower<B>>,
    _residency: Option<B::Residency>,
    memory_bytes: usize,
}

fn map_kit_err(err: ModelKitError) -> EmbeddingGemma2Error {
    match err {
        ModelKitError::Backend(be) => EmbeddingGemma2Error::Backend(be),
        other => EmbeddingGemma2Error::Backbone(Gemma4Error::from(other)),
    }
}

impl<B: Gemma4Backend> EmbeddingGemma2Weights<B> {
    /// Loads `google/embeddinggemma-2` weights through [`ModelWeightLoader<B>`] with exact tensor
    /// shape and byte-size validation.
    ///
    /// # Errors
    ///
    /// Returns [`EmbeddingGemma2Error`] on missing/mismatched tensors or GPU upload failures.
    pub fn load(
        loader: &ModelWeightLoader<B>,
        cfg: &EmbeddingGemma2Config,
        load_vision: bool,
    ) -> Result<Self> {
        let dev = loader.dev().as_ref();
        let repo = loader.repo();
        let tc = &cfg.text_config;
        let d = tc.hidden_size;
        let inter = tc.intermediate_size;
        let ple_dim = tc.hidden_size_per_layer_input.max(1);
        let pfx = if repo.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "language_model"
        };

        let load_bf16 = |name: &str, shape: &[usize]| -> Result<B::Buffer> {
            loader.load_bf16(name, shape).map_err(map_kit_err)
        };
        let load_norm = |name: &str, dim: usize| -> Result<B::Buffer> {
            loader.load_norm_bf16(name, dim, false).map_err(map_kit_err)
        };

        let embed_tokens = load_bf16(&format!("{pfx}.embed_tokens.weight"), &[tc.vocab_size, d])?;
        let ple_model_projection = load_bf16(
            &format!("{pfx}.ple.per_layer_model_projection.weight"),
            &[tc.num_hidden_layers * ple_dim, d],
        )?;
        let ple_projection_norm = load_norm(
            &format!("{pfx}.ple.per_layer_projection_norm.weight"),
            ple_dim,
        )?;
        let final_norm = load_norm(&format!("{pfx}.norm.weight"), d)?;
        let embedding_projection = load_bf16(
            &format!("{pfx}.embedding_projection.weight"),
            &[tc.embedding_dim, d],
        )?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let lp = format!("{pfx}.layers.{l}");
            let hd = tc.layer_head_dim(l);
            let kvh = tc.layer_kv_heads(l);
            let q_dim = tc.num_attention_heads * hd;
            let kv_dim = kvh * hd;
            let qkv_proj = load_concat_bf16(
                loader,
                &[
                    (&format!("{lp}.self_attn.q_proj.weight"), [q_dim, d]),
                    (&format!("{lp}.self_attn.k_proj.weight"), [kv_dim, d]),
                    (&format!("{lp}.self_attn.v_proj.weight"), [kv_dim, d]),
                ],
            )?;
            let gate_up_proj = load_concat_bf16(
                loader,
                &[
                    (&format!("{lp}.mlp.gate_proj.weight"), [inter, d]),
                    (&format!("{lp}.mlp.up_proj.weight"), [inter, d]),
                ],
            )?;

            let scalar_name = format!("{lp}.layer_scalar");
            let layer_scalar = if loader.contains(&scalar_name) {
                repo.load_f32_scalar(&scalar_name)?
            } else {
                1.0_f32
            };

            layers.push(EncoderLayerWeights {
                layer_type: tc.layer_type(l),
                head_dim: hd,
                kv_heads: kvh,
                input_layernorm: load_norm(&format!("{lp}.input_layernorm.weight"), d)?,
                qkv_proj,
                o_proj: load_bf16(&format!("{lp}.self_attn.o_proj.weight"), &[d, q_dim])?,
                q_norm: load_norm(&format!("{lp}.self_attn.q_norm.weight"), hd)?,
                k_norm: load_norm(&format!("{lp}.self_attn.k_norm.weight"), hd)?,
                post_attention_layernorm: load_norm(
                    &format!("{lp}.post_attention_layernorm.weight"),
                    d,
                )?,
                pre_feedforward_layernorm: load_norm(
                    &format!("{lp}.pre_feedforward_layernorm.weight"),
                    d,
                )?,
                gate_up_proj,
                down_proj: load_bf16(&format!("{lp}.mlp.down_proj.weight"), &[d, inter])?,
                post_feedforward_layernorm: load_norm(
                    &format!("{lp}.post_feedforward_layernorm.weight"),
                    d,
                )?,
                ple_input_gate: load_bf16(
                    &format!("{lp}.ple_block.per_layer_input_gate.weight"),
                    &[ple_dim, d],
                )?,
                ple_projection: load_bf16(
                    &format!("{lp}.ple_block.per_layer_projection.weight"),
                    &[d, ple_dim],
                )?,
                post_ple_norm: load_norm(
                    &format!("{lp}.ple_block.post_per_layer_input_norm.weight"),
                    d,
                )?,
                layer_scalar,
            });
        }

        let vision = if load_vision
            && let Some(ref vcfg) = cfg.vision_config
            && (loader.contains("vision_tower.patch_embedder.input_proj.weight")
                || loader.contains("model.vision_tower.patch_embedder.input_proj.weight"))
        {
            Some(VisionTower::load(dev, repo, vcfg, d)?)
        } else {
            None
        };

        let mut memory_bytes = embed_tokens.len_bytes()
            + ple_model_projection.len_bytes()
            + ple_projection_norm.len_bytes()
            + final_norm.len_bytes()
            + embedding_projection.len_bytes()
            + layers
                .iter()
                .map(EncoderLayerWeights::memory_bytes)
                .sum::<usize>();
        if let Some(ref v) = vision {
            let mut vbufs = Vec::new();
            v.collect_weight_buffers(&mut vbufs);
            memory_bytes += vbufs.iter().map(|b| b.len_bytes()).sum::<usize>();
        }

        let mut weights = Self {
            embed_tokens,
            ple_model_projection,
            ple_projection_norm,
            layers,
            final_norm,
            embedding_projection,
            vision,
            _residency: None,
            memory_bytes,
        };

        let mut bufs = Vec::new();
        weights.collect_buffers(&mut bufs);
        match dev.wire_buffers(&bufs) {
            Ok(res) => weights._residency = Some(res),
            Err(err) => {
                tracing::debug!(error = %err, "non-fatal residency wire warning for embedding-gemma2");
            }
        }
        Ok(weights)
    }

    /// Appends every resident GPU weight buffer for residency management.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.extend([
            &self.embed_tokens,
            &self.ple_model_projection,
            &self.ple_projection_norm,
            &self.final_norm,
            &self.embedding_projection,
        ]);
        for layer in &self.layers {
            layer.collect_buffers(out);
        }
        if let Some(ref v) = self.vision {
            v.collect_weight_buffers(out);
        }
    }
}

impl<B: Backend> EmbeddingGemma2Weights<B> {
    /// Total GPU weight footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }
}

fn load_concat_bf16<B: Backend>(
    loader: &ModelWeightLoader<B>,
    specs: &[(&str, [usize; 2])],
) -> Result<B::Buffer> {
    let mut parts = Vec::with_capacity(specs.len());
    let mut total_elems = 0_usize;
    for &(name, expected_shape) in specs {
        loader
            .validate_tensor(name, &expected_shape)
            .map_err(map_kit_err)?;
        let v = load_bf16_vec(loader.repo(), name)?;
        total_elems = total_elems.checked_add(v.len()).ok_or_else(|| {
            EmbeddingGemma2Error::InvalidConfig(format!("tensor overflow: {name}"))
        })?;
        parts.push(v);
    }
    let mut bytes = Vec::with_capacity(total_elems * 2);
    for v in parts {
        for elem in v {
            bytes.extend_from_slice(&elem.to_le_bytes());
        }
    }
    Ok(loader.dev().device_buffer_from_slice(&bytes)?)
}
