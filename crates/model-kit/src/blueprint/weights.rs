//! Standardized Hugging Face SafeTensors & GGUF weight loader for [`super::BlueprintDecoderModel`]
//! using [`ModelWeightLoader<B>`] and [`SharedLinearWeight<B>`].
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, DeviceBuffer};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight};

use super::spec::{ChannelMixerSpec, DecoderBlueprint, LayerBlueprint, MoeRouterSpec};
use crate::{
    error::{ModelKitError, Result},
    transformer::NormPlacement,
    weight_loader::ModelWeightLoader,
};

/// Linear projection weight paired with an optional BF16 bias vector.
pub(crate) struct ProjWeight<B: Backend> {
    pub(crate) weight: SharedLinearWeight<B>,
    pub(crate) bias: Option<B::Buffer>,
}

impl<B: Backend> fmt::Debug for ProjWeight<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProjWeight")
            .field("weight", &self.weight)
            .field("has_bias", &self.bias.is_some())
            .finish()
    }
}

impl<B: Backend> ProjWeight<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.weight.memory_bytes() + self.bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

/// Attention projections and optional per-head QK RMSNorm weights for one decoder layer.
#[derive(Debug)]
pub(crate) struct AttnLayerWeights<B: Backend> {
    pub(crate) q_proj: ProjWeight<B>,
    pub(crate) k_proj: ProjWeight<B>,
    pub(crate) v_proj: ProjWeight<B>,
    pub(crate) o_proj: ProjWeight<B>,
    pub(crate) q_norm: Option<B::Buffer>,
    pub(crate) k_norm: Option<B::Buffer>,
}

impl<B: Backend> AttnLayerWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.q_proj.memory_bytes()
            + self.k_proj.memory_bytes()
            + self.v_proj.memory_bytes()
            + self.o_proj.memory_bytes()
            + self.q_norm.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.k_norm.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

/// Dense gated FFN weights (`gate_proj`, `up_proj`, `down_proj`).
#[derive(Debug)]
pub(crate) struct DenseFfnWeights<B: Backend> {
    pub(crate) gate_proj: ProjWeight<B>,
    pub(crate) up_proj: ProjWeight<B>,
    pub(crate) down_proj: ProjWeight<B>,
}

impl<B: Backend> DenseFfnWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.gate_proj.memory_bytes() + self.up_proj.memory_bytes() + self.down_proj.memory_bytes()
    }
}

/// Sparse Top-K SwiGLU MoE expert banks + router gate + optional shared expert.
#[derive(Debug)]
pub(crate) struct SparseMoeWeights<B: Backend> {
    /// Router gate projection `[num_experts, hidden_size]` BF16.
    pub(crate) router_gate: B::Buffer,
    /// Optional FP32 correction bias `[num_experts]` for Sigmoid routers.
    pub(crate) router_bias: Option<B::Buffer>,
    /// Stacked BF16 expert `gate_proj` weights `[E, I_e, D]`.
    pub(crate) w_gate_bank: B::Buffer,
    /// Stacked BF16 expert `up_proj` weights `[E, I_e, D]`.
    pub(crate) w_up_bank: B::Buffer,
    /// Stacked BF16 expert `down_proj` weights `[E, D, I_e]`.
    pub(crate) w_down_bank: B::Buffer,
    /// Optional always-active shared expert FFN.
    pub(crate) shared_expert: Option<DenseFfnWeights<B>>,
}

impl<B: Backend> SparseMoeWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.router_gate.len_bytes()
            + self.router_bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.w_gate_bank.len_bytes()
            + self.w_up_bank.len_bytes()
            + self.w_down_bank.len_bytes()
            + self
                .shared_expert
                .as_ref()
                .map_or(0, DenseFfnWeights::memory_bytes)
    }
}

/// Static-dispatch channel-mixer weight storage.
#[derive(Debug)]
pub(crate) enum ChannelWeights<B: Backend> {
    Dense(DenseFfnWeights<B>),
    SparseMoe(SparseMoeWeights<B>),
}

impl<B: Backend> ChannelWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Dense(d) => d.memory_bytes(),
            Self::SparseMoe(m) => m.memory_bytes(),
        }
    }
}

/// Device-resident weights for one declarative decoder transformer layer.
#[derive(Debug)]
pub(crate) struct BlueprintLayerWeights<B: Backend> {
    pub(crate) input_norm: B::Buffer,
    pub(crate) post_attn_norm: Option<B::Buffer>,
    pub(crate) pre_ffn_norm: B::Buffer,
    pub(crate) post_ffn_norm: Option<B::Buffer>,
    pub(crate) attn: AttnLayerWeights<B>,
    pub(crate) channel: ChannelWeights<B>,
}

impl<B: Backend> BlueprintLayerWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.input_norm.len_bytes()
            + self
                .post_attn_norm
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes)
            + self.pre_ffn_norm.len_bytes()
            + self
                .post_ffn_norm
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes)
            + self.attn.memory_bytes()
            + self.channel.memory_bytes()
    }
}

/// Device-resident token embedding table (dense BF16 or MLX-affine quantized).
#[derive(Debug)]
pub(crate) enum BlueprintEmbedWeights<B: Backend> {
    /// Dense BF16 embedding matrix `[vocab_size, hidden_size]`.
    Bf16(B::Buffer),
    /// MLX-affine quantized embedding matrix `[vocab_size, hidden_size]` (`allow_marlin = false`).
    MlxQuant(SharedLinearWeight<B>),
}

impl<B: Backend> BlueprintEmbedWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16(b) => b.len_bytes(),
            Self::MlxQuant(w) => w.memory_bytes(),
        }
    }
}

/// Complete device-resident weights for [`super::BlueprintDecoderModel<B>`].
pub(crate) struct BlueprintWeights<B: Backend> {
    pub(crate) embed_tokens: BlueprintEmbedWeights<B>,
    pub(crate) layers: Vec<BlueprintLayerWeights<B>>,
    pub(crate) final_norm: B::Buffer,
    /// `None` when `lm_head` is weight-tied to `embed_tokens`.
    pub(crate) lm_head: Option<SharedLinearWeight<B>>,
    pub(crate) memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for BlueprintWeights<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintWeights")
            .field("layers", &self.layers.len())
            .field("tied_lm_head", &self.lm_head.is_none())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

fn load_norm_any<B: Backend>(
    loader: &ModelWeightLoader<B>,
    candidates: &[String],
    dim: usize,
    plus_one: bool,
) -> Result<B::Buffer> {
    let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
    let name = loader.resolve_candidate(&refs)?;
    loader.load_norm_bf16(name, dim, plus_one)
}

fn load_proj_any<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefixes: &[String],
    out_dim: usize,
    in_dim: usize,
    default_quant: LoadTimeQuantBits,
) -> Result<ProjWeight<B>> {
    for p in prefixes {
        let w_key = format!("{p}.weight");
        let qw_key = format!("{p}.qweight");
        if loader.contains(&w_key) || loader.contains(&qw_key) || loader.contains(p) {
            let weight =
                loader.load_unified_linear(p, out_dim, in_dim, Some(default_quant), None)?;
            let b_key = format!("{p}.bias");
            let bias = loader.load_optional_bias_bf16(&b_key, out_dim)?;
            return Ok(ProjWeight { weight, bias });
        }
    }
    let first = prefixes
        .first()
        .map_or_else(|| "<empty>".to_owned(), |s| format!("{s}.weight"));
    Err(ModelKitError::MissingTensor { name: first })
}

fn load_stacked_expert_bank<B: Backend>(
    loader: &ModelWeightLoader<B>,
    stacked_candidates: &[String],
    per_expert_templates: &[(&str, &str)],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<B::Buffer> {
    for cand in stacked_candidates {
        if loader.contains(cand) {
            return loader.load_bf16(cand, &[num_experts, out_dim, in_dim]);
        }
    }
    let elems_per_expert = out_dim.saturating_mul(in_dim);
    let mut packed = Vec::with_capacity(
        num_experts
            .saturating_mul(elems_per_expert)
            .saturating_mul(2),
    );
    for e in 0..num_experts {
        let mut loaded = None;
        for &(prefix, suffix) in per_expert_templates {
            let key = format!("{prefix}{e}{suffix}");
            if loader.contains(&key) {
                loaded = Some(loader.load_bf16_bytes(&key, elems_per_expert)?);
                break;
            }
        }
        let bytes = loaded.ok_or_else(|| {
            let fallback = per_expert_templates
                .first()
                .map_or_else(|| format!("expert.{e}"), |&(p, s)| format!("{p}{e}{s}"));
            ModelKitError::MissingTensor { name: fallback }
        })?;
        packed.extend_from_slice(&bytes);
    }
    Ok(loader.dev().device_buffer_from_slice(&packed)?)
}

impl<B: Backend> BlueprintWeights<B> {
    /// Loads all decoder weights from `loader` (SafeTensors or GGUF) matching `bp`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensors, shape mismatches, or upload failures.
    pub(crate) fn load(
        loader: &ModelWeightLoader<B>,
        bp: &DecoderBlueprint,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        let d = bp.hidden_size;
        let v = bp.vocab_size;

        let embed_prefix = if loader.contains("language_model.model.embed_tokens.weight") {
            "language_model.model."
        } else if loader.contains("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else if loader.contains("model.embed_tokens.weight") {
            "model."
        } else {
            ""
        };

        let embed_base = format!("{embed_prefix}embed_tokens");
        let embed_tokens = if loader.contains(&format!("{embed_base}.weight"))
            && loader.contains(&format!("{embed_base}.scales"))
            && loader.contains(&format!("{embed_base}.biases"))
        {
            BlueprintEmbedWeights::MlxQuant(loader.load_linear(
                &embed_base,
                v,
                d,
                None,
                Some(false),
            )?)
        } else {
            let embed_c0 = format!("{embed_base}.weight");
            let embed_name = loader.resolve_candidate(&[
                embed_c0.as_str(),
                "token_embd.weight",
                "transformer.embedding.word_embeddings.weight",
            ])?;
            BlueprintEmbedWeights::Bf16(loader.load_bf16(embed_name, &[v, d])?)
        };

        let final_norm = load_norm_any(
            loader,
            &[
                format!("{embed_prefix}norm.weight"),
                "output_norm.weight".to_owned(),
            ],
            d,
            bp.final_norm.is_plus_one(),
        )?;

        let lm_head_candidates = [
            format!("{embed_prefix}lm_head"),
            "language_model.lm_head".to_owned(),
            "model.language_model.lm_head".to_owned(),
            "lm_head".to_owned(),
            "output".to_owned(),
        ];
        let mut lm_head = None;
        for p in &lm_head_candidates {
            let wk = format!("{p}.weight");
            let qwk = format!("{p}.qweight");
            if loader.contains(&wk) || loader.contains(&qwk) || loader.contains(p) {
                lm_head =
                    Some(loader.load_unified_linear(p, v, d, Some(default_quant), Some(false))?);
                break;
            }
        }
        if lm_head.is_none() && !bp.tie_word_embeddings {
            return Err(ModelKitError::MissingTensor {
                name: "lm_head.weight".to_owned(),
            });
        }

        let mut layers = Vec::with_capacity(bp.layers.len());
        for layer_bp in &bp.layers {
            layers.push(load_layer_weights(
                loader,
                bp,
                layer_bp,
                embed_prefix,
                default_quant,
            )?);
        }

        let mut memory_bytes = embed_tokens.memory_bytes()
            + final_norm.len_bytes()
            + lm_head.as_ref().map_or(0, SharedLinearWeight::memory_bytes);
        for l in &layers {
            memory_bytes = memory_bytes.saturating_add(l.memory_bytes());
        }

        Ok(Self {
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            memory_bytes,
        })
    }
}

fn load_layer_weights<B: Backend>(
    loader: &ModelWeightLoader<B>,
    bp: &DecoderBlueprint,
    layer_bp: &LayerBlueprint,
    embed_prefix: &str,
    default_quant: LoadTimeQuantBits,
) -> Result<BlueprintLayerWeights<B>> {
    let i = layer_bp.layer_idx;
    let d = bp.hidden_size;
    let lp = format!("{embed_prefix}layers.{i}");
    let gp = format!("blk.{i}");
    let plus_one = layer_bp.norm.is_plus_one();

    let input_norm = load_norm_any(
        loader,
        &[
            format!("{lp}.input_layernorm.weight"),
            format!("{gp}.attn_norm.weight"),
        ],
        d,
        plus_one,
    )?;

    let (post_attn_norm, pre_ffn_norm, post_ffn_norm) = match layer_bp.norm_placement {
        NormPlacement::PreAndPostNorm => {
            let post_attn = load_norm_any(
                loader,
                &[
                    format!("{lp}.post_attention_layernorm.weight"),
                    format!("{gp}.post_attention_norm.weight"),
                ],
                d,
                plus_one,
            )?;
            let pre_ffn = load_norm_any(
                loader,
                &[
                    format!("{lp}.pre_feedforward_layernorm.weight"),
                    format!("{gp}.ffn_norm.weight"),
                ],
                d,
                plus_one,
            )?;
            let post_ffn = load_norm_any(
                loader,
                &[
                    format!("{lp}.post_feedforward_layernorm.weight"),
                    format!("{gp}.post_ffw_norm.weight"),
                ],
                d,
                plus_one,
            )?;
            (Some(post_attn), pre_ffn, Some(post_ffn))
        }
        NormPlacement::PreNorm | NormPlacement::PostNorm => {
            let pre_ffn = load_norm_any(
                loader,
                &[
                    format!("{lp}.post_attention_layernorm.weight"),
                    format!("{gp}.ffn_norm.weight"),
                ],
                d,
                plus_one,
            )?;
            (None, pre_ffn, None)
        }
    };

    let q_dim = layer_bp
        .token_mixer
        .num_heads()
        .saturating_mul(layer_bp.token_mixer.head_dim());
    let kv_dim = layer_bp
        .token_mixer
        .num_kv_heads()
        .saturating_mul(layer_bp.token_mixer.head_dim());
    let hd = layer_bp.token_mixer.head_dim();

    let q_proj = load_proj_any(
        loader,
        &[format!("{lp}.self_attn.q_proj"), format!("{gp}.attn_q")],
        q_dim,
        d,
        default_quant,
    )?;
    let k_proj = load_proj_any(
        loader,
        &[format!("{lp}.self_attn.k_proj"), format!("{gp}.attn_k")],
        kv_dim,
        d,
        default_quant,
    )?;
    let v_proj = load_proj_any(
        loader,
        &[format!("{lp}.self_attn.v_proj"), format!("{gp}.attn_v")],
        kv_dim,
        d,
        default_quant,
    )?;
    let o_proj = load_proj_any(
        loader,
        &[
            format!("{lp}.self_attn.o_proj"),
            format!("{gp}.attn_output"),
        ],
        d,
        q_dim,
        default_quant,
    )?;

    let (q_norm, k_norm) = if layer_bp.token_mixer.qk_norm() {
        let qn = load_norm_any(
            loader,
            &[
                format!("{lp}.self_attn.q_norm.weight"),
                format!("{gp}.attn_q_norm.weight"),
            ],
            hd,
            plus_one,
        )?;
        let kn = load_norm_any(
            loader,
            &[
                format!("{lp}.self_attn.k_norm.weight"),
                format!("{gp}.attn_k_norm.weight"),
            ],
            hd,
            plus_one,
        )?;
        (Some(qn), Some(kn))
    } else {
        (None, None)
    };

    let channel = match layer_bp.channel_mixer {
        ChannelMixerSpec::DenseSwiGlu { intermediate_size }
        | ChannelMixerSpec::DenseGeGlu { intermediate_size } => {
            let gate_proj = load_proj_any(
                loader,
                &[format!("{lp}.mlp.gate_proj"), format!("{gp}.ffn_gate")],
                intermediate_size,
                d,
                default_quant,
            )?;
            let up_proj = load_proj_any(
                loader,
                &[format!("{lp}.mlp.up_proj"), format!("{gp}.ffn_up")],
                intermediate_size,
                d,
                default_quant,
            )?;
            let down_proj = load_proj_any(
                loader,
                &[format!("{lp}.mlp.down_proj"), format!("{gp}.ffn_down")],
                d,
                intermediate_size,
                default_quant,
            )?;
            ChannelWeights::Dense(DenseFfnWeights {
                gate_proj,
                up_proj,
                down_proj,
            })
        }
        ChannelMixerSpec::SparseMoe {
            num_experts,
            expert_intermediate_size,
            shared_expert_intermediate_size,
            router,
            ..
        } => {
            let gate_c0 = format!("{lp}.mlp.gate.weight");
            let gate_c1 = format!("{lp}.block_sparse_moe.gate.weight");
            let gate_c2 = format!("{gp}.ffn_gate_inp.weight");
            let gate_key = loader.resolve_candidate(&[
                gate_c0.as_str(),
                gate_c1.as_str(),
                gate_c2.as_str(),
            ])?;
            let router_gate = loader.load_bf16(gate_key, &[num_experts, d])?;

            let router_bias = match router {
                MoeRouterSpec::Sigmoid { has_bias: true, .. } => {
                    let b_key = format!("{lp}.mlp.gate.e_score_correction_bias");
                    loader.load_optional_bias_f32(&b_key, num_experts)?
                }
                _ => None,
            };

            let moe_p1 = format!("{lp}.mlp.experts.");
            let moe_p2 = format!("{lp}.block_sparse_moe.experts.");
            let w_gate_bank = load_stacked_expert_bank(
                loader,
                &[
                    format!("{lp}.mlp.experts.gate_proj.weight"),
                    format!("{gp}.ffn_gate_exps.weight"),
                ],
                &[(&moe_p1, ".gate_proj.weight"), (&moe_p2, ".w1.weight")],
                num_experts,
                expert_intermediate_size,
                d,
            )?;
            let w_up_bank = load_stacked_expert_bank(
                loader,
                &[
                    format!("{lp}.mlp.experts.up_proj.weight"),
                    format!("{gp}.ffn_up_exps.weight"),
                ],
                &[(&moe_p1, ".up_proj.weight"), (&moe_p2, ".w3.weight")],
                num_experts,
                expert_intermediate_size,
                d,
            )?;
            let w_down_bank = load_stacked_expert_bank(
                loader,
                &[
                    format!("{lp}.mlp.experts.down_proj.weight"),
                    format!("{gp}.ffn_down_exps.weight"),
                ],
                &[(&moe_p1, ".down_proj.weight"), (&moe_p2, ".w2.weight")],
                num_experts,
                d,
                expert_intermediate_size,
            )?;

            let shared_expert = if let Some(sh_inter) = shared_expert_intermediate_size {
                let g = load_proj_any(
                    loader,
                    &[
                        format!("{lp}.mlp.shared_expert.gate_proj"),
                        format!("{gp}.ffn_gate_shexp"),
                    ],
                    sh_inter,
                    d,
                    default_quant,
                )?;
                let u = load_proj_any(
                    loader,
                    &[
                        format!("{lp}.mlp.shared_expert.up_proj"),
                        format!("{gp}.ffn_up_shexp"),
                    ],
                    sh_inter,
                    d,
                    default_quant,
                )?;
                let dn = load_proj_any(
                    loader,
                    &[
                        format!("{lp}.mlp.shared_expert.down_proj"),
                        format!("{gp}.ffn_down_shexp"),
                    ],
                    d,
                    sh_inter,
                    default_quant,
                )?;
                Some(DenseFfnWeights {
                    gate_proj: g,
                    up_proj: u,
                    down_proj: dn,
                })
            } else {
                None
            };

            ChannelWeights::SparseMoe(SparseMoeWeights {
                router_gate,
                router_bias,
                w_gate_bank,
                w_up_bank,
                w_down_bank,
                shared_expert,
            })
        }
    };

    Ok(BlueprintLayerWeights {
        input_norm,
        post_attn_norm,
        pre_ffn_norm,
        post_ffn_norm,
        attn: AttnLayerWeights {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        },
        channel,
    })
}
