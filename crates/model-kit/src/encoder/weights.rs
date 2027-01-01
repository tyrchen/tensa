//! Typed SafeTensors / GGUF weight loader for [`super::BidirectionalEncoder`], supporting
//! Hugging Face `xlm-roberta` (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`), `roberta`, `bert`, and
//! `modernbert` checkpoints via [`ModelWeightLoader<B>`].
#![forbid(unsafe_code)]

use std::fmt;

use half::bf16;
use tensa_core::{Backend, DeviceBuffer};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight};

use super::config::{EncoderArchitecture, EncoderConfig, EncoderMlpSpec};
use crate::{
    error::{ModelKitError, Result},
    weight_loader::ModelWeightLoader,
};

/// Pre-encoded normalization parameters for zero-overhead GPU dispatch via `adaln_modulate_bf16`
/// (LayerNorm or biased RMSNorm) and `rmsnorm_bf16` (bias-free RMSNorm).
pub(crate) struct EncoderNormWeights<B: Backend> {
    /// Raw BF16 `weight[H]` (used by bias-free RMSNorm and CPU path).
    pub(crate) weight: B::Buffer,
    /// Precomputed BF16 `(weight - 1.0)[H]` for `adaln_modulate_bf16`.
    pub(crate) scale_minus_one: B::Buffer,
    /// BF16 `bias[H]` (all zeros when checkpoint omits norm bias).
    pub(crate) bias: B::Buffer,
    /// Whether the checkpoint supplied a non-zero bias vector.
    pub(crate) has_bias: bool,
    /// Device bytes held by these norm buffers.
    pub(crate) memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for EncoderNormWeights<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderNormWeights")
            .field("has_bias", &self.has_bias)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

/// Linear projection weight paired with an optional BF16 bias vector.
pub(crate) struct LinearWithBias<B: Backend> {
    pub(crate) weight: SharedLinearWeight<B>,
    pub(crate) bias: Option<B::Buffer>,
}

impl<B: Backend> fmt::Debug for LinearWithBias<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LinearWithBias")
            .field("weight", &self.weight)
            .field("has_bias", &self.bias.is_some())
            .finish()
    }
}

impl<B: Backend> LinearWithBias<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.weight.memory_bytes() + self.bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

/// Feed-forward MLP weight variants matched via static enum dispatch.
#[derive(Debug)]
pub(crate) enum EncoderMlpWeights<B: Backend> {
    /// Two-projection un-gated GELU MLP (`intermediate` -> GELU -> `output`).
    Gelu {
        up_proj: LinearWithBias<B>,
        down_proj: LinearWithBias<B>,
    },
    /// Gated GeGLU / SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`).
    Gated {
        gate_proj: LinearWithBias<B>,
        up_proj: LinearWithBias<B>,
        down_proj: LinearWithBias<B>,
    },
}

impl<B: Backend> EncoderMlpWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Gelu { up_proj, down_proj } => up_proj.memory_bytes() + down_proj.memory_bytes(),
            Self::Gated {
                gate_proj,
                up_proj,
                down_proj,
            } => gate_proj.memory_bytes() + up_proj.memory_bytes() + down_proj.memory_bytes(),
        }
    }
}

/// Device-resident weights for a single bidirectional encoder transformer block.
#[derive(Debug)]
pub(crate) struct EncoderLayerWeights<B: Backend> {
    /// Attention normalization (Post-Norm: `attention.output.LayerNorm`; Pre-Norm: `attn_norm`,
    /// optional on layer 0 of ModernBERT).
    pub(crate) attn_norm: Option<EncoderNormWeights<B>>,
    pub(crate) q_proj: LinearWithBias<B>,
    pub(crate) k_proj: LinearWithBias<B>,
    pub(crate) v_proj: LinearWithBias<B>,
    pub(crate) o_proj: LinearWithBias<B>,
    /// MLP normalization (Post-Norm: `output.LayerNorm`; Pre-Norm: `mlp_norm`).
    pub(crate) mlp_norm: EncoderNormWeights<B>,
    pub(crate) mlp: EncoderMlpWeights<B>,
}

impl<B: Backend> EncoderLayerWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.attn_norm.as_ref().map_or(0, |n| n.memory_bytes)
            + self.q_proj.memory_bytes()
            + self.k_proj.memory_bytes()
            + self.v_proj.memory_bytes()
            + self.o_proj.memory_bytes()
            + self.mlp_norm.memory_bytes
            + self.mlp.memory_bytes()
    }
}

/// Activation applied inside an optional cross-encoder classification projection head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeadActivation {
    Tanh,
    Gelu,
}

/// Host FP32 classification head weights for cross-encoder rerankers (evaluated once per sequence
/// on the pooled `[H]` vector, so FP32 evaluation takes microseconds with exact precision).
#[derive(Debug)]
pub(crate) struct CrossEncoderHeadWeights {
    /// Optional intermediate dense layer `[H, H]`.
    pub(crate) dense_weight: Option<Vec<f32>>,
    pub(crate) dense_bias: Option<Vec<f32>>,
    pub(crate) dense_act: HeadActivation,
    /// Optional post-dense norm (ModernBERT `head.norm`).
    pub(crate) head_norm_weight: Option<Vec<f32>>,
    pub(crate) head_norm_bias: Option<Vec<f32>>,
    pub(crate) head_norm_eps: f32,
    pub(crate) head_norm_is_rms: bool,
    /// Output projection `[num_labels, H]`.
    pub(crate) out_weight: Vec<f32>,
    pub(crate) out_bias: Vec<f32>,
    pub(crate) num_labels: usize,
    pub(crate) hidden_size: usize,
}

impl CrossEncoderHeadWeights {
    pub(crate) fn memory_bytes(&self) -> usize {
        let dense = self.dense_weight.as_ref().map_or(0, Vec::len)
            + self.dense_bias.as_ref().map_or(0, Vec::len)
            + self.head_norm_weight.as_ref().map_or(0, Vec::len)
            + self.head_norm_bias.as_ref().map_or(0, Vec::len);
        (dense + self.out_weight.len() + self.out_bias.len()) * 4
    }
}

/// Complete device-resident weights for [`super::BidirectionalEncoder<B>`].
pub(crate) struct EncoderWeights<B: Backend> {
    pub(crate) word_embeddings: B::Buffer,
    pub(crate) position_embeddings: Option<B::Buffer>,
    /// Row 0 of `token_type_embeddings` (`[H]` BF16) when present.
    pub(crate) token_type_zero: Option<B::Buffer>,
    pub(crate) embed_norm: Option<EncoderNormWeights<B>>,
    pub(crate) layers: Vec<EncoderLayerWeights<B>>,
    pub(crate) final_norm: Option<EncoderNormWeights<B>>,
    pub(crate) classifier_head: Option<CrossEncoderHeadWeights>,
    pub(crate) memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for EncoderWeights<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderWeights")
            .field("layers", &self.layers.len())
            .field("has_pos_emb", &self.position_embeddings.is_some())
            .field("has_classifier_head", &self.classifier_head.is_some())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

fn detect_prefix<B: Backend>(
    loader: &ModelWeightLoader<B>,
    arch: EncoderArchitecture,
) -> &'static str {
    let candidates: &[&str] = match arch {
        EncoderArchitecture::XlmRoberta | EncoderArchitecture::Roberta => {
            &["", "roberta.", "model.", "encoder."]
        }
        EncoderArchitecture::Bert => &["", "bert.", "model.", "encoder."],
        EncoderArchitecture::ModernBert => &["model.", "", "modernbert."],
    };
    for &prefix in candidates {
        let word_key = match arch {
            EncoderArchitecture::ModernBert => format!("{prefix}embeddings.tok_embeddings.weight"),
            _ => format!("{prefix}embeddings.word_embeddings.weight"),
        };
        if loader.contains(&word_key) {
            return prefix;
        }
        let alt_key = format!("{prefix}embeddings.word_embeddings.weight");
        if loader.contains(&alt_key) {
            return prefix;
        }
    }
    ""
}

fn load_norm_weights<B: Backend>(
    loader: &ModelWeightLoader<B>,
    weight_candidates: &[String],
    bias_candidates: &[String],
    dim: usize,
) -> Result<EncoderNormWeights<B>> {
    let w_refs: Vec<&str> = weight_candidates.iter().map(String::as_str).collect();
    let w_name = loader.resolve_candidate(&w_refs)?;
    let w_f32 = loader.load_f32_auto(w_name, &[dim])?;

    let mut b_f32 = vec![0.0_f32; dim];
    let mut has_bias = false;
    for cand in bias_candidates {
        if loader.contains(cand) {
            b_f32 = loader.load_f32_auto(cand, &[dim])?;
            has_bias = true;
            break;
        }
    }

    let dev = loader.dev().as_ref();
    let w_bits: Vec<u16> = w_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let scale_bits: Vec<u16> = w_f32
        .iter()
        .map(|&v| bf16::from_f32(v - 1.0).to_bits())
        .collect();
    let bias_bits: Vec<u16> = b_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

    let weight = dev.device_buffer_from_slice(&w_bits)?;
    let scale_minus_one = dev.device_buffer_from_slice(&scale_bits)?;
    let bias = dev.device_buffer_from_slice(&bias_bits)?;
    let memory_bytes = weight.len_bytes() + scale_minus_one.len_bytes() + bias.len_bytes();
    Ok(EncoderNormWeights {
        weight,
        scale_minus_one,
        bias,
        has_bias,
        memory_bytes,
    })
}

fn load_linear_with_bias<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefix_candidates: &[String],
    out_dim: usize,
    in_dim: usize,
    default_quant: LoadTimeQuantBits,
) -> Result<LinearWithBias<B>> {
    for p in prefix_candidates {
        let w_key = format!("{p}.weight");
        let qw_key = format!("{p}.qweight");
        if loader.contains(&w_key) || loader.contains(&qw_key) || loader.contains(p) {
            let weight =
                loader.load_unified_linear(p, out_dim, in_dim, Some(default_quant), None)?;
            let b_key = format!("{p}.bias");
            let bias = loader.load_optional_bias_bf16(&b_key, out_dim)?;
            return Ok(LinearWithBias { weight, bias });
        }
    }
    let first = prefix_candidates
        .first()
        .map_or_else(|| "<empty>".to_owned(), |s| format!("{s}.weight"));
    Err(ModelKitError::MissingTensor { name: first })
}

fn split_linear_rows<B: Backend>(
    loader: &ModelWeightLoader<B>,
    fused_prefix: &str,
    slices: &[usize],
    in_dim: usize,
    default_quant: LoadTimeQuantBits,
) -> Result<Vec<LinearWithBias<B>>> {
    let total_out: usize = slices.iter().copied().sum();
    let w_key = format!("{fused_prefix}.weight");
    let raw_bytes = loader.load_bf16_bytes(&w_key, total_out.saturating_mul(in_dim))?;
    let b_key = format!("{fused_prefix}.bias");
    let bias_bytes = if loader.contains(&b_key) {
        Some(loader.load_bf16_bytes(&b_key, total_out)?)
    } else {
        None
    };

    let dev = loader.dev().as_ref();
    let row_bytes = in_dim.saturating_mul(2);
    let mut row_off = 0_usize;
    let mut out = Vec::with_capacity(slices.len());
    for &rows in slices {
        let byte_start = row_off.saturating_mul(row_bytes);
        let byte_end = byte_start.saturating_add(rows.saturating_mul(row_bytes));
        let slice_bytes = raw_bytes.get(byte_start..byte_end).ok_or_else(|| {
            ModelKitError::InvalidInput(format!("fused weight `{w_key}` row slice out of bounds"))
        })?;
        let weight = SharedLinearWeight::from_bf16_bytes(
            dev,
            slice_bytes,
            rows,
            in_dim,
            default_quant,
            true,
        )?;
        let bias = if let Some(ref bb) = bias_bytes {
            let b_start = row_off.saturating_mul(2);
            let b_end = b_start.saturating_add(rows.saturating_mul(2));
            let b_slice = bb.get(b_start..b_end).ok_or_else(|| {
                ModelKitError::InvalidInput(format!("fused bias `{b_key}` row slice out of bounds"))
            })?;
            Some(dev.device_buffer_from_slice(b_slice)?)
        } else {
            None
        };
        out.push(LinearWithBias { weight, bias });
        row_off = row_off.saturating_add(rows);
    }
    Ok(out)
}

fn load_classifier_head<B: Backend>(
    loader: &ModelWeightLoader<B>,
    cfg: &EncoderConfig,
    prefix: &str,
) -> Result<Option<CrossEncoderHeadWeights>> {
    let h = cfg.hidden_size;

    // 1. RoBERTa / XLM-RoBERTa style (`BAAI/bge-reranker-v2-m3`): `classifier.dense.{weight,bias}`
    //    + tanh + `classifier.out_proj.{weight,bias}`
    if loader.contains("classifier.out_proj.weight") {
        let shape = loader
            .tensor_shape("classifier.out_proj.weight")
            .ok_or_else(|| ModelKitError::MissingTensor {
                name: "classifier.out_proj.weight".to_owned(),
            })?;
        let num_labels = shape.first().copied().unwrap_or(cfg.num_labels);
        let out_weight = loader.load_f32_auto("classifier.out_proj.weight", &[num_labels, h])?;
        let out_bias = if loader.contains("classifier.out_proj.bias") {
            loader.load_f32_auto("classifier.out_proj.bias", &[num_labels])?
        } else {
            vec![0.0; num_labels]
        };
        let (dense_weight, dense_bias) = if loader.contains("classifier.dense.weight") {
            let dw = loader.load_f32_auto("classifier.dense.weight", &[h, h])?;
            let db = if loader.contains("classifier.dense.bias") {
                loader.load_f32_auto("classifier.dense.bias", &[h])?
            } else {
                vec![0.0; h]
            };
            (Some(dw), Some(db))
        } else {
            (None, None)
        };
        return Ok(Some(CrossEncoderHeadWeights {
            dense_weight,
            dense_bias,
            dense_act: HeadActivation::Tanh,
            head_norm_weight: None,
            head_norm_bias: None,
            head_norm_eps: cfg.norm.eps(),
            head_norm_is_rms: false,
            out_weight,
            out_bias,
            num_labels,
            hidden_size: h,
        }));
    }

    // 2. BERT / ModernBERT style: optional `pooler.dense` (tanh) or `head.dense` + `head.norm`
    //    (gelu) followed by `classifier.weight` (+ optional `classifier.bias`).
    if loader.contains("classifier.weight") {
        let shape = loader.tensor_shape("classifier.weight").ok_or_else(|| {
            ModelKitError::MissingTensor {
                name: "classifier.weight".to_owned(),
            }
        })?;
        let num_labels = shape.first().copied().unwrap_or(cfg.num_labels);
        let out_weight = loader.load_f32_auto("classifier.weight", &[num_labels, h])?;
        let out_bias = if loader.contains("classifier.bias") {
            loader.load_f32_auto("classifier.bias", &[num_labels])?
        } else {
            vec![0.0; num_labels]
        };
        let head_dense_w = "head.dense.weight";
        let pooler_dense_w = format!("{prefix}pooler.dense.weight");
        let (dense_weight, dense_bias, dense_act, head_norm_weight, head_norm_bias) =
            if loader.contains(head_dense_w) {
                let dw = loader.load_f32_auto(head_dense_w, &[h, h])?;
                let db = if loader.contains("head.dense.bias") {
                    loader.load_f32_auto("head.dense.bias", &[h])?
                } else {
                    vec![0.0; h]
                };
                let nw = if loader.contains("head.norm.weight") {
                    Some(loader.load_f32_auto("head.norm.weight", &[h])?)
                } else {
                    None
                };
                let nb = if loader.contains("head.norm.bias") {
                    Some(loader.load_f32_auto("head.norm.bias", &[h])?)
                } else {
                    None
                };
                (Some(dw), Some(db), HeadActivation::Gelu, nw, nb)
            } else if loader.contains(&pooler_dense_w) {
                let dw = loader.load_f32_auto(&pooler_dense_w, &[h, h])?;
                let pb = format!("{prefix}pooler.dense.bias");
                let db = if loader.contains(&pb) {
                    loader.load_f32_auto(&pb, &[h])?
                } else {
                    vec![0.0; h]
                };
                (Some(dw), Some(db), HeadActivation::Tanh, None, None)
            } else {
                (None, None, HeadActivation::Tanh, None, None)
            };
        return Ok(Some(CrossEncoderHeadWeights {
            dense_weight,
            dense_bias,
            dense_act,
            head_norm_weight,
            head_norm_bias,
            head_norm_eps: cfg.norm.eps(),
            head_norm_is_rms: cfg.norm.is_rmsnorm(),
            out_weight,
            out_bias,
            num_labels,
            hidden_size: h,
        }));
    }

    Ok(None)
}

impl<B: Backend> EncoderWeights<B> {
    /// Loads all encoder weights from `loader` according to `cfg` and `default_quant`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing required tensors, shape mismatches, or upload errors.
    pub(crate) fn load(
        loader: &ModelWeightLoader<B>,
        cfg: &EncoderConfig,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        let prefix = detect_prefix(loader, cfg.architecture);
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let dev = loader.dev().as_ref();

        let word_candidates = [
            format!("{prefix}embeddings.tok_embeddings.weight"),
            format!("{prefix}embeddings.word_embeddings.weight"),
        ];
        let word_refs: Vec<&str> = word_candidates.iter().map(String::as_str).collect();
        let word_name = loader.resolve_candidate(&word_refs)?;
        let word_embeddings = loader.load_bf16(word_name, &[cfg.vocab_size, h])?;

        let pos_key = format!("{prefix}embeddings.position_embeddings.weight");
        let position_embeddings = if loader.contains(&pos_key) {
            Some(loader.load_bf16(&pos_key, &[cfg.max_position_embeddings, h])?)
        } else {
            None
        };

        let tt_key = format!("{prefix}embeddings.token_type_embeddings.weight");
        let token_type_zero = if cfg.type_vocab_size > 0 && loader.contains(&tt_key) {
            let tt_bytes = loader.load_bf16_bytes(&tt_key, cfg.type_vocab_size * h)?;
            let row0 = tt_bytes.get(..h * 2).ok_or_else(|| {
                ModelKitError::InvalidInput("token_type_embeddings too small".to_owned())
            })?;
            Some(dev.device_buffer_from_slice(row0)?)
        } else {
            None
        };

        let emb_norm_w = [
            format!("{prefix}embeddings.norm.weight"),
            format!("{prefix}embeddings.LayerNorm.weight"),
            format!("{prefix}embeddings.LayerNorm.gamma"),
        ];
        let emb_norm_b = [
            format!("{prefix}embeddings.norm.bias"),
            format!("{prefix}embeddings.LayerNorm.bias"),
            format!("{prefix}embeddings.LayerNorm.beta"),
        ];
        let embed_norm = if emb_norm_w.iter().any(|k| loader.contains(k)) {
            Some(load_norm_weights(loader, &emb_norm_w, &emb_norm_b, h)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let layer = load_layer_weights(loader, cfg, prefix, i, h, inter, default_quant)?;
            layers.push(layer);
        }

        let final_norm_w = [
            format!("{prefix}final_norm.weight"),
            format!("{prefix}encoder.final_norm.weight"),
        ];
        let final_norm_b = [
            format!("{prefix}final_norm.bias"),
            format!("{prefix}encoder.final_norm.bias"),
        ];
        let final_norm = if final_norm_w.iter().any(|k| loader.contains(k)) {
            Some(load_norm_weights(loader, &final_norm_w, &final_norm_b, h)?)
        } else {
            None
        };

        let classifier_head = load_classifier_head(loader, cfg, prefix)?;

        let mut memory_bytes = word_embeddings.len_bytes()
            + position_embeddings
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes)
            + token_type_zero.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + embed_norm.as_ref().map_or(0, |n| n.memory_bytes)
            + final_norm.as_ref().map_or(0, |n| n.memory_bytes)
            + classifier_head.as_ref().map_or(0, |c| c.memory_bytes());
        for l in &layers {
            memory_bytes = memory_bytes.saturating_add(l.memory_bytes());
        }

        Ok(Self {
            word_embeddings,
            position_embeddings,
            token_type_zero,
            embed_norm,
            layers,
            final_norm,
            classifier_head,
            memory_bytes,
        })
    }
}

fn load_layer_weights<B: Backend>(
    loader: &ModelWeightLoader<B>,
    cfg: &EncoderConfig,
    prefix: &str,
    i: usize,
    h: usize,
    inter: usize,
    default_quant: LoadTimeQuantBits,
) -> Result<EncoderLayerWeights<B>> {
    match cfg.architecture {
        EncoderArchitecture::ModernBert => {
            let lp = format!("{prefix}layers.{i}");
            let attn_norm_w = [format!("{lp}.attn_norm.weight")];
            let attn_norm_b = [format!("{lp}.attn_norm.bias")];
            let attn_norm = if loader.contains(&attn_norm_w[0]) {
                Some(load_norm_weights(loader, &attn_norm_w, &attn_norm_b, h)?)
            } else {
                None
            };

            let wqkv_prefix = format!("{lp}.attn.Wqkv");
            let (q_proj, k_proj, v_proj) = if loader.contains(&format!("{wqkv_prefix}.weight")) {
                let mut parts =
                    split_linear_rows(loader, &wqkv_prefix, &[h, h, h], h, default_quant)?;
                let v = parts
                    .pop()
                    .ok_or_else(|| ModelKitError::InvalidInput("Wqkv v".into()))?;
                let k = parts
                    .pop()
                    .ok_or_else(|| ModelKitError::InvalidInput("Wqkv k".into()))?;
                let q = parts
                    .pop()
                    .ok_or_else(|| ModelKitError::InvalidInput("Wqkv q".into()))?;
                (q, k, v)
            } else {
                let q = load_linear_with_bias(
                    loader,
                    &[format!("{lp}.attn.q_proj")],
                    h,
                    h,
                    default_quant,
                )?;
                let k = load_linear_with_bias(
                    loader,
                    &[format!("{lp}.attn.k_proj")],
                    h,
                    h,
                    default_quant,
                )?;
                let v = load_linear_with_bias(
                    loader,
                    &[format!("{lp}.attn.v_proj")],
                    h,
                    h,
                    default_quant,
                )?;
                (q, k, v)
            };

            let o_proj = load_linear_with_bias(
                loader,
                &[format!("{lp}.attn.Wo"), format!("{lp}.attn.o_proj")],
                h,
                h,
                default_quant,
            )?;

            let mlp_norm = load_norm_weights(
                loader,
                &[format!("{lp}.mlp_norm.weight")],
                &[format!("{lp}.mlp_norm.bias")],
                h,
            )?;

            let mlp = match cfg.mlp {
                EncoderMlpSpec::GeGlu | EncoderMlpSpec::SwiGlu => {
                    let wi_prefix = format!("{lp}.mlp.Wi");
                    let (gate_proj, up_proj) = if loader.contains(&format!("{wi_prefix}.weight")) {
                        let mut parts = split_linear_rows(
                            loader,
                            &wi_prefix,
                            &[inter, inter],
                            h,
                            default_quant,
                        )?;
                        let up = parts
                            .pop()
                            .ok_or_else(|| ModelKitError::InvalidInput("Wi up".into()))?;
                        let gate = parts
                            .pop()
                            .ok_or_else(|| ModelKitError::InvalidInput("Wi gate".into()))?;
                        (gate, up)
                    } else {
                        let g = load_linear_with_bias(
                            loader,
                            &[format!("{lp}.mlp.gate_proj")],
                            inter,
                            h,
                            default_quant,
                        )?;
                        let u = load_linear_with_bias(
                            loader,
                            &[format!("{lp}.mlp.up_proj")],
                            inter,
                            h,
                            default_quant,
                        )?;
                        (g, u)
                    };
                    let down_proj = load_linear_with_bias(
                        loader,
                        &[format!("{lp}.mlp.Wo"), format!("{lp}.mlp.down_proj")],
                        h,
                        inter,
                        default_quant,
                    )?;
                    EncoderMlpWeights::Gated {
                        gate_proj,
                        up_proj,
                        down_proj,
                    }
                }
                EncoderMlpSpec::Gelu => {
                    let up_proj = load_linear_with_bias(
                        loader,
                        &[format!("{lp}.mlp.Wi"), format!("{lp}.mlp.up_proj")],
                        inter,
                        h,
                        default_quant,
                    )?;
                    let down_proj = load_linear_with_bias(
                        loader,
                        &[format!("{lp}.mlp.Wo"), format!("{lp}.mlp.down_proj")],
                        h,
                        inter,
                        default_quant,
                    )?;
                    EncoderMlpWeights::Gelu { up_proj, down_proj }
                }
            };

            Ok(EncoderLayerWeights {
                attn_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                mlp_norm,
                mlp,
            })
        }
        EncoderArchitecture::XlmRoberta
        | EncoderArchitecture::Roberta
        | EncoderArchitecture::Bert => {
            let lp = format!("{prefix}encoder.layer.{i}");
            let q_proj = load_linear_with_bias(
                loader,
                &[format!("{lp}.attention.self.query")],
                h,
                h,
                default_quant,
            )?;
            let k_proj = load_linear_with_bias(
                loader,
                &[format!("{lp}.attention.self.key")],
                h,
                h,
                default_quant,
            )?;
            let v_proj = load_linear_with_bias(
                loader,
                &[format!("{lp}.attention.self.value")],
                h,
                h,
                default_quant,
            )?;
            let o_proj = load_linear_with_bias(
                loader,
                &[format!("{lp}.attention.output.dense")],
                h,
                h,
                default_quant,
            )?;
            let attn_norm = Some(load_norm_weights(
                loader,
                &[
                    format!("{lp}.attention.output.LayerNorm.weight"),
                    format!("{lp}.attention.output.LayerNorm.gamma"),
                ],
                &[
                    format!("{lp}.attention.output.LayerNorm.bias"),
                    format!("{lp}.attention.output.LayerNorm.beta"),
                ],
                h,
            )?);
            let up_proj = load_linear_with_bias(
                loader,
                &[format!("{lp}.intermediate.dense")],
                inter,
                h,
                default_quant,
            )?;
            let down_proj = load_linear_with_bias(
                loader,
                &[format!("{lp}.output.dense")],
                h,
                inter,
                default_quant,
            )?;
            let mlp_norm = load_norm_weights(
                loader,
                &[
                    format!("{lp}.output.LayerNorm.weight"),
                    format!("{lp}.output.LayerNorm.gamma"),
                ],
                &[
                    format!("{lp}.output.LayerNorm.bias"),
                    format!("{lp}.output.LayerNorm.beta"),
                ],
                h,
            )?;
            Ok(EncoderLayerWeights {
                attn_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                mlp_norm,
                mlp: EncoderMlpWeights::Gelu { up_proj, down_proj },
            })
        }
    }
}
