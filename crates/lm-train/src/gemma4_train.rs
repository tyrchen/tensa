//! Gemma 4 Trainable Backbone (Text + VisionTower) (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.1).
//!
//! Supports every Gemma 4 architectural primitive with full reverse-mode autograd & zero host sync:
//! - Heterogeneous per-layer attention (`SlidingWindow` `head_dim=256` & `FullGlobal`
//!   `head_dim=512`)
//! - Proportional Partial RoPE (`partial_rope` with `head_dim <= 512`)
//! - **KV-Sharing Gradient Fan-in**: trailing shared layers reuse earlier producer layers' `K`/`V`
//!   tensors, automatically accumulating all consumer `dK`/`dV` gradients into the producer layer's
//!   `k_proj`/`v_proj` (and folding into `k_proj` when `k_eq_v = true`)
//! - Double-wide MLP (`use_double_wide_mlp`) with GeGLU activation
//! - Per-Layer Embeddings (`PLE`) lookup, gating, and exact embedding backward
//! - Final logit softcapping (`softcap * tanh(logits / softcap)`) Cross-Entropy loss
//! - Gemma 4 VisionTower (`PatchEmbed` + `2D Axial RoPE` + `ClippedLinear` + `SpatialAvgPool` +
//!   `Projector`) with [`ModuleTrainPolicy`] matrix (`Freeze | Lora | Dora | Qat | Full`)
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use tensa_autograd::{Variable, axial_rope_2d, clamp_act, partial_rope, rms_norm, sdpa_general};
use tensa_nn::{Embedding, Linear, Module, Parameter};
use tensa_ops::{SharedGemma4BwdOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    config::{LayerAttnKind, LayerAttnSpec},
    error::{LmTrainError, Result},
    multimodal::{NamedTrainableParam, PolicyLinear},
    recipe_v2::SubmodulePolicy,
};

/// Configuration for a trainable Gemma 4 text backbone.
#[derive(Debug, Clone)]
pub struct Gemma4TrainConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Hidden size `D`.
    pub hidden_size: usize,
    /// Base MLP intermediate width.
    pub intermediate_size: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Per-layer heterogeneous attention / KV-sharing / MLP specs.
    pub layer_specs: Vec<LayerAttnSpec>,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// Optional final logit softcapping (`30.0` in Gemma 4).
    pub final_logit_softcapping: Option<f32>,
    /// Per-Layer Embeddings width (`0` disables PLE).
    pub hidden_size_per_layer_input: usize,
    /// Per-Layer Embeddings vocabulary size (defaults to `vocab_size`).
    pub vocab_size_per_layer_input: usize,
}

/// One heterogeneous Gemma 4 decoder layer supporting KV-sharing, `k_eq_v`, partial RoPE,
/// double-wide GeGLU MLP, and optional Per-Layer Embeddings (PLE).
#[derive(Debug)]
pub struct Gemma4DecoderLayer<B: PrimBackend + TrainBackend> {
    /// Layer specification.
    pub spec: LayerAttnSpec,
    /// Pre-attention RMSNorm weight `[D]`.
    pub input_layernorm: Parameter<B>,
    /// Post-attention RMSNorm weight `[D]`.
    pub post_attention_layernorm: Parameter<B>,
    /// Pre-FFN RMSNorm weight `[D]`.
    pub pre_feedforward_layernorm: Parameter<B>,
    /// Post-FFN RMSNorm weight `[D]`.
    pub post_feedforward_layernorm: Parameter<B>,
    /// Query projection `[Hq * head_dim, D]`.
    pub q_proj: Linear<B>,
    /// Key projection (`None` when sharing KV from an earlier producer layer).
    pub k_proj: Option<Linear<B>>,
    /// Value projection (`None` when sharing KV or when `k_eq_v == true`).
    pub v_proj: Option<Linear<B>>,
    /// Output projection `[D, Hq * head_dim]`.
    pub o_proj: Linear<B>,
    /// Per-head Q RMSNorm `[head_dim]`.
    pub q_norm: Parameter<B>,
    /// Per-head K RMSNorm `[head_dim]` (present on producer layers).
    pub k_norm: Option<Parameter<B>>,
    /// GeGLU gate projection `[inter, D]`.
    pub gate_proj: Linear<B>,
    /// GeGLU up projection `[inter, D]`.
    pub up_proj: Linear<B>,
    /// GeGLU down projection `[D, inter]`.
    pub down_proj: Linear<B>,
    /// Optional PLE input gate `[ple_dim, D]`.
    pub ple_gate: Option<Linear<B>>,
    /// Optional PLE up projection `[D, ple_dim]`.
    pub ple_proj: Option<Linear<B>>,
    /// Optional PLE post-norm `[D]`.
    pub ple_norm: Option<Parameter<B>>,
    num_heads: usize,
    eps: f32,
}

impl<B: PrimBackend + TrainBackend> Gemma4DecoderLayer<B> {
    fn new(dev: &Device<B>, cfg: &Gemma4TrainConfig, spec: LayerAttnSpec) -> Result<Self> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * spec.head_dim;
        let kv_dim = spec.num_kv_heads * spec.head_dim;
        let inter = if spec.double_wide_mlp {
            cfg.intermediate_size * 2
        } else {
            cfg.intermediate_size
        };
        let ones = |n: usize| -> Result<Parameter<B>> {
            Ok(Parameter::new(Tensor::ones(
                dev,
                [n],
                tensa_core::DType::F32,
            )?))
        };

        let is_shared = spec.kv_source_layer.is_some();
        let k_proj = if is_shared {
            None
        } else {
            Some(Linear::new(dev, d, kv_dim, false).map_err(map_nn)?)
        };
        let v_proj = if is_shared || spec.k_eq_v {
            None
        } else {
            Some(Linear::new(dev, d, kv_dim, false).map_err(map_nn)?)
        };
        let k_norm = if is_shared {
            None
        } else {
            Some(ones(spec.head_dim)?)
        };
        let (ple_gate, ple_proj, ple_norm) = if cfg.hidden_size_per_layer_input > 0 {
            let pd = cfg.hidden_size_per_layer_input;
            (
                Some(Linear::new(dev, d, pd, false).map_err(map_nn)?),
                Some(Linear::new(dev, pd, d, false).map_err(map_nn)?),
                Some(ones(d)?),
            )
        } else {
            (None, None, None)
        };

        let q_norm = ones(spec.head_dim)?;
        Ok(Self {
            spec,
            input_layernorm: ones(d)?,
            post_attention_layernorm: ones(d)?,
            pre_feedforward_layernorm: ones(d)?,
            post_feedforward_layernorm: ones(d)?,
            q_proj: Linear::new(dev, d, q_dim, false).map_err(map_nn)?,
            k_proj,
            v_proj,
            o_proj: Linear::new(dev, q_dim, d, false).map_err(map_nn)?,
            q_norm,
            k_norm,
            gate_proj: Linear::new(dev, d, inter, false).map_err(map_nn)?,
            up_proj: Linear::new(dev, d, inter, false).map_err(map_nn)?,
            down_proj: Linear::new(dev, inter, d, false).map_err(map_nn)?,
            ple_gate,
            ple_proj,
            ple_norm,
            num_heads: cfg.num_attention_heads,
            eps: cfg.rms_norm_eps,
        })
    }

    fn named_parameters_into(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(
            format!("{prefix}.input_layernorm"),
            self.input_layernorm.clone(),
        );
        out.insert(
            format!("{prefix}.post_attention_layernorm"),
            self.post_attention_layernorm.clone(),
        );
        out.insert(
            format!("{prefix}.pre_feedforward_layernorm"),
            self.pre_feedforward_layernorm.clone(),
        );
        out.insert(
            format!("{prefix}.post_feedforward_layernorm"),
            self.post_feedforward_layernorm.clone(),
        );
        self.q_proj
            .named_parameters(&format!("{prefix}.q_proj"), out);
        if let Some(ref kp) = self.k_proj {
            kp.named_parameters(&format!("{prefix}.k_proj"), out);
        }
        if let Some(ref vp) = self.v_proj {
            vp.named_parameters(&format!("{prefix}.v_proj"), out);
        }
        self.o_proj
            .named_parameters(&format!("{prefix}.o_proj"), out);
        out.insert(format!("{prefix}.q_norm"), self.q_norm.clone());
        if let Some(ref kn) = self.k_norm {
            out.insert(format!("{prefix}.k_norm"), kn.clone());
        }
        self.gate_proj
            .named_parameters(&format!("{prefix}.gate_proj"), out);
        self.up_proj
            .named_parameters(&format!("{prefix}.up_proj"), out);
        self.down_proj
            .named_parameters(&format!("{prefix}.down_proj"), out);
        if let Some(ref g) = self.ple_gate {
            g.named_parameters(&format!("{prefix}.ple_gate"), out);
        }
        if let Some(ref p) = self.ple_proj {
            p.named_parameters(&format!("{prefix}.ple_proj"), out);
        }
        if let Some(ref n) = self.ple_norm {
            out.insert(format!("{prefix}.ple_norm"), n.clone());
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn forward(
        &self,
        ops: &Arc<SharedGemma4BwdOps<B>>,
        x: &Variable<B>,
        kv_bank: &mut Vec<Option<(Variable<B>, Variable<B>)>>,
        ple_input: Option<&Variable<B>>,
    ) -> Result<Variable<B>> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let (bs, seq_len, hidden) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let hd = self.spec.head_dim;
        let hq = self.num_heads;
        let hkv = self.spec.num_kv_heads;
        let rot_dim =
            (((hd as f64) * self.spec.partial_rotary_factor).round() as usize).min(hd) & !1usize;

        let h_norm = rms_norm(x, Some(&self.input_layernorm.var()), self.eps)?;
        let q_raw = self
            .q_proj
            .forward(&h_norm)
            .map_err(map_nn)?
            .reshape([bs, seq_len, hq, hd])?
            .transpose(1, 2)?; // [B, Hq, S, hd]
        let q_n = rms_norm(&q_raw, Some(&self.q_norm.var()), self.eps)?;
        let q = partial_rope(
            Arc::clone(ops),
            &q_n,
            rot_dim,
            0,
            self.spec.rope_theta as f32,
        )?;

        // KV-Sharing Fan-in: consumer layers share the producer layer's `Variable<B>` for K/V so
        // reverse-mode autograd accumulates all consumer `dK`/`dV` directly into the producer's
        // `k_proj`/`v_proj` (and into `k_proj` alone when `k_eq_v = true`).
        let (k, v) = if let Some(src_idx) = self.spec.kv_source_layer {
            let (sk, sv) = kv_bank
                .get(src_idx)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    LmTrainError::Config(format!(
                        "Gemma 4 KV-sharing source layer {src_idx} has not produced KV states yet"
                    ))
                })?;
            let pair = (sk.clone(), sv.clone());
            kv_bank.push(None);
            pair
        } else {
            let kp = self
                .k_proj
                .as_ref()
                .ok_or_else(|| LmTrainError::Config("producer layer missing k_proj".to_owned()))?;
            let kn = self
                .k_norm
                .as_ref()
                .ok_or_else(|| LmTrainError::Config("producer layer missing k_norm".to_owned()))?;
            let k_raw = kp
                .forward(&h_norm)
                .map_err(map_nn)?
                .reshape([bs, seq_len, hkv, hd])?
                .transpose(1, 2)?;
            let k_n = rms_norm(&k_raw, Some(&kn.var()), self.eps)?;
            let k_rot = partial_rope(
                Arc::clone(ops),
                &k_n,
                rot_dim,
                0,
                self.spec.rope_theta as f32,
            )?;
            let v_raw = if self.spec.k_eq_v {
                // V shares raw K projection before K-norm/RoPE
                k_raw
            } else {
                let vp = self.v_proj.as_ref().ok_or_else(|| {
                    LmTrainError::Config("producer layer missing v_proj".to_owned())
                })?;
                vp.forward(&h_norm)
                    .map_err(map_nn)?
                    .reshape([bs, seq_len, hkv, hd])?
                    .transpose(1, 2)?
            };
            // Gemma 4 applies parameter-free RMSNorm to V heads (`v_norm`).
            let v_out = rms_norm(&v_raw, None, self.eps)?;
            kv_bank.push(Some((k_rot.clone(), v_out.clone())));
            (k_rot, v_out)
        };

        // GQA head broadcast if hq > hkv
        let (k_attn, v_attn) = if hq == hkv {
            (k, v)
        } else {
            let rep = hq / hkv;
            let ku = k.unsqueeze(2)?;
            let vu = v.unsqueeze(2)?;
            let k_refs: Vec<&Variable<B>> = vec![&ku; rep];
            let v_refs: Vec<&Variable<B>> = vec![&vu; rep];
            let kb = Variable::cat(&k_refs, 2)?.reshape([bs, hq, seq_len, hd])?;
            let vb = Variable::cat(&v_refs, 2)?.reshape([bs, hq, seq_len, hd])?;
            (kb, vb)
        };

        // Optional sliding-window causal mask
        let mask_var = match self.spec.kind {
            LayerAttnKind::FullGlobal => None,
            LayerAttnKind::SlidingWindow { window_size } => {
                let mut m = vec![0.0_f32; seq_len * seq_len];
                for qi in 0..seq_len {
                    for ki in 0..seq_len {
                        if ki > qi || qi.saturating_sub(ki) >= window_size {
                            m[qi * seq_len + ki] = -1e9;
                        }
                    }
                }
                Some(Variable::constant(Tensor::from_slice_f32(
                    x.device(),
                    &m,
                    [1, 1, seq_len, seq_len],
                )?))
            }
        };
        let scale = (hd as f32).sqrt().recip();
        let attn = sdpa_general(
            &q,
            &k_attn,
            &v_attn,
            mask_var.as_ref(),
            mask_var.is_none(),
            Some(scale),
        )?;
        let attn_flat = attn.transpose(1, 2)?.reshape([bs, seq_len, hq * hd])?;
        let attn_o = self.o_proj.forward(&attn_flat).map_err(map_nn)?;
        let h1 = x.add(&rms_norm(
            &attn_o,
            Some(&self.post_attention_layernorm.var()),
            self.eps,
        )?)?;

        // GeGLU MLP (`gelu_tanh(gate) * up`)
        let mlp_in = rms_norm(&h1, Some(&self.pre_feedforward_layernorm.var()), self.eps)?;
        let gate = self.gate_proj.forward(&mlp_in).map_err(map_nn)?.gelu()?;
        let up = self.up_proj.forward(&mlp_in).map_err(map_nn)?;
        let mlp_out = self.down_proj.forward(&gate.mul(&up)?).map_err(map_nn)?;
        let mut h2 = h1.add(&rms_norm(
            &mlp_out,
            Some(&self.post_feedforward_layernorm.var()),
            self.eps,
        )?)?;

        // Per-Layer Embeddings (PLE) gated residual
        if let (Some(ple_in), Some(pg), Some(pp), Some(pn)) = (
            ple_input,
            self.ple_gate.as_ref(),
            self.ple_proj.as_ref(),
            self.ple_norm.as_ref(),
        ) {
            let g = pg.forward(&h2).map_err(map_nn)?.gelu()?;
            let gated = g.mul(ple_in)?;
            let projected = pp.forward(&gated).map_err(map_nn)?;
            h2 = h2.add(&rms_norm(&projected, Some(&pn.var()), self.eps)?)?;
        }
        debug_assert_eq!(h2.dims(), [bs, seq_len, hidden]);
        Ok(h2)
    }
}

/// Complete trainable Gemma 4 Causal LM backbone with heterogeneous layers, KV-Sharing fan-in,
/// PLE backward, and `final_logit_softcapping` cross-entropy loss.
#[derive(Debug)]
pub struct Gemma4TrainModel<B: PrimBackend + TrainBackend> {
    cfg: Gemma4TrainConfig,
    ops: Arc<SharedGemma4BwdOps<B>>,
    /// Input token embedding `[V, D]`.
    pub embed_tokens: Embedding<B>,
    /// Optional Per-Layer Embeddings table `[V_ple, L * D_ple]`.
    pub ple_embed: Option<Embedding<B>>,
    /// Heterogeneous decoder layers.
    pub layers: Vec<Gemma4DecoderLayer<B>>,
    /// Final RMSNorm `[D]`.
    pub final_norm: Parameter<B>,
    /// Output LM head `[V, D]`.
    pub lm_head: Linear<B>,
}

impl<B: PrimBackend + TrainBackend> Gemma4TrainModel<B> {
    /// Constructs a freshly initialized trainable [`Gemma4TrainModel`].
    ///
    /// # Errors
    /// Propagates kernel loading or allocation errors.
    pub fn new(dev: &Device<B>, cfg: Gemma4TrainConfig) -> Result<Self> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        if cfg.hidden_size == 0 || cfg.vocab_size == 0 || cfg.num_attention_heads == 0 {
            return Err(LmTrainError::Config(
                "Gemma4TrainConfig dimensions must be non-zero".to_owned(),
            ));
        }
        for (i, spec) in cfg.layer_specs.iter().enumerate() {
            if spec.head_dim == 0 || spec.head_dim > 512 || !spec.head_dim.is_multiple_of(2) {
                return Err(LmTrainError::Config(format!(
                    "layer {i}: head_dim={} must be even and in 2..=512",
                    spec.head_dim
                )));
            }
            if spec.num_kv_heads == 0 || !cfg.num_attention_heads.is_multiple_of(spec.num_kv_heads)
            {
                return Err(LmTrainError::Config(format!(
                    "layer {i}: num_attention_heads={} not divisible by num_kv_heads={}",
                    cfg.num_attention_heads, spec.num_kv_heads
                )));
            }
            if let Some(src) = spec.kv_source_layer {
                if src >= i {
                    return Err(LmTrainError::Config(format!(
                        "layer {i}: kv_source_layer={src} must be < {i}"
                    )));
                }
                let prod = &cfg.layer_specs[src];
                if prod.kv_source_layer.is_some()
                    || prod.head_dim != spec.head_dim
                    || prod.num_kv_heads != spec.num_kv_heads
                {
                    return Err(LmTrainError::Config(format!(
                        "layer {i}: kv_source_layer={src} must be a producer with matching \
                         head_dim/num_kv_heads"
                    )));
                }
            }
        }
        let ops = Arc::new(dev.backend().load_gemma4_bwd_ops()?);
        let embed_tokens = Embedding::new(dev, cfg.vocab_size, cfg.hidden_size).map_err(map_nn)?;
        let ple_embed = if cfg.hidden_size_per_layer_input > 0 {
            let ple_v = if cfg.vocab_size_per_layer_input > 0 {
                cfg.vocab_size_per_layer_input
            } else {
                cfg.vocab_size
            };
            Some(
                Embedding::new(
                    dev,
                    ple_v,
                    cfg.layer_specs.len() * cfg.hidden_size_per_layer_input,
                )
                .map_err(map_nn)?,
            )
        } else {
            None
        };
        let mut layers = Vec::with_capacity(cfg.layer_specs.len());
        for spec in &cfg.layer_specs {
            layers.push(Gemma4DecoderLayer::new(dev, &cfg, spec.clone())?);
        }
        let final_norm = Parameter::new(Tensor::ones(
            dev,
            [cfg.hidden_size],
            tensa_core::DType::F32,
        )?);
        let lm_head = Linear::new(dev, cfg.hidden_size, cfg.vocab_size, false).map_err(map_nn)?;
        Ok(Self {
            cfg,
            ops,
            embed_tokens,
            ple_embed,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &Gemma4TrainConfig {
        &self.cfg
    }

    /// Computes softcapped logits `[B, S, V]` from `input_ids: [B, S]` (`I32`).
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn forward_logits(&self, input_ids: &Tensor<B>) -> Result<Variable<B>> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let (bs, seq_len) = (input_ids.dims()[0], input_ids.dims()[1]);
        let embed_scale = (self.cfg.hidden_size as f32).sqrt();
        let mut h = self
            .embed_tokens
            .forward(input_ids)
            .map_err(map_nn)?
            .mul_scalar(embed_scale)?;
        let ple_all = match self.ple_embed.as_ref() {
            Some(pe) => Some(pe.forward(input_ids).map_err(map_nn)?.reshape([
                bs,
                seq_len,
                self.layers.len(),
                self.cfg.hidden_size_per_layer_input,
            ])?),
            None => None,
        };

        let mut kv_bank: Vec<Option<(Variable<B>, Variable<B>)>> =
            Vec::with_capacity(self.layers.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            let ple_l = match ple_all.as_ref() {
                Some(pa) => Some(pa.narrow(2, idx, 1)?.squeeze(Some(2))?),
                None => None,
            };
            h = layer.forward(&self.ops, &h, &mut kv_bank, ple_l.as_ref())?;
        }
        let h_final = rms_norm(&h, Some(&self.final_norm.var()), self.cfg.rms_norm_eps)?;
        let mut logits = self.lm_head.forward(&h_final).map_err(map_nn)?;
        if let Some(cap) = self.cfg.final_logit_softcapping
            && cap > 0.0
        {
            logits = logits.mul_scalar(1.0 / cap)?.tanh()?.mul_scalar(cap)?;
        }
        Ok(logits)
    }

    /// Computes mean Cross-Entropy loss over `input_ids: [B, S]` and `targets: [B, S]` (`I32`).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward_loss(&self, input_ids: &Tensor<B>, targets: &Tensor<B>) -> Result<Variable<B>> {
        let logits = self.forward_logits(input_ids)?;
        let (bs, s, v) = (logits.dims()[0], logits.dims()[1], logits.dims()[2]);
        let flat_logits = logits.reshape([bs * s, v])?;
        let flat_targets = targets.reshape([bs * s])?;
        Ok(flat_logits.cross_entropy_logits(&flat_targets)?)
    }

    /// Returns all trainable parameters keyed by deterministic canonical names.
    #[must_use]
    pub fn named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        self.embed_tokens.named_parameters("embed_tokens", &mut out);
        if let Some(ref pe) = self.ple_embed {
            pe.named_parameters("ple_embed", &mut out);
        }
        for (i, layer) in self.layers.iter().enumerate() {
            layer.named_parameters_into(&format!("layers.{i}"), &mut out);
        }
        out.insert("final_norm".to_owned(), self.final_norm.clone());
        self.lm_head.named_parameters("lm_head", &mut out);
        out
    }
}

/// Configuration for the trainable Gemma 4 VisionTower (`2D Axial RoPE` + `ClippedLinear` +
/// `SpatialAvgPool` + `Projector`).
#[derive(Debug, Clone)]
pub struct Gemma4VisionTrainConfig {
    /// Raw patch vector dimension (`patch_size * patch_size * 3`).
    pub patch_dim: usize,
    /// Vision hidden width.
    pub hidden_size: usize,
    /// Number of attention heads (`hidden_size % num_heads == 0`, `head_dim % 4 == 0`).
    pub num_heads: usize,
    /// MLP intermediate width.
    pub intermediate_size: usize,
    /// Number of encoder layers.
    pub num_layers: usize,
    /// Spatial pooling kernel factor (`2` merges 2x2 patch neighborhoods).
    pub spatial_pool: usize,
    /// Projected LLM embedding dimension.
    pub llm_hidden_size: usize,
    /// Input/output clamp threshold for `ClippedLinear` (`min = -clip, max = clip`).
    pub clip_bound: f32,
    /// 2D Axial RoPE base frequency (`100.0`).
    pub rope_theta: f32,
}

#[derive(Debug)]
struct Gemma4VisionBlock<B: PrimBackend + TrainBackend> {
    norm1: Parameter<B>,
    norm2: Parameter<B>,
    q_proj: PolicyLinear<B>,
    k_proj: PolicyLinear<B>,
    v_proj: PolicyLinear<B>,
    o_proj: PolicyLinear<B>,
    fc1: PolicyLinear<B>,
    fc2: PolicyLinear<B>,
}

/// Trainable Gemma 4 VisionTower with `2D Axial RoPE`, `ClippedLinear`, `SpatialAvgPool`, and
/// per-submodule [`SubmodulePolicy`].
#[derive(Debug)]
pub struct Gemma4VisionTrainTower<B: PrimBackend + TrainBackend> {
    cfg: Gemma4VisionTrainConfig,
    encoder_policy: SubmodulePolicy,
    ops: Arc<SharedGemma4BwdOps<B>>,
    patch_embed: PolicyLinear<B>,
    blocks: Vec<Gemma4VisionBlock<B>>,
    projector: PolicyLinear<B>,
}

impl<B: PrimBackend + TrainBackend> Gemma4VisionTrainTower<B> {
    /// Constructs a trainable [`Gemma4VisionTrainTower`].
    ///
    /// # Errors
    /// Propagates kernel loading or allocation errors.
    pub fn new(
        dev: &Device<B>,
        cfg: Gemma4VisionTrainConfig,
        encoder_policy: SubmodulePolicy,
        projector_policy: SubmodulePolicy,
        lora_rank: usize,
        lora_alpha: f32,
    ) -> Result<Self> {
        if cfg.hidden_size == 0
            || cfg.num_heads == 0
            || !cfg.hidden_size.is_multiple_of(cfg.num_heads)
            || !(cfg.hidden_size / cfg.num_heads).is_multiple_of(4)
            || !cfg.clip_bound.is_finite()
            || cfg.clip_bound < 0.0
        {
            return Err(LmTrainError::Config(
                "Gemma4VisionTrainConfig invalid hidden_size/num_heads/clip_bound".to_owned(),
            ));
        }
        let ops = Arc::new(dev.backend().load_gemma4_bwd_ops()?);
        let mk_lin = |name: String,
                      in_f: usize,
                      out_f: usize,
                      pol: SubmodulePolicy|
         -> Result<PolicyLinear<B>> {
            PolicyLinear::new(
                dev, name, in_f, out_f, false, pol, lora_rank, lora_alpha, 4, 32,
            )
        };
        let patch_embed = mk_lin(
            "vision.patch_embed".to_owned(),
            cfg.patch_dim,
            cfg.hidden_size,
            encoder_policy,
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Gemma4VisionBlock {
                norm1: Parameter::new(Tensor::ones(
                    dev,
                    [cfg.hidden_size],
                    tensa_core::DType::F32,
                )?),
                norm2: Parameter::new(Tensor::ones(
                    dev,
                    [cfg.hidden_size],
                    tensa_core::DType::F32,
                )?),
                q_proj: mk_lin(
                    format!("vision.blocks.{i}.q_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size,
                    encoder_policy,
                )?,
                k_proj: mk_lin(
                    format!("vision.blocks.{i}.k_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size,
                    encoder_policy,
                )?,
                v_proj: mk_lin(
                    format!("vision.blocks.{i}.v_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size,
                    encoder_policy,
                )?,
                o_proj: mk_lin(
                    format!("vision.blocks.{i}.o_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size,
                    encoder_policy,
                )?,
                fc1: mk_lin(
                    format!("vision.blocks.{i}.fc1"),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    encoder_policy,
                )?,
                fc2: mk_lin(
                    format!("vision.blocks.{i}.fc2"),
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    encoder_policy,
                )?,
            });
        }
        let projector = mk_lin(
            "vision.projector".to_owned(),
            cfg.hidden_size,
            cfg.llm_hidden_size,
            projector_policy,
        )?;
        Ok(Self {
            cfg,
            encoder_policy,
            ops,
            patch_embed,
            blocks,
            projector,
        })
    }

    fn clipped_linear(&self, lin: &PolicyLinear<B>, x: &Variable<B>) -> Result<Variable<B>> {
        let c = self.cfg.clip_bound;
        let xc = clamp_act(Arc::clone(&self.ops), x, -c, c)?;
        let y = lin.forward(&xc)?;
        Ok(clamp_act(Arc::clone(&self.ops), &y, -c, c)?)
    }

    /// Encodes `patches: [B, N_patches, patch_dim]` with patch coordinates `pos_x, pos_y:
    /// [N_patches]` into pooled LLM embeddings `[B, N_pooled, llm_hidden_size]`.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn forward(
        &self,
        patches: &Variable<B>,
        pos_x: &Tensor<B>,
        pos_y: &Tensor<B>,
    ) -> Result<Variable<B>> {
        let (bs, np, _) = (patches.dims()[0], patches.dims()[1], patches.dims()[2]);
        let nh = self.cfg.num_heads;
        let hd = self.cfg.hidden_size / nh;
        let mut h = self.clipped_linear(&self.patch_embed, patches)?;
        let scale = (hd as f32).sqrt().recip();

        for blk in &self.blocks {
            let n1 = rms_norm(&h, Some(&blk.norm1.var()), 1e-6)?;
            let q = self
                .clipped_linear(&blk.q_proj, &n1)?
                .reshape([bs, np, nh, hd])?
                .transpose(1, 2)?;
            let k = self
                .clipped_linear(&blk.k_proj, &n1)?
                .reshape([bs, np, nh, hd])?
                .transpose(1, 2)?;
            let v = self
                .clipped_linear(&blk.v_proj, &n1)?
                .reshape([bs, np, nh, hd])?
                .transpose(1, 2)?;
            let q_rot =
                axial_rope_2d(Arc::clone(&self.ops), &q, pos_x, pos_y, self.cfg.rope_theta)?;
            let k_rot =
                axial_rope_2d(Arc::clone(&self.ops), &k, pos_x, pos_y, self.cfg.rope_theta)?;
            let attn = sdpa_general(&q_rot, &k_rot, &v, None, false, Some(scale))?
                .transpose(1, 2)?
                .reshape([bs, np, self.cfg.hidden_size])?;
            h = h.add(&self.clipped_linear(&blk.o_proj, &attn)?)?;

            let n2 = rms_norm(&h, Some(&blk.norm2.var()), 1e-6)?;
            let ff = self.clipped_linear(&blk.fc1, &n2)?.gelu()?;
            h = h.add(&self.clipped_linear(&blk.fc2, &ff)?)?;
        }

        // Spatial average pooling over `spatial_pool` contiguous patches
        let sp = self.cfg.spatial_pool.max(1);
        let pooled = if sp > 1 && np.is_multiple_of(sp) {
            h.reshape([bs, np / sp, sp, self.cfg.hidden_size])?
                .mean_dim(2, false)?
        } else {
            h
        };
        self.projector.forward(&pooled)
    }

    /// Collects all trainable leaf variables across the vision tower & projector.
    #[must_use]
    pub fn trainable_params(&self) -> Vec<NamedTrainableParam<B>> {
        let mut out = Vec::new();
        self.patch_embed.collect_params(1.0, &mut out);
        let train_norms = matches!(
            self.encoder_policy,
            SubmodulePolicy::Full | SubmodulePolicy::Qat
        );
        for (i, b) in self.blocks.iter().enumerate() {
            if train_norms {
                out.push(NamedTrainableParam {
                    name: format!("vision.blocks.{i}.norm1"),
                    var: b.norm1.var(),
                    lr_scale: 1.0,
                    apply_weight_decay: false,
                });
                out.push(NamedTrainableParam {
                    name: format!("vision.blocks.{i}.norm2"),
                    var: b.norm2.var(),
                    lr_scale: 1.0,
                    apply_weight_decay: false,
                });
            }
            b.q_proj.collect_params(1.0, &mut out);
            b.k_proj.collect_params(1.0, &mut out);
            b.v_proj.collect_params(1.0, &mut out);
            b.o_proj.collect_params(1.0, &mut out);
            b.fc1.collect_params(1.0, &mut out);
            b.fc2.collect_params(1.0, &mut out);
        }
        self.projector.collect_params(1.0, &mut out);
        out
    }
}
