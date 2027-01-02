//! Differentiable Multimodal Causal LM Decoder for VLM SFT (`vlm_decoder.rs`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::{
    Fp8LinearStats, Variable, is_grad_enabled, pool_grid::embedding, rms_norm,
    rope_half_split_bshd, sdpa_general, swiglu,
};
use tensa_core::{DType, DeviceKind};
use tensa_graph::checkpoint;
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    NamedOptimParam, map_ag, map_t,
    vlm_data::VlmImageSpan,
    vlm_linear::VlmLinear,
    vlm_policy::{LlmTrainPolicy, VlmSubmoduleConfig},
};
use crate::{
    config::{CausalLmConfig, CausalLmFamily},
    error::{LmTrainError, Result},
    fp8_delayed::TrainPrecision,
};

#[derive(Debug, Clone)]
struct VlmDecoderLayer<B: PrimBackend> {
    input_layernorm: Parameter<B>,
    q_proj: VlmLinear<B>,
    k_proj: VlmLinear<B>,
    v_proj: VlmLinear<B>,
    o_proj: VlmLinear<B>,
    q_norm: Option<Parameter<B>>,
    k_norm: Option<Parameter<B>>,
    post_attention_layernorm: Parameter<B>,
    gate_proj: VlmLinear<B>,
    up_proj: VlmLinear<B>,
    down_proj: VlmLinear<B>,
}

/// Full-depth differentiable VLM Causal LM decoder supporting `Bf16`, `Q4`/`Q8` QLoRA,
/// `Fp8Delayed`, Group-STE QAT, and differentiable image-span embedding splicing.
#[derive(Debug)]
pub(super) struct VlmTextDecoder<B: PrimBackend + TrainBackend> {
    cfg: CausalLmConfig,
    embed_tokens: Parameter<B>,
    lm_head_untied: Option<VlmLinear<B>>,
    layers: Vec<VlmDecoderLayer<B>>,
    final_norm: Parameter<B>,
    rope_cos_f32: Tensor<B>,
    rope_sin_f32: Tensor<B>,
    grad_checkpoint: Arc<AtomicBool>,
}

impl<B: PrimBackend + TrainBackend> VlmTextDecoder<B> {
    pub(super) fn new(
        dev: &Device<B>,
        cfg: CausalLmConfig,
        submodules: &VlmSubmoduleConfig,
        precision: TrainPrecision,
    ) -> Result<Self> {
        let llm_policy = submodules.llm_policy;
        let train_base = matches!(
            llm_policy,
            LlmTrainPolicy::Full | LlmTrainPolicy::Fp8Delayed { .. }
        ) && !matches!(
            precision,
            TrainPrecision::Q4 { .. }
                | TrainPrecision::Q8 { .. }
                | TrainPrecision::DynamicQ4 { .. }
        );
        let d = cfg.hidden_size;
        let v = cfg.vocab_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let emb_scale = (1.0 / (d.max(1) as f32)).sqrt() * 0.5;
        let emb_t = Tensor::randn(dev, [v, d])
            .map_err(map_t)?
            .mul_scalar(emb_scale)
            .map_err(map_t)?;
        let embed_tokens = Parameter::with_requires_grad(emb_t, train_base);

        // `first_last_bf16` guard: `lm_head` NEVER runs in FP8.
        let lm_head_untied = if cfg.tie_word_embeddings {
            None
        } else {
            Some(VlmLinear::new(
                dev,
                "lm_head".to_owned(),
                d,
                v,
                false,
                llm_policy,
                precision,
                submodules.qat_bits,
                submodules.qat_group_size,
                false,
            )?)
        };

        let mk_ones = |n: usize| -> Result<Parameter<B>> {
            Ok(Parameter::with_requires_grad(
                Tensor::ones(dev, [n], DType::F32).map_err(map_t)?,
                train_base,
            ))
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let pfx = format!("model.layers.{l}");
            layers.push(VlmDecoderLayer {
                input_layernorm: mk_ones(d)?,
                q_proj: VlmLinear::new(
                    dev,
                    format!("{pfx}.self_attn.q_proj"),
                    d,
                    q_dim,
                    cfg.attention_bias,
                    llm_policy,
                    precision,
                    submodules.qat_bits,
                    submodules.qat_group_size,
                    true,
                )?,
                k_proj: VlmLinear::new(
                    dev,
                    format!("{pfx}.self_attn.k_proj"),
                    d,
                    kv_dim,
                    cfg.attention_bias,
                    llm_policy,
                    precision,
                    submodules.qat_bits,
                    submodules.qat_group_size,
                    true,
                )?,
                v_proj: VlmLinear::new(
                    dev,
                    format!("{pfx}.self_attn.v_proj"),
                    d,
                    kv_dim,
                    cfg.attention_bias,
                    llm_policy,
                    precision,
                    submodules.qat_bits,
                    submodules.qat_group_size,
                    true,
                )?,
                o_proj: VlmLinear::new(
                    dev,
                    format!("{pfx}.self_attn.o_proj"),
                    q_dim,
                    d,
                    false,
                    llm_policy,
                    precision,
                    submodules.qat_bits,
                    submodules.qat_group_size,
                    true,
                )?,
                q_norm: cfg.has_qk_norm.then(|| mk_ones(cfg.head_dim)).transpose()?,
                k_norm: cfg.has_qk_norm.then(|| mk_ones(cfg.head_dim)).transpose()?,
                post_attention_layernorm: mk_ones(d)?,
                gate_proj: VlmLinear::new(
                    dev,
                    format!("{pfx}.mlp.gate_proj"),
                    d,
                    inter,
                    false,
                    llm_policy,
                    precision,
                    submodules.qat_bits,
                    submodules.qat_group_size,
                    true,
                )?,
                up_proj: VlmLinear::new(
                    dev,
                    format!("{pfx}.mlp.up_proj"),
                    d,
                    inter,
                    false,
                    llm_policy,
                    precision,
                    submodules.qat_bits,
                    submodules.qat_group_size,
                    true,
                )?,
                down_proj: VlmLinear::new(
                    dev,
                    format!("{pfx}.mlp.down_proj"),
                    inter,
                    d,
                    false,
                    llm_policy,
                    precision,
                    submodules.qat_bits,
                    submodules.qat_group_size,
                    true,
                )?,
            });
        }

        let final_norm = mk_ones(d)?;
        let init_rope_len = cfg.max_position_embeddings.clamp(64, 4096);
        let (rope_cos_f32, rope_sin_f32) =
            build_rope_cos_sin(dev, init_rope_len, cfg.head_dim, cfg.rope_theta)?;

        Ok(Self {
            cfg,
            embed_tokens,
            lm_head_untied,
            layers,
            final_norm,
            rope_cos_f32,
            rope_sin_f32,
            grad_checkpoint: Arc::new(AtomicBool::new(false)),
        })
    }

    pub(super) fn set_qat_active(&self, active: bool) {
        if let Some(ref head) = self.lm_head_untied {
            head.set_qat_active(active);
        }
        for blk in &self.layers {
            blk.q_proj.set_qat_active(active);
            blk.k_proj.set_qat_active(active);
            blk.v_proj.set_qat_active(active);
            blk.o_proj.set_qat_active(active);
            blk.gate_proj.set_qat_active(active);
            blk.up_proj.set_qat_active(active);
            blk.down_proj.set_qat_active(active);
        }
    }

    pub(super) fn set_grad_checkpoint(&self, enabled: bool) {
        self.grad_checkpoint.store(enabled, Ordering::Relaxed);
    }

    pub(super) fn fp8_stats(&self) -> Fp8LinearStats {
        let mut acc = Fp8LinearStats::default();
        for blk in &self.layers {
            blk.q_proj.accumulate_fp8_stats(&mut acc);
            blk.k_proj.accumulate_fp8_stats(&mut acc);
            blk.v_proj.accumulate_fp8_stats(&mut acc);
            blk.o_proj.accumulate_fp8_stats(&mut acc);
            blk.gate_proj.accumulate_fp8_stats(&mut acc);
            blk.up_proj.accumulate_fp8_stats(&mut acc);
            blk.down_proj.accumulate_fp8_stats(&mut acc);
        }
        acc
    }

    /// Runs the full multimodal causal forward pass splicing `image_embeds[k]` (`[1, N_k, D]`)
    /// at `spans[k]` inside `input_ids`, returning `[seq_len, vocab_size]` logits.
    pub(super) fn forward_with_images(
        &self,
        input_ids: &[u32],
        image_embeds: &[Variable<B>],
        spans: &[VlmImageSpan],
        mrope_positions: &[Vec<i32>; 3],
    ) -> Result<Variable<B>> {
        if image_embeds.len() != spans.len() {
            return Err(LmTrainError::InvalidInput(format!(
                "image_embeds len ({}) != image_spans len ({})",
                image_embeds.len(),
                spans.len()
            )));
        }
        let dev = self.embed_tokens.data().device().clone();
        let seq_len = input_ids.len();
        let ids_i32: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
        let ids_t = Tensor::from_slice_i32(&dev, &ids_i32, [1, seq_len]).map_err(map_t)?;
        let emb_w = self.embed_tokens.var();
        let mut text_emb = embedding(&ids_t, &emb_w).map_err(map_ag)?; // [1, S, D]

        // Apply Gemma embed scaling when applicable.
        let embed_scale = self.cfg.embed_scale();
        if (embed_scale - 1.0).abs() > 1e-6 {
            text_emb = text_emb.mul_scalar(embed_scale).map_err(map_ag)?;
        }

        // Differentiable splice of projected visual tokens into text embeddings along dim 1.
        let mut h = if spans.is_empty() {
            text_emb
        } else {
            let mut pieces: Vec<Variable<B>> = Vec::with_capacity(spans.len() * 2 + 1);
            let mut cursor = 0_usize;
            for (span, vis_emb) in spans.iter().zip(image_embeds) {
                if span.start_token < cursor
                    || span.start_token.saturating_add(span.num_tokens) > seq_len
                {
                    return Err(LmTrainError::InvalidInput(format!(
                        "invalid VlmImageSpan [{}, +{}) for seq_len={seq_len}",
                        span.start_token, span.num_tokens
                    )));
                }
                if vis_emb.dims().len() != 3 || vis_emb.dims()[1] != span.num_tokens {
                    return Err(LmTrainError::InvalidInput(format!(
                        "vision embedding shape {:?} does not match span num_tokens={}",
                        vis_emb.dims(),
                        span.num_tokens
                    )));
                }
                if span.start_token > cursor {
                    pieces.push(
                        text_emb
                            .narrow(1, cursor, span.start_token - cursor)
                            .map_err(map_ag)?,
                    );
                }
                let vis_cast = if vis_emb.dtype() != text_emb.dtype() {
                    vis_emb.to_dtype(text_emb.dtype()).map_err(map_ag)?
                } else {
                    vis_emb.clone()
                };
                pieces.push(vis_cast);
                cursor = span.start_token + span.num_tokens;
            }
            if cursor < seq_len {
                pieces.push(
                    text_emb
                        .narrow(1, cursor, seq_len - cursor)
                        .map_err(map_ag)?,
                );
            }
            let refs: Vec<&Variable<B>> = pieces.iter().collect();
            Variable::cat(&refs, 1).map_err(map_ag)?
        };

        let use_bf16 = dev.backend().caps().kind != DeviceKind::Cpu;
        if use_bf16 && h.dtype() != DType::BF16 {
            h = h.to_dtype(DType::BF16).map_err(map_ag)?;
        }

        let (cos, sin) = self.rope_for_positions(&dev, mrope_positions)?;
        for blk in &self.layers {
            h = self.run_layer(blk, &h, &cos, &sin)?;
        }

        let normed =
            rms_norm(&h, Some(&self.final_norm.var()), self.cfg.rms_norm_eps).map_err(map_ag)?;
        let normed_2d = normed
            .reshape([seq_len, self.cfg.hidden_size])
            .map_err(map_ag)?;

        let logits = if let Some(ref head) = self.lm_head_untied {
            head.forward(&normed_2d)?
        } else {
            let w_head = if emb_w.dtype() != normed_2d.dtype() {
                emb_w.to_dtype(normed_2d.dtype()).map_err(map_ag)?
            } else {
                emb_w
            };
            normed_2d.linear(&w_head, None).map_err(map_ag)?
        };

        if let Some(softcap) = self.cfg.final_logit_softcapping
            && softcap > 0.0
        {
            logits
                .mul_scalar(1.0 / softcap)
                .map_err(map_ag)?
                .tanh()
                .map_err(map_ag)?
                .mul_scalar(softcap)
                .map_err(map_ag)
        } else {
            Ok(logits)
        }
    }

    fn rope_for_positions(
        &self,
        dev: &Device<B>,
        mrope_positions: &[Vec<i32>; 3],
    ) -> Result<(Tensor<B>, Tensor<B>)> {
        // Use 3D mRoPE temporal/spatial position IDs (averaging/interleaving across the 3 axes
        // when non-uniform, or fast cached slice for 1D text positions).
        let seq_len = mrope_positions[0].len();
        let is_monotonic_1d = mrope_positions[0]
            .iter()
            .enumerate()
            .all(|(i, &p)| p == i as i32)
            && mrope_positions[0] == mrope_positions[1]
            && mrope_positions[0] == mrope_positions[2];
        if is_monotonic_1d && seq_len <= self.rope_cos_f32.dims()[0] {
            return Ok((
                self.rope_cos_f32.narrow(0, 0, seq_len).map_err(map_t)?,
                self.rope_sin_f32.narrow(0, 0, seq_len).map_err(map_t)?,
            ));
        }

        // Build 3D mRoPE cos/sin table splitting `half_dim` across (t, h, w) sections
        // matching Qwen2.5-VL / Qwen3-VL multi-axis rotary allocation.
        let half = self.cfg.head_dim / 2;
        let sec_t = half / 3;
        let sec_h = half / 3;
        let inv_freqs: Vec<f64> = (0..half)
            .map(|i| {
                1.0 / self
                    .cfg
                    .rope_theta
                    .powf((2 * i) as f64 / (self.cfg.head_dim as f64))
            })
            .collect();
        let mut cos_vals = Vec::with_capacity(seq_len * half);
        let mut sin_vals = Vec::with_capacity(seq_len * half);
        for s in 0..seq_len {
            let pt = f64::from(mrope_positions[0][s]);
            let ph = f64::from(mrope_positions[1][s]);
            let pw = f64::from(mrope_positions[2][s]);
            for (i, &inv) in inv_freqs.iter().enumerate() {
                let pos = if i < sec_t {
                    pt
                } else if i < sec_t + sec_h {
                    ph
                } else {
                    pw
                };
                let ang = pos * inv;
                cos_vals.push(ang.cos() as f32);
                sin_vals.push(ang.sin() as f32);
            }
        }
        let cos = Tensor::from_slice_f32(dev, &cos_vals, [seq_len, half]).map_err(map_t)?;
        let sin = Tensor::from_slice_f32(dev, &sin_vals, [seq_len, half]).map_err(map_t)?;
        Ok((cos, sin))
    }

    fn run_layer(
        &self,
        blk: &VlmDecoderLayer<B>,
        h: &Variable<B>,
        cos: &Tensor<B>,
        sin: &Tensor<B>,
    ) -> Result<Variable<B>> {
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let is_geglu = matches!(
            self.cfg.family,
            CausalLmFamily::Gemma
                | CausalLmFamily::Gemma2
                | CausalLmFamily::Gemma3
                | CausalLmFamily::Gemma4
        );
        let scale = self.cfg.query_pre_attn_scalar.map(|s| s.sqrt().recip());

        if self.grad_checkpoint.load(Ordering::Relaxed) && is_grad_enabled() {
            let mut vars: Vec<Variable<B>> = Vec::with_capacity(32);
            vars.push(h.clone());
            vars.push(blk.input_layernorm.var());
            let q_spec = blk.q_proj.push_checkpoint_vars(&mut vars);
            let k_spec = blk.k_proj.push_checkpoint_vars(&mut vars);
            let v_spec = blk.v_proj.push_checkpoint_vars(&mut vars);
            let has_qn = if let Some(ref qn) = blk.q_norm {
                vars.push(qn.var());
                true
            } else {
                false
            };
            let has_kn = if let Some(ref kn) = blk.k_norm {
                vars.push(kn.var());
                true
            } else {
                false
            };
            let o_spec = blk.o_proj.push_checkpoint_vars(&mut vars);
            vars.push(blk.post_attention_layernorm.var());
            let gate_spec = blk.gate_proj.push_checkpoint_vars(&mut vars);
            let up_spec = blk.up_proj.push_checkpoint_vars(&mut vars);
            let down_spec = blk.down_proj.push_checkpoint_vars(&mut vars);
            let cos_c = cos.clone();
            let sin_c = sin.clone();
            let refs: Vec<&Variable<B>> = vars.iter().collect();

            return checkpoint(&refs, move |ins| {
                let x = &ins[0];
                let (b, s) = (x.dims()[0], x.dims()[1]);
                let norm1 = rms_norm(x, Some(&ins[1]), eps)?;
                let mut cur = 2_usize;
                let mut q = q_spec
                    .forward_from_slice(&norm1, ins, &mut cur)?
                    .reshape([b, s, hq, hd])?;
                let mut k_raw = k_spec
                    .forward_from_slice(&norm1, ins, &mut cur)?
                    .reshape([b, s, hkv, hd])?;
                let v_raw = v_spec
                    .forward_from_slice(&norm1, ins, &mut cur)?
                    .reshape([b, s, hkv, hd])?;
                if has_qn {
                    q = rms_norm(&q, Some(&ins[cur]), eps)?;
                    cur += 1;
                }
                if has_kn {
                    k_raw = rms_norm(&k_raw, Some(&ins[cur]), eps)?;
                    cur += 1;
                }
                let q_bhsd = rope_half_split_bshd(&q, &cos_c, &sin_c)?.permute(&[0, 2, 1, 3])?;
                let k_bhsd =
                    rope_half_split_bshd(&k_raw, &cos_c, &sin_c)?.permute(&[0, 2, 1, 3])?;
                let v_bhsd = v_raw.permute(&[0, 2, 1, 3])?;
                let ctx = sdpa_general(&q_bhsd, &k_bhsd, &v_bhsd, None, true, scale)?
                    .permute(&[0, 2, 1, 3])?
                    .reshape([b, s, hq * hd])?;
                let h_mid = x.add(&o_spec.forward_from_slice(&ctx, ins, &mut cur)?)?;
                let norm2 = rms_norm(&h_mid, Some(&ins[cur]), eps)?;
                cur += 1;
                let gate = gate_spec.forward_from_slice(&norm2, ins, &mut cur)?;
                let up = up_spec.forward_from_slice(&norm2, ins, &mut cur)?;
                let act = if is_geglu {
                    gate.gelu()?.mul(&up)?
                } else {
                    swiglu(&gate, &up)?
                };
                h_mid.add(&down_spec.forward_from_slice(&act, ins, &mut cur)?)
            })
            .map_err(|e| LmTrainError::Config(e.to_string()));
        }

        run_layer_body(blk, h, cos, sin, hq, hkv, hd, eps, is_geglu, scale).map_err(map_ag)
    }

    pub(super) fn collect_optim_params(&self, lr_scale: f32, out: &mut Vec<NamedOptimParam<B>>) {
        if self.embed_tokens.requires_grad() {
            out.push(NamedOptimParam {
                name: "model.embed_tokens.weight".to_owned(),
                param: self.embed_tokens.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref head) = self.lm_head_untied {
            head.collect_optim_params(lr_scale, out);
        }
        for (l, blk) in self.layers.iter().enumerate() {
            let pfx = format!("model.layers.{l}");
            if blk.input_layernorm.requires_grad() {
                out.push(NamedOptimParam {
                    name: format!("{pfx}.input_layernorm.weight"),
                    param: blk.input_layernorm.clone(),
                    lr_scale,
                    apply_weight_decay: false,
                });
            }
            blk.q_proj.collect_optim_params(lr_scale, out);
            blk.k_proj.collect_optim_params(lr_scale, out);
            blk.v_proj.collect_optim_params(lr_scale, out);
            blk.o_proj.collect_optim_params(lr_scale, out);
            if let Some(ref qn) = blk.q_norm
                && qn.requires_grad()
            {
                out.push(NamedOptimParam {
                    name: format!("{pfx}.self_attn.q_norm.weight"),
                    param: qn.clone(),
                    lr_scale,
                    apply_weight_decay: false,
                });
            }
            if let Some(ref kn) = blk.k_norm
                && kn.requires_grad()
            {
                out.push(NamedOptimParam {
                    name: format!("{pfx}.self_attn.k_norm.weight"),
                    param: kn.clone(),
                    lr_scale,
                    apply_weight_decay: false,
                });
            }
            if blk.post_attention_layernorm.requires_grad() {
                out.push(NamedOptimParam {
                    name: format!("{pfx}.post_attention_layernorm.weight"),
                    param: blk.post_attention_layernorm.clone(),
                    lr_scale,
                    apply_weight_decay: false,
                });
            }
            blk.gate_proj.collect_optim_params(lr_scale, out);
            blk.up_proj.collect_optim_params(lr_scale, out);
            blk.down_proj.collect_optim_params(lr_scale, out);
        }
        if self.final_norm.requires_grad() {
            out.push(NamedOptimParam {
                name: "model.norm.weight".to_owned(),
                param: self.final_norm.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
    }

    pub(super) fn collect_all_parameters(&self, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(
            "model.embed_tokens.weight".to_owned(),
            self.embed_tokens.clone(),
        );
        if let Some(ref head) = self.lm_head_untied {
            head.collect_all_parameters(out);
        }
        for (l, blk) in self.layers.iter().enumerate() {
            let pfx = format!("model.layers.{l}");
            out.insert(
                format!("{pfx}.input_layernorm.weight"),
                blk.input_layernorm.clone(),
            );
            blk.q_proj.collect_all_parameters(out);
            blk.k_proj.collect_all_parameters(out);
            blk.v_proj.collect_all_parameters(out);
            blk.o_proj.collect_all_parameters(out);
            if let Some(ref qn) = blk.q_norm {
                out.insert(format!("{pfx}.self_attn.q_norm.weight"), qn.clone());
            }
            if let Some(ref kn) = blk.k_norm {
                out.insert(format!("{pfx}.self_attn.k_norm.weight"), kn.clone());
            }
            out.insert(
                format!("{pfx}.post_attention_layernorm.weight"),
                blk.post_attention_layernorm.clone(),
            );
            blk.gate_proj.collect_all_parameters(out);
            blk.up_proj.collect_all_parameters(out);
            blk.down_proj.collect_all_parameters(out);
        }
        out.insert("model.norm.weight".to_owned(), self.final_norm.clone());
    }
}

#[allow(clippy::too_many_arguments)]
fn run_layer_body<B: PrimBackend + TrainBackend>(
    blk: &VlmDecoderLayer<B>,
    h: &Variable<B>,
    cos: &Tensor<B>,
    sin: &Tensor<B>,
    hq: usize,
    hkv: usize,
    hd: usize,
    eps: f32,
    is_geglu: bool,
    scale: Option<f32>,
) -> tensa_autograd::Result<Variable<B>> {
    let map_err = |e: LmTrainError| tensa_autograd::AutogradError::InvalidGrad(e.to_string());
    let (b, s) = (h.dims()[0], h.dims()[1]);
    let norm1 = rms_norm(h, Some(&blk.input_layernorm.var()), eps)?;
    let q = blk
        .q_proj
        .forward(&norm1)
        .map_err(map_err)?
        .reshape([b, s, hq, hd])?;
    let k_raw = blk
        .k_proj
        .forward(&norm1)
        .map_err(map_err)?
        .reshape([b, s, hkv, hd])?;
    let v_raw = blk
        .v_proj
        .forward(&norm1)
        .map_err(map_err)?
        .reshape([b, s, hkv, hd])?;

    let q = if let Some(ref qn) = blk.q_norm {
        rms_norm(&q, Some(&qn.var()), eps)?
    } else {
        q
    };
    let k_raw = if let Some(ref kn) = blk.k_norm {
        rms_norm(&k_raw, Some(&kn.var()), eps)?
    } else {
        k_raw
    };

    let q_bhsd = rope_half_split_bshd(&q, cos, sin)?.permute(&[0, 2, 1, 3])?;
    let k_bhsd = rope_half_split_bshd(&k_raw, cos, sin)?.permute(&[0, 2, 1, 3])?;
    let v_bhsd = v_raw.permute(&[0, 2, 1, 3])?;

    let ctx = sdpa_general(&q_bhsd, &k_bhsd, &v_bhsd, None, true, scale)?
        .permute(&[0, 2, 1, 3])?
        .reshape([b, s, hq * hd])?;
    let attn_out = blk.o_proj.forward(&ctx).map_err(map_err)?;
    let h_mid = h.add(&attn_out)?;

    let norm2 = rms_norm(&h_mid, Some(&blk.post_attention_layernorm.var()), eps)?;
    let gate = blk.gate_proj.forward(&norm2).map_err(map_err)?;
    let up = blk.up_proj.forward(&norm2).map_err(map_err)?;
    let act = if is_geglu {
        gate.gelu()?.mul(&up)?
    } else {
        swiglu(&gate, &up)?
    };
    let mlp = blk.down_proj.forward(&act).map_err(map_err)?;
    h_mid.add(&mlp)
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn build_rope_cos_sin<B: PrimBackend>(
    dev: &Device<B>,
    seq_len: usize,
    head_dim: usize,
    rope_theta: f64,
) -> Result<(Tensor<B>, Tensor<B>)> {
    let half = head_dim / 2;
    let inv_freqs: Vec<f64> = (0..half)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();
    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);
    for pos in 0..seq_len {
        let p = pos as f64;
        for &inv in &inv_freqs {
            let ang = p * inv;
            cos_vals.push(ang.cos() as f32);
            sin_vals.push(ang.sin() as f32);
        }
    }
    let cos = Tensor::from_slice_f32(dev, &cos_vals, [seq_len, half]).map_err(map_t)?;
    let sin = Tensor::from_slice_f32(dev, &sin_vals, [seq_len, half]).map_err(map_t)?;
    Ok((cos, sin))
}
