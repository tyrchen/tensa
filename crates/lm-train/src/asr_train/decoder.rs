//! Full-depth causal Qwen3 multimodal decoder for `AuT` ASR with `<|audio_pad|>` feature
//! injection, tied `embed_tokens` + `lm_head`, and per-submodule delayed STE-QAT.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::{
    FusedGroupQatSteFn, Variable, is_grad_enabled, pool_grid::embedding, rms_norm,
    rope_half_split_bshd, sdpa_general, swiglu,
};
use tensa_core::{DType, DeviceKind};
use tensa_graph::checkpoint;
use tensa_nn::Parameter;
use tensa_ops::{QatScheme, SharedQatOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{audio::MultimodalSequence, map_ag, map_t, spec::AutAsrModelSpec};
use crate::{
    error::{LmTrainError, Result},
    multimodal::{MultimodalWrapperConfig, NamedOptimParam, PolicyLinear, PolicyLinearSpec},
    recipe_v2::SubmodulePolicy,
};

#[derive(Debug, Clone)]
struct AutAsrDecoderLayer<B: PrimBackend> {
    input_layernorm: Parameter<B>,
    q_proj: PolicyLinear<B>,
    k_proj: PolicyLinear<B>,
    v_proj: PolicyLinear<B>,
    o_proj: PolicyLinear<B>,
    q_norm: Option<Parameter<B>>,
    k_norm: Option<Parameter<B>>,
    post_attention_layernorm: Parameter<B>,
    gate_proj: PolicyLinear<B>,
    up_proj: PolicyLinear<B>,
    down_proj: PolicyLinear<B>,
}

/// Full-depth causal Qwen3 text decoder for multimodal `AuT` ASR training.
///
/// Reuses `tensa-autograd` `rms_norm`, `rope_1d`, causal GQA `sdpa_general`, `swiglu`,
/// `FusedGroupQatSteFn`, and [`PolicyLinear`] with:
/// - Single shared `embed_tokens` [`Parameter`] when `tie_word_embeddings == true` (zero parameter
///   duplication, combined gradient flow from input embeddings and `lm_head`).
/// - Independent `embed_qat_bits` vs `llm_qat_bits` mixed-precision delayed STE-QAT.
/// - Differentiable `<|audio_pad|>` feature splicing along dim 1 with zero host sync.
#[derive(Debug)]
pub struct AutAsrTextDecoder<B: PrimBackend + TrainBackend> {
    spec: AutAsrModelSpec,
    llm_policy: SubmodulePolicy,
    embed_tokens: Parameter<B>,
    lm_head_untied: Option<PolicyLinear<B>>,
    embed_qat_bits: u32,
    llm_qat_bits: u32,
    qat_group_size: u32,
    embed_qat_ops: Option<Arc<SharedQatOps<B>>>,
    qat_active: Arc<AtomicBool>,
    grad_checkpoint: Arc<AtomicBool>,
    layers: Vec<AutAsrDecoderLayer<B>>,
    final_norm: Parameter<B>,
    rope_cos_f32: Tensor<B>,
    rope_sin_f32: Tensor<B>,
}

impl<B: PrimBackend + TrainBackend> AutAsrTextDecoder<B> {
    /// Initializes a full N-layer causal Qwen3 decoder governed by `wrapper_cfg.llm_policy` and
    /// independent `(embed_qat_bits, llm_qat_bits, qat_group_size)`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid dimensions or allocation errors.
    pub fn new(
        dev: &Device<B>,
        spec: AutAsrModelSpec,
        wrapper_cfg: &MultimodalWrapperConfig,
    ) -> Result<Self> {
        spec.validate()?;
        let policy = wrapper_cfg.llm_policy;
        let train_base = matches!(policy, SubmodulePolicy::Full | SubmodulePolicy::Qat);
        let d = spec.llm_hidden_size;
        let v = spec.llm_vocab_size;
        let q_dim = spec.llm_num_attention_heads * spec.llm_head_dim;
        let kv_dim = spec.llm_num_key_value_heads * spec.llm_head_dim;
        let inter = spec.llm_intermediate_size;
        let embed_qat_bits = wrapper_cfg.effective_embed_qat_bits();
        let llm_qat_bits = wrapper_cfg.effective_llm_qat_bits();
        let qat_group_size = wrapper_cfg.qat_group_size;

        let emb_scale = (1.0 / (d.max(1) as f32)).sqrt() * 0.5;
        let emb_t = Tensor::randn(dev, [v, d])
            .map_err(map_t)?
            .mul_scalar(emb_scale)
            .map_err(map_t)?;
        let embed_tokens = Parameter::with_requires_grad(emb_t, train_base);

        let lm_head_untied = if spec.tie_word_embeddings {
            None
        } else {
            Some(PolicyLinear::new(
                dev,
                "lm_head",
                d,
                v,
                false,
                policy,
                wrapper_cfg.adapter_rank,
                wrapper_cfg.adapter_alpha,
                embed_qat_bits,
                qat_group_size,
            )?)
        };

        let embed_qat_ops = if matches!(policy, SubmodulePolicy::Qat) && embed_qat_bits > 0 {
            Some(Arc::new(dev.backend().load_qat_ops()?))
        } else {
            None
        };

        let mk_ones = |n: usize| -> Result<Parameter<B>> {
            Ok(Parameter::with_requires_grad(
                Tensor::ones(dev, [n], DType::F32).map_err(map_t)?,
                train_base,
            ))
        };
        let mk_lin = |name: String, in_d: usize, out_d: usize| {
            PolicyLinear::new(
                dev,
                name,
                in_d,
                out_d,
                false,
                policy,
                wrapper_cfg.adapter_rank,
                wrapper_cfg.adapter_alpha,
                llm_qat_bits,
                qat_group_size,
            )
        };

        let mut layers = Vec::with_capacity(spec.llm_num_layers);
        for l in 0..spec.llm_num_layers {
            let pfx = format!("model.layers.{l}");
            layers.push(AutAsrDecoderLayer {
                input_layernorm: mk_ones(d)?,
                q_proj: mk_lin(format!("{pfx}.self_attn.q_proj"), d, q_dim)?,
                k_proj: mk_lin(format!("{pfx}.self_attn.k_proj"), d, kv_dim)?,
                v_proj: mk_lin(format!("{pfx}.self_attn.v_proj"), d, kv_dim)?,
                o_proj: mk_lin(format!("{pfx}.self_attn.o_proj"), q_dim, d)?,
                q_norm: spec
                    .llm_has_qk_norm
                    .then(|| mk_ones(spec.llm_head_dim))
                    .transpose()?,
                k_norm: spec
                    .llm_has_qk_norm
                    .then(|| mk_ones(spec.llm_head_dim))
                    .transpose()?,
                post_attention_layernorm: mk_ones(d)?,
                gate_proj: mk_lin(format!("{pfx}.mlp.gate_proj"), d, inter)?,
                up_proj: mk_lin(format!("{pfx}.mlp.up_proj"), d, inter)?,
                down_proj: mk_lin(format!("{pfx}.mlp.down_proj"), inter, d)?,
            });
        }
        let final_norm = mk_ones(d)?;

        let init_rope_len = spec.llm_max_position_embeddings.clamp(64, 4096);
        let (rope_cos_f32, rope_sin_f32) =
            build_rope_cos_sin(dev, init_rope_len, spec.llm_head_dim, spec.llm_rope_theta)?;

        Ok(Self {
            spec,
            llm_policy: policy,
            embed_tokens,
            lm_head_untied,
            embed_qat_bits,
            llm_qat_bits,
            qat_group_size,
            embed_qat_ops,
            qat_active: Arc::new(AtomicBool::new(true)),
            grad_checkpoint: Arc::new(AtomicBool::new(false)),
            layers,
            final_norm,
            rope_cos_f32,
            rope_sin_f32,
        })
    }

    /// Enables or disables per-layer activation gradient checkpointing across all decoder blocks.
    pub fn set_grad_checkpoint(&self, enabled: bool) {
        self.grad_checkpoint.store(enabled, Ordering::Relaxed);
    }

    /// Returns whether per-layer activation gradient checkpointing is enabled.
    #[must_use]
    pub fn is_grad_checkpoint(&self) -> bool {
        self.grad_checkpoint.load(Ordering::Relaxed)
    }

    /// Toggles delayed STE QAT activation across tied embeddings and all decoder projections.
    pub fn set_qat_active(&self, active: bool) {
        self.qat_active.store(active, Ordering::Relaxed);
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

    /// Returns whether STE QAT is currently enabled on this decoder.
    #[must_use]
    pub fn is_qat_active(&self) -> bool {
        self.qat_active.load(Ordering::Relaxed)
    }

    /// Returns configured embedding/LM-head QAT bit-width.
    #[must_use]
    pub const fn embed_qat_bits(&self) -> u32 {
        self.embed_qat_bits
    }

    /// Returns configured decoder linear QAT bit-width.
    #[must_use]
    pub const fn llm_qat_bits(&self) -> u32 {
        self.llm_qat_bits
    }

    /// Returns the single underlying `embed_tokens` [`Parameter`] (shared with `lm_head` when
    /// `tie_word_embeddings == true`).
    #[must_use]
    pub const fn embed_tokens_param(&self) -> &Parameter<B> {
        &self.embed_tokens
    }

    /// Returns whether an untied `lm_head` parameter exists.
    #[must_use]
    pub const fn has_untied_lm_head(&self) -> bool {
        self.lm_head_untied.is_some()
    }

    fn effective_embed_weight(&self) -> Result<Variable<B>> {
        let w = self.embed_tokens.var();
        let last_dim = w.dims().last().copied().unwrap_or(0);
        let apply_qat = matches!(self.llm_policy, SubmodulePolicy::Qat)
            && self.is_qat_active()
            && self.embed_qat_bits > 0
            && last_dim > 0
            && last_dim.is_multiple_of(self.qat_group_size as usize);
        if apply_qat {
            let qat_ops = self.embed_qat_ops.as_ref().ok_or_else(|| {
                LmTrainError::Config("AutAsrTextDecoder embed QAT ops not initialized".to_owned())
            })?;
            FusedGroupQatSteFn::apply(
                Arc::clone(qat_ops),
                &w,
                self.embed_qat_bits,
                self.qat_group_size,
                QatScheme::MlxAffine,
                true,
            )
            .map_err(map_ag)
        } else {
            Ok(w)
        }
    }

    fn rope_slice(&self, dev: &Device<B>, seq_len: usize) -> Result<(Tensor<B>, Tensor<B>)> {
        let cached_len = self.rope_cos_f32.dims()[0];
        if seq_len <= cached_len {
            return Ok((
                self.rope_cos_f32.narrow(0, 0, seq_len).map_err(map_t)?,
                self.rope_sin_f32.narrow(0, 0, seq_len).map_err(map_t)?,
            ));
        }
        build_rope_cos_sin(
            dev,
            seq_len,
            self.spec.llm_head_dim,
            self.spec.llm_rope_theta,
        )
    }

    fn run_decoder_layer(
        &self,
        blk: &AutAsrDecoderLayer<B>,
        h: &Variable<B>,
        cos: &Tensor<B>,
        sin: &Tensor<B>,
    ) -> Result<Variable<B>> {
        let hq = self.spec.llm_num_attention_heads;
        let hkv = self.spec.llm_num_key_value_heads;
        let hd = self.spec.llm_head_dim;
        let eps = self.spec.llm_rms_norm_eps;

        if self.is_grad_checkpoint() && is_grad_enabled() {
            let mut vars: Vec<Variable<B>> = Vec::with_capacity(32);
            vars.push(h.clone());
            vars.push(blk.input_layernorm.var());
            let q_spec: PolicyLinearSpec<B> = blk.q_proj.push_checkpoint_vars(&mut vars);
            let k_spec: PolicyLinearSpec<B> = blk.k_proj.push_checkpoint_vars(&mut vars);
            let v_spec: PolicyLinearSpec<B> = blk.v_proj.push_checkpoint_vars(&mut vars);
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
            let o_spec: PolicyLinearSpec<B> = blk.o_proj.push_checkpoint_vars(&mut vars);
            vars.push(blk.post_attention_layernorm.var());
            let gate_spec: PolicyLinearSpec<B> = blk.gate_proj.push_checkpoint_vars(&mut vars);
            let up_spec: PolicyLinearSpec<B> = blk.up_proj.push_checkpoint_vars(&mut vars);
            let down_spec: PolicyLinearSpec<B> = blk.down_proj.push_checkpoint_vars(&mut vars);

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
                let ctx = sdpa_general(&q_bhsd, &k_bhsd, &v_bhsd, None, true, None)?
                    .permute(&[0, 2, 1, 3])?
                    .reshape([b, s, hq * hd])?;
                let attn_out = o_spec.forward_from_slice(&ctx, ins, &mut cur)?;
                let h_mid = x.add(&attn_out)?;

                let norm2 = rms_norm(&h_mid, Some(&ins[cur]), eps)?;
                cur += 1;
                let gate = gate_spec.forward_from_slice(&norm2, ins, &mut cur)?;
                let up = up_spec.forward_from_slice(&norm2, ins, &mut cur)?;
                let mlp = down_spec.forward_from_slice(&swiglu(&gate, &up)?, ins, &mut cur)?;
                h_mid.add(&mlp)
            })
            .map_err(|e| LmTrainError::Config(e.to_string()));
        }

        let (b, s) = (h.dims()[0], h.dims()[1]);
        let norm1 = rms_norm(h, Some(&blk.input_layernorm.var()), eps).map_err(map_ag)?;
        let q = blk
            .q_proj
            .forward(&norm1)?
            .reshape([b, s, hq, hd])
            .map_err(map_ag)?;
        let k_raw = blk
            .k_proj
            .forward(&norm1)?
            .reshape([b, s, hkv, hd])
            .map_err(map_ag)?;
        let v_raw = blk
            .v_proj
            .forward(&norm1)?
            .reshape([b, s, hkv, hd])
            .map_err(map_ag)?;

        let q = if let Some(ref qn) = blk.q_norm {
            rms_norm(&q, Some(&qn.var()), eps).map_err(map_ag)?
        } else {
            q
        };
        let k_raw = if let Some(ref kn) = blk.k_norm {
            rms_norm(&k_raw, Some(&kn.var()), eps).map_err(map_ag)?
        } else {
            k_raw
        };

        let q_bhsd = rope_half_split_bshd(&q, cos, sin)
            .map_err(map_ag)?
            .permute(&[0, 2, 1, 3])
            .map_err(map_ag)?;
        let k_bhsd = rope_half_split_bshd(&k_raw, cos, sin)
            .map_err(map_ag)?
            .permute(&[0, 2, 1, 3])
            .map_err(map_ag)?;
        let v_bhsd = v_raw.permute(&[0, 2, 1, 3]).map_err(map_ag)?;

        let ctx = sdpa_general(&q_bhsd, &k_bhsd, &v_bhsd, None, true, None)
            .map_err(map_ag)?
            .permute(&[0, 2, 1, 3])
            .map_err(map_ag)?
            .reshape([b, s, hq * hd])
            .map_err(map_ag)?;
        let attn_out = blk.o_proj.forward(&ctx)?;
        let h_mid = h.add(&attn_out).map_err(map_ag)?;

        let norm2 =
            rms_norm(&h_mid, Some(&blk.post_attention_layernorm.var()), eps).map_err(map_ag)?;
        let gate = blk.gate_proj.forward(&norm2)?;
        let up = blk.up_proj.forward(&norm2)?;
        let mlp = blk
            .down_proj
            .forward(&swiglu(&gate, &up).map_err(map_ag)?)?;
        h_mid.add(&mlp).map_err(map_ag)
    }

    fn run_layers_and_final_norm(&self, mut h: Variable<B>) -> Result<Variable<B>> {
        let dev = self.embed_tokens.data().device().clone();
        let use_bf16 = dev.backend().caps().kind != DeviceKind::Cpu;
        if use_bf16 && h.dtype() != DType::BF16 {
            h = h.to_dtype(DType::BF16).map_err(map_ag)?;
        }
        let s = h.dims()[1];
        let (cos, sin) = self.rope_slice(&dev, s)?;
        for blk in &self.layers {
            h = self.run_decoder_layer(blk, &h, &cos, &sin)?;
        }
        rms_norm(&h, Some(&self.final_norm.var()), self.spec.llm_rms_norm_eps).map_err(map_ag)
    }

    fn forward_hidden_with_audio_inner(
        &self,
        input_ids: &[u32],
        audio_embeds: &Variable<B>,
        audio_token_id: u32,
        w_embed_eff: &Variable<B>,
    ) -> Result<Variable<B>> {
        if input_ids.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "AutAsrTextDecoder::forward_hidden_with_audio requires non-empty input_ids"
                    .to_owned(),
            ));
        }
        let a_dims = audio_embeds.dims();
        if a_dims.len() != 3 || a_dims[0] != 1 || a_dims[2] != self.spec.llm_hidden_size {
            return Err(LmTrainError::InvalidInput(format!(
                "audio_embeds shape mismatch: got {a_dims:?}, expected [1, T_audio, {}]",
                self.spec.llm_hidden_size
            )));
        }
        let audio_len = a_dims[1];
        let pad_count = input_ids.iter().filter(|&&id| id == audio_token_id).count();
        if pad_count != audio_len {
            return Err(LmTrainError::InvalidInput(format!(
                "multimodal <|audio_pad|> count ({pad_count}) != projected audio frames \
                 ({audio_len})"
            )));
        }

        let dev = self.embed_tokens.data().device().clone();
        let s = input_ids.len();
        let max_id = (self.spec.llm_vocab_size - 1) as u32;
        let ids_i32: Vec<i32> = input_ids.iter().map(|&id| id.min(max_id) as i32).collect();
        let ids_t = Tensor::from_slice_i32(&dev, &ids_i32, [1, s]).map_err(map_t)?;

        let text_emb = embedding(&ids_t, w_embed_eff).map_err(map_ag)?; // [1, S, H]
        let audio_matched = if audio_embeds.dtype() != text_emb.dtype() {
            audio_embeds.to_dtype(text_emb.dtype()).map_err(map_ag)?
        } else {
            audio_embeds.clone()
        };
        let h = splice_audio_into_text(&text_emb, &audio_matched, input_ids, audio_token_id)?;
        self.run_layers_and_final_norm(h)
    }

    fn project_lm_head_with_embed(
        &self,
        hidden: &Variable<B>,
        w_embed_eff: &Variable<B>,
    ) -> Result<Variable<B>> {
        if let Some(ref head) = self.lm_head_untied {
            head.forward(hidden)
        } else {
            hidden.linear(w_embed_eff, None).map_err(map_ag)
        }
    }

    /// Runs the full multimodal causal Qwen3 decoder and returns final RMS-normed hidden states
    /// `[1, S, H]` **without** running the `lm_head` vocabulary projection.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if `input_ids` is empty or `<|audio_pad|>` count
    /// mismatches `audio_embeds.dims()[1]`.
    pub fn forward_hidden_with_audio(
        &self,
        input_ids: &[u32],
        audio_embeds: &Variable<B>,
        audio_token_id: u32,
    ) -> Result<Variable<B>> {
        let w_embed_eff = self.effective_embed_weight()?;
        self.forward_hidden_with_audio_inner(input_ids, audio_embeds, audio_token_id, &w_embed_eff)
    }

    /// Projects pre-normed hidden states (`[N, H]` or `[B, N, H]`) through tied `embed_tokens`
    /// (applying `embed_qat_bits` STE when active) or untied `lm_head`, returning `[..., V]`.
    ///
    /// # Errors
    /// Propagates autograd or shape errors.
    pub fn project_lm_head(&self, hidden: &Variable<B>) -> Result<Variable<B>> {
        let w_embed_eff = self.effective_embed_weight()?;
        self.project_lm_head_with_embed(hidden, &w_embed_eff)
    }

    /// Runs the multimodal causal Qwen3 decoder and projects **ONLY** the supervised response
    /// slice `[pred_start .. pred_start + resp_len]` through `lm_head`, eliminating ~85% of
    /// `lm_head` FLOPs and avoiding materializing full `[S, V]` logits.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on invalid sequence or response slice bounds.
    pub fn forward_response_logits_with_audio(
        &self,
        input_ids: &[u32],
        audio_embeds: &Variable<B>,
        audio_token_id: u32,
        pred_start: usize,
        resp_len: usize,
    ) -> Result<Variable<B>> {
        let s = input_ids.len();
        if resp_len == 0 || pred_start.saturating_add(resp_len) > s {
            return Err(LmTrainError::InvalidInput(format!(
                "invalid response slice pred_start={pred_start}, resp_len={resp_len} for \
                 seq_len={s}"
            )));
        }
        let w_embed_eff = self.effective_embed_weight()?;
        let final_h = self.forward_hidden_with_audio_inner(
            input_ids,
            audio_embeds,
            audio_token_id,
            &w_embed_eff,
        )?;
        let resp_h = final_h
            .narrow(1, pred_start, resp_len)
            .map_err(map_ag)?
            .reshape([resp_len, self.spec.llm_hidden_size])
            .map_err(map_ag)?;
        self.project_lm_head_with_embed(&resp_h, &w_embed_eff)
    }

    /// Runs the full multimodal causal Qwen3 decoder over a right-padded batch of `B` multimodal
    /// sequences in ONE batched `[B, S_max, H]` pass across all `llm_num_layers` blocks, gathers
    /// **ONLY** the valid supervised response hidden states `[N_resp_total, H]`, and executes
    /// `lm_head` ONCE returning `[N_resp_total, V]` logits.
    ///
    /// Because attention is strictly causal (`is_causal = true`), right-padded tokens at `j >= S_b`
    /// are never attended to by valid positions `i < S_b` and are discarded before `lm_head`, so
    /// forward logits and backward gradients are mathematically identical to `batch_size = 1`
    /// without needing an additive attention mask.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on empty inputs, mismatched batch counts, or invalid
    /// `<|audio_pad|>` counts.
    pub fn forward_batch_response_logits(
        &self,
        seqs: &[&MultimodalSequence],
        audio_embeds: &[Variable<B>],
    ) -> Result<Variable<B>> {
        if seqs.is_empty() || seqs.len() != audio_embeds.len() {
            return Err(LmTrainError::InvalidInput(format!(
                "forward_batch_response_logits requires matching non-empty seqs ({}) and \
                 audio_embeds ({})",
                seqs.len(),
                audio_embeds.len()
            )));
        }
        if seqs.len() == 1 {
            let seq = seqs[0];
            return self.forward_response_logits_with_audio(
                &seq.input_ids,
                &audio_embeds[0],
                seq.audio_token_id,
                seq.pred_start,
                seq.response_targets.len(),
            );
        }

        let batch = seqs.len();
        let h_dim = self.spec.llm_hidden_size;
        let max_id = (self.spec.llm_vocab_size - 1) as u32;
        let mut s_max = 0_usize;
        let mut total_resp = 0_usize;
        for (b, (seq, a_emb)) in seqs.iter().zip(audio_embeds).enumerate() {
            if seq.input_ids.is_empty() || seq.response_targets.is_empty() {
                return Err(LmTrainError::InvalidInput(format!(
                    "batch item {b} has empty input_ids or response_targets"
                )));
            }
            let a_dims = a_emb.dims();
            if a_dims.len() != 3 || a_dims[0] != 1 || a_dims[2] != h_dim {
                return Err(LmTrainError::InvalidInput(format!(
                    "batch item {b} audio_embeds shape mismatch: got {a_dims:?}, expected [1, \
                     T_audio, {h_dim}]"
                )));
            }
            let pad_count = seq
                .input_ids
                .iter()
                .filter(|&&id| id == seq.audio_token_id)
                .count();
            if pad_count != a_dims[1] {
                return Err(LmTrainError::InvalidInput(format!(
                    "batch item {b} <|audio_pad|> count ({pad_count}) != projected audio frames \
                     ({})",
                    a_dims[1]
                )));
            }
            if seq.pred_start.saturating_add(seq.response_targets.len()) > seq.input_ids.len() {
                return Err(LmTrainError::InvalidInput(format!(
                    "batch item {b} response slice out of bounds"
                )));
            }
            s_max = s_max.max(seq.input_ids.len());
            total_resp += seq.response_targets.len();
        }

        let dev = self.embed_tokens.data().device().clone();
        let mut ids_i32 = vec![0_i32; batch * s_max];
        let mut resp_flat_indices = Vec::with_capacity(total_resp);
        for (b, seq) in seqs.iter().enumerate() {
            let row_off = b * s_max;
            for (t, &id) in seq.input_ids.iter().enumerate() {
                ids_i32[row_off + t] = id.min(max_id) as i32;
            }
            for k in 0..seq.response_targets.len() {
                resp_flat_indices.push((row_off + seq.pred_start + k) as i32);
            }
        }

        let w_embed_eff = self.effective_embed_weight()?;
        let ids_t = Tensor::from_slice_i32(&dev, &ids_i32, [batch, s_max]).map_err(map_t)?;
        let text_emb = embedding(&ids_t, &w_embed_eff).map_err(map_ag)?; // [B, S_max, H]
        let emb_dtype = text_emb.dtype();

        let mut rows: Vec<Variable<B>> = Vec::with_capacity(batch);
        for (b, (seq, a_emb)) in seqs.iter().zip(audio_embeds).enumerate() {
            let s_b = seq.input_ids.len();
            let text_row = text_emb
                .narrow(0, b, 1)
                .map_err(map_ag)?
                .narrow(1, 0, s_b)
                .map_err(map_ag)?;
            let audio_matched = if a_emb.dtype() != emb_dtype {
                a_emb.to_dtype(emb_dtype).map_err(map_ag)?
            } else {
                a_emb.clone()
            };
            let spliced = splice_audio_into_text(
                &text_row,
                &audio_matched,
                &seq.input_ids,
                seq.audio_token_id,
            )?;
            if s_b < s_max {
                let pad_zeros = Variable::constant(
                    Tensor::zeros(&dev, [1, s_max - s_b, h_dim], emb_dtype).map_err(map_t)?,
                );
                rows.push(Variable::cat(&[&spliced, &pad_zeros], 1).map_err(map_ag)?);
            } else {
                rows.push(spliced);
            }
        }
        let row_refs: Vec<&Variable<B>> = rows.iter().collect();
        let h_batched = Variable::cat(&row_refs, 0).map_err(map_ag)?; // [B, S_max, H]
        let final_h = self.run_layers_and_final_norm(h_batched)?;

        let idx_t =
            Tensor::from_slice_i32(&dev, &resp_flat_indices, [total_resp]).map_err(map_t)?;
        let resp_h = final_h
            .reshape([batch * s_max, h_dim])
            .map_err(map_ag)?
            .index_select(0, &idx_t)
            .map_err(map_ag)?;
        self.project_lm_head_with_embed(&resp_h, &w_embed_eff)
    }

    /// Runs the full multimodal causal Qwen3 decoder:
    /// 1. Embeds `input_ids` through `embed_tokens` (applying `embed_qat_bits` STE when active).
    /// 2. Splices `audio_embeds` (`[1, T_audio, H]`) differentiably into every `audio_token_id`
    ///    (`<|audio_pad|>`) position in `input_ids`.
    /// 3. Executes all `llm_num_layers` causal GQA + QK-Norm + RoPE + SwiGLU decoder blocks.
    /// 4. Projects final RMS-normed hidden states through tied `embed_tokens` (or untied
    ///    `lm_head`), returning `[S, V]` logits.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if `input_ids` is empty or the count of
    /// `audio_token_id` placeholders does not equal `audio_embeds.dims()[1]`.
    pub fn forward_with_audio(
        &self,
        input_ids: &[u32],
        audio_embeds: &Variable<B>,
        audio_token_id: u32,
    ) -> Result<Variable<B>> {
        let s = input_ids.len();
        let w_embed_eff = self.effective_embed_weight()?;
        let final_h = self.forward_hidden_with_audio_inner(
            input_ids,
            audio_embeds,
            audio_token_id,
            &w_embed_eff,
        )?;
        let flat_h = final_h
            .reshape([s, self.spec.llm_hidden_size])
            .map_err(map_ag)?;
        self.project_lm_head_with_embed(&flat_h, &w_embed_eff)
    }

    /// Collects all trainable optimizer parameters (including tied `embed_tokens` once).
    pub fn collect_optim_params(&self, lr_scale: f32, out: &mut Vec<NamedOptimParam<B>>) {
        if self.embed_tokens.requires_grad() {
            out.push(NamedOptimParam {
                name: "model.embed_tokens.weight".to_owned(),
                param: self.embed_tokens.clone(),
                lr_scale,
                apply_weight_decay: true,
            });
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
        if let Some(ref head) = self.lm_head_untied {
            head.collect_optim_params(lr_scale, out);
        }
    }

    /// Collects all named parameters (trainable and frozen). Never emits a duplicate
    /// `lm_head.weight` when `tie_word_embeddings == true`.
    pub fn collect_all_parameters(&self, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(
            "model.embed_tokens.weight".to_owned(),
            self.embed_tokens.clone(),
        );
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
        if let Some(ref head) = self.lm_head_untied {
            head.collect_all_parameters(out);
        }
    }
}

fn splice_audio_into_text<B: PrimBackend>(
    text_emb: &Variable<B>,
    audio_embeds: &Variable<B>,
    input_ids: &[u32],
    audio_token_id: u32,
) -> Result<Variable<B>> {
    let mut segments: Vec<Variable<B>> = Vec::new();
    let mut audio_cursor = 0_usize;
    let mut pos = 0_usize;
    let s = input_ids.len();

    while pos < s {
        let is_audio = input_ids[pos] == audio_token_id;
        let start = pos;
        while pos < s && (input_ids[pos] == audio_token_id) == is_audio {
            pos += 1;
        }
        let len = pos - start;
        if is_audio {
            segments.push(audio_embeds.narrow(1, audio_cursor, len).map_err(map_ag)?);
            audio_cursor += len;
        } else {
            segments.push(text_emb.narrow(1, start, len).map_err(map_ag)?);
        }
    }

    if segments.len() == 1 {
        return Ok(segments.remove(0));
    }
    let refs: Vec<&Variable<B>> = segments.iter().collect();
    Variable::cat(&refs, 1).map_err(map_ag)
}

#[allow(clippy::cast_precision_loss)]
fn build_rope_cos_sin<B: PrimBackend>(
    dev: &Device<B>,
    seq_len: usize,
    head_dim: usize,
    theta: f64,
) -> Result<(Tensor<B>, Tensor<B>)> {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(seq_len * half);
    let mut sin_v = Vec::with_capacity(seq_len * half);
    for pos in 0..seq_len {
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64));
            let angle = (pos as f64) * freq;
            cos_v.push(angle.cos() as f32);
            sin_v.push(angle.sin() as f32);
        }
    }
    let cos = Tensor::from_slice_f32(dev, &cos_v, [seq_len, half]).map_err(map_t)?;
    let sin = Tensor::from_slice_f32(dev, &sin_v, [seq_len, half]).map_err(map_t)?;
    Ok((cos, sin))
}
