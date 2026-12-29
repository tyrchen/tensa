//! Forward evaluation, packed varlen SFT/linear backward, and Group-STE QAT fake-quantization
//! passes for [`super::CausalFullTrainer`] (`clade:DES-545` §4.2, `clade:PLAN-125` PR-2.1).
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{CCE_IGNORE_INDEX, CceParams, ReadoutLossMode, SdpaBwdParams, SdpaMaskMode};

use super::CausalFullTrainer;
use crate::{
    data::CausalExample,
    decoder::{LayerAttnMode, encode_decoder_layer_forward},
    error::{LmTrainError, Result},
    lora::{
        CausalForwardOutput, CausalStepStats, PackedSeq, read_f32_host, validate_causal_example,
    },
};

impl<B: Backend> CausalFullTrainer<B> {
    /// Forward-only log-probability evaluation over one [`CausalExample`].
    ///
    /// # Errors
    ///
    /// Propagates validation or execution errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn forward_logprobs(&mut self, ex: &CausalExample) -> Result<CausalForwardOutput> {
        validate_causal_example(ex)?;
        let s = ex.seq_len();
        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        self.rope.ensure_capacity(dev, cfg, s)?;
        self.scratch
            .ensure_capacity(dev, cfg, s, self.max_norm_blocks)?;

        let ids_i32: Vec<i32> = ex.input_ids.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (0..s as u32).collect();
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&ex.targets)?;
        let ones = vec![1.0_f32; s];
        let wt_buf = dev.device_buffer_from_slice(&ones)?;
        let segs = [PackedSeq { offset: 0, len: s }];

        let mut batch = dev.begin_batch()?;
        self.encode_full_forward(&mut batch, ids_buf.view(), pos_buf.view(), &segs, s)?;
        let cce_params = CceParams {
            seq_len: s,
            vocab: cfg.vocab_size,
            hidden_dim: cfg.hidden_size,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
            temperature: 1.0,
        };
        self.model.ops.chunked_logprobs_fwd_bf16(
            &mut batch,
            &self.scratch.final_hidden,
            self.model.lm_head_weight(),
            &tgt_buf,
            &wt_buf,
            &self.scratch.loss_host,
            &self.scratch.logprob_host,
            &self.cce_scratch,
            &cce_params,
        )?;
        batch.commit_and_wait()?;

        let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, s)?;
        let mut nll_sum = 0.0_f64;
        let mut sup = 0_usize;
        for (&t, &lp) in ex.targets.iter().zip(&logprobs) {
            if t != CCE_IGNORE_INDEX {
                nll_sum -= f64::from(lp);
                sup += 1;
            }
        }
        Ok(CausalForwardOutput {
            logprobs,
            mean_nll: nll_sum / (sup.max(1) as f64),
            supervised_tokens: sup,
        })
    }

    /// Runs full-parameter Causal SFT forward + backward on one example, accumulating exact FP32
    /// gradients into every trainable parameter (including tied/untied embeddings, norms, biases,
    /// and linear projections).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_backward_sft(
        &mut self,
        ex: &CausalExample,
        loss_scale: f32,
    ) -> Result<CausalStepStats> {
        let mut res = self.forward_backward_sft_batch(&[ex], loss_scale)?;
        Ok(res.remove(0))
    }

    /// Runs packed varlen full-parameter Causal SFT forward + backward over `examples` in ONE
    /// command batch.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn forward_backward_sft_batch(
        &mut self,
        examples: &[&CausalExample],
        loss_scale: f32,
    ) -> Result<Vec<CausalStepStats>> {
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "forward_backward_sft_batch requires at least one example".to_owned(),
            ));
        }
        let mut total_sup = 0_usize;
        for &ex in examples {
            total_sup += ex
                .targets
                .iter()
                .filter(|&&t| t != CCE_IGNORE_INDEX)
                .count();
        }
        let token_weight = if total_sup > 0 {
            loss_scale / (total_sup as f32)
        } else {
            0.0
        };
        let mut row_weights = Vec::new();
        for &ex in examples {
            for &t in &ex.targets {
                row_weights.push(if t == CCE_IGNORE_INDEX {
                    0.0
                } else {
                    token_weight
                });
            }
        }
        self.forward_backward_packed(examples, &row_weights, ReadoutLossMode::CrossEntropy, true)
    }

    /// Runs packed varlen full-parameter Causal SFT forward + backward with **strictly zero D2H
    /// host readbacks** (ideal for non-logging training steps guarded by `SyncAuditGuard`).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::cast_precision_loss)]
    pub fn forward_backward_sft_batch_zero_sync(
        &mut self,
        examples: &[&CausalExample],
        loss_scale: f32,
    ) -> Result<()> {
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "forward_backward_sft_batch_zero_sync requires at least one example".to_owned(),
            ));
        }
        let mut total_sup = 0_usize;
        for &ex in examples {
            total_sup += ex
                .targets
                .iter()
                .filter(|&&t| t != CCE_IGNORE_INDEX)
                .count();
        }
        let token_weight = if total_sup > 0 {
            loss_scale / (total_sup as f32)
        } else {
            0.0
        };
        let mut row_weights = Vec::new();
        for &ex in examples {
            for &t in &ex.targets {
                row_weights.push(if t == CCE_IGNORE_INDEX {
                    0.0
                } else {
                    token_weight
                });
            }
        }
        let _ = self.forward_backward_packed(
            examples,
            &row_weights,
            ReadoutLossMode::CrossEntropy,
            false,
        )?;
        Ok(())
    }

    /// Runs full-parameter forward + backward with arbitrary per-token linear log-prob gradient
    /// coefficients (for full-parameter DPO / GRPO / RLOO / PPO).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_backward_linear(
        &mut self,
        ex: &CausalExample,
        token_coeffs: &[f32],
    ) -> Result<CausalStepStats> {
        if token_coeffs.len() != ex.seq_len() {
            return Err(LmTrainError::InvalidInput(format!(
                "token_coeffs len ({}) != seq_len ({})",
                token_coeffs.len(),
                ex.seq_len()
            )));
        }
        let mut res =
            self.forward_backward_packed(&[ex], token_coeffs, ReadoutLossMode::Linear, true)?;
        Ok(res.remove(0))
    }

    /// Packed multi-example full-parameter linear log-prob forward + backward (`clade:DES-545`
    /// §4.2), unlocking full-parameter batched DPO / SimPO / ORPO / KTO / GRPO / KD.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_backward_linear_batch(
        &mut self,
        examples: &[&CausalExample],
        token_coeffs_per_example: &[&[f32]],
    ) -> Result<Vec<CausalStepStats>> {
        if examples.is_empty() || examples.len() != token_coeffs_per_example.len() {
            return Err(LmTrainError::InvalidInput(
                "forward_backward_linear_batch requires matching non-empty examples and coeffs"
                    .to_owned(),
            ));
        }
        let mut packed_coeffs = Vec::new();
        for (&ex, &coeffs) in examples.iter().zip(token_coeffs_per_example.iter()) {
            if coeffs.len() != ex.seq_len() {
                return Err(LmTrainError::InvalidInput(format!(
                    "token_coeffs len ({}) != seq_len ({})",
                    coeffs.len(),
                    ex.seq_len()
                )));
            }
            packed_coeffs.extend_from_slice(coeffs);
        }
        self.forward_backward_packed(examples, &packed_coeffs, ReadoutLossMode::Linear, true)
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub(super) fn forward_backward_packed(
        &mut self,
        examples: &[&CausalExample],
        row_weights: &[f32],
        mode: ReadoutLossMode,
        readback_metrics: bool,
    ) -> Result<Vec<CausalStepStats>> {
        let mut total_s = 0_usize;
        let mut max_seq_len = 0_usize;
        let mut segs = Vec::with_capacity(examples.len());
        for &ex in examples {
            validate_causal_example(ex)?;
            let len = ex.seq_len();
            segs.push(PackedSeq {
                offset: total_s,
                len,
            });
            total_s += len;
            max_seq_len = max_seq_len.max(len);
        }
        if row_weights.len() != total_s {
            return Err(LmTrainError::InvalidInput(format!(
                "row_weights len ({}) != packed total_s ({total_s})",
                row_weights.len()
            )));
        }

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        let d = cfg.hidden_size;

        self.rope.ensure_capacity(dev, cfg, max_seq_len)?;
        self.scratch
            .ensure_capacity(dev, cfg, total_s, self.max_norm_blocks)?;

        let mut ids_i32 = Vec::with_capacity(total_s);
        let mut pos_ids = Vec::with_capacity(total_s);
        let mut targets = Vec::with_capacity(total_s);
        for &ex in examples {
            ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
            pos_ids.extend(0..ex.seq_len() as u32);
            targets.extend_from_slice(&ex.targets);
        }
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&targets)?;
        let wt_buf = dev.device_buffer_from_slice(row_weights)?;

        let mut batch = dev.begin_batch()?;

        // 1. Full L-layer packed forward saving ONLY `layer_inputs[l]` checkpoints
        self.encode_full_forward(&mut batch, ids_buf.view(), pos_buf.view(), &segs, total_s)?;

        // 2. Apple CCE 1.00 MiB chunked LM-head loss + `d_final` + chunked `d_lm_head_f32`
        let d_lm_head_opt: Option<&B::Buffer> = match (&self.lm_head, &self.embed) {
            (Some(head), _) if !head.frozen => Some(&head.grad_f32),
            (None, Some(emb)) if !emb.frozen => Some(&emb.grad_f32),
            _ => None,
        };
        let cce_params = CceParams {
            seq_len: total_s,
            vocab: cfg.vocab_size,
            hidden_dim: d,
            mode,
            softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
            temperature: 1.0,
        };
        let log_z_scale = self.config.effective_log_z_scale(
            &targets,
            row_weights,
            matches!(mode, ReadoutLossMode::CrossEntropy),
        );
        self.model.ops.chunked_ce_bwd_bf16_with_log_z(
            &mut batch,
            &self.scratch.final_hidden,
            self.model.lm_head_weight(),
            &tgt_buf,
            &wt_buf,
            &self.scratch.d_final,
            d_lm_head_opt,
            &self.scratch.loss_host,
            &self.scratch.logprob_host,
            &self.cce_scratch,
            &cce_params,
            true,
            self.config.log_z_target,
            log_z_scale,
        )?;

        // 3. Final RMSNorm + all L decoder layers + embedding backward
        self.encode_post_readout_backward(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            &segs,
            total_s,
        )?;

        batch.commit_and_wait()?;

        if !readback_metrics {
            return Ok(Vec::new());
        }

        let losses = read_f32_host::<B>(&self.scratch.loss_host, total_s)?;
        let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, total_s)?;
        let mut out = Vec::with_capacity(examples.len());
        for (&ex, seg) in examples.iter().zip(&segs) {
            let ls_slice = &losses[seg.offset..seg.offset + seg.len];
            let lp_slice = &logprobs[seg.offset..seg.offset + seg.len];
            let mut total_loss = 0.0_f64;
            let mut nll_sum = 0.0_f64;
            let mut sup = 0_usize;
            for ((&t, &ls), &lp) in ex.targets.iter().zip(ls_slice).zip(lp_slice) {
                if t != CCE_IGNORE_INDEX {
                    total_loss += f64::from(ls);
                    nll_sum -= f64::from(lp);
                    sup += 1;
                }
            }
            out.push(CausalStepStats {
                total_loss,
                mean_nll: nll_sum / (sup.max(1) as f64),
                supervised_tokens: sup,
                logprobs: lp_slice.to_vec(),
            });
        }
        Ok(out)
    }

    pub(in crate::full) fn encode_post_readout_backward(
        &self,
        batch: &mut B::Batch,
        ids_buf: B::View<'_>,
        pos_buf: B::View<'_>,
        segs: &[PackedSeq],
        total_s: usize,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let num_layers = cfg.num_hidden_layers;

        self.model.ops.rmsnorm_inv_rms_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.scratch.inv_rms.view(),
            total_s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        self.model.ops.rmsnorm_bwd_dw_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.scratch.d_final.view(),
            self.scratch.inv_rms.view(),
            self.final_norm.grad_f32.view(),
            total_s,
            d,
            cfg.rms_norm_eps,
            1.0,
        )?;
        self.model.ops.rmsnorm_bwd_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.d_final.view(),
            self.scratch.dh.view(),
            total_s,
            d,
            true,
            cfg.rms_norm_eps,
            0.0,
        )?;
        batch.barrier()?;

        for l in (0..num_layers).rev() {
            let need_dx = l > 0 || self.embed.is_some();
            self.encode_layer_backward(batch, l, pos_buf, segs, total_s, need_dx)?;
        }

        if let Some(ref emb) = self.embed
            && !emb.frozen
        {
            self.model.ops.embed_bwd_scatter_add_f32(
                batch,
                ids_buf,
                self.scratch.dh.view(),
                emb.grad_f32.view(),
                total_s,
                d,
                cfg.vocab_size,
                cfg.embed_scale(),
            )?;
        }
        Ok(())
    }

    pub(in crate::full) fn encode_full_forward(
        &self,
        batch: &mut B::Batch,
        ids_buf: B::View<'_>,
        pos_buf: B::View<'_>,
        segs: &[PackedSeq],
        s: usize,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let ops = &self.model.ops;
        let d = cfg.hidden_size;
        let num_layers = cfg.num_hidden_layers;

        ops.embed_lookup_bf16(
            batch,
            ids_buf,
            self.model.embed_tokens.view(),
            self.scratch.layer_inputs[0].view(),
            s,
            d,
            cfg.vocab_size,
            cfg.embed_scale(),
        )?;
        batch.barrier()?;

        let bufs = self.scratch.as_decoder_bufs();
        for l in 0..num_layers {
            let h_in = self.scratch.layer_inputs[l].view();
            let h_out = if l + 1 < num_layers {
                self.scratch.layer_inputs[l + 1].view()
            } else {
                self.scratch.pre_final_hidden.view()
            };
            encode_decoder_layer_forward(
                &self.model,
                &self.model.layers[l],
                &self.rope,
                &bufs,
                None,
                LayerAttnMode::Packed { segs },
                batch,
                h_in,
                Some(h_out),
                pos_buf,
                s,
            )?;
        }

        ops.rmsnorm_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.final_hidden.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    pub(in crate::full) fn encode_layer_backward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        pos_buf: B::View<'_>,
        segs: &[PackedSeq],
        s: usize,
        propagate_dh: bool,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let ops = &self.model.ops;
        let layer = &self.model.layers[l];
        let st = &self.layers[l];
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;

        // 1. Recompute layer `l` forward intermediates from checkpointed `layer_inputs[l]`
        let bufs = self.scratch.as_decoder_bufs();
        encode_decoder_layer_forward(
            &self.model,
            layer,
            &self.rope,
            &bufs,
            None,
            LayerAttnMode::Packed { segs },
            batch,
            self.scratch.layer_inputs[l].view(),
            None,
            pos_buf,
            s,
        )?;

        // 2. Optional Gemma 2/3 post-feedforward RMSNorm backward
        let dh_for_down: B::View<'_> = if let (Some(post_ffn_w), Some(post_ffn_st)) = (
            layer.post_feedforward_layernorm.as_ref(),
            st.post_feedforward_layernorm.as_ref(),
        ) {
            ops.rmsnorm_inv_rms_bf16(
                batch,
                self.scratch.down_out.view(),
                self.scratch.inv_rms.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                self.scratch.down_out.view(),
                self.scratch.dh.view(),
                self.scratch.inv_rms.view(),
                post_ffn_st.grad_f32.view(),
                s,
                d,
                cfg.rms_norm_eps,
                1.0,
            )?;
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.down_out.view(),
                post_ffn_w.view(),
                self.scratch.dh.view(),
                self.scratch.d_x_norm.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            self.scratch.d_x_norm.view()
        } else {
            self.scratch.dh.view()
        };

        // 3. MLP `down_proj` backward
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dh_for_down),
            self.scratch.mlp_act.view(),
            st.down_proj.grad_f32.view(),
            d,
            s,
            inter,
            1.0,
            1.0,
            false,
        )?;
        layer.down_proj.backward_dx(
            ops,
            batch,
            dh_for_down,
            self.scratch.d_mlp_act.view(),
            s,
            d,
            inter,
            0.0,
        )?;
        batch.barrier()?;

        // 4. SwiGLU / GeGLU backward
        if cfg.use_geglu() {
            ops.geglu_bwd_bf16(
                batch,
                self.scratch.gate.view(),
                self.scratch.up.view(),
                self.scratch.d_mlp_act.view(),
                self.scratch.d_gate.view(),
                self.scratch.d_up.view(),
                s * inter,
            )?;
        } else {
            ops.swiglu_bwd_bf16(
                batch,
                self.scratch.gate.view(),
                self.scratch.up.view(),
                self.scratch.d_mlp_act.view(),
                self.scratch.d_gate.view(),
                self.scratch.d_up.view(),
                s * inter,
            )?;
        }
        batch.barrier()?;

        // 5. `gate_proj` & `up_proj` backward
        ops.bf16_gemm_tn_f32(
            batch,
            self.scratch.d_gate.view(),
            self.scratch.mlp_norm.view(),
            st.gate_proj.grad_f32.view(),
            inter,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;
        ops.bf16_gemm_tn_f32(
            batch,
            self.scratch.d_up.view(),
            self.scratch.mlp_norm.view(),
            st.up_proj.grad_f32.view(),
            inter,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;
        layer.gate_proj.backward_dx(
            ops,
            batch,
            self.scratch.d_gate.view(),
            self.scratch.d_mlp_norm.view(),
            s,
            inter,
            d,
            0.0,
        )?;
        batch.barrier()?;
        layer.up_proj.backward_dx(
            ops,
            batch,
            self.scratch.d_up.view(),
            self.scratch.d_mlp_norm.view(),
            s,
            inter,
            d,
            1.0,
        )?;
        batch.barrier()?;

        // 6. Pre-MLP RMSNorm backward
        ops.rmsnorm_inv_rms_bf16(
            batch,
            self.scratch.h_mid.view(),
            self.scratch.inv_rms.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.rmsnorm_bwd_dw_bf16(
            batch,
            self.scratch.h_mid.view(),
            self.scratch.d_mlp_norm.view(),
            self.scratch.inv_rms.view(),
            st.post_attention_layernorm.grad_f32.view(),
            s,
            d,
            cfg.rms_norm_eps,
            1.0,
        )?;
        ops.rmsnorm_bwd_bf16(
            batch,
            self.scratch.h_mid.view(),
            layer.post_attention_layernorm.view(),
            self.scratch.d_mlp_norm.view(),
            self.scratch.dh.view(),
            s,
            d,
            true,
            cfg.rms_norm_eps,
            1.0,
        )?;
        batch.barrier()?;

        // 7. Optional Gemma 2/3 post-attention subnorm backward
        let dh_for_o: B::View<'_> = if let (Some(post_attn_w), Some(post_attn_st)) = (
            layer.post_attention_subnorm.as_ref(),
            st.post_attention_subnorm.as_ref(),
        ) {
            ops.rmsnorm_inv_rms_bf16(
                batch,
                self.scratch.o_out.view(),
                self.scratch.inv_rms.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                self.scratch.o_out.view(),
                self.scratch.dh.view(),
                self.scratch.inv_rms.view(),
                post_attn_st.grad_f32.view(),
                s,
                d,
                cfg.rms_norm_eps,
                1.0,
            )?;
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.o_out.view(),
                post_attn_w.view(),
                self.scratch.dh.view(),
                self.scratch.d_x_norm.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            self.scratch.d_x_norm.view()
        } else {
            self.scratch.dh.view()
        };

        // 8. `o_proj` backward
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dh_for_o),
            self.scratch.attn_out.view(),
            st.o_proj.grad_f32.view(),
            d,
            s,
            q_dim,
            1.0,
            1.0,
            false,
        )?;
        layer.o_proj.backward_dx(
            ops,
            batch,
            dh_for_o,
            self.scratch.d_attn_out.view(),
            s,
            d,
            q_dim,
            0.0,
        )?;
        batch.barrier()?;

        // 9. Packed block-diagonal Causal GQA SDPA backward
        for seg in segs {
            let off_q = seg.offset * q_dim * 2;
            let len_q = seg.len * q_dim * 2;
            let off_kv = seg.offset * kv_dim * 2;
            let len_kv = seg.len * kv_dim * 2;
            let off_kv_f32 = seg.offset * kv_dim * 4;
            let len_kv_f32 = seg.len * kv_dim * 4;
            let off_stat = seg.offset * cfg.num_attention_heads * 4;
            let len_stat = seg.len * cfg.num_attention_heads * 4;

            let sdpa_bwd = SdpaBwdParams {
                q_len: seg.len as u32,
                kv_len: seg.len as u32,
                n_heads: cfg.num_attention_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale: cfg.attn_scale(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            ops.sdpa_bwd_dq_lse_bf16(
                batch,
                self.scratch.q_rot.slice(off_q, len_q)?,
                self.scratch.k_rot.slice(off_kv, len_kv)?,
                self.scratch.v.slice(off_kv, len_kv)?,
                self.scratch.attn_out.slice(off_q, len_q)?,
                self.scratch.d_attn_out.slice(off_q, len_q)?,
                self.scratch.d_qr.slice(off_q, len_q)?,
                self.scratch.lse.slice(off_stat, len_stat)?,
                self.scratch.sdpa_delta.slice(off_stat, len_stat)?,
                &sdpa_bwd,
            )?;
            batch.barrier()?;
            ops.sdpa_bwd_dkv_bf16(
                batch,
                self.scratch.q_rot.slice(off_q, len_q)?,
                self.scratch.k_rot.slice(off_kv, len_kv)?,
                self.scratch.v.slice(off_kv, len_kv)?,
                self.scratch.d_attn_out.slice(off_q, len_q)?,
                self.scratch.lse.slice(off_stat, len_stat)?,
                self.scratch.sdpa_delta.slice(off_stat, len_stat)?,
                self.scratch.d_kr_f32.slice(off_kv_f32, len_kv_f32)?,
                self.scratch.d_v_f32.slice(off_kv_f32, len_kv_f32)?,
                &sdpa_bwd,
            )?;
        }
        batch.barrier()?;

        ops.f32_to_bf16(
            batch,
            self.scratch.d_kr_f32.view(),
            self.scratch.d_kr_bf16.view(),
            s * kv_dim,
        )?;
        ops.f32_to_bf16(
            batch,
            self.scratch.d_v_f32.view(),
            self.scratch.d_v_bf16.view(),
            s * kv_dim,
        )?;
        batch.barrier()?;

        // 10. Inverse RoPE backward
        ops.rope_bwd_bf16(
            batch,
            self.scratch.d_qr.view(),
            B::reborrow(pos_buf),
            self.rope.cos.view(),
            self.rope.sin.view(),
            self.scratch.d_qn.view(),
            s,
            cfg.num_attention_heads,
            hd,
        )?;
        ops.rope_bwd_bf16(
            batch,
            self.scratch.d_kr_bf16.view(),
            pos_buf,
            self.rope.cos.view(),
            self.rope.sin.view(),
            self.scratch.d_kn.view(),
            s,
            cfg.num_key_value_heads,
            hd,
        )?;
        batch.barrier()?;

        // 11. Optional QK-norm backward (Qwen3 / Gemma 3)
        let (dq_view, dk_view) = if let (Some(qn_w), Some(kn_w), Some(qn_st), Some(kn_st)) = (
            layer.q_norm.as_ref(),
            layer.k_norm.as_ref(),
            st.q_norm.as_ref(),
            st.k_norm.as_ref(),
        ) {
            let s_qh = s * cfg.num_attention_heads;
            let s_kh = s * cfg.num_key_value_heads;
            ops.rmsnorm_inv_rms_bf16(
                batch,
                self.scratch.q_raw.view(),
                self.scratch.inv_rms.view(),
                s_qh,
                hd,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                self.scratch.q_raw.view(),
                self.scratch.d_qn.view(),
                self.scratch.inv_rms.view(),
                qn_st.grad_f32.view(),
                s_qh,
                hd,
                cfg.rms_norm_eps,
                1.0,
            )?;
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.q_raw.view(),
                qn_w.view(),
                self.scratch.d_qn.view(),
                self.scratch.d_q.view(),
                s_qh,
                hd,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            ops.rmsnorm_inv_rms_bf16(
                batch,
                self.scratch.k_raw.view(),
                self.scratch.inv_rms.view(),
                s_kh,
                hd,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                self.scratch.k_raw.view(),
                self.scratch.d_kn.view(),
                self.scratch.inv_rms.view(),
                kn_st.grad_f32.view(),
                s_kh,
                hd,
                cfg.rms_norm_eps,
                1.0,
            )?;
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.k_raw.view(),
                kn_w.view(),
                self.scratch.d_kn.view(),
                self.scratch.d_k.view(),
                s_kh,
                hd,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            (self.scratch.d_q.view(), self.scratch.d_k.view())
        } else {
            (self.scratch.d_qn.view(), self.scratch.d_kn.view())
        };

        // 12. Optional QKV bias backward (Qwen2)
        if let Some(ref qb) = st.q_bias {
            ops.bias_bwd_f32(
                batch,
                B::reborrow(dq_view),
                qb.grad_f32.view(),
                s,
                q_dim,
                1.0,
            )?;
        }
        if let Some(ref kb) = st.k_bias {
            ops.bias_bwd_f32(
                batch,
                B::reborrow(dk_view),
                kb.grad_f32.view(),
                s,
                kv_dim,
                1.0,
            )?;
        }
        if let Some(ref vb) = st.v_bias {
            ops.bias_bwd_f32(
                batch,
                self.scratch.d_v_bf16.view(),
                vb.grad_f32.view(),
                s,
                kv_dim,
                1.0,
            )?;
        }

        // 13. `q_proj`, `k_proj`, `v_proj` weight gradients
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dq_view),
            self.scratch.x_norm.view(),
            st.q_proj.grad_f32.view(),
            q_dim,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dk_view),
            self.scratch.x_norm.view(),
            st.k_proj.grad_f32.view(),
            kv_dim,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;
        ops.bf16_gemm_tn_f32(
            batch,
            self.scratch.d_v_bf16.view(),
            self.scratch.x_norm.view(),
            st.v_proj.grad_f32.view(),
            kv_dim,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;

        // 14. Input gradient `d_x_norm` + `input_layernorm` backward
        layer.q_proj.backward_dx(
            ops,
            batch,
            dq_view,
            self.scratch.d_x_norm.view(),
            s,
            q_dim,
            d,
            0.0,
        )?;
        batch.barrier()?;
        layer.k_proj.backward_dx(
            ops,
            batch,
            dk_view,
            self.scratch.d_x_norm.view(),
            s,
            kv_dim,
            d,
            1.0,
        )?;
        batch.barrier()?;
        layer.v_proj.backward_dx(
            ops,
            batch,
            self.scratch.d_v_bf16.view(),
            self.scratch.d_x_norm.view(),
            s,
            kv_dim,
            d,
            1.0,
        )?;
        batch.barrier()?;

        ops.rmsnorm_inv_rms_bf16(
            batch,
            self.scratch.layer_inputs[l].view(),
            self.scratch.inv_rms.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.rmsnorm_bwd_dw_bf16(
            batch,
            self.scratch.layer_inputs[l].view(),
            self.scratch.d_x_norm.view(),
            self.scratch.inv_rms.view(),
            st.input_layernorm.grad_f32.view(),
            s,
            d,
            cfg.rms_norm_eps,
            1.0,
        )?;
        if propagate_dh {
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.layer_inputs[l].view(),
                layer.input_layernorm.view(),
                self.scratch.d_x_norm.view(),
                self.scratch.dh.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                1.0,
            )?;
        }
        batch.barrier()?;
        Ok(())
    }
}
