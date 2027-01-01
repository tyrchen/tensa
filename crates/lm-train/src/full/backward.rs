//! Forward evaluation, packed varlen SFT/linear backward, and Group-STE QAT fake-quantization
//! passes for [`super::CausalFullTrainer`] (`clade:DES-545` §4.2, `clade:PLAN-125` PR-2.1).
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{CCE_IGNORE_INDEX, CceParams, ReadoutLossMode, SdpaVarlenParams};

use super::CausalFullTrainer;
use crate::{
    checkpointing::LayerSavedActivations,
    data::CausalExample,
    decoder::{
        LayerAttnMode, encode_decoder_layer_forward_with_fp8, encode_decoder_mlp_forward_with_fp8,
    },
    error::{LmTrainError, Result},
    fp8_delayed::Fp8ProjKind,
    lora::{
        CausalForwardOutput, CausalStepStats, PackedSeq, read_f32_host, validate_causal_example,
    },
    model::LinearWeight,
    step_graph::{
        StepGraphKey, build_padded_cu_seqlens, collect_step_stats, prepare_bucketed_packed_inputs,
        write_packed_inputs_dev,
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
        self.ensure_step_capacity(s, s)?;
        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        let ids_i32: Vec<i32> = ex.input_ids.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (0..s as u32).collect();
        let ones = vec![1.0_f32; s];
        let segs = [PackedSeq { offset: 0, len: s }];
        let cu = build_padded_cu_seqlens(&segs, s);
        write_packed_inputs_dev(
            dev,
            &mut self.scratch.input_ids_dev,
            &mut self.scratch.pos_ids_dev,
            &mut self.scratch.targets_dev,
            &mut self.scratch.row_weights_dev,
            Some(&mut self.scratch.cu_seqlens_dev),
            &ids_i32,
            &pos_ids,
            &ex.targets,
            &ones,
            Some(&cu),
        )?;
        let mut batch = dev.begin_batch()?;
        self.encode_full_forward(
            &mut batch,
            self.scratch.input_ids_dev.view(),
            self.scratch.pos_ids_dev.view(),
            self.scratch.cu_seqlens_dev.view(),
            s,
            false,
        )?;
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
            &self.scratch.targets_dev,
            &self.scratch.row_weights_dev,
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

    #[allow(clippy::cast_precision_loss)]
    fn build_sft_row_weights(examples: &[&CausalExample], loss_scale: f32) -> Result<Vec<f32>> {
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "forward_backward_sft_batch requires at least one example".to_owned(),
            ));
        }
        let total_sup: usize = examples
            .iter()
            .flat_map(|ex| ex.targets.iter())
            .filter(|&&t| t != CCE_IGNORE_INDEX)
            .count();
        let w = if total_sup > 0 {
            loss_scale / (total_sup as f32)
        } else {
            0.0
        };
        Ok(examples
            .iter()
            .flat_map(|ex| ex.targets.iter())
            .map(|&t| if t == CCE_IGNORE_INDEX { 0.0 } else { w })
            .collect())
    }

    /// Runs packed varlen full-parameter Causal SFT forward + backward over `examples` in ONE
    /// command batch.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_backward_sft_batch(
        &mut self,
        examples: &[&CausalExample],
        loss_scale: f32,
    ) -> Result<Vec<CausalStepStats>> {
        let row_weights = Self::build_sft_row_weights(examples, loss_scale)?;
        self.forward_backward_packed(examples, &row_weights, ReadoutLossMode::CrossEntropy, true)
    }

    /// Runs packed varlen full-parameter Causal SFT forward + backward with **strictly zero D2H
    /// host readbacks** (ideal for non-logging training steps guarded by `SyncAuditGuard`).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_backward_sft_batch_zero_sync(
        &mut self,
        examples: &[&CausalExample],
        loss_scale: f32,
    ) -> Result<()> {
        let row_weights = Self::build_sft_row_weights(examples, loss_scale)?;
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
        let use_bucketing = self.step_graphs.as_ref().is_some_and(|g| g.is_enabled());
        let packed = prepare_bucketed_packed_inputs(examples, row_weights, use_bucketing)?;
        let bucket_s = packed.bucket_s;

        self.ensure_step_capacity(packed.max_seq_len, bucket_s)?;

        write_packed_inputs_dev(
            self.model.dev.as_ref(),
            &mut self.scratch.input_ids_dev,
            &mut self.scratch.pos_ids_dev,
            &mut self.scratch.targets_dev,
            &mut self.scratch.row_weights_dev,
            Some(&mut self.scratch.cu_seqlens_dev),
            &packed.ids_i32,
            &packed.pos_ids,
            &packed.targets,
            &packed.row_weights,
            Some(&packed.cu_seqlens),
        )?;

        let log_z_scale = self.config.effective_log_z_scale(
            &packed.targets,
            &packed.row_weights,
            matches!(mode, ReadoutLossMode::CrossEntropy),
        );
        let graph_key = StepGraphKey {
            bucket_tokens: bucket_s,
            mode: mode as u8,
            log_z_bits: log_z_scale.to_bits(),
        };
        let mut cache = self.step_graphs.take();
        let exec_res = {
            let cfg = &self.model.config;
            let d = cfg.hidden_size;
            let d_lm_head_opt: Option<&B::Buffer> = match (&self.lm_head, &self.embed) {
                (Some(head), _) if !head.frozen => Some(&head.grad_f32),
                (None, Some(emb)) if !emb.frozen => Some(&emb.grad_f32),
                _ => None,
            };
            let cce_params = CceParams {
                seq_len: bucket_s,
                vocab: cfg.vocab_size,
                hidden_dim: d,
                mode,
                softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
                temperature: 1.0,
            };
            let encode = |batch: &mut B::Batch| -> Result<()> {
                let ids_v = self.scratch.input_ids_dev.view();
                let pos_v = self.scratch.pos_ids_dev.view();
                let cu_v = self.scratch.cu_seqlens_dev.view();
                self.encode_full_forward(
                    batch,
                    B::reborrow(ids_v),
                    B::reborrow(pos_v),
                    B::reborrow(cu_v),
                    bucket_s,
                    true,
                )?;
                self.model.ops.chunked_ce_bwd_bf16_with_log_z(
                    batch,
                    &self.scratch.final_hidden,
                    self.model.lm_head_weight(),
                    &self.scratch.targets_dev,
                    &self.scratch.row_weights_dev,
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
                self.encode_post_readout_backward(batch, ids_v, pos_v, cu_v, bucket_s)
            };
            let fp8_before = self
                .fp8_state
                .as_ref()
                .map(crate::fp8_delayed::Fp8DelayedState::counter_snapshot);
            let res = crate::step_graph::execute_step_or_eager(
                self.model.dev.as_ref(),
                &mut cache,
                graph_key,
                true,
                readback_metrics,
                encode,
            );
            (res, fp8_before)
        };
        self.step_graphs = cache;
        let (exec_res, fp8_before) = exec_res;
        let replayed = exec_res?;
        if let (Some(fp8), Some(before)) = (self.fp8_state.as_mut(), fp8_before) {
            fp8.finish_step_graph_exec(graph_key, replayed, before);
        }

        if !readback_metrics {
            return Ok(Vec::new());
        }

        let losses = read_f32_host::<B>(&self.scratch.loss_host, bucket_s)?;
        let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, bucket_s)?;
        Ok(collect_step_stats(
            examples,
            &packed.segs,
            &losses,
            &logprobs,
        ))
    }

    pub(in crate::full) fn encode_post_readout_backward(
        &self,
        batch: &mut B::Batch,
        ids_buf: B::View<'_>,
        pos_buf: B::View<'_>,
        cu_seqlens: B::View<'_>,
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
            self.encode_layer_backward(
                batch,
                l,
                B::reborrow(pos_buf),
                B::reborrow(cu_seqlens),
                total_s,
                need_dx,
            )?;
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
        cu_seqlens: B::View<'_>,
        s: usize,
        save_activations: bool,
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

        for l in 0..num_layers {
            let bufs = if save_activations {
                self.scratch.layer_decoder_bufs(l)
            } else {
                self.scratch.as_decoder_bufs()
            };
            let h_in = self.scratch.layer_inputs[l].view();
            let h_out = if l + 1 < num_layers {
                self.scratch.layer_inputs[l + 1].view()
            } else {
                self.scratch.pre_final_hidden.view()
            };
            let fp8_ctx = self
                .fp8_state
                .as_ref()
                .map(|fp8| fp8.layer_forward_ctx(l, save_activations));
            encode_decoder_layer_forward_with_fp8(
                &self.model,
                &self.model.layers[l],
                &self.rope,
                &bufs,
                None,
                fp8_ctx.as_ref(),
                LayerAttnMode::PackedVarlen {
                    cu_seqlens: B::reborrow(cu_seqlens),
                    num_seqs: 0,
                    max_seqlen: s,
                },
                batch,
                h_in,
                Some(h_out),
                B::reborrow(pos_buf),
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

    #[allow(clippy::too_many_arguments)]
    fn encode_proj_backward(
        &self,
        batch: &mut B::Batch,
        layer: usize,
        kind: Fp8ProjKind,
        weight: &LinearWeight<B>,
        dy: B::View<'_>,
        x: B::View<'_>,
        dw_f32: B::View<'_>,
        dx_bf16: B::View<'_>,
        s: usize,
        out_dim: usize,
        in_dim: usize,
        dx_beta: f32,
    ) -> Result<()> {
        if let Some(ref fp8) = self.fp8_state {
            return fp8.encode_backward_proj(
                &self.model.ops,
                batch,
                layer,
                kind,
                weight,
                dy,
                Some(x),
                Some(dw_f32),
                dx_bf16,
                None,
                s,
                out_dim,
                in_dim,
                dx_beta,
            );
        }
        let ops = &self.model.ops;
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dy),
            x,
            dw_f32,
            out_dim,
            s,
            in_dim,
            1.0,
            1.0,
            false,
        )?;
        weight.backward_dx(ops, batch, dy, dx_bf16, s, out_dim, in_dim, dx_beta)?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    pub(in crate::full) fn encode_layer_backward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        pos_buf: B::View<'_>,
        cu_seqlens: B::View<'_>,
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

        // 1. Recompute only what is not saved by `CheckpointingMode` (never mutate delayed scales).
        let bufs = self.scratch.layer_decoder_bufs(l);
        let fp8_recompute = self
            .fp8_state
            .as_ref()
            .map(|fp8| fp8.layer_forward_ctx(l, false));
        match &self.scratch.layer_caches[l] {
            LayerSavedActivations::None => {
                encode_decoder_layer_forward_with_fp8(
                    &self.model,
                    layer,
                    &self.rope,
                    &bufs,
                    None,
                    fp8_recompute.as_ref(),
                    LayerAttnMode::PackedVarlen {
                        cu_seqlens: B::reborrow(cu_seqlens),
                        num_seqs: 0,
                        max_seqlen: s,
                    },
                    batch,
                    self.scratch.layer_inputs[l].view(),
                    None,
                    B::reborrow(pos_buf),
                    s,
                )?;
            }
            LayerSavedActivations::AttnOnly(_) => {
                encode_decoder_mlp_forward_with_fp8(
                    &self.model,
                    layer,
                    &bufs,
                    None,
                    fp8_recompute.as_ref(),
                    batch,
                    None,
                    s,
                )?;
            }
            LayerSavedActivations::Full(_) => {}
        }

        // 2. Optional Gemma 2/3 post-feedforward RMSNorm backward
        let dh_for_down: B::View<'_> = if let (Some(post_ffn_w), Some(post_ffn_st)) = (
            layer.post_feedforward_layernorm.as_ref(),
            st.post_feedforward_layernorm.as_ref(),
        ) {
            ops.rmsnorm_inv_rms_bf16(
                batch,
                bufs.down_out.view(),
                self.scratch.inv_rms.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                bufs.down_out.view(),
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
                bufs.down_out.view(),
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
        self.encode_proj_backward(
            batch,
            l,
            Fp8ProjKind::Down,
            &layer.down_proj,
            dh_for_down,
            bufs.mlp_act.view(),
            st.down_proj.grad_f32.view(),
            self.scratch.d_mlp_act.view(),
            s,
            d,
            inter,
            0.0,
        )?;

        // 4. SwiGLU / GeGLU backward
        if cfg.use_geglu() {
            ops.geglu_bwd_bf16(
                batch,
                bufs.gate.view(),
                bufs.up.view(),
                self.scratch.d_mlp_act.view(),
                self.scratch.d_gate.view(),
                self.scratch.d_up.view(),
                s * inter,
            )?;
        } else {
            ops.swiglu_bwd_bf16(
                batch,
                bufs.gate.view(),
                bufs.up.view(),
                self.scratch.d_mlp_act.view(),
                self.scratch.d_gate.view(),
                self.scratch.d_up.view(),
                s * inter,
            )?;
        }
        batch.barrier()?;

        // 5. `gate_proj` & `up_proj` backward
        self.encode_proj_backward(
            batch,
            l,
            Fp8ProjKind::Gate,
            &layer.gate_proj,
            self.scratch.d_gate.view(),
            bufs.mlp_norm.view(),
            st.gate_proj.grad_f32.view(),
            self.scratch.d_mlp_norm.view(),
            s,
            inter,
            d,
            0.0,
        )?;
        self.encode_proj_backward(
            batch,
            l,
            Fp8ProjKind::Up,
            &layer.up_proj,
            self.scratch.d_up.view(),
            bufs.mlp_norm.view(),
            st.up_proj.grad_f32.view(),
            self.scratch.d_mlp_norm.view(),
            s,
            inter,
            d,
            1.0,
        )?;

        // 6. Pre-MLP RMSNorm backward
        ops.rmsnorm_inv_rms_bf16(
            batch,
            bufs.h_mid.view(),
            self.scratch.inv_rms.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.rmsnorm_bwd_dw_bf16(
            batch,
            bufs.h_mid.view(),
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
            bufs.h_mid.view(),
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
                bufs.o_out.view(),
                self.scratch.inv_rms.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                bufs.o_out.view(),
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
                bufs.o_out.view(),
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
        self.encode_proj_backward(
            batch,
            l,
            Fp8ProjKind::O,
            &layer.o_proj,
            dh_for_o,
            bufs.attn_out.view(),
            st.o_proj.grad_f32.view(),
            self.scratch.d_attn_out.view(),
            s,
            d,
            q_dim,
            0.0,
        )?;

        // 9. Single-launch varlen `cu_seqlens` Causal GQA SDPA backward
        let vp = SdpaVarlenParams {
            total_tokens: s as u32,
            n_heads: cfg.num_attention_heads as u32,
            kv_heads: cfg.num_key_value_heads as u32,
            head_dim: hd as u32,
            num_seqs: 0,
            max_seqlen: s as u32,
            scale: cfg.attn_scale(),
            accumulate_kv: 0,
        };
        ops.sdpa_bwd_varlen_with_lse_bf16(
            batch,
            bufs.q_rot.view(),
            bufs.k_rot.view(),
            bufs.v.view(),
            bufs.attn_out.view(),
            self.scratch.d_attn_out.view(),
            cu_seqlens,
            self.scratch.d_qr.view(),
            bufs.lse.view(),
            self.scratch.sdpa_delta.view(),
            self.scratch.d_kr_f32.view(),
            self.scratch.d_v_f32.view(),
            &vp,
        )?;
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
                bufs.q_raw.view(),
                self.scratch.inv_rms.view(),
                s_qh,
                hd,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                bufs.q_raw.view(),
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
                bufs.q_raw.view(),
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
                bufs.k_raw.view(),
                self.scratch.inv_rms.view(),
                s_kh,
                hd,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                bufs.k_raw.view(),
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
                bufs.k_raw.view(),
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

        // 13-14. `q_proj`, `k_proj`, `v_proj` weight & input gradients -> `d_x_norm`
        self.encode_proj_backward(
            batch,
            l,
            Fp8ProjKind::Q,
            &layer.q_proj,
            dq_view,
            bufs.x_norm.view(),
            st.q_proj.grad_f32.view(),
            self.scratch.d_x_norm.view(),
            s,
            q_dim,
            d,
            0.0,
        )?;
        self.encode_proj_backward(
            batch,
            l,
            Fp8ProjKind::K,
            &layer.k_proj,
            dk_view,
            bufs.x_norm.view(),
            st.k_proj.grad_f32.view(),
            self.scratch.d_x_norm.view(),
            s,
            kv_dim,
            d,
            1.0,
        )?;
        self.encode_proj_backward(
            batch,
            l,
            Fp8ProjKind::V,
            &layer.v_proj,
            self.scratch.d_v_bf16.view(),
            bufs.x_norm.view(),
            st.v_proj.grad_f32.view(),
            self.scratch.d_x_norm.view(),
            s,
            kv_dim,
            d,
            1.0,
        )?;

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
