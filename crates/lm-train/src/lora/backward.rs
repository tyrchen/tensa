//! GPU forward recomputation and analytical backward command encoders for [`CausalLoraTrainer`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::SdpaVarlenParams;

use super::{CausalLoraTrainer, LoraParam};
use crate::{
    checkpointing::LayerSavedActivations,
    decoder::{
        LayerAttnMode, encode_decoder_layer_forward_with_fp8, encode_decoder_mlp_forward_with_fp8,
    },
    error::Result,
    fp8_delayed::{
        Fp8DelayedState, Fp8ProjKind, Fp8ProjScaleSnapshot, Fp8StepTelemetry, Fp8TrainStats,
    },
    model::LinearWeight,
};

impl<B: Backend> CausalLoraTrainer<B> {
    /// Runtime telemetry for Delayed-Scaling FP8 training on frozen base projections (zero sync).
    #[must_use]
    pub fn fp8_stats(&self) -> Fp8TrainStats {
        self.fp8_state
            .as_ref()
            .map_or_else(Fp8TrainStats::default, Fp8DelayedState::stats)
    }

    /// Samples live [`Fp8StepTelemetry`] when Delayed-Scaling FP8 is enabled (`None` otherwise).
    /// Set `sync_amax = false` on hot steps for zero D2H syncs; `true` on log/audit steps.
    #[must_use]
    pub fn fp8_telemetry(&self, sync_amax: bool) -> Option<Fp8StepTelemetry> {
        let st = self.fp8_state.as_ref()?;
        Some(
            st.sample_telemetry(self.model.dev.as_ref(), sync_amax)
                .unwrap_or_else(|_| Fp8StepTelemetry::from_stats(st.stats(), 0, None)),
        )
    }

    /// Synchronizes host FP8 circuit-breaker flags with device state and returns per-projection
    /// delayed-scaling snapshots.
    ///
    /// # Errors
    ///
    /// Propagates device readback errors.
    pub fn sync_fp8_circuit_breakers(&self) -> Result<Vec<Fp8ProjScaleSnapshot>> {
        self.fp8_state.as_ref().map_or_else(
            || Ok(Vec::new()),
            |st| st.sync_circuit_breakers(self.model.dev.as_ref()),
        )
    }

    /// Forces all FP8 projections onto the native BF16 circuit-breaker fallback path.
    pub fn force_fp8_bf16_fallback(&mut self) {
        if let Some(ref st) = self.fp8_state {
            st.force_bf16_fallback();
            self.invalidate_step_graphs();
        }
    }

    /// Resets all FP8 delayed-scaling slots and clears BF16 circuit breakers.
    ///
    /// # Errors
    ///
    /// Propagates device write errors.
    pub fn reset_fp8_circuit_breakers(&mut self) -> Result<()> {
        if let Some(ref mut st) = self.fp8_state {
            st.reset_circuit_breakers(self.model.dev.as_ref())?;
            self.invalidate_step_graphs();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_base_backward_dx(
        &self,
        batch: &mut B::Batch,
        layer: usize,
        kind: Fp8ProjKind,
        weight: &LinearWeight<B>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dq_scratch: Option<B::View<'_>>,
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
                None,
                None,
                dx,
                dq_scratch,
                s,
                out_dim,
                in_dim,
                dx_beta,
            );
        }
        weight.backward_dx_with_scratch(
            &self.model.ops,
            batch,
            dy,
            dx,
            dq_scratch,
            s,
            out_dim,
            in_dim,
            dx_beta,
        )?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_full_forward(
        &self,
        batch: &mut B::Batch,
        ids_i32: B::View<'_>,
        pos_ids: B::View<'_>,
        cu_seqlens: B::View<'_>,
        s: usize,
        apply_lora: bool,
        save_activations: bool,
        neftune_noise: Option<(B::View<'_>, f32)>,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let ops = &self.model.ops;
        let num_layers = cfg.num_hidden_layers;

        // 1. Token embeddings -> `layer_inputs[0]` (+ optional NEFTune uniform noise during SFT)
        ops.embed_lookup_bf16(
            batch,
            ids_i32,
            self.model.embed_tokens.view(),
            self.scratch.layer_inputs[0].view(),
            s,
            cfg.hidden_size,
            cfg.vocab_size,
            1.0,
        )?;
        batch.barrier()?;
        if let Some((noise_view, mag)) = neftune_noise {
            ops.add_scaled_bf16(
                batch,
                self.scratch.layer_inputs[0].view(),
                noise_view,
                self.scratch.layer_inputs[0].view(),
                mag,
                s * cfg.hidden_size,
            )?;
            batch.barrier()?;
        }

        // 2. Layers 0..L
        for l in 0..num_layers {
            let h_in = self.scratch.layer_inputs[l].view();
            let h_out = if l + 1 < num_layers {
                self.scratch.layer_inputs[l + 1].view()
            } else {
                self.scratch.pre_final_hidden.view()
            };
            self.encode_layer_forward(
                batch,
                l,
                h_in,
                Some(h_out),
                B::reborrow(pos_ids),
                B::reborrow(cu_seqlens),
                s,
                apply_lora,
                save_activations,
            )?;
        }

        // 3. Final RMSNorm -> `final_hidden`
        ops.rmsnorm_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.final_hidden.view(),
            s,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_layer_forward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        h_in: B::View<'_>,
        h_out: Option<B::View<'_>>,
        pos_ids: B::View<'_>,
        cu_seqlens: B::View<'_>,
        s: usize,
        apply_lora: bool,
        use_layer_cache: bool,
    ) -> Result<()> {
        let ts = &self.scratch;
        let bufs = if use_layer_cache {
            ts.layer_decoder_bufs(l)
        } else {
            ts.shared_decoder_bufs()
        };
        let lora_add = apply_lora.then(|| {
            self.layers[l].as_layer_lora_add(self.config.scale(), &ts.lora_u, &ts.lora_delta)
        });
        let fp8_ctx = self
            .fp8_state
            .as_ref()
            .map(|fp8| fp8.layer_forward_ctx(l, use_layer_cache && h_out.is_some()));
        encode_decoder_layer_forward_with_fp8(
            &self.model,
            &self.model.layers[l],
            &self.rope,
            &bufs,
            lora_add.as_ref(),
            fp8_ctx.as_ref(),
            LayerAttnMode::PackedVarlen {
                cu_seqlens,
                num_seqs: 0,
                max_seqlen: s,
            },
            batch,
            h_in,
            h_out,
            pos_ids,
            s,
        )
    }

    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub(super) fn encode_layer_backward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        pos_ids: B::View<'_>,
        cu_seqlens: B::View<'_>,
        s: usize,
        propagate_dh: bool,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let ops = &self.model.ops;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let ts = &self.scratch;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let scale = self.config.scale();
        let dq_scratch = ts.dequant_w_scratch.as_ref().map(DeviceBuffer::view);
        let bufs = ts.layer_decoder_bufs(l);

        // 1. Recompute only what is not saved by `CheckpointingMode`:
        //    - `None` (Full ckpt): full layer forward (`h_out = None`)
        //    - `AttnOnly` (Selective): MLP half only from cached `h_mid`
        //    - `Full` (Off / uncheckpointed EveryK): zero recomputation!
        match &ts.layer_caches[l] {
            LayerSavedActivations::None => {
                self.encode_layer_forward(
                    batch,
                    l,
                    ts.layer_inputs[l].view(),
                    None,
                    B::reborrow(pos_ids),
                    B::reborrow(cu_seqlens),
                    s,
                    true,
                    false,
                )?;
            }
            LayerSavedActivations::AttnOnly(_) => {
                let lora_add = self.layers[l].as_layer_lora_add(scale, &ts.lora_u, &ts.lora_delta);
                let fp8_recompute = self
                    .fp8_state
                    .as_ref()
                    .map(|fp8| fp8.layer_forward_ctx(l, false));
                encode_decoder_mlp_forward_with_fp8(
                    &self.model,
                    layer,
                    &bufs,
                    Some(&lora_add),
                    fp8_recompute.as_ref(),
                    batch,
                    None,
                    s,
                )?;
            }
            LayerSavedActivations::Full(_) => {}
        }

        // 2. MLP backward: optional `post_feedforward_layernorm` -> `down_proj` -> `swiglu/geglu`
        //    -> `gate/up` -> `post_attention_layernorm`
        let dy_down = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
            ops.rmsnorm_bwd_bf16(
                batch,
                bufs.down_out.view(),
                post_ffn.view(),
                ts.dh.view(),
                ts.d_mlp_norm.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            ts.d_mlp_norm.view()
        } else {
            ts.dh.view()
        };
        self.encode_base_backward_dx(
            batch,
            l,
            Fp8ProjKind::Down,
            &layer.down_proj,
            B::reborrow(dy_down),
            ts.d_mlp_act.view(),
            dq_scratch.map(B::reborrow),
            s,
            d,
            inter,
            0.0,
        )?;
        if let Some(ref lp) = lora.down {
            self.encode_lora_bwd(
                batch,
                bufs.mlp_act.view(),
                dy_down,
                lp,
                ts.d_mlp_act.view(),
                s,
                scale,
            )?;
        }

        if cfg.use_geglu() {
            ops.geglu_bwd_bf16(
                batch,
                bufs.gate.view(),
                bufs.up.view(),
                ts.d_mlp_act.view(),
                ts.d_gate.view(),
                ts.d_up.view(),
                s * inter,
            )?;
        } else {
            ops.swiglu_bwd_bf16(
                batch,
                bufs.gate.view(),
                bufs.up.view(),
                ts.d_mlp_act.view(),
                ts.d_gate.view(),
                ts.d_up.view(),
                s * inter,
            )?;
        }
        batch.barrier()?;

        self.encode_base_backward_dx(
            batch,
            l,
            Fp8ProjKind::Gate,
            &layer.gate_proj,
            ts.d_gate.view(),
            ts.d_mlp_norm.view(),
            dq_scratch.map(B::reborrow),
            s,
            inter,
            d,
            0.0,
        )?;
        self.encode_base_backward_dx(
            batch,
            l,
            Fp8ProjKind::Up,
            &layer.up_proj,
            ts.d_up.view(),
            ts.d_mlp_norm.view(),
            dq_scratch.map(B::reborrow),
            s,
            inter,
            d,
            1.0,
        )?;
        if let Some(ref lp) = lora.gate {
            self.encode_lora_bwd(
                batch,
                bufs.mlp_norm.view(),
                ts.d_gate.view(),
                lp,
                ts.d_mlp_norm.view(),
                s,
                scale,
            )?;
        }
        if let Some(ref lp) = lora.up {
            self.encode_lora_bwd(
                batch,
                bufs.mlp_norm.view(),
                ts.d_up.view(),
                lp,
                ts.d_mlp_norm.view(),
                s,
                scale,
            )?;
        }

        // Accumulate MLP branch gradient directly into `dh` (`dh_mid = dh + rmsnorm_bwd(h_mid,
        // ...)`)
        ops.rmsnorm_bwd_bf16(
            batch,
            bufs.h_mid.view(),
            layer.post_attention_layernorm.view(),
            ts.d_mlp_norm.view(),
            ts.dh.view(),
            s,
            d,
            true,
            cfg.rms_norm_eps,
            1.0,
        )?;
        batch.barrier()?;

        // 3. Attention backward: optional `post_attention_subnorm` -> `o_proj` -> `sdpa_bwd_varlen`
        //    -> `rope_bwd` -> optional QK-norm bwd -> Q/K/V
        let dy_o = if let Some(ref post_attn) = layer.post_attention_subnorm {
            ops.rmsnorm_bwd_bf16(
                batch,
                bufs.o_out.view(),
                post_attn.view(),
                ts.dh.view(),
                ts.d_mlp_norm.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            ts.d_mlp_norm.view()
        } else {
            ts.dh.view()
        };
        self.encode_base_backward_dx(
            batch,
            l,
            Fp8ProjKind::O,
            &layer.o_proj,
            B::reborrow(dy_o),
            ts.d_attn_out.view(),
            dq_scratch.map(B::reborrow),
            s,
            d,
            q_dim,
            0.0,
        )?;
        if let Some(ref lp) = lora.o {
            self.encode_lora_bwd(
                batch,
                bufs.attn_out.view(),
                dy_o,
                lp,
                ts.d_attn_out.view(),
                s,
                scale,
            )?;
        }

        let vp = SdpaVarlenParams {
            total_tokens: s as u32,
            n_heads: cfg.num_attention_heads as u32,
            kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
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
            ts.d_attn_out.view(),
            cu_seqlens,
            ts.d_qr.view(),
            bufs.lse.view(),
            ts.sdpa_delta.view(),
            ts.d_kr_f32.view(),
            ts.d_v_f32.view(),
            &vp,
        )?;
        batch.barrier()?;

        ops.f32_to_bf16(batch, ts.d_kr_f32.view(), ts.d_kr_bf16.view(), s * kv_dim)?;
        ops.f32_to_bf16(batch, ts.d_v_f32.view(), ts.d_v_bf16.view(), s * kv_dim)?;
        batch.barrier()?;

        ops.rope_bwd_bf16(
            batch,
            ts.d_qr.view(),
            B::reborrow(pos_ids),
            self.rope.cos.view(),
            self.rope.sin.view(),
            ts.d_qn.view(),
            s,
            cfg.num_attention_heads,
            cfg.head_dim,
        )?;
        ops.rope_bwd_bf16(
            batch,
            ts.d_kr_bf16.view(),
            pos_ids,
            self.rope.cos.view(),
            self.rope.sin.view(),
            ts.d_kn.view(),
            s,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )?;
        batch.barrier()?;

        let d_q_view = if let Some(ref qn) = layer.q_norm {
            ops.rmsnorm_bwd_bf16(
                batch,
                bufs.q_raw.view(),
                qn.view(),
                ts.d_qn.view(),
                ts.d_q.view(),
                s * cfg.num_attention_heads,
                cfg.head_dim,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            ts.d_q.view()
        } else {
            ts.d_qn.view()
        };
        let d_k_view = if let Some(ref kn) = layer.k_norm {
            ops.rmsnorm_bwd_bf16(
                batch,
                bufs.k_raw.view(),
                kn.view(),
                ts.d_kn.view(),
                ts.d_k.view(),
                s * cfg.num_key_value_heads,
                cfg.head_dim,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            ts.d_k.view()
        } else {
            ts.d_kn.view()
        };
        if layer.q_norm.is_some() || layer.k_norm.is_some() {
            batch.barrier()?;
        }

        // Accumulate d_x_norm from Q, K, V base + LoRA
        if propagate_dh {
            self.encode_base_backward_dx(
                batch,
                l,
                Fp8ProjKind::Q,
                &layer.q_proj,
                B::reborrow(d_q_view),
                ts.d_x_norm.view(),
                dq_scratch.map(B::reborrow),
                s,
                q_dim,
                d,
                0.0,
            )?;
            self.encode_base_backward_dx(
                batch,
                l,
                Fp8ProjKind::K,
                &layer.k_proj,
                B::reborrow(d_k_view),
                ts.d_x_norm.view(),
                dq_scratch.map(B::reborrow),
                s,
                kv_dim,
                d,
                1.0,
            )?;
            self.encode_base_backward_dx(
                batch,
                l,
                Fp8ProjKind::V,
                &layer.v_proj,
                ts.d_v_bf16.view(),
                ts.d_x_norm.view(),
                dq_scratch,
                s,
                kv_dim,
                d,
                1.0,
            )?;
        }
        if let Some(ref lp) = lora.q {
            self.encode_lora_bwd_opt_dx(
                batch,
                bufs.x_norm.view(),
                d_q_view,
                lp,
                propagate_dh.then(|| ts.d_x_norm.view()),
                s,
                scale,
            )?;
        }
        if let Some(ref lp) = lora.k {
            self.encode_lora_bwd_opt_dx(
                batch,
                bufs.x_norm.view(),
                d_k_view,
                lp,
                propagate_dh.then(|| ts.d_x_norm.view()),
                s,
                scale,
            )?;
        }
        if let Some(ref lp) = lora.v {
            self.encode_lora_bwd_opt_dx(
                batch,
                bufs.x_norm.view(),
                ts.d_v_bf16.view(),
                lp,
                propagate_dh.then(|| ts.d_x_norm.view()),
                s,
                scale,
            )?;
        }

        if propagate_dh {
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.layer_inputs[l].view(),
                layer.input_layernorm.view(),
                ts.d_x_norm.view(),
                ts.dh.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                1.0,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lora_bwd(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dy: B::View<'_>,
        lp: &LoraParam<B>,
        dx: B::View<'_>,
        m: usize,
        scale: f32,
    ) -> Result<()> {
        self.encode_lora_bwd_opt_dx(batch, x, dy, lp, Some(dx), m, scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lora_bwd_opt_dx(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dy: B::View<'_>,
        lp: &LoraParam<B>,
        dx: Option<B::View<'_>>,
        m: usize,
        scale: f32,
    ) -> Result<()> {
        let ops = &self.model.ops;
        let is_cuda = self.model.is_cuda;
        let dummy = self.model.dummy_bias.view();
        // u[m, r] = x[m, in] @ A[r, in]^T
        ops.bf16_gemm_nt(
            batch,
            B::reborrow(x),
            lp.a_bf16.view(),
            None,
            dummy,
            self.scratch.lora_u.view(),
            m,
            lp.rank,
            lp.in_dim,
            is_cuda,
        )?;
        batch.barrier()?;
        // dB_f32[out, r] += scale * dy[m, out]^T @ u[m, r]
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dy),
            self.scratch.lora_u.view(),
            lp.b_grad.view(),
            lp.out_dim,
            m,
            lp.rank,
            scale,
            1.0,
            false,
        )?;
        // du[m, r] = scale * dy[m, out] @ B[out, r]
        ops.bf16_gemm_nn(
            batch,
            dy,
            lp.b_bf16.view(),
            self.scratch.lora_du.view(),
            m,
            lp.out_dim,
            lp.rank,
            scale,
            0.0,
            false,
        )?;
        batch.barrier()?;
        // dA_f32[r, in] += du[m, r]^T @ x[m, in]
        ops.bf16_gemm_tn_f32(
            batch,
            self.scratch.lora_du.view(),
            x,
            lp.a_grad.view(),
            lp.rank,
            m,
            lp.in_dim,
            1.0,
            1.0,
            false,
        )?;
        if let Some(dx_v) = dx {
            // dx[m, in] += du[m, r] @ A[r, in]
            ops.bf16_gemm_nn(
                batch,
                self.scratch.lora_du.view(),
                lp.a_bf16.view(),
                dx_v,
                m,
                lp.rank,
                lp.in_dim,
                1.0,
                1.0,
                false,
            )?;
        }
        batch.barrier()?;
        Ok(())
    }
}
