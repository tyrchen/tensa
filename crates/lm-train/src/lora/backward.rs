//! GPU forward recomputation and analytical backward command encoders for [`CausalLoraTrainer`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{SdpaBwdParams, SdpaMaskMode};

use super::{CausalLoraTrainer, LoraParam, PackedSeq};
use crate::{
    decoder::{DecoderLayerBuffers, LayerAttnMode, encode_decoder_layer_forward},
    error::Result,
};

impl<B: Backend> CausalLoraTrainer<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_full_forward(
        &self,
        batch: &mut B::Batch,
        ids_i32: B::View<'_>,
        pos_ids: B::View<'_>,
        segs: &[PackedSeq],
        s: usize,
        apply_lora: bool,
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
                segs,
                s,
                apply_lora,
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
        segs: &[PackedSeq],
        s: usize,
        apply_lora: bool,
    ) -> Result<()> {
        let ts = &self.scratch;
        let bufs = DecoderLayerBuffers {
            x_norm: &ts.x_norm,
            q_raw: &ts.q_raw,
            q_normed: &ts.q_normed,
            q_rot: &ts.q_rot,
            k_raw: &ts.k_raw,
            k_normed: &ts.k_normed,
            k_rot: &ts.k_rot,
            v: &ts.v,
            attn_out: &ts.attn_out,
            lse: &ts.lse,
            o_out: &ts.o_out,
            h_mid: &ts.h_mid,
            mlp_norm: &ts.mlp_norm,
            gate: &ts.gate,
            up: &ts.up,
            mlp_act: &ts.mlp_act,
            down_out: &ts.down_out,
            post_ffn_tmp: &ts.d_mlp_norm,
        };
        let lora_add = apply_lora.then(|| {
            self.layers[l].as_layer_lora_add(self.config.scale(), &ts.lora_u, &ts.lora_delta)
        });
        encode_decoder_layer_forward(
            &self.model,
            &self.model.layers[l],
            &self.rope,
            &bufs,
            lora_add.as_ref(),
            LayerAttnMode::Packed { segs },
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
        segs: &[PackedSeq],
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

        // 1. Recompute layer `l` forward activations up to `mlp_act` (`h_out = None` skips unused
        //    `down_proj` + residual add).
        self.encode_layer_forward(
            batch,
            l,
            ts.layer_inputs[l].view(),
            None,
            B::reborrow(pos_ids),
            segs,
            s,
            true,
        )?;

        // 2. MLP backward: optional `post_feedforward_layernorm` -> `down_proj` -> `swiglu/geglu`
        //    -> `gate/up` -> `post_attention_layernorm`
        let dy_down = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.down_out.view(),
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
        layer.down_proj.backward_dx(
            ops,
            batch,
            B::reborrow(dy_down),
            ts.d_mlp_act.view(),
            s,
            d,
            inter,
            0.0,
        )?;
        batch.barrier()?;
        if let Some(ref lp) = lora.down {
            self.encode_lora_bwd(
                batch,
                ts.mlp_act.view(),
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
                ts.gate.view(),
                ts.up.view(),
                ts.d_mlp_act.view(),
                ts.d_gate.view(),
                ts.d_up.view(),
                s * inter,
            )?;
        } else {
            ops.swiglu_bwd_bf16(
                batch,
                ts.gate.view(),
                ts.up.view(),
                ts.d_mlp_act.view(),
                ts.d_gate.view(),
                ts.d_up.view(),
                s * inter,
            )?;
        }
        batch.barrier()?;

        layer.gate_proj.backward_dx(
            ops,
            batch,
            ts.d_gate.view(),
            ts.d_mlp_norm.view(),
            s,
            inter,
            d,
            0.0,
        )?;
        batch.barrier()?;
        layer.up_proj.backward_dx(
            ops,
            batch,
            ts.d_up.view(),
            ts.d_mlp_norm.view(),
            s,
            inter,
            d,
            1.0,
        )?;
        batch.barrier()?;
        if let Some(ref lp) = lora.gate {
            self.encode_lora_bwd(
                batch,
                ts.mlp_norm.view(),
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
                ts.mlp_norm.view(),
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
            ts.h_mid.view(),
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

        // 3. Attention backward: optional `post_attention_subnorm` -> `o_proj` -> `sdpa_bwd` ->
        //    `rope_bwd` -> optional QK-norm bwd -> Q/K/V
        let dy_o = if let Some(ref post_attn) = layer.post_attention_subnorm {
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.o_out.view(),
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
        layer.o_proj.backward_dx(
            ops,
            batch,
            B::reborrow(dy_o),
            ts.d_attn_out.view(),
            s,
            d,
            q_dim,
            0.0,
        )?;
        batch.barrier()?;
        if let Some(ref lp) = lora.o {
            self.encode_lora_bwd(
                batch,
                ts.attn_out.view(),
                dy_o,
                lp,
                ts.d_attn_out.view(),
                s,
                scale,
            )?;
        }

        let n_heads = cfg.num_attention_heads;
        for seg in segs {
            let sdpa_bwd_p = SdpaBwdParams {
                q_len: seg.len as u32,
                kv_len: seg.len as u32,
                n_heads: n_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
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
                ts.q_rot
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.k_rot
                    .slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                ts.v.slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                ts.attn_out
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.d_attn_out
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.d_qr.slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.lse
                    .slice(seg.offset * n_heads * 4, seg.len * n_heads * 4)?,
                ts.sdpa_delta
                    .slice(seg.offset * n_heads * 4, seg.len * n_heads * 4)?,
                &sdpa_bwd_p,
            )?;
        }
        batch.barrier()?;
        for seg in segs {
            let sdpa_bwd_p = SdpaBwdParams {
                q_len: seg.len as u32,
                kv_len: seg.len as u32,
                n_heads: n_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale: cfg.attn_scale(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            ops.sdpa_bwd_dkv_bf16(
                batch,
                ts.q_rot
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.k_rot
                    .slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                ts.v.slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                ts.d_attn_out
                    .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                ts.lse
                    .slice(seg.offset * n_heads * 4, seg.len * n_heads * 4)?,
                ts.sdpa_delta
                    .slice(seg.offset * n_heads * 4, seg.len * n_heads * 4)?,
                ts.d_kr_f32
                    .slice(seg.offset * kv_dim * 4, seg.len * kv_dim * 4)?,
                ts.d_v_f32
                    .slice(seg.offset * kv_dim * 4, seg.len * kv_dim * 4)?,
                &sdpa_bwd_p,
            )?;
        }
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
                ts.q_raw.view(),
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
                ts.k_raw.view(),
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
            layer.q_proj.backward_dx(
                ops,
                batch,
                B::reborrow(d_q_view),
                ts.d_x_norm.view(),
                s,
                q_dim,
                d,
                0.0,
            )?;
            batch.barrier()?;
            layer.k_proj.backward_dx(
                ops,
                batch,
                B::reborrow(d_k_view),
                ts.d_x_norm.view(),
                s,
                kv_dim,
                d,
                1.0,
            )?;
            batch.barrier()?;
            layer.v_proj.backward_dx(
                ops,
                batch,
                ts.d_v_bf16.view(),
                ts.d_x_norm.view(),
                s,
                kv_dim,
                d,
                1.0,
            )?;
            batch.barrier()?;
        }
        if let Some(ref lp) = lora.q {
            self.encode_lora_bwd_opt_dx(
                batch,
                ts.x_norm.view(),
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
                ts.x_norm.view(),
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
                ts.x_norm.view(),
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
