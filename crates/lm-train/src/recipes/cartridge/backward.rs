//! Prefixed forward and full L-layer frozen-backbone backward encoders for [`CartridgeTrainer`].
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{SdpaBwdParams, SdpaMaskMode};

use super::CartridgeTrainer;
use crate::{
    decoder::{DecoderLayerBuffers, LayerAttnMode, encode_decoder_layer_forward},
    error::Result,
    lora::PackedSeq,
};

impl<B: Backend> CartridgeTrainer<B> {
    pub(super) fn accumulate_prefix_grad_from_host(&mut self) -> Result<()> {
        let n = self.prefix_f32.len();
        let bytes = self.scratch.prefix_grad_host.as_bytes()?;
        for (dst, &pair) in self
            .grad_acc
            .iter_mut()
            .zip(bytes[..n * 2].as_chunks::<2>().0)
        {
            *dst += f64::from(bf16::from_le_bytes(pair).to_f32());
        }
        Ok(())
    }

    pub(super) fn encode_prefixed_forward(
        &self,
        batch: &mut B::Batch,
        ids_i32: B::View<'_>,
        pos_ids: B::View<'_>,
        k: usize,
        s: usize,
    ) -> Result<()> {
        let cfg = self.model.config();
        let ops = &self.model.ops;
        let d = cfg.hidden_size;
        let total_s = k + s;

        // 1. Place learnable prefix slots at rows [0..k] and token embeddings at rows [k..k+s]
        ops.copy_rows_bf16(
            batch,
            self.prefix_bf16.view(),
            self.scratch.layer_inputs[0].view(),
            k,
            d,
            0,
            0,
        )?;
        ops.embed_lookup_bf16(
            batch,
            ids_i32,
            self.model.embed_tokens.view(),
            self.scratch.layer_inputs[0].slice(k * d * 2, s * d * 2)?,
            s,
            d,
            cfg.vocab_size,
            1.0,
        )?;
        batch.barrier()?;

        // 2. Layers 0..L
        let num_layers = cfg.num_hidden_layers;
        for l in 0..num_layers {
            let h_in = self.scratch.layer_inputs[l].view();
            let h_out = if l + 1 < num_layers {
                self.scratch.layer_inputs[l + 1].view()
            } else {
                self.scratch.pre_final_hidden.view()
            };
            self.encode_layer_fwd(batch, l, h_in, Some(h_out), B::reborrow(pos_ids), total_s)?;
        }

        // 3. Final RMSNorm
        ops.rmsnorm_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.final_hidden.view(),
            total_s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_fwd(
        &self,
        batch: &mut B::Batch,
        l: usize,
        h_in: B::View<'_>,
        h_out: Option<B::View<'_>>,
        pos_ids: B::View<'_>,
        s: usize,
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
            dequant_w_scratch: None,
        };
        let segs = [PackedSeq { offset: 0, len: s }];
        encode_decoder_layer_forward(
            &self.model,
            &self.model.layers[l],
            &self.rope,
            &bufs,
            None,
            LayerAttnMode::Packed { segs: &segs },
            batch,
            h_in,
            h_out,
            pos_ids,
            s,
        )
    }

    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub(super) fn encode_backward_to_prefix(
        &self,
        batch: &mut B::Batch,
        pos_ids: B::View<'_>,
        k: usize,
        total_s: usize,
    ) -> Result<()> {
        let cfg = self.model.config();
        let ops = &self.model.ops;
        let ts = &self.scratch;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;

        // Final RMSNorm backward -> `dh[total_s, D]`
        ops.rmsnorm_bwd_bf16(
            batch,
            ts.pre_final_hidden.view(),
            self.model.final_norm.view(),
            ts.d_final.view(),
            ts.dh.view(),
            total_s,
            d,
            true,
            cfg.rms_norm_eps,
            0.0,
        )?;
        batch.barrier()?;

        // Reverse sweep through ALL layers `L-1 ..= 0`, propagating `dh` all the way to layer-0
        // input!
        for l in (0..cfg.num_hidden_layers).rev() {
            let layer = &self.model.layers[l];
            self.encode_layer_fwd(
                batch,
                l,
                ts.layer_inputs[l].view(),
                None,
                B::reborrow(pos_ids),
                total_s,
            )?;

            let dy_down = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
                ops.rmsnorm_bwd_bf16(
                    batch,
                    ts.down_out.view(),
                    post_ffn.view(),
                    ts.dh.view(),
                    ts.d_mlp_norm.view(),
                    total_s,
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
                dy_down,
                ts.d_mlp_act.view(),
                total_s,
                d,
                inter,
                0.0,
            )?;
            batch.barrier()?;
            if cfg.use_geglu() {
                ops.geglu_bwd_bf16(
                    batch,
                    ts.gate.view(),
                    ts.up.view(),
                    ts.d_mlp_act.view(),
                    ts.d_gate.view(),
                    ts.d_up.view(),
                    total_s * inter,
                )?;
            } else {
                ops.swiglu_bwd_bf16(
                    batch,
                    ts.gate.view(),
                    ts.up.view(),
                    ts.d_mlp_act.view(),
                    ts.d_gate.view(),
                    ts.d_up.view(),
                    total_s * inter,
                )?;
            }
            batch.barrier()?;
            layer.gate_proj.backward_dx(
                ops,
                batch,
                ts.d_gate.view(),
                ts.d_mlp_norm.view(),
                total_s,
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
                total_s,
                inter,
                d,
                1.0,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.h_mid.view(),
                layer.post_attention_layernorm.view(),
                ts.d_mlp_norm.view(),
                ts.dh.view(),
                total_s,
                d,
                true,
                cfg.rms_norm_eps,
                1.0,
            )?;
            batch.barrier()?;

            let dy_o = if let Some(ref post_attn) = layer.post_attention_subnorm {
                ops.rmsnorm_bwd_bf16(
                    batch,
                    ts.o_out.view(),
                    post_attn.view(),
                    ts.dh.view(),
                    ts.d_mlp_norm.view(),
                    total_s,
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
                dy_o,
                ts.d_attn_out.view(),
                total_s,
                d,
                q_dim,
                0.0,
            )?;
            batch.barrier()?;

            let sdpa_bwd_p = SdpaBwdParams {
                q_len: total_s as u32,
                kv_len: total_s as u32,
                n_heads: cfg.num_attention_heads as u32,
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
                ts.q_rot.view(),
                ts.k_rot.view(),
                ts.v.view(),
                ts.attn_out.view(),
                ts.d_attn_out.view(),
                ts.d_qr.view(),
                ts.lse.view(),
                ts.sdpa_delta.view(),
                &sdpa_bwd_p,
            )?;
            batch.barrier()?;
            ops.sdpa_bwd_dkv_bf16(
                batch,
                ts.q_rot.view(),
                ts.k_rot.view(),
                ts.v.view(),
                ts.d_attn_out.view(),
                ts.lse.view(),
                ts.sdpa_delta.view(),
                ts.d_kr_f32.view(),
                ts.d_v_f32.view(),
                &sdpa_bwd_p,
            )?;
            batch.barrier()?;
            ops.f32_to_bf16(
                batch,
                ts.d_kr_f32.view(),
                ts.d_kr_bf16.view(),
                total_s * kv_dim,
            )?;
            ops.f32_to_bf16(
                batch,
                ts.d_v_f32.view(),
                ts.d_v_bf16.view(),
                total_s * kv_dim,
            )?;
            batch.barrier()?;

            ops.rope_bwd_bf16(
                batch,
                ts.d_qr.view(),
                B::reborrow(pos_ids),
                self.rope.cos.view(),
                self.rope.sin.view(),
                ts.d_qn.view(),
                total_s,
                cfg.num_attention_heads,
                cfg.head_dim,
            )?;
            ops.rope_bwd_bf16(
                batch,
                ts.d_kr_bf16.view(),
                B::reborrow(pos_ids),
                self.rope.cos.view(),
                self.rope.sin.view(),
                ts.d_kn.view(),
                total_s,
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
                    total_s * cfg.num_attention_heads,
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
                    total_s * cfg.num_key_value_heads,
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

            layer.q_proj.backward_dx(
                ops,
                batch,
                d_q_view,
                ts.d_x_norm.view(),
                total_s,
                q_dim,
                d,
                0.0,
            )?;
            batch.barrier()?;
            layer.k_proj.backward_dx(
                ops,
                batch,
                d_k_view,
                ts.d_x_norm.view(),
                total_s,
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
                total_s,
                kv_dim,
                d,
                1.0,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.layer_inputs[l].view(),
                layer.input_layernorm.view(),
                ts.d_x_norm.view(),
                ts.dh.view(),
                total_s,
                d,
                true,
                cfg.rms_norm_eps,
                1.0,
            )?;
            batch.barrier()?;
        }

        // Copy layer-0 prefix input gradient `dh[0..k, D]` to host buffer
        ops.copy_rows_bf16(batch, ts.dh.view(), ts.prefix_grad_host.view(), k, d, 0, 0)?;
        Ok(())
    }
}
