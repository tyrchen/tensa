//! Text projection and 28-layer Qwen3 Talker Backbone GPU encoding helpers.

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{AudioInferBiasActParams, InferCausalAttnParams, InferQkRopeParams};

use super::{
    cache::{TalkerCache, TalkerScratch},
    engine::TalkerEngine,
};
use crate::{error::Result, ops::Llada3Ops, talker_weights::TalkerWeights};

impl<B: Backend> TalkerEngine<B> {
    pub(super) fn encode_embed_text(
        ops: &Llada3Ops<B>,
        w: &TalkerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        seq_len: usize,
        out_view: B::View<'_>,
    ) -> Result<()> {
        let tc = &w.cfg.talker_config;
        ops.embed_bf16(
            batch,
            s.id_in.slice(0, seq_len * 4)?,
            w.text_embedding.view(),
            s.text_emb_tmp.slice(0, seq_len * tc.text_hidden_size * 2)?,
            seq_len,
            tc.text_hidden_size,
            tc.text_vocab_size,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &w.text_projection.fc1,
            s.text_emb_tmp.slice(0, seq_len * tc.text_hidden_size * 2)?,
            s.text_proj_tmp
                .slice(0, seq_len * tc.text_hidden_size * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        if let Some(ref bias1) = w.text_projection.fc1_bias {
            ops.audio.add_bias_act(
                batch,
                s.text_proj_tmp
                    .slice(0, seq_len * tc.text_hidden_size * 2)?,
                bias1.view(),
                ops.dummy_view(),
                AudioInferBiasActParams {
                    m: seq_len as u32,
                    n: tc.text_hidden_size as u32,
                    mode: 0,
                },
            )?;
            batch.barrier()?;
        }
        ops.audio.silu_act(
            batch,
            s.text_proj_tmp
                .slice(0, seq_len * tc.text_hidden_size * 2)?,
            (seq_len * tc.text_hidden_size) as u32,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &w.text_projection.fc2,
            s.text_proj_tmp
                .slice(0, seq_len * tc.text_hidden_size * 2)?,
            B::reborrow(out_view),
            seq_len,
        )?;
        batch.barrier()?;
        if let Some(ref bias2) = w.text_projection.fc2_bias {
            ops.audio.add_bias_act(
                batch,
                out_view,
                bias2.view(),
                ops.dummy_view(),
                AudioInferBiasActParams {
                    m: seq_len as u32,
                    n: tc.hidden_size as u32,
                    mode: 0,
                },
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_backbone(
        ops: &Llada3Ops<B>,
        w: &TalkerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        start_pos: usize,
        seq_len: usize,
        cache: &TalkerCache<B>,
        compute_logits: bool,
    ) -> Result<()> {
        let tc = &w.cfg.talker_config;
        let h = tc.hidden_size;
        let q_w = tc.num_attention_heads * tc.head_dim;
        let kv_w = tc.num_key_value_heads * tc.head_dim;
        let qkv_w = q_w + 2 * kv_w;
        let scale = 1.0 / (tc.head_dim as f32).sqrt();

        for (idx, layer) in w.backbone_layers.iter().enumerate() {
            ops.rmsnorm_bf16(
                batch,
                s.hidden.slice(0, seq_len * h * 2)?,
                layer.input_norm.view(),
                s.norm.slice(0, seq_len * h * 2)?,
                seq_len,
                h,
                tc.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.linear_weight(
                batch,
                &layer.qkv_proj,
                s.norm.slice(0, seq_len * h * 2)?,
                s.qkv.slice(0, seq_len * qkv_w * 2)?,
                seq_len,
            )?;
            batch.barrier()?;
            ops.infer.qk_norm_rope_scatter_kv(
                batch,
                s.qkv.slice(0, seq_len * qkv_w * 2)?,
                layer.q_norm.view(),
                layer.k_norm.view(),
                s.rope_pos.slice(0, seq_len * 4)?,
                s.write_slots.slice(0, seq_len * 4)?,
                s.q_out.slice(0, seq_len * q_w * 2)?,
                cache.backbone_kv[idx].k_pool.view(),
                cache.backbone_kv[idx].v_pool.view(),
                InferQkRopeParams {
                    m: seq_len as u32,
                    n_heads: tc.num_attention_heads as u32,
                    n_kv: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    eps: tc.rms_norm_eps,
                    rope_theta: tc.rope_theta,
                    has_qk_norm: 1,
                },
            )?;
            batch.barrier()?;
            ops.infer.causal_gqa_attn(
                batch,
                s.q_out.slice(0, seq_len * q_w * 2)?,
                cache.backbone_kv[idx].k_pool.view(),
                cache.backbone_kv[idx].v_pool.view(),
                s.attn_out.slice(0, seq_len * q_w * 2)?,
                InferCausalAttnParams {
                    m: seq_len as u32,
                    start_pos: start_pos as u32,
                    n_heads: tc.num_attention_heads as u32,
                    n_kv: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    scale,
                },
            )?;
            batch.barrier()?;
            ops.linear_weight(
                batch,
                &layer.o_proj,
                s.attn_out.slice(0, seq_len * q_w * 2)?,
                s.proj_out.slice(0, seq_len * h * 2)?,
                seq_len,
            )?;
            batch.barrier()?;
            ops.infer.residual_add(
                batch,
                s.hidden.slice(0, seq_len * h * 2)?,
                s.proj_out.slice(0, seq_len * h * 2)?,
                (seq_len * h) as u32,
            )?;
            batch.barrier()?;

            // SwiGLU MLP
            ops.rmsnorm_bf16(
                batch,
                s.hidden.slice(0, seq_len * h * 2)?,
                layer.post_norm.view(),
                s.norm.slice(0, seq_len * h * 2)?,
                seq_len,
                h,
                tc.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.linear_weight(
                batch,
                &layer.gate_proj,
                s.norm.slice(0, seq_len * h * 2)?,
                s.ffn_gate.slice(0, seq_len * tc.intermediate_size * 2)?,
                seq_len,
            )?;
            ops.linear_weight(
                batch,
                &layer.up_proj,
                s.norm.slice(0, seq_len * h * 2)?,
                s.ffn_up.slice(0, seq_len * tc.intermediate_size * 2)?,
                seq_len,
            )?;
            batch.barrier()?;
            ops.swiglu_bf16(
                batch,
                s.ffn_gate.slice(0, seq_len * tc.intermediate_size * 2)?,
                s.ffn_up.slice(0, seq_len * tc.intermediate_size * 2)?,
                s.ffn_mid.slice(0, seq_len * tc.intermediate_size * 2)?,
                seq_len * tc.intermediate_size,
            )?;
            batch.barrier()?;
            ops.linear_weight(
                batch,
                &layer.down_proj,
                s.ffn_mid.slice(0, seq_len * tc.intermediate_size * 2)?,
                s.proj_out.slice(0, seq_len * h * 2)?,
                seq_len,
            )?;
            batch.barrier()?;
            ops.infer.residual_add(
                batch,
                s.hidden.slice(0, seq_len * h * 2)?,
                s.proj_out.slice(0, seq_len * h * 2)?,
                (seq_len * h) as u32,
            )?;
            batch.barrier()?;
        }

        ops.rmsnorm_bf16(
            batch,
            s.hidden.slice(0, seq_len * h * 2)?,
            w.backbone_norm.view(),
            s.final_hidden.slice(0, seq_len * h * 2)?,
            seq_len,
            h,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        if compute_logits {
            let last_off = (seq_len - 1) * h * 2;
            ops.linear_weight(
                batch,
                &w.codec_head,
                s.final_hidden.slice(last_off, h * 2)?,
                s.codec_logits.view(),
                1,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }
}
