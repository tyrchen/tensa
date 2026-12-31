//! GPU kernel encoding helpers for causal 1D convolutions and the Sliding-Window Pre-Transformer.

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    AudioInferAdaLnZeroParams, AudioInferCacheExtractParams, AudioInferCausalConv1dParams,
    AudioInferConv1dIm2ColParams, AudioInferGemmOutToCtParams, InferPagedAttnParams, MlaRopeLayout,
};

use super::{
    decoder::Code2WavDecoder,
    state::{Code2WavScratch, Code2WavStreamState, DoubleBuf},
    weights::{CausalConv1dWeights, Code2WavWeights},
};
use crate::{error::Result, ops::Llada3Ops};

impl<B: Backend> Code2WavDecoder<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_causal_conv1d(
        ops: &Llada3Ops<B>,
        scratch: &Code2WavScratch<B>,
        conv: &CausalConv1dWeights<B>,
        x_view: B::View<'_>,
        y_view: B::View<'_>,
        cache_slot: &mut DoubleBuf<B>,
        seq_len: usize,
        has_prev: bool,
        batch: &mut B::Batch,
    ) -> Result<()> {
        let pad = conv.pad_len();
        let bias_v = conv
            .bias
            .as_ref()
            .map_or_else(|| ops.dummy_view(), DeviceBuffer::view);
        {
            let (prev_cache, next_cache) = cache_slot.views();
            let cache_v = if pad > 0 {
                B::reborrow(prev_cache)
            } else {
                ops.dummy_view()
            };
            if let Some(ref w_bf16) = conv.weight_bf16
                && conv.groups == 1
                && seq_len >= 4
            {
                let k_eff = conv.c_in * conv.kernel_size;
                let col_bytes = seq_len * k_eff * 2;
                let out_bytes = seq_len * conv.c_out * 2;
                ops.audio.conv1d_im2col_f32_to_act(
                    batch,
                    B::reborrow(x_view),
                    cache_v,
                    scratch.conv_col_bf16.slice(0, col_bytes)?,
                    AudioInferConv1dIm2ColParams {
                        c_in: conv.c_in as u32,
                        seq_len: seq_len as u32,
                        t_start: 0,
                        t_count: seq_len as u32,
                        cache_len: pad as u32,
                        kernel_size: conv.kernel_size as u32,
                        dilation: conv.dilation as u32,
                        right_pad: 0,
                    },
                )?;
                batch.barrier()?;
                ops.linear_bf16(
                    batch,
                    scratch.conv_col_bf16.slice(0, col_bytes)?,
                    w_bf16.view(),
                    scratch.conv_out_bf16.slice(0, out_bytes)?,
                    seq_len,
                    k_eff,
                    conv.c_out,
                )?;
                batch.barrier()?;
                ops.audio.gemm_out_to_ct_f32(
                    batch,
                    scratch.conv_out_bf16.slice(0, out_bytes)?,
                    bias_v,
                    y_view,
                    AudioInferGemmOutToCtParams {
                        c_out: conv.c_out as u32,
                        seq_len: seq_len as u32,
                        t_start: 0,
                        t_count: seq_len as u32,
                        has_bias: u32::from(conv.bias.is_some()),
                        pad: 0,
                    },
                )?;
            } else {
                ops.audio.causal_conv1d_step_f32(
                    batch,
                    B::reborrow(x_view),
                    cache_v,
                    conv.weight.view(),
                    bias_v,
                    y_view,
                    AudioInferCausalConv1dParams {
                        c_in: conv.c_in as u32,
                        c_out: conv.c_out as u32,
                        seq_len: seq_len as u32,
                        kernel_size: conv.kernel_size as u32,
                        dilation: conv.dilation as u32,
                        groups: conv.groups as u32,
                        cache_len: pad as u32,
                        right_pad: 0,
                        has_bias: u32::from(conv.bias.is_some()),
                    },
                )?;
            }
            if pad > 0 {
                ops.audio.extract_conv_cache_f32(
                    batch,
                    x_view,
                    prev_cache,
                    next_cache,
                    AudioInferCacheExtractParams {
                        c_in: conv.c_in as u32,
                        seq_len: seq_len as u32,
                        commit_len: seq_len as u32,
                        cache_len: pad as u32,
                        has_prev: u32::from(has_prev),
                        pad: 0,
                    },
                )?;
            }
        }
        batch.barrier()?;
        Ok(())
    }

    pub(super) fn encode_pre_transformer(
        ops: &Llada3Ops<B>,
        w: &Code2WavWeights<B>,
        s: &Code2WavScratch<B>,
        state: &Code2WavStreamState<B>,
        num_frames: usize,
        batch: &mut B::Batch,
    ) -> Result<()> {
        let cfg = &w.cfg;
        let h = cfg.hidden_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let qkv_w = q_w + 2 * kv_w;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let ring = state.ring_cap;

        ops.linear_f32(
            batch,
            s.pt_btd.slice(0, num_frames * cfg.latent_dim * 4)?,
            w.pt_in_w.view(),
            Some(w.pt_in_b.view()),
            s.pt_h.slice(0, num_frames * h * 4)?,
            num_frames,
            cfg.latent_dim,
            h,
        )?;
        batch.barrier()?;

        for (layer_idx, layer) in w.pt_layers.iter().enumerate() {
            ops.rmsnorm_f32(
                batch,
                s.pt_h.slice(0, num_frames * h * 4)?,
                layer.input_norm.view(),
                s.pt_norm.slice(0, num_frames * h * 4)?,
                num_frames,
                h,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.linear_f32(
                batch,
                s.pt_norm.slice(0, num_frames * h * 4)?,
                layer.qkv_w.view(),
                None,
                s.pt_qkv.slice(0, num_frames * qkv_w * 4)?,
                num_frames,
                h,
                qkv_w,
            )?;
            batch.barrier()?;

            // Cast Q/K/V slices to BF16, apply half-split RoPE, write circular KV slots
            for t in 0..num_frames {
                let row_b = t * qkv_w * 4;
                ops.f32_to_bf16(
                    batch,
                    s.pt_qkv.slice(row_b, q_w * 4)?,
                    s.pt_q_bf16.slice(t * q_w * 2, q_w * 2)?,
                    q_w,
                )?;
                ops.f32_to_bf16(
                    batch,
                    s.pt_qkv.slice(row_b + q_w * 4, kv_w * 4)?,
                    s.pt_k_bf16.slice(t * kv_w * 2, kv_w * 2)?,
                    kv_w,
                )?;
                let slot = (state.frame_index + t) % ring;
                ops.f32_to_bf16(
                    batch,
                    s.pt_qkv.slice(row_b + (q_w + kv_w) * 4, kv_w * 4)?,
                    state.sw_kv[layer_idx]
                        .v_pool
                        .slice(slot * kv_w * 2, kv_w * 2)?,
                    kv_w,
                )?;
            }
            batch.barrier()?;

            ops.mla.rope_bf16(
                batch,
                s.pt_q_bf16.slice(0, num_frames * q_w * 2)?,
                s.pt_q_rot.slice(0, num_frames * q_w * 2)?,
                num_frames,
                cfg.num_attention_heads,
                cfg.head_dim,
                state.frame_index,
                MlaRopeLayout::SplitToSplit,
                cfg.rope_theta,
            )?;
            ops.mla.rope_bf16(
                batch,
                s.pt_k_bf16.slice(0, num_frames * kv_w * 2)?,
                s.pt_v_bf16.slice(0, num_frames * kv_w * 2)?,
                num_frames,
                cfg.num_key_value_heads,
                cfg.head_dim,
                state.frame_index,
                MlaRopeLayout::SplitToSplit,
                cfg.rope_theta,
            )?;
            batch.barrier()?;

            for t in 0..num_frames {
                let slot = (state.frame_index + t) % ring;
                ops.infer.copy(
                    batch,
                    s.pt_v_bf16.slice(t * kv_w * 2, kv_w * 2)?,
                    state.sw_kv[layer_idx]
                        .k_pool
                        .slice(slot * kv_w * 2, kv_w * 2)?,
                    kv_w as u32,
                )?;
            }
            batch.barrier()?;

            ops.infer.paged_gqa_attn(
                batch,
                s.pt_q_rot.slice(0, num_frames * q_w * 2)?,
                state.sw_kv[layer_idx].k_pool.view(),
                state.sw_kv[layer_idx].v_pool.view(),
                s.slot_tables
                    .slice(0, num_frames * cfg.sliding_window * 4)?,
                s.seq_lens.slice(0, num_frames * 4)?,
                s.pt_attn_bf16.slice(0, num_frames * q_w * 2)?,
                InferPagedAttnParams {
                    m: num_frames as u32,
                    n_heads: cfg.num_attention_heads as u32,
                    n_kv: cfg.num_key_value_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    max_seq_stride: cfg.sliding_window as u32,
                    scale,
                },
            )?;
            batch.barrier()?;
            ops.bf16_to_f32(
                batch,
                s.pt_attn_bf16.slice(0, num_frames * q_w * 2)?,
                s.pt_attn_f32.slice(0, num_frames * q_w * 4)?,
                num_frames * q_w,
            )?;
            batch.barrier()?;

            ops.linear_f32(
                batch,
                s.pt_attn_f32.slice(0, num_frames * q_w * 4)?,
                layer.o_w.view(),
                None,
                s.pt_proj.slice(0, num_frames * h * 4)?,
                num_frames,
                q_w,
                h,
            )?;
            batch.barrier()?;
            // LayerScale residual: pt_h = pt_h + attn_scale * pt_proj
            ops.audio.adaln_zero_f32(
                batch,
                s.pt_proj.slice(0, num_frames * h * 4)?,
                layer.attn_scale.view(),
                s.pt_h.slice(0, num_frames * h * 4)?,
                s.pt_norm.slice(0, num_frames * h * 4)?,
                AudioInferAdaLnZeroParams {
                    rows: num_frames as u32,
                    dim: h as u32,
                    eps: cfg.rms_norm_eps,
                    mode: 1,
                },
            )?;
            batch.barrier()?;
            // Copy pt_norm -> pt_h (via zero + add) or use pt_norm directly as input to post_norm
            ops.rmsnorm_f32(
                batch,
                s.pt_norm.slice(0, num_frames * h * 4)?,
                layer.post_norm.view(),
                s.pt_h.slice(0, num_frames * h * 4)?,
                num_frames,
                h,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.linear_f32(
                batch,
                s.pt_h.slice(0, num_frames * h * 4)?,
                layer.gate_w.view(),
                None,
                s.pt_ffn_gate
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                num_frames,
                h,
                cfg.intermediate_size,
            )?;
            ops.linear_f32(
                batch,
                s.pt_h.slice(0, num_frames * h * 4)?,
                layer.up_w.view(),
                None,
                s.pt_ffn_up
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                num_frames,
                h,
                cfg.intermediate_size,
            )?;
            batch.barrier()?;
            ops.swiglu_f32(
                batch,
                s.pt_ffn_gate
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                s.pt_ffn_up
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                s.pt_ffn_mid
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                num_frames * cfg.intermediate_size,
            )?;
            batch.barrier()?;
            ops.linear_f32(
                batch,
                s.pt_ffn_mid
                    .slice(0, num_frames * cfg.intermediate_size * 4)?,
                layer.down_w.view(),
                None,
                s.pt_proj.slice(0, num_frames * h * 4)?,
                num_frames,
                cfg.intermediate_size,
                h,
            )?;
            batch.barrier()?;
            // LayerScale residual: pt_h = pt_norm + mlp_scale * pt_proj
            ops.audio.adaln_zero_f32(
                batch,
                s.pt_proj.slice(0, num_frames * h * 4)?,
                layer.mlp_scale.view(),
                s.pt_norm.slice(0, num_frames * h * 4)?,
                s.pt_h.slice(0, num_frames * h * 4)?,
                AudioInferAdaLnZeroParams {
                    rows: num_frames as u32,
                    dim: h as u32,
                    eps: cfg.rms_norm_eps,
                    mode: 1,
                },
            )?;
            batch.barrier()?;
        }

        ops.rmsnorm_f32(
            batch,
            s.pt_h.slice(0, num_frames * h * 4)?,
            w.pt_norm.view(),
            s.pt_norm.slice(0, num_frames * h * 4)?,
            num_frames,
            h,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.linear_f32(
            batch,
            s.pt_norm.slice(0, num_frames * h * 4)?,
            w.pt_out_w.view(),
            Some(w.pt_out_b.view()),
            s.pt_out_btd.slice(0, num_frames * cfg.latent_dim * 4)?,
            num_frames,
            h,
            cfg.latent_dim,
        )?;
        batch.barrier()?;
        Ok(())
    }
}
