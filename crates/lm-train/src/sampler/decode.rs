//! GPU prompt prefill and batched KV-cached autoregressive decode encoders for [`CausalSampler`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{SampleTopKTopPParams, SdpaFwdParams};

use super::{CausalSampler, SampledToken, SamplingParams};
use crate::{
    decoder::{DecoderLayerBuffers, LayerAttnMode, encode_decoder_layer_forward},
    error::Result,
    lora::CausalLoraTrainer,
    model::CausalDecoderLayer,
};

impl<B: Backend> CausalSampler<B> {
    /// Runs prompt prefill ONCE (`[P]`), broadcasts prefix KV `[0..P]` into lanes `1..G` on GPU,
    /// computes `logits[0]` on GPU, replicates to `logits[0..G]` on GPU, and samples `G` first
    /// tokens on GPU with ZERO `[V]` D2H copy.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
    pub(super) fn run_prefill_and_sample_group(
        &mut self,
        trainer: &CausalLoraTrainer<B>,
        tokens: &[u32],
        group_size: usize,
        params: &SamplingParams,
        u_vals: &[f32],
        apply_lora: bool,
    ) -> Result<Vec<SampledToken>> {
        let s = tokens.len();
        let dev = trainer.model.dev.as_ref();
        let ops = &trainer.model.ops;
        let cfg = &trainer.model.config;
        let d = cfg.hidden_size;
        let kv_dim = cfg.kv_dim();
        let is_cuda = trainer.model.is_cuda;
        let dummy = trainer.model.dummy_bias.view();
        let scale = trainer.config.scale();

        let ids_i32: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (0..s as u32).collect();
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        dev.write_device_slice(&mut self.u_vals_host, u_vals)?;

        let mut batch = dev.begin_batch()?;
        ops.embed_lookup_bf16(
            &mut batch,
            ids_buf.view(),
            trainer.model.embed_tokens.view(),
            self.h_a.view(),
            s,
            d,
            cfg.vocab_size,
            1.0,
        )?;
        batch.barrier()?;

        let bufs = self.decoder_bufs(trainer);
        let mut use_a_as_in = true;
        for (l, (layer, lora)) in trainer
            .model
            .layers
            .iter()
            .zip(trainer.layers.iter())
            .enumerate()
        {
            let (h_in, h_out) = if use_a_as_in {
                (self.h_a.view(), self.h_b.view())
            } else {
                (self.h_b.view(), self.h_a.view())
            };
            let lora_add = apply_lora.then(|| {
                lora.as_layer_lora_add(scale, &trainer.scratch.lora_u, &trainer.scratch.lora_delta)
            });
            encode_decoder_layer_forward(
                &trainer.model,
                layer,
                &trainer.rope,
                &bufs,
                lora_add.as_ref(),
                LayerAttnMode::KvCache {
                    k_cache: &self.k_caches[l],
                    v_cache: &self.v_caches[l],
                    pos_offset: 0,
                    kv_len: s,
                },
                &mut batch,
                h_in,
                Some(h_out),
                pos_buf.view(),
                s,
            )?;
            // Broadcast prefilled KV prefix [0..s] from lane 0 to lanes 1..G on GPU.
            for g in 1..group_size {
                let dst_row_off = g * self.max_total_len;
                ops.copy_rows_bf16(
                    &mut batch,
                    self.k_caches[l].view(),
                    self.k_caches[l].view(),
                    s,
                    kv_dim,
                    0,
                    dst_row_off,
                )?;
                ops.copy_rows_bf16(
                    &mut batch,
                    self.v_caches[l].view(),
                    self.v_caches[l].view(),
                    s,
                    kv_dim,
                    0,
                    dst_row_off,
                )?;
            }
            if group_size > 1 {
                batch.barrier()?;
            }
            use_a_as_in = !use_a_as_in;
        }

        // Final RMSNorm on last token row (`s - 1`) -> `last_hidden[0]` -> `logits_dev[0]`
        let final_buf = if use_a_as_in { &self.h_a } else { &self.h_b };
        let last_row = final_buf.slice((s - 1) * d * 2, d * 2)?;
        ops.rmsnorm_bf16(
            &mut batch,
            last_row,
            trainer.model.final_norm.view(),
            self.last_hidden.view(),
            1,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.bf16_gemm_nt(
            &mut batch,
            self.last_hidden.view(),
            trainer.model.lm_head_weight().view(),
            None,
            dummy,
            self.logits_dev.view(),
            1,
            cfg.vocab_size,
            d,
            is_cuda,
        )?;
        batch.barrier()?;
        for g in 1..group_size {
            ops.copy_rows_bf16(
                &mut batch,
                self.logits_dev.view(),
                self.logits_dev.view(),
                1,
                cfg.vocab_size,
                0,
                g,
            )?;
        }
        if group_size > 1 {
            batch.barrier()?;
        }

        let sp = SampleTopKTopPParams {
            batch: group_size as u32,
            vocab: cfg.vocab_size as u32,
            top_k: params.top_k as u32,
            _pad0: 0,
            temperature: params.temperature,
            top_p: params.top_p,
            _pad1: 0,
            _pad2: 0,
        };
        ops.sample_top_k_top_p_bf16(
            &mut batch,
            self.logits_dev.view(),
            self.u_vals_host.view(),
            self.sampled_tok_host.view(),
            self.sampled_lp_host.view(),
            self.sampled_ent_host.view(),
            &sp,
        )?;
        batch.commit_and_wait()?;
        self.read_sampled_tokens(group_size)
    }

    /// Runs ONE batched `[G]` KV-cached decode step across all `G` trajectories in a single
    /// GPU command batch + on-GPU Top-K/Top-P sampling (zero `[G, V]` logits D2H copy).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        clippy::too_many_arguments
    )]
    pub(super) fn run_batched_decode_and_sample(
        &mut self,
        trainer: &CausalLoraTrainer<B>,
        tokens: &[u32],
        cur_pos: usize,
        params: &SamplingParams,
        u_vals: &[f32],
        apply_lora: bool,
    ) -> Result<Vec<SampledToken>> {
        let g_sz = tokens.len();
        let kv_len = cur_pos + 1;
        let dev = trainer.model.dev.as_ref();
        let ops = &trainer.model.ops;
        let cfg = &trainer.model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_heads = cfg.num_attention_heads;
        let is_cuda = trainer.model.is_cuda;
        let dummy = trainer.model.dummy_bias.view();
        let scale = trainer.config.scale();
        let dq_scratch = trainer
            .scratch
            .dequant_w_scratch
            .as_ref()
            .map(DeviceBuffer::view);

        let ids_i32: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        let pos_ids = vec![cur_pos as u32; g_sz];
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        dev.write_device_slice(&mut self.u_vals_host, u_vals)?;

        let mut batch = dev.begin_batch()?;
        ops.embed_lookup_bf16(
            &mut batch,
            ids_buf.view(),
            trainer.model.embed_tokens.view(),
            self.h_a.view(),
            g_sz,
            d,
            cfg.vocab_size,
            1.0,
        )?;
        batch.barrier()?;

        let mut use_a_as_in = true;
        for (l, (layer, lora)) in trainer
            .model
            .layers
            .iter()
            .zip(trainer.layers.iter())
            .enumerate()
        {
            let (h_in, h_out) = if use_a_as_in {
                (self.h_a.view(), self.h_b.view())
            } else {
                (self.h_b.view(), self.h_a.view())
            };
            let lora_add = apply_lora.then(|| {
                lora.as_layer_lora_add(scale, &trainer.scratch.lora_u, &trainer.scratch.lora_delta)
            });

            // 1. Pre-attn RMSNorm + Q/K/V batched `[G, D]` projections + optional LoRA + QK-norm +
            //    RoPE
            self.encode_batched_decode_layer(
                trainer,
                layer,
                l,
                lora_add.as_ref(),
                dq_scratch.map(B::reborrow),
                &mut batch,
                h_in,
                h_out,
                pos_buf.view(),
                g_sz,
                cur_pos,
                kv_len,
                q_dim,
                kv_dim,
                d,
                n_heads,
            )?;
            use_a_as_in = !use_a_as_in;
        }

        // Final RMSNorm `[G, D]` -> LM-head GEMM `[G, V]` -> on-GPU Top-K/Top-P sample `[G]`
        let final_buf = if use_a_as_in { &self.h_a } else { &self.h_b };
        ops.rmsnorm_bf16(
            &mut batch,
            final_buf.view(),
            trainer.model.final_norm.view(),
            self.last_hidden.view(),
            g_sz,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.bf16_gemm_nt(
            &mut batch,
            self.last_hidden.view(),
            trainer.model.lm_head_weight().view(),
            None,
            dummy,
            self.logits_dev.view(),
            g_sz,
            cfg.vocab_size,
            d,
            is_cuda,
        )?;
        batch.barrier()?;

        let sp = SampleTopKTopPParams {
            batch: g_sz as u32,
            vocab: cfg.vocab_size as u32,
            top_k: params.top_k as u32,
            _pad0: 0,
            temperature: params.temperature,
            top_p: params.top_p,
            _pad1: 0,
            _pad2: 0,
        };
        ops.sample_top_k_top_p_bf16(
            &mut batch,
            self.logits_dev.view(),
            self.u_vals_host.view(),
            self.sampled_tok_host.view(),
            self.sampled_lp_host.view(),
            self.sampled_ent_host.view(),
            &sp,
        )?;
        batch.commit_and_wait()?;
        self.read_sampled_tokens(g_sz)
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_batched_decode_layer(
        &self,
        trainer: &CausalLoraTrainer<B>,
        layer: &CausalDecoderLayer<B>,
        layer_idx: usize,
        lora: Option<&crate::decoder::LayerLoraAdd<'_, B>>,
        dq_scratch: Option<B::View<'_>>,
        batch: &mut B::Batch,
        h_in: B::View<'_>,
        h_out: B::View<'_>,
        pos_buf: B::View<'_>,
        g_sz: usize,
        cur_pos: usize,
        kv_len: usize,
        q_dim: usize,
        kv_dim: usize,
        d: usize,
        n_heads: usize,
    ) -> Result<()> {
        let model = &trainer.model;
        let cfg = &model.config;
        let ops = &model.ops;
        let is_cuda = model.is_cuda;
        let dummy = model.dummy_bias.view();
        let bufs = self.decoder_bufs(trainer);

        ops.rmsnorm_bf16(
            batch,
            B::reborrow(h_in),
            layer.input_layernorm.view(),
            bufs.x_norm.view(),
            g_sz,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;

        layer.q_proj.forward_with_scratch(
            ops,
            batch,
            bufs.x_norm.view(),
            layer.q_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            bufs.q_raw.view(),
            dq_scratch.map(B::reborrow),
            g_sz,
            q_dim,
            d,
            is_cuda,
        )?;
        layer.k_proj.forward_with_scratch(
            ops,
            batch,
            bufs.x_norm.view(),
            layer.k_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            bufs.k_raw.view(),
            dq_scratch.map(B::reborrow),
            g_sz,
            kv_dim,
            d,
            is_cuda,
        )?;
        layer.v_proj.forward_with_scratch(
            ops,
            batch,
            bufs.x_norm.view(),
            layer.v_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            bufs.v.view(),
            dq_scratch.map(B::reborrow),
            g_sz,
            kv_dim,
            d,
            is_cuda,
        )?;
        batch.barrier()?;

        if let Some(la) = lora {
            for (proj, dst) in [
                (&la.q, bufs.q_raw.view()),
                (&la.k, bufs.k_raw.view()),
                (&la.v, bufs.v.view()),
            ] {
                if let Some(p) = proj {
                    crate::decoder::encode_lora_proj_add(
                        model,
                        batch,
                        bufs.x_norm.view(),
                        p,
                        dst,
                        la,
                        g_sz,
                    )?;
                }
            }
        }

        let q_for_rope = if let Some(ref qn) = layer.q_norm {
            ops.rmsnorm_bf16(
                batch,
                bufs.q_raw.view(),
                qn.view(),
                bufs.q_normed.view(),
                g_sz * n_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            )?;
            bufs.q_normed.view()
        } else {
            bufs.q_raw.view()
        };
        let k_for_rope = if let Some(ref kn) = layer.k_norm {
            ops.rmsnorm_bf16(
                batch,
                bufs.k_raw.view(),
                kn.view(),
                bufs.k_normed.view(),
                g_sz * cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            )?;
            bufs.k_normed.view()
        } else {
            bufs.k_raw.view()
        };
        if layer.q_norm.is_some() || layer.k_norm.is_some() {
            batch.barrier()?;
        }

        ops.rope_fwd_bf16(
            batch,
            q_for_rope,
            B::reborrow(pos_buf),
            trainer.rope.cos.view(),
            trainer.rope.sin.view(),
            bufs.q_rot.view(),
            g_sz,
            n_heads,
            cfg.head_dim,
        )?;
        ops.rope_fwd_bf16(
            batch,
            k_for_rope,
            pos_buf,
            trainer.rope.cos.view(),
            trainer.rope.sin.view(),
            bufs.k_rot.view(),
            g_sz,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )?;
        batch.barrier()?;

        // Update each lane's KV cache at `cur_pos` and run per-lane causal decode SDPA in parallel.
        let lane_kv_bytes = self.max_total_len * kv_dim * 2;
        for g in 0..g_sz {
            let dst_row = g * self.max_total_len + cur_pos;
            ops.copy_rows_bf16(
                batch,
                bufs.k_rot.view(),
                self.k_caches[layer_idx].view(),
                1,
                kv_dim,
                g,
                dst_row,
            )?;
            ops.copy_rows_bf16(
                batch,
                bufs.v.view(),
                self.v_caches[layer_idx].view(),
                1,
                kv_dim,
                g,
                dst_row,
            )?;
        }
        batch.barrier()?;

        let sdpa_p = SdpaFwdParams {
            q_len: 1,
            kv_len: kv_len as u32,
            n_heads: n_heads as u32,
            kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
            q_pos_offset: cur_pos as u32,
            scale: cfg.attn_scale(),
            _pad: 0,
        };
        for g in 0..g_sz {
            ops.sdpa_fwd_causal_bf16(
                batch,
                bufs.q_rot.slice(g * q_dim * 2, q_dim * 2)?,
                self.k_caches[layer_idx].slice(g * lane_kv_bytes, lane_kv_bytes)?,
                self.v_caches[layer_idx].slice(g * lane_kv_bytes, lane_kv_bytes)?,
                bufs.attn_out.slice(g * q_dim * 2, q_dim * 2)?,
                bufs.lse.slice(g * n_heads * 4, n_heads * 4)?,
                &sdpa_p,
            )?;
        }
        batch.barrier()?;

        // O-proj + LoRA + optional post-attn norm + residual -> MLP half (reusing decoder helper!)
        layer.o_proj.forward_with_scratch(
            ops,
            batch,
            bufs.attn_out.view(),
            None,
            B::reborrow(dummy),
            bufs.o_out.view(),
            dq_scratch.map(B::reborrow),
            g_sz,
            d,
            q_dim,
            is_cuda,
        )?;
        batch.barrier()?;
        if let Some(la) = lora
            && let Some(ref p) = la.o
        {
            crate::decoder::encode_lora_proj_add(
                model,
                batch,
                bufs.attn_out.view(),
                p,
                bufs.o_out.view(),
                la,
                g_sz,
            )?;
        }
        let o_post = if let Some(ref post_attn) = layer.post_attention_subnorm {
            ops.rmsnorm_bf16(
                batch,
                bufs.o_out.view(),
                post_attn.view(),
                bufs.mlp_norm.view(),
                g_sz,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            bufs.mlp_norm.view()
        } else {
            bufs.o_out.view()
        };
        ops.add_scaled_bf16(batch, h_in, o_post, bufs.h_mid.view(), 1.0, g_sz * d)?;
        batch.barrier()?;

        crate::decoder::encode_decoder_mlp_forward(
            model,
            layer,
            &bufs,
            lora,
            batch,
            Some(h_out),
            g_sz,
        )
    }

    fn decoder_bufs<'a>(&'a self, trainer: &'a CausalLoraTrainer<B>) -> DecoderLayerBuffers<'a, B> {
        DecoderLayerBuffers {
            x_norm: &self.x_norm,
            q_raw: &self.q_raw,
            q_normed: &self.q_normed,
            q_rot: &self.q_rot,
            k_raw: &self.k_raw,
            k_normed: &self.k_normed,
            k_rot: &self.k_rot,
            v: &self.v_tmp,
            attn_out: &self.attn_out,
            lse: &self.lse_tmp,
            o_out: &self.o_out,
            h_mid: &self.h_mid,
            mlp_norm: &self.mlp_norm,
            gate: &self.gate,
            up: &self.up,
            mlp_act: &self.mlp_act,
            down_out: &self.down_out,
            post_ffn_tmp: &self.x_norm,
            dequant_w_scratch: trainer.scratch.dequant_w_scratch.as_ref(),
        }
    }
}
