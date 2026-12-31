//! GPU forward pass encoding (embedding, non-shared checkpointed layers, and KV-shared cached
//! layers).

use tensa_core::{CommandList, DeviceBuffer};

use super::{config::PackedSeq, trainer::LoraTrainer};
use crate::{
    config::LayerAttentionType,
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    model::AttnProj,
    params::{PrefixBidirSdpaParams, QkvNormRopeSplitParams},
};

impl<B: StrandsDeciderBackend> LoraTrainer<B> {
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation
    )]
    pub(super) fn encode_forward_pass(
        &self,
        batch: &mut B::Batch,
        ids_buf: B::View<'_>,
        pos_buf: B::View<'_>,
        last_row_buf: B::View<'_>,
        last_pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        total_s: usize,
        v_opts: usize,
        use_ns_cache: bool,
        apply_lora: bool,
    ) -> Result<()> {
        let batch_size = seqs.len();
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let k = &self.model.kernels;
        let ts = &self.scratch;

        // 1. Embeddings into `layer_inputs[0]` (or `post_ns_hidden` if first_shared == 0)
        let h0_view = if first_shared > 0 {
            ts.layer_inputs[0].view()
        } else {
            ts.post_ns_hidden.view()
        };
        k.embed_gather_scaled(
            batch,
            B::reborrow(ids_buf),
            self.model.embed_tokens.view(),
            B::reborrow(h0_view),
            total_s as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        // 2. Per-Layer Embeddings (frozen)
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.model.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            k.embed_gather_scaled(
                batch,
                ids_buf,
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            k.linear_bf16(
                batch,
                h0_view,
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            k.ple_combine(
                batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_s as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        // 3. Non-shared layers `0..first_shared` on packed `[total_s, D]`
        for l in 0..first_shared {
            let h_in = ts.layer_inputs[l].view();
            let h_out = if l + 1 < first_shared {
                ts.layer_inputs[l + 1].view()
            } else {
                ts.post_ns_hidden.view()
            };
            self.encode_non_shared_layer_forward(
                batch,
                l,
                h_in,
                Some(h_out),
                B::reborrow(pos_buf),
                seqs,
                total_s,
                true,
                use_ns_cache,
                apply_lora,
            )?;
        }

        // 4. Exact last-token gather `[total_s, D]` -> `[B, D]` before KV-shared layers
        let first_sh_in = if first_shared < num_layers {
            ts.shared_caches[0].h_in.view()
        } else {
            ts.pre_final_hidden.view()
        };
        k.gather_rows(
            batch,
            ts.post_ns_hidden.view(),
            B::reborrow(last_row_buf),
            first_sh_in,
            batch_size as u32,
            d as u32,
            1,
            (total_s * d) as u32,
            (batch_size * d) as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            k.gather_rows(
                batch,
                layer_ple.view(),
                B::reborrow(last_row_buf),
                sliced_ple.view(),
                batch_size as u32,
                ple_dim as u32,
                num_layers as u32,
                (total_s * ple_dim) as u32,
                (batch_size * ple_dim) as u32,
            )?;
        }
        batch.barrier()?;

        // 5. KV-shared layers `first_shared..num_layers` on `[B, D]` (caching all activations!)
        for l in first_shared..num_layers {
            let cache_idx = l - first_shared;
            let h_out = if l + 1 < num_layers {
                ts.shared_caches[cache_idx + 1].h_in.view()
            } else {
                ts.pre_final_hidden.view()
            };
            self.encode_shared_layer_forward(
                batch,
                l,
                cache_idx,
                h_out,
                B::reborrow(last_pos_buf),
                seqs,
                apply_lora,
            )?;
        }

        // 6. Final RMSNorm -> Readout logits `[B, V]`
        k.rmsnorm(
            batch,
            ts.pre_final_hidden.view(),
            Some(self.model.final_norm.view()),
            ts.final_hidden.view(),
            batch_size as u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;
        let readout_slice = self.readout_weight_gpu.slice(0, v_opts * d * 2)?;
        k.linear_bf16(
            batch,
            ts.final_hidden.view(),
            readout_slice,
            ts.logits_raw.view(),
            batch_size as u32,
            v_opts as u32,
            d as u32,
        )?;
        batch.barrier()?;
        Ok(())
    }

    /// Runs layer `l < first_shared` forward into either `ts.ns_caches[l]` (`use_ns_cache = true`)
    /// or the single shared `ts.ns_scratch` (`use_ns_cache = false`). Writes `h_out` when
    /// `h_out_opt` is `Some`.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(super) fn encode_non_shared_layer_forward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        h_in: B::View<'_>,
        h_out_opt: Option<B::View<'_>>,
        pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        total_s: usize,
        store_shared: bool,
        use_ns_cache: bool,
        apply_lora: bool,
    ) -> Result<()> {
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let k = &self.model.kernels;
        let ts = &self.scratch;
        let acts = if use_ns_cache {
            &ts.ns_caches[l]
        } else {
            &ts.ns_scratch
        };
        let scale = self.config.scale();

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let hd = layer.head_dim;
        let kv_h = layer.kv_heads;
        let q_dim = n_heads * hd;
        let kv_dim = kv_h * hd;
        let qkv_dim = q_dim + if *k_eq_v { kv_dim } else { 2 * kv_dim };
        let inter = layer.inter_dim;
        let s_u32 = total_s as u32;

        let (cos_v, sin_v) = match layer.attn_type {
            LayerAttentionType::SlidingAttention => {
                (self.rope.sl_cos.view(), self.rope.sl_sin.view())
            }
            LayerAttentionType::FullAttention => (self.rope.fl_cos.view(), self.rope.fl_sin.view()),
        };
        let (k_dst_buf, v_dst_buf) = if store_shared && layer.stores_shared_kv {
            match layer.attn_type {
                LayerAttentionType::SlidingAttention => (&ts.shared_sl_k, &ts.shared_sl_v),
                LayerAttentionType::FullAttention => (&ts.shared_fl_k, &ts.shared_fl_v),
            }
        } else {
            (&acts.k, &acts.v)
        };

        // 1. input_layernorm
        k.rmsnorm(
            batch,
            B::reborrow(h_in),
            Some(layer.input_layernorm.view()),
            acts.n1.view(),
            s_u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;

        // 2. qkv_proj + LoRA_{q, k, v} (overlaps base GEMM + LoRA A projections to cut barriers)
        k.linear_weight_fwd(
            batch,
            acts.n1.view(),
            qkv_proj,
            acts.qkv.view(),
            s_u32,
            qkv_dim as u32,
            d as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                acts.n1.view(),
                &[
                    (lora.q.as_ref(), 0),
                    (lora.k.as_ref(), q_dim),
                    (lora.v.as_ref(), q_dim + kv_dim),
                ],
                acts.qkv.view(),
                total_s,
                qkv_dim,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }

        // 3. qkv_norm_rope_split + packed varlen prefix_bidir_sdpa (concurrent across sequences!)
        k.qkv_norm_rope_split(
            batch,
            acts.qkv.view(),
            layer.q_norm.view(),
            k_norm.view(),
            pos_buf,
            cos_v,
            sin_v,
            acts.q.view(),
            k_dst_buf.view(),
            v_dst_buf.view(),
            QkvNormRopeSplitParams {
                s: s_u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        for seq in seqs {
            let q_sl = acts
                .q
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let k_sl = k_dst_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_dst_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let o_sl = acts
                .attn_out
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            k.prefix_bidir_sdpa(
                batch,
                q_sl,
                k_sl,
                v_sl,
                o_sl,
                PrefixBidirSdpaParams {
                    q_len: seq.seq_len as u32,
                    kv_len: seq.seq_len as u32,
                    n_heads: n_heads as u32,
                    kv_heads: kv_h as u32,
                    head_dim: hd as u32,
                    split: seq.state_len as u32,
                    scale: 1.0,
                    _pad: 0,
                },
            )?;
        }
        batch.barrier()?;

        // 4. o_proj + LoRA_o + post_attention_layernorm + residual -> h1
        k.linear_weight_fwd(
            batch,
            acts.attn_out.view(),
            &layer.o_proj,
            acts.o_raw.view(),
            s_u32,
            d as u32,
            q_dim as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                acts.attn_out.view(),
                &[(lora.o.as_ref(), 0)],
                acts.o_raw.view(),
                total_s,
                d,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            acts.o_raw.view(),
            Some(layer.post_attention_layernorm.view()),
            ts.tmp_d.view(),
            s_u32,
            d as u32,
            eps,
        )?;
        k.scatter_rows(batch, h_in, acts.h1.view(), s_u32, d as u32, 0)?;
        batch.barrier()?;
        k.residual_add_scaled(
            batch,
            acts.h1.view(),
            ts.tmp_d.view(),
            (total_s * d) as u32,
            1.0,
        )?;
        batch.barrier()?;

        // 5. pre_ff_layernorm + gate_up + LoRA_{gate, up} + geglu_split + down + LoRA_down
        k.rmsnorm(
            batch,
            acts.h1.view(),
            Some(layer.pre_feedforward_layernorm.view()),
            acts.n2.view(),
            s_u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            acts.n2.view(),
            &layer.gate_up_proj,
            acts.gate_up.view(),
            s_u32,
            (inter * 2) as u32,
            d as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                acts.n2.view(),
                &[(lora.gate.as_ref(), 0), (lora.up.as_ref(), inter)],
                acts.gate_up.view(),
                total_s,
                inter * 2,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.geglu_split(
            batch,
            acts.gate_up.view(),
            acts.ff_mid.view(),
            s_u32,
            inter as u32,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            acts.ff_mid.view(),
            &layer.down_proj,
            acts.down_raw.view(),
            s_u32,
            d as u32,
            inter as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                acts.ff_mid.view(),
                &[(lora.down.as_ref(), 0)],
                acts.down_raw.view(),
                total_s,
                d,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            acts.down_raw.view(),
            Some(layer.post_feedforward_layernorm.view()),
            ts.tmp_d.view(),
            s_u32,
            d as u32,
            eps,
        )?;
        k.scatter_rows(batch, acts.h1.view(), acts.h2.view(), s_u32, d as u32, 0)?;
        batch.barrier()?;
        k.residual_add_scaled(
            batch,
            acts.h2.view(),
            ts.tmp_d.view(),
            (total_s * d) as u32,
            1.0,
        )?;
        batch.barrier()?;

        // 6. PLE block + optional layer_scalar output write
        if let (Some(lple), Some(layer_ple), Some(pg_raw), Some(pg_act), Some(p_proj)) = (
            &layer.ple,
            ts.ple_layer_major.as_ref(),
            acts.pg_raw.as_ref(),
            acts.pg_act.as_ref(),
            acts.p_proj.as_ref(),
        ) {
            let ple_in = layer_ple.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2)?;
            k.linear_weight_fwd(
                batch,
                acts.h2.view(),
                &lple.input_gate,
                pg_raw.view(),
                s_u32,
                ple_dim as u32,
                d as u32,
            )?;
            batch.barrier()?;
            k.geglu_mul(
                batch,
                pg_raw.view(),
                ple_in,
                pg_act.view(),
                (total_s * ple_dim) as u32,
            )?;
            batch.barrier()?;
            k.linear_weight_fwd(
                batch,
                pg_act.view(),
                &lple.projection,
                p_proj.view(),
                s_u32,
                d as u32,
                ple_dim as u32,
            )?;
            batch.barrier()?;
            if let Some(h_out) = h_out_opt {
                k.rmsnorm(
                    batch,
                    p_proj.view(),
                    Some(lple.post_norm.view()),
                    ts.tmp_d.view(),
                    s_u32,
                    d as u32,
                    eps,
                )?;
                k.scatter_rows(
                    batch,
                    acts.h2.view(),
                    B::reborrow(h_out),
                    s_u32,
                    d as u32,
                    0,
                )?;
                batch.barrier()?;
                k.residual_add_scaled(
                    batch,
                    h_out,
                    ts.tmp_d.view(),
                    (total_s * d) as u32,
                    layer.layer_scalar,
                )?;
                batch.barrier()?;
            }
        } else if let Some(h_out) = h_out_opt {
            k.scatter_rows(
                batch,
                acts.h2.view(),
                B::reborrow(h_out),
                s_u32,
                d as u32,
                0,
            )?;
            batch.barrier()?;
            if (layer.layer_scalar - 1.0).abs() > 0.0 {
                k.scale_inplace(batch, h_out, (total_s * d) as u32, layer.layer_scalar)?;
                batch.barrier()?;
            }
        }

        Ok(())
    }

    /// Runs KV-shared layer `l >= first_shared` forward on `[B, D]`, saving every activation into
    /// `ts.shared_caches[cache_idx]` so backward needs ZERO recomputation.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer_forward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        cache_idx: usize,
        h_out: B::View<'_>,
        last_pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        apply_lora: bool,
    ) -> Result<()> {
        let batch_size = seqs.len();
        let b_u32 = batch_size as u32;
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let k = &self.model.kernels;
        let ts = &self.scratch;
        let c = &ts.shared_caches[cache_idx];
        let scale = self.config.scale();

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };
        let hd = layer.head_dim;
        let kv_h = layer.kv_heads;
        let q_dim = n_heads * hd;
        let kv_dim = kv_h * hd;
        let inter = layer.inter_dim;

        let (cos_v, sin_v, k_src_buf, v_src_buf) = match layer.attn_type {
            LayerAttentionType::SlidingAttention => (
                self.rope.sl_cos.view(),
                self.rope.sl_sin.view(),
                &ts.shared_sl_k,
                &ts.shared_sl_v,
            ),
            LayerAttentionType::FullAttention => (
                self.rope.fl_cos.view(),
                self.rope.fl_sin.view(),
                &ts.shared_fl_k,
                &ts.shared_fl_v,
            ),
        };

        // 1. input_layernorm -> q_proj + LoRA_q -> q_norm (non-destructive) -> rope_half on [B,
        //    ...]
        k.rmsnorm(
            batch,
            c.h_in.view(),
            Some(layer.input_layernorm.view()),
            c.n1.view(),
            b_u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            c.n1.view(),
            q_proj,
            c.q_raw.view(),
            b_u32,
            q_dim as u32,
            d as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                c.n1.view(),
                &[(lora.q.as_ref(), 0)],
                c.q_raw.view(),
                batch_size,
                q_dim,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            c.q_raw.view(),
            Some(layer.q_norm.view()),
            c.q.view(),
            (batch_size * n_heads) as u32,
            hd as u32,
            eps,
        )?;
        batch.barrier()?;
        k.rope_half(
            batch,
            c.q.view(),
            last_pos_buf,
            cos_v,
            sin_v,
            b_u32,
            n_heads as u32,
            hd as u32,
        )?;
        batch.barrier()?;

        // 2. Concurrent per-sequence prefix_bidir_sdpa (q_len = 1 attending to sequence's KV slice)
        for (bi, seq) in seqs.iter().enumerate() {
            let q_sl = c.q.slice(bi * q_dim * 2, q_dim * 2)?;
            let k_sl = k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let o_sl = c.attn_out.slice(bi * q_dim * 2, q_dim * 2)?;
            k.prefix_bidir_sdpa(
                batch,
                q_sl,
                k_sl,
                v_sl,
                o_sl,
                PrefixBidirSdpaParams {
                    q_len: 1,
                    kv_len: seq.seq_len as u32,
                    n_heads: n_heads as u32,
                    kv_heads: kv_h as u32,
                    head_dim: hd as u32,
                    split: 0,
                    scale: 1.0,
                    _pad: 0,
                },
            )?;
        }
        batch.barrier()?;

        // 3. o_proj + LoRA_o + post_attention_layernorm + residual -> h1 on [B, D]
        k.linear_weight_fwd(
            batch,
            c.attn_out.view(),
            &layer.o_proj,
            c.o_raw.view(),
            b_u32,
            d as u32,
            q_dim as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                c.attn_out.view(),
                &[(lora.o.as_ref(), 0)],
                c.o_raw.view(),
                batch_size,
                d,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            c.o_raw.view(),
            Some(layer.post_attention_layernorm.view()),
            ts.tmp_d.view(),
            b_u32,
            d as u32,
            eps,
        )?;
        k.scatter_rows(batch, c.h_in.view(), c.h1.view(), b_u32, d as u32, 0)?;
        batch.barrier()?;
        k.residual_add_scaled(
            batch,
            c.h1.view(),
            ts.tmp_d.view(),
            (batch_size * d) as u32,
            1.0,
        )?;
        batch.barrier()?;

        // 4. MLP on [B, D]
        k.rmsnorm(
            batch,
            c.h1.view(),
            Some(layer.pre_feedforward_layernorm.view()),
            c.n2.view(),
            b_u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            c.n2.view(),
            &layer.gate_up_proj,
            c.gate_up.view(),
            b_u32,
            (inter * 2) as u32,
            d as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                c.n2.view(),
                &[(lora.gate.as_ref(), 0), (lora.up.as_ref(), inter)],
                c.gate_up.view(),
                batch_size,
                inter * 2,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.geglu_split(
            batch,
            c.gate_up.view(),
            c.ff_mid.view(),
            b_u32,
            inter as u32,
        )?;
        batch.barrier()?;
        k.linear_weight_fwd(
            batch,
            c.ff_mid.view(),
            &layer.down_proj,
            c.down_raw.view(),
            b_u32,
            d as u32,
            inter as u32,
        )?;
        if apply_lora {
            self.encode_lora_add_overlapped(
                batch,
                c.ff_mid.view(),
                &[(lora.down.as_ref(), 0)],
                c.down_raw.view(),
                batch_size,
                d,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        k.rmsnorm(
            batch,
            c.down_raw.view(),
            Some(layer.post_feedforward_layernorm.view()),
            ts.tmp_d.view(),
            b_u32,
            d as u32,
            eps,
        )?;
        k.scatter_rows(batch, c.h1.view(), c.h2.view(), b_u32, d as u32, 0)?;
        batch.barrier()?;
        k.residual_add_scaled(
            batch,
            c.h2.view(),
            ts.tmp_d.view(),
            (batch_size * d) as u32,
            1.0,
        )?;
        batch.barrier()?;

        // 5. PLE + layer_scalar on [B, D]
        if let (Some(lple), Some(sliced_ple), Some(pg_raw), Some(pg_act), Some(p_proj)) = (
            &layer.ple,
            ts.ple_sliced.as_ref(),
            c.pg_raw.as_ref(),
            c.pg_act.as_ref(),
            c.p_proj.as_ref(),
        ) {
            let ple_in =
                sliced_ple.slice(l * batch_size * ple_dim * 2, batch_size * ple_dim * 2)?;
            k.linear_weight_fwd(
                batch,
                c.h2.view(),
                &lple.input_gate,
                pg_raw.view(),
                b_u32,
                ple_dim as u32,
                d as u32,
            )?;
            batch.barrier()?;
            k.geglu_mul(
                batch,
                pg_raw.view(),
                ple_in,
                pg_act.view(),
                (batch_size * ple_dim) as u32,
            )?;
            batch.barrier()?;
            k.linear_weight_fwd(
                batch,
                pg_act.view(),
                &lple.projection,
                p_proj.view(),
                b_u32,
                d as u32,
                ple_dim as u32,
            )?;
            batch.barrier()?;
            k.rmsnorm(
                batch,
                p_proj.view(),
                Some(lple.post_norm.view()),
                ts.tmp_d.view(),
                b_u32,
                d as u32,
                eps,
            )?;
            k.scatter_rows(batch, c.h2.view(), B::reborrow(h_out), b_u32, d as u32, 0)?;
            batch.barrier()?;
            k.residual_add_scaled(
                batch,
                h_out,
                ts.tmp_d.view(),
                (batch_size * d) as u32,
                layer.layer_scalar,
            )?;
            batch.barrier()?;
        } else {
            k.scatter_rows(batch, c.h2.view(), B::reborrow(h_out), b_u32, d as u32, 0)?;
            batch.barrier()?;
            if (layer.layer_scalar - 1.0).abs() > 0.0 {
                k.scale_inplace(batch, h_out, (batch_size * d) as u32, layer.layer_scalar)?;
                batch.barrier()?;
            }
        }
        Ok(())
    }
}
