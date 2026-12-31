//! Transformer layer-stack encoding (Per-Layer Embeddings, non-KV-shared layers, KV-shared layers,
//! and post-attention MLP + PLE sub-blocks) on [`Gemma4Backbone`].

use tensa_core::{CommandList, DeviceBuffer};

use super::{ChunkScratch, Gemma4Backbone, ReadoutScratch, RopeCache};
use crate::{
    config::LayerAttentionType,
    error::{Gemma4Error, Result},
    kernels::Gemma4Backend,
    kv_cache::KvCache,
    params::{CausalRingSdpaParams, QNormRopeParams, QkvWriteKvParams},
    weights::{AttnProj, Gemma4Layer},
};

impl<B: Gemma4Backend> Gemma4Backbone<B> {
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    pub(super) fn encode_ple_and_layers(
        &self,
        batch: &mut B::Batch,
        rope: &RopeCache<B>,
        ts: &mut ChunkScratch<B>,
        readout: &ReadoutScratch<B>,
        kv: &KvCache<B>,
        ple_ids: Option<B::View<'_>>,
        chunk_len: usize,
        chunk_start_pos: usize,
        compute_final_hidden: bool,
    ) -> Result<()> {
        self.encode_ple_and_layers_inner(
            batch,
            rope,
            ts,
            readout,
            kv,
            ple_ids,
            false,
            chunk_len,
            chunk_start_pos,
            compute_final_hidden,
            None,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    pub(crate) fn encode_ple_and_layers_inner<'a>(
        &self,
        batch: &mut B::Batch,
        rope: &RopeCache<B>,
        ts: &mut ChunkScratch<B>,
        readout: &'a ReadoutScratch<B>,
        kv: &KvCache<B>,
        ple_ids: Option<B::View<'_>>,
        preloaded_ple_tok: bool,
        chunk_len: usize,
        chunk_start_pos: usize,
        compute_final_hidden: bool,
        all_rows_final_norm_out: Option<B::View<'a>>,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let sliding_window = tc.effective_sliding_window() as u32;

        // 1. Optional Per-Layer Embeddings (E2B / E4B), overlapped with layer 0 `input_layernorm`
        //    since both only read `ts.hidden`.
        let mut layer0_norm_ready = false;
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.weights.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) && (preloaded_ple_tok || ple_ids.is_some())
        {
            if !preloaded_ple_tok && let Some(ids_v) = ple_ids {
                self.kernels.embed_weight_scaled(
                    batch,
                    ids_v,
                    &ple_w.embed_tokens_per_layer,
                    tok_ple.view(),
                    chunk_len as u32,
                    (num_layers * ple_dim) as u32,
                    tc.vocab_size_per_layer_input as u32,
                    (ple_dim as f32).sqrt(),
                )?;
            }
            self.kernels.linear_weight_fwd(
                batch,
                ts.hidden.view(),
                &ple_w.per_layer_model_projection,
                ctx_ple.view(),
                chunk_len as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            if first_shared > 0 {
                self.kernels.rmsnorm(
                    batch,
                    ts.hidden.view(),
                    Some(self.weights.layers[0].input_layernorm.view()),
                    ts.norm.view(),
                    chunk_len as u32,
                    d as u32,
                    eps,
                )?;
                layer0_norm_ready = true;
            }
            batch.barrier()?;
            self.kernels.ple_combine(
                batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                chunk_len as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        // 2. Non-KV-shared layers (`0..first_shared`) on all `chunk_len` tokens, writing directly
        //    into `kv.k[l]` / `kv.v[l]` (zero-copy ring buffer for sliding layers). Each layer
        //    fuses its tail post-norm + residual + scalar with the NEXT layer's `input_layernorm`
        //    (or `final_norm` when `first_shared == num_layers` and `S == 1`).
        let sliding_ring_cap = kv.ring_capacity() as u32;
        let mut final_norm_fused = false;
        for (l, layer) in self.weights.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v, sw, ring_cap) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    sliding_window,
                    sliding_ring_cap,
                ),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view(), 0, 0),
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(lp), Some(pg)) => Some((
                    lp.slice(l * chunk_len * ple_dim * 2, chunk_len * ple_dim * 2)?,
                    pg.view(),
                )),
                _ => None,
            };
            let all_rows = all_rows_final_norm_out.is_some();
            let input_norm_ready = l > 0 || layer0_norm_ready;
            let next_norm = if l + 1 < first_shared {
                Some((
                    self.weights.layers[l + 1].input_layernorm.view(),
                    ts.norm.view(),
                ))
            } else if (chunk_len == 1 || all_rows) && compute_final_hidden {
                if first_shared < num_layers {
                    Some((
                        self.weights.layers[first_shared].input_layernorm.view(),
                        ts.norm.view(),
                    ))
                } else {
                    final_norm_fused = true;
                    let dst = match all_rows_final_norm_out.as_ref() {
                        Some(v) => B::reborrow(*v),
                        None => readout.last_hidden_norm.view(),
                    };
                    Some((self.weights.final_norm.view(), dst))
                }
            } else {
                None
            };
            self.encode_non_shared_layer(
                batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                kv.k[l].view(),
                kv.v[l].view(),
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                ts.sdpa_partials.view(),
                cos_v,
                sin_v,
                ple_view,
                input_norm_ready,
                next_norm,
                chunk_len as u32,
                chunk_start_pos as u32,
                sw,
                ring_cap,
            )?;
        }

        if !compute_final_hidden {
            return Ok(());
        }

        // 3. Exact last-token slice ahead of KV-shared layers (for normal prefill) OR full
        //    multi-row pass (`all_rows_final_norm_out.is_some()`, used by speculative verify).
        let all_rows = all_rows_final_norm_out.is_some();
        let shared_len = if all_rows { chunk_len } else { 1 };
        let shared_start_pos = if all_rows {
            chunk_start_pos
        } else {
            chunk_start_pos + chunk_len - 1
        };
        let hidden_for_shared = if chunk_len == 1 || all_rows {
            ts.hidden.view()
        } else {
            self.dev
                .write_device_slice(&mut ts.last_row_idx_buf, &[(chunk_len - 1) as u32])?;
            self.kernels.gather_rows(
                batch,
                ts.hidden.view(),
                ts.last_row_idx_buf.view(),
                ts.hidden_last.view(),
                1,
                d as u32,
                1,
                (chunk_len * d) as u32,
                d as u32,
            )?;
            if let (Some(lp), Some(pl)) = (ts.ple_layer_major.as_ref(), ts.ple_last.as_ref()) {
                self.kernels.gather_rows(
                    batch,
                    lp.view(),
                    ts.last_row_idx_buf.view(),
                    pl.view(),
                    1,
                    ple_dim as u32,
                    num_layers as u32,
                    (chunk_len * ple_dim) as u32,
                    ple_dim as u32,
                )?;
            }
            batch.barrier()?;
            ts.hidden_last.view()
        };

        // 4. KV-shared layers (`first_shared..num_layers`) on `shared_len` rows!
        for (l, layer) in self.weights.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, src_layer, sw, ring_cap) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => {
                    let src = self.sl_source_layer.ok_or_else(|| {
                        Gemma4Error::Config("missing sliding KV source layer".to_owned())
                    })?;
                    (
                        rope.sl_cos.view(),
                        rope.sl_sin.view(),
                        src,
                        sliding_window,
                        sliding_ring_cap,
                    )
                }
                LayerAttentionType::FullAttention => {
                    let src = self.fl_source_layer.ok_or_else(|| {
                        Gemma4Error::Config("missing full KV source layer".to_owned())
                    })?;
                    (rope.fl_cos.view(), rope.fl_sin.view(), src, 0, 0)
                }
            };
            let ple_buf = if chunk_len == 1 || all_rows {
                ts.ple_layer_major.as_ref()
            } else {
                ts.ple_last.as_ref()
            };
            let ple_view = match (ple_buf, ts.ple_gate.as_ref()) {
                (Some(lp), Some(pg)) => Some((
                    lp.slice(l * shared_len * ple_dim * 2, shared_len * ple_dim * 2)?,
                    pg.view(),
                )),
                _ => None,
            };
            let input_norm_ready =
                l > first_shared || ((chunk_len == 1 || all_rows) && first_shared > 0);
            let next_norm = if l + 1 < num_layers {
                Some((
                    self.weights.layers[l + 1].input_layernorm.view(),
                    ts.norm.view(),
                ))
            } else {
                final_norm_fused = true;
                let dst = match all_rows_final_norm_out.as_ref() {
                    Some(v) => B::reborrow(*v),
                    None => readout.last_hidden_norm.view(),
                };
                Some((self.weights.final_norm.view(), dst))
            };
            self.encode_shared_layer(
                batch,
                layer,
                B::reborrow(hidden_for_shared),
                ts.norm.view(),
                ts.q.view(),
                kv.k[src_layer].view(),
                kv.v[src_layer].view(),
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                ts.sdpa_partials.view(),
                cos_v,
                sin_v,
                ple_view,
                input_norm_ready,
                next_norm,
                shared_len as u32,
                shared_start_pos as u32,
                sw,
                ring_cap,
            )?;
        }

        // 5. Final RMSNorm directly into `readout.last_hidden_norm` (or `all_rows_final_norm_out`)
        //    when not already fused into the last layer's tail residual norm.
        if !final_norm_fused {
            let dst = match all_rows_final_norm_out {
                Some(v) => v,
                None => readout.last_hidden_norm.view(),
            };
            self.kernels.rmsnorm(
                batch,
                hidden_for_shared,
                Some(self.weights.final_norm.view()),
                dst,
                shared_len as u32,
                d as u32,
                eps,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer(
        &self,
        batch: &mut B::Batch,
        layer: &Gemma4Layer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        qkv_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        sdpa_partials: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        input_norm_ready: bool,
        next_norm: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
        start_pos: u32,
        sliding_window: u32,
        ring_capacity: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(Gemma4Error::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;

        if !input_norm_ready {
            self.kernels.rmsnorm(
                batch,
                B::reborrow(hidden),
                Some(layer.input_layernorm.view()),
                B::reborrow(norm_buf),
                seq_len,
                d,
                eps,
            )?;
            batch.barrier()?;
        }

        self.kernels.linear_weight_fwd(
            batch,
            B::reborrow(norm_buf),
            qkv_proj,
            B::reborrow(qkv_buf),
            seq_len,
            qkv_dim,
            d,
        )?;
        batch.barrier()?;

        self.kernels.qkv_norm_rope_write_kv(
            batch,
            qkv_buf,
            layer.q_norm.view(),
            k_norm.view(),
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            B::reborrow(k_cache),
            B::reborrow(v_cache),
            QkvWriteKvParams {
                s: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                k_eq_v: u32::from(*k_eq_v),
                start_pos,
                ring_capacity,
                eps,
            },
        )?;
        batch.barrier()?;

        self.kernels.causal_ring_sdpa(
            batch,
            q_buf,
            k_cache,
            v_cache,
            B::reborrow(attn_out),
            Some(sdpa_partials),
            CausalRingSdpaParams {
                q_len: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                query_start_pos: start_pos,
                sliding_window,
                ring_capacity,
                scale: 1.0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_mlp_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, next_norm,
            seq_len,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer(
        &self,
        batch: &mut B::Batch,
        layer: &Gemma4Layer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        sdpa_partials: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        input_norm_ready: bool,
        next_norm: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
        start_pos: u32,
        sliding_window: u32,
        ring_capacity: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(Gemma4Error::Config(
                "KV-shared layer missing q_proj".to_owned(),
            ));
        };
        let q_dim = n_heads * hd;

        if !input_norm_ready {
            self.kernels.rmsnorm(
                batch,
                B::reborrow(hidden),
                Some(layer.input_layernorm.view()),
                B::reborrow(norm_buf),
                seq_len,
                d,
                eps,
            )?;
            batch.barrier()?;
        }

        self.kernels.linear_weight_fwd(
            batch,
            B::reborrow(norm_buf),
            q_proj,
            B::reborrow(q_buf),
            seq_len,
            q_dim,
            d,
        )?;
        batch.barrier()?;

        self.kernels.q_norm_rope(
            batch,
            B::reborrow(q_buf),
            layer.q_norm.view(),
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            QNormRopeParams {
                s: seq_len,
                n_heads,
                head_dim: hd,
                start_pos,
                eps,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        )?;
        batch.barrier()?;

        self.kernels.causal_ring_sdpa(
            batch,
            q_buf,
            k_cache,
            v_cache,
            B::reborrow(attn_out),
            Some(sdpa_partials),
            CausalRingSdpaParams {
                q_len: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                query_start_pos: start_pos,
                sliding_window,
                ring_capacity,
                scale: 1.0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_mlp_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, next_norm,
            seq_len,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(crate) fn encode_post_attn_mlp_ple(
        &self,
        batch: &mut B::Batch,
        layer: &Gemma4Layer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        next_norm: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let q_dim = (tc.num_attention_heads * layer.head_dim) as u32;
        let inter = layer.inter_dim as u32;
        let eps = tc.rms_norm_eps;

        // O projection
        self.kernels.linear_weight_fwd(
            batch,
            attn_out,
            &layer.o_proj,
            B::reborrow(o_out),
            seq_len,
            d,
            q_dim,
        )?;
        batch.barrier()?;

        // Fused post-attention RMSNorm + residual add + pre-FFN RMSNorm
        self.kernels.rmsnorm_residual_add_rmsnorm(
            batch,
            B::reborrow(hidden),
            B::reborrow(o_out),
            layer.post_attention_layernorm.view(),
            layer.pre_feedforward_layernorm.view(),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
            1.0,
        )?;
        batch.barrier()?;

        // Gate + Up + GeGLU (fused QMV-GeGLU for M == 1 quantized weights)
        let fused_geglu = self.kernels.try_qmv_geglu_weight(
            batch,
            B::reborrow(norm_buf),
            &layer.gate_up_proj,
            B::reborrow(ff_mid),
            seq_len,
        )?;
        if !fused_geglu {
            self.kernels.linear_weight_fwd(
                batch,
                norm_buf,
                &layer.gate_up_proj,
                B::reborrow(gate_up),
                seq_len,
                2 * inter,
                d,
            )?;
            batch.barrier()?;
            self.kernels
                .geglu_split(batch, gate_up, B::reborrow(ff_mid), seq_len, inter)?;
        }
        batch.barrier()?;

        // Down projection
        self.kernels.linear_weight_fwd(
            batch,
            ff_mid,
            &layer.down_proj,
            B::reborrow(o_out),
            seq_len,
            d,
            inter,
        )?;
        batch.barrier()?;

        // Post-FFN norm + residual add (+ optional PLE sub-block) + layer_scalar (+ fused next
        // layer `input_layernorm` or `final_norm` when `next_norm` is supplied).
        let tail_post_norm = if let (Some(lple), Some((ple_in, ple_gate))) = (&layer.ple, ple_view)
        {
            let ple_dim = tc.hidden_size_per_layer_input as u32;
            self.kernels.rmsnorm_residual_add_scaled(
                batch,
                B::reborrow(hidden),
                B::reborrow(o_out),
                layer.post_feedforward_layernorm.view(),
                seq_len,
                d,
                eps,
                1.0,
            )?;
            batch.barrier()?;

            let fused_ple_gate = self.kernels.try_qmv_geglu_mul_weight(
                batch,
                B::reborrow(hidden),
                &lple.input_gate,
                B::reborrow(ple_in),
                B::reborrow(ple_gate),
                seq_len,
            )?;
            if !fused_ple_gate {
                self.kernels.linear_weight_fwd(
                    batch,
                    B::reborrow(hidden),
                    &lple.input_gate,
                    B::reborrow(ple_gate),
                    seq_len,
                    ple_dim,
                    d,
                )?;
                batch.barrier()?;

                self.kernels.geglu_mul(
                    batch,
                    B::reborrow(ple_gate),
                    ple_in,
                    B::reborrow(ple_gate),
                    seq_len * ple_dim,
                )?;
            }
            batch.barrier()?;

            self.kernels.linear_weight_fwd(
                batch,
                ple_gate,
                &lple.projection,
                B::reborrow(o_out),
                seq_len,
                d,
                ple_dim,
            )?;
            batch.barrier()?;

            lple.post_norm.view()
        } else {
            layer.post_feedforward_layernorm.view()
        };

        if let Some((pre_w, next_out)) = next_norm {
            self.kernels.rmsnorm_residual_add_rmsnorm(
                batch,
                hidden,
                o_out,
                tail_post_norm,
                pre_w,
                next_out,
                seq_len,
                d,
                eps,
                layer.layer_scalar,
            )?;
        } else {
            self.kernels.rmsnorm_residual_add_scaled(
                batch,
                hidden,
                o_out,
                tail_post_norm,
                seq_len,
                d,
                eps,
                layer.layer_scalar,
            )?;
        }
        batch.barrier()?;
        Ok(())
    }
}
