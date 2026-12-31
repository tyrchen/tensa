//! Multimodal embedded-span forward & backward (`forward_backward_with_embedded_spans`) on
//! [`CausalFullTrainer`] (`clade:DES-545` §4.4, `clade:PLAN-125` PR-4.2).
//!
//! Splices audio/vision `Projector` BF16 embeddings directly into Layer 0 hidden states on GPU
//! via `copy_rows_bf16`, runs the full LLM forward + 1 MiB Apple CCE backward, and extracts exact
//! `d_modality_embeds` at every spliced span while masking those positions out of the text
//! embedding table gradient scatter-add.
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{CCE_IGNORE_INDEX, CceParams, ReadoutLossMode};

use super::CausalFullTrainer;
use crate::{
    data::CausalExample,
    decoder::{LayerAttnMode, encode_decoder_layer_forward},
    error::{LmTrainError, Result},
    lora::{CausalStepStats, PackedSeq, read_f32_host, validate_causal_example},
};

/// Contiguous token span within a sequence where precomputed modality embeddings replace text
/// token embeddings before Decoder Layer 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddedSpan {
    /// Starting token offset within the sequence (`0..seq_len`).
    pub start_token: usize,
    /// Number of consecutive modality tokens spliced starting at `start_token`.
    pub num_tokens: usize,
}

/// Output of [`CausalFullTrainer::forward_backward_with_embedded_spans`].
#[derive(Debug)]
pub struct EmbeddedSpanBackwardOutput<B: Backend> {
    /// Per-sequence loss and logprob telemetry.
    pub stats: CausalStepStats,
    /// Exact gradient w.r.t. the concatenated `modality_embeds_bf16` input (`[total_mod_tokens,
    /// hidden_size]` BF16, device-resident).
    pub d_modality_embeds_bf16: B::Buffer,
    /// Total number of modality tokens across all spans.
    pub total_modality_tokens: usize,
}

impl<B: Backend> CausalFullTrainer<B> {
    /// Runs full LLM forward + backward with external BF16 modality embeddings spliced at `spans`,
    /// returning exact `d_modality_embeds_bf16` (`[sum(span.num_tokens), hidden_size]`) to
    /// backpropagate into an upstream `Projector` and `ModalityEncoder` (e.g. `AudioTower` or
    /// `VisionTower`).
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if any span overflows `ex.seq_len()`, overlaps
    /// another span, or mismatches `modality_embeds_bf16` byte length.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn forward_backward_with_embedded_spans(
        &mut self,
        ex: &CausalExample,
        spans: &[EmbeddedSpan],
        modality_embeds_bf16: &B::Buffer,
        loss_scale: f32,
        readback_metrics: bool,
    ) -> Result<EmbeddedSpanBackwardOutput<B>> {
        validate_causal_example(ex)?;
        let s = ex.seq_len();
        let d = self.model.config.hidden_size;
        let num_layers = self.model.config.num_hidden_layers;

        // Validate spans are in-bounds and mutually non-overlapping
        let mut is_modality = vec![false; s];
        let mut total_mod = 0_usize;
        for &sp in spans {
            let end = sp
                .start_token
                .checked_add(sp.num_tokens)
                .ok_or_else(|| LmTrainError::InvalidInput("EmbeddedSpan overflow".to_owned()))?;
            if end > s {
                return Err(LmTrainError::InvalidInput(format!(
                    "EmbeddedSpan [{}..{end}) exceeds seq_len {s}",
                    sp.start_token
                )));
            }
            for slot in &mut is_modality[sp.start_token..end] {
                if *slot {
                    return Err(LmTrainError::InvalidInput(
                        "EmbeddedSpans must not overlap".to_owned(),
                    ));
                }
                *slot = true;
            }
            total_mod += sp.num_tokens;
        }
        let expected_bytes = total_mod * d * 2;
        if modality_embeds_bf16.len_bytes() < expected_bytes {
            return Err(LmTrainError::InvalidInput(format!(
                "modality_embeds_bf16 too small: {} bytes < expected {expected_bytes} \
                 ({total_mod} x {d} BF16)",
                modality_embeds_bf16.len_bytes()
            )));
        }

        self.ensure_step_capacity(s, s)?;
        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;

        let sup_count = ex
            .targets
            .iter()
            .filter(|&&t| t != CCE_IGNORE_INDEX)
            .count();
        let token_w = if sup_count > 0 {
            loss_scale / (sup_count as f32)
        } else {
            0.0
        };
        let row_weights: Vec<f32> = ex
            .targets
            .iter()
            .map(|&t| if t == CCE_IGNORE_INDEX { 0.0 } else { token_w })
            .collect();

        let ids_i32: Vec<i32> = ex.input_ids.iter().map(|&id| id as i32).collect();
        // Mask modality placeholder positions to `-1` for text embedding backward scatter-add
        let text_only_ids_i32: Vec<i32> = ids_i32
            .iter()
            .enumerate()
            .map(|(i, &id)| if is_modality[i] { -1 } else { id })
            .collect();
        let pos_ids: Vec<u32> = (0..s as u32).collect();

        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let text_ids_buf = dev.device_buffer_from_slice(&text_only_ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&ex.targets)?;
        let wt_buf = dev.device_buffer_from_slice(&row_weights)?;
        let d_modality_embeds_bf16 =
            dev.alloc_zeroed_buffer(expected_bytes.max(16), Placement::Device)?;
        let segs = [PackedSeq { offset: 0, len: s }];

        let mut batch = dev.begin_batch()?;

        // 1. Text token embedding lookup into layer_inputs[0]
        self.model.ops.embed_lookup_bf16(
            &mut batch,
            ids_buf.view(),
            self.model.embed_tokens.view(),
            self.scratch.layer_inputs[0].view(),
            s,
            d,
            cfg.vocab_size,
            cfg.embed_scale(),
        )?;
        batch.barrier()?;

        // 2. Splice modality embeddings into layer_inputs[0] on GPU (zero CPU sync!)
        let mut mod_cursor = 0_usize;
        for &sp in spans {
            if sp.num_tokens > 0 {
                self.model.ops.copy_rows_bf16(
                    &mut batch,
                    modality_embeds_bf16.view(),
                    self.scratch.layer_inputs[0].view(),
                    sp.num_tokens,
                    d,
                    mod_cursor,
                    sp.start_token,
                )?;
                mod_cursor += sp.num_tokens;
            }
        }
        batch.barrier()?;

        let cu_host = crate::step_graph::build_padded_cu_seqlens(&segs, s);
        let cu_buf = dev.device_buffer_from_slice(&cu_host)?;

        // 3. Forward through all L decoder layers + final RMSNorm
        for l in 0..num_layers {
            let bufs = self.scratch.layer_decoder_bufs(l);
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
                LayerAttnMode::PackedVarlen {
                    cu_seqlens: cu_buf.view(),
                    num_seqs: 0,
                    max_seqlen: s,
                },
                &mut batch,
                h_in,
                Some(h_out),
                pos_buf.view(),
                s,
            )?;
        }
        self.model.ops.rmsnorm_bf16(
            &mut batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.final_hidden.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;

        // 4. 1 MiB Apple CCE forward + backward
        let d_lm_head_opt: Option<&B::Buffer> = match (&self.lm_head, &self.embed) {
            (Some(head), _) if !head.frozen => Some(&head.grad_f32),
            (None, Some(emb)) if !emb.frozen => Some(&emb.grad_f32),
            _ => None,
        };
        let cce_params = CceParams {
            seq_len: s,
            vocab: cfg.vocab_size,
            hidden_dim: d,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
            temperature: 1.0,
        };
        self.model.ops.chunked_ce_bwd_bf16(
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
        )?;

        // 5. Final RMSNorm backward
        self.model.ops.rmsnorm_inv_rms_bf16(
            &mut batch,
            self.scratch.pre_final_hidden.view(),
            self.scratch.inv_rms.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        self.model.ops.rmsnorm_bwd_dw_bf16(
            &mut batch,
            self.scratch.pre_final_hidden.view(),
            self.scratch.d_final.view(),
            self.scratch.inv_rms.view(),
            self.final_norm.grad_f32.view(),
            s,
            d,
            cfg.rms_norm_eps,
            1.0,
        )?;
        self.model.ops.rmsnorm_bwd_bf16(
            &mut batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.d_final.view(),
            self.scratch.dh.view(),
            s,
            d,
            true,
            cfg.rms_norm_eps,
            0.0,
        )?;
        batch.barrier()?;

        // 6. Reverse L-layer sweep ALWAYS propagating `dh` through Layer 0 so `d_modality_embeds`
        //    receives exact gradients even when `freeze_embeddings = true`!
        for l in (0..num_layers).rev() {
            self.encode_layer_backward(&mut batch, l, pos_buf.view(), cu_buf.view(), s, true)?;
        }

        // 7. Extract `d_modality_embeds_bf16` at every span on GPU
        let mut mod_cursor = 0_usize;
        for &sp in spans {
            if sp.num_tokens > 0 {
                self.model.ops.copy_rows_bf16(
                    &mut batch,
                    self.scratch.dh.view(),
                    d_modality_embeds_bf16.view(),
                    sp.num_tokens,
                    d,
                    sp.start_token,
                    mod_cursor,
                )?;
                mod_cursor += sp.num_tokens;
            }
        }
        batch.barrier()?;

        // 8. Text-only embedding backward (modality span indices are `-1` and cleanly skipped)
        if let Some(ref emb) = self.embed
            && !emb.frozen
        {
            self.model.ops.embed_bwd_scatter_add_f32(
                &mut batch,
                text_ids_buf.view(),
                self.scratch.dh.view(),
                emb.grad_f32.view(),
                s,
                d,
                cfg.vocab_size,
                cfg.embed_scale(),
            )?;
        }

        batch.commit_and_wait()?;

        let stats = if readback_metrics {
            let losses = read_f32_host::<B>(&self.scratch.loss_host, s)?;
            let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, s)?;
            let mut total_loss = 0.0_f64;
            let mut nll_sum = 0.0_f64;
            for ((&t, &ls), &lp) in ex.targets.iter().zip(&losses).zip(&logprobs) {
                if t != CCE_IGNORE_INDEX {
                    total_loss += f64::from(ls);
                    nll_sum -= f64::from(lp);
                }
            }
            CausalStepStats {
                total_loss,
                mean_nll: nll_sum / (sup_count.max(1) as f64),
                supervised_tokens: sup_count,
                logprobs,
            }
        } else {
            CausalStepStats {
                total_loss: 0.0,
                mean_nll: 0.0,
                supervised_tokens: sup_count,
                logprobs: Vec::new(),
            }
        };

        Ok(EmbeddedSpanBackwardOutput {
            stats,
            d_modality_embeds_bf16,
            total_modality_tokens: total_mod,
        })
    }
}
