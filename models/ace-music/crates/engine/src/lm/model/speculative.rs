//! `DSpark` speculative decoding support: tap-capturing prefill, non-destructive block
//! verification, and zero-recompute GDN prefix commit.

use super::{
    ChunkLogits, LmState, LoopedQwen35Model, PhysicalLayerWeights, SpecVerifyCapture,
    StageBlockLogits, state::VisitState,
};
use crate::{
    core::Stage,
    lm::{
        error::{LmError, LmResult},
        sampler::VocabLayout,
    },
    metal_runtime::gdn_attn::{
        CausalConv1dParams, GdnScanParams, encode_causal_conv1d_silu_bf16,
        encode_gdn_recurrent_scan_f32,
    },
};

impl LoopedQwen35Model {
    /// Prefills `token_ids` while capturing the `tap_layers` hidden states for `DSparkDrafter`,
    /// invoking `on_taps(taps_cat_slice, chunk_len)` after each chunk, and returns the final
    /// prompt token's stage-sliced logits (`StageBlockLogits` with `rows == 1`).
    ///
    /// # Errors
    /// Returns [`LmError`] on context overflow, empty input, or GPU execution error.
    pub fn prefill_with_taps<F>(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        tap_layers: &[usize],
        mut on_taps: F,
    ) -> LmResult<StageBlockLogits>
    where
        F: FnMut(crate::metal_runtime::BufferSlice<'_>, usize) -> LmResult<()>,
    {
        const PREFILL_CHUNK: usize = 256;
        if token_ids.is_empty() {
            return Err(LmError::Config("token_ids must not be empty".to_owned()));
        }
        let next_pos = lm_state.pos.saturating_add(token_ids.len());
        if next_pos > lm_state.max_seq_len {
            return Err(LmError::ContextOverflow {
                current: next_pos,
                limit: lm_state.max_seq_len,
            });
        }
        let max_chunk = token_ids.len().min(PREFILL_CHUNK);
        let tap_row_bytes = tap_layers.len() * self.cfg.hidden_size * 2;
        let taps_buf = self.ctx.alloc_buffer((max_chunk * tap_row_bytes).max(4))?;

        let mut offset = 0usize;
        while offset < token_ids.len() {
            let end = (offset + PREFILL_CHUNK).min(token_ids.len());
            let is_last_chunk = end == token_ids.len();
            let chunk = token_ids
                .get(offset..end)
                .ok_or_else(|| LmError::Config("invalid prefill chunk bounds".to_owned()))?;
            let taps_slice = taps_buf.subslice(0, chunk.len() * tap_row_bytes)?;
            let maybe = self.forward_chunk_with_spec(
                lm_state,
                chunk,
                active_stage,
                vocab,
                is_last_chunk,
                active_stage == Stage::Music,
                Some((tap_layers, taps_slice)),
                None,
            )?;
            on_taps(taps_slice, chunk.len())?;
            if let Some(res) = maybe {
                return match res {
                    ChunkLogits::Block(blk) => Ok(blk),
                    ChunkLogits::MusicSliced(music, eos, im_end) => Ok(StageBlockLogits::Music {
                        rows: 1,
                        music_count: music.len(),
                        music,
                        eos: vec![eos],
                        im_end: vec![im_end],
                    }),
                    ChunkLogits::Full(logits) => Ok(StageBlockLogits::Full {
                        rows: 1,
                        vocab_size: self.cfg.vocab_size,
                        logits,
                    }),
                };
            }
            offset = end;
        }
        Err(LmError::Config(
            "prefill_with_taps exited without logits".to_owned(),
        ))
    }

    /// Runs a non-destructive speculative verification pass over `token_ids` (`[anchor, d_0, ..,
    /// d_{k-1}]`, `1 <= W <= capture.max_width`):
    ///
    /// - Full-attention KV caches write positions `[pos..pos+W)` (rejected tail overwritten next
    ///   round) and attend causally.
    /// - GDN layers leave `conv_state` and `recurrent_state_f32` **untouched** (`update_state =
    ///   false`, `commit_len = 0`) while recording per-visit `(qkv, mixed, b, a)` in `capture`.
    /// - Captures `tap_layers` into `capture.taps_cat` (`[W, num_taps * H]`).
    /// - Returns stage-sliced logits for ALL `W` rows without advancing `lm_state.pos`.
    ///
    /// Follow with [`Self::commit_verified_prefix`] once `accepted` is known.
    ///
    /// # Errors
    /// Returns [`LmError`] on context overflow, oversized width, or GPU execution error.
    pub fn verify_block_with_taps(
        &self,
        lm_state: &mut LmState,
        capture: &mut SpecVerifyCapture,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        tap_layers: &[usize],
    ) -> LmResult<StageBlockLogits> {
        let w = token_ids.len();
        if w == 0 || w > capture.max_width {
            return Err(LmError::Config(format!(
                "verify block width {w} must be in 1..={}",
                capture.max_width
            )));
        }
        if tap_layers.len() != capture.num_taps {
            return Err(LmError::Config(format!(
                "tap_layers len {} != capture.num_taps {}",
                tap_layers.len(),
                capture.num_taps
            )));
        }
        let next_pos = lm_state.pos.saturating_add(w);
        if next_pos > lm_state.max_seq_len {
            return Err(LmError::ContextOverflow {
                current: next_pos,
                limit: lm_state.max_seq_len,
            });
        }
        capture.last_width = w;
        let maybe = self.forward_chunk_with_spec(
            lm_state,
            token_ids,
            active_stage,
            vocab,
            true,
            active_stage == Stage::Music,
            None,
            Some((tap_layers, capture)),
        )?;
        match maybe {
            Some(ChunkLogits::Block(blk)) => Ok(blk),
            _ => Err(LmError::Config(
                "verify_block_with_taps did not return block logits".to_owned(),
            )),
        }
    }

    /// Commits the leading `keep_len` tokens (`1..=capture.last_width`) of the last
    /// [`Self::verify_block_with_taps`] call by advancing every GDN visit's `conv_state` and
    /// FP32 `recurrent_state_f32` in one GPU batch and incrementing `lm_state.pos += keep_len`.
    ///
    /// # Errors
    /// Returns [`LmError`] if `keep_len` is out of bounds or GPU dispatch fails.
    pub fn commit_verified_prefix(
        &self,
        lm_state: &mut LmState,
        capture: &SpecVerifyCapture,
        keep_len: usize,
    ) -> LmResult<()> {
        if keep_len == 0 || keep_len > capture.last_width {
            return Err(LmError::Config(format!(
                "commit keep_len {keep_len} must be in 1..={}",
                capture.last_width
            )));
        }
        let conv_dim = self.cfg.gdn_conv_dim();
        let val_dim = self.cfg.gdn_num_v_heads * self.cfg.gdn_head_v_dim;
        let layer_map = self.cfg.logical_layer_map();
        let batch = self.ctx.begin_unretained_batch()?;
        let mut gdn_idx = 0usize;

        for (logical_idx, &phys_idx) in layer_map.iter().enumerate() {
            let Some(layer) = self.layers.get(phys_idx) else {
                return Err(LmError::Config(format!(
                    "physical layer index {phys_idx} out of bounds"
                )));
            };
            let Some(vstate) = lm_state.visits.get_mut(logical_idx) else {
                return Err(LmError::Config(format!(
                    "logical visit index {logical_idx} out of bounds"
                )));
            };
            if let (
                PhysicalLayerWeights::Gdn(g),
                VisitState::Gdn {
                    conv_state,
                    recurrent_state_f32,
                    has_conv_state,
                },
            ) = (layer, vstate)
            {
                let qkv = capture
                    .gdn_qkv
                    .get(gdn_idx)
                    .ok_or_else(|| LmError::Config("missing captured gdn_qkv".to_owned()))?
                    .subslice(0, keep_len * conv_dim * 2)?;
                let mixed = capture
                    .gdn_mixed
                    .get(gdn_idx)
                    .ok_or_else(|| LmError::Config("missing captured gdn_mixed".to_owned()))?
                    .subslice(0, keep_len * conv_dim * 2)?;
                let b_buf = capture
                    .gdn_b
                    .get(gdn_idx)
                    .ok_or_else(|| LmError::Config("missing captured gdn_b".to_owned()))?
                    .subslice(0, keep_len * self.cfg.gdn_num_v_heads * 2)?;
                let a_buf = capture
                    .gdn_a
                    .get(gdn_idx)
                    .ok_or_else(|| LmError::Config("missing captured gdn_a".to_owned()))?
                    .subslice(0, keep_len * self.cfg.gdn_num_v_heads * 2)?;
                let dummy_conv = capture
                    .dummy_conv_out
                    .subslice(0, keep_len * conv_dim * 2)?;
                let dummy_y = capture.dummy_gdn_y.subslice(0, keep_len * val_dim * 4)?;

                encode_causal_conv1d_silu_bf16(
                    &self.ctx,
                    &batch,
                    qkv,
                    g.conv1d_weight.as_slice(),
                    conv_state.as_slice(),
                    dummy_conv,
                    CausalConv1dParams {
                        seq_len: keep_len,
                        channels: conv_dim,
                        kernel_size: self.cfg.gdn_conv_kernel,
                        has_state: *has_conv_state,
                        update_state: true,
                        reverse: false,
                    },
                )?;
                *has_conv_state = true;

                encode_gdn_recurrent_scan_f32(
                    &self.ctx,
                    &batch,
                    mixed,
                    b_buf,
                    a_buf,
                    g.a_log_f32.as_slice(),
                    g.dt_bias_f32.as_slice(),
                    recurrent_state_f32.as_slice(),
                    dummy_y,
                    GdnScanParams {
                        seq_len: keep_len,
                        commit_len: keep_len,
                        num_k_heads: self.cfg.gdn_num_k_heads,
                        num_v_heads: self.cfg.gdn_num_v_heads,
                        head_k_dim: self.cfg.gdn_head_k_dim,
                        head_v_dim: self.cfg.gdn_head_v_dim,
                    },
                )?;
                gdn_idx += 1;
            }
        }
        batch.commit_and_wait()?;
        lm_state.pos = lm_state.pos.saturating_add(keep_len);
        Ok(())
    }
}
