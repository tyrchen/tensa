use std::path::Path;

use super::{CohereAsrModel, MAX_DEC_TOKENS};
use crate::{
    engine::{
        EngineError,
        lora_train::{AsrLoraInfo, load_asr_lora_adapter},
    },
    metal_runtime::WeightMatrix,
};

impl CohereAsrModel {
    /// Runs a single teacher-forcing decoder pass over `input_ids` against the already-encoded
    /// chunk's Cross-Attention KV caches and returns `(final_norm_hidden_f32 [S, D],
    /// base_logits_f32 [S, V])` for every token position `0..S`.
    ///
    /// # Errors
    /// Returns [`EngineError`] if `input_ids` is empty/too long or GPU dispatch fails.
    #[allow(clippy::too_many_lines)]
    pub fn extract_decoder_teacher_forcing_states(
        &mut self,
        input_ids: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > MAX_DEC_TOKENS {
            return Err(EngineError::Config(format!(
                "teacher-forcing input length must be in 1..={MAX_DEC_TOKENS}, got {seq_len}"
            )));
        }
        let valid_enc = self.caches.valid_enc_frames;
        let dec_cfg = &self.config.decoder_config;
        let d_dec = dec_cfg.hidden_size;
        let d_ff = dec_cfg.intermediate_size;
        let n_q = dec_cfg.num_attention_heads;
        let n_kv = dec_cfg.num_key_value_heads;
        let head_dim = dec_cfg.head_dim;
        let kv_dim = n_kv * head_dim;
        let qkv_dim = n_q * head_dim + 2 * kv_dim;
        let vocab = dec_cfg.vocab_size;
        let eps = dec_cfg.rms_norm_eps;
        let rope_theta = dec_cfg.rope_parameters.rope_theta;

        self.caches.token_ids_u32.write_slice(0, input_ids)?;

        self.arena.reset();
        let h_a_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let h_b_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let norm_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let qkv_off = self.arena.alloc(seq_len * qkv_dim * 2)?;
        let q_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let attn_off = self.arena.alloc(seq_len * d_dec * 2)?;
        let gate_up_off = self.arena.alloc(seq_len * 2 * d_ff * 2)?;
        let gate_off = self.arena.alloc(seq_len * d_ff * 2)?;
        let logits_off = self.arena.alloc(seq_len * vocab * 2)?;
        let abuf = self.arena.buffer();

        let batch = self.ctx.begin_unretained_batch()?;
        self.ops.embed_lookup(
            &batch,
            &self.caches.token_ids_u32,
            &self.embed_table,
            abuf,
            h_a_off,
            seq_len,
            d_dec,
        )?;

        let mut cur_h = h_a_off;
        let mut alt_h = h_b_off;
        let n_dec = self.decoder_layers.len();

        if let Some(first_layer) = self.decoder_layers.first() {
            self.ops.rmsnorm(
                &batch,
                abuf,
                cur_h,
                &first_layer.self_norm,
                abuf,
                norm_off,
                seq_len,
                d_dec,
                eps,
            )?;
        }

        for (l, layer) in self.decoder_layers.iter().enumerate() {
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.self_qkv,
                None,
                abuf,
                qkv_off,
                seq_len,
            )?;
            self.ops.dec_qkv_split_norm_rope_kv(
                &batch,
                abuf,
                qkv_off,
                &layer.self_q_norm,
                &layer.self_k_norm,
                abuf,
                q_off,
                &self.caches.self_k[l],
                &self.caches.self_v[l],
                1,
                seq_len,
                n_q,
                n_kv,
                head_dim,
                0,
                MAX_DEC_TOKENS,
                0,
                rope_theta,
                eps,
            )?;
            self.ops.decoder_causal_gqa_batched(
                &batch,
                abuf,
                q_off,
                &self.caches.self_k[l],
                &self.caches.self_v[l],
                abuf,
                attn_off,
                1,
                seq_len,
                0,
                MAX_DEC_TOKENS,
                0,
                n_q,
                n_kv,
                head_dim,
            )?;
            self.ops.linear(
                &batch,
                abuf,
                attn_off,
                &layer.self_o,
                None,
                abuf,
                q_off,
                seq_len,
            )?;
            self.ops.add_rmsnorm(
                &batch,
                abuf,
                cur_h,
                abuf,
                q_off,
                &layer.cross_norm,
                abuf,
                alt_h,
                abuf,
                norm_off,
                1.0,
                seq_len,
                d_dec,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.cross_q,
                None,
                abuf,
                q_off,
                seq_len,
            )?;
            self.ops.qk_norm_only(
                &batch,
                abuf,
                q_off,
                &layer.cross_q_norm,
                seq_len,
                n_q,
                head_dim,
                eps,
            )?;
            self.ops.decoder_cross_attn(
                &batch,
                abuf,
                q_off,
                &self.caches.cross_k[l],
                &self.caches.cross_v[l],
                abuf,
                attn_off,
                seq_len,
                valid_enc,
                n_q,
                head_dim,
            )?;
            self.ops.linear(
                &batch,
                abuf,
                attn_off,
                &layer.cross_o,
                None,
                abuf,
                q_off,
                seq_len,
            )?;
            self.ops.add_rmsnorm(
                &batch,
                abuf,
                cur_h,
                abuf,
                q_off,
                &layer.ffn_norm,
                abuf,
                alt_h,
                abuf,
                norm_off,
                1.0,
                seq_len,
                d_dec,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.ffn_gate_up,
                None,
                abuf,
                gate_up_off,
                seq_len,
            )?;
            self.ops
                .swiglu_split(&batch, abuf, gate_up_off, abuf, gate_off, seq_len, d_ff)?;
            self.ops.linear(
                &batch,
                abuf,
                gate_off,
                &layer.ffn_down,
                None,
                abuf,
                attn_off,
                seq_len,
            )?;
            let next_norm = if l + 1 < n_dec {
                &self.decoder_layers[l + 1].self_norm
            } else {
                &self.decoder_final_norm
            };
            self.ops.add_rmsnorm(
                &batch, abuf, cur_h, abuf, attn_off, next_norm, abuf, alt_h, abuf, norm_off, 1.0,
                seq_len, d_dec, eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);
        }

        self.ops.linear(
            &batch,
            abuf,
            norm_off,
            &self.lm_head,
            None,
            abuf,
            logits_off,
            seq_len,
        )?;
        batch.commit_and_wait()?;

        let hidden_u16 = abuf.read_vec::<u16>(norm_off, seq_len * d_dec)?;
        let logits_u16 = abuf.read_vec::<u16>(logits_off, seq_len * vocab)?;
        let hidden_f32: Vec<f32> = hidden_u16
            .into_iter()
            .map(|bits| half::bf16::from_bits(bits).to_f32())
            .collect();
        let logits_f32: Vec<f32> = logits_u16
            .into_iter()
            .map(|bits| half::bf16::from_bits(bits).to_f32())
            .collect();
        Ok((hidden_f32, logits_f32))
    }

    /// Loads a BLAKE3-verified LM-Head LoRA adapter and fuses `scale * (B @ A)` directly into the
    /// GPU `lm_head` matrix (`0.00 ms` runtime overhead, leaving `embed_table` untouched).
    ///
    /// # Errors
    /// Returns [`EngineError`] on invalid adapter files, checksum mismatch, or shape mismatch.
    #[allow(clippy::cast_precision_loss)]
    pub fn apply_lm_head_lora(&mut self, adapter_dir: &Path) -> Result<AsrLoraInfo, EngineError> {
        let (info, a, b) = load_asr_lora_adapter(adapter_dir)?;
        let d = self.config.decoder_config.hidden_size;
        let v = self.config.decoder_config.vocab_size;
        if info.hidden_size != d || info.vocab_size != v {
            return Err(EngineError::Config(format!(
                "ASR LoRA dims ({}, {}) do not match loaded model ({d}, {v})",
                info.hidden_size, info.vocab_size
            )));
        }

        // Read existing BF16 base weights (from `lm_head` when BF16, or untied `embed_table` when
        // quantized) so fusion works seamlessly for both BF16 and Q4/Q8 models.
        let mut base_u16 = match &self.lm_head {
            WeightMatrix::Bf16 { weights, .. } => weights.read_vec::<u16>(0, v * d)?,
            WeightMatrix::Q8 { .. } | WeightMatrix::Q4 { .. } => {
                self.embed_table.read_vec::<u16>(0, v * d)?
            }
        };

        let r = info.rank;
        let scale = info.alpha / (r as f32);
        for row in 0..v {
            let b_row = &b[row * r..(row + 1) * r];
            let w_row = &mut base_u16[row * d..(row + 1) * d];
            for col in 0..d {
                let mut delta = 0.0_f32;
                for k in 0..r {
                    delta += b_row[k] * a[k * d + col];
                }
                if delta != 0.0 {
                    let cur = half::bf16::from_bits(w_row[col]).to_f32();
                    w_row[col] = half::bf16::from_f32(cur + scale * delta).to_bits();
                }
            }
        }

        match &mut self.lm_head {
            WeightMatrix::Bf16 { weights, .. } => {
                weights.write_slice(0, &base_u16)?;
            }
            WeightMatrix::Q8 { .. } | WeightMatrix::Q4 { .. } => {
                let mut buf = self.ctx.alloc_buffer(v * d * 2)?;
                buf.write_slice(0, &base_u16)?;
                self.residency.add_buffer(&buf);
                self.lm_head = WeightMatrix::Bf16 {
                    weights: buf,
                    out_dim: v,
                    in_dim: d,
                };
            }
        }
        Ok(info)
    }
}
