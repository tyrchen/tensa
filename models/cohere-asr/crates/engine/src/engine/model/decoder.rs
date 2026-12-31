use std::time::Instant;

use rand::Rng as _;
use tensa_ops::{DecodeStepGraph, decode_graph_key};

use super::{CohereAsrModel, DecodedSequence, MAX_DEC_TOKENS};
use crate::engine::EngineError;

impl CohereAsrModel {
    /// Runs the 4-layer GQA Transformer Decoder against the already-encoded chunk's Cross-Attention
    /// KV caches. Can be called multiple times (e.g. `verbatim` then `clean`) with zero
    /// re-encoding!
    ///
    /// # Errors
    /// Returns [`EngineError`] on GPU dispatch or buffer failure.
    pub fn decode_cached(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        mut on_token: Option<&mut dyn FnMut(u32) -> bool>,
    ) -> Result<DecodedSequence, EngineError> {
        let t0 = Instant::now();
        let valid_enc = self.caches.valid_enc_frames;
        let max_steps = max_new_tokens.min(MAX_DEC_TOKENS.saturating_sub(prompt_ids.len()));
        if prompt_ids.is_empty() || max_steps == 0 {
            return Ok(DecodedSequence {
                token_ids: Vec::new(),
                decoder_ms: 0.0,
            });
        }

        let eos = self.config.eos_token_id;
        let mut generated = Vec::with_capacity(max_steps.min(256));

        // 1. Prefill prompt tokens in one CommandBuffer -> first predicted token
        let mut next_tok = self.decoder_step_batched(
            prompt_ids,
            1,
            prompt_ids.len(),
            0,
            0,
            valid_enc,
            temperature,
        )?[0];

        for pos in (prompt_ids.len()..).take(max_steps) {
            if next_tok == eos {
                break;
            }
            generated.push(next_tok);
            if let Some(ref mut cb) = on_token
                && !cb(next_tok)
            {
                break;
            }
            if pos + 1 >= MAX_DEC_TOKENS {
                break;
            }
            next_tok =
                self.decoder_step_batched(&[next_tok], 1, 1, pos, 0, valid_enc, temperature)?[0];
        }

        let decoder_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(DecodedSequence {
            token_ids: generated,
            decoder_ms,
        })
    }

    /// Runs two decoder tracks (`prompt_a` and `prompt_b`, e.g. `verbatim` + `clean`) in lockstep
    /// `B = 2` against the shared static Cross-Attention KV caches, reading all decoder layer and
    /// tied `lm_head` weights ONCE per step. When one track emits `eos`, seamlessly finishes the
    /// remaining active track at `B = 1` in its own self-KV slot.
    ///
    /// # Errors
    /// Returns [`EngineError`] on GPU dispatch or buffer failure.
    pub fn decode_cached_dual(
        &mut self,
        prompt_a: &[u32],
        prompt_b: &[u32],
        max_new_tokens: usize,
        temperature: f32,
    ) -> Result<(DecodedSequence, DecodedSequence), EngineError> {
        if prompt_a.is_empty() || prompt_b.is_empty() || prompt_a.len() != prompt_b.len() {
            let a = self.decode_cached(prompt_a, max_new_tokens, temperature, None)?;
            let b = self.decode_cached(prompt_b, max_new_tokens, temperature, None)?;
            return Ok((a, b));
        }

        let t0 = Instant::now();
        let valid_enc = self.caches.valid_enc_frames;
        let prompt_len = prompt_a.len();
        let max_steps = max_new_tokens.min(MAX_DEC_TOKENS.saturating_sub(prompt_len));
        if max_steps == 0 {
            return Ok((
                DecodedSequence {
                    token_ids: Vec::new(),
                    decoder_ms: 0.0,
                },
                DecodedSequence {
                    token_ids: Vec::new(),
                    decoder_ms: 0.0,
                },
            ));
        }

        let eos = self.config.eos_token_id;
        let mut gen_a = Vec::with_capacity(max_steps.min(256));
        let mut gen_b = Vec::with_capacity(max_steps.min(256));

        // 1. Lockstep B=2 prefill of both prompts
        let mut stacked_prompt = Vec::with_capacity(prompt_len * 2);
        stacked_prompt.extend_from_slice(prompt_a);
        stacked_prompt.extend_from_slice(prompt_b);
        let first = self.decoder_step_batched(
            &stacked_prompt,
            2,
            prompt_len,
            0,
            0,
            valid_enc,
            temperature,
        )?;
        let mut tok_a = first[0];
        let mut tok_b = first[1];
        let mut done_a = false;
        let mut done_b = false;

        for pos in (prompt_len..).take(max_steps) {
            if !done_a {
                if tok_a == eos {
                    done_a = true;
                } else {
                    gen_a.push(tok_a);
                }
            }
            if !done_b {
                if tok_b == eos {
                    done_b = true;
                } else {
                    gen_b.push(tok_b);
                }
            }
            if (done_a && done_b) || pos + 1 >= MAX_DEC_TOKENS {
                break;
            }

            if !done_a && !done_b {
                let next = self.decoder_step_batched(
                    &[tok_a, tok_b],
                    2,
                    1,
                    pos,
                    0,
                    valid_enc,
                    temperature,
                )?;
                tok_a = next[0];
                tok_b = next[1];
            } else if !done_a {
                tok_a =
                    self.decoder_step_batched(&[tok_a], 1, 1, pos, 0, valid_enc, temperature)?[0];
            } else {
                tok_b =
                    self.decoder_step_batched(&[tok_b], 1, 1, pos, 1, valid_enc, temperature)?[0];
            }
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((
            DecodedSequence {
                token_ids: gen_a,
                decoder_ms: total_ms * 0.5,
            },
            DecodedSequence {
                token_ids: gen_b,
                decoder_ms: total_ms * 0.5,
            },
        ))
    }

    /// Runs one single-CommandBuffer decoder forward pass for `batch_size * seq_len` tokens
    /// starting at `pos_offset` (writing self-KV into slots `[batch_slot_offset .. +batch_size)`),
    /// returning `batch_size` sampled or greedy next token IDs.
    #[allow(clippy::too_many_arguments)]
    fn decoder_step_batched(
        &mut self,
        input_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        pos_offset: usize,
        batch_slot_offset: usize,
        valid_enc: usize,
        temperature: f32,
    ) -> Result<Vec<u32>, EngineError> {
        let dec_cfg = &self.config.decoder_config;
        let vocab = dec_cfg.vocab_size;

        self.caches.token_ids_u32.write_slice(0, input_ids)?;
        if seq_len == 1 {
            self.caches
                .pos_offset_u32
                .write_slice(0, &[pos_offset as u32])?;
        }

        let greedy = temperature <= 1e-4;
        if seq_len == 1 {
            let graph_key = decode_graph_key(&[
                batch_size as u64,
                batch_slot_offset as u64,
                valid_enc as u64,
                u64::from(greedy),
            ]);
            let mut graph = std::mem::replace(
                &mut self.decode_graph,
                DecodeStepGraph::new(self.ctx.shared_context()),
            );
            let res = graph.run_or_capture_sync(graph_key, || {
                self.encode_decoder_step_batched(
                    batch_size,
                    1,
                    pos_offset,
                    batch_slot_offset,
                    valid_enc,
                    greedy,
                )
            });
            self.decode_graph = graph;
            res?;
        } else {
            self.encode_decoder_step_batched(
                batch_size,
                seq_len,
                pos_offset,
                batch_slot_offset,
                valid_enc,
                greedy,
            )?;
        }

        if greedy {
            let ids = self.caches.argmax_out.read_vec::<u32>(0, batch_size)?;
            Ok(ids)
        } else {
            let logits = self
                .caches
                .logits_f32
                .read_vec::<f32>(0, batch_size * vocab)?;
            let mut out = Vec::with_capacity(batch_size);
            for b in 0..batch_size {
                out.push(sample_temperature(
                    &logits[b * vocab..(b + 1) * vocab],
                    temperature,
                ));
            }
            Ok(out)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_decoder_step_batched(
        &self,
        batch_size: usize,
        seq_len: usize,
        pos_offset: usize,
        batch_slot_offset: usize,
        valid_enc: usize,
        greedy: bool,
    ) -> Result<(), EngineError> {
        let total_rows = batch_size * seq_len;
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

        self.arena.reset();
        let h_a_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let h_b_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let norm_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let qkv_off = self.arena.alloc(total_rows * qkv_dim * 2)?;
        let q_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let attn_off = self.arena.alloc(total_rows * d_dec * 2)?;
        let gate_up_off = self.arena.alloc(total_rows * 2 * d_ff * 2)?;
        let gate_off = self.arena.alloc(total_rows * d_ff * 2)?;
        let logits_off = self.arena.alloc(batch_size * vocab * 2)?;
        let abuf = self.arena.buffer();

        let batch = self.ctx.begin_unretained_batch()?;
        self.ops.embed_lookup(
            &batch,
            &self.caches.token_ids_u32,
            &self.embed_table,
            abuf,
            h_a_off,
            total_rows,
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
                total_rows,
                d_dec,
                eps,
            )?;
        }

        for (l, layer) in self.decoder_layers.iter().enumerate() {
            // 1. Causal GQA Self-Attention (fused QKV + QK-Norm + RoPE + KV write -> 4-warp GQA)
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.self_qkv,
                None,
                abuf,
                qkv_off,
                total_rows,
            )?;
            if seq_len == 1 {
                // Single-token decode reads `pos_offset` from device buffer `pos_offset_u32` so
                // CUDA Graph replay needs ZERO `cuGraphExecKernelNodeSetParams` calls per step.
                self.ops.dec_qkv_split_norm_rope_kv_devpos(
                    &batch,
                    abuf,
                    qkv_off,
                    &layer.self_q_norm,
                    &layer.self_k_norm,
                    abuf,
                    q_off,
                    &self.caches.self_k[l],
                    &self.caches.self_v[l],
                    &self.caches.pos_offset_u32,
                    batch_size,
                    1,
                    n_q,
                    n_kv,
                    head_dim,
                    MAX_DEC_TOKENS,
                    batch_slot_offset,
                    rope_theta,
                    eps,
                )?;
                self.ops.decoder_causal_gqa_batched_devpos(
                    &batch,
                    abuf,
                    q_off,
                    &self.caches.self_k[l],
                    &self.caches.self_v[l],
                    abuf,
                    attn_off,
                    &self.caches.pos_offset_u32,
                    batch_size,
                    1,
                    MAX_DEC_TOKENS,
                    batch_slot_offset,
                    n_q,
                    n_kv,
                    head_dim,
                )?;
            } else {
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
                    batch_size,
                    seq_len,
                    n_q,
                    n_kv,
                    head_dim,
                    pos_offset,
                    MAX_DEC_TOKENS,
                    batch_slot_offset,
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
                    batch_size,
                    seq_len,
                    pos_offset,
                    MAX_DEC_TOKENS,
                    batch_slot_offset,
                    n_q,
                    n_kv,
                    head_dim,
                )?;
            }
            self.ops.linear(
                &batch,
                abuf,
                attn_off,
                &layer.self_o,
                None,
                abuf,
                q_off,
                total_rows,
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
                total_rows,
                d_dec,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            // 2. Cross-Attention over static Encoder KV caches (4-warp Split-KV)
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.cross_q,
                None,
                abuf,
                q_off,
                total_rows,
            )?;
            self.ops.qk_norm_only(
                &batch,
                abuf,
                q_off,
                &layer.cross_q_norm,
                total_rows,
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
                total_rows,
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
                total_rows,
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
                total_rows,
                d_dec,
                eps,
            )?;
            std::mem::swap(&mut cur_h, &mut alt_h);

            // 3. Fused SwiGLU FFN -> fused add + next layer self_norm (or decoder_final_norm)
            self.ops.linear(
                &batch,
                abuf,
                norm_off,
                &layer.ffn_gate_up,
                None,
                abuf,
                gate_up_off,
                total_rows,
            )?;
            self.ops
                .swiglu_split(&batch, abuf, gate_up_off, abuf, gate_off, total_rows, d_ff)?;
            self.ops.linear(
                &batch,
                abuf,
                gate_off,
                &layer.ffn_down,
                None,
                abuf,
                attn_off,
                total_rows,
            )?;
            if l + 1 < n_dec {
                self.ops.add_rmsnorm(
                    &batch,
                    abuf,
                    cur_h,
                    abuf,
                    attn_off,
                    &self.decoder_layers[l + 1].self_norm,
                    abuf,
                    alt_h,
                    abuf,
                    norm_off,
                    1.0,
                    total_rows,
                    d_dec,
                    eps,
                )?;
                std::mem::swap(&mut cur_h, &mut alt_h);
            } else if seq_len == 1 {
                self.ops.add_rmsnorm(
                    &batch,
                    abuf,
                    cur_h,
                    abuf,
                    attn_off,
                    &self.decoder_final_norm,
                    abuf,
                    alt_h,
                    abuf,
                    norm_off,
                    1.0,
                    batch_size,
                    d_dec,
                    eps,
                )?;
                std::mem::swap(&mut cur_h, &mut alt_h);
            } else {
                self.ops.add_scaled(
                    &batch,
                    abuf,
                    cur_h,
                    abuf,
                    attn_off,
                    abuf,
                    alt_h,
                    1.0,
                    total_rows * d_dec,
                )?;
                std::mem::swap(&mut cur_h, &mut alt_h);
                if batch_size == 1 {
                    let last_off = cur_h + (seq_len - 1) * d_dec * 2;
                    self.ops.rmsnorm(
                        &batch,
                        abuf,
                        last_off,
                        &self.decoder_final_norm,
                        abuf,
                        norm_off,
                        1,
                        d_dec,
                        eps,
                    )?;
                } else {
                    self.ops.gather_last_rows(
                        &batch, abuf, cur_h, abuf, q_off, batch_size, seq_len, d_dec,
                    )?;
                    self.ops.rmsnorm(
                        &batch,
                        abuf,
                        q_off,
                        &self.decoder_final_norm,
                        abuf,
                        norm_off,
                        batch_size,
                        d_dec,
                        eps,
                    )?;
                }
            }
        }

        // Tied lm_head -> GPU Argmax (or F32 sampling)
        self.ops.linear(
            &batch,
            abuf,
            norm_off,
            &self.lm_head,
            None,
            abuf,
            logits_off,
            batch_size,
        )?;

        if greedy {
            if batch_size == 1 {
                self.ops.argmax_bf16(
                    &batch,
                    abuf,
                    logits_off,
                    &self.caches.argmax_vals,
                    &self.caches.argmax_idxs,
                    &self.caches.argmax_out,
                    vocab,
                )?;
            } else {
                self.ops.argmax_batched_bf16(
                    &batch,
                    abuf,
                    logits_off,
                    &self.caches.argmax_vals,
                    &self.caches.argmax_idxs,
                    &self.caches.argmax_out,
                    batch_size,
                    vocab,
                )?;
            }
        } else {
            self.ops.logits_bf16_to_f32(
                &batch,
                abuf,
                logits_off,
                &self.caches.logits_f32,
                batch_size * vocab,
            )?;
        }
        batch.commit_and_wait()?;
        Ok(())
    }
}

fn sample_temperature(logits: &[f32], temperature: f32) -> u32 {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let inv_t = 1.0 / temperature.max(1e-4);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &v in logits {
        let p = f64::from((v - max_v) * inv_t).exp();
        probs.push(p);
        sum += p;
    }
    let mut rng = rand::rng();
    let r = rng.random::<f64>() * sum;
    let mut acc = 0.0_f64;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p;
        if acc >= r {
            return idx as u32;
        }
    }
    (logits.len().saturating_sub(1)) as u32
}
