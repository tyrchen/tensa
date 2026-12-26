//! Pure-Metal Gemma 4 12B INT8-ConvRot text encoder and `FeatureExtractorV2` forward pass.

use std::{path::Path, sync::Arc};

use half::bf16;
use tokenizers::Tokenizer;

use crate::{
    gemma::config::{Gemma4TextConfig, GemmaError, LayerAttentionType},
    metal_runtime::{
        LinearWeight, MetalBuffer, MetalContext, MetalOps, MetalResidencySet, SafetensorsReader,
        ScratchArena,
    },
};

/// Output of Stage A (`GemmaTextEncoder::encode_prompt`): compact BF16 text conditioning
/// tensors ready for Stage B (`ltx-dit`), allowing the ~15.4 GiB Gemma weights to be
/// dropped immediately before loading the 22B DiT.
#[derive(Debug, Clone)]
pub struct EncodedPrompt {
    /// Padded sequence length (multiple of 128 for LTX-2.5 learnable registers).
    pub seq_len: usize,
    /// Binary attention mask (`1` = valid token, `0` = left-padding) of length `seq_len`.
    pub attention_mask: Vec<u32>,
    /// Projected video text features `[seq_len, video_dim]` (4096 for LTX-2.5) in BF16.
    pub video_features: Vec<bf16>,
    /// Video feature width (4096).
    pub video_dim: usize,
    /// Projected audio text features `[seq_len, audio_dim]` (2048 for LTX-2.5) in BF16.
    pub audio_features: Vec<bf16>,
    /// Audio feature width (2048).
    pub audio_dim: usize,
}

#[derive(Debug)]
struct GemmaLayer {
    attn_type: LayerAttentionType,
    input_layernorm: MetalBuffer,
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: Option<LinearWeight>,
    o_proj: LinearWeight,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
    post_attention_layernorm: MetalBuffer,
    pre_feedforward_layernorm: MetalBuffer,
    gate_proj: LinearWeight,
    up_proj: LinearWeight,
    down_proj: LinearWeight,
    post_feedforward_layernorm: MetalBuffer,
    layer_scalar: f32,
}

impl GemmaLayer {
    fn add_to_residency(&self, res: &mut MetalResidencySet) {
        res.add_buffer(&self.input_layernorm);
        self.q_proj.add_to_residency(res);
        self.k_proj.add_to_residency(res);
        if let Some(v) = &self.v_proj {
            v.add_to_residency(res);
        }
        self.o_proj.add_to_residency(res);
        res.add_buffer(&self.q_norm);
        res.add_buffer(&self.k_norm);
        res.add_buffer(&self.post_attention_layernorm);
        res.add_buffer(&self.pre_feedforward_layernorm);
        self.gate_proj.add_to_residency(res);
        self.up_proj.add_to_residency(res);
        self.down_proj.add_to_residency(res);
        res.add_buffer(&self.post_feedforward_layernorm);
    }
}

/// Pure-Metal Gemma 4 12B text encoder + `FeatureExtractorV2` owning its own
/// [`MetalResidencySet`] so dropping this struct immediately reclaims ~15.4 GiB unified memory.
pub struct GemmaTextEncoder {
    ctx: Arc<MetalContext>,
    ops: Arc<MetalOps>,
    config: Gemma4TextConfig,
    tokenizer: Option<Tokenizer>,
    embed_tokens: MetalBuffer,
    layers: Vec<GemmaLayer>,
    final_norm: MetalBuffer,
    video_aggregate_embed: LinearWeight,
    audio_aggregate_embed: LinearWeight,
    residency: MetalResidencySet,
}

impl std::fmt::Debug for GemmaTextEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GemmaTextEncoder")
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.config.hidden_size)
            .field("has_tokenizer", &self.tokenizer.is_some())
            .field("residency", &self.residency)
            .finish()
    }
}

impl Drop for GemmaTextEncoder {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&self.residency);
    }
}

impl GemmaTextEncoder {
    /// Loads `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` (or BF16 equivalent)
    /// directly into unified-memory GPU buffers via `pread` and pins them with a dedicated
    /// `MTLResidencySet`.
    ///
    /// # Errors
    /// Returns [`GemmaError`] if checkpoint loading, metadata parsing, or tokenizer decoding fails.
    pub fn load(
        ctx: Arc<MetalContext>,
        ops: Arc<MetalOps>,
        checkpoint_path: &Path,
    ) -> Result<Self, GemmaError> {
        let reader = SafetensorsReader::open_file(checkpoint_path)?;
        let config = Gemma4TextConfig::from_safetensors_metadata(reader.metadata())?;

        let tokenizer = if reader.contains("tokenizer_json") {
            let bytes = reader.read_raw_bytes("tokenizer_json")?;
            let tok = Tokenizer::from_bytes(&bytes).map_err(|e| {
                GemmaError::Tokenizer(format!("failed to parse embedded tokenizer_json: {e}"))
            })?;
            Some(tok)
        } else {
            None
        };

        let mut residency = ctx.new_residency_set(config.num_hidden_layers * 24 + 16)?;

        let embed_tokens = reader.load_bf16_tensor(&ctx, "model.embed_tokens.weight")?;
        residency.add_buffer(&embed_tokens);

        // Sequential pread avoids MTLDevice allocation lock contention on APFS/Unified Memory.
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for (i, &attn_type) in config.layer_types.iter().enumerate() {
            let p = format!("model.layers.{i}");
            let v_key = format!("{p}.self_attn.v_proj.weight");
            let v_proj = if reader.contains(&v_key) {
                Some(reader.load_linear(&ctx, &format!("{p}.self_attn.v_proj"))?)
            } else {
                None
            };
            let scalar_key = format!("{p}.layer_scalar");
            let layer_scalar = if reader.contains(&scalar_key) {
                reader
                    .read_f32_vec(&scalar_key)?
                    .first()
                    .copied()
                    .unwrap_or(1.0)
            } else {
                1.0
            };

            let layer = GemmaLayer {
                attn_type,
                input_layernorm: reader
                    .load_bf16_tensor(&ctx, &format!("{p}.input_layernorm.weight"))?,
                q_proj: reader.load_linear(&ctx, &format!("{p}.self_attn.q_proj"))?,
                k_proj: reader.load_linear(&ctx, &format!("{p}.self_attn.k_proj"))?,
                v_proj,
                o_proj: reader.load_linear(&ctx, &format!("{p}.self_attn.o_proj"))?,
                q_norm: reader.load_bf16_tensor(&ctx, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: reader.load_bf16_tensor(&ctx, &format!("{p}.self_attn.k_norm.weight"))?,
                post_attention_layernorm: reader
                    .load_bf16_tensor(&ctx, &format!("{p}.post_attention_layernorm.weight"))?,
                pre_feedforward_layernorm: reader
                    .load_bf16_tensor(&ctx, &format!("{p}.pre_feedforward_layernorm.weight"))?,
                gate_proj: reader.load_linear(&ctx, &format!("{p}.mlp.gate_proj"))?,
                up_proj: reader.load_linear(&ctx, &format!("{p}.mlp.up_proj"))?,
                down_proj: reader.load_linear(&ctx, &format!("{p}.mlp.down_proj"))?,
                post_feedforward_layernorm: reader
                    .load_bf16_tensor(&ctx, &format!("{p}.post_feedforward_layernorm.weight"))?,
                layer_scalar,
            };
            layer.add_to_residency(&mut residency);
            layers.push(layer);
        }

        let final_norm = reader.load_bf16_tensor(&ctx, "model.norm.weight")?;
        residency.add_buffer(&final_norm);

        let video_aggregate_embed =
            reader.load_linear(&ctx, "text_embedding_projection.video_aggregate_embed")?;
        let audio_aggregate_embed =
            reader.load_linear(&ctx, "text_embedding_projection.audio_aggregate_embed")?;
        video_aggregate_embed.add_to_residency(&mut residency);
        audio_aggregate_embed.add_to_residency(&mut residency);

        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            ops,
            config,
            tokenizer,
            embed_tokens,
            layers,
            final_norm,
            video_aggregate_embed,
            audio_aggregate_embed,
            residency,
        })
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &Gemma4TextConfig {
        &self.config
    }

    /// Total GPU weight bytes pinned in this encoder's residency set.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.residency.total_bytes() as usize
    }

    /// Tokenizes `prompt` using the embedded Gemma 4 tokenizer and left-pads to a multiple
    /// of `alignment` (128 for LTX-2.5 learnable registers).
    ///
    /// # Errors
    /// Returns [`GemmaError::Tokenizer`] if no embedded tokenizer exists or encoding fails.
    pub fn tokenize_left_padded(
        &self,
        prompt: &str,
        alignment: usize,
        max_length: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), GemmaError> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            GemmaError::Tokenizer("checkpoint does not contain embedded tokenizer_json".to_owned())
        })?;
        let enc = tok
            .encode(prompt, true)
            .map_err(|e| GemmaError::Tokenizer(format!("encode failed: {e}")))?;
        let mut raw_ids = enc.get_ids().to_vec();
        if raw_ids.is_empty() || raw_ids[0] != self.config.bos_token_id {
            raw_ids.insert(0, self.config.bos_token_id);
        }
        if raw_ids.len() > max_length {
            raw_ids.truncate(max_length);
        }

        let align = alignment.max(1);
        let padded_len = raw_ids.len().div_ceil(align) * align;
        let pad_count = padded_len - raw_ids.len();

        let mut ids = vec![self.config.pad_token_id; padded_len];
        let mut mask = vec![0u32; padded_len];
        ids[pad_count..].copy_from_slice(&raw_ids);
        for m in &mut mask[pad_count..] {
            *m = 1;
        }
        Ok((ids, mask))
    }

    /// Tokenizes and encodes a text prompt into `(video_features, audio_features)` on GPU
    /// using the default official `1024`-token context length (`TOKENIZER_MAX_LENGTH`).
    ///
    /// # Errors
    /// Returns [`GemmaError`] on tokenization or GPU execution failure.
    pub fn encode_prompt(&self, prompt: &str) -> Result<EncodedPrompt, GemmaError> {
        self.encode_prompt_with_len(prompt, 1024)
    }

    /// Tokenizes and encodes a text prompt into `(video_features, audio_features)` of length
    /// `target_seq_len` (must be a non-zero multiple of 128 for LTX-2.5 learnable registers).
    ///
    /// **P0.2 Exact Prefix-Trim Optimization (`clade:DES-421`)**: Because Gemma 4 is strictly
    /// causal and masks leading `<pad>` tokens while starting RoPE position IDs at the first
    /// valid token, executing the 48 transformer layers ONLY over the `n_valid` real tokens and
    /// right-padding the projected features to `target_seq_len` is mathematically identical to
    /// running all `1024` tokens, while accelerating encoding by ~10x.
    ///
    /// # Errors
    /// Returns [`GemmaError`] on tokenization or GPU execution failure.
    pub fn encode_prompt_with_len(
        &self,
        prompt: &str,
        target_seq_len: usize,
    ) -> Result<EncodedPrompt, GemmaError> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            GemmaError::Tokenizer("checkpoint does not contain embedded tokenizer_json".to_owned())
        })?;
        let target_len = target_seq_len.max(128).div_ceil(128) * 128;
        let enc = tok
            .encode(prompt, true)
            .map_err(|e| GemmaError::Tokenizer(format!("encode failed: {e}")))?;
        let mut raw_ids = enc.get_ids().to_vec();
        if raw_ids.is_empty() || raw_ids[0] != self.config.bos_token_id {
            raw_ids.insert(0, self.config.bos_token_id);
        }
        if raw_ids.len() > target_len {
            raw_ids.truncate(target_len);
        }

        let valid_len = raw_ids.len();
        let valid_mask = vec![1u32; valid_len];
        let trimmed = self.encode_tokens(&raw_ids, &valid_mask)?;

        if valid_len == target_len {
            return Ok(trimmed);
        }

        let mut attention_mask = vec![0u32; target_len];
        attention_mask[..valid_len].fill(1);

        let mut video_features = vec![bf16::ZERO; target_len * trimmed.video_dim];
        video_features[..valid_len * trimmed.video_dim].copy_from_slice(&trimmed.video_features);

        let mut audio_features = vec![bf16::ZERO; target_len * trimmed.audio_dim];
        audio_features[..valid_len * trimmed.audio_dim].copy_from_slice(&trimmed.audio_features);

        Ok(EncodedPrompt {
            seq_len: target_len,
            attention_mask,
            video_features,
            video_dim: trimmed.video_dim,
            audio_features,
            audio_dim: trimmed.audio_dim,
        })
    }

    /// Runs the 48-layer Gemma 4 prefill + `FeatureExtractorV2` on pre-tokenized `(token_ids,
    /// mask)`.
    ///
    /// # Errors
    /// Returns [`GemmaError`] if input shapes mismatch or GPU execution fails.
    #[allow(clippy::cast_precision_loss)]
    pub fn encode_tokens(
        &self,
        token_ids: &[u32],
        attention_mask: &[u32],
    ) -> Result<EncodedPrompt, GemmaError> {
        let seq_len = token_ids.len();
        if seq_len == 0 || seq_len != attention_mask.len() {
            return Err(GemmaError::Config(format!(
                "invalid token_ids ({seq_len}) / attention_mask ({}) lengths",
                attention_mask.len()
            )));
        }

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let num_layers = self.layers.len();
        let total_states = num_layers + 1;
        let eps = self.config.rms_norm_eps;
        let embed_scale = (hidden as f32).sqrt();

        // Count leading left-pad tokens (`mask[t] == 0`) so causal SDPA masks them out
        // and RoPE position IDs begin at 0 on the first valid token (`<bos>`).
        let first_valid_pos = attention_mask.iter().position(|&m| m != 0).unwrap_or(0);

        // Precompute RoPE tables for sliding and full attention layers.
        let (sl_cos, sl_sin) = Gemma4TextConfig::build_rope_tables(
            seq_len,
            self.config.head_dim,
            &self.config.rope_parameters.sliding_attention,
            first_valid_pos,
        );
        let (fl_cos, fl_sin) = Gemma4TextConfig::build_rope_tables(
            seq_len,
            self.config.global_head_dim,
            &self.config.rope_parameters.full_attention,
            first_valid_pos,
        );
        let sl_cos_buf = self.ctx.buffer_from_slice(&sl_cos)?;
        let sl_sin_buf = self.ctx.buffer_from_slice(&sl_sin)?;
        let fl_cos_buf = self.ctx.buffer_from_slice(&fl_cos)?;
        let fl_sin_buf = self.ctx.buffer_from_slice(&fl_sin)?;

        let ids_buf = self.ctx.buffer_from_slice(token_ids)?;
        let mask_buf = self.ctx.buffer_from_slice(attention_mask)?;

        // Persistent buffers across the 48 layers:
        // - `hidden_buf`: [seq_len, hidden] BF16
        // - `stacked_norm`: [seq_len, hidden * (num_layers + 1)] BF16 (for FeatureExtractorV2)
        let hidden_buf = self.ctx.alloc_buffer(seq_len * hidden * 2)?;
        let stacked_norm = self.ctx.alloc_buffer(seq_len * hidden * total_states * 2)?;

        // Scratch arena sized for one full layer's temporaries (Q, K, V, attn_out, gate, up, rot).
        let max_q_dim = (self.config.num_attention_heads * self.config.head_dim)
            .max(self.config.num_attention_heads * self.config.global_head_dim);
        let scratch_elems = seq_len * (hidden * 4 + max_q_dim * 4 + inter * 4);
        let arena = ScratchArena::new(&self.ctx, scratch_elems * 2 + 4 * 1024 * 1024)?;

        // 1. Embedding lookup + scatter state 0 (embedding output).
        {
            let batch = self.ctx.begin_unretained_batch()?;
            self.ops.embed_lookup(
                &batch,
                ids_buf.as_slice(),
                self.embed_tokens.as_slice(),
                hidden_buf.as_slice(),
                seq_len,
                hidden,
                self.config.vocab_size,
                embed_scale,
            )?;
            self.ops.barrier(&batch);
            self.ops.scatter_layer_rms(
                &batch,
                hidden_buf.as_slice(),
                mask_buf.as_slice(),
                stacked_norm.as_slice(),
                seq_len,
                hidden,
                total_states,
                0,
                eps,
            )?;
            batch.commit_and_wait()?;
        }

        // 2. Run 48 transformer layers (1 command buffer per layer for GPU watchdog safety).
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            arena.reset();
            let batch = self.ctx.begin_unretained_batch()?;

            let (head_dim, kv_heads, sliding_window, cos_buf, sin_buf) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    self.config.head_dim,
                    self.config.num_key_value_heads,
                    self.config.sliding_window,
                    &sl_cos_buf,
                    &sl_sin_buf,
                ),
                LayerAttentionType::FullAttention => (
                    self.config.global_head_dim,
                    self.config.num_global_key_value_heads,
                    0,
                    &fl_cos_buf,
                    &fl_sin_buf,
                ),
            };
            let n_heads = self.config.num_attention_heads;
            let q_dim = n_heads * head_dim;
            let kv_dim = kv_heads * head_dim;

            // 2a. Pre-attention RMSNorm
            let norm_buf = arena.alloc_elems::<bf16>(seq_len * hidden)?;
            self.ops.rmsnorm(
                &batch,
                hidden_buf.as_slice(),
                Some(layer.input_layernorm.as_slice()),
                norm_buf,
                seq_len,
                hidden,
                eps,
            )?;
            self.ops.barrier(&batch);

            // 2b. Q/K/V projections (share single Block-FWHT rotation when ConvRot matches!)
            let q_buf = arena.alloc_elems::<bf16>(seq_len * q_dim)?;
            let k_buf = arena.alloc_elems::<bf16>(seq_len * kv_dim)?;
            let v_buf = arena.alloc_elems::<bf16>(seq_len * kv_dim)?;

            if let Some(g) = layer.q_proj.convrot_group_size()
                && layer.k_proj.convrot_group_size() == Some(g)
                && layer
                    .v_proj
                    .as_ref()
                    .is_none_or(|vp| vp.convrot_group_size() == Some(g))
            {
                let x_rot = arena.alloc_elems::<bf16>(seq_len * hidden)?;
                self.ops
                    .fwht_block(&batch, norm_buf, x_rot, seq_len, hidden, g)?;
                self.ops.barrier(&batch);
                self.ops
                    .linear_pre_rotated(&batch, x_rot, &layer.q_proj, q_buf, seq_len)?;
                self.ops
                    .linear_pre_rotated(&batch, x_rot, &layer.k_proj, k_buf, seq_len)?;
                if let Some(vp) = &layer.v_proj {
                    self.ops
                        .linear_pre_rotated(&batch, x_rot, vp, v_buf, seq_len)?;
                }
            } else {
                self.ops
                    .linear(&batch, &arena, norm_buf, &layer.q_proj, q_buf, seq_len)?;
                self.ops
                    .linear(&batch, &arena, norm_buf, &layer.k_proj, k_buf, seq_len)?;
                if let Some(vp) = &layer.v_proj {
                    self.ops
                        .linear(&batch, &arena, norm_buf, vp, v_buf, seq_len)?;
                }
            }
            self.ops.barrier(&batch);

            // 2c. Per-head Q-norm, K-norm, parameter-free V-norm (when k_eq_v, V reads raw K!)
            let v_src = if layer.v_proj.is_some() { v_buf } else { k_buf };
            self.ops.rmsnorm(
                &batch,
                v_src,
                None,
                v_buf,
                seq_len * kv_heads,
                head_dim,
                eps,
            )?;
            if layer.v_proj.is_none() {
                // Ensure V finished reading raw K before K-norm mutates k_buf in-place.
                self.ops.barrier(&batch);
            }
            self.ops.rmsnorm(
                &batch,
                q_buf,
                Some(layer.q_norm.as_slice()),
                q_buf,
                seq_len * n_heads,
                head_dim,
                eps,
            )?;
            self.ops.rmsnorm(
                &batch,
                k_buf,
                Some(layer.k_norm.as_slice()),
                k_buf,
                seq_len * kv_heads,
                head_dim,
                eps,
            )?;
            self.ops.barrier(&batch);

            // 2d. RoPE on Q and K
            self.ops.apply_shared_rope(
                &batch,
                q_buf,
                cos_buf.as_slice(),
                sin_buf.as_slice(),
                seq_len,
                n_heads,
                head_dim,
            )?;
            self.ops.apply_shared_rope(
                &batch,
                k_buf,
                cos_buf.as_slice(),
                sin_buf.as_slice(),
                seq_len,
                kv_heads,
                head_dim,
            )?;
            self.ops.barrier(&batch);

            // 2e. Causal Sliding / Full GQA SDPA
            // Official `transformers` `Gemma4TextAttention` sets `self.scaling = 1.0` because
            // Q, K, and V are all RMSNorm-normalized before attention.
            let attn_out = arena.alloc_elems::<bf16>(seq_len * q_dim)?;
            let attn_scale = 1.0_f32;
            self.ops.flash_sdpa_masked(
                &batch,
                q_buf,
                k_buf,
                v_buf,
                attn_out,
                seq_len,
                seq_len,
                n_heads,
                kv_heads,
                head_dim,
                attn_scale,
                true,
                sliding_window,
                first_valid_pos,
            )?;
            self.ops.barrier(&batch);

            // 2f. Output projection + post-attention layernorm + residual add
            let o_out = arena.alloc_elems::<bf16>(seq_len * hidden)?;
            self.ops
                .linear(&batch, &arena, attn_out, &layer.o_proj, o_out, seq_len)?;
            self.ops.barrier(&batch);
            self.ops.rmsnorm(
                &batch,
                o_out,
                Some(layer.post_attention_layernorm.as_slice()),
                o_out,
                seq_len,
                hidden,
                eps,
            )?;
            self.ops.barrier(&batch);
            self.ops.add_scaled(
                &batch,
                hidden_buf.as_slice(),
                o_out,
                hidden_buf.as_slice(),
                seq_len * hidden,
                1.0,
            )?;
            self.ops.barrier(&batch);

            // 2g. Pre-FFN RMSNorm + GeGLU MLP (share FWHT across gate_proj and up_proj!)
            self.ops.rmsnorm(
                &batch,
                hidden_buf.as_slice(),
                Some(layer.pre_feedforward_layernorm.as_slice()),
                norm_buf,
                seq_len,
                hidden,
                eps,
            )?;
            self.ops.barrier(&batch);

            let gate_buf = arena.alloc_elems::<bf16>(seq_len * inter)?;
            let up_buf = arena.alloc_elems::<bf16>(seq_len * inter)?;
            if let Some(g) = layer.gate_proj.convrot_group_size()
                && layer.up_proj.convrot_group_size() == Some(g)
            {
                let x_rot = arena.alloc_elems::<bf16>(seq_len * hidden)?;
                self.ops
                    .fwht_block(&batch, norm_buf, x_rot, seq_len, hidden, g)?;
                self.ops.barrier(&batch);
                self.ops
                    .linear_pre_rotated(&batch, x_rot, &layer.gate_proj, gate_buf, seq_len)?;
                self.ops
                    .linear_pre_rotated(&batch, x_rot, &layer.up_proj, up_buf, seq_len)?;
            } else {
                self.ops.linear(
                    &batch,
                    &arena,
                    norm_buf,
                    &layer.gate_proj,
                    gate_buf,
                    seq_len,
                )?;
                self.ops
                    .linear(&batch, &arena, norm_buf, &layer.up_proj, up_buf, seq_len)?;
            }
            self.ops.barrier(&batch);

            self.ops
                .geglu(&batch, gate_buf, up_buf, gate_buf, seq_len * inter)?;
            self.ops.barrier(&batch);

            let ff_out = arena.alloc_elems::<bf16>(seq_len * hidden)?;
            self.ops
                .linear(&batch, &arena, gate_buf, &layer.down_proj, ff_out, seq_len)?;
            self.ops.barrier(&batch);

            self.ops.rmsnorm(
                &batch,
                ff_out,
                Some(layer.post_feedforward_layernorm.as_slice()),
                ff_out,
                seq_len,
                hidden,
                eps,
            )?;
            self.ops.barrier(&batch);

            self.ops.add_scaled(
                &batch,
                hidden_buf.as_slice(),
                ff_out,
                hidden_buf.as_slice(),
                seq_len * hidden,
                1.0,
            )?;
            self.ops.barrier(&batch);

            // 2h. Gemma 4 per-layer residual scalar
            if (layer.layer_scalar - 1.0).abs() > 1e-6 {
                self.ops.scale(
                    &batch,
                    hidden_buf.as_slice(),
                    hidden_buf.as_slice(),
                    seq_len * hidden,
                    layer.layer_scalar,
                )?;
                self.ops.barrier(&batch);
            }

            // 2i. On the final layer, apply final RMSNorm before recording state `num_layers`.
            if layer_idx + 1 == num_layers {
                self.ops.rmsnorm(
                    &batch,
                    hidden_buf.as_slice(),
                    Some(self.final_norm.as_slice()),
                    hidden_buf.as_slice(),
                    seq_len,
                    hidden,
                    eps,
                )?;
                self.ops.barrier(&batch);
            }

            // 2j. Scatter per-token RMSNormed hidden state into FeatureExtractorV2 buffer.
            self.ops.scatter_layer_rms(
                &batch,
                hidden_buf.as_slice(),
                mask_buf.as_slice(),
                stacked_norm.as_slice(),
                seq_len,
                hidden,
                total_states,
                layer_idx + 1,
                eps,
            )?;
            batch.commit_and_wait()?;
        }

        // 3. FeatureExtractorV2 dual projection (`video_aggregate_embed` &
        //    `audio_aggregate_embed`).
        let video_dim = self.video_aggregate_embed.out_features();
        let audio_dim = self.audio_aggregate_embed.out_features();
        let video_scale = (video_dim as f32 / hidden as f32).sqrt();
        let audio_scale = (audio_dim as f32 / hidden as f32).sqrt();

        let video_out = self.ctx.alloc_buffer(seq_len * video_dim * 2)?;
        let audio_out = self.ctx.alloc_buffer(seq_len * audio_dim * 2)?;
        let scaled_tmp = self.ctx.alloc_buffer(seq_len * hidden * total_states * 2)?;

        {
            arena.reset();
            let batch = self.ctx.begin_unretained_batch()?;
            self.ops.scale(
                &batch,
                stacked_norm.as_slice(),
                scaled_tmp.as_slice(),
                seq_len * hidden * total_states,
                video_scale,
            )?;
            self.ops.barrier(&batch);
            self.ops.linear(
                &batch,
                &arena,
                scaled_tmp.as_slice(),
                &self.video_aggregate_embed,
                video_out.as_slice(),
                seq_len,
            )?;
            self.ops.barrier(&batch);

            self.ops.scale(
                &batch,
                stacked_norm.as_slice(),
                scaled_tmp.as_slice(),
                seq_len * hidden * total_states,
                audio_scale,
            )?;
            self.ops.barrier(&batch);
            self.ops.linear(
                &batch,
                &arena,
                scaled_tmp.as_slice(),
                &self.audio_aggregate_embed,
                audio_out.as_slice(),
                seq_len,
            )?;
            batch.commit_and_wait()?;
        }

        Ok(EncodedPrompt {
            seq_len,
            attention_mask: attention_mask.to_vec(),
            video_features: video_out.read_vec(0, seq_len * video_dim)?,
            video_dim,
            audio_features: audio_out.read_vec(0, seq_len * audio_dim)?,
            audio_dim,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::cast_precision_loss)]
mod tests {
    use std::{collections::BTreeMap, fs};

    use super::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    }

    #[test]
    fn synthetic_two_layer_gemma4_convrot_prefill_runs_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mini_gemma4.safetensors");

        // 2 layers: layer 0 = sliding (head_dim=32, kv=2), layer 1 = full (global_head_dim=64,
        // kv=1, k_eq_v=true)
        let vocab = 64usize;
        let hidden = 64usize;
        let inter = 128usize;
        let n_heads = 2usize;
        let v_dim = 64usize;
        let a_dim = 32usize;
        let total_in = hidden * 3; // embed + 2 layers

        let gemma_cfg = serde_json::json!({
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": 2,
                "num_attention_heads": n_heads,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "global_head_dim": 64,
                "num_global_key_value_heads": 1,
                "attention_k_eq_v": true,
                "sliding_window": 16,
                "rms_norm_eps": 1e-6,
                "bos_token_id": 2,
                "pad_token_id": 0,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                    "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
                }
            }
        });

        struct Writer {
            payload: Vec<u8>,
            header: BTreeMap<String, serde_json::Value>,
        }
        impl Writer {
            fn add(&mut self, name: &str, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>) {
                let start = self.payload.len();
                self.payload.extend_from_slice(&bytes);
                let end = self.payload.len();
                self.header.insert(
                    name.to_owned(),
                    serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
                );
            }
            fn add_convrot(&mut self, prefix: &str, out_f: usize, in_f: usize) {
                let w: Vec<u8> = (0..out_f * in_f)
                    .map(|i| (((i * 13 + 7) % 15) as i8 - 7) as u8)
                    .collect();
                let s: Vec<u8> = vec![0.005_f32; out_f]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                let cq = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}"#
                    .to_vec();
                self.add(&format!("{prefix}.weight"), "I8", vec![out_f, in_f], w);
                self.add(&format!("{prefix}.weight_scale"), "F32", vec![out_f, 1], s);
                self.add(&format!("{prefix}.comfy_quant"), "U8", vec![cq.len()], cq);
            }
        }

        let mut w = Writer {
            payload: Vec::new(),
            header: BTreeMap::new(),
        };
        w.header.insert(
            "__metadata__".to_owned(),
            serde_json::json!({"gemma_config": gemma_cfg.to_string()}),
        );

        let emb: Vec<f32> = (0..vocab * hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
            .collect();
        w.add(
            "model.embed_tokens.weight",
            "BF16",
            vec![vocab, hidden],
            bf16_bytes(&emb),
        );

        for (i, is_full) in [(0usize, false), (1usize, true)] {
            let hd = if is_full { 64 } else { 32 };
            let kv_h = if is_full { 1 } else { 2 };
            let p = format!("model.layers.{i}");
            w.add(
                &format!("{p}.input_layernorm.weight"),
                "BF16",
                vec![hidden],
                bf16_bytes(&vec![1.0; hidden]),
            );
            w.add(
                &format!("{p}.post_attention_layernorm.weight"),
                "BF16",
                vec![hidden],
                bf16_bytes(&vec![1.0; hidden]),
            );
            w.add(
                &format!("{p}.pre_feedforward_layernorm.weight"),
                "BF16",
                vec![hidden],
                bf16_bytes(&vec![1.0; hidden]),
            );
            w.add(
                &format!("{p}.post_feedforward_layernorm.weight"),
                "BF16",
                vec![hidden],
                bf16_bytes(&vec![1.0; hidden]),
            );
            w.add(
                &format!("{p}.self_attn.q_norm.weight"),
                "BF16",
                vec![hd],
                bf16_bytes(&vec![1.0; hd]),
            );
            w.add(
                &format!("{p}.self_attn.k_norm.weight"),
                "BF16",
                vec![hd],
                bf16_bytes(&vec![1.0; hd]),
            );
            w.add(
                &format!("{p}.layer_scalar"),
                "BF16",
                vec![1],
                bf16_bytes(&[0.95]),
            );

            w.add_convrot(&format!("{p}.self_attn.q_proj"), n_heads * hd, hidden);
            w.add_convrot(&format!("{p}.self_attn.k_proj"), kv_h * hd, hidden);
            if !is_full {
                w.add_convrot(&format!("{p}.self_attn.v_proj"), kv_h * hd, hidden);
            }
            w.add_convrot(&format!("{p}.self_attn.o_proj"), hidden, n_heads * hd);
            w.add_convrot(&format!("{p}.mlp.gate_proj"), inter, hidden);
            w.add_convrot(&format!("{p}.mlp.up_proj"), inter, hidden);
            w.add_convrot(&format!("{p}.mlp.down_proj"), hidden, inter);
        }

        w.add(
            "model.norm.weight",
            "BF16",
            vec![hidden],
            bf16_bytes(&vec![1.0; hidden]),
        );
        w.add(
            "text_embedding_projection.video_aggregate_embed.weight",
            "BF16",
            vec![v_dim, total_in],
            bf16_bytes(&vec![0.01; v_dim * total_in]),
        );
        w.add(
            "text_embedding_projection.video_aggregate_embed.bias",
            "BF16",
            vec![v_dim],
            bf16_bytes(&vec![0.0; v_dim]),
        );
        w.add(
            "text_embedding_projection.audio_aggregate_embed.weight",
            "BF16",
            vec![a_dim, total_in],
            bf16_bytes(&vec![0.01; a_dim * total_in]),
        );
        w.add(
            "text_embedding_projection.audio_aggregate_embed.bias",
            "BF16",
            vec![a_dim],
            bf16_bytes(&vec![0.0; a_dim]),
        );

        let hdr_json = serde_json::to_vec(&w.header).unwrap();
        let mut out = Vec::with_capacity(8 + hdr_json.len() + w.payload.len());
        out.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_json);
        out.extend_from_slice(&w.payload);
        #[allow(clippy::disallowed_methods)]
        fs::write(&path, out).unwrap();

        let ctx = Arc::new(MetalContext::new().unwrap());
        let ops = Arc::new(MetalOps::new(ctx.clone()).unwrap());
        let enc = GemmaTextEncoder::load(ctx, ops, &path).unwrap();

        let tokens = [0u32, 0, 2, 10, 20, 30, 40, 50];
        let mask = [0u32, 0, 1, 1, 1, 1, 1, 1];
        let res = enc.encode_tokens(&tokens, &mask).unwrap();
        assert_eq!(res.seq_len, 8);
        assert_eq!(res.video_features.len(), 8 * v_dim);
        assert_eq!(res.audio_features.len(), 8 * a_dim);
        assert!(res.video_features.iter().all(|v| v.to_f32().is_finite()));
        assert!(res.audio_features.iter().all(|v| v.to_f32().is_finite()));
        // Padded rows (indices 0, 1) have zero input -> zero output with zero bias.
        assert!(
            res.video_features[..2 * v_dim]
                .iter()
                .all(|v| v.to_f32() == 0.0)
        );
        // Valid rows must have non-zero activations.
        assert!(
            res.video_features[2 * v_dim..]
                .iter()
                .any(|v| v.to_f32().abs() > 1e-4)
        );
    }
}
