//! Backend-generic **Causal Qwen3** autoregressive engine (`CausalQwen3<B>`) with optional LoRA,
//! O(1) linear KV prefix caching, chunked prefill, 2-stage GPU `argmax` (ideal for `k=8` PLD
//! speculative verification), and idle [`CausalQwen3::trim_memory`].

use std::{path::Path, sync::Arc};

use half::f16;
use tensa_core::{
    ArenaSlot, Backend, BackendError, CommandList, DeviceBuffer, Placement, ScratchArena,
};
use tensa_ops::{
    InferArgmaxParams, InferCausalAttnParams, InferEmbedParams, InferNormParams, InferQkRopeParams,
    InferSwiGluParams, SharedInferOps,
};

use crate::{
    dispatch::{
        ARGMAX_BLOCKS, compute_scratch_bytes, encode_lora_pair, encode_quant_matmul, read_host_vec,
    },
    error::Result,
    lora::{LoraAdapter, load_lora_adapter},
    weights::{LoadedQwen3Weights, Qwen3Config, load_qwen3_weights},
};

/// Chunk size for long causal prefills so the device `ScratchArena` stays compact.
const PREFILL_CHUNK: usize = 64;
/// Default maximum LoRA rank pre-budgeted in scratch space.
const DEFAULT_MAX_LORA_RANK: usize = 64;

/// Backend-generic **Causal Qwen3** engine with optional hot-mounted LoRA, linear KV prefix
/// caching, chunked prefill, batch GPU `argmax`, and idle [`Self::trim_memory`].
#[derive(Debug)]
pub struct CausalQwen3<B: Backend> {
    ctx: Arc<B>,
    ops: SharedInferOps<B>,
    weights: LoadedQwen3Weights<B>,
    max_kv_slots: usize,
    kv_layer_bytes: usize,
    max_lora_rank: usize,
    scratch_bytes: usize,
    arena: Option<ScratchArena<B>>,
    kv_pool: Option<B::Buffer>,
    lora: Option<(LoraAdapter<B>, f32)>,
    token_ids_buf: B::Buffer,
    rope_offsets_buf: B::Buffer,
    write_slots_buf: B::Buffer,
    last_logits_buf: B::Buffer,
    chunk_hidden_buf: B::Buffer,
    argmax_out_buf: B::Buffer,
    cached_prefix: Vec<u32>,
    cached_prefix_last_logits: Vec<f32>,
}

impl<B: Backend> CausalQwen3<B> {
    /// Loads a quantized causal Qwen3 model directory (`config.json` + single or sharded
    /// `.safetensors`) onto an existing backend `ctx` and pre-compiled `ops`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if weight loading or GPU staging allocation fails.
    pub fn load_with_backend(
        ctx: Arc<B>,
        ops: SharedInferOps<B>,
        model_dir: &Path,
        max_kv_slots: usize,
    ) -> Result<Self> {
        let weights = load_qwen3_weights(ctx.as_ref(), model_dir, None)?;
        let cfg = &weights.config;
        let head_dim = cfg.effective_head_dim();
        let max_slots = max_kv_slots.max(64);

        let kv_layer_bytes = max_slots * cfg.num_key_value_heads * head_dim * 2;
        let max_lora_rank = DEFAULT_MAX_LORA_RANK;
        let scratch_bytes = compute_scratch_bytes(cfg, PREFILL_CHUNK, 16, max_lora_rank);

        let token_ids_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, Placement::Host)?;
        let rope_offsets_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, Placement::Host)?;
        let write_slots_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, Placement::Host)?;
        let last_logits_buf = ctx.alloc_buffer(cfg.vocab_size * 2, Placement::Host)?;
        let chunk_hidden_buf =
            ctx.alloc_buffer(PREFILL_CHUNK * cfg.hidden_size * 2, Placement::Host)?;
        let argmax_out_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, Placement::Host)?;

        Ok(Self {
            ctx,
            ops,
            weights,
            max_kv_slots: max_slots,
            kv_layer_bytes,
            max_lora_rank,
            scratch_bytes,
            arena: None,
            kv_pool: None,
            lora: None,
            token_ids_buf,
            rope_offsets_buf,
            write_slots_buf,
            last_logits_buf,
            chunk_hidden_buf,
            argmax_out_buf,
            cached_prefix: Vec::new(),
            cached_prefix_last_logits: Vec::new(),
        })
    }

    /// Mounts a single active `LoRA` adapter with explicit scaling factor `scale` (e.g.
    /// `alpha / rank`). Invalidates any cached KV prefix.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if loading the adapter fails or layer depth mismatches.
    pub fn mount_lora(&mut self, id: &str, path: &Path, scale: f32) -> Result<()> {
        let adapter = load_lora_adapter(
            self.ctx.as_ref(),
            id,
            path,
            self.weights.config.num_hidden_layers,
        )?;
        adapter.validate_against_config(&self.weights.config)?;
        let adapter_rank = adapter.max_rank();
        if adapter_rank > self.max_lora_rank {
            self.max_lora_rank = adapter_rank;
            self.scratch_bytes =
                compute_scratch_bytes(&self.weights.config, PREFILL_CHUNK, 16, self.max_lora_rank);
            self.arena = None;
        }
        self.lora = Some((adapter, scale));
        self.cached_prefix.clear();
        self.cached_prefix_last_logits.clear();
        Ok(())
    }

    /// Detaches any mounted `LoRA` adapter and invalidates the cached KV prefix.
    pub fn unmount_lora(&mut self) {
        self.ctx.with_autoreleasepool(|| {
            self.lora = None;
        });
        self.cached_prefix.clear();
        self.cached_prefix_last_logits.clear();
    }

    /// Returns parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        &self.weights.config
    }

    /// Returns the active GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Returns total packed weight arena size in bytes.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.weights.weight_bytes
    }

    /// Maximum supported KV sequence length.
    #[must_use]
    pub const fn max_kv_slots(&self) -> usize {
        self.max_kv_slots
    }

    /// Releases device-private KV pool and scratchpad arena while idle and clears prefix state.
    pub fn trim_memory(&mut self) {
        self.ctx.with_autoreleasepool(|| {
            self.arena = None;
            self.kv_pool = None;
        });
        self.cached_prefix.clear();
        self.cached_prefix_last_logits.clear();
    }

    fn ensure_working_memory(&mut self) -> Result<()> {
        if self.arena.is_none() {
            self.arena = Some(ScratchArena::new(
                self.ctx.as_ref(),
                self.scratch_bytes,
                Placement::Device,
            )?);
        }
        if self.kv_pool.is_none() {
            let total = self.weights.config.num_hidden_layers * 2 * self.kv_layer_bytes;
            self.kv_pool = Some(self.ctx.alloc_buffer(total, Placement::Device)?);
        }
        Ok(())
    }

    /// Computes longest reusable KV prefix length against `prompt_ids` (O(1) zero-copy).
    ///
    /// Always leaves at least 1 token uncached (`lcp < prompt_ids.len()`) so the caller obtains
    /// fresh last-position logits when forwarding `&prompt_ids[lcp..]`.
    #[must_use]
    pub fn checkout_prefix_lcp(&self, prompt_ids: &[u32], min_reusable: usize) -> usize {
        if self.kv_pool.is_none() || prompt_ids.len() <= 1 {
            return 0;
        }
        let common = self
            .cached_prefix
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_ids.len().saturating_sub(1));
        if common >= min_reusable { common } else { 0 }
    }

    /// Records `prompt_ids[..keep_len]` as the active linear KV prefix (O(1) zero-copy).
    pub fn save_prefix(&mut self, prompt_ids: &[u32], max_keep: usize) {
        let keep = prompt_ids
            .len()
            .min(max_keep)
            .min(self.max_kv_slots.saturating_sub(1));
        self.cached_prefix.clear();
        self.cached_prefix.extend_from_slice(&prompt_ids[..keep]);
        self.cached_prefix_last_logits.clear();
    }

    /// Ensures `prefix_ids` is cached in slots `0..prefix_ids.len()` and returns exact last-token
    /// FP32 logits.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if `prefix_ids` is empty, overflows `max_kv_slots`, or GPU
    /// execution fails.
    pub fn ensure_prefix_with_logits(&mut self, prefix_ids: &[u32]) -> Result<&[f32]> {
        if prefix_ids.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: "CausalQwen3::ensure_prefix_with_logits",
                reason: "empty prefix".to_owned(),
            }
            .into());
        }
        if self.kv_pool.is_some()
            && self.cached_prefix == prefix_ids
            && self.cached_prefix_last_logits.len() == self.weights.config.vocab_size
        {
            return Ok(&self.cached_prefix_last_logits);
        }
        let lcp = self.checkout_prefix_lcp(prefix_ids, 1);
        let logits = self.forward_last_logits(&prefix_ids[lcp..], lcp)?;
        self.cached_prefix.clear();
        self.cached_prefix.extend_from_slice(prefix_ids);
        self.cached_prefix_last_logits = logits;
        Ok(&self.cached_prefix_last_logits)
    }

    fn prepare_token_span(
        &mut self,
        kernel: &'static str,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: "empty token slice".to_owned(),
            }
            .into());
        }
        let end_pos =
            start_pos
                .checked_add(tokens.len())
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel,
                    reason: format!("start_pos ({start_pos}) + {} overflowed", tokens.len()),
                })?;
        if end_pos > self.max_kv_slots {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "sequence end {end_pos} > max_kv_slots {}",
                    self.max_kv_slots
                ),
            }
            .into());
        }
        if start_pos < self.cached_prefix.len() {
            self.cached_prefix.truncate(start_pos);
            self.cached_prefix_last_logits.clear();
        }
        Ok(())
    }

    fn run_causal_prefill_to_last(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        final_output: ChunkOutput,
    ) -> Result<()> {
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            let mode = if offset + chunk_len == tokens.len() {
                final_output
            } else {
                ChunkOutput::KvOnly
            };
            self.run_causal_chunk(
                &tokens[offset..offset + chunk_len],
                start_pos + offset,
                mode,
            )?;
            offset += chunk_len;
        }
        Ok(())
    }

    /// Runs chunked causal forward over `tokens` starting at linear KV position `start_pos`,
    /// writing K/V into slots `start_pos..start_pos + tokens.len()`, and returns FP32 logits
    /// (`[vocab_size]`) for the final token only.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] if `tokens` is empty, overflows `max_kv_slots`, or GPU fails.
    pub fn forward_last_logits(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        self.prepare_token_span("CausalQwen3::forward_last_logits", tokens, start_pos)?;
        self.run_causal_prefill_to_last(tokens, start_pos, ChunkOutput::LastLogits)?;
        let out_f16 =
            read_host_vec::<B, f16>(&self.last_logits_buf, self.weights.config.vocab_size)?;
        Ok(out_f16.into_iter().map(f16::to_f32).collect())
    }

    /// Runs chunked causal forward over `tokens` starting at `start_pos` and returns the
    /// post-`final_norm` FP32 hidden state (`[hidden_size]`) for the final token only.
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] if `tokens` is empty, overflows `max_kv_slots`, or GPU fails.
    pub fn forward_last_hidden_f32(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        self.prepare_token_span("CausalQwen3::forward_last_hidden_f32", tokens, start_pos)?;
        self.run_causal_prefill_to_last(tokens, start_pos, ChunkOutput::LastHidden)?;
        let out_f16 =
            read_host_vec::<B, f16>(&self.chunk_hidden_buf, self.weights.config.hidden_size)?;
        Ok(out_f16.into_iter().map(f16::to_f32).collect())
    }

    /// Runs chunked causal forward over `tokens` starting at `start_pos` and returns row-major
    /// post-`final_norm` FP32 hidden states (`[tokens.len(), hidden_size]`).
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] if `tokens` is empty, overflows `max_kv_slots`, or GPU fails.
    pub fn forward_hidden_f32(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        self.prepare_token_span("CausalQwen3::forward_hidden_f32", tokens, start_pos)?;
        let h = self.weights.config.hidden_size;
        let total = tokens
            .len()
            .checked_mul(h)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CausalQwen3::forward_hidden_f32",
                reason: "tokens.len() * hidden_size overflowed usize".to_owned(),
            })?;
        let mut out = Vec::with_capacity(total);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            self.run_causal_chunk(
                &tokens[offset..offset + chunk_len],
                start_pos + offset,
                ChunkOutput::AllHidden,
            )?;
            let chunk = read_host_vec::<B, f16>(&self.chunk_hidden_buf, chunk_len * h)?;
            out.extend(chunk.into_iter().map(f16::to_f32));
            offset += chunk_len;
        }
        Ok(out)
    }

    /// Runs causal forward over `tokens` starting at `start_pos` and returns the GPU-computed
    /// greedy `argmax` next token ID for every position in `tokens` (`tokens.len() * 4` bytes
    /// GPU->CPU transfer; ideal for `k=8` PLD speculative verification).
    ///
    /// # Errors
    /// Returns [`crate::Qwen3Error`] if sequence overflows `max_kv_slots` or GPU execution fails.
    pub fn forward_argmax_seq(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.prepare_token_span("CausalQwen3::forward_argmax_seq", tokens, start_pos)?;

        let mut results = Vec::with_capacity(tokens.len());
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(16);
            self.run_causal_chunk(
                &tokens[offset..offset + chunk_len],
                start_pos + offset,
                ChunkOutput::ArgmaxAll,
            )?;
            let ids = read_host_vec::<B, u32>(&self.argmax_out_buf, chunk_len)?;
            results.extend_from_slice(&ids);
            offset += chunk_len;
        }
        Ok(results)
    }

    /// Scores one candidate token sequence `suffix_ids` appended immediately after the cached
    /// prefix (`prefix_len`), computing exact total log-probability plus optional right-boundary
    /// `closure_weight * log_sum_exp(closure_token_ids)`.
    ///
    /// Call [`Self::ensure_prefix_with_logits`] first so cached prefix logits are populated.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if prefix logits are uninitialized, sequence overflows
    /// `max_kv_slots`, or GPU execution fails.
    pub fn score_candidate_after_prefix(
        &mut self,
        prefix_len: usize,
        suffix_ids: &[u32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<f32> {
        if suffix_ids.is_empty() {
            return Ok(0.0);
        }
        if self.cached_prefix_last_logits.len() != self.weights.config.vocab_size {
            return Err(BackendError::InvalidArgs {
                kernel: "CausalQwen3::score_candidate_after_prefix",
                reason: "prefix logits not initialized; call ensure_prefix_with_logits first"
                    .to_owned(),
            }
            .into());
        }
        if prefix_len + suffix_ids.len() > self.max_kv_slots {
            return Err(BackendError::InvalidArgs {
                kernel: "CausalQwen3::score_candidate_after_prefix",
                reason: format!(
                    "sequence end {} exceeds max_kv_slots {}",
                    prefix_len + suffix_ids.len(),
                    self.max_kv_slots
                ),
            }
            .into());
        }

        let mut total_lp = log_prob_of_token(&self.cached_prefix_last_logits, suffix_ids[0]);
        if suffix_ids.len() == 1 && closure_weight <= 0.0 {
            return Ok(total_lp);
        }

        let eval_len = if closure_weight > 0.0 && !closure_token_ids.is_empty() {
            suffix_ids.len()
        } else {
            suffix_ids.len().saturating_sub(1)
        };
        for pos in 0..eval_len {
            let logits = self.forward_last_logits(&suffix_ids[pos..=pos], prefix_len + pos)?;
            if pos + 1 < suffix_ids.len() {
                total_lp += log_prob_of_token(&logits, suffix_ids[pos + 1]);
            } else if closure_weight > 0.0 && !closure_token_ids.is_empty() {
                total_lp += closure_weight * log_prob_of_set(&logits, closure_token_ids);
            }
        }
        Ok(total_lp)
    }

    fn run_causal_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        output_mode: ChunkOutput,
    ) -> Result<()> {
        let m = tokens.len();
        self.ensure_working_memory()?;

        self.token_ids_buf.write_slice(tokens)?;
        let offsets: Vec<u32> = (0..m)
            .map(|i| u32::try_from(start_pos + i).unwrap_or(0))
            .collect();
        self.rope_offsets_buf.write_slice(&offsets)?;
        self.write_slots_buf.write_slice(&offsets)?;

        let slots = self.alloc_causal_scratch_slots(m, output_mode)?;
        let arena = self.arena.as_ref().ok_or_else(|| {
            BackendError::Execution("causal scratch arena not initialized".to_owned())
        })?;
        let views = CausalScratchViews {
            hidden: arena.view(slots.hidden)?,
            normed: arena.view(slots.normed)?,
            qkv: arena.view(slots.qkv)?,
            q_rot: arena.view(slots.q_rot)?,
            attn: arena.view(slots.attn)?,
            mlp: arena.view(slots.mlp)?,
            gate_up_raw: slots.gate_up_raw.map(|s| arena.view(s)).transpose()?,
            lora_low: slots.lora_low.map(|s| arena.view(s)).transpose()?,
            all_logits: slots.all_logits.map(|s| arena.view(s)).transpose()?,
            partial_vals: slots.partial_vals.map(|s| arena.view(s)).transpose()?,
            partial_idxs: slots.partial_idxs.map(|s| arena.view(s)).transpose()?,
        };

        let cfg = &self.weights.config;
        let wa = &self.weights.weight_arena;
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let h_u32 = u32::try_from(cfg.hidden_size).unwrap_or(2048);
        let vocab_u32 = u32::try_from(cfg.vocab_size).unwrap_or(151_936);

        let mut batch = self.ctx.begin_batch()?;

        self.ops.embed_lookup_quant(
            &mut batch,
            self.token_ids_buf.view(),
            self.weights.embed_tokens.w_q.view::<B>(wa)?,
            self.weights.embed_tokens.scales.view::<B>(wa)?,
            self.weights.embed_tokens.biases.view::<B>(wa)?,
            views.hidden,
            self.weights.embed_tokens.bits,
            InferEmbedParams {
                m: m_u32,
                hidden: h_u32,
                g: self.weights.embed_tokens.group_size,
                vocab_size: vocab_u32,
            },
        )?;

        for l_idx in 0..self.weights.layers.len() {
            self.encode_causal_layer(&mut batch, l_idx, m, start_pos, &views)?;
        }

        self.encode_causal_output(&mut batch, m, output_mode, slots.hidden, &views)?;

        batch.commit_and_wait()?;
        Ok(())
    }

    fn alloc_causal_scratch_slots(
        &mut self,
        m: usize,
        output_mode: ChunkOutput,
    ) -> Result<CausalScratchSlots> {
        let cfg = &self.weights.config;
        let head_dim = cfg.effective_head_dim();
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;
        let active_lora_rank = self.lora.as_ref().map_or(0, |(a, _)| a.max_rank());
        let need_gate_up_raw = m > 8
            || self
                .lora
                .as_ref()
                .is_some_and(|(a, _)| a.has_any_gate_or_up())
            || self
                .weights
                .layers
                .iter()
                .any(|l| !matches!(l.gate_up_proj.bits, 3 | 4));

        let arena = self.arena.as_mut().ok_or_else(|| {
            BackendError::Execution("causal scratch arena not initialized".to_owned())
        })?;
        arena.reset();
        let (all_logits, partial_vals, partial_idxs) = if output_mode == ChunkOutput::ArgmaxAll {
            (
                Some(arena.reserve(m * cfg.vocab_size * 2)?),
                Some(arena.reserve(m * ARGMAX_BLOCKS * 4)?),
                Some(arena.reserve(m * ARGMAX_BLOCKS * 4)?),
            )
        } else {
            (None, None, None)
        };
        Ok(CausalScratchSlots {
            hidden: arena.reserve(m * cfg.hidden_size * 2)?,
            normed: arena.reserve(m * cfg.hidden_size * 2)?,
            qkv: arena.reserve(m * qkv_stride * 2)?,
            q_rot: arena.reserve(m * q_dim * 2)?,
            attn: arena.reserve(m * q_dim * 2)?,
            mlp: arena.reserve(m * cfg.intermediate_size * 2)?,
            gate_up_raw: if need_gate_up_raw {
                Some(arena.reserve(m * cfg.intermediate_size * 4)?)
            } else {
                None
            },
            lora_low: if active_lora_rank > 0 {
                Some(arena.reserve(m * active_lora_rank * 4)?)
            } else {
                None
            },
            all_logits,
            partial_vals,
            partial_idxs,
        })
    }

    fn encode_causal_layer(
        &self,
        batch: &mut B::Batch,
        l_idx: usize,
        m: usize,
        start_pos: usize,
        v: &CausalScratchViews<'_, B>,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let layer = &self.weights.layers[l_idx];
        let wa = &self.weights.weight_arena;
        let kv_pool = self
            .kv_pool
            .as_ref()
            .ok_or_else(|| BackendError::Execution("causal kv pool not initialized".to_owned()))?;
        let lp = CausalLayerParams::new(cfg, m, start_pos, layer.has_qk_norm);

        let k_view = kv_pool.slice(l_idx * 2 * self.kv_layer_bytes, self.kv_layer_bytes)?;
        let v_view = kv_pool.slice((l_idx * 2 + 1) * self.kv_layer_bytes, self.kv_layer_bytes)?;

        self.ops.rms_norm(
            batch,
            v.hidden,
            layer.input_norm.view::<B>(wa)?,
            v.normed,
            lp.norm_p,
        )?;
        encode_quant_matmul(
            &self.ops,
            batch,
            v.normed,
            wa,
            &layer.qkv_proj,
            v.qkv,
            m,
            false,
            false,
        )?;
        self.encode_causal_qkv_lora(batch, l_idx, m, lp, v)?;

        self.ops.qk_norm_rope_scatter_kv(
            batch,
            v.qkv,
            layer.q_norm.view::<B>(wa)?,
            layer.k_norm.view::<B>(wa)?,
            self.rope_offsets_buf.view(),
            self.write_slots_buf.view(),
            v.q_rot,
            k_view,
            v_view,
            lp.qk_p,
        )?;
        self.ops
            .causal_gqa_attn(batch, v.q_rot, k_view, v_view, v.attn, lp.attn_p)?;
        encode_quant_matmul(
            &self.ops,
            batch,
            v.attn,
            wa,
            &layer.o_proj,
            v.hidden,
            m,
            true,
            false,
        )?;
        if let (Some((adapter, scale)), Some(low_buf)) = (&self.lora, v.lora_low)
            && let Some(pair) = adapter.layers[l_idx].o
        {
            encode_lora_pair(
                &self.ops,
                batch,
                v.attn,
                &adapter.arena,
                pair,
                low_buf,
                v.hidden,
                m,
                *scale,
                lp.h_u32,
                0,
                1,
            )?;
        }

        self.encode_causal_mlp(batch, l_idx, m, lp.norm_p, v)
    }

    fn encode_causal_qkv_lora(
        &self,
        batch: &mut B::Batch,
        l_idx: usize,
        m: usize,
        lp: CausalLayerParams,
        v: &CausalScratchViews<'_, B>,
    ) -> Result<()> {
        if let (Some((adapter, scale)), Some(low_buf)) = (&self.lora, v.lora_low) {
            let ll = &adapter.layers[l_idx];
            for (pair_opt, col_offset) in [
                (ll.q, 0),
                (ll.k, lp.q_dim_u32),
                (ll.v, lp.q_dim_u32 + lp.kv_dim_u32),
            ] {
                if let Some(pair) = pair_opt {
                    encode_lora_pair(
                        &self.ops,
                        batch,
                        v.normed,
                        &adapter.arena,
                        pair,
                        low_buf,
                        v.qkv,
                        m,
                        *scale,
                        lp.qkv_stride_u32,
                        col_offset,
                        1,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn encode_causal_mlp(
        &self,
        batch: &mut B::Batch,
        l_idx: usize,
        m: usize,
        norm_p: InferNormParams,
        v: &CausalScratchViews<'_, B>,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let layer = &self.weights.layers[l_idx];
        let wa = &self.weights.weight_arena;
        let h_u32 = u32::try_from(cfg.hidden_size).unwrap_or(2048);

        self.ops.rms_norm(
            batch,
            v.hidden,
            layer.post_attn_norm.view::<B>(wa)?,
            v.normed,
            norm_p,
        )?;

        let has_gu_lora = self
            .lora
            .as_ref()
            .is_some_and(|(a, _)| a.layers[l_idx].has_gate_or_up());
        let must_unfuse = !matches!(layer.gate_up_proj.bits, 3 | 4);
        let use_tiled_gu =
            m > 8 && layer.gate_up_proj.bits == 4 && layer.gate_up_proj.in_dim.is_multiple_of(64);
        if (has_gu_lora || use_tiled_gu || must_unfuse)
            && let Some(raw_gu) = v.gate_up_raw
        {
            self.encode_causal_gate_up_unfused(batch, l_idx, m, has_gu_lora, raw_gu, v)?;
        } else {
            encode_quant_matmul(
                &self.ops,
                batch,
                v.normed,
                wa,
                &layer.gate_up_proj,
                v.mlp,
                m,
                false,
                true,
            )?;
        }

        encode_quant_matmul(
            &self.ops,
            batch,
            v.mlp,
            wa,
            &layer.down_proj,
            v.hidden,
            m,
            true,
            false,
        )?;
        if let (Some((adapter, scale)), Some(low_buf)) = (&self.lora, v.lora_low)
            && let Some(pair) = adapter.layers[l_idx].down
        {
            encode_lora_pair(
                &self.ops,
                batch,
                v.mlp,
                &adapter.arena,
                pair,
                low_buf,
                v.hidden,
                m,
                *scale,
                h_u32,
                0,
                1,
            )?;
        }
        Ok(())
    }

    fn encode_causal_gate_up_unfused(
        &self,
        batch: &mut B::Batch,
        l_idx: usize,
        m: usize,
        has_gu_lora: bool,
        raw_gu: B::View<'_>,
        v: &CausalScratchViews<'_, B>,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let layer = &self.weights.layers[l_idx];
        let wa = &self.weights.weight_arena;
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let inter_u32 = u32::try_from(cfg.intermediate_size).unwrap_or(6144);

        encode_quant_matmul(
            &self.ops,
            batch,
            v.normed,
            wa,
            &layer.gate_up_proj,
            raw_gu,
            m,
            false,
            false,
        )?;
        if has_gu_lora && let (Some((adapter, scale)), Some(low_buf)) = (&self.lora, v.lora_low) {
            let ll = &adapter.layers[l_idx];
            for (pair_opt, col_offset) in [(ll.gate, 0), (ll.up, 1)] {
                if let Some(pair) = pair_opt {
                    encode_lora_pair(
                        &self.ops,
                        batch,
                        v.normed,
                        &adapter.arena,
                        pair,
                        low_buf,
                        raw_gu,
                        m,
                        *scale,
                        inter_u32 * 2,
                        col_offset,
                        2,
                    )?;
                }
            }
        }
        self.ops.swiglu_interleaved(
            batch,
            raw_gu,
            v.mlp,
            InferSwiGluParams {
                m: m_u32,
                inter: inter_u32,
            },
        )?;
        Ok(())
    }

    fn encode_causal_output<'a>(
        &'a self,
        batch: &mut B::Batch,
        m: usize,
        output_mode: ChunkOutput,
        hidden_slot: ArenaSlot,
        v: &CausalScratchViews<'a, B>,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let wa = &self.weights.weight_arena;
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let h_u32 = u32::try_from(cfg.hidden_size).unwrap_or(2048);
        let vocab_u32 = u32::try_from(cfg.vocab_size).unwrap_or(151_936);
        let norm_p = InferNormParams {
            m: m_u32,
            d: h_u32,
            eps: cfg.rms_norm_eps,
        };
        match output_mode {
            ChunkOutput::KvOnly => Ok(()),
            ChunkOutput::LastLogits | ChunkOutput::LastHidden => {
                let arena = self.arena.as_ref().ok_or_else(|| {
                    BackendError::Execution("causal scratch arena not initialized".to_owned())
                })?;
                let row_bytes = cfg.hidden_size * 2;
                let last_h = arena.view(ArenaSlot {
                    offset: hidden_slot.offset + (m - 1) * row_bytes,
                    len_bytes: row_bytes,
                })?;
                let norm_out = if output_mode == ChunkOutput::LastHidden {
                    self.chunk_hidden_buf.slice(0, row_bytes)?
                } else {
                    v.normed
                };
                self.ops.rms_norm(
                    batch,
                    last_h,
                    self.weights.final_norm.view::<B>(wa)?,
                    norm_out,
                    InferNormParams {
                        m: 1,
                        d: h_u32,
                        eps: cfg.rms_norm_eps,
                    },
                )?;
                if output_mode == ChunkOutput::LastLogits {
                    encode_quant_matmul(
                        &self.ops,
                        batch,
                        v.normed,
                        wa,
                        self.weights.lm_head_weights(),
                        self.last_logits_buf.view(),
                        1,
                        false,
                        false,
                    )?;
                }
                Ok(())
            }
            ChunkOutput::AllHidden => {
                self.ops.rms_norm(
                    batch,
                    v.hidden,
                    self.weights.final_norm.view::<B>(wa)?,
                    self.chunk_hidden_buf.slice(0, m * cfg.hidden_size * 2)?,
                    norm_p,
                )?;
                Ok(())
            }
            ChunkOutput::ArgmaxAll => {
                let (Some(logits_v), Some(pvals_v), Some(pidxs_v)) =
                    (v.all_logits, v.partial_vals, v.partial_idxs)
                else {
                    return Err(BackendError::Execution("argmax scratch missing".to_owned()).into());
                };
                self.ops.rms_norm(
                    batch,
                    v.hidden,
                    self.weights.final_norm.view::<B>(wa)?,
                    v.normed,
                    norm_p,
                )?;
                encode_quant_matmul(
                    &self.ops,
                    batch,
                    v.normed,
                    wa,
                    self.weights.lm_head_weights(),
                    logits_v,
                    m,
                    false,
                    false,
                )?;
                self.ops.argmax_two_stage(
                    batch,
                    logits_v,
                    pvals_v,
                    pidxs_v,
                    self.argmax_out_buf.view(),
                    InferArgmaxParams {
                        m: m_u32,
                        n: vocab_u32,
                        num_blocks: u32::try_from(ARGMAX_BLOCKS).unwrap_or(256),
                    },
                )?;
                Ok(())
            }
        }
    }
}

#[derive(Clone, Copy)]
struct CausalLayerParams {
    h_u32: u32,
    q_dim_u32: u32,
    kv_dim_u32: u32,
    qkv_stride_u32: u32,
    norm_p: InferNormParams,
    qk_p: InferQkRopeParams,
    attn_p: InferCausalAttnParams,
}

impl CausalLayerParams {
    #[allow(clippy::cast_precision_loss)]
    fn new(cfg: &Qwen3Config, m: usize, start_pos: usize, has_qk_norm: bool) -> Self {
        let head_dim = cfg.effective_head_dim();
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let h_u32 = u32::try_from(cfg.hidden_size).unwrap_or(2048);
        let n_heads_u32 = u32::try_from(cfg.num_attention_heads).unwrap_or(16);
        let n_kv_u32 = u32::try_from(cfg.num_key_value_heads).unwrap_or(8);
        let head_dim_u32 = u32::try_from(head_dim).unwrap_or(128);
        Self {
            h_u32,
            q_dim_u32: u32::try_from(q_dim).unwrap_or(2048),
            kv_dim_u32: u32::try_from(kv_dim).unwrap_or(1024),
            qkv_stride_u32: u32::try_from(qkv_stride).unwrap_or(4096),
            norm_p: InferNormParams {
                m: m_u32,
                d: h_u32,
                eps: cfg.rms_norm_eps,
            },
            qk_p: InferQkRopeParams {
                m: m_u32,
                n_heads: n_heads_u32,
                n_kv: n_kv_u32,
                head_dim: head_dim_u32,
                eps: cfg.rms_norm_eps,
                rope_theta: cfg.rope_theta,
                has_qk_norm: u32::from(has_qk_norm),
            },
            attn_p: InferCausalAttnParams {
                m: m_u32,
                start_pos: u32::try_from(start_pos).unwrap_or(0),
                n_heads: n_heads_u32,
                n_kv: n_kv_u32,
                head_dim: head_dim_u32,
                scale: 1.0_f32 / (head_dim as f32).sqrt(),
            },
        }
    }
}

struct CausalScratchSlots {
    hidden: ArenaSlot,
    normed: ArenaSlot,
    qkv: ArenaSlot,
    q_rot: ArenaSlot,
    attn: ArenaSlot,
    mlp: ArenaSlot,
    gate_up_raw: Option<ArenaSlot>,
    lora_low: Option<ArenaSlot>,
    all_logits: Option<ArenaSlot>,
    partial_vals: Option<ArenaSlot>,
    partial_idxs: Option<ArenaSlot>,
}

struct CausalScratchViews<'a, B: Backend> {
    hidden: B::View<'a>,
    normed: B::View<'a>,
    qkv: B::View<'a>,
    q_rot: B::View<'a>,
    attn: B::View<'a>,
    mlp: B::View<'a>,
    gate_up_raw: Option<B::View<'a>>,
    lora_low: Option<B::View<'a>>,
    all_logits: Option<B::View<'a>>,
    partial_vals: Option<B::View<'a>>,
    partial_idxs: Option<B::View<'a>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkOutput {
    KvOnly,
    LastLogits,
    LastHidden,
    AllHidden,
    ArgmaxAll,
}

fn log_sum_exp(logits: &[f32]) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return 0.0;
    }
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max_v).exp()).sum();
    #[allow(clippy::cast_possible_truncation)]
    let lse = max_v + (sum.ln() as f32);
    lse
}

fn log_prob_of_token(logits: &[f32], token_id: u32) -> f32 {
    let idx = token_id as usize;
    let Some(&v) = logits.get(idx) else {
        return -30.0;
    };
    v - log_sum_exp(logits)
}

fn log_prob_of_set(logits: &[f32], token_ids: &[u32]) -> f32 {
    let lse_all = log_sum_exp(logits);
    let mut sub_max = f32::NEG_INFINITY;
    for &id in token_ids {
        if let Some(&v) = logits.get(id as usize)
            && v > sub_max
        {
            sub_max = v;
        }
    }
    if !sub_max.is_finite() {
        return -30.0;
    }
    let sum: f64 = token_ids
        .iter()
        .filter_map(|&id| logits.get(id as usize))
        .map(|&v| f64::from(v - sub_max).exp())
        .sum();
    #[allow(clippy::cast_possible_truncation)]
    let sub_lse = sub_max + (sum.ln() as f32);
    sub_lse - lse_all
}
