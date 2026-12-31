//! 24-layer Hybrid KDA(18L) + MLA(6L) + 128E MoE Thinker inference engine with single-CommandList
//! zero-sync AR decode and BiKDA block-diffusion Self-Speculative decoding (`clade:RFC-175`,
//! `clade:DES-598`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    KdaConvParams, KdaRecurrentParams, LM_HEAD_ARGMAX_MAX_TGS, MlaRopeLayout, MoeFusedRouterParams,
    SwiGluMoeParams,
};

use crate::{
    config::{DecodeMode, ThinkerTextConfig},
    error::{Llada3Error, Result},
    ops::Llada3Ops,
    weights::{
        KdaLayerWeights, MlaLayerWeights, SwiGluExpertBank, SwiGluMlpWeights, ThinkerAttnWeights,
        ThinkerFfnWeights, ThinkerWeights,
    },
};

/// Per-layer state inside [`ThinkerCache`].
#[derive(Debug)]
enum LayerCache<B: Backend> {
    Kda {
        /// Committed FP32 recurrent state `[H, D, D]`.
        state_f32: B::Buffer,
        /// Committed BF16 short-conv history `[3, K-1, H*D]`.
        conv_hist: B::Buffer,
        /// Verify-pass FP32 snapshots `[max_block, H, D, D]`.
        state_snaps_f32: B::Buffer,
        /// Verify-pass BF16 conv history snapshots `[max_block, 3, K-1, H*D]`.
        hist_snaps: B::Buffer,
    },
    Mla {
        /// Compressed latent KV cache `[capacity, kv_lora_rank + qk_rope_head_dim]` (8.9x
        /// smaller!).
        kv_latent: B::Buffer,
    },
}

/// Atomic transactional KV + KDA session cache with poison guard.
#[derive(Debug)]
pub struct ThinkerCache<B: Backend> {
    layers: Vec<LayerCache<B>>,
    capacity: usize,
    committed_len: usize,
    max_block: usize,
    poisoned: bool,
}

impl<B: Backend> ThinkerCache<B> {
    /// Allocates a fresh cache for `capacity` context tokens and Self-Spec `max_block` snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] or GPU allocation errors.
    pub fn new(dev: &B, cfg: &ThinkerTextConfig, capacity: usize) -> Result<Self> {
        if capacity == 0 || capacity > cfg.max_position_embeddings {
            return Err(Llada3Error::invalid_arg(
                "capacity",
                format!("must be in 1..={}", cfg.max_position_embeddings),
            ));
        }
        let max_block = cfg.self_spec_config.block_size.max(8);
        let h = cfg.num_attention_heads;
        let d = cfg.head_dim;
        let hist_len = cfg.short_conv_kernel_size - 1;
        let kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if cfg.is_mla_layer(i) {
                layers.push(LayerCache::Mla {
                    kv_latent: dev
                        .alloc_zeroed_buffer(capacity * kv_stride * 2, Placement::Device)?,
                });
            } else {
                layers.push(LayerCache::Kda {
                    state_f32: dev.alloc_zeroed_buffer(h * d * d * 4, Placement::Device)?,
                    conv_hist: dev
                        .alloc_zeroed_buffer(3 * hist_len * h * d * 2, Placement::Device)?,
                    state_snaps_f32: dev
                        .alloc_zeroed_buffer(max_block * h * d * d * 4, Placement::Device)?,
                    hist_snaps: dev.alloc_zeroed_buffer(
                        max_block * 3 * hist_len * h * d * 2,
                        Placement::Device,
                    )?,
                });
            }
        }
        Ok(Self {
            layers,
            capacity,
            committed_len: 0,
            max_block,
            poisoned: false,
        })
    }

    /// Current committed token count in cache.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.committed_len
    }

    /// Returns `true` when zero tokens have been committed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.committed_len == 0
    }

    /// Total allocated slot capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns `true` if the cache was poisoned by an unrecoverable runtime fault.
    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Total GPU memory bytes occupied by committed KDA states and compressed MLA KV caches.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerCache::Kda {
                    state_f32,
                    conv_hist,
                    state_snaps_f32,
                    hist_snaps,
                } => {
                    state_f32.len_bytes()
                        + conv_hist.len_bytes()
                        + state_snaps_f32.len_bytes()
                        + hist_snaps.len_bytes()
                }
                LayerCache::Mla { kv_latent } => kv_latent.len_bytes(),
            })
            .sum()
    }

    /// Marks the cache poisoned so subsequent operations fail deterministically.
    pub fn poison(&mut self) {
        self.poisoned = true;
    }

    fn ensure_ready(&self, extra: usize) -> Result<()> {
        if self.poisoned {
            return Err(Llada3Error::Poisoned(
                "ThinkerCache is poisoned; open a new session".to_owned(),
            ));
        }
        let req = self.committed_len.saturating_add(extra);
        if req > self.capacity {
            return Err(Llada3Error::ContextExhausted {
                required: req,
                capacity: self.capacity,
            });
        }
        Ok(())
    }
}

/// Forward pass mode controlling KDA/MLA causal vs preview/verify semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForwardMode {
    /// Clean causal pass mutating committed KDA state and advancing MLA KV by `T`.
    Clean,
    /// Non-mutating bidirectional block-diffusion preview (`BiKDA` + bidir MLA over tail slots).
    Preview,
    /// Causal verification pass capturing per-step KDA snapshots without mutating committed KDA
    /// state until `commit_verify_snapshot` runs.
    Verify,
}

/// Outcome of a single Thinker generation turn (`ar` or `self_spec`).
#[derive(Debug, Clone)]
pub struct ThinkerGenResult {
    /// Emitted token IDs (up to `max_new_tokens`, stopping inclusively at any stop token).
    pub tokens: Vec<u32>,
    /// Number of forward passes executed (clean AR steps or preview+verify pairs).
    pub forward_passes: usize,
    /// Total draft tokens accepted across Self-Spec verify rounds (`0` in AR mode).
    pub spec_accepted: usize,
}

/// Reusable zero-churn scratch workspace for Thinker forward passes (up to `max_seq` tokens).
struct ThinkerScratch<B: Backend> {
    max_seq: usize,
    ids_u32: B::Buffer,
    hidden: B::Buffer,
    norm: B::Buffer,
    attn_out: B::Buffer,
    // KDA buffers
    kda_qkv_tmp: B::Buffer,
    kda_qkv_raw: B::Buffer,
    kda_conv_hist_tmp: B::Buffer,
    kda_q_f32: B::Buffer,
    kda_k_f32: B::Buffer,
    kda_v_f32: B::Buffer,
    kda_f: B::Buffer,
    kda_b: B::Buffer,
    kda_g: B::Buffer,
    kda_o: B::Buffer,
    kda_o_norm: B::Buffer,
    // MLA buffers
    mla_q_a: B::Buffer,
    mla_q_b: B::Buffer,
    mla_q_nope: B::Buffer,
    mla_q_rope_in: B::Buffer,
    mla_q_rope_out: B::Buffer,
    mla_q_abs: B::Buffer,
    mla_kv_a: B::Buffer,
    mla_c_kv: B::Buffer,
    mla_k_rope_in: B::Buffer,
    mla_k_rope_out: B::Buffer,
    mla_latent_out: B::Buffer,
    mla_v_out: B::Buffer,
    mla_gate: B::Buffer,
    // FFN / MoE buffers
    ffn_gate: B::Buffer,
    ffn_up: B::Buffer,
    ffn_act: B::Buffer,
    ffn_out: B::Buffer,
    moe_topk_idx: B::Buffer,
    moe_topk_w: B::Buffer,
    moe_act: B::Buffer,
    // LM head & argmax buffers
    logits: B::Buffer,
    argmax_pvals: B::Buffer,
    argmax_pidxs: B::Buffer,
    argmax_out: B::Buffer,
}

impl<B: Backend> ThinkerScratch<B> {
    fn new(dev: &B, cfg: &ThinkerTextConfig, max_seq: usize) -> Result<Self> {
        let d = cfg.hidden_size;
        let h = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let w = h * hd;
        let inter_max = cfg
            .intermediate_size
            .max(cfg.moe_shared_expert_intermediate_size);
        let alloc_bf16 = |n: usize| dev.alloc_zeroed_buffer((n * 2).max(64), Placement::Device);
        let alloc_f32 = |n: usize| dev.alloc_zeroed_buffer((n * 4).max(64), Placement::Device);

        Ok(Self {
            max_seq,
            ids_u32: dev.alloc_zeroed_buffer((max_seq * 4).max(64), Placement::Host)?,
            hidden: dev.alloc_zeroed_buffer((max_seq * d * 2).max(64), Placement::Host)?,
            norm: alloc_bf16(max_seq * d)?,
            attn_out: alloc_bf16(max_seq * d)?,
            kda_qkv_tmp: alloc_bf16(3 * max_seq * w)?,
            kda_qkv_raw: alloc_bf16(3 * max_seq * w)?,
            kda_conv_hist_tmp: alloc_bf16(3 * (cfg.short_conv_kernel_size - 1) * w)?,
            kda_q_f32: alloc_f32(max_seq * w)?,
            kda_k_f32: alloc_f32(max_seq * w)?,
            kda_v_f32: alloc_f32(max_seq * w)?,
            kda_f: alloc_bf16(max_seq * w)?,
            kda_b: alloc_bf16(max_seq * h)?,
            kda_g: alloc_bf16(max_seq * w)?,
            kda_o: alloc_bf16(max_seq * w)?,
            kda_o_norm: alloc_bf16(max_seq * w)?,
            mla_q_a: alloc_bf16(max_seq * cfg.q_lora_rank)?,
            mla_q_b: alloc_bf16(max_seq * h * cfg.qk_head_dim)?,
            mla_q_nope: alloc_bf16(max_seq * h * cfg.qk_nope_head_dim)?,
            mla_q_rope_in: alloc_bf16(max_seq * h * cfg.qk_rope_head_dim)?,
            mla_q_rope_out: alloc_bf16(max_seq * h * cfg.qk_rope_head_dim)?,
            mla_q_abs: alloc_bf16(max_seq * h * cfg.kv_lora_rank)?,
            mla_kv_a: alloc_bf16(max_seq * (cfg.kv_lora_rank + cfg.qk_rope_head_dim))?,
            mla_c_kv: alloc_bf16(max_seq * cfg.kv_lora_rank)?,
            mla_k_rope_in: alloc_bf16(max_seq * cfg.qk_rope_head_dim)?,
            mla_k_rope_out: alloc_bf16(max_seq * cfg.qk_rope_head_dim)?,
            mla_latent_out: alloc_bf16(max_seq * h * cfg.kv_lora_rank)?,
            mla_v_out: alloc_bf16(max_seq * h * cfg.v_head_dim)?,
            mla_gate: alloc_bf16(max_seq * h)?,
            ffn_gate: alloc_bf16(max_seq * inter_max)?,
            ffn_up: alloc_bf16(max_seq * inter_max)?,
            ffn_act: alloc_bf16(max_seq * inter_max)?,
            ffn_out: alloc_bf16(max_seq * d)?,
            moe_topk_idx: alloc_f32(max_seq * cfg.num_experts_per_tok)?,
            moe_topk_w: alloc_f32(max_seq * cfg.num_experts_per_tok)?,
            moe_act: alloc_bf16(max_seq * cfg.num_experts_per_tok * cfg.moe_intermediate_size)?,
            logits: dev
                .alloc_zeroed_buffer((max_seq * cfg.vocab_size * 2).max(64), Placement::Host)?,
            argmax_pvals: alloc_f32(LM_HEAD_ARGMAX_MAX_TGS)?,
            argmax_pidxs: alloc_f32(LM_HEAD_ARGMAX_MAX_TGS)?,
            argmax_out: dev.alloc_zeroed_buffer(64, Placement::Host)?,
        })
    }
}

/// High-performance single-CommandList LLaDA3.0-Live Thinker inference engine.
pub struct ThinkerEngine<B: Backend> {
    dev: Arc<B>,
    ops: Arc<Llada3Ops<B>>,
    weights: ThinkerWeights<B>,
    scratch: ThinkerScratch<B>,
}

impl<B: Backend> std::fmt::Debug for ThinkerEngine<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThinkerEngine")
            .field("layers", &self.weights.cfg.num_hidden_layers)
            .field("hidden", &self.weights.cfg.hidden_size)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> ThinkerEngine<B> {
    /// Constructs a Thinker engine with pre-allocated zero-churn scratch buffers.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(
        dev: Arc<B>,
        ops: Arc<Llada3Ops<B>>,
        weights: ThinkerWeights<B>,
        max_batch_tokens: usize,
    ) -> Result<Self> {
        let max_seq = max_batch_tokens
            .max(weights.cfg.self_spec_config.block_size)
            .max(32);
        let scratch = ThinkerScratch::new(dev.as_ref(), &weights.cfg, max_seq)?;
        Ok(Self {
            dev,
            ops,
            weights,
            scratch,
        })
    }

    /// Backbone configuration.
    #[must_use]
    pub const fn config(&self) -> &ThinkerTextConfig {
        &self.weights.cfg
    }

    /// Underlying weights reference.
    #[must_use]
    pub const fn weights(&self) -> &ThinkerWeights<B> {
        &self.weights
    }

    /// Allocates a new transactional session cache for `capacity` context tokens.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn new_cache(&self, capacity: usize) -> Result<ThinkerCache<B>> {
        ThinkerCache::new(self.dev.as_ref(), &self.weights.cfg, capacity)
    }

    /// Looks up BF16 token embeddings `[ids.len(), hidden]` on host-readable GPU buffer so caller
    /// can substitute 5 AuT audio embeddings at the placeholder offset.
    ///
    /// # Errors
    ///
    /// Returns validation or GPU errors.
    pub fn embed_tokens(&mut self, ids: &[u32]) -> Result<Vec<u8>> {
        let t = ids.len();
        if t == 0 || t > self.scratch.max_seq {
            return Err(Llada3Error::invalid_arg(
                "ids",
                format!("token count {t} must be in 1..={}", self.scratch.max_seq),
            ));
        }
        let mut id_bytes = Vec::with_capacity(t * 4);
        for &id in ids {
            id_bytes.extend_from_slice(&id.to_le_bytes());
        }
        self.scratch.ids_u32.write_slice(&id_bytes)?;
        let mut batch = self.dev.begin_batch()?;
        self.ops.embed_bf16(
            &mut batch,
            self.scratch.ids_u32.view(),
            self.weights.word_embeddings.view(),
            self.scratch.hidden.view(),
            t,
            self.weights.cfg.hidden_size,
            self.weights.cfg.vocab_size,
        )?;
        batch.commit_and_wait()?;
        let out = self.scratch.hidden.to_vec::<u8>()?;
        Ok(out[..t * self.weights.cfg.hidden_size * 2].to_vec())
    }

    /// Prefills explicit BF16 embeddings `[t, hidden]` into `cache`, advancing
    /// `cache.committed_len` by `t` and returning the greedy next token ID (legally masked against
    /// `mask_token_id` and `valid_vocab_size`).
    ///
    /// # Errors
    ///
    /// Returns capacity, poison, or GPU errors.
    pub fn prefill_embeds(
        &mut self,
        cache: &mut ThinkerCache<B>,
        embeds_bf16: &[u8],
        num_tokens: usize,
    ) -> Result<u32> {
        let d = self.weights.cfg.hidden_size;
        if num_tokens == 0 || embeds_bf16.len() != num_tokens * d * 2 {
            return Err(Llada3Error::invalid_arg(
                "embeds_bf16",
                "invalid embedding byte length",
            ));
        }
        cache.ensure_ready(num_tokens)?;

        let mut offset = 0usize;
        let mut last_tok = 0u32;
        while offset < num_tokens {
            let chunk = (num_tokens - offset).min(self.scratch.max_seq);
            let slice = &embeds_bf16[offset * d * 2..(offset + chunk) * d * 2];
            self.scratch.hidden.write_slice(slice)?;
            let want_logits = offset + chunk == num_tokens;
            let res = self.run_forward_hidden(cache, chunk, ForwardMode::Clean, want_logits);
            match res {
                Ok(Some(tok)) => last_tok = tok,
                Ok(None) => {}
                Err(err) => {
                    cache.poison();
                    return Err(err);
                }
            }
            cache.committed_len += chunk;
            offset += chunk;
        }
        Ok(last_tok)
    }

    /// Runs a single clean causal AR decode step for `token_id` inside ONE CommandList, advancing
    /// `cache.committed_len` by `1` and returning the next greedy legal token ID.
    ///
    /// # Errors
    ///
    /// Returns capacity, poison, or GPU errors.
    pub fn decode_ar_step(&mut self, cache: &mut ThinkerCache<B>, token_id: u32) -> Result<u32> {
        cache.ensure_ready(1)?;
        self.scratch.ids_u32.write_slice(&token_id.to_le_bytes())?;
        let mut batch = self.dev.begin_batch()?;
        self.ops.embed_bf16(
            &mut batch,
            self.scratch.ids_u32.view(),
            self.weights.word_embeddings.view(),
            self.scratch.hidden.view(),
            1,
            self.weights.cfg.hidden_size,
            self.weights.cfg.vocab_size,
        )?;
        batch.barrier()?;
        let used_fused_argmax =
            match self.encode_layers_and_head(&mut batch, cache, 1, ForwardMode::Clean, true, true)
            {
                Ok(v) => v,
                Err(err) => {
                    cache.poison();
                    return Err(err);
                }
            };
        batch.commit_and_wait()?;
        cache.committed_len += 1;

        if used_fused_argmax {
            let tok: u32 = self.scratch.argmax_out.read_scalar(0)?;
            if tok != self.weights.cfg.mask_token_id
                && (tok as usize) < self.weights.cfg.self_spec_config.valid_vocab_size
            {
                return Ok(tok);
            }
            let mut batch = self.dev.begin_batch()?;
            self.ops.linear_weight(
                &mut batch,
                &self.weights.lm_head,
                self.scratch.norm.view(),
                self.scratch.logits.view(),
                1,
            )?;
            batch.commit_and_wait()?;
        }
        let logits_row = self.read_masked_logits_row(0)?;
        Ok(argmax_legal(
            &logits_row,
            self.weights.cfg.mask_token_id,
            self.weights.cfg.self_spec_config.valid_vocab_size,
        ))
    }

    /// Generates up to `max_new_tokens` tokens after prefilling `embeds_bf16`, using either causal
    /// [`DecodeMode::Ar`] or block-diffusion [`DecodeMode::SelfSpec`] (`BiKDA` preview + causal
    /// verify + atomic GPU snapshot commit).
    ///
    /// # Errors
    ///
    /// Returns validation, capacity, poison, or GPU errors.
    pub fn generate_from_embeds(
        &mut self,
        cache: &mut ThinkerCache<B>,
        embeds_bf16: &[u8],
        num_prompt_tokens: usize,
        max_new_tokens: usize,
        stops: &[u32],
        mode: DecodeMode,
    ) -> Result<ThinkerGenResult> {
        if max_new_tokens == 0 {
            return Ok(ThinkerGenResult {
                tokens: Vec::new(),
                forward_passes: 0,
                spec_accepted: 0,
            });
        }
        let mut pending = self.prefill_embeds(cache, embeds_bf16, num_prompt_tokens)?;
        let mut emitted = Vec::with_capacity(max_new_tokens);
        emitted.push(pending);
        let mut forward_passes = 1usize;
        let mut spec_accepted = 0usize;

        if stops.contains(&pending) || emitted.len() == max_new_tokens {
            // Commit trailing pending token into cache so next 400ms chunk has exact boundary
            let _ = self.decode_ar_step(cache, pending)?;
            return Ok(ThinkerGenResult {
                tokens: emitted,
                forward_passes: forward_passes + 1,
                spec_accepted,
            });
        }

        match mode {
            DecodeMode::Ar => {
                while emitted.len() < max_new_tokens {
                    let nxt = self.decode_ar_step(cache, pending)?;
                    forward_passes += 1;
                    emitted.push(nxt);
                    pending = nxt;
                    if stops.contains(&nxt) {
                        break;
                    }
                }
                // Commit final emitted token to align cache boundary with upstream
                // `generate_tokens`
                let _ = self.decode_ar_step(cache, pending)?;
                forward_passes += 1;
            }
            DecodeMode::SelfSpec => {
                let b = self
                    .weights
                    .cfg
                    .self_spec_config
                    .block_size
                    .min(cache.max_block);
                let mask_id = self.weights.cfg.mask_token_id;
                while emitted.len() < max_new_tokens {
                    let remaining = max_new_tokens - emitted.len();
                    let w = b.min(remaining + 1).max(2);
                    cache.ensure_ready(b)?;

                    // 1) BiKDA Preview pass: [pending, MASK, ..., MASK] (non-mutating!)
                    let mut preview_ids = vec![mask_id; b];
                    preview_ids[0] = pending;
                    let q_tokens =
                        self.run_ids_get_argmax_rows(cache, &preview_ids, ForwardMode::Preview)?;
                    forward_passes += 1;
                    // Draft tokens are predicted at preview rows 1..w
                    let draft = &q_tokens[1..w];

                    // 2) Causal Verify pass: [pending, draft[0..w-1]] (captures snapshots!)
                    let mut verify_ids = Vec::with_capacity(w);
                    verify_ids.push(pending);
                    verify_ids.extend_from_slice(draft);
                    let p_tokens =
                        self.run_ids_get_argmax_rows(cache, &verify_ids, ForwardMode::Verify)?;
                    forward_passes += 1;

                    // Count matching prefix `k` in 0..draft.len()
                    let mut accepted = 0usize;
                    while accepted < draft.len() && p_tokens[accepted] == draft[accepted] {
                        accepted += 1;
                    }
                    let bonus = p_tokens[accepted];

                    // Truncate at stop token or budget before committing snapshots!
                    let mut used = 0usize;
                    let mut hit_stop = false;
                    for &tok in draft.iter().take(accepted) {
                        emitted.push(tok);
                        used += 1;
                        if stops.contains(&tok) || emitted.len() == max_new_tokens {
                            hit_stop = true;
                            break;
                        }
                    }
                    if !hit_stop && emitted.len() < max_new_tokens {
                        emitted.push(bonus);
                        if stops.contains(&bonus) || emitted.len() == max_new_tokens {
                            hit_stop = true;
                        }
                    }

                    // Atomic GPU commit of snapshot index `used` (commits 1 + used tokens: anchor +
                    // used drafts)
                    self.commit_verify_snapshot(cache, used)?;
                    cache.committed_len += 1 + used;
                    spec_accepted += used;
                    pending = bonus;

                    if hit_stop {
                        break;
                    }
                }
                // Ensure final emitted token is committed into clean cache
                let expected = num_prompt_tokens + emitted.len();
                if cache.committed_len < expected {
                    let _ = self.decode_ar_step(cache, *emitted.last().unwrap_or(&pending))?;
                    forward_passes += 1;
                }
            }
        }

        Ok(ThinkerGenResult {
            tokens: emitted,
            forward_passes,
            spec_accepted,
        })
    }

    fn run_ids_get_argmax_rows(
        &mut self,
        cache: &mut ThinkerCache<B>,
        ids: &[u32],
        mode: ForwardMode,
    ) -> Result<Vec<u32>> {
        let t = ids.len();
        let mut id_bytes = Vec::with_capacity(t * 4);
        for &id in ids {
            id_bytes.extend_from_slice(&id.to_le_bytes());
        }
        self.scratch.ids_u32.write_slice(&id_bytes)?;
        let mut batch = self.dev.begin_batch()?;
        self.ops.embed_bf16(
            &mut batch,
            self.scratch.ids_u32.view(),
            self.weights.word_embeddings.view(),
            self.scratch.hidden.view(),
            t,
            self.weights.cfg.hidden_size,
            self.weights.cfg.vocab_size,
        )?;
        batch.barrier()?;
        self.encode_layers_and_head(&mut batch, cache, t, mode, true, false)?;
        batch.commit_and_wait()?;

        let mut out = Vec::with_capacity(t);
        for row in 0..t {
            let logits = self.read_masked_logits_row(row)?;
            out.push(argmax_legal(
                &logits,
                self.weights.cfg.mask_token_id,
                self.weights.cfg.self_spec_config.valid_vocab_size,
            ));
        }
        Ok(out)
    }

    fn run_forward_hidden(
        &mut self,
        cache: &mut ThinkerCache<B>,
        t: usize,
        mode: ForwardMode,
        compute_last_logit: bool,
    ) -> Result<Option<u32>> {
        let mut batch = self.dev.begin_batch()?;
        self.encode_layers_and_head(&mut batch, cache, t, mode, compute_last_logit, false)?;
        batch.commit_and_wait()?;
        if compute_last_logit {
            let logits = self.read_masked_logits_row(t - 1)?;
            Ok(Some(argmax_legal(
                &logits,
                self.weights.cfg.mask_token_id,
                self.weights.cfg.self_spec_config.valid_vocab_size,
            )))
        } else {
            Ok(None)
        }
    }

    fn commit_verify_snapshot(&self, cache: &ThinkerCache<B>, commit_index: usize) -> Result<()> {
        let h = self.weights.cfg.num_attention_heads;
        let d = self.weights.cfg.head_dim;
        let hist_len = self.weights.cfg.short_conv_kernel_size - 1;
        let state_elems = h * d * d;
        let hist_elems = 3 * hist_len * h * d;

        let mut batch = self.dev.begin_batch()?;
        for layer in &cache.layers {
            if let LayerCache::Kda {
                state_f32,
                conv_hist,
                state_snaps_f32,
                hist_snaps,
            } = layer
            {
                self.ops.kda.commit_snapshot_f32(
                    &mut batch,
                    state_snaps_f32.view(),
                    hist_snaps.view(),
                    state_f32.view(),
                    conv_hist.view(),
                    state_elems,
                    hist_elems,
                    commit_index,
                )?;
            }
        }
        batch.commit_and_wait()?;
        Ok(())
    }

    fn encode_layers_and_head(
        &self,
        batch: &mut B::Batch,
        cache: &ThinkerCache<B>,
        t: usize,
        mode: ForwardMode,
        compute_logits: bool,
        prefer_fused_argmax: bool,
    ) -> Result<bool> {
        let cfg = &self.weights.cfg;
        let d = cfg.hidden_size;

        for (idx, layer) in self.weights.layers.iter().enumerate() {
            // 1. Pre-attention RMSNorm
            self.ops.rmsnorm_bf16(
                batch,
                self.scratch.hidden.view(),
                layer.input_norm.view(),
                self.scratch.norm.view(),
                t,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;

            // 2. Attention (KDA or MLA)
            match (&layer.attn, &cache.layers[idx]) {
                (
                    ThinkerAttnWeights::Kda(kda_w),
                    LayerCache::Kda {
                        state_f32,
                        conv_hist,
                        state_snaps_f32,
                        hist_snaps,
                    },
                ) => {
                    self.encode_kda_layer(
                        batch,
                        kda_w,
                        state_f32,
                        conv_hist,
                        state_snaps_f32,
                        hist_snaps,
                        t,
                        mode,
                    )?;
                }
                (ThinkerAttnWeights::Mla(mla_w), LayerCache::Mla { kv_latent }) => {
                    self.encode_mla_layer(batch, mla_w, kv_latent, cache, t, mode)?;
                }
                _ => {
                    return Err(Llada3Error::Poisoned(
                        "layer weight / cache type mismatch".to_owned(),
                    ));
                }
            }

            // Residual add: hidden += attn_out
            self.ops.add_scaled_bf16(
                batch,
                self.scratch.hidden.view(),
                self.scratch.attn_out.view(),
                t * d,
                1.0,
            )?;
            batch.barrier()?;

            // 3. Post-attention RMSNorm
            self.ops.rmsnorm_bf16(
                batch,
                self.scratch.hidden.view(),
                layer.post_norm.view(),
                self.scratch.norm.view(),
                t,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;

            // 4. FFN (Dense SwiGLU or 128E-Top8 MoE + Shared Expert)
            match &layer.ffn {
                ThinkerFfnWeights::Dense(mlp) => {
                    self.encode_swiglu_mlp(batch, mlp, t, cfg.intermediate_size)?;
                }
                ThinkerFfnWeights::Moe(moe) => {
                    // Shared expert into ffn_out
                    self.encode_swiglu_mlp(
                        batch,
                        &moe.shared,
                        t,
                        cfg.moe_shared_expert_intermediate_size,
                    )?;
                    // Fused router -> topk_idx, topk_w
                    self.ops.router.linear_sigmoid_bias_topk_bf16(
                        batch,
                        self.scratch.norm.view(),
                        moe.gate_w_bf16.view(),
                        Some(moe.expert_bias_f32.view()),
                        self.scratch.moe_topk_idx.view(),
                        self.scratch.moe_topk_w.view(),
                        MoeFusedRouterParams {
                            num_tokens: t as u32,
                            hidden_dim: d as u32,
                            num_experts: cfg.num_experts as u32,
                            top_k: cfg.num_experts_per_tok as u32,
                            n_group: cfg.n_group as u32,
                            topk_group: cfg.topk_group as u32,
                            has_bias: 1,
                            norm_topk_prob: u32::from(cfg.norm_topk_prob),
                            route_scale: cfg.routed_scaling_factor,
                            norm_eps: 1e-20,
                            pad0: 0,
                            pad1: 0,
                        },
                    )?;
                    batch.barrier()?;
                    let moe_p = SwiGluMoeParams {
                        num_tokens: t as u32,
                        hidden_dim: d as u32,
                        inter_dim: cfg.moe_intermediate_size as u32,
                        num_experts: cfg.num_experts as u32,
                        top_k: cfg.num_experts_per_tok as u32,
                        group_size: 64,
                        add_shared: 1,
                        pad0: 0,
                    };
                    match &moe.experts {
                        SwiGluExpertBank::Bf16 {
                            w_gate,
                            w_up,
                            w_down,
                        } => {
                            self.ops.swiglu_moe.forward_bf16(
                                batch,
                                self.scratch.norm.view(),
                                self.scratch.moe_topk_idx.view(),
                                self.scratch.moe_topk_w.view(),
                                w_gate.view(),
                                w_up.view(),
                                w_down.view(),
                                self.scratch.moe_act.view(),
                                Some(self.scratch.ffn_out.view()),
                                self.scratch.attn_out.view(),
                                moe_p,
                            )?;
                        }
                        SwiGluExpertBank::Q4 {
                            w_gate,
                            w_up,
                            w_down,
                        } => {
                            self.ops.swiglu_moe.forward_q4(
                                batch,
                                self.scratch.norm.view(),
                                self.scratch.moe_topk_idx.view(),
                                self.scratch.moe_topk_w.view(),
                                w_gate,
                                w_up,
                                w_down,
                                self.scratch.moe_act.view(),
                                Some(self.scratch.ffn_out.view()),
                                self.scratch.attn_out.view(),
                                moe_p,
                            )?;
                        }
                    }
                    batch.barrier()?;
                    self.ops.add_scaled_bf16(
                        batch,
                        self.scratch.hidden.view(),
                        self.scratch.attn_out.view(),
                        t * d,
                        1.0,
                    )?;
                    batch.barrier()?;
                    continue;
                }
            }

            // Dense FFN residual add
            self.ops.add_scaled_bf16(
                batch,
                self.scratch.hidden.view(),
                self.scratch.ffn_out.view(),
                t * d,
                1.0,
            )?;
            batch.barrier()?;
        }

        if compute_logits {
            self.ops.rmsnorm_bf16(
                batch,
                self.scratch.hidden.view(),
                self.weights.final_norm.view(),
                self.scratch.norm.view(),
                t,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            if prefer_fused_argmax && t == 1 {
                let fused = self.weights.lm_head.lm_head_argmax_u32(
                    batch,
                    &self.ops.quant,
                    self.scratch.norm.view(),
                    self.scratch.argmax_pvals.view(),
                    self.scratch.argmax_pidxs.view(),
                    self.scratch.argmax_out.view(),
                )?;
                if fused {
                    return Ok(true);
                }
            }
            self.ops.linear_weight(
                batch,
                &self.weights.lm_head,
                self.scratch.norm.view(),
                self.scratch.logits.view(),
                t,
            )?;
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_kda_layer(
        &self,
        batch: &mut B::Batch,
        w: &KdaLayerWeights<B>,
        state_f32: &B::Buffer,
        conv_hist: &B::Buffer,
        state_snaps_f32: &B::Buffer,
        hist_snaps: &B::Buffer,
        t: usize,
        mode: ForwardMode,
    ) -> Result<()> {
        let cfg = &self.weights.cfg;
        let h = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let width = h * hd;

        // Compute raw Q, K, V stacked as [3, T, width] (note: qkv_proj outputs [T, 3*width], so
        // for T == 1 it is already [3, 1, width]; for T > 1 we project into separate slices of
        // kda_qkv_raw or transpose cleanly!).
        if t == 1 {
            self.ops.linear_weight(
                batch,
                &w.qkv_proj,
                self.scratch.norm.view(),
                self.scratch.kda_qkv_raw.view(),
                1,
            )?;
        } else {
            // Project each token row into [T, 3*width] in ffn_gate (temporary), or project per
            // stream Reuse ffn_gate as temporary [T, 3*width] only when large enough; safer:
            // project token-by-token into [3, T, width] strided slices? Even simpler: qkv_proj is
            // stacked [Q; K; V] of rows [0..width), [width..2*width), [2*width..3*width), so we can
            // run qkv_proj into kda_q_f32 (since kda_q_f32 has T*width*4 >= T*width*2) — wait:
            // let's project into kda_qkv_raw as [T, 3*width] and copy via 3 slices? Actually for
            // BF16/Q4 weights, `qkv_proj` outputs [T, 3*width] row-major; to place stream s at
            // `kda_qkv_raw[s * T * width + ti * width]`, we can run `linear_weight` for each token
            // `ti` (since in Duplex/SelfSpec `T <= 8`, 8 tiny slice copies via infer::copy!).
            // Project [T, 3*width] into ffn_gate/kda_f? Use `kda_o`? No,
            // kda_q_f32+kda_k_f32+kda_v_f32 has 6*T*width BF16 capacity! Project into `kda_q_f32`
            // (3*T*width BF16 fits in 3*T*width*2 <= T*width*4? No, 3*2=6 > 4!). Project
            // token-by-token into `kda_g`? Even cleaner: `t` is small (<= 8 for duplex/self-spec),
            // so run `linear_weight` into `kda_qkv_raw` for `ti = 0..t`? That writes [3*width] into
            // contiguous slot, then 3 small `infer.copy` calls scatter to `[3, T, width]`! Let's
            // use `kda_f`/`kda_g`/`kda_o`? Better: project into `logits`? `logits` is HUGE
            // (`max_seq * vocab_size * 2`), always >= `3 * T * width * 2`!
            self.ops.linear_weight(
                batch,
                &w.qkv_proj,
                self.scratch.norm.view(),
                self.scratch.kda_qkv_tmp.view(),
                t,
            )?;
            batch.barrier()?;
            for ti in 0..t {
                for s in 0..3 {
                    let src_off = (ti * 3 + s) * width * 2;
                    let dst_off = (s * t + ti) * width * 2;
                    self.ops.infer.copy(
                        batch,
                        self.scratch.kda_qkv_tmp.slice(src_off, width * 2)?,
                        self.scratch.kda_qkv_raw.slice(dst_off, width * 2)?,
                        width as u32,
                    )?;
                }
            }
        }
        self.ops.linear_weight(
            batch,
            &w.f_proj,
            self.scratch.norm.view(),
            self.scratch.kda_f.view(),
            t,
        )?;
        self.ops.linear_bf16(
            batch,
            self.scratch.norm.view(),
            w.b_proj.view(),
            self.scratch.kda_b.view(),
            t,
            cfg.hidden_size,
            h,
        )?;
        self.ops.linear_weight(
            batch,
            &w.g_proj,
            self.scratch.norm.view(),
            self.scratch.kda_g.view(),
            t,
        )?;
        batch.barrier()?;

        let preview = u32::from(mode == ForwardMode::Preview);
        let update = u32::from(mode == ForwardMode::Clean);
        let save_snaps = u32::from(mode == ForwardMode::Verify);

        self.ops.kda.conv_qkv_bf16(
            batch,
            self.scratch.kda_qkv_raw.view(),
            conv_hist.view(),
            w.conv_w_f32.view(),
            w.conv_right_w_f32.view(),
            self.scratch.kda_q_f32.view(),
            self.scratch.kda_k_f32.view(),
            self.scratch.kda_v_f32.view(),
            self.scratch.kda_conv_hist_tmp.view(),
            hist_snaps.view(),
            KdaConvParams {
                num_tokens: t as u32,
                n_heads: h as u32,
                head_dim: hd as u32,
                kernel_size: cfg.short_conv_kernel_size as u32,
                preview_bidir: preview,
                update_history: update,
                save_snapshots: save_snaps,
                eps: 1e-6,
            },
        )?;
        batch.barrier()?;
        if update != 0 {
            let hist_elems = 3 * (cfg.short_conv_kernel_size - 1) * width;
            self.ops.infer.copy(
                batch,
                self.scratch.kda_conv_hist_tmp.view(),
                conv_hist.view(),
                hist_elems as u32,
            )?;
            batch.barrier()?;
        }
        self.ops.kda.recurrent_step_f32(
            batch,
            self.scratch.kda_q_f32.view(),
            self.scratch.kda_k_f32.view(),
            self.scratch.kda_v_f32.view(),
            self.scratch.kda_f.view(),
            self.scratch.kda_b.view(),
            w.a_log_f32.view(),
            w.dt_bias_f32.view(),
            state_f32.view(),
            self.scratch.kda_o.view(),
            state_snaps_f32.view(),
            KdaRecurrentParams {
                num_tokens: t as u32,
                n_heads: h as u32,
                head_dim: hd as u32,
                preview_bidir: preview,
                update_state: update,
                save_snapshots: save_snaps,
                lower_bound: cfg.kda_lower_bound,
                pad0: 0,
            },
        )?;
        batch.barrier()?;
        self.ops.kda.gated_rmsnorm_bf16(
            batch,
            self.scratch.kda_o.view(),
            self.scratch.kda_g.view(),
            w.o_norm_w.view(),
            self.scratch.kda_o_norm.view(),
            t,
            h,
            hd,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        self.ops.linear_weight(
            batch,
            &w.o_proj,
            self.scratch.kda_o_norm.view(),
            self.scratch.attn_out.view(),
            t,
        )?;
        batch.barrier()?;
        Ok(())
    }

    fn encode_mla_layer(
        &self,
        batch: &mut B::Batch,
        w: &MlaLayerWeights<B>,
        kv_latent: &B::Buffer,
        cache: &ThinkerCache<B>,
        t: usize,
        mode: ForwardMode,
    ) -> Result<()> {
        let cfg = &self.weights.cfg;
        let h = cfg.num_attention_heads;
        let dn = cfg.qk_nope_head_dim;
        let dr = cfg.qk_rope_head_dim;
        let dqk = cfg.qk_head_dim;
        let dk = cfg.kv_lora_rank;
        let dv = cfg.v_head_dim;
        let start_pos = cache.committed_len;

        // 1. Q low-rank -> norm -> Q_b [T, H * (dn + dr)]
        self.ops.linear_weight(
            batch,
            &w.q_a_proj,
            self.scratch.norm.view(),
            self.scratch.mla_q_a.view(),
            t,
        )?;
        // 2. KV low-rank + MQA rope key [T, dk + dr]
        self.ops.linear_weight(
            batch,
            &w.kv_a_proj,
            self.scratch.norm.view(),
            self.scratch.mla_kv_a.view(),
            t,
        )?;
        // 3. Head-wise output gate [T, H]
        self.ops.linear_bf16(
            batch,
            self.scratch.norm.view(),
            w.g_proj.view(),
            self.scratch.mla_gate.view(),
            t,
            cfg.hidden_size,
            h,
        )?;
        batch.barrier()?;

        self.ops.rmsnorm_bf16(
            batch,
            self.scratch.mla_q_a.view(),
            w.q_a_norm.view(),
            self.scratch.mla_q_a.view(),
            t,
            cfg.q_lora_rank,
            cfg.rms_norm_eps,
        )?;
        // Split kv_a [T, dk + dr] into c_kv [T, dk] and k_rope_in [T, dr]
        for ti in 0..t {
            let base = ti * (dk + dr) * 2;
            self.ops.infer.copy(
                batch,
                self.scratch.mla_kv_a.slice(base, dk * 2)?,
                self.scratch.mla_c_kv.slice(ti * dk * 2, dk * 2)?,
                dk as u32,
            )?;
            self.ops.infer.copy(
                batch,
                self.scratch.mla_kv_a.slice(base + dk * 2, dr * 2)?,
                self.scratch.mla_k_rope_in.slice(ti * dr * 2, dr * 2)?,
                dr as u32,
            )?;
        }
        batch.barrier()?;

        self.ops.rmsnorm_bf16(
            batch,
            self.scratch.mla_c_kv.view(),
            w.kv_a_norm.view(),
            self.scratch.mla_c_kv.view(),
            t,
            dk,
            cfg.rms_norm_eps,
        )?;
        self.ops.linear_weight(
            batch,
            &w.q_b_proj,
            self.scratch.mla_q_a.view(),
            self.scratch.mla_q_b.view(),
            t,
        )?;
        self.ops.mla.rope_bf16(
            batch,
            self.scratch.mla_k_rope_in.view(),
            self.scratch.mla_k_rope_out.view(),
            t,
            1,
            dr,
            start_pos,
            MlaRopeLayout::InterleavedToSplit,
            cfg.rope_theta,
        )?;
        batch.barrier()?;

        // Append compressed [c_kv, k_rope] into uncommitted tail slots [start_pos..start_pos + t)
        self.ops.mla.kv_append_bf16(
            batch,
            self.scratch.mla_c_kv.view(),
            self.scratch.mla_k_rope_out.view(),
            kv_latent.view(),
            t,
            dk,
            dr,
            start_pos,
            cache.capacity,
        )?;

        // Split q_b [T, H, dn + dr] into q_nope [T, H, dn] and q_rope_in [T, H, dr]
        for ti in 0..t {
            for hi in 0..h {
                let src = (ti * h + hi) * dqk * 2;
                let dst_n = (ti * h + hi) * dn * 2;
                let dst_r = (ti * h + hi) * dr * 2;
                self.ops.infer.copy(
                    batch,
                    self.scratch.mla_q_b.slice(src, dn * 2)?,
                    self.scratch.mla_q_nope.slice(dst_n, dn * 2)?,
                    dn as u32,
                )?;
                self.ops.infer.copy(
                    batch,
                    self.scratch.mla_q_b.slice(src + dn * 2, dr * 2)?,
                    self.scratch.mla_q_rope_in.slice(dst_r, dr * 2)?,
                    dr as u32,
                )?;
            }
        }
        batch.barrier()?;

        // Rotate Q_rope and absorb Q_nope -> Q_abs via per-head W_UK[h]
        self.ops.mla.rope_bf16(
            batch,
            self.scratch.mla_q_rope_in.view(),
            self.scratch.mla_q_rope_out.view(),
            t,
            h,
            dr,
            start_pos,
            MlaRopeLayout::InterleavedToSplit,
            cfg.rope_theta,
        )?;
        for ti in 0..t {
            for (hi, uk) in w.w_uk.iter().enumerate().take(h) {
                self.ops.linear_weight(
                    batch,
                    uk,
                    self.scratch
                        .mla_q_nope
                        .slice((ti * h + hi) * dn * 2, dn * 2)?,
                    self.scratch
                        .mla_q_abs
                        .slice((ti * h + hi) * dk * 2, dk * 2)?,
                    1,
                )?;
            }
        }
        batch.barrier()?;

        // Matrix-absorbed attention over compressed latent KV cache
        let kv_len = start_pos + t;
        let scale = (dqk as f32).sqrt().recip();
        self.ops.mla.attn_absorbed_bf16(
            batch,
            self.scratch.mla_q_abs.view(),
            self.scratch.mla_q_rope_out.view(),
            kv_latent.view(),
            self.scratch.mla_latent_out.view(),
            t,
            kv_len,
            start_pos,
            h,
            dk,
            dr,
            scale,
            mode == ForwardMode::Preview,
        )?;
        batch.barrier()?;

        // Project latent_out -> V space via per-head W_UV[h]
        for ti in 0..t {
            for (hi, uv) in w.w_uv.iter().enumerate().take(h) {
                self.ops.linear_weight(
                    batch,
                    uv,
                    self.scratch
                        .mla_latent_out
                        .slice((ti * h + hi) * dk * 2, dk * 2)?,
                    self.scratch
                        .mla_v_out
                        .slice((ti * h + hi) * dv * 2, dv * 2)?,
                    1,
                )?;
            }
        }
        batch.barrier()?;

        // Head-wise sigmoid gate + dense output projection
        self.ops.mla.head_gate_bf16(
            batch,
            self.scratch.mla_v_out.view(),
            self.scratch.mla_gate.view(),
            t,
            h,
            dv,
        )?;
        batch.barrier()?;
        self.ops.linear_weight(
            batch,
            &w.dense,
            self.scratch.mla_v_out.view(),
            self.scratch.attn_out.view(),
            t,
        )?;
        batch.barrier()?;
        Ok(())
    }

    fn encode_swiglu_mlp(
        &self,
        batch: &mut B::Batch,
        mlp: &SwiGluMlpWeights<B>,
        t: usize,
        inter: usize,
    ) -> Result<()> {
        self.ops.linear_weight(
            batch,
            &mlp.gate_proj,
            self.scratch.norm.view(),
            self.scratch.ffn_gate.view(),
            t,
        )?;
        self.ops.linear_weight(
            batch,
            &mlp.up_proj,
            self.scratch.norm.view(),
            self.scratch.ffn_up.view(),
            t,
        )?;
        batch.barrier()?;
        self.ops.swiglu_bf16(
            batch,
            self.scratch.ffn_gate.view(),
            self.scratch.ffn_up.view(),
            self.scratch.ffn_act.view(),
            t * inter,
        )?;
        batch.barrier()?;
        self.ops.linear_weight(
            batch,
            &mlp.down_proj,
            self.scratch.ffn_act.view(),
            self.scratch.ffn_out.view(),
            t,
        )?;
        batch.barrier()?;
        Ok(())
    }

    fn read_masked_logits_row(&self, row: usize) -> Result<Vec<f32>> {
        let v = self.weights.cfg.vocab_size;
        let start = row * v * 2;
        let mut raw = vec![0u8; v * 2];
        self.dev
            .read_device_bytes_at(&self.scratch.logits, start, &mut raw)?;
        let out: Vec<f32> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect();
        Ok(out)
    }
}

fn argmax_legal(logits: &[f32], mask_id: u32, valid_vocab: usize) -> u32 {
    let limit = valid_vocab.min(logits.len());
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate().take(limit) {
        if idx as u32 == mask_id || !val.is_finite() {
            continue;
        }
        if val > best_val {
            best_val = val;
            best_id = idx as u32;
        }
    }
    best_id
}
