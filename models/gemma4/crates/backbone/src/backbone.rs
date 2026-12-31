//! Shared Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) causal & multimodal GPU backbone
//! (`clade:DES-479`, `clade:RFC-137`).
//!
//! Provides:
//! - Bounded-scratch $O(N)$ chunked GEMM prefill (`PREFILL_CHUNK_SIZE = 512`) writing directly into
//!   persistent [`KvCache`] (with exact last-token slicing ahead of KV-shared layers for ~2×
//!   prefill speedup on E2B/E4B)
//! - Zero-copy ring-buffered causal decode with fused norms, fused quantized GeGLU, 2-pass Split-KV
//!   FlashDecoding, fused `lm_head_argmax` (greedy), and 65,536-bin GPU BF16 histogram top-k/top-p
//!   sampling
//! - External embedding prefill (`prefill_embeds`) and `KvCache::truncate` compatibility for
//!   `clade:RFC-137` streaming audio duplex

use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, DeviceView, PendingWork, Placement, SafetensorsRepo,
};
use tensa_ops::LM_HEAD_ARGMAX_MAX_TGS;
use tokenizers::Tokenizer;

use crate::{
    config::{Gemma4ModelConfig, Gemma4TextConfig, LayerAttentionType},
    error::{Gemma4Error, Result},
    kernels::{Gemma4Backend, Gemma4Kernels, HISTOGRAM_BYTES, sdpa_split_partial_bytes},
    kv_cache::{CacheToken, KvCache},
    params::{CausalRingSdpaParams, GemmaSampleParams, QNormRopeParams, QkvWriteKvParams},
    vision::{PreparedImage, VisionScratch, VisionTower},
    weights::{AttnProj, BaseQuantMode, Gemma4Layer, Gemma4Weights},
};

/// Chunk size for bounded-scratch $O(N)$ GEMM prefill.
pub const PREFILL_CHUNK_SIZE: usize = 512;

const INITIAL_ROPE_CACHE_POS: usize = 4096;

/// Options controlling how [`Gemma4Backbone`] loads weights onto GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct LoadOptions {
    /// Requested storage precision for BF16 checkpoints (ignored for pre-quantized MLX weights).
    pub quant_mode: BaseQuantMode,
    /// Load `vision_tower` + `embed_vision` when present in `config.json`.
    pub load_vision: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            quant_mode: BaseQuantMode::Bf16,
            load_vision: true,
        }
    }
}

/// GPU sampling configuration for one decode step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Sampling temperature (`<= 0.0` selects fused greedy argmax).
    pub temperature: f32,
    /// Nucleus top-p cutoff in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-k cutoff (`0` disables top-k truncation).
    pub top_k: u32,
    /// Uniform random draw in `[0.0, 1.0)` used when `temperature > 0.0`.
    pub draw: f32,
}

impl SamplingParams {
    /// Deterministic greedy argmax sampling.
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            draw: 0.0,
        }
    }
}

/// Pre-computed GPU RoPE `(cos, sin)` tables grown monotonically on demand.
pub struct RopeCache<B: Backend> {
    /// Current capacity in sequence positions.
    pub capacity: usize,
    /// Sliding-attention cosine table `[capacity, head_dim / 2]` FP32.
    pub sl_cos: B::Buffer,
    /// Sliding-attention sine table `[capacity, head_dim / 2]` FP32.
    pub sl_sin: B::Buffer,
    /// Full-attention cosine table `[capacity, global_head_dim / 2]` FP32.
    pub fl_cos: B::Buffer,
    /// Full-attention sine table `[capacity, global_head_dim / 2]` FP32.
    pub fl_sin: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for RopeCache<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RopeCache")
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> RopeCache<B> {
    /// Alias for [`Self::allocate`], preserved for downstream consumers such as `strands-decider`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn build(dev: &B, tc: &Gemma4TextConfig, max_pos: usize) -> Result<Self> {
        Self::allocate(dev, tc, max_pos)
    }

    /// Allocates and populates RoPE tables up to `capacity` positions.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn allocate(dev: &B, tc: &Gemma4TextConfig, capacity: usize) -> Result<Self> {
        let cap = capacity.max(64);
        let (sl_c, sl_s) = tc.build_rope_tables(LayerAttentionType::SlidingAttention, cap);
        let (fl_c, fl_s) = tc.build_rope_tables(LayerAttentionType::FullAttention, cap);
        Ok(Self {
            capacity: cap,
            sl_cos: dev.device_buffer_from_slice(&sl_c)?,
            sl_sin: dev.device_buffer_from_slice(&sl_s)?,
            fl_cos: dev.device_buffer_from_slice(&fl_c)?,
            fl_sin: dev.device_buffer_from_slice(&fl_s)?,
        })
    }

    /// Ensures the tables hold at least `needed_pos` positions.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4TextConfig,
        needed_pos: usize,
    ) -> Result<()> {
        if needed_pos <= self.capacity {
            return Ok(());
        }
        let next = needed_pos.next_power_of_two().max(self.capacity * 2);
        *self = Self::allocate(dev, tc, next)?;
        Ok(())
    }
}

pub(crate) struct ChunkScratch<B: Backend> {
    pub(crate) hidden: B::Buffer,
    pub(crate) hidden_last: B::Buffer,
    pub(crate) norm: B::Buffer,
    pub(crate) qkv: B::Buffer,
    pub(crate) q: B::Buffer,
    pub(crate) attn_out: B::Buffer,
    pub(crate) o_out: B::Buffer,
    pub(crate) gate_up: B::Buffer,
    pub(crate) ff_mid: B::Buffer,
    pub(crate) ple_tok: Option<B::Buffer>,
    pub(crate) ple_ctx: Option<B::Buffer>,
    pub(crate) ple_layer_major: Option<B::Buffer>,
    pub(crate) ple_last: Option<B::Buffer>,
    pub(crate) ple_gate: Option<B::Buffer>,
    pub(crate) sdpa_partials: B::Buffer,
    pub(crate) last_row_idx_buf: B::Buffer,
}

impl<B: Backend> ChunkScratch<B> {
    fn allocate(dev: &B, tc: &Gemma4TextConfig, cap_chunk: usize) -> Result<Self> {
        let s = cap_chunk.max(1);
        let d = tc.hidden_size;
        let max_hd = tc.head_dim.max(tc.global_head_dim);
        let max_q_dim = tc.num_attention_heads * max_hd;
        let max_qkv_dim = (0..tc.first_kv_shared_layer())
            .map(|l| {
                let (hd, kvh, k_eq_v) = tc.layer_attn_dims(l);
                (tc.num_attention_heads + if k_eq_v { kvh } else { 2 * kvh }) * hd
            })
            .max()
            .unwrap_or(max_q_dim);
        let max_inter = (0..tc.num_hidden_layers)
            .map(|l| tc.layer_intermediate_size(l))
            .max()
            .unwrap_or(tc.intermediate_size);

        let ple_dim = tc.hidden_size_per_layer_input;
        let num_layers = tc.num_hidden_layers;
        let (ple_tok, ple_ctx, ple_layer_major, ple_last, ple_gate) = if ple_dim > 0 {
            let total_ple = s * num_layers * ple_dim * 2;
            (
                Some(dev.alloc_buffer(total_ple, Placement::DeviceUntracked)?),
                Some(dev.alloc_buffer(total_ple, Placement::DeviceUntracked)?),
                Some(dev.alloc_buffer(total_ple, Placement::DeviceUntracked)?),
                Some(dev.alloc_buffer(num_layers * ple_dim * 2, Placement::DeviceUntracked)?),
                Some(dev.alloc_buffer(s * ple_dim * 2, Placement::DeviceUntracked)?),
            )
        } else {
            (None, None, None, None, None)
        };

        Ok(Self {
            hidden: dev.alloc_buffer(s * d * 2, Placement::DeviceUntracked)?,
            hidden_last: dev.alloc_buffer(d * 2, Placement::DeviceUntracked)?,
            norm: dev.alloc_buffer(s * d * 2, Placement::DeviceUntracked)?,
            qkv: dev.alloc_buffer(s * max_qkv_dim * 2, Placement::DeviceUntracked)?,
            q: dev.alloc_buffer(s * max_q_dim * 2, Placement::DeviceUntracked)?,
            attn_out: dev.alloc_buffer(s * max_q_dim * 2, Placement::DeviceUntracked)?,
            o_out: dev.alloc_buffer(s * d * 2, Placement::DeviceUntracked)?,
            gate_up: dev.alloc_buffer(s * 2 * max_inter * 2, Placement::DeviceUntracked)?,
            ff_mid: dev.alloc_buffer(s * max_inter * 2, Placement::DeviceUntracked)?,
            ple_tok,
            ple_ctx,
            ple_layer_major,
            ple_last,
            ple_gate,
            sdpa_partials: dev.alloc_buffer(
                sdpa_split_partial_bytes(tc.num_attention_heads, max_hd),
                Placement::DeviceUntracked,
            )?,
            last_row_idx_buf: dev.alloc_buffer(4, Placement::Host)?,
        })
    }
}

pub(crate) struct ReadoutScratch<B: Backend> {
    decode_id_buf: B::Buffer,
    last_hidden_norm: B::Buffer,
    hidden_host: B::Buffer,
    partial_vals: B::Buffer,
    partial_idxs: B::Buffer,
    token_id_slots: [B::Buffer; 2],
    logits: Option<B::Buffer>,
    histogram: Option<B::Buffer>,
    mask: Option<B::Buffer>,
}

impl<B: Backend> ReadoutScratch<B> {
    fn allocate(dev: &B, hidden_size: usize) -> Result<Self> {
        Ok(Self {
            decode_id_buf: dev.alloc_buffer(4, Placement::Host)?,
            last_hidden_norm: dev.alloc_buffer(hidden_size * 2, Placement::Device)?,
            hidden_host: dev.alloc_buffer(hidden_size * 2, Placement::Host)?,
            partial_vals: dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?,
            partial_idxs: dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?,
            token_id_slots: [
                dev.alloc_buffer(4, Placement::Host)?,
                dev.alloc_buffer(4, Placement::Host)?,
            ],
            logits: None,
            histogram: None,
            mask: None,
        })
    }

    // Masked submissions are synchronous. The scratch lock spans upload through
    // commit_and_wait, so a single reusable buffer suffices for all constrained slots.
    fn prepare_sampling(
        &mut self,
        dev: &B,
        vocab: usize,
        sampling: SamplingParams,
        mask: Option<&[u32]>,
    ) -> Result<()> {
        if let Some(words) = mask {
            validate_mask(words, vocab)?;
            if self.mask.is_none() {
                self.mask = Some(dev.alloc_buffer(size_of_val(words), Placement::Device)?);
            }
            if let Some(buffer) = self.mask.as_mut() {
                dev.write_device_slice(buffer, words)?;
            }
        }
        if sampling.temperature > 0.0 || mask.is_some() {
            self.ensure_sampling_buffers(dev, vocab)?;
        }
        Ok(())
    }

    fn ensure_sampling_buffers(&mut self, dev: &B, vocab_size: usize) -> Result<()> {
        if self.logits.is_none() {
            self.logits = Some(dev.alloc_buffer(vocab_size * 2, Placement::Device)?);
        }
        if self.histogram.is_none() {
            self.histogram = Some(dev.alloc_buffer(HISTOGRAM_BYTES, Placement::Device)?);
        }
        Ok(())
    }
}

pub(crate) struct BackboneScratch<B: Backend> {
    pub(crate) rope: RopeCache<B>,
    pub(crate) chunk: ChunkScratch<B>,
    pub(crate) readout: ReadoutScratch<B>,
    pub(crate) batch_readout: Option<crate::batch_decode::BatchReadoutScratch<B>>,
    vision: Option<VisionScratch<B>>,
}

/// Shared GPU-resident Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) backbone powering both
/// `gemma4-rs` chat/multimodal generation and `clade:RFC-137` streaming duplex.
pub struct Gemma4Backbone<B: Backend> {
    pub(crate) dev: Arc<B>,
    pub(crate) config: Gemma4ModelConfig,
    pub(crate) kernels: Gemma4Kernels<B>,
    tokenizer: Tokenizer,
    pub(crate) weights: Gemma4Weights<B>,
    vision: Option<VisionTower<B>>,
    pub(crate) sl_source_layer: Option<usize>,
    pub(crate) fl_source_layer: Option<usize>,
    memory_bytes: usize,
    _residency: B::Residency,
    pub(crate) scratch: Mutex<BackboneScratch<B>>,
}

impl<B: Backend> std::fmt::Debug for Gemma4Backbone<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4Backbone")
            .field("layers", &self.weights.layers.len())
            .field("hidden_size", &self.config.text.hidden_size)
            .field(
                "sliding_window",
                &self.config.text.effective_sliding_window(),
            )
            .field("has_vision", &self.vision.is_some())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Gemma4Backend> Gemma4Backbone<B> {
    /// Loads a Gemma 4 Dense checkpoint directory onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] if config, tokenizer, weights, or GPU kernels fail to load.
    pub fn load(dev: Arc<B>, model_dir: &Path, options: LoadOptions) -> Result<Self> {
        let config = Gemma4ModelConfig::load_from_dir(model_dir)?;
        let kernels = Gemma4Kernels::load(dev.as_ref())?;
        let loader = tensa_model_kit::ModelWeightLoader::open(Arc::clone(&dev), model_dir)?;
        let repo = loader.repo();
        let raw_bytes = repo.total_payload_bytes();
        let estimated_weight_bytes = match options.quant_mode {
            BaseQuantMode::Q4 { .. } => raw_bytes.saturating_mul(35) / 100,
            BaseQuantMode::Q8 { .. } => raw_bytes.saturating_mul(60) / 100,
            BaseQuantMode::Bf16 => raw_bytes,
        };
        let _load_reservation =
            SafetensorsRepo::preflight_bytes(dev.as_ref(), estimated_weight_bytes, "gemma4")?;

        let mut tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?;
        tokenizer.set_encode_special_tokens(true);

        let weights = Gemma4Weights::load(dev.as_ref(), repo, &config, options.quant_mode)?;
        let vision = if options.load_vision {
            if let Some(vcfg) = &config.vision {
                if repo.contains("model.vision_tower.patch_embedder.input_proj.weight")
                    || repo.contains("vision_tower.patch_embedder.input_proj.weight")
                {
                    Some(VisionTower::load(
                        dev.as_ref(),
                        repo,
                        vcfg,
                        config.text.hidden_size,
                    )?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let tc = &config.text;
        let sl_source_layer = tc.kv_source_layer_for(LayerAttentionType::SlidingAttention);
        let fl_source_layer = tc.kv_source_layer_for(LayerAttentionType::FullAttention);

        let mut memory_bytes = weights.memory_bytes();
        if let Some(vis) = &vision {
            memory_bytes += vis.memory_bytes();
        }

        let mut resident: Vec<&B::Buffer> = Vec::with_capacity(weights.layers.len() * 16 + 32);
        weights.collect_buffers(&mut resident);
        if let Some(vis) = &vision {
            vis.collect_weight_buffers(&mut resident);
        }
        let residency = dev.wire_buffers(&resident)?;

        let rope = RopeCache::allocate(dev.as_ref(), tc, INITIAL_ROPE_CACHE_POS)?;
        let chunk = ChunkScratch::allocate(dev.as_ref(), tc, PREFILL_CHUNK_SIZE)?;
        let readout = ReadoutScratch::allocate(dev.as_ref(), tc.hidden_size)?;

        Ok(Self {
            dev,
            config,
            kernels,
            tokenizer,
            weights,
            vision,
            sl_source_layer,
            fl_source_layer,
            memory_bytes,
            _residency: residency,
            scratch: Mutex::new(BackboneScratch {
                rope,
                chunk,
                readout,
                batch_readout: None,
                vision: None,
            }),
        })
    }

    /// Returns the underlying GPU device handle.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Returns the parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &Gemma4ModelConfig {
        &self.config
    }

    /// Returns the compiled Gemma 4 GPU kernels.
    #[must_use]
    pub const fn kernels(&self) -> &Gemma4Kernels<B> {
        &self.kernels
    }

    /// Returns the loaded HuggingFace tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Returns the GPU-resident text decoder weights.
    #[must_use]
    pub const fn weights(&self) -> &Gemma4Weights<B> {
        &self.weights
    }

    /// Returns the loaded vision tower, if any.
    #[must_use]
    pub const fn vision(&self) -> Option<&VisionTower<B>> {
        self.vision.as_ref()
    }

    /// Returns `true` if the vision tower is loaded and ready for image inputs.
    #[must_use]
    pub const fn supports_images(&self) -> bool {
        self.vision.is_some()
    }

    /// Resident GPU weight footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Allocates a new persistent causal [`KvCache`] compatible with this model.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid bounds or GPU allocation failure.
    pub fn allocate_kv_cache(
        &self,
        init_full_cap: usize,
        max_seq_len: usize,
    ) -> Result<KvCache<B>> {
        KvCache::allocate(
            self.dev.as_ref(),
            &self.config.text,
            init_full_cap,
            max_seq_len,
        )
    }

    /// Runs $O(N)$ chunked GEMM causal prefill appending `token_ids` (and optional `images`, whose
    /// `span_start` indices are relative to `token_ids`) onto `kv`.
    ///
    /// Leaves the post-`final_norm` hidden state of the final token ready in GPU readout scratch
    /// for [`Self::sample_from_last_hidden`] or [`Self::last_hidden_vec`].
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on empty input, missing vision tower, context overflow, or GPU
    /// error.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn prefill_tokens(
        &self,
        kv: &mut KvCache<B>,
        token_ids: &[u32],
        images: &[PreparedImage],
        cache_tokens: &[CacheToken],
    ) -> Result<()> {
        self.prefill_tokens_cancellable(kv, token_ids, images, cache_tokens, None)
    }

    /// Runs $O(N)$ chunked causal prefill while polling an optional cancellation flag between
    /// chunks.
    ///
    /// Commits each completed chunk's metadata to `kv` immediately after GPU completion, and
    /// clears `kv` if a mid-chunk error occurs so partially overwritten ring slots can never
    /// poison future turns.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error::Cancelled`] if `cancel` is triggered before a chunk starts, or
    /// propagates validation / GPU errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn prefill_tokens_cancellable(
        &self,
        kv: &mut KvCache<B>,
        token_ids: &[u32],
        images: &[PreparedImage],
        cache_tokens: &[CacheToken],
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        if token_ids.is_empty() {
            return Err(Gemma4Error::InvalidRequest(
                "prefill token_ids must not be empty".to_owned(),
            ));
        }
        if token_ids.len() != cache_tokens.len() {
            return Err(Gemma4Error::InvalidRequest(
                "token_ids and cache_tokens lengths must match".to_owned(),
            ));
        }
        if !images.is_empty() && self.vision.is_none() {
            return Err(Gemma4Error::InvalidRequest(
                "checkpoint has no loaded vision tower for image inputs".to_owned(),
            ));
        }

        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let base_pos = kv.seq_len();
        let final_pos = base_pos
            .checked_add(token_ids.len())
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        kv.ensure_full_capacity(dev, &self.kernels, final_pos)?;

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, final_pos)?;

        // Encode all images once up front into compact `[num_soft_tokens, D]` device buffers so
        // images can freely sit anywhere in the prompt (even across 512-token chunk boundaries).
        let encoded_images: Vec<(usize, usize, B::Buffer)> = if !images.is_empty() {
            let Some(vis) = &self.vision else {
                return Err(Gemma4Error::InvalidRequest(
                    "checkpoint has no loaded vision tower".to_owned(),
                ));
            };
            let max_p = images
                .iter()
                .map(|im| im.patch_w.saturating_mul(im.patch_h))
                .max()
                .unwrap_or(2520);
            match sc.vision.as_mut() {
                Some(vs) => vs.ensure_capacity(dev, vis.config(), max_p)?,
                None => {
                    sc.vision = Some(VisionScratch::allocate(dev, vis.config(), max_p.max(2520))?);
                }
            }
            let Some(vs) = sc.vision.as_ref() else {
                return Err(Gemma4Error::Config("vision scratch unavailable".to_owned()));
            };
            let mut out = Vec::with_capacity(images.len());
            for img in images {
                let pbuf = dev.device_buffer_from_slice(&img.patches_bf16)?;
                let emb_bytes = img
                    .num_soft_tokens
                    .checked_mul(d)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| Gemma4Error::InvalidRequest("image embed overflow".into()))?
                    .max(64);
                let emb_buf = dev.alloc_buffer(emb_bytes, Placement::Device)?;
                let mut vbatch = dev.begin_batch()?;
                vis.encode_image(
                    &self.kernels,
                    &mut vbatch,
                    vs,
                    pbuf.view(),
                    img.patch_w,
                    img.patch_h,
                    emb_buf.view(),
                )?;
                vbatch.commit_and_wait()?;
                out.push((img.span_start, img.num_soft_tokens, emb_buf));
            }
            out
        } else {
            Vec::new()
        };

        let img_tok = self.config.image_token_id;
        let pad_tok = tc.pad_token_id;
        let total = token_ids.len();
        let mut offset = 0_usize;

        while offset < total {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(Gemma4Error::Cancelled);
            }
            let chunk_len = PREFILL_CHUNK_SIZE.min(total - offset);
            let is_last_chunk = offset + chunk_len == total;
            let chunk_start_pos = base_pos + offset;
            let chunk_slice = &token_ids[offset..offset + chunk_len];

            let mut clean_ids = Vec::with_capacity(chunk_len);
            for &id in chunk_slice {
                clean_ids.push(if !images.is_empty() && id == img_tok {
                    pad_tok
                } else {
                    id
                });
            }
            let ids_buf = dev.device_buffer_from_slice(&clean_ids)?;

            let BackboneScratch {
                rope,
                chunk: ts,
                readout,
                ..
            } = &mut *sc;

            let chunk_res: Result<()> = (|| {
                let mut batch = dev.begin_batch()?;
                self.kernels.embed_weight_scaled(
                    &mut batch,
                    ids_buf.view(),
                    &self.weights.embed_tokens,
                    ts.hidden.view(),
                    chunk_len as u32,
                    d as u32,
                    tc.vocab_size as u32,
                    (d as f32).sqrt(),
                )?;
                batch.barrier()?;

                // Scatter any overlapping vision soft tokens into `ts.hidden`.
                let mut scattered_any = false;
                for (span_start, num_soft, emb_buf) in &encoded_images {
                    let span_end = span_start.saturating_add(*num_soft);
                    let ov_start = offset.max(*span_start);
                    let ov_end = (offset + chunk_len).min(span_end);
                    if ov_start < ov_end {
                        let count = ov_end - ov_start;
                        let src_row = ov_start - *span_start;
                        let dst_row = ov_start - offset;
                        let src_off = src_row.saturating_mul(d).saturating_mul(2);
                        let src_bytes = count.saturating_mul(d).saturating_mul(2);
                        self.kernels.scatter_rows(
                            &mut batch,
                            emb_buf.slice(src_off, src_bytes.max(64))?,
                            ts.hidden.view(),
                            count as u32,
                            d as u32,
                            dst_row as u32,
                        )?;
                        scattered_any = true;
                    }
                }
                if scattered_any {
                    batch.barrier()?;
                }

                self.encode_ple_and_layers(
                    &mut batch,
                    rope,
                    ts,
                    readout,
                    kv,
                    Some(ids_buf.view()),
                    chunk_len,
                    chunk_start_pos,
                    is_last_chunk,
                )?;

                batch.commit_and_wait()?;
                Ok(())
            })();

            if let Err(err) = chunk_res {
                kv.clear();
                return Err(err);
            }
            kv.commit_tokens(&cache_tokens[offset..offset + chunk_len]);
            offset += chunk_len;
        }

        Ok(())
    }

    /// Appends pre-computed external BF16 embeddings (`[count, hidden_size]`, e.g. audio soft
    /// tokens from `clade:RFC-137`) onto `kv` using chunked causal prefill.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on empty input, mismatched buffer size, or GPU error.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prefill_embeds(
        &self,
        kv: &mut KvCache<B>,
        embeds_bf16: B::View<'_>,
        count: usize,
        cache_tokens: &[CacheToken],
    ) -> Result<()> {
        if count == 0 || count != cache_tokens.len() {
            return Err(Gemma4Error::InvalidRequest(
                "prefill_embeds requires positive count matching cache_tokens".to_owned(),
            ));
        }
        let d = self.config.text.hidden_size;
        let need_bytes = count
            .checked_mul(d)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Gemma4Error::InvalidRequest("embeds byte overflow".to_owned()))?;
        if embeds_bf16.len_bytes() < need_bytes {
            return Err(Gemma4Error::InvalidRequest(
                "embeds_bf16 buffer smaller than count * hidden_size * 2".to_owned(),
            ));
        }
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let base_pos = kv.seq_len();
        let final_pos = base_pos
            .checked_add(count)
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        kv.ensure_full_capacity(dev, &self.kernels, final_pos)?;

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, final_pos)?;

        let pad_ids = vec![tc.pad_token_id; PREFILL_CHUNK_SIZE.min(count)];
        let pad_buf = dev.device_buffer_from_slice(&pad_ids)?;

        let mut offset = 0_usize;
        while offset < count {
            let chunk_len = PREFILL_CHUNK_SIZE.min(count - offset);
            let is_last_chunk = offset + chunk_len == count;
            let chunk_start_pos = base_pos + offset;

            let BackboneScratch {
                rope,
                chunk: ts,
                readout,
                ..
            } = &mut *sc;

            let chunk_res: Result<()> = (|| {
                let mut batch = dev.begin_batch()?;
                let src_off = offset.saturating_mul(d).saturating_mul(2);
                let src_bytes = chunk_len.saturating_mul(d).saturating_mul(2);
                self.kernels.scatter_rows(
                    &mut batch,
                    embeds_bf16.subslice(src_off, src_bytes.max(64))?,
                    ts.hidden.view(),
                    chunk_len as u32,
                    d as u32,
                    0,
                )?;
                batch.barrier()?;

                self.encode_ple_and_layers(
                    &mut batch,
                    rope,
                    ts,
                    readout,
                    kv,
                    Some(pad_buf.slice(0, (chunk_len * 4).max(4))?),
                    chunk_len,
                    chunk_start_pos,
                    is_last_chunk,
                )?;

                batch.commit_and_wait()?;
                Ok(())
            })();

            if let Err(err) = chunk_res {
                kv.clear();
                return Err(err);
            }
            kv.commit_tokens(&cache_tokens[offset..offset + chunk_len]);
            offset += chunk_len;
        }

        Ok(())
    }

    /// Runs a single-token causal decode step (`M == 1`) appending `token_id` onto `kv` and
    /// immediately sampling the next token ID on GPU inside one command batch.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on KV overflow or GPU execution failure.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn decode_step(
        &self,
        kv: &mut KvCache<B>,
        token_id: u32,
        sampling: SamplingParams,
    ) -> Result<u32> {
        self.decode_step_masked(kv, token_id, sampling, None)
    }

    /// As [`Self::decode_step`], with an optional original-ID allow mask.
    /// # Errors
    /// Rejects empty or incorrectly sized masks and propagates GPU failures.
    pub fn decode_step_masked(
        &self,
        kv: &mut KvCache<B>,
        token_id: u32,
        sampling: SamplingParams,
        mask: Option<&[u32]>,
    ) -> Result<u32> {
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let pos = kv.seq_len();
        let next_len = pos
            .checked_add(1)
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        kv.ensure_full_capacity(dev, &self.kernels, next_len)?;

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, next_len)?;
        sc.readout
            .prepare_sampling(dev, tc.vocab_size, sampling, mask)?;

        let BackboneScratch {
            rope,
            chunk: ts,
            readout,
            ..
        } = &mut *sc;

        dev.write_device_slice(&mut readout.decode_id_buf, &[token_id])?;

        let mut batch = dev.begin_concurrent_batch(true)?;
        self.encode_single_decode_step(
            &mut batch,
            rope,
            ts,
            readout,
            kv,
            readout.decode_id_buf.view(),
            readout.token_id_slots[0].view(),
            pos,
            sampling,
            mask.is_some(),
        )?;
        batch.commit_and_wait()?;

        kv.commit_tokens(&[CacheToken::Text(token_id)]);
        Ok(readout.token_id_slots[0].read_scalar::<u32>(0)?)
    }

    /// Ensures KV full-attention and RoPE caches can hold at least `needed_len` tokens without
    /// reallocating mid-pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on context overflow or GPU allocation failure.
    pub fn ensure_decode_capacity(&self, kv: &mut KvCache<B>, needed_len: usize) -> Result<()> {
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        kv.ensure_full_capacity(dev, &self.kernels, needed_len)?;
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, needed_len)?;
        Ok(())
    }

    /// Returns `true` when `needed_len` fits inside both `kv` and `rope` without reallocation,
    /// allowing an async chained decode step to be queued safely while a prior step is in flight.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] if the internal scratch mutex is poisoned.
    pub fn has_decode_capacity(&self, kv: &KvCache<B>, needed_len: usize) -> Result<bool> {
        if needed_len > kv.full_capacity() {
            return Ok(false);
        }
        let sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        Ok(needed_len <= sc.rope.capacity)
    }

    /// Launches an asynchronous single-token decode step at position `pos` that reads its input
    /// token ID directly from GPU `token_id_slots[in_slot]` (written by the previous step) and
    /// writes the next sampled token ID into `token_id_slots[out_slot]`.
    ///
    /// Caller must ensure `has_decode_capacity(kv, pos + 1)` is `true` before calling while a
    /// previous GPU batch is still executing, and must commit the token to `kv` after waiting.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid slot index, capacity overflow, or GPU encoding error.
    pub fn decode_step_async_from_slot(
        &self,
        kv: &KvCache<B>,
        pos: usize,
        in_slot: usize,
        out_slot: usize,
        sampling: SamplingParams,
    ) -> Result<<B::Batch as CommandList>::Pending> {
        if in_slot >= 2 || out_slot >= 2 {
            return Err(Gemma4Error::InvalidRequest(
                "decode slot index must be 0 or 1".to_owned(),
            ));
        }
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let next_len = pos
            .checked_add(1)
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        if next_len > kv.full_capacity() {
            return Err(Gemma4Error::InvalidRequest(
                "KV cache capacity insufficient for async decode step".to_owned(),
            ));
        }

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        if next_len > sc.rope.capacity {
            return Err(Gemma4Error::InvalidRequest(
                "RoPE cache capacity insufficient for async decode step".to_owned(),
            ));
        }
        if sampling.temperature > 0.0 {
            sc.readout.ensure_sampling_buffers(dev, tc.vocab_size)?;
        }

        let BackboneScratch {
            rope,
            chunk: ts,
            readout,
            ..
        } = &mut *sc;

        let mut batch = dev.begin_concurrent_batch(true)?;
        self.encode_single_decode_step(
            &mut batch,
            rope,
            ts,
            readout,
            kv,
            readout.token_id_slots[in_slot].view(),
            readout.token_id_slots[out_slot].view(),
            pos,
            sampling,
            false,
        )?;
        Ok(batch.commit_async())
    }

    /// Launches an asynchronous single-token decode step at position `pos` for an explicit host
    /// `token_id`, writing the next sampled token ID into `token_id_slots[out_slot]`.
    ///
    /// Designed for continuous-batching actors executing overlapped solo (`B == 1`) decode where
    /// the prior step may have come from either a solo or batched round. Caller must ensure
    /// `ensure_decode_capacity(kv, pos + 1)` succeeded beforehand and must call
    /// [`Self::finish_decode_async_slot`] before mutating or reusing `kv`.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid slot index, capacity overflow, or GPU encoding error.
    pub fn decode_step_async_from_id(
        &self,
        kv: &KvCache<B>,
        pos: usize,
        token_id: u32,
        out_slot: usize,
        sampling: SamplingParams,
    ) -> Result<<B::Batch as CommandList>::Pending> {
        if out_slot >= 2 {
            return Err(Gemma4Error::InvalidRequest(
                "decode slot index must be 0 or 1".to_owned(),
            ));
        }
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let next_len = pos
            .checked_add(1)
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        if next_len > kv.full_capacity() {
            return Err(Gemma4Error::InvalidRequest(
                "KV cache capacity insufficient for async decode step".to_owned(),
            ));
        }

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        if next_len > sc.rope.capacity {
            return Err(Gemma4Error::InvalidRequest(
                "RoPE cache capacity insufficient for async decode step".to_owned(),
            ));
        }
        if sampling.temperature > 0.0 {
            sc.readout.ensure_sampling_buffers(dev, tc.vocab_size)?;
        }

        let BackboneScratch {
            rope,
            chunk: ts,
            readout,
            ..
        } = &mut *sc;

        dev.write_device_slice(&mut readout.decode_id_buf, &[token_id])?;

        let mut batch = dev.begin_concurrent_batch(true)?;
        self.encode_single_decode_step(
            &mut batch,
            rope,
            ts,
            readout,
            kv,
            readout.decode_id_buf.view(),
            readout.token_id_slots[out_slot].view(),
            pos,
            sampling,
            false,
        )?;
        Ok(batch.commit_async())
    }

    /// Awaits an in-flight asynchronous decode step returned by
    /// [`Self::decode_step_async_from_id`] or [`Self::decode_step_async_from_slot`] and reads
    /// back the sampled token ID from `token_id_slots[slot]`.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or host-readback errors.
    pub fn finish_decode_async_slot(
        &self,
        pending: <B::Batch as CommandList>::Pending,
        slot: usize,
    ) -> Result<u32> {
        pending.wait()?;
        self.read_sampled_slot(slot)
    }

    /// Reads the sampled token ID from `token_id_slots[slot]` after the corresponding pending
    /// GPU batch has completed.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid slot index or host-readback error.
    pub fn read_sampled_slot(&self, slot: usize) -> Result<u32> {
        if slot >= 2 {
            return Err(Gemma4Error::InvalidRequest(
                "decode slot index must be 0 or 1".to_owned(),
            ));
        }
        let sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        Ok(sc.readout.token_id_slots[slot].read_scalar::<u32>(0)?)
    }

    /// Samples the next token ID directly on GPU from the post-`final_norm` hidden state produced
    /// by the most recent [`Self::prefill_tokens`], [`Self::prefill_embeds`], or
    /// [`Self::decode_step`], writing the result into `token_id_slots[out_slot]`.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn sample_from_last_hidden_into_slot(
        &self,
        out_slot: usize,
        sampling: SamplingParams,
    ) -> Result<u32> {
        self.sample_from_last_hidden_into_slot_masked(out_slot, sampling, None)
    }

    /// As [`Self::sample_from_last_hidden_into_slot`], with an optional original-ID allow mask.
    /// # Errors
    /// Rejects empty or incorrectly sized masks and propagates GPU failures.
    pub fn sample_from_last_hidden_into_slot_masked(
        &self,
        out_slot: usize,
        sampling: SamplingParams,
        mask: Option<&[u32]>,
    ) -> Result<u32> {
        if out_slot >= 2 {
            return Err(Gemma4Error::InvalidRequest(
                "decode slot index must be 0 or 1".to_owned(),
            ));
        }
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.readout
            .prepare_sampling(dev, tc.vocab_size, sampling, mask)?;
        let mut batch = dev.begin_concurrent_batch(true)?;
        self.encode_readout_sample(
            &mut batch,
            &sc.readout,
            sc.readout.token_id_slots[out_slot].view(),
            sampling,
            mask.is_some(),
        )?;
        batch.commit_and_wait()?;
        Ok(sc.readout.token_id_slots[out_slot].read_scalar::<u32>(0)?)
    }

    /// Samples the next token ID directly on GPU from the post-`final_norm` hidden state produced
    /// by the most recent [`Self::prefill_tokens`], [`Self::prefill_embeds`], or
    /// [`Self::decode_step`].
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn sample_from_last_hidden(&self, sampling: SamplingParams) -> Result<u32> {
        self.sample_from_last_hidden_into_slot(0, sampling)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    fn encode_single_decode_step(
        &self,
        batch: &mut B::Batch,
        rope: &RopeCache<B>,
        ts: &mut ChunkScratch<B>,
        readout: &ReadoutScratch<B>,
        kv: &KvCache<B>,
        in_tok_view: B::View<'_>,
        out_tok_view: B::View<'_>,
        pos: usize,
        sampling: SamplingParams,
        masked: bool,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let ple_dim = tc.hidden_size_per_layer_input;

        // Overlap `embed_tokens` and `embed_tokens_per_layer` concurrently (both only read
        // `in_tok_view` and write disjoint buffers).
        self.kernels.embed_weight_scaled(
            batch,
            B::reborrow(in_tok_view),
            &self.weights.embed_tokens,
            ts.hidden.view(),
            1,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        let preloaded_ple_tok =
            if let (Some(ple_w), Some(tok_ple)) = (&self.weights.ple, ts.ple_tok.as_ref()) {
                self.kernels.embed_weight_scaled(
                    batch,
                    in_tok_view,
                    &ple_w.embed_tokens_per_layer,
                    tok_ple.view(),
                    1,
                    (num_layers * ple_dim) as u32,
                    tc.vocab_size_per_layer_input as u32,
                    (ple_dim as f32).sqrt(),
                )?;
                true
            } else {
                false
            };
        batch.barrier()?;

        self.encode_ple_and_layers_inner(
            batch,
            rope,
            ts,
            readout,
            kv,
            None,
            preloaded_ple_tok,
            1,
            pos,
            true,
            None,
        )?;

        self.encode_readout_sample(batch, readout, out_tok_view, sampling, masked)
    }

    /// Reads the post-`final_norm` hidden vector `[hidden_size]` of the last processed token back
    /// to host memory (used for parity checks, probes, and `clade:RFC-137` turn detection).
    ///
    /// # Errors
    ///
    /// Propagates GPU copy errors.
    pub fn last_hidden_vec(&self) -> Result<Vec<bf16>> {
        let dev = self.dev.as_ref();
        let d = self.config.text.hidden_size;
        let sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        let mut batch = dev.begin_batch()?;
        self.kernels.scatter_rows(
            &mut batch,
            sc.readout.last_hidden_norm.view(),
            sc.readout.hidden_host.view(),
            1,
            d as u32,
            0,
        )?;
        batch.commit_and_wait()?;
        let bytes = &sc.readout.hidden_host.as_bytes()?[..d * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect())
    }

    /// Runs causal teacher-forced forward over every position in `token_ids` and returns exact
    /// temperature-scaled Top-K `(ids, logprobs)` flattened row-major `[S * top_k]`.
    ///
    /// Applies `final_logit_softcapping` when configured, computes exact
    /// `log_softmax(logits / temperature)` (`<= 0.0`, so `sum_k exp(logprob_k) <= 1.0`), and
    /// reuses `kv` across calls (clearing `kv` at start).
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error::InvalidRequest`] on empty input or invalid `top_k`/`temperature`, or
    /// propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn prefill_topk_logprobs(
        &self,
        kv: &mut KvCache<B>,
        token_ids: &[u32],
        top_k: usize,
        temperature: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if token_ids.is_empty() {
            return Err(Gemma4Error::InvalidRequest(
                "prefill_topk_logprobs requires non-empty token_ids".to_owned(),
            ));
        }
        if top_k == 0 {
            return Err(Gemma4Error::InvalidRequest(
                "prefill_topk_logprobs requires top_k >= 1".to_owned(),
            ));
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(Gemma4Error::InvalidRequest(format!(
                "prefill_topk_logprobs requires finite temperature > 0, got {temperature}"
            )));
        }

        kv.clear();
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let vocab = tc.vocab_size;
        let num_layers = tc.num_hidden_layers;
        let ple_dim = tc.hidden_size_per_layer_input;
        let softcap = if tc.final_logit_softcapping.is_finite() && tc.final_logit_softcapping > 0.0
        {
            tc.final_logit_softcapping
        } else {
            0.0
        };

        kv.ensure_full_capacity(dev, &self.kernels, token_ids.len())?;
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, token_ids.len())?;
        sc.readout.ensure_sampling_buffers(dev, vocab)?;

        let BackboneScratch {
            rope,
            chunk: ts,
            readout,
            ..
        } = &mut *sc;

        let lm_head = self.weights.readout_weight();
        let mut raw_logits = vec![0_u8; vocab * 2];
        let mut all_ids = Vec::with_capacity(token_ids.len().saturating_mul(top_k));
        let mut all_lps = Vec::with_capacity(token_ids.len().saturating_mul(top_k));

        for (pos, &tok_id) in token_ids.iter().enumerate() {
            let clamped = tok_id.min((vocab.saturating_sub(1)) as u32);
            dev.write_device_slice(&mut readout.decode_id_buf, &[clamped])?;

            let mut batch = dev.begin_concurrent_batch(true)?;
            self.kernels.embed_weight_scaled(
                &mut batch,
                readout.decode_id_buf.view(),
                &self.weights.embed_tokens,
                ts.hidden.view(),
                1,
                d as u32,
                vocab as u32,
                (d as f32).sqrt(),
            )?;
            let preloaded_ple_tok =
                if let (Some(ple_w), Some(tok_ple)) = (&self.weights.ple, ts.ple_tok.as_ref()) {
                    self.kernels.embed_weight_scaled(
                        &mut batch,
                        readout.decode_id_buf.view(),
                        &ple_w.embed_tokens_per_layer,
                        tok_ple.view(),
                        1,
                        (num_layers * ple_dim) as u32,
                        tc.vocab_size_per_layer_input as u32,
                        (ple_dim as f32).sqrt(),
                    )?;
                    true
                } else {
                    false
                };
            batch.barrier()?;

            self.encode_ple_and_layers_inner(
                &mut batch,
                rope,
                ts,
                readout,
                kv,
                None,
                preloaded_ple_tok,
                1,
                pos,
                true,
                None,
            )?;

            let logits_buf = readout
                .logits
                .as_ref()
                .ok_or_else(|| Gemma4Error::Config("logits buffer not initialized".to_owned()))?;
            self.kernels.linear_weight_fwd(
                &mut batch,
                readout.last_hidden_norm.view(),
                lm_head,
                logits_buf.view(),
                1,
                vocab as u32,
                d as u32,
            )?;
            batch.commit_and_wait()?;

            kv.commit_tokens(&[CacheToken::Text(clamped)]);
            dev.read_device_bytes_at(logits_buf, 0, &mut raw_logits)?;
            gemma4_extract_bf16_row_topk_logprobs(
                &raw_logits,
                top_k,
                temperature,
                softcap,
                &mut all_ids,
                &mut all_lps,
            );
        }

        Ok((all_ids, all_lps))
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    fn encode_ple_and_layers(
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

    #[allow(clippy::cast_possible_truncation)]
    fn encode_readout_sample(
        &self,
        batch: &mut B::Batch,
        readout: &ReadoutScratch<B>,
        out_tok_view: B::View<'_>,
        sampling: SamplingParams,
        masked: bool,
    ) -> Result<()> {
        let tc = &self.config.text;
        let vocab = u32::try_from(tc.vocab_size)
            .map_err(|_| Gemma4Error::InvalidRequest("vocabulary size exceeds u32".to_owned()))?;
        let d = tc.hidden_size as u32;
        let lm_head = self.weights.readout_weight();

        if sampling.temperature <= 0.0 {
            if !masked {
                self.kernels.lm_head_argmax(
                    batch,
                    readout.last_hidden_norm.view(),
                    lm_head,
                    readout.partial_vals.view(),
                    readout.partial_idxs.view(),
                    out_tok_view,
                    vocab,
                    d,
                )?;
                return Ok(());
            } else if self.kernels.has_masked_lm_head_argmax(lm_head)
                && let Some(mask) = readout.mask.as_ref()
            {
                self.kernels.lm_head_argmax_masked(
                    batch,
                    readout.last_hidden_norm.view(),
                    lm_head,
                    mask.view(),
                    readout.partial_vals.view(),
                    readout.partial_idxs.view(),
                    out_tok_view,
                    vocab,
                    d,
                )?;
                return Ok(());
            }
        }

        let Some(logits_buf) = readout.logits.as_ref() else {
            return Err(Gemma4Error::Config(
                "sampling logits buffer not initialized".to_owned(),
            ));
        };
        let Some(hist_buf) = readout.histogram.as_ref() else {
            return Err(Gemma4Error::Config(
                "sampling histogram buffer not initialized".to_owned(),
            ));
        };

        // Overlap histogram clear with LM-head matvec inside the concurrent encoder.
        self.kernels.clear_histogram(batch, hist_buf.view())?;
        self.kernels.linear_weight_fwd(
            batch,
            readout.last_hidden_norm.view(),
            lm_head,
            logits_buf.view(),
            1,
            vocab,
            d,
        )?;
        batch.barrier()?;

        let top_k = if sampling.top_k == 0 {
            vocab
        } else {
            sampling.top_k.min(vocab)
        };
        let softcap = if tc.final_logit_softcapping.is_finite() && tc.final_logit_softcapping > 0.0
        {
            tc.final_logit_softcapping
        } else {
            0.0
        };
        let mut params = GemmaSampleParams {
            vocab,
            top_k,
            softcap,
            inv_temp: sampling.temperature.max(f32::EPSILON).recip(),
            top_p: sampling.top_p.clamp(0.0, 1.0),
            draw: sampling.draw.clamp(0.0, 1.0 - f32::EPSILON),
            _pad0: 0,
            _pad1: 0,
        };
        if masked {
            let mask = readout
                .mask
                .as_ref()
                .ok_or_else(|| Gemma4Error::Config("missing token mask".into()))?;
            self.kernels
                .mask_logits(batch, logits_buf.view(), mask.view(), params)?;
            batch.barrier()?;
            if sampling.temperature <= 0.0 {
                // Skip softcapping for greedy top-1 so distinct BF16 logits never collapse
                // into the same bin under tanh saturation.
                params.softcap = 0.0;
                params.top_k = 1;
                params.inv_temp = 1.0;
            }
        }
        self.kernels.sample_histogram_precleared(
            batch,
            logits_buf.view(),
            hist_buf.view(),
            out_tok_view,
            params,
        )?;
        Ok(())
    }
}

fn gemma4_extract_bf16_row_topk_logprobs(
    row_bytes: &[u8],
    top_k: usize,
    temperature: f32,
    softcap: f32,
    out_ids: &mut Vec<u32>,
    out_lps: &mut Vec<f32>,
) {
    let chunks = row_bytes.as_chunks::<2>().0;
    let inv_t = 1.0_f32 / temperature;
    let k = top_k.min(chunks.len());
    let mut row_max = f32::NEG_INFINITY;
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;

    let decode_scaled = |b: [u8; 2]| -> f32 {
        let mut z = bf16::from_le_bytes(b).to_f32();
        if softcap > 0.0 {
            z = (z / softcap).tanh() * softcap;
        }
        z * inv_t
    };

    for (idx, &b) in chunks.iter().enumerate() {
        let v = decode_scaled(b);
        if v > row_max {
            row_max = v;
        }
        if top.len() < k {
            top.push((v, idx as u32));
            if top.len() == k {
                top.sort_by(|a, b| b.0.total_cmp(&a.0));
                min_top = top[k - 1].0;
            }
        } else if v > min_top {
            let pos = top.partition_point(|&(x, _)| x >= v);
            if pos < k {
                top.insert(pos, (v, idx as u32));
                top.truncate(k);
                min_top = top[k - 1].0;
            }
        }
    }
    if top.len() < k {
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
    }

    let mut sum_exp = 0.0_f64;
    for &b in chunks {
        let v = decode_scaled(b);
        sum_exp += f64::from(v - row_max).exp();
    }
    let lse = f64::from(row_max) + sum_exp.max(1e-30).ln();

    for &(v, id) in &top {
        out_ids.push(id);
        out_lps.push((f64::from(v) - lse).min(0.0) as f32);
    }
    for _ in top.len()..top_k {
        out_ids.push(u32::MAX);
        out_lps.push(-1e9_f32);
    }
}

fn validate_mask(words: &[u32], vocab: usize) -> Result<()> {
    if words.len() != vocab.div_ceil(32) {
        return Err(Gemma4Error::InvalidRequest(
            "token mask width mismatch".into(),
        ));
    }
    if !words
        .iter()
        .enumerate()
        .any(|(i, w)| i * 32 + (w.trailing_zeros() as usize) < vocab && *w != 0)
    {
        return Err(Gemma4Error::InvalidRequest("empty token mask".into()));
    }
    Ok(())
}

#[cfg(test)]
mod mask_tests {
    use super::validate_mask;

    #[test]
    fn test_should_reject_empty_short_and_padding_only_masks() {
        assert!(validate_mask(&[0, 0], 33).is_err());
        assert!(validate_mask(&[1], 33).is_err());
        assert!(validate_mask(&[0, 2], 33).is_err());
        assert!(validate_mask(&[0, 1], 33).is_ok());
    }
}
