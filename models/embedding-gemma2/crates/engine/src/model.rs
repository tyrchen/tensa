//! Native Metal 4 / CUDA `EmbeddingGemma 2` multimodal bidirectional embedding engine
//! (`clade:DES-512`).

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_gemma4_backbone::{
    Gemma4Backend, Gemma4Error, Gemma4Kernels, LayerAttentionType, PreparedImage, VisionScratch,
    decode_and_prepare_image,
    params::{BidirWindowSdpaParams, QkvNormRopeSplitParams},
};
use tensa_model_kit::{ModelKitError, ModelWeightLoader};
use tokenizers::Tokenizer;

use crate::{
    config::{EmbeddingGemma2Config, EmbeddingGemma2TextConfig},
    error::{EmbeddingGemma2Error, Result},
    weights::EmbeddingGemma2Weights,
};

/// Maximum sequence length supported per embedding item (`google/embeddinggemma-2` context window).
pub const MAX_SEQ_LEN: usize = 8192;

const INITIAL_ROPE_CACHE_POS: usize = 1024;

/// Options controlling how [`EmbeddingGemma2Model`] loads weights onto GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct EmbedLoadOptions {
    /// Load `vision_tower` + `embed_vision` when present in the checkpoint (default: `true`).
    pub load_vision: bool,
}

impl Default for EmbedLoadOptions {
    fn default() -> Self {
        Self { load_vision: true }
    }
}

/// One multimodal part inside [`EmbedInput::Multimodal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbedPart {
    /// Plain UTF-8 text segment.
    Text(String),
    /// Base64-encoded image payload (raw base64 or `data:image/*;base64,...` data URI).
    ImageBase64(String),
}

/// Single item to encode into a dense embedding vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbedInput {
    /// Plain UTF-8 text string.
    Text(String),
    /// Pre-tokenized token IDs (bypassing tokenizer and task prompt formatting).
    Tokens(Vec<u32>),
    /// Ordered sequence of text and/or image segments mapped into the shared 768-d vector space.
    Multimodal(Vec<EmbedPart>),
}

/// Per-request options controlling embedding dimensionality, normalization, and task prompting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedOptions {
    /// Optional Matryoshka (MRL) output dimension truncation in `1..=embedding_dim`
    /// (recommended values: `768`, `512`, `256`, `128`). Truncation is applied before L2
    /// normalization.
    pub dimensions: Option<usize>,
    /// Whether to apply L2 normalization to each returned embedding (default: `true`).
    pub normalize: bool,
    /// Optional SentenceTransformers task prompt alias (e.g. `"query"`, `"document"`,
    /// `"Retrieval-query"`, `"Retrieval-document"`, `"STS"`, `"Classification"`).
    pub task: Option<String>,
    /// Optional document title (formats `"title: {title} | text: {text}"` for document indexing).
    pub title: Option<String>,
}

impl Default for EmbedOptions {
    fn default() -> Self {
        Self {
            dimensions: None,
            normalize: true,
            task: None,
            title: None,
        }
    }
}

/// Batch output produced by [`EmbeddingGemma2Model::embed_batch`].
#[derive(Debug, Clone)]
pub struct EmbedBatchOutput {
    /// Dense FP32 vectors, one per input item, each of length [`Self::dimensions`].
    pub embeddings: Vec<Vec<f32>>,
    /// Total input tokens processed across all items in the batch (including vision soft tokens).
    pub prompt_tokens: usize,
    /// Output dimensionality of every vector in [`Self::embeddings`].
    pub dimensions: usize,
}

struct EmbedRopeCache<B: Backend> {
    capacity: usize,
    sl_head_dim: usize,
    fl_head_dim: usize,
    sl_cos: B::Buffer,
    sl_sin: B::Buffer,
    fl_cos: B::Buffer,
    fl_sin: B::Buffer,
}

impl<B: Backend> EmbedRopeCache<B> {
    fn allocate(dev: &B, tc: &EmbeddingGemma2TextConfig, capacity: usize) -> Result<Self> {
        let cap = capacity.max(64);
        let sl_head_dim = tc.head_dim;
        let fl_head_dim = (0..tc.num_hidden_layers)
            .find(|&l| tc.layer_type(l) == LayerAttentionType::FullAttention)
            .map_or(tc.head_dim, |l| tc.layer_head_dim(l));
        let (sl_c, sl_s) =
            tc.build_rope_tables(LayerAttentionType::SlidingAttention, sl_head_dim, cap);
        let (fl_c, fl_s) =
            tc.build_rope_tables(LayerAttentionType::FullAttention, fl_head_dim, cap);
        Ok(Self {
            capacity: cap,
            sl_head_dim,
            fl_head_dim,
            sl_cos: dev.device_buffer_from_slice(&sl_c)?,
            sl_sin: dev.device_buffer_from_slice(&sl_s)?,
            fl_cos: dev.device_buffer_from_slice(&fl_c)?,
            fl_sin: dev.device_buffer_from_slice(&fl_s)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &EmbeddingGemma2TextConfig,
        needed: usize,
    ) -> Result<()> {
        if needed <= self.capacity {
            return Ok(());
        }
        let next = needed.next_power_of_two().max(self.capacity * 2);
        *self = Self::allocate(dev, tc, next)?;
        Ok(())
    }
}

struct EncoderScratch<B: Backend> {
    cap_seq: usize,
    token_ids: B::Buffer,
    pos_ids: B::Buffer,
    hidden: B::Buffer,
    norm: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    o_out: B::Buffer,
    gate_up: B::Buffer,
    ff_mid: B::Buffer,
    ple_ctx: B::Buffer,
    ple_layer_major: B::Buffer,
    ple_gate: B::Buffer,
    ple_mid: B::Buffer,
    embed_out_host: B::Buffer,
    vision_embeds: Option<B::Buffer>,
    vision_scratch: Option<VisionScratch<B>>,
    rope: EmbedRopeCache<B>,
}

impl<B: Backend> EncoderScratch<B> {
    fn allocate(
        dev: &B,
        cfg: &EmbeddingGemma2Config,
        has_vision: bool,
        cap_seq: usize,
    ) -> Result<Self> {
        let tc = &cfg.text_config;
        let cap = cap_seq.max(64);
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let ple_dim = tc.hidden_size_per_layer_input.max(1);
        let max_hd = tc.max_head_dim();
        let max_kvh = tc.max_kv_heads();
        let max_q_dim = tc.num_attention_heads * max_hd;
        let max_kv_dim = max_kvh * max_hd;
        let max_qkv_dim = (0..num_layers)
            .map(|l| (tc.num_attention_heads + 2 * tc.layer_kv_heads(l)) * tc.layer_head_dim(l))
            .max()
            .unwrap_or(max_q_dim + 2 * max_kv_dim);

        let vision_embeds = if has_vision {
            let max_soft = cfg.vision_soft_tokens_per_image.max(280);
            Some(dev.alloc_buffer(max_soft * d * 2, Placement::Device)?)
        } else {
            None
        };
        let vision_scratch = if has_vision && let Some(ref vcfg) = cfg.vision_config {
            let max_patches = cfg.vision_soft_tokens_per_image.max(280)
                * vcfg.pooling_kernel_size
                * vcfg.pooling_kernel_size;
            Some(VisionScratch::allocate(dev, vcfg, max_patches)?)
        } else {
            None
        };

        let rope = EmbedRopeCache::allocate(dev, tc, cap.max(INITIAL_ROPE_CACHE_POS))?;

        Ok(Self {
            cap_seq: cap,
            token_ids: dev.alloc_buffer(cap * size_of::<u32>(), Placement::Host)?,
            pos_ids: dev.alloc_buffer(cap * size_of::<u32>(), Placement::Host)?,
            hidden: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            norm: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            qkv: dev.alloc_buffer(cap * max_qkv_dim * 2, Placement::Device)?,
            q: dev.alloc_buffer(cap * max_q_dim * 2, Placement::Device)?,
            k: dev.alloc_buffer(cap * max_kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(cap * max_kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap * max_q_dim * 2, Placement::Device)?,
            o_out: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(cap * tc.intermediate_size * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(cap * tc.intermediate_size * 2, Placement::Device)?,
            ple_ctx: dev.alloc_buffer(cap * num_layers * ple_dim * 2, Placement::Device)?,
            ple_layer_major: dev.alloc_buffer(num_layers * cap * ple_dim * 2, Placement::Device)?,
            ple_gate: dev.alloc_buffer(cap * ple_dim * 2, Placement::Device)?,
            ple_mid: dev.alloc_buffer(cap * ple_dim * 2, Placement::Device)?,
            embed_out_host: dev.alloc_buffer(cap * tc.embedding_dim * 2, Placement::Host)?,
            vision_embeds,
            vision_scratch,
            rope,
        })
    }

    fn ensure_seq_capacity(
        &mut self,
        dev: &B,
        cfg: &EmbeddingGemma2Config,
        has_vision: bool,
        total_tokens: usize,
        max_pos_len: usize,
    ) -> Result<()> {
        const MAX_PACKED_TOKENS: usize = 4096;
        if total_tokens <= self.cap_seq {
            self.rope
                .ensure_capacity(dev, &cfg.text_config, max_pos_len)?;
            return Ok(());
        }
        let next = total_tokens
            .next_power_of_two()
            .min(MAX_PACKED_TOKENS)
            .max(total_tokens);
        *self = Self::allocate(dev, cfg, has_vision, next)?;
        self.rope
            .ensure_capacity(dev, &cfg.text_config, max_pos_len)?;
        Ok(())
    }
}

/// GPU-resident `google/embeddinggemma-2` multimodal embedding engine (`clade:DES-512`).
pub struct EmbeddingGemma2Model<B: Backend> {
    dev: Arc<B>,
    config: EmbeddingGemma2Config,
    tokenizer: Tokenizer,
    adds_bos: bool,
    adds_eos: bool,
    kernels: Gemma4Kernels<B>,
    weights: EmbeddingGemma2Weights<B>,
    scratch: Mutex<EncoderScratch<B>>,
}

impl<B: Backend> std::fmt::Debug for EmbeddingGemma2Model<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingGemma2Model")
            .field("embedding_dim", &self.config.text_config.embedding_dim)
            .field("num_layers", &self.config.text_config.num_hidden_layers)
            .field("has_vision", &self.weights.vision.is_some())
            .field("memory_bytes", &self.weights.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: Gemma4Backend> EmbeddingGemma2Model<B> {
    /// Loads `google/embeddinggemma-2` (`config.json`, `tokenizer.json`, `*.safetensors`) from
    /// `model_dir` onto GPU backend `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`EmbeddingGemma2Error`] on missing files, malformed configuration, or GPU failure.
    pub fn load(dev: Arc<B>, model_dir: &Path, opts: EmbedLoadOptions) -> Result<Self> {
        let config = EmbeddingGemma2Config::from_dir(model_dir)?;
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|err| EmbeddingGemma2Error::Tokenizer(err.to_string()))?;

        // Probe tokenizer special-token post-processing (`<bos>` / `<eos>`) so multimodal
        // segment assembly matches `tokenizer.encode(text, true)` verbatim.
        let probe = tokenizer
            .encode("a", true)
            .map_err(|err| EmbeddingGemma2Error::Tokenizer(err.to_string()))?;
        let probe_ids = probe.get_ids();
        let adds_bos = probe_ids.first().copied() == Some(config.text_config.bos_token_id);
        let adds_eos = probe_ids.last().copied() == Some(config.text_config.eos_token_id);

        let loader =
            ModelWeightLoader::open(Arc::clone(&dev), model_dir).map_err(|err| match err {
                ModelKitError::Backend(be) => EmbeddingGemma2Error::Backend(be),
                other => EmbeddingGemma2Error::Backbone(Gemma4Error::from(other)),
            })?;
        let kernels = Gemma4Kernels::load(dev.as_ref())?;
        let weights = EmbeddingGemma2Weights::load(&loader, &config, opts.load_vision)?;
        let has_vision = weights.vision.is_some();
        let scratch = EncoderScratch::allocate(dev.as_ref(), &config, has_vision, 256)?;

        tracing::info!(
            dir = %model_dir.display(),
            embedding_dim = config.text_config.embedding_dim,
            layers = config.text_config.num_hidden_layers,
            has_vision,
            adds_bos,
            adds_eos,
            memory_mib = weights.memory_bytes() / (1024 * 1024),
            "loaded EmbeddingGemma 2 model onto GPU"
        );

        Ok(Self {
            dev,
            config,
            tokenizer,
            adds_bos,
            adds_eos,
            kernels,
            weights,
            scratch: Mutex::new(scratch),
        })
    }

    /// Total resident GPU weight footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.weights.memory_bytes()
    }

    /// Native full embedding width (`768`).
    #[must_use]
    pub const fn embedding_dim(&self) -> usize {
        self.config.text_config.embedding_dim
    }

    /// Whether the Gemma 4 Vision Tower is loaded and ready for image embeddings.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.weights.vision.is_some()
    }

    /// Returns the parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &EmbeddingGemma2Config {
        &self.config
    }

    /// Encodes a batch of text, token, or multimodal inputs into dense embedding vectors.
    ///
    /// # Errors
    ///
    /// Returns [`EmbeddingGemma2Error`] on empty batches, out-of-range `dimensions`, invalid
    /// task prompts, unsupported image inputs when vision is disabled, or GPU failures.
    pub fn embed_batch(
        &self,
        inputs: &[EmbedInput],
        opts: &EmbedOptions,
    ) -> Result<EmbedBatchOutput> {
        const PACK_TOKEN_BUDGET: usize = 4096;
        if inputs.is_empty() {
            return Err(EmbeddingGemma2Error::InvalidInput(
                "input batch must contain at least one item".to_owned(),
            ));
        }
        let target_dim = self.resolve_target_dim(opts.dimensions)?;
        let mut prepared = Vec::with_capacity(inputs.len());
        let mut prompt_tokens = 0_usize;
        for input in inputs {
            let item = self.prepare_item(input, opts)?;
            prompt_tokens = prompt_tokens.saturating_add(item.0.len());
            prepared.push(item);
        }

        // Pack contiguous items up to `PACK_TOKEN_BUDGET` tokens into a single GPU command batch
        // (`clade:RES-312`): shared GEMMs/norms/RoPE/GeGLU/PLE over `M = total_s` with per-item
        // sliced bidirectional SDPA (bit-exact parity with `embed_one`, 5–10x higher GPU
        // utilization).
        let mut embeddings = Vec::with_capacity(inputs.len());
        let mut idx = 0_usize;
        while idx < prepared.len() {
            let mut chunk_end = idx + 1;
            let mut chunk_toks = prepared[idx].0.len();
            while chunk_end < prepared.len() {
                let next_len = prepared[chunk_end].0.len();
                if chunk_toks + next_len > PACK_TOKEN_BUDGET {
                    break;
                }
                chunk_toks += next_len;
                chunk_end += 1;
            }
            let chunk_embs =
                self.embed_packed_items(&prepared[idx..chunk_end], opts, target_dim)?;
            embeddings.extend(chunk_embs);
            idx = chunk_end;
        }

        Ok(EmbedBatchOutput {
            embeddings,
            prompt_tokens,
            dimensions: target_dim,
        })
    }

    fn resolve_target_dim(&self, requested: Option<usize>) -> Result<usize> {
        let full = self.config.text_config.embedding_dim;
        match requested {
            None => Ok(full),
            Some(d) if (1..=full).contains(&d) => Ok(d),
            Some(d) => Err(EmbeddingGemma2Error::InvalidInput(format!(
                "dimensions must be within 1..={full}, got {d}"
            ))),
        }
    }

    fn prepare_item(
        &self,
        input: &EmbedInput,
        opts: &EmbedOptions,
    ) -> Result<(Vec<u32>, Vec<PreparedImage>)> {
        let tc = &self.config.text_config;
        match input {
            EmbedInput::Text(text) => {
                let formatted =
                    self.config
                        .format_prompt(text, opts.task.as_deref(), opts.title.as_deref())?;
                let enc = self
                    .tokenizer
                    .encode(formatted.as_str(), true)
                    .map_err(|err| EmbeddingGemma2Error::Tokenizer(err.to_string()))?;
                let mut ids = enc.get_ids().to_vec();
                if ids.is_empty() {
                    ids.push(tc.bos_token_id);
                }
                if ids.len() > MAX_SEQ_LEN {
                    ids.truncate(MAX_SEQ_LEN);
                }
                Ok((ids, Vec::new()))
            }
            EmbedInput::Tokens(raw_ids) => {
                if raw_ids.is_empty() {
                    return Err(EmbeddingGemma2Error::InvalidInput(
                        "token input must not be empty".to_owned(),
                    ));
                }
                if raw_ids.len() > MAX_SEQ_LEN {
                    return Err(EmbeddingGemma2Error::InvalidInput(format!(
                        "token sequence length {} exceeds maximum {MAX_SEQ_LEN}",
                        raw_ids.len()
                    )));
                }
                for &id in raw_ids {
                    if (id as usize) >= tc.vocab_size {
                        return Err(EmbeddingGemma2Error::InvalidInput(format!(
                            "token id {id} out of vocabulary range 0..{}",
                            tc.vocab_size
                        )));
                    }
                }
                Ok((raw_ids.clone(), Vec::new()))
            }
            EmbedInput::Multimodal(parts) => {
                if parts.is_empty() {
                    return Err(EmbeddingGemma2Error::InvalidInput(
                        "multimodal input must contain at least one part".to_owned(),
                    ));
                }
                let mut ids = Vec::new();
                let mut images = Vec::new();
                if self.adds_bos {
                    ids.push(tc.bos_token_id);
                }

                // If task or title was requested on a multimodal item, prepend the prompt prefix.
                let prefix_only =
                    self.config
                        .format_prompt("", opts.task.as_deref(), opts.title.as_deref())?;
                if !prefix_only.is_empty() {
                    let enc = self
                        .tokenizer
                        .encode(prefix_only.as_str(), false)
                        .map_err(|err| EmbeddingGemma2Error::Tokenizer(err.to_string()))?;
                    ids.extend_from_slice(enc.get_ids());
                }

                for part in parts {
                    match part {
                        EmbedPart::Text(text) => {
                            if !text.is_empty() {
                                let enc =
                                    self.tokenizer.encode(text.as_str(), false).map_err(|err| {
                                        EmbeddingGemma2Error::Tokenizer(err.to_string())
                                    })?;
                                ids.extend_from_slice(enc.get_ids());
                            }
                        }
                        EmbedPart::ImageBase64(b64) => {
                            let Some(ref vcfg) = self.config.vision_config else {
                                return Err(EmbeddingGemma2Error::VisionDisabled);
                            };
                            if self.weights.vision.is_none() {
                                return Err(EmbeddingGemma2Error::VisionDisabled);
                            }
                            let mut img = decode_and_prepare_image(
                                b64,
                                vcfg.patch_size,
                                vcfg.pooling_kernel_size,
                                self.config.vision_soft_tokens_per_image,
                            )?;
                            ids.push(self.config.boi_token_id);
                            img.span_start = ids.len();
                            // Replace placeholder slots with `pad_token_id` before `embed_tokens`
                            // gather (matching `EmbeddingGemma2Model.forward` line 780); GPU
                            // scatter overwrites these slots with projected vision soft tokens.
                            ids.resize(ids.len() + img.num_soft_tokens, tc.pad_token_id);
                            ids.push(self.config.eoi_token_id);
                            images.push(img);
                        }
                    }
                }

                if self.adds_eos {
                    ids.push(tc.eos_token_id);
                }
                if ids.is_empty() {
                    return Err(EmbeddingGemma2Error::InvalidInput(
                        "multimodal input produced zero tokens".to_owned(),
                    ));
                }
                if ids.len() > MAX_SEQ_LEN {
                    return Err(EmbeddingGemma2Error::InvalidInput(format!(
                        "multimodal sequence length {} exceeds maximum {MAX_SEQ_LEN}",
                        ids.len()
                    )));
                }
                Ok((ids, images))
            }
        }
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    fn embed_packed_items(
        &self,
        items: &[(Vec<u32>, Vec<PreparedImage>)],
        opts: &EmbedOptions,
        target_dim: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let mut total_s = 0_usize;
        let mut max_pos_len = 0_usize;
        let mut segs: Vec<(usize, usize)> = Vec::with_capacity(items.len());
        for (ids, _) in items {
            let len = ids.len();
            segs.push((total_s, len));
            total_s += len;
            max_pos_len = max_pos_len.max(len);
        }
        let tc = &self.config.text_config;
        let d = tc.hidden_size;
        let emb_dim = tc.embedding_dim;
        let num_layers = tc.num_hidden_layers;
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;

        let mut scratch = self.scratch.lock().map_err(|_| {
            EmbeddingGemma2Error::InvalidConfig("scratch mutex poisoned".to_owned())
        })?;
        scratch.ensure_seq_capacity(
            self.dev.as_ref(),
            &self.config,
            self.weights.vision.is_some(),
            total_s,
            max_pos_len,
        )?;

        // Upload packed token_ids and per-segment position_ids (`0..len_i` per item).
        let mut packed_ids = Vec::with_capacity(total_s);
        let mut packed_pos = Vec::with_capacity(total_s);
        for (ids, _) in items {
            packed_ids.extend_from_slice(ids);
            packed_pos.extend(0..ids.len() as u32);
        }
        scratch.token_ids.write_slice(&packed_ids)?;
        scratch.pos_ids.write_slice(&packed_pos)?;

        // Prepare per-image patch upload buffers before starting the GPU command batch.
        let mut image_uploads: Vec<(usize, &PreparedImage, B::Buffer)> = Vec::new();
        for ((_, images), &(seg_off, _)) in items.iter().zip(&segs) {
            if !images.is_empty() {
                let vcfg = self
                    .config
                    .vision_config
                    .as_ref()
                    .ok_or(EmbeddingGemma2Error::VisionDisabled)?;
                for img in images {
                    let patches = img.patch_w * img.patch_h;
                    if let Some(ref mut vs) = scratch.vision_scratch {
                        vs.ensure_capacity(self.dev.as_ref(), vcfg, patches)?;
                    }
                    let mut raw = Vec::with_capacity(img.patches_bf16.len() * 2);
                    for &v in &img.patches_bf16 {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    image_uploads.push((
                        seg_off + img.span_start,
                        img,
                        self.dev.device_buffer_from_slice(&raw)?,
                    ));
                }
            }
        }

        let s_u32 = total_s as u32;
        let d_u32 = d as u32;
        let inter_u32 = tc.intermediate_size as u32;
        let n_heads_u32 = tc.num_attention_heads as u32;
        let ple_dim_u32 = ple_dim as u32;
        // Exact PyTorch BF16 rounding: bf16(sqrt(512)) == 22.625.
        let embed_scale = bf16::from_f32((d as f32).sqrt()).to_f32();
        let ple_ctx_scale = (d as f32).powf(-0.5);

        let mut batch = self.dev.begin_batch()?;

        // 1. Token embeddings: hidden = embed_tokens[ids] * bf16(sqrt(D))
        self.kernels.embed_gather_scaled(
            &mut batch,
            scratch.token_ids.view(),
            self.weights.embed_tokens.view(),
            scratch.hidden.view(),
            s_u32,
            d_u32,
            tc.vocab_size as u32,
            embed_scale,
        )?;
        batch.barrier()?;

        // 2. Multimodal vision soft-token injection before PLE & encoder layers.
        if let (Some(vt), Some(v_scratch), Some(v_embeds)) = (
            self.weights.vision.as_ref(),
            scratch.vision_scratch.as_ref(),
            scratch.vision_embeds.as_ref(),
        ) {
            for (dst_row, img, patch_buf) in &image_uploads {
                vt.encode_image(
                    &self.kernels,
                    &mut batch,
                    v_scratch,
                    patch_buf.view(),
                    img.patch_w,
                    img.patch_h,
                    v_embeds.view(),
                )?;
                batch.barrier()?;
                self.kernels.scatter_rows(
                    &mut batch,
                    v_embeds.view(),
                    scratch.hidden.view(),
                    img.num_soft_tokens as u32,
                    d_u32,
                    *dst_row as u32,
                )?;
                batch.barrier()?;
            }
        }

        // 3. Projection-only Per-Layer Embeddings: ple_ctx = hidden @ ple_model_projection^T
        //    ple_layer_major[l, s, :] = RMSNorm(bf16(ple_ctx[s, l, :] * D^-0.5), ple_proj_norm)
        if ple_dim > 0 {
            self.kernels.linear_bf16(
                &mut batch,
                scratch.hidden.view(),
                self.weights.ple_model_projection.view(),
                scratch.ple_ctx.view(),
                s_u32,
                (num_layers * ple_dim) as u32,
                d_u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_proj_only(
                &mut batch,
                scratch.ple_ctx.view(),
                self.weights.ple_projection_norm.view(),
                scratch.ple_layer_major.view(),
                s_u32,
                num_layers as u32,
                ple_dim_u32,
                eps,
                ple_ctx_scale,
            )?;
            batch.barrier()?;
        }

        // 4. 24 Bidirectional Encoder Layers (5:1 sliding / full attention + GeGLU + PLE + scalar).
        for (l, layer) in self.weights.layers.iter().enumerate() {
            let hd = layer.head_dim;
            let kvh = layer.kv_heads;
            let q_dim = tc.num_attention_heads * hd;
            let kv_dim = kvh * hd;
            let qkv_out_dim = q_dim + 2 * kv_dim;
            let (cos_buf, sin_buf, sliding_window) = match layer.layer_type {
                LayerAttentionType::SlidingAttention => {
                    debug_assert_eq!(hd, scratch.rope.sl_head_dim);
                    (
                        scratch.rope.sl_cos.view(),
                        scratch.rope.sl_sin.view(),
                        tc.sliding_window as u32,
                    )
                }
                LayerAttentionType::FullAttention => {
                    debug_assert_eq!(hd, scratch.rope.fl_head_dim);
                    (
                        scratch.rope.fl_cos.view(),
                        scratch.rope.fl_sin.view(),
                        0_u32,
                    )
                }
            };

            // 4a. Self-attention
            self.kernels.rmsnorm(
                &mut batch,
                scratch.hidden.view(),
                Some(layer.input_layernorm.view()),
                scratch.norm.view(),
                s_u32,
                d_u32,
                eps,
            )?;
            batch.barrier()?;

            self.kernels.linear_bf16(
                &mut batch,
                scratch.norm.view(),
                layer.qkv_proj.view(),
                scratch.qkv.view(),
                s_u32,
                qkv_out_dim as u32,
                d_u32,
            )?;
            batch.barrier()?;

            self.kernels.qkv_norm_rope_split(
                &mut batch,
                scratch.qkv.view(),
                layer.q_norm.view(),
                layer.k_norm.view(),
                scratch.pos_ids.view(),
                cos_buf,
                sin_buf,
                scratch.q.view(),
                scratch.k.view(),
                scratch.v.view(),
                QkvNormRopeSplitParams {
                    s: s_u32,
                    n_heads: n_heads_u32,
                    kv_heads: kvh as u32,
                    head_dim: hd as u32,
                    k_eq_v: 0,
                    eps,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            batch.barrier()?;

            // Block-diagonal bidirectional attention per packed item (zero cross-item leakage!).
            for &(seg_off, seg_len) in &segs {
                let q_off = seg_off * q_dim * 2;
                let q_bytes = seg_len * q_dim * 2;
                let kv_off = seg_off * kv_dim * 2;
                let kv_bytes = seg_len * kv_dim * 2;
                self.kernels.bidir_window_sdpa(
                    &mut batch,
                    scratch.q.slice(q_off, q_bytes)?,
                    scratch.k.slice(kv_off, kv_bytes)?,
                    scratch.v.slice(kv_off, kv_bytes)?,
                    scratch.attn_out.slice(q_off, q_bytes)?,
                    BidirWindowSdpaParams {
                        q_len: seg_len as u32,
                        kv_len: seg_len as u32,
                        n_heads: n_heads_u32,
                        kv_heads: kvh as u32,
                        head_dim: hd as u32,
                        sliding_window,
                        scale: 1.0,
                        _pad: 0,
                    },
                )?;
            }
            batch.barrier()?;

            self.kernels.linear_bf16(
                &mut batch,
                scratch.attn_out.view(),
                layer.o_proj.view(),
                scratch.o_out.view(),
                s_u32,
                d_u32,
                q_dim as u32,
            )?;
            batch.barrier()?;

            // Fused post_attention_layernorm + residual + pre_feedforward_layernorm
            self.kernels.rmsnorm_residual_add_rmsnorm(
                &mut batch,
                scratch.hidden.view(),
                scratch.o_out.view(),
                layer.post_attention_layernorm.view(),
                layer.pre_feedforward_layernorm.view(),
                scratch.norm.view(),
                s_u32,
                d_u32,
                eps,
                1.0,
            )?;
            batch.barrier()?;

            // 4b. GeGLU MLP
            self.kernels.linear_bf16(
                &mut batch,
                scratch.norm.view(),
                layer.gate_up_proj.view(),
                scratch.gate_up.view(),
                s_u32,
                (tc.intermediate_size * 2) as u32,
                d_u32,
            )?;
            batch.barrier()?;

            self.kernels.geglu_split(
                &mut batch,
                scratch.gate_up.view(),
                scratch.ff_mid.view(),
                s_u32,
                inter_u32,
            )?;
            batch.barrier()?;

            self.kernels.linear_bf16(
                &mut batch,
                scratch.ff_mid.view(),
                layer.down_proj.view(),
                scratch.o_out.view(),
                s_u32,
                d_u32,
                inter_u32,
            )?;
            batch.barrier()?;

            self.kernels.rmsnorm_residual_add_scaled(
                &mut batch,
                scratch.hidden.view(),
                scratch.o_out.view(),
                layer.post_feedforward_layernorm.view(),
                s_u32,
                d_u32,
                eps,
                1.0,
            )?;
            batch.barrier()?;

            // 4c. PLE gating sub-block + layer_scalar
            if ple_dim > 0 {
                let ple_layer_bytes = total_s * ple_dim * 2;
                let ple_layer_off = l * ple_layer_bytes;
                let ple_slice = scratch
                    .ple_layer_major
                    .slice(ple_layer_off, ple_layer_bytes)?;

                self.kernels.linear_bf16(
                    &mut batch,
                    scratch.hidden.view(),
                    layer.ple_input_gate.view(),
                    scratch.ple_gate.view(),
                    s_u32,
                    ple_dim_u32,
                    d_u32,
                )?;
                batch.barrier()?;

                self.kernels.geglu_mul(
                    &mut batch,
                    scratch.ple_gate.view(),
                    ple_slice,
                    scratch.ple_mid.view(),
                    (total_s * ple_dim) as u32,
                )?;
                batch.barrier()?;

                self.kernels.linear_bf16(
                    &mut batch,
                    scratch.ple_mid.view(),
                    layer.ple_projection.view(),
                    scratch.o_out.view(),
                    s_u32,
                    d_u32,
                    ple_dim_u32,
                )?;
                batch.barrier()?;

                self.kernels.rmsnorm_residual_add_scaled(
                    &mut batch,
                    scratch.hidden.view(),
                    scratch.o_out.view(),
                    layer.post_ple_norm.view(),
                    s_u32,
                    d_u32,
                    eps,
                    layer.layer_scalar,
                )?;
                batch.barrier()?;
            } else if (layer.layer_scalar - 1.0).abs() > f32::EPSILON {
                self.kernels.scale_inplace(
                    &mut batch,
                    scratch.hidden.view(),
                    (total_s * d) as u32,
                    layer.layer_scalar,
                )?;
                batch.barrier()?;
            }
        }

        // 5. Final RMSNorm + embedding_projection (`512 -> 768`) into host-visible staging buffer.
        self.kernels.rmsnorm(
            &mut batch,
            scratch.hidden.view(),
            Some(self.weights.final_norm.view()),
            scratch.norm.view(),
            s_u32,
            d_u32,
            eps,
        )?;
        batch.barrier()?;

        self.kernels.linear_bf16(
            &mut batch,
            scratch.norm.view(),
            self.weights.embedding_projection.view(),
            scratch.embed_out_host.view(),
            s_u32,
            emb_dim as u32,
            d_u32,
        )?;
        batch.commit_and_wait()?;

        // 6. Mean pooling over each item's valid token span -> MRL truncation -> L2 normalization.
        let all_bytes = scratch.embed_out_host.as_bytes()?;
        let row_bytes = emb_dim * 2;
        let mut out = Vec::with_capacity(segs.len());
        for &(seg_off, seg_len) in &segs {
            let start = seg_off * row_bytes;
            let end = (seg_off + seg_len) * row_bytes;
            out.push(mean_pool_truncate_normalize(
                &all_bytes[start..end],
                seg_len,
                emb_dim,
                target_dim,
                opts.normalize,
            ));
        }

        Ok(out)
    }
}

/// Mean-pools `[seq_len, full_dim]` BF16 token embeddings in FP32, truncates to `target_dim`
/// (Matryoshka MRL), and applies L2 normalization when `normalize == true`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn mean_pool_truncate_normalize(
    bf16_le_bytes: &[u8],
    seq_len: usize,
    full_dim: usize,
    target_dim: usize,
    normalize: bool,
) -> Vec<f32> {
    let dim = target_dim.min(full_dim);
    let mut out = vec![0.0_f32; dim];
    if seq_len == 0 || dim == 0 {
        return out;
    }
    let row_bytes = full_dim * 2;
    for s in 0..seq_len {
        let row = &bf16_le_bytes[s * row_bytes..s * row_bytes + dim * 2];
        for (slot, chunk) in out.iter_mut().zip(row.as_chunks::<2>().0) {
            *slot += bf16::from_le_bytes(*chunk).to_f32();
        }
    }
    let inv_s = 1.0_f32 / (seq_len as f32);
    for v in &mut out {
        *v *= inv_s;
    }
    if normalize {
        l2_normalize_inplace(&mut out);
    }
    out
}

/// In-place L2 normalization (`v / max(||v||_2, 1e-12)`).
pub fn l2_normalize_inplace(vec: &mut [f32]) {
    let norm_sq: f64 = vec.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        #[allow(clippy::cast_possible_truncation)]
        let inv = (1.0_f64 / norm) as f32;
        for x in vec.iter_mut() {
            *x *= inv;
        }
    }
}

/// Cosine similarity between two equal-length vectors.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        #[allow(clippy::cast_possible_truncation)]
        {
            (dot / denom) as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_mean_pool_truncate_mrl_and_l2_normalize() {
        // Two token rows of full_dim=4: [3, 4, 10, 20] and [3, 4, -10, -20]
        // Mean = [3, 4, 0, 0]; truncated to 2 -> [3, 4]; L2 norm -> [0.6, 0.8]
        let vals = [3.0_f32, 4.0, 10.0, 20.0, 3.0, 4.0, -10.0, -20.0];
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        let emb = mean_pool_truncate_normalize(&bytes, 2, 4, 2, true);
        assert_eq!(emb.len(), 2);
        assert!((emb[0] - 0.6).abs() < 1e-3, "got {}", emb[0]);
        assert!((emb[1] - 0.8).abs() < 1e-3, "got {}", emb[1]);
        let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
    }

    #[test]
    fn test_should_compute_cosine_similarity_accurately() {
        let a = [1.0_f32, 0.0, 0.0];
        let b = [1.0_f32, 0.0, 0.0];
        let c = [0.0_f32, 1.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&a, &c).abs() < 1e-6);
        assert_eq!(cosine_similarity(&a, &[1.0]), 0.0);
    }
}
