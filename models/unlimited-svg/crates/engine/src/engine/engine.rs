//! High-level `SvgEngine` facade for embedding into `motif`, CLI, or HTTP server (`clade:DES-401`).

use std::{path::Path, sync::Arc, time::Instant};

use serde::Serialize;
use tokenizers::Tokenizer;

use crate::{
    core::{
        DEFAULT_MODEL_REPO, Precision, PreprocessedImage, StreamEvent, TraceMetrics, TraceOptions,
        TraceResult, extract_and_validate_svg, preprocess_bytes, preprocess_file,
    },
    engine::{
        error::{EngineError, Result},
        hub::{ModelFiles, resolve_local_only, resolve_or_download},
        llm::{
            BOS_TOKEN_ID, DecodeScratch, DeepseekDecoder, EOS_TOKEN_ID, IMAGE_TOKEN_ID, KvCache,
            make_rng,
        },
        vision::{DeepEncoder, NUM_VISUAL_TOKENS, VisionStages},
    },
    metal_runtime::{
        DeviceContext, MetalContext, MetalResidencySet, ResidencySet, SafetensorsReader,
        ScratchArena, StorageMode,
    },
};

/// Configuration for initializing [`SvgEngine`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EngineConfig {
    /// Local directory or Hugging Face repo ID (default: `"baidu/Unlimited-SVG"`).
    pub model: String,
    /// Load-time decoder precision (`Bf16`, `Q8`, or `Q4`). Vision encoder stays in `Bf16`.
    pub precision: Precision,
    /// Preallocated KV cache sequence capacity (default: `18_432` = 1,060 prompt + 17,372 output).
    pub max_seq_len: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL_REPO.to_owned(),
            precision: Precision::Bf16,
            max_seq_len: 18_432,
        }
    }
}

impl EngineConfig {
    /// Sets the model repository ID or local directory path.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Sets the load-time decoder precision (`Bf16`, `Q8`, or `Q4`).
    #[must_use]
    pub const fn with_precision(mut self, precision: Precision) -> Self {
        self.precision = precision;
        self
    }

    /// Sets the static KV cache capacity.
    #[must_use]
    pub const fn with_max_seq_len(mut self, max_seq_len: usize) -> Self {
        self.max_seq_len = max_seq_len;
        self
    }
}

/// Hardware and memory telemetry reported by [`SvgEngine::diagnostics`].
#[derive(Debug, Clone, Serialize)]
#[non_exhaustive]
pub struct EngineDiagnostics {
    /// Apple Silicon GPU device name (e.g. `"Apple M5 Pro"`).
    pub device_name: String,
    /// Embedded AOT Metal 4 shader library size in bytes.
    pub aot_metallib_bytes: usize,
    /// Model directory on disk.
    pub model_dir: String,
    /// Active decoder precision.
    pub precision: Precision,
    /// DeepEncoder weight footprint in bytes.
    pub vision_weight_bytes: usize,
    /// 12-layer MoE decoder weight footprint in bytes.
    pub decoder_weight_bytes: usize,
    /// Static KV cache footprint in bytes.
    pub kv_cache_bytes: usize,
    /// Wired residency set bytes.
    pub residency_bytes: u64,
    /// Current total Metal allocated bytes on this device.
    pub current_metal_allocated_bytes: usize,
    /// Cold load duration in milliseconds.
    pub load_ms: f64,
}

/// Zero-MLX Native Apple Metal 4 image-to-SVG inference engine.
///
/// Designed as a single reusable entry point for `motif`, standalone CLI, and Web Studio server.
#[derive(Debug)]
pub struct SvgEngine {
    ctx: MetalContext,
    vision: DeepEncoder,
    decoder: DeepseekDecoder,
    tokenizer: Tokenizer,
    kv_cache: KvCache,
    decode_scratch: DecodeScratch,
    vision_arena: Option<ScratchArena>,
    residency: MetalResidencySet,
    prompt_ids: Vec<u32>,
    model_dir: String,
    load_ms: f64,
}

impl SvgEngine {
    /// Asynchronously resolves (or downloads from Hugging Face Hub) model weights and initializes
    /// the native Metal 4 engine.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if model download, Metal init, or weight loading fails.
    pub async fn from_pretrained(config: EngineConfig) -> Result<Self> {
        let files = resolve_or_download(Some(&config.model)).await?;
        let ctx = MetalContext::new()?;
        Self::from_model_files(ctx, files, config.precision, config.max_seq_len)
    }

    /// Synchronously loads the engine from an existing local directory or local Hugging Face cache.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if the model is not cached locally or initialization fails.
    pub fn from_local(config: EngineConfig) -> Result<Self> {
        let files = resolve_local_only(Some(&config.model))?;
        let ctx = MetalContext::new()?;
        Self::from_model_files(ctx, files, config.precision, config.max_seq_len)
    }

    /// Synchronously loads the engine on an existing shared [`DeviceContext`].
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if the model is not cached locally or initialization fails.
    pub fn from_local_on(shared: Arc<DeviceContext>, config: EngineConfig) -> Result<Self> {
        let files = resolve_local_only(Some(&config.model))?;
        let ctx = MetalContext::from_shared(shared)?;
        Self::from_model_files(ctx, files, config.precision, config.max_seq_len)
    }

    /// Loads the engine directly from a directory containing `config.json`, `tokenizer.json`,
    /// and `model-00001-of-000001.safetensors`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files or GPU errors.
    pub fn from_dir(dir: &Path, precision: Precision, max_seq_len: usize) -> Result<Self> {
        let files = ModelFiles::from_dir(dir)?;
        let ctx = MetalContext::new()?;
        Self::from_model_files(ctx, files, precision, max_seq_len)
    }

    /// Loads the engine from a directory onto an existing shared [`DeviceContext`].
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files or GPU errors.
    pub fn from_dir_on(
        shared: Arc<DeviceContext>,
        dir: &Path,
        precision: Precision,
        max_seq_len: usize,
    ) -> Result<Self> {
        let files = ModelFiles::from_dir(dir)?;
        let ctx = MetalContext::from_shared(shared)?;
        Self::from_model_files(ctx, files, precision, max_seq_len)
    }

    fn from_model_files(
        ctx: MetalContext,
        files: ModelFiles,
        precision: Precision,
        max_seq_len: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let tokenizer = Tokenizer::from_file(&files.tokenizer_path)
            .map_err(|e| EngineError::Tokenizer(e.to_string()))?;

        let reader = SafetensorsReader::open(&files.weights_path)?;
        tracing::info!(
            tensors = reader.len(),
            precision = precision.as_str(),
            "loading Unlimited-SVG weights into native Metal 4"
        );

        let vision = DeepEncoder::load(&ctx, &reader)?;
        let decoder = DeepseekDecoder::load(&ctx, &reader, precision)?;
        let kv_cache = KvCache::alloc(&ctx, max_seq_len)?;
        let decode_scratch = DecodeScratch::alloc(&ctx)?;

        let mut resident_bufs = Vec::with_capacity(700);
        vision.push_buffers(&mut resident_bufs);
        decoder.push_buffers(&mut resident_bufs);
        let residency = ctx.create_residency_set(&resident_bufs)?;

        // Build exact prompt IDs: [BOS] + [IMAGE_TOKEN_ID; 1057] + encode(" SVG:")
        let suffix_enc = tokenizer
            .encode(" SVG:", false)
            .map_err(|e| EngineError::Tokenizer(e.to_string()))?;
        let mut prompt_ids = Vec::with_capacity(1 + NUM_VISUAL_TOKENS + suffix_enc.len());
        prompt_ids.push(BOS_TOKEN_ID);
        prompt_ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, NUM_VISUAL_TOKENS));
        prompt_ids.extend_from_slice(suffix_enc.get_ids());

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            device = ctx.device_name(),
            load_ms = format!("{load_ms:.1}"),
            residency_mib = residency.allocated_bytes() / (1024 * 1024),
            prompt_len = prompt_ids.len(),
            "SvgEngine ready"
        );

        Ok(Self {
            ctx,
            vision,
            decoder,
            tokenizer,
            kv_cache,
            decode_scratch,
            vision_arena: None,
            residency,
            prompt_ids,
            model_dir: files.root_dir.display().to_string(),
            load_ms,
        })
    }

    /// Returns device, weight, KV cache, and residency diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> EngineDiagnostics {
        EngineDiagnostics {
            device_name: self.ctx.device_name().to_owned(),
            aot_metallib_bytes: self.ctx.aot_metallib_bytes(),
            model_dir: self.model_dir.clone(),
            precision: self.decoder.precision(),
            vision_weight_bytes: self.vision.weight_bytes(),
            decoder_weight_bytes: self.decoder.weight_bytes(),
            kv_cache_bytes: self.kv_cache.byte_len(),
            residency_bytes: self.residency.allocated_bytes(),
            current_metal_allocated_bytes: self.ctx.current_allocated_bytes(),
            load_ms: self.load_ms,
        }
    }

    /// Traces an image file on disk into an editable, XML-validated SVG.
    ///
    /// # Errors
    ///
    /// Propagates image decode, validation, or Metal errors.
    pub fn trace_file(&mut self, path: &Path, options: &TraceOptions) -> Result<TraceResult> {
        options.validate()?;
        let t_pre = Instant::now();
        let pre = preprocess_file(path)?;
        let preprocess_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        self.trace_preprocessed(&pre, preprocess_ms, options, |_| true)
    }

    /// Traces encoded image bytes (PNG, JPEG, WebP, etc.) into an editable SVG.
    ///
    /// # Errors
    ///
    /// Propagates image decode, validation, or Metal errors.
    pub fn trace_bytes(&mut self, bytes: &[u8], options: &TraceOptions) -> Result<TraceResult> {
        options.validate()?;
        let t_pre = Instant::now();
        let pre = preprocess_bytes(bytes)?;
        let preprocess_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        self.trace_preprocessed(&pre, preprocess_ms, options, |_| true)
    }

    /// Traces encoded image bytes with incremental streaming callbacks.
    ///
    /// Return `false` from `on_event` to cancel generation early.
    ///
    /// # Errors
    ///
    /// Propagates image decode, validation, or Metal errors.
    pub fn trace_stream<F>(
        &mut self,
        bytes: &[u8],
        options: &TraceOptions,
        on_event: F,
    ) -> Result<TraceResult>
    where
        F: FnMut(StreamEvent) -> bool,
    {
        options.validate()?;
        let t_pre = Instant::now();
        let pre = preprocess_bytes(bytes)?;
        let preprocess_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        self.trace_preprocessed(&pre, preprocess_ms, options, on_event)
    }

    /// Runs only DeepEncoder on a preprocessed image (exposed for golden-parity benchmarks/tests).
    ///
    /// # Errors
    ///
    /// Propagates Metal errors.
    pub fn encode_vision_stages(&self, pre: &PreprocessedImage) -> Result<VisionStages> {
        self.vision.encode_stages(&self.ctx, &pre.chw_f32)
    }

    fn encode_vision_reused(&mut self, pre: &PreprocessedImage) -> Result<VisionStages> {
        if self.vision_arena.is_none() {
            self.vision_arena = Some(
                self.ctx
                    .alloc_arena(240 * 1024 * 1024, StorageMode::Private)?,
            );
        }
        let Some(arena) = self.vision_arena.as_mut() else {
            return self.vision.encode_stages(&self.ctx, &pre.chw_f32);
        };
        self.vision
            .encode_stages_with_arena(&self.ctx, &pre.chw_f32, arena)
    }

    /// Runs prefill + `n_tokens` greedy decode steps returning raw token IDs and first-step logits
    /// (used by golden-parity tests against PyTorch CPU reference).
    ///
    /// # Errors
    ///
    /// Propagates Metal errors.
    pub fn trace_greedy_ids_with_logits0(
        &mut self,
        pre: &PreprocessedImage,
        n_tokens: usize,
    ) -> Result<(VisionStages, Vec<f32>, Vec<u32>)> {
        let stages = self.encode_vision_reused(pre)?;
        let mut rng = make_rng(Some(0));
        let first = self.decoder.prefill(
            &self.ctx,
            &self.prompt_ids,
            &stages.vis_tokens,
            1,
            NUM_VISUAL_TOKENS,
            &mut self.kv_cache,
            &mut self.decode_scratch,
            0.0,
            1.0,
            &mut rng,
        )?;
        let logits0 = self
            .decoder
            .read_last_logits_f32(&self.ctx, &self.decode_scratch)?;

        let mut ids = Vec::with_capacity(n_tokens);
        ids.push(first);
        let mut cur = first;
        for _ in 1..n_tokens {
            if cur == EOS_TOKEN_ID {
                break;
            }
            cur = self.decoder.decode_step(
                &self.ctx,
                cur,
                &mut self.kv_cache,
                &mut self.decode_scratch,
                0.0,
                1.0,
                &mut rng,
            )?;
            ids.push(cur);
        }
        Ok((stages, logits0, ids))
    }

    fn trace_preprocessed<F>(
        &mut self,
        pre: &PreprocessedImage,
        preprocess_ms: f64,
        options: &TraceOptions,
        mut on_event: F,
    ) -> Result<TraceResult>
    where
        F: FnMut(StreamEvent) -> bool,
    {
        let t_total = Instant::now();

        let t_vis = Instant::now();
        let stages = self.encode_vision_reused(pre)?;
        let vision_ms = t_vis.elapsed().as_secs_f64() * 1000.0;

        let mut rng = make_rng(options.seed);
        let t_pf = Instant::now();
        let mut cur_tok = self.decoder.prefill(
            &self.ctx,
            &self.prompt_ids,
            &stages.vis_tokens,
            1,
            NUM_VISUAL_TOKENS,
            &mut self.kv_cache,
            &mut self.decode_scratch,
            options.temperature,
            options.top_p,
            &mut rng,
        )?;
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        if !on_event(StreamEvent::VisionComplete {
            preprocess_ms,
            vision_ms,
            prefill_ms,
        }) {
            return self.finish_result(
                pre.orig_size,
                String::new(),
                0,
                preprocess_ms,
                vision_ms,
                prefill_ms,
                0.0,
                t_total.elapsed().as_secs_f64() * 1000.0,
            );
        }

        let t_dec = Instant::now();
        let mut generated_ids: Vec<u32> = Vec::with_capacity(options.max_new_tokens.min(4096));
        let mut emitted_bytes = 0usize;

        for step in 0..options.max_new_tokens {
            if cur_tok == EOS_TOKEN_ID {
                break;
            }
            generated_ids.push(cur_tok);

            // 1-step async overlap: launch step `t+1` GPU decode BEFORE host tokenizer decode and
            // streaming callback for step `t`, always draining `pending_next` cleanly even if the
            // callback cancels or `</svg>` stops generation early.
            let can_prefetch =
                step + 1 < options.max_new_tokens && self.kv_cache.len() < self.kv_cache.capacity();
            let pending_next = if can_prefetch {
                Some(self.decoder.submit_decode_step_async(
                    &self.ctx,
                    cur_tok,
                    &self.kv_cache,
                    &mut self.decode_scratch,
                    options.temperature,
                    options.top_p,
                    &mut rng,
                )?)
            } else {
                None
            };

            let mut stop_now = false;
            let mut host_err: Option<EngineError> = None;

            // Decode incrementally every 4 tokens (or on first token / near closing tag) to keep
            // UTF-8 multi-byte sequences intact and streaming smooth.
            let should_flush = step == 0 || generated_ids.len().is_multiple_of(4);
            if should_flush {
                match self.tokenizer.decode(&generated_ids, true) {
                    Ok(decoded) => {
                        if decoded.len() > emitted_bytes && decoded.is_char_boundary(emitted_bytes)
                        {
                            let delta = decoded[emitted_bytes..].to_owned();
                            emitted_bytes = decoded.len();
                            let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
                            let tps = generated_ids.len() as f64 / dec_s;
                            if !on_event(StreamEvent::Token {
                                text: delta,
                                tokens_generated: generated_ids.len(),
                                tokens_per_sec: tps,
                            }) || (options.stop_on_svg_close && decoded.contains("</svg>"))
                            {
                                stop_now = true;
                            }
                        }
                    }
                    Err(e) => {
                        host_err = Some(EngineError::Tokenizer(e.to_string()));
                    }
                }
            }

            // Always drain the in-flight GPU step before returning or breaking so no GPU work
            // remains referencing `kv_cache`/`decode_scratch`.
            let next_tok_res = match pending_next {
                Some(pending) => Some(self.decoder.finish_decode_step(
                    pending,
                    &mut self.kv_cache,
                    &self.decode_scratch,
                )),
                None => None,
            };

            if let Some(err) = host_err {
                return Err(err);
            }
            if stop_now || step + 1 >= options.max_new_tokens {
                break;
            }
            cur_tok = match next_tok_res {
                Some(res) => res?,
                None => self.decoder.decode_step(
                    &self.ctx,
                    cur_tok,
                    &mut self.kv_cache,
                    &mut self.decode_scratch,
                    options.temperature,
                    options.top_p,
                    &mut rng,
                )?,
            };
        }

        // Final full decode flush
        let final_decoded = self
            .tokenizer
            .decode(&generated_ids, true)
            .map_err(|e| EngineError::Tokenizer(e.to_string()))?;
        if final_decoded.len() > emitted_bytes && final_decoded.is_char_boundary(emitted_bytes) {
            let delta = final_decoded[emitted_bytes..].to_owned();
            let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
            let _ = on_event(StreamEvent::Token {
                text: delta,
                tokens_generated: generated_ids.len(),
                tokens_per_sec: generated_ids.len() as f64 / dec_s,
            });
        }
        let raw_text = final_decoded;

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let result = self.finish_result(
            pre.orig_size,
            raw_text,
            generated_ids.len(),
            preprocess_ms,
            vision_ms,
            prefill_ms,
            decode_ms,
            total_ms,
        )?;
        let _ = on_event(StreamEvent::Done {
            result: Box::new(result.clone()),
        });
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_result(
        &self,
        input_dimensions: (u32, u32),
        raw_text: String,
        output_tokens: usize,
        preprocess_ms: f64,
        vision_ms: f64,
        prefill_ms: f64,
        decode_ms: f64,
        total_ms: f64,
    ) -> Result<TraceResult> {
        let (svg, stats) = match extract_and_validate_svg(&raw_text) {
            Ok((s, st)) => (Some(s), Some(st)),
            Err(_) => (None, None),
        };
        let decode_tokens_per_sec = if decode_ms > 0.0 && output_tokens > 0 {
            output_tokens as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        Ok(TraceResult::new(
            svg,
            raw_text,
            stats,
            input_dimensions,
            TraceMetrics::new(
                preprocess_ms,
                vision_ms,
                prefill_ms,
                decode_ms,
                total_ms,
                output_tokens,
                decode_tokens_per_sec,
                self.decoder.precision(),
            ),
        ))
    }
}
