//! Complete `GroovaEngine` orchestrating Prefill, optional ABC CoT, zero-sync AR continuous
//! acoustic patch generation, and 48 kHz stereo BigVGAN v2 streaming/full-song synthesis
//! (`clade:RFC-174`, `clade:DES-597`).

use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use rand::{SeedableRng, rngs::StdRng};

use crate::{
    core::{
        config::{GROOVA_SAMPLE_RATE, GroovaConfig, ResolvedCheckpoint},
        error::{GroovaError, Result},
        tokenizer::GroovaTokenizer,
        types::{
            GenerationOutput, GenerationRequest, MAX_INFERENCE_TIMESTEPS, Precision, ProgressEvent,
            StageTimings, StreamAudioChunk,
        },
    },
    gpu::{
        ActiveBackend, GroovaGpu, PackedLinear, SharedBuffer, WeightLoader,
        quant_cache::f32_slice_to_bf16_bytes,
    },
    model::{
        bigvgan::{MsvaeBigVganDecoder, StreamingMsvaeState},
        encoder::{AudioFeatureEncoder, EncoderScratch},
        flow_dit::{CfmSolveOptions, FlowDiTScratch, FlowHeadDiT},
        qwen_lm::{Qwen25KvCache, Qwen25Lm, Qwen25Scratch},
        sampling::{sample_abc_token, sample_standard_normal_vec},
    },
};

/// Maximum ODE steps encoded per `ScopedBatch` so every batch stays strictly under `tensa-cuda`
/// `MAX_GRAPH_LAUNCHES = 4,096` for automatic parameter-updatable CUDA Graph replay.
const MAX_ODE_STEPS_PER_GRAPH_BATCH: usize = 20;
const STREAM_OVERLAP_FRAMES: usize = 50;

/// Pre-allocated mutable GPU workspace reused across requests with zero hot-loop allocations.
#[derive(Debug)]
struct EngineWorkspace {
    base_kv: Qwen25KvCache,
    res_kv: Qwen25KvCache,
    base_scratch: Qwen25Scratch,
    res_scratch: Qwen25Scratch,
    enc_scratch: EncoderScratch,
    dit_scratch: FlowDiTScratch,
    lm_hidden: SharedBuffer,
    res_hidden: SharedBuffer,
    curr_embed: SharedBuffer,
    dit_h1: SharedBuffer,
    dit_h2: SharedBuffer,
    dit_mu: SharedBuffer,
    fsq_mid: SharedBuffer,
    fusion_cat: SharedBuffer,
    stop_mid: SharedBuffer,
    stop_logits: SharedBuffer,
    abc_logits: SharedBuffer,
    single_tok_id: SharedBuffer,
}

impl EngineWorkspace {
    fn new(gpu: &GroovaGpu, cfg: &GroovaConfig) -> Result<Self> {
        let h = cfg.lm_config.hidden_size;
        let dit_h = cfg.dit_config.hidden_dim;
        let max_len = cfg.max_length;
        let res_cfg = cfg.residual_lm_config();
        let enc_cfg = cfg.encoder_qwen_config();

        Ok(Self {
            base_kv: Qwen25KvCache::new(gpu, &cfg.lm_config, max_len)?,
            res_kv: Qwen25KvCache::new(gpu, &res_cfg, max_len)?,
            // Decode uses 1 row; prefill chunks at 256 rows to cap scratch VRAM!
            base_scratch: Qwen25Scratch::new(gpu, &cfg.lm_config, 256)?,
            res_scratch: Qwen25Scratch::new(gpu, &res_cfg, 256)?,
            enc_scratch: EncoderScratch::new(gpu, &enc_cfg, cfg.patch_size)?,
            dit_scratch: FlowDiTScratch::new(
                gpu,
                &cfg.dit_config,
                cfg.feat_dim,
                cfg.patch_size,
                MAX_INFERENCE_TIMESTEPS,
            )?,
            lm_hidden: gpu.alloc_buffer(h * 2)?,
            res_hidden: gpu.alloc_buffer(h * 2)?,
            curr_embed: gpu.alloc_buffer(h * 2)?,
            dit_h1: gpu.alloc_buffer(dit_h * 2)?,
            dit_h2: gpu.alloc_buffer(dit_h * 2)?,
            dit_mu: gpu.alloc_buffer(2 * dit_h * 2)?,
            fsq_mid: gpu.alloc_buffer(cfg.scalar_quantization_latent_dim * 2)?,
            fusion_cat: gpu.alloc_buffer(2 * h * 2)?,
            stop_mid: gpu.alloc_buffer(h * 2)?,
            stop_logits: gpu.alloc_buffer(4 * 2)?,
            abc_logits: gpu.alloc_buffer(cfg.lm_config.vocab_size * 2)?,
            single_tok_id: gpu.alloc_buffer(16)?,
        })
    }
}

/// Complete native Metal/CUDA GroovaMusic Producer + MSVAE engine (`clade:RFC-174`).
#[derive(Debug)]
pub struct GroovaEngine {
    gpu: Arc<GroovaGpu>,
    config: GroovaConfig,
    precision: Precision,
    tokenizer: GroovaTokenizer,
    base_lm: Qwen25Lm,
    residual_lm: Qwen25Lm,
    abc_head: PackedLinear,
    feat_encoder: AudioFeatureEncoder,
    feat_decoder: FlowHeadDiT,
    fsq_in: PackedLinear,
    fsq_out: PackedLinear,
    lm_to_dit_proj: PackedLinear,
    res_to_dit_proj: PackedLinear,
    fusion_concat_proj: PackedLinear,
    stop_proj: PackedLinear,
    stop_head: PackedLinear,
    msvae: MsvaeBigVganDecoder,
    workspace: Mutex<EngineWorkspace>,
}

impl GroovaEngine {
    /// Loads a GroovaMusic checkpoint directory onto a newly opened default GPU runtime.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on manifest, weight, tokenizer, or GPU initialization error.
    pub fn load(checkpoint_dir: impl AsRef<Path>, precision: Precision) -> Result<Self> {
        let gpu = Arc::new(GroovaGpu::new()?);
        Self::load_with_gpu(gpu, checkpoint_dir, precision)
    }

    /// Loads a GroovaMusic checkpoint onto an existing shared [`ActiveBackend`] (used by
    /// `tensa serve` `ModelManager`).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on manifest, weight, tokenizer, or GPU initialization error.
    pub fn load_on_shared(
        backend: Arc<ActiveBackend>,
        checkpoint_dir: impl AsRef<Path>,
        precision: Precision,
    ) -> Result<Self> {
        let gpu = Arc::new(GroovaGpu::from_shared(backend)?);
        Self::load_with_gpu(gpu, checkpoint_dir, precision)
    }

    /// Loads a GroovaMusic checkpoint onto an explicit [`GroovaGpu`] runtime.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on manifest, weight, tokenizer, or GPU initialization error.
    pub fn load_with_gpu(
        gpu: Arc<GroovaGpu>,
        checkpoint_dir: impl AsRef<Path>,
        precision: Precision,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let resolved = ResolvedCheckpoint::load(checkpoint_dir)?;
        let cfg = resolved.groova_config.clone();
        let tokenizer =
            GroovaTokenizer::from_file(&resolved.tokenizer_json, resolved.special_tokens)?;

        let loader = WeightLoader::open(&resolved.groova_weights, Some(precision.cache_tag()))?;
        let lm_bits = precision.lm_bits();
        let dit_bits = precision.dit_bits();
        let h = cfg.lm_config.hidden_size;
        let dit_h = cfg.dit_config.hidden_dim;

        let base_lm = Qwen25Lm::load(
            &loader,
            &gpu,
            "base_lm._model",
            cfg.lm_config.clone(),
            cfg.max_length,
            true,
            lm_bits,
        )?;
        let residual_lm = Qwen25Lm::load(
            &loader,
            &gpu,
            "residual_lm._model",
            cfg.residual_lm_config(),
            cfg.max_length,
            false,
            lm_bits,
        )?;
        let abc_head = loader.load_linear(
            &gpu,
            "abc_head",
            h,
            cfg.lm_config.vocab_size,
            false,
            lm_bits,
        )?;
        let feat_encoder = AudioFeatureEncoder::load(
            &loader,
            &gpu,
            cfg.encoder_qwen_config(),
            cfg.feat_dim,
            cfg.patch_size,
            h,
            lm_bits,
        )?;
        let feat_decoder = FlowHeadDiT::load(
            &loader,
            &gpu,
            cfg.dit_config.clone(),
            cfg.feat_dim,
            cfg.patch_size,
            dit_bits,
        )?;

        let fsq_in = loader.load_linear(
            &gpu,
            "fsq_layer.in_proj",
            h,
            cfg.scalar_quantization_latent_dim,
            true,
            lm_bits,
        )?;
        let fsq_out = loader.load_linear(
            &gpu,
            "fsq_layer.out_proj",
            cfg.scalar_quantization_latent_dim,
            h,
            true,
            lm_bits,
        )?;
        let lm_to_dit_proj = loader.load_linear(&gpu, "lm_to_dit_proj", h, dit_h, true, lm_bits)?;
        let res_to_dit_proj =
            loader.load_linear(&gpu, "res_to_dit_proj", h, dit_h, true, lm_bits)?;
        let fusion_concat_proj =
            loader.load_linear(&gpu, "fusion_concat_proj", 2 * h, h, true, lm_bits)?;
        let stop_proj = loader.load_linear(&gpu, "stop_proj", h, h, true, None)?;
        let stop_head = loader.load_linear(&gpu, "stop_head", h, 2, false, None)?;

        loader.commit_cache();

        let msvae =
            MsvaeBigVganDecoder::load(&resolved.msvae_weights, resolved.msvae_config, &gpu)?;
        let workspace = EngineWorkspace::new(&gpu, &cfg)?;

        tracing::info!(
            device = %gpu.device_name(),
            precision = %precision,
            cache_hit = loader.is_cache_hit(),
            load_ms = t0.elapsed().as_secs_f64() * 1000.0,
            "GroovaEngine loaded"
        );

        Ok(Self {
            gpu,
            config: cfg,
            precision,
            tokenizer,
            base_lm,
            residual_lm,
            abc_head,
            feat_encoder,
            feat_decoder,
            fsq_in,
            fsq_out,
            lm_to_dit_proj,
            res_to_dit_proj,
            fusion_concat_proj,
            stop_proj,
            stop_head,
            msvae,
            workspace: Mutex::new(workspace),
        })
    }

    /// Active [`Precision`] profile.
    #[must_use]
    pub const fn precision(&self) -> Precision {
        self.precision
    }

    /// Underlying [`GroovaGpu`] runtime.
    #[must_use]
    pub fn gpu(&self) -> &Arc<GroovaGpu> {
        &self.gpu
    }

    /// Producer configuration.
    #[must_use]
    pub const fn config(&self) -> &GroovaConfig {
        &self.config
    }

    /// Tokenizer reference.
    #[must_use]
    pub const fn tokenizer(&self) -> &GroovaTokenizer {
        &self.tokenizer
    }

    /// Total GPU weight footprint in bytes (excluding KV caches and scratch).
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.base_lm.byte_len()
            + self.residual_lm.byte_len()
            + self.abc_head.byte_len()
            + self.feat_encoder.byte_len()
            + self.feat_decoder.byte_len()
            + self.fsq_in.byte_len()
            + self.fsq_out.byte_len()
            + self.lm_to_dit_proj.byte_len()
            + self.res_to_dit_proj.byte_len()
            + self.fusion_concat_proj.byte_len()
            + self.stop_proj.byte_len()
            + self.stop_head.byte_len()
            + self.msvae.byte_len()
    }

    /// Generates a complete 48 kHz stereo song synchronously.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on validation, budget, numerical, or GPU failure.
    pub fn generate(&self, req: &GenerationRequest) -> Result<GenerationOutput> {
        let never_cancel = AtomicBool::new(false);
        self.generate_with_cancel(req, &never_cancel)
    }

    /// Generates a complete 48 kHz stereo song synchronously, polling `cancel` between ABC
    /// tokens, AR patches, and MSVAE decode so callers can abort cleanly.
    ///
    /// # Errors
    /// Returns [`GroovaError::Cancelled`] if `cancel` is set, or another [`GroovaError`] on
    /// validation, budget, numerical, or GPU failure.
    pub fn generate_with_cancel(
        &self,
        req: &GenerationRequest,
        cancel: &AtomicBool,
    ) -> Result<GenerationOutput> {
        self.generate_with_progress(req, cancel, |_| {})
    }

    /// Generates a complete 48 kHz stereo song synchronously with cooperative cancellation and
    /// fine-grained [`ProgressEvent`] callbacks for SSE/Studio progress bars.
    ///
    /// # Errors
    /// Returns [`GroovaError::Cancelled`] if `cancel` is set, or another [`GroovaError`] on
    /// validation, budget, numerical, or GPU failure.
    pub fn generate_with_progress<F>(
        &self,
        req: &GenerationRequest,
        cancel: &AtomicBool,
        mut on_progress: F,
    ) -> Result<GenerationOutput>
    where
        F: FnMut(ProgressEvent),
    {
        req.validate(self.config.max_length, self.config.abc_max_tokens)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(GroovaError::Cancelled);
        }
        let t_total = Instant::now();
        let mut ws = self
            .workspace
            .lock()
            .map_err(|_| GroovaError::Shape("engine workspace mutex poisoned".to_owned()))?;

        let mut rng = StdRng::seed_from_u64(req.seed);
        let (prefix_ids, abc_tokens, abc_truncated, abc_cot_ms) =
            self.prepare_prefix_and_abc(&mut ws, req, &mut rng, cancel, &mut on_progress)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(GroovaError::Cancelled);
        }

        on_progress(ProgressEvent::Prefill {
            prefix_tokens: prefix_ids.len(),
        });
        let t_prefill = Instant::now();
        self.prefill_both_lms(&mut ws, &prefix_ids)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_span = FlowHeadDiT::sway_t_span(req.inference_timesteps, 1.0);
        self.feat_decoder
            .precompute_timestep_table(&self.gpu, &ws.dit_scratch, &t_span)?;
        let cond_len = self.config.dit_config.cond_history_patches * self.config.patch_size;
        ws.dit_scratch
            .reset_history(&self.gpu, cond_len, self.config.feat_dim)?;

        let patch_elems = self.config.patch_size * self.config.feat_dim;
        let mut all_latents = Vec::with_capacity(req.max_len.min(1200) * patch_elems);
        let t_ar = Instant::now();
        let mut patches_generated = 0usize;

        for step in 0..req.max_len {
            if cancel.load(Ordering::Relaxed) {
                return Err(GroovaError::Cancelled);
            }
            let (patch_f32, should_stop) =
                self.run_single_ar_patch(&mut ws, req, &t_span, step, &mut rng)?;
            all_latents.extend_from_slice(&patch_f32);
            patches_generated += 1;
            on_progress(ProgressEvent::PatchGenerated {
                patches_generated,
                target_patches: req.max_len,
                decoded_frames: patches_generated * self.config.patch_size,
            });
            if step > req.min_len && should_stop {
                break;
            }
        }
        let ar_loop_ms = t_ar.elapsed().as_secs_f64() * 1000.0;
        if cancel.load(Ordering::Relaxed) {
            return Err(GroovaError::Cancelled);
        }

        let total_frames = patches_generated * self.config.patch_size;
        on_progress(ProgressEvent::DecodingAudio { total_frames });
        let t_msvae = Instant::now();
        let stereo_f32 = self
            .msvae
            .decode_tiled(&self.gpu, &all_latents, total_frames)?;
        let msvae_ms = t_msvae.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let audio_duration_secs = (stereo_f32[0].len() as f64) / f64::from(GROOVA_SAMPLE_RATE);

        Ok(GenerationOutput {
            stereo_f32,
            abc_tokens,
            abc_truncated,
            timings: StageTimings {
                abc_cot_ms,
                prefill_ms,
                ar_loop_ms,
                msvae_ms,
                total_ms,
                patches_generated,
                audio_duration_secs,
            },
        })
    }

    /// Generates a 48 kHz stereo song in streaming overlap-cropped PCM16 chunks, invoking
    /// `on_chunk` as each chunk finishes decoding.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on validation, budget, numerical, or GPU failure.
    pub fn generate_streaming<F>(
        &self,
        req: &GenerationRequest,
        mut on_chunk: F,
    ) -> Result<StageTimings>
    where
        F: FnMut(StreamAudioChunk) -> Result<()>,
    {
        req.validate(self.config.max_length, self.config.abc_max_tokens)?;
        let t_total = Instant::now();
        let mut ws = self
            .workspace
            .lock()
            .map_err(|_| GroovaError::Shape("engine workspace mutex poisoned".to_owned()))?;

        let mut rng = StdRng::seed_from_u64(req.seed);
        let never_cancel = AtomicBool::new(false);
        let (prefix_ids, _abc, _trunc, abc_cot_ms) =
            self.prepare_prefix_and_abc(&mut ws, req, &mut rng, &never_cancel, &mut |_| {})?;

        let t_prefill = Instant::now();
        self.prefill_both_lms(&mut ws, &prefix_ids)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_span = FlowHeadDiT::sway_t_span(req.inference_timesteps, 1.0);
        self.feat_decoder
            .precompute_timestep_table(&self.gpu, &ws.dit_scratch, &t_span)?;
        let cond_len = self.config.dit_config.cond_history_patches * self.config.patch_size;
        ws.dit_scratch
            .reset_history(&self.gpu, cond_len, self.config.feat_dim)?;

        let mut stream_state = StreamingMsvaeState::new(
            self.config.feat_dim,
            req.streaming_chunk_seconds,
            STREAM_OVERLAP_FRAMES,
            req.normalize,
        );
        let mut ar_loop_ms = 0.0_f64;
        let mut msvae_ms = 0.0_f64;
        let mut patches_generated = 0usize;
        let mut total_audio_samples = 0usize;

        for step in 0..req.max_len {
            let t_step = Instant::now();
            let (patch_f32, should_stop) =
                self.run_single_ar_patch(&mut ws, req, &t_span, step, &mut rng)?;
            ar_loop_ms += t_step.elapsed().as_secs_f64() * 1000.0;
            patches_generated += 1;

            let t_dec = Instant::now();
            let ready = stream_state.push_frames(
                &self.msvae,
                &self.gpu,
                &patch_f32,
                self.config.patch_size,
            )?;
            msvae_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
            for chunk in ready {
                total_audio_samples += chunk.num_frames;
                on_chunk(chunk)?;
            }

            if step > req.min_len && should_stop {
                break;
            }
        }

        let t_flush = Instant::now();
        let final_chunks = stream_state.finish(&self.msvae, &self.gpu)?;
        msvae_ms += t_flush.elapsed().as_secs_f64() * 1000.0;
        for chunk in final_chunks {
            total_audio_samples += chunk.num_frames;
            on_chunk(chunk)?;
        }

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let audio_duration_secs = (total_audio_samples as f64) / f64::from(GROOVA_SAMPLE_RATE);

        Ok(StageTimings {
            abc_cot_ms,
            prefill_ms,
            ar_loop_ms,
            msvae_ms,
            total_ms,
            patches_generated,
            audio_duration_secs,
        })
    }

    fn prepare_prefix_and_abc<F>(
        &self,
        ws: &mut EngineWorkspace,
        req: &GenerationRequest,
        rng: &mut StdRng,
        cancel: &AtomicBool,
        on_progress: &mut F,
    ) -> Result<(Vec<u32>, Vec<u32>, bool, f64)>
    where
        F: FnMut(ProgressEvent),
    {
        let style_ids = self.tokenizer.encode_style_prompt(&req.style_prompt)?;
        let lyrics_ids = self.tokenizer.encode_lyrics(&req.lyrics)?;

        let (abc_tokens, abc_truncated, abc_cot_ms) = if req.cot {
            if !self.config.abc_enabled {
                return Err(GroovaError::InvalidInput(
                    "this checkpoint was not trained with ABC CoT support".to_owned(),
                ));
            }
            let t0 = Instant::now();
            let abc_prefix = self.tokenizer.build_abc_prefix(&style_ids, &lyrics_ids)?;
            let max_needed = abc_prefix.len() + req.abc_max_tokens + 2 + req.max_len;
            if max_needed > self.config.max_length {
                return Err(GroovaError::BudgetExceeded {
                    requested: max_needed,
                    max_length: self.config.max_length,
                });
            }
            let (toks, trunc) =
                self.generate_abc_tokens(ws, &abc_prefix, req, rng, cancel, on_progress)?;
            (toks, trunc, t0.elapsed().as_secs_f64() * 1000.0)
        } else {
            (Vec::new(), false, 0.0)
        };

        let prefix_ids = self.tokenizer.build_audio_prefix(
            &style_ids,
            &lyrics_ids,
            req.cot.then_some(abc_tokens.as_slice()),
        )?;
        let total_budget = prefix_ids.len() + req.max_len;
        if total_budget > self.config.max_length {
            return Err(GroovaError::BudgetExceeded {
                requested: total_budget,
                max_length: self.config.max_length,
            });
        }
        Ok((prefix_ids, abc_tokens, abc_truncated, abc_cot_ms))
    }

    fn generate_abc_tokens<F>(
        &self,
        ws: &mut EngineWorkspace,
        abc_prefix: &[u32],
        req: &GenerationRequest,
        rng: &mut StdRng,
        cancel: &AtomicBool,
        on_progress: &mut F,
    ) -> Result<(Vec<u32>, bool)>
    where
        F: FnMut(ProgressEvent),
    {
        let abc_end = self
            .tokenizer
            .special_tokens()
            .abc_end_token
            .ok_or_else(|| GroovaError::Config("missing abc_end_token".to_owned()))?;
        let vocab = self.config.lm_config.vocab_size;
        let h = self.config.lm_config.hidden_size;

        ws.base_kv.reset(&self.gpu)?;
        self.prefill_base_only(ws, abc_prefix)?;

        let mut tokens = Vec::new();
        let embed = self
            .base_lm
            .embed_tokens
            .as_ref()
            .ok_or_else(|| GroovaError::Config("base_lm missing embed_tokens".to_owned()))?;

        for step in 0..req.abc_max_tokens {
            if cancel.load(Ordering::Relaxed) {
                return Err(GroovaError::Cancelled);
            }
            let batch = self.gpu.begin_batch()?;
            self.abc_head.forward(
                &self.gpu,
                &batch,
                ws.lm_hidden.as_slice(),
                ws.abc_logits.as_slice(),
                1,
            )?;
            batch.commit_and_wait()?;

            let mut logits = self.gpu.read_bf16_as_f32(&ws.abc_logits, vocab)?;
            let next_tok = sample_abc_token(
                &mut logits,
                abc_end,
                tokens.is_empty(),
                req.abc_temperature,
                req.abc_top_p,
                rng,
            )?;
            if next_tok == abc_end {
                return Ok((tokens, false));
            }
            tokens.push(next_tok);
            if tokens.len() == 1 || tokens.len().is_multiple_of(16) {
                on_progress(ProgressEvent::AbcToken {
                    tokens_generated: tokens.len(),
                    max_tokens: req.abc_max_tokens,
                });
            }

            if step + 1 < req.abc_max_tokens {
                self.gpu.write_slice(&mut ws.single_tok_id, &[next_tok])?;
                let batch = self.gpu.begin_batch()?;
                embed.forward(
                    &self.gpu,
                    &batch,
                    ws.single_tok_id.as_slice(),
                    ws.base_scratch.hidden.subslice(0, h * 2)?,
                    1,
                )?;
                self.base_lm.forward_embeds(
                    &self.gpu,
                    &batch,
                    &ws.base_scratch,
                    &ws.base_kv,
                    ws.lm_hidden.as_slice(),
                    1,
                    0,
                    true,
                    true,
                )?;
                batch.commit_and_wait()?;
                ws.base_kv.seq_len += 1;
            }
        }
        Ok((tokens, true))
    }

    fn prefill_base_only(&self, ws: &mut EngineWorkspace, ids: &[u32]) -> Result<()> {
        let embed = self
            .base_lm
            .embed_tokens
            .as_ref()
            .ok_or_else(|| GroovaError::Config("base_lm missing embed_tokens".to_owned()))?;
        let h = self.config.lm_config.hidden_size;
        let chunk_max = ws.base_scratch.max_rows;
        let mut pos = 0usize;

        while pos < ids.len() {
            let len = (ids.len() - pos).min(chunk_max);
            let id_buf = self.gpu.buffer_from_slice(&ids[pos..pos + len])?;
            let out_chunk = self.gpu.alloc_buffer(len * h * 2)?;
            let batch = self.gpu.begin_batch()?;
            embed.forward(
                &self.gpu,
                &batch,
                id_buf.as_slice(),
                ws.base_scratch.hidden.subslice(0, len * h * 2)?,
                len,
            )?;
            self.base_lm.forward_embeds(
                &self.gpu,
                &batch,
                &ws.base_scratch,
                &ws.base_kv,
                out_chunk.as_slice(),
                len,
                pos,
                false,
                false,
            )?;
            batch.commit_and_wait()?;
            pos += len;
            if pos == ids.len() {
                let last_bytes = self.gpu.read_u16(&out_chunk, (len - 1) * h * 2, h)?;
                self.gpu.write_slice(&mut ws.lm_hidden, &last_bytes)?;
            }
        }
        ws.base_kv.set_pos(&self.gpu, ids.len())?;
        Ok(())
    }

    fn prefill_both_lms(&self, ws: &mut EngineWorkspace, ids: &[u32]) -> Result<()> {
        ws.base_kv.reset(&self.gpu)?;
        ws.res_kv.reset(&self.gpu)?;

        let embed = self
            .base_lm
            .embed_tokens
            .as_ref()
            .ok_or_else(|| GroovaError::Config("base_lm missing embed_tokens".to_owned()))?;
        let h = self.config.lm_config.hidden_size;
        let chunk_max = ws.base_scratch.max_rows.min(ws.res_scratch.max_rows);
        let zeros_chunk = self.gpu.alloc_zeroed(chunk_max * h * 2)?;
        let cat_chunk = self.gpu.alloc_buffer(chunk_max * 2 * h * 2)?;
        let base_out = self.gpu.alloc_buffer(chunk_max * h * 2)?;
        let res_out = self.gpu.alloc_buffer(chunk_max * h * 2)?;

        let mut pos = 0usize;
        while pos < ids.len() {
            let len = (ids.len() - pos).min(chunk_max);
            let id_buf = self.gpu.buffer_from_slice(&ids[pos..pos + len])?;
            let batch = self.gpu.begin_batch()?;

            // 1. Base LM prefill chunk
            embed.forward(
                &self.gpu,
                &batch,
                id_buf.as_slice(),
                ws.base_scratch.hidden.subslice(0, len * h * 2)?,
                len,
            )?;
            self.base_lm.forward_embeds(
                &self.gpu,
                &batch,
                &ws.base_scratch,
                &ws.base_kv,
                base_out.subslice(0, len * h * 2)?,
                len,
                pos,
                false,
                false,
            )?;

            // 2. Residual LM prefill chunk: fusion_concat_proj(cat(base_out, zeros))
            self.gpu.concat_last_bf16(
                &batch,
                base_out.subslice(0, len * h * 2)?,
                zeros_chunk.subslice(0, len * h * 2)?,
                cat_chunk.subslice(0, len * 2 * h * 2)?,
                len,
                h,
                h,
            );
            self.fusion_concat_proj.forward(
                &self.gpu,
                &batch,
                cat_chunk.subslice(0, len * 2 * h * 2)?,
                ws.res_scratch.hidden.subslice(0, len * h * 2)?,
                len,
            )?;
            self.residual_lm.forward_embeds(
                &self.gpu,
                &batch,
                &ws.res_scratch,
                &ws.res_kv,
                res_out.subslice(0, len * h * 2)?,
                len,
                pos,
                false,
                false,
            )?;

            batch.commit_and_wait()?;
            pos += len;

            if pos == ids.len() {
                let last_lm = self.gpu.read_u16(&base_out, (len - 1) * h * 2, h)?;
                let last_res = self.gpu.read_u16(&res_out, (len - 1) * h * 2, h)?;
                self.gpu.write_slice(&mut ws.lm_hidden, &last_lm)?;
                self.gpu.write_slice(&mut ws.res_hidden, &last_res)?;
            }
        }
        ws.base_kv.set_pos(&self.gpu, ids.len())?;
        ws.res_kv.set_pos(&self.gpu, ids.len())?;
        Ok(())
    }

    /// Executes one complete AR continuous acoustic patch step (`0.16 s` audio) with ZERO
    /// intermediate host synchronization across all ODE steps, encoder, history shift, stop head,
    /// base LM, FSQ, and residual LM!
    fn run_single_ar_patch(
        &self,
        ws: &mut EngineWorkspace,
        req: &GenerationRequest,
        t_span: &[f32],
        step_idx: usize,
        rng: &mut StdRng,
    ) -> Result<(Vec<f32>, bool)> {
        let h = self.config.lm_config.hidden_size;
        let dit_h = self.config.dit_config.hidden_dim;
        let patch_elems = self.config.patch_size * self.config.feat_dim;
        let cond_len = self.config.dit_config.cond_history_patches * self.config.patch_size;
        let cond_elems = cond_len * self.config.feat_dim;

        // Seed Gaussian noise for initial z_1 and history_noise on host using Box-Muller
        let z_init = sample_standard_normal_vec(rng, patch_elems);
        let z_bf16 = f32_slice_to_bf16_bytes(&z_init);
        self.gpu.write_slice(&mut ws.dit_scratch.x_f32, &z_init)?;
        self.gpu.write_slice(&mut ws.dit_scratch.x_bf16, &z_bf16)?;
        if self.config.dit_config.cfm_config.history_noise_enabled {
            let h_noise = sample_standard_normal_vec(rng, cond_elems);
            self.gpu
                .write_slice(&mut ws.dit_scratch.hist_noise_f32, &h_noise)?;
        }

        let solve_opts = CfmSolveOptions {
            n_timesteps: req.inference_timesteps,
            cfg_value: req.cfg_value,
            use_cfg_zero_star: req.use_cfg_zero_star,
            apg_switch_ratio: req.apg_switch_ratio,
            apg_eta: req.apg_eta,
            apg_momentum: req.apg_momentum,
            apg_norm_threshold: req.apg_norm_threshold,
            ode_solver: req.ode_solver,
            cfg_end_ratio: req.cfg_end_ratio,
            dit_cache_stride: req.dit_cache_stride,
        };

        // Split long ODE schedules across async-chained batches of <= 20 steps so every batch
        // stays strictly under `tensa-cuda` `MAX_GRAPH_LAUNCHES = 4,096` for automatic single-graph
        // CUDA replay with zero host-device sync between chunks!
        let mut cur_step = 1usize;
        let mut pending = Vec::new();
        while cur_step <= req.inference_timesteps {
            let end_step =
                (cur_step + MAX_ODE_STEPS_PER_GRAPH_BATCH - 1).min(req.inference_timesteps);
            let is_first = cur_step == 1;
            let is_last = end_step == req.inference_timesteps;

            let batch = self.gpu.begin_batch()?;
            if is_first {
                // mu = cat(lm_to_dit(lm_hidden), res_to_dit(res_hidden)) -> [2, dit_h]
                self.lm_to_dit_proj.forward(
                    &self.gpu,
                    &batch,
                    ws.lm_hidden.as_slice(),
                    ws.dit_h1.as_slice(),
                    1,
                )?;
                self.res_to_dit_proj.forward(
                    &self.gpu,
                    &batch,
                    ws.res_hidden.as_slice(),
                    ws.dit_h2.as_slice(),
                    1,
                )?;
                self.gpu.concat_last_bf16(
                    &batch,
                    ws.dit_h1.as_slice(),
                    ws.dit_h2.as_slice(),
                    ws.dit_mu.as_slice(),
                    1,
                    dit_h,
                    dit_h,
                );
            }

            self.feat_decoder.solve_euler_step_range(
                &self.gpu,
                &batch,
                &ws.dit_scratch,
                ws.dit_mu.as_slice(),
                t_span,
                solve_opts,
                cur_step,
                end_step,
                is_first,
            )?;

            if !is_last {
                pending.push(batch.commit_async());
            } else {
                // Tail of the AR step encoded into the same final batch (zero intermediate sync!):
                // 1. Stop head on current lm_hidden (evaluated before advancing base_lm, matching
                //    groova.py!)
                self.stop_proj.forward(
                    &self.gpu,
                    &batch,
                    ws.lm_hidden.as_slice(),
                    ws.stop_mid.as_slice(),
                    1,
                )?;
                self.gpu.bf16().silu_bf16(
                    &batch,
                    ws.stop_mid.as_slice(),
                    ws.stop_mid.as_slice(),
                    h,
                )?;
                self.stop_head.forward(
                    &self.gpu,
                    &batch,
                    ws.stop_mid.as_slice(),
                    ws.stop_logits.as_slice(),
                    1,
                )?;

                // 2. AudioFeatureEncoder(pred_feat) -> curr_embed[1, h]
                self.feat_encoder.forward(
                    &self.gpu,
                    &batch,
                    &ws.enc_scratch,
                    ws.dit_scratch.x_bf16.as_slice(),
                    ws.curr_embed.as_slice(),
                )?;

                // 3. Shift sliding history buffer on-device
                self.gpu.shift_history_f32(
                    &batch,
                    ws.dit_scratch.cond_f32.as_slice(),
                    ws.dit_scratch.cond_mask_u8.as_slice(),
                    ws.dit_scratch.x_f32.as_slice(),
                    self.config.dit_config.cond_history_patches,
                    self.config.patch_size,
                    self.config.feat_dim,
                );

                // 4. Advance Base LM (1 token, dev_pos) -> FSQ -> lm_hidden'
                self.gpu.bf16().add_scaled_bf16(
                    &batch,
                    ws.curr_embed.as_slice(),
                    ws.curr_embed.as_slice(),
                    ws.base_scratch.hidden.subslice(0, h * 2)?,
                    0.0,
                    h,
                )?;
                self.base_lm.forward_embeds(
                    &self.gpu,
                    &batch,
                    &ws.base_scratch,
                    &ws.base_kv,
                    ws.lm_hidden.as_slice(),
                    1,
                    0,
                    true,
                    true,
                )?;
                self.fsq_in.forward(
                    &self.gpu,
                    &batch,
                    ws.lm_hidden.as_slice(),
                    ws.fsq_mid.as_slice(),
                    1,
                )?;
                self.gpu.fsq_tanh_round_bf16(
                    &batch,
                    ws.fsq_mid.as_slice(),
                    self.config.scalar_quantization_latent_dim,
                    self.config.scalar_quantization_scale as f32,
                );
                self.fsq_out.forward(
                    &self.gpu,
                    &batch,
                    ws.fsq_mid.as_slice(),
                    ws.lm_hidden.as_slice(),
                    1,
                )?;

                // 5. Advance Residual LM (1 token, dev_pos): fusion_concat_proj(cat(lm_hidden',
                //    curr_embed))
                self.gpu.concat_last_bf16(
                    &batch,
                    ws.lm_hidden.as_slice(),
                    ws.curr_embed.as_slice(),
                    ws.fusion_cat.as_slice(),
                    1,
                    h,
                    h,
                );
                self.fusion_concat_proj.forward(
                    &self.gpu,
                    &batch,
                    ws.fusion_cat.as_slice(),
                    ws.res_scratch.hidden.subslice(0, h * 2)?,
                    1,
                )?;
                self.residual_lm.forward_embeds(
                    &self.gpu,
                    &batch,
                    &ws.res_scratch,
                    &ws.res_kv,
                    ws.res_hidden.as_slice(),
                    1,
                    0,
                    true,
                    true,
                )?;

                batch.commit_and_wait()?;
            }
            cur_step = end_step + 1;
        }
        for p in pending {
            p.wait()?;
        }

        ws.base_kv.seq_len += 1;
        ws.res_kv.seq_len += 1;

        let patch_f32 = self.gpu.read_f32(&ws.dit_scratch.x_f32, 0, patch_elems)?;
        if patch_f32.iter().any(|v| !v.is_finite()) {
            return Err(GroovaError::NumericalInstability {
                stage: "flow_dit",
                detail: format!("non-finite acoustic patch at AR step {step_idx}"),
            });
        }
        let should_stop = if step_idx > req.min_len {
            let logits = self.gpu.read_bf16_as_f32(&ws.stop_logits, 2)?;
            logits[1] > logits[0]
        } else {
            false
        };
        Ok((patch_f32, should_stop))
    }
}
