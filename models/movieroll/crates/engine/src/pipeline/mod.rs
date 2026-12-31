//! End-to-end MovieRoll rolling inference pipeline supporting T2V, I2V, multi-event switching,
//! Distilled (5-step) & Base (50-step + AnnealCFG), HieraKV, atomic KV recomputation,
//! incremental chunk streaming, and cooperative cancellation (`clade:RFC-170`, `clade:DES-578`).

pub mod muxer;

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Instant,
};

pub use muxer::{MuxMode, StreamingMp4Muxer};

use crate::{
    backend::AttentionPolicy,
    core::{
        AnnealCfg, ChunkAction, CompactRopeTable, DeterministicRng, DeviceMemorySnapshot,
        FlowMatchStreamingScheduler, MovieRollConfig, MovieRollError, MovieRollRequest,
        QuantFormat, RecomputeTrigger, Result, RollingQueue, SamplingMode,
        StreamingSchedulerWrapper, TaskMode, VramPlan, VramTier, VramTierPlanner,
        apply_context_noise, compute_chunk_sizes, compute_event_chunk_spans,
        select_recompute_chunks,
    },
    dit::{MovieRollDit, MovieRollDitEngine},
    text::{DEFAULT_PROMPT_CACHE_CAPACITY, EncodedPrompt, PromptEmbedLruCache, TextConditioner},
    vae::{DecoderStreamState, RgbFrame, StreamingVae},
};

/// Progress event emitted after each stage or decoded chunk.
#[derive(Debug, Clone)]
pub struct MovieRollProgress {
    /// Stage label (`text_encode`, `i2v_anchor`, `rolling`, `done`).
    pub stage: String,
    /// Completed rolling rounds so far.
    pub round: usize,
    /// Total rolling rounds planned.
    pub total_rounds: usize,
    /// Decoded pixel frames emitted so far.
    pub frames_emitted: usize,
    /// Overall completion fraction in `[0.0, 1.0]`.
    pub fraction: f32,
    /// Milliseconds spent in DiT denoising during this round.
    pub dit_ms: u64,
    /// Milliseconds spent encoding clean chunks into HieraKV during this round.
    pub kv_ms: u64,
    /// Milliseconds spent in 3D Causal VAE decoding during this round.
    pub vae_ms: u64,
    /// Milliseconds spent in `on_chunk` callback (e.g., H.264 muxing) during this round.
    pub chunk_cb_ms: u64,
}

/// One cleanly denoised and VAE-decoded video chunk emitted during streaming rollout.
#[derive(Debug, Clone)]
pub struct DecodedChunk {
    /// Zero-based global chunk index (`0` is the anchor frame in I2V or first chunk in T2V).
    pub global_chunk_index: usize,
    /// Event prompt index owning this chunk.
    pub event_index: usize,
    /// Decoded RGB24 frames for this chunk (`17`/`16` frames for T2V, `1`/`16` for I2V).
    pub frames: Vec<RgbFrame>,
}

/// Summary metrics returned by [`MovieRollPipeline::generate`].
#[derive(Debug, Clone)]
pub struct GenerationStats {
    /// Executed sampling regime.
    pub sampling_mode: SamplingMode,
    /// Selected VRAM execution plan.
    pub vram_plan: VramPlan,
    /// Total pixel frames decoded.
    pub total_frames: usize,
    /// Total chunks emitted (including I2V anchor chunk 0).
    pub chunks_emitted: usize,
    /// Number of KV recomputations executed during the rollout.
    pub kv_recompute_count: usize,
    /// Number of text prompts served from the LRU cache.
    pub prompt_cache_hits: usize,
    /// Text encoding duration in milliseconds.
    pub text_encode_ms: u64,
    /// Rolling DiT + VAE duration in milliseconds.
    pub rollout_ms: u64,
    /// Total wall-clock duration in milliseconds.
    pub total_ms: u64,
}

/// Complete MovieRoll generation pipeline owning DiT, text conditioner, streaming 3D VAE,
/// and a thread-safe [`PromptEmbedLruCache`].
#[derive(Debug)]
pub struct MovieRollPipeline {
    config: MovieRollConfig,
    quant_format: QuantFormat,
    dit: Arc<dyn MovieRollDitEngine>,
    text_conditioner: Arc<dyn TextConditioner>,
    vae: Arc<dyn StreamingVae>,
    prompt_cache: Mutex<PromptEmbedLruCache>,
    attention_policy: AttentionPolicy,
    async_vae: bool,
}

impl MovieRollPipeline {
    /// Assembles a pipeline backed by the CPU reference [`MovieRollDit`].
    #[must_use]
    pub fn new(
        config: MovieRollConfig,
        quant_format: QuantFormat,
        dit: Arc<MovieRollDit>,
        text_conditioner: Arc<dyn TextConditioner>,
        vae: Arc<dyn StreamingVae>,
    ) -> Self {
        Self::from_engine(config, quant_format, dit, text_conditioner, vae)
    }

    /// Assembles a pipeline backed by any [`MovieRollDitEngine`] (e.g., GPU `GpuMovieRollDit` or
    /// CPU `MovieRollDit`).
    #[must_use]
    pub fn from_engine(
        config: MovieRollConfig,
        quant_format: QuantFormat,
        dit: Arc<dyn MovieRollDitEngine>,
        text_conditioner: Arc<dyn TextConditioner>,
        vae: Arc<dyn StreamingVae>,
    ) -> Self {
        Self {
            config,
            quant_format,
            dit,
            text_conditioner,
            vae,
            prompt_cache: Mutex::new(PromptEmbedLruCache::new(DEFAULT_PROMPT_CACHE_CAPACITY)),
            attention_policy: AttentionPolicy::Dense,
            async_vae: true,
        }
    }

    /// Configures dense vs protected block-sparse attention (`Sparge` stable semantics).
    #[must_use]
    pub const fn with_attention_policy(mut self, policy: AttentionPolicy) -> Self {
        self.attention_policy = policy;
        self
    }

    /// Enables or disables asynchronous multi-stream VAE decode overlap on full-residency GPUs
    /// (`clade:DES-592` Round 3; enabled by default).
    #[must_use]
    pub const fn with_async_vae(mut self, enabled: bool) -> Self {
        self.async_vae = enabled;
        self
    }

    /// Returns this pipeline's configuration.
    #[must_use]
    pub const fn config(&self) -> &MovieRollConfig {
        &self.config
    }

    /// Evicts cached prompt embeddings and reusable GPU scratch buffers.
    pub fn clear_prompt_cache(&self) {
        if let Ok(mut guard) = self.prompt_cache.lock() {
            guard.clear();
        }
        self.text_conditioner.clear_cache();
        self.dit.clear_scratch();
    }

    /// Runs a full rolling generation, invoking `on_chunk` as each clean chunk is decoded and
    /// `on_progress` after every round, checking `cancel` at every round boundary.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on validation failure, VRAM budget incompatibility,
    /// cooperative cancellation, or internal invariant failure.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<FChunk, FProg>(
        &self,
        req: &MovieRollRequest,
        anchor_image: Option<&RgbFrame>,
        memory_snapshot: DeviceMemorySnapshot,
        requested_tier: VramTier,
        cancel: Option<&AtomicBool>,
        mut on_chunk: FChunk,
        mut on_progress: FProg,
    ) -> Result<GenerationStats>
    where
        FChunk: FnMut(DecodedChunk) -> Result<()>,
        FProg: FnMut(MovieRollProgress),
    {
        let t_total = Instant::now();
        req.validate(&self.config)?;
        if req.task == TaskMode::I2v && anchor_image.is_none() {
            return Err(MovieRollError::InvalidConfig(
                "I2V task requires an anchor_image first frame".to_owned(),
            ));
        }

        let vram_plan = VramTierPlanner::plan(
            memory_snapshot,
            requested_tier,
            self.quant_format,
            self.config.sampling_mode,
            self.dit.num_blocks(),
            req.stream_playback,
        )?;

        let latent_frames = req.latent_frames();
        let all_chunk_sizes = compute_chunk_sizes(latent_frames, self.config.chunk_size, req.task)?;
        let (global_offset, gen_chunk_sizes) = match req.task {
            TaskMode::T2v => (0usize, all_chunk_sizes),
            TaskMode::I2v => (
                1usize,
                all_chunk_sizes.get(1..).unwrap_or_default().to_vec(),
            ),
        };
        let event_spans = compute_event_chunk_spans(
            gen_chunk_sizes.len(),
            req.events.len(),
            self.config.sampling_mode,
        )?;

        // 1. Encode all event prompts (and optional Base negative prompt) with LRU caching.
        let t_text = Instant::now();
        let mut encoded_events: Vec<EncodedPrompt> = Vec::with_capacity(req.events.len());
        let mut prompt_cache_hits = 0usize;
        for ev in &req.events {
            if is_cancelled(cancel) {
                return Err(MovieRollError::Cancelled);
            }
            let (enc, hit) = self.encode_cached(&ev.prompt)?;
            if hit {
                prompt_cache_hits += 1;
            }
            encoded_events.push(enc);
        }
        let neg_encoded = if self.config.sampling_mode == SamplingMode::Base
            && self.config.use_cfg.unwrap_or(true)
        {
            let neg_text = req
                .negative_prompt
                .as_deref()
                .or(self.config.negative_prompt.as_deref())
                .unwrap_or("low quality, blurry");
            let (enc, _) = self.encode_cached(neg_text)?;
            Some(enc)
        } else {
            None
        };
        let text_encode_ms = t_text.elapsed().as_millis() as u64;
        if vram_plan.stage_text_encoder_release {
            self.text_conditioner.evict_weights();
        }

        // 2. Build scheduler, compact RoPE table, HieraKV cache, VAE stream state, and per-sample
        //    RNG.
        let t_rollout = Instant::now();
        let scheduler = match self.config.sampling_mode {
            SamplingMode::Distilled => FlowMatchStreamingScheduler::from_custom_timesteps(
                &self.config.effective_distilled_steps(),
                self.config.effective_shift(),
            )?,
            SamplingMode::Base => FlowMatchStreamingScheduler::new_uniform(
                self.config.effective_base_steps(),
                self.config.effective_shift(),
            )?,
        };
        let sched_wrap = StreamingSchedulerWrapper::new(scheduler, self.config.window_size)?;
        let anneal_cfg = if self.config.sampling_mode == SamplingMode::Base
            && self.config.use_cfg.unwrap_or(true)
        {
            Some(AnnealCfg::new(
                self.config.cfg_min.unwrap_or(1.0),
                self.config.cfg_max.unwrap_or(4.0),
            )?)
        } else {
            None
        };

        let lh = req.latent_height();
        let lw = req.latent_width();
        let tpf = req.tokens_per_frame();
        let arch = self.dit.arch();
        let lat_c = arch.in_channels;
        let rope_table = CompactRopeTable::new(
            self.config.max_num_latent_frames,
            lh,
            lw,
            arch.rope_dim_list,
            arch.rope_theta as f32,
        )?;
        let mut kv_cache = self.dit.new_kv_state(self.config.kv_recompute_threshold)?;
        let mut vae_state = self.vae.new_stream_state();
        let mut rng = DeterministicRng::new(req.seed);
        let context_noise = req
            .context_noise_override
            .unwrap_or_else(|| self.config.effective_context_noise());

        // History of clean decoded chunks `(latent_data, frame_count)` for P4 KV Recompute.
        let mut clean_history: Vec<(Vec<f32>, usize)> = Vec::new();
        let mut total_frames = 0usize;
        let mut chunks_emitted = 0usize;
        let mut kv_recompute_count = 0usize;

        // 3. I2V: encode anchor image (posterior mode), write chunk 0 at t=0, emit frame 0.
        if let (TaskMode::I2v, Some(img)) = (req.task, anchor_image) {
            if is_cancelled(cancel) {
                return Err(MovieRollError::Cancelled);
            }
            let anchor_latent = self
                .vae
                .encode_anchor_image_mode(img, req.width, req.height)?;
            let kv_input = match self.config.sampling_mode {
                SamplingMode::Base => anchor_latent.clone(),
                SamplingMode::Distilled => {
                    apply_context_noise(&anchor_latent, context_noise, &mut rng)?
                }
            };
            self.dit
                .encode_clean_chunk_to_kv(&kv_input, 1, &rope_table, &mut kv_cache)?;
            clean_history.push((anchor_latent.clone(), 1));
            let decoded =
                self.vae
                    .decode_chunk_streaming(&anchor_latent, 1, lh, lw, &mut vae_state)?;
            total_frames += decoded.len();
            chunks_emitted += 1;
            on_chunk(DecodedChunk {
                global_chunk_index: 0,
                event_index: 0,
                frames: decoded,
            })?;
        }

        // Event boundaries in global clean-history chunk space (offset by 1 for I2V anchor).
        let event_boundaries: Vec<(usize, usize)> = event_spans
            .iter()
            .map(|s| (s.start_chunk + global_offset, s.end_chunk + global_offset))
            .collect();

        // 4. Rolling denoising loop (with optional async multi-stream VAE overlap on full-residency
        //    GPUs so 3D Causal VAE decoding runs concurrently with the next round's DiT denoising).
        let mut queue = RollingQueue::new(
            self.config.window_size,
            global_offset,
            gen_chunk_sizes,
            &event_spans,
        )?;
        let total_rounds = queue.total_rounds();
        let mut active_latents: VecDeque<(Vec<f32>, usize)> =
            VecDeque::with_capacity(self.config.window_size);
        let mut dense_transition_remaining = 0usize;
        let use_async_vae = self.async_vae
            && vram_plan.resident_blocks == self.dit.num_blocks()
            && !vram_plan.stage_text_encoder_release;
        let max_vae_chunk = self.config.vae_stream_decode_max_chunk_size.max(1);
        let elems_per_frame = tpf * lat_c;

        std::thread::scope(|scope| -> Result<()> {
            let (mut tx_job, rx_done, vae_worker, mut sync_vae_state) = if use_async_vae {
                let (tx_j, rx_j) = mpsc::sync_channel::<VaeDecodeJob>(1);
                let (tx_d, rx_d) = mpsc::channel::<Result<(DecodedChunk, u64)>>();
                let vae_ref = Arc::clone(&self.vae);
                let worker = scope.spawn(move || {
                    let mut worker_vae_state = vae_state;
                    while let Ok(job) = rx_j.recv() {
                        if is_cancelled(cancel) {
                            let _ = tx_d.send(Err(MovieRollError::Cancelled));
                            break;
                        }
                        let t_v = Instant::now();
                        let res = decode_chunk_subsplit(
                            vae_ref.as_ref(),
                            &job.clean_latent,
                            job.clean_frames,
                            max_vae_chunk,
                            elems_per_frame,
                            lh,
                            lw,
                            &mut worker_vae_state,
                        )
                        .map(|frames| {
                            (
                                DecodedChunk {
                                    global_chunk_index: job.global_chunk_index,
                                    event_index: job.event_index,
                                    frames,
                                },
                                t_v.elapsed().as_millis() as u64,
                            )
                        });
                        let is_err = res.is_err();
                        if tx_d.send(res).is_err() || is_err {
                            break;
                        }
                    }
                });
                (Some(tx_j), Some(rx_d), Some(worker), None)
            } else {
                (None, None, None, Some(vae_state))
            };

            let loop_res: Result<()> = (|| {
                while let Some(plan) = queue.next_round()? {
                    if is_cancelled(cancel) {
                        return Err(MovieRollError::Cancelled);
                    }

                    if let Some(pushed) = plan.pushed_chunk {
                        let mut noise = vec![0.0_f32; pushed.latent_frames * tpf * lat_c];
                        rng.fill_normal_f32(&mut noise);
                        active_latents.push_back((noise, pushed.latent_frames));
                    }

                    let chunk_frames_and_ages: Vec<(usize, usize)> = plan
                        .active_window
                        .iter()
                        .map(|c| (c.latent_frames, c.age_slots))
                        .collect();
                    let window_frames: usize = chunk_frames_and_ages.iter().map(|&(f, _)| f).sum();
                    let event_cond =
                        encoded_events.get(plan.active_event_index).ok_or_else(|| {
                            MovieRollError::Invariant("active event index OOB".to_owned())
                        })?;
                    let text_cond = event_cond.as_text_condition();
                    let in_transition = dense_transition_remaining > 0;

                    // Concatenate active window latents into contiguous
                    // `[window_frames * tpf * lat_c]`.
                    let t_dit = Instant::now();
                    let mut window_buf = Vec::with_capacity(window_frames * tpf * lat_c);
                    for (buf, _) in &active_latents {
                        window_buf.extend_from_slice(buf);
                    }

                    for local_step in 0..sched_wrap.steps_per_window() {
                        if is_cancelled(cancel) {
                            return Err(MovieRollError::Cancelled);
                        }
                        let step_spec =
                            sched_wrap.window_step_spec(&chunk_frames_and_ages, local_step)?;
                        let mut velocity = self.dit.denoise_window(
                            &window_buf,
                            window_frames,
                            &step_spec.frame_timesteps,
                            &text_cond,
                            &rope_table,
                            &kv_cache,
                            self.attention_policy,
                            in_transition,
                        )?;

                        if let (Some(cfg), Some(neg)) = (anneal_cfg, neg_encoded.as_ref()) {
                            let neg_cond = neg.as_text_condition();
                            let uncond_vel = self.dit.denoise_window(
                                &window_buf,
                                window_frames,
                                &step_spec.frame_timesteps,
                                &neg_cond,
                                &rope_table,
                                &kv_cache,
                                self.attention_policy,
                                in_transition,
                            )?;
                            for (f, &t_val) in step_spec.frame_timesteps.iter().enumerate() {
                                let scale = cfg.scale_for_timestep(t_val);
                                let start = f * elems_per_frame;
                                let end = start + elems_per_frame;
                                if let (Some(vc), Some(vu)) =
                                    (velocity.get_mut(start..end), uncond_vel.get(start..end))
                                {
                                    for (c_val, &u_val) in vc.iter_mut().zip(vu.iter()) {
                                        *c_val = u_val + scale * (*c_val - u_val);
                                    }
                                }
                            }
                        }

                        sched_wrap.scheduler().euler_step_in_place(
                            &mut window_buf,
                            &velocity,
                            &step_spec.frame_step_indices,
                        )?;
                    }

                    // Scatter updated window latents back into per-chunk buffers.
                    let mut cursor = 0usize;
                    for (buf, frames) in &mut active_latents {
                        let len = *frames * tpf * lat_c;
                        if let Some(slice) = window_buf.get(cursor..cursor + len) {
                            buf.copy_from_slice(slice);
                        }
                        cursor += len;
                    }

                    let dit_ms = t_dit.elapsed().as_millis() as u64;
                    let mut kv_ms = 0u64;
                    let mut vae_ms = 0u64;
                    let mut chunk_cb_ms = 0u64;

                    dense_transition_remaining = dense_transition_remaining.saturating_sub(1);

                    // Drain any async VAE chunks that finished during this round's DiT step.
                    if let Some(ref rx) = rx_done {
                        while let Ok(item) = rx.try_recv() {
                            let (chunk, v_ms) = item?;
                            vae_ms = vae_ms.saturating_add(v_ms);
                            total_frames += chunk.frames.len();
                            chunks_emitted += 1;
                            let t_cb = Instant::now();
                            on_chunk(chunk)?;
                            chunk_cb_ms =
                                chunk_cb_ms.saturating_add(t_cb.elapsed().as_millis() as u64);
                        }
                    }

                    // Pop and emit clean chunk if completed this round.
                    if let Some((popped, action)) = plan.popped_clean {
                        let (clean_latent, clean_frames) =
                            active_latents.pop_front().ok_or_else(|| {
                                MovieRollError::Invariant(
                                    "active_latents empty on clean chunk pop".to_owned(),
                                )
                            })?;
                        clean_history.push((clean_latent.clone(), clean_frames));

                        let t_kv = Instant::now();
                        match action {
                            ChunkAction::EncodeToKvCache { event_transition } => {
                                if event_transition {
                                    dense_transition_remaining = match self.attention_policy {
                                        AttentionPolicy::Dense => self.config.window_size,
                                        AttentionPolicy::ProtectedBlockSparse {
                                            dense_transition_windows,
                                            ..
                                        } => dense_transition_windows,
                                    };
                                }
                                let trigger = if event_transition {
                                    Some(RecomputeTrigger::EventTransition)
                                } else if self.config.kv_recompute_enabled
                                    && kv_cache.should_recompute_on_threshold()
                                {
                                    Some(RecomputeTrigger::ThresholdReached)
                                } else {
                                    None
                                };

                                let did_recompute = if let Some(trig) = trigger
                                    && self.config.kv_recompute_enabled
                                {
                                    let sel = select_recompute_chunks(
                                        clean_history.len(),
                                        &event_boundaries,
                                        self.config.kv_recompute_recent_k,
                                        trig,
                                        self.config.sampling_mode,
                                    )?;
                                    if sel.should_recompute {
                                        let mut noised_storage: Vec<(Vec<f32>, usize)> =
                                            Vec::with_capacity(sel.kept_chunk_indices.len());
                                        for &idx in &sel.kept_chunk_indices {
                                            let (lat, frames) =
                                                clean_history.get(idx).ok_or_else(|| {
                                                    MovieRollError::Invariant(
                                                        "recompute chunk index OOB".to_owned(),
                                                    )
                                                })?;
                                            let perturbed = if idx == 0
                                                && req.task == TaskMode::I2v
                                                && self.config.sampling_mode == SamplingMode::Base
                                            {
                                                lat.clone()
                                            } else {
                                                apply_context_noise(lat, context_noise, &mut rng)?
                                            };
                                            noised_storage.push((perturbed, *frames));
                                        }
                                        let kept_refs: Vec<(&[f32], usize)> = noised_storage
                                            .iter()
                                            .map(|(v, f)| (v.as_slice(), *f))
                                            .collect();
                                        self.dit.recompute_kv_cache(
                                            &kept_refs,
                                            &rope_table,
                                            &mut kv_cache,
                                        )?;
                                        kv_recompute_count += 1;
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                };

                                if !did_recompute {
                                    let kv_input = apply_context_noise(
                                        &clean_latent,
                                        context_noise,
                                        &mut rng,
                                    )?;
                                    self.dit.encode_clean_chunk_to_kv(
                                        &kv_input,
                                        clean_frames,
                                        &rope_table,
                                        &mut kv_cache,
                                    )?;
                                }
                            }
                            ChunkAction::EmitFinalSkipKv => {}
                        }
                        kv_ms = t_kv.elapsed().as_millis() as u64;

                        if let Some(ref tx) = tx_job {
                            if tx
                                .send(VaeDecodeJob {
                                    clean_latent,
                                    clean_frames,
                                    global_chunk_index: popped.global_chunk_index,
                                    event_index: popped.event_index,
                                })
                                .is_err()
                            {
                                // Surface the underlying worker error from `rx_done`.
                                if let Some(ref rx) = rx_done
                                    && let Ok(res) = rx.recv()
                                {
                                    let _ = res?;
                                }
                                return Err(MovieRollError::Invariant(
                                    "async VAE worker channel closed unexpectedly".to_owned(),
                                ));
                            }
                        } else if let Some(ref mut st) = sync_vae_state {
                            let t_vae = Instant::now();
                            let decoded = decode_chunk_subsplit(
                                self.vae.as_ref(),
                                &clean_latent,
                                clean_frames,
                                max_vae_chunk,
                                elems_per_frame,
                                lh,
                                lw,
                                st,
                            )?;
                            vae_ms = t_vae.elapsed().as_millis() as u64;
                            total_frames += decoded.len();
                            chunks_emitted += 1;
                            let t_cb = Instant::now();
                            on_chunk(DecodedChunk {
                                global_chunk_index: popped.global_chunk_index,
                                event_index: popped.event_index,
                                frames: decoded,
                            })?;
                            chunk_cb_ms = t_cb.elapsed().as_millis() as u64;
                        }
                    }

                    let done_rounds = plan.round_index + 1;
                    // On the final round, close the VAE queue and drain remaining decoded chunks so
                    // the final progress event reports the exact final frame count.
                    if done_rounds == total_rounds {
                        drop(tx_job.take());
                        if let Some(ref rx) = rx_done {
                            while let Ok(item) = rx.recv() {
                                let (chunk, v_ms) = item?;
                                vae_ms = vae_ms.saturating_add(v_ms);
                                total_frames += chunk.frames.len();
                                chunks_emitted += 1;
                                let t_cb = Instant::now();
                                on_chunk(chunk)?;
                                chunk_cb_ms =
                                    chunk_cb_ms.saturating_add(t_cb.elapsed().as_millis() as u64);
                            }
                        }
                    }

                    on_progress(MovieRollProgress {
                        stage: "rolling".to_owned(),
                        round: done_rounds,
                        total_rounds,
                        frames_emitted: total_frames,
                        fraction: (done_rounds as f32) / (total_rounds.max(1) as f32),
                        dit_ms,
                        kv_ms,
                        vae_ms,
                        chunk_cb_ms,
                    });
                }
                Ok(())
            })();

            drop(tx_job);
            if loop_res.is_ok()
                && let Some(ref rx) = rx_done
            {
                while let Ok(item) = rx.recv() {
                    let (chunk, _) = item?;
                    total_frames += chunk.frames.len();
                    chunks_emitted += 1;
                    on_chunk(chunk)?;
                }
            }
            if let Some(worker) = vae_worker {
                worker.join().map_err(|_| {
                    MovieRollError::Invariant("async VAE worker thread panicked".to_owned())
                })?;
            }
            loop_res
        })?;

        self.dit.clear_scratch();
        let rollout_ms = t_rollout.elapsed().as_millis() as u64;
        let total_ms = t_total.elapsed().as_millis() as u64;

        Ok(GenerationStats {
            sampling_mode: self.config.sampling_mode,
            vram_plan,
            total_frames,
            chunks_emitted,
            kv_recompute_count,
            prompt_cache_hits,
            text_encode_ms,
            rollout_ms,
            total_ms,
        })
    }

    fn encode_cached(&self, prompt: &str) -> Result<(EncodedPrompt, bool)> {
        let key = PromptEmbedLruCache::cache_key(prompt, self.config.text_len, self.dit.has_byt5());
        if let Ok(mut guard) = self.prompt_cache.lock()
            && let Some(hit) = guard.get(&key)
        {
            return Ok((hit, true));
        }
        let encoded = self
            .text_conditioner
            .encode_prompt(prompt, self.config.text_len)?;
        if let Ok(mut guard) = self.prompt_cache.lock() {
            guard.insert(key, encoded.clone());
        }
        Ok((encoded, false))
    }
}

struct VaeDecodeJob {
    clean_latent: Vec<f32>,
    clean_frames: usize,
    global_chunk_index: usize,
    event_index: usize,
}

#[allow(clippy::too_many_arguments)]
fn decode_chunk_subsplit(
    vae: &dyn StreamingVae,
    clean_latent: &[f32],
    clean_frames: usize,
    max_vae_chunk: usize,
    elems_per_frame: usize,
    lh: usize,
    lw: usize,
    vae_state: &mut DecoderStreamState,
) -> Result<Vec<RgbFrame>> {
    let mut decoded = Vec::new();
    let mut f_off = 0usize;
    while f_off < clean_frames {
        let sub_frames = (clean_frames - f_off).min(max_vae_chunk);
        let sub_slice = clean_latent
            .get(f_off * elems_per_frame..(f_off + sub_frames) * elems_per_frame)
            .ok_or_else(|| {
                MovieRollError::Invariant("VAE sub-chunk latent slice OOB".to_owned())
            })?;
        let mut sub_frames_rgb =
            vae.decode_chunk_streaming(sub_slice, sub_frames, lh, lw, vae_state)?;
        decoded.append(&mut sub_frames_rgb);
        f_off += sub_frames;
    }
    Ok(decoded)
}

fn is_cancelled(flag: Option<&AtomicBool>) -> bool {
    flag.is_some_and(|f| f.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::{EventPrompt, MovieRollArchConfig},
        text::DeterministicTextConditioner,
        vae::{SyntheticStreamingVae, VaeConfig},
    };

    fn make_mini_pipeline(
        mode: SamplingMode,
        task: TaskMode,
        int8: bool,
        recompute_threshold: usize,
    ) -> MovieRollPipeline {
        let arch = MovieRollArchConfig {
            in_channels: 4,
            out_channels: 4,
            mm_double_blocks_depth: 4,
            rope_dim_list: [4, 6, 6],
            hidden_size: 32,
            heads_num: 2,
            mlp_width_ratio: 2,
            patch_size: [1, 1, 1],
            text_states_dim: 16,
            rope_theta: 256,
        };
        let mut cfg = match mode {
            SamplingMode::Distilled => MovieRollConfig::distilled_default(task),
            SamplingMode::Base => MovieRollConfig::base_default(),
        };
        cfg.height = 128;
        cfg.width = 128;
        cfg.chunk_size = 2;
        cfg.window_size = 2;
        cfg.full_history_block_num = 2;
        cfg.kv_recompute_threshold = recompute_threshold;
        cfg.kv_recompute_recent_k = 1;
        if mode == SamplingMode::Distilled {
            cfg.denoising_step_list = Some(vec![1000, 500]);
        } else {
            cfg.num_inference_steps = Some(4);
        }

        let dit = MovieRollDit::new_synthetic(arch, 2, int8).unwrap_or_else(|_| unreachable!());
        let text = DeterministicTextConditioner::new(16, None);
        let vae_cfg = VaeConfig {
            ffactor_spatial: 16,
            ffactor_temporal: 4,
            latent_channels: 4,
            ..VaeConfig::default()
        };
        let vae = SyntheticStreamingVae::new(vae_cfg);

        MovieRollPipeline::new(
            cfg,
            if int8 {
                QuantFormat::Int8RowwiseW8A8
            } else {
                QuantFormat::Bf16
            },
            Arc::new(dit),
            Arc::new(text),
            Arc::new(vae),
        )
    }

    fn mac_snapshot() -> DeviceMemorySnapshot {
        DeviceMemorySnapshot {
            total_bytes: 64 * 1024 * 1024 * 1024,
            available_bytes: 48 * 1024 * 1024 * 1024,
            unified_memory: true,
        }
    }

    #[test]
    fn test_e2e_distilled_t2v_multi_event_and_kv_recompute() {
        let pipe = make_mini_pipeline(SamplingMode::Distilled, TaskMode::T2v, true, 3);
        // chunk_size=2 -> step_unit = 4*2 = 8 -> num_frames = 8*5 + 1 = 41 (11 latent frames, 5
        // chunks)
        let req = MovieRollRequest {
            events: vec![
                EventPrompt::new("A fox runs through snow.").unwrap_or_else(|_| unreachable!()),
                EventPrompt::new("The fox leaps over a fallen log.")
                    .unwrap_or_else(|_| unreachable!()),
            ],
            task: TaskMode::T2v,
            width: 128,
            height: 128,
            num_frames: 41,
            fps: 24.0,
            seed: 930,
            context_noise_override: None,
            negative_prompt: None,
            stream_playback: true,
        };

        let mut chunks = Vec::new();
        let stats = pipe.generate(
            &req,
            None,
            mac_snapshot(),
            VramTier::Auto,
            None,
            |c| {
                chunks.push(c);
                Ok(())
            },
            |_| {},
        );
        assert!(stats.is_ok(), "T2V rollout failed: {stats:?}");
        if let Ok(s) = stats {
            assert_eq!(s.total_frames, 41);
            assert_eq!(s.chunks_emitted, 5);
            assert!(
                s.kv_recompute_count >= 1,
                "expected KV recompute on event/threshold"
            );
        }
        assert_eq!(chunks.len(), 5);
        assert_eq!(chunks.iter().map(|c| c.frames.len()).sum::<usize>(), 41);

        // Second run with same prompts hits prompt LRU cache.
        let stats2 = pipe.generate(
            &req,
            None,
            mac_snapshot(),
            VramTier::Auto,
            None,
            |_| Ok(()),
            |_| {},
        );
        assert!(stats2.is_ok());
        assert_eq!(
            stats2.unwrap_or_else(|_| unreachable!()).prompt_cache_hits,
            2
        );
    }

    #[test]
    fn test_e2e_distilled_i2v_anchor_and_base_anneal_cfg_and_cancel() {
        let pipe_i2v = make_mini_pipeline(SamplingMode::Distilled, TaskMode::I2v, false, 10);
        let anchor =
            RgbFrame::new(128, 128, vec![180u8; 128 * 128 * 3]).unwrap_or_else(|_| unreachable!());
        let req_i2v = MovieRollRequest {
            events: vec![
                EventPrompt::new("Camera slowly orbits the subject.")
                    .unwrap_or_else(|_| unreachable!()),
            ],
            task: TaskMode::I2v,
            width: 128,
            height: 128,
            num_frames: 25, // 8*3 + 1 -> 7 latent frames -> chunks [1, 2, 2, 2]
            fps: 24.0,
            seed: 42,
            context_noise_override: None,
            negative_prompt: None,
            stream_playback: false,
        };
        let mut i2v_chunks = Vec::new();
        let res = pipe_i2v.generate(
            &req_i2v,
            Some(&anchor),
            mac_snapshot(),
            VramTier::Auto,
            None,
            |c| {
                i2v_chunks.push(c);
                Ok(())
            },
            |_| {},
        );
        assert!(res.is_ok(), "I2V rollout failed: {res:?}");
        if let Ok(s) = res {
            assert_eq!(s.total_frames, 25);
            assert_eq!(s.chunks_emitted, 4); // anchor chunk 0 + 3 generated chunks
        }
        assert_eq!(i2v_chunks.first().map(|c| c.frames.len()), Some(1));

        // Base mode with AnnealCFG
        let pipe_base = make_mini_pipeline(SamplingMode::Base, TaskMode::T2v, false, 10);
        let req_base = MovieRollRequest {
            events: vec![
                EventPrompt::new("Ocean waves crashing at sunset.")
                    .unwrap_or_else(|_| unreachable!()),
            ],
            task: TaskMode::T2v,
            width: 128,
            height: 128,
            num_frames: 17,
            fps: 24.0,
            seed: 7,
            context_noise_override: None,
            negative_prompt: Some("blurry".to_owned()),
            stream_playback: false,
        };
        let res_base = pipe_base.generate(
            &req_base,
            None,
            mac_snapshot(),
            VramTier::Auto,
            None,
            |_| Ok(()),
            |_| {},
        );
        assert!(
            res_base.is_ok(),
            "Base AnnealCFG rollout failed: {res_base:?}"
        );
        assert_eq!(res_base.unwrap_or_else(|_| unreachable!()).total_frames, 17);

        // Cooperative cancellation mid-run
        let cancel = AtomicBool::new(true);
        let cancelled = pipe_base.generate(
            &req_base,
            None,
            mac_snapshot(),
            VramTier::Auto,
            Some(&cancel),
            |_| Ok(()),
            |_| {},
        );
        assert!(matches!(cancelled, Err(MovieRollError::Cancelled)));
    }
}
