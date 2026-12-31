//! Main GPU actor event loop (`qwen4-gpu`): model startup/warmup, idle keepwarm heartbeat,
//! micro-window burst coalescing, packed multi-prompt prefill, admission scheduling, chunked
//! prefill, and solo/batched decode dispatch.
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use tensa_core::Backend;
use tensa_qwen4::{
    core::ServerConfig,
    engine::{
        BatchedDecodeWorkspace, DEFAULT_VISION_EMBED_CACHE_BYTES, DefaultBackend, ModelLoadOptions,
        PrefillAcceleratorFactory, StreamStepOutcome, VisionEmbedCache,
    },
};
use tokio::sync::oneshot;

use super::{
    ActorCommand, ActorError, EngineBackend, EngineCache, EngineInfo, EngineModel, EngineSession,
    GenerateCommand, LivenessGuard, MAX_CONSECUTIVE_SHORT_ADMITS, PREFILL_CHUNK_QUANTUM,
    SOLO_DECODE_QUANTUM, TokenEvent,
    commands::dispatch_or_enqueue,
    default_max_active_sessions, default_prefix_cache_tokens, keepwarm_interval_from_env,
    prefix::PrefixCache,
    scheduler::select_next_admissible_with_stats,
    session::{
        ActiveSession, classify_checkpoints, finalize_generation, handle_session_outcome,
        start_active_session, step_solo_session,
    },
    state_pool::StatePool,
    update_gpu_metrics,
};
use crate::qwen4::{metrics::ServerMetrics, prefix_disk::prefix_disk_budget_bytes_from_env};

pub(super) struct ActorLoopState {
    pub(super) model: EngineModel,
    pub(super) cfg: ServerConfig,
    pub(super) eos_ids: Vec<u32>,
    pub(super) message_end_tokens: Vec<u32>,
    pub(super) metrics: Arc<ServerMetrics>,
    pub(super) peak_gpu_bytes: usize,
    pub(super) max_active_sessions: usize,
    pub(super) state_pool: StatePool,
    pub(super) prefix_cache: PrefixCache,
    pub(super) vision_embed_cache: VisionEmbedCache,
    pub(super) pending_gens: VecDeque<GenerateCommand>,
    pub(super) active_sessions: Vec<ActiveSession>,
    pub(super) batched_ws: Option<BatchedDecodeWorkspace<EngineBackend>>,
    pub(super) prefill_cursor: usize,
    pub(super) consecutive_short_prefills: usize,
    pub(super) consecutive_short_admits: usize,
    pub(super) keepwarm_interval: Duration,
    pub(super) pad_caches: Vec<EngineCache>,
    pub(super) pad_bucket: usize,
    pub(super) adaptive_mtp: tensa_qwen4::engine::AdaptiveMtpController,
    pub(super) adaptive_dflash2: tensa_qwen4::engine::AdaptiveDFlash2Controller,
    pub(super) rx: flume::Receiver<ActorCommand>,
    pub(super) shutdown: Arc<AtomicBool>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gpu_thread(
    shared_backend: Option<Arc<DefaultBackend>>,
    cfg: ServerConfig,
    metrics: Arc<ServerMetrics>,
    message_end_tokens: Vec<u32>,
    prefill_accelerator: Option<Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>>,
    rx: flume::Receiver<ActorCommand>,
    shutdown: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    ready_tx: oneshot::Sender<anyhow::Result<(EngineInfo, u64, Option<String>)>>,
) {
    let _liveness = LivenessGuard(alive);

    let load_start = Instant::now();
    let dflash2_format = cfg
        .dflash2_format
        .as_deref()
        .and_then(tensa_qwen4::engine::DFlash2WeightFormat::parse)
        .unwrap_or_else(tensa_qwen4::engine::DFlash2WeightFormat::from_env);
    let load_opts = ModelLoadOptions {
        dense_bits: cfg.dense_bits,
        vocab_filter: cfg.vocab_filter,
        lm_head_bits: cfg.lm_head_bits,
        ple_bits: cfg.ple_bits,
        ple_resident: cfg.ple_resident,
        ple_disk: cfg.ple_disk,
        tokenizer_path: cfg.tokenizer_path.clone(),
        include_mtp: cfg.mtp_enabled,
        paged_kv_policy: cfg.qwen4_paged_kv,
        paged_kv_threshold: cfg.qwen4_paged_kv_threshold,
        paged_kv_hot_tokens: cfg.qwen4_kv_hot_tokens,
        paged_kv_spill_dir: cfg.qwen4_kv_spill_dir.clone(),
        kv_snapshot_dir: cfg.qwen4_kv_snapshot_dir.clone(),
        dflash2_dir: cfg.dflash2_dir.clone(),
        dflash2_format,
        ..ModelLoadOptions::default()
    };
    let model = match shared_backend {
        Some(ctx) => EngineModel::from_dir_on_with_accelerator(
            ctx,
            &cfg.model_dir,
            &load_opts,
            prefill_accelerator,
        ),
        None => match DefaultBackend::open() {
            Ok(ctx) => EngineModel::from_dir_on_with_accelerator(
                Arc::new(ctx),
                &cfg.model_dir,
                &load_opts,
                prefill_accelerator,
            ),
            Err(err) => Err(err.into()),
        },
    };
    let model = match model {
        Ok(m) => m,
        Err(e) => {
            let _ = ready_tx.send(Err(anyhow::Error::from(e)));
            return;
        }
    };
    let shared_ctx = model.shared_ctx();
    let load_secs = load_start.elapsed().as_secs_f64();

    let warmup_start = Instant::now();
    if let Err(e) = model.warmup() {
        let _ = ready_tx.send(Err(anyhow::Error::from(e)));
        return;
    }
    let warmup_secs = warmup_start.elapsed().as_secs_f64();

    let caps = model.device_caps();
    let working_set_bytes = model.recommended_max_working_set_bytes();
    let prefix_token_budget = cfg
        .max_prefix_cache_tokens
        .unwrap_or_else(|| default_prefix_cache_tokens(working_set_bytes));
    let state_token_budget = prefix_token_budget.max(262_144);
    let base_active_sessions = if caps.is_wide_gpu {
        const GIB: u64 = 1024 * 1024 * 1024;
        let wide_floor = if (model.gdn_state_dtype().is_compact()
            || cfg.dense_bits != tensa_qwen4::core::DenseBits::Native
            || working_set_bytes >= 60 * GIB)
            && working_set_bytes >= 36 * GIB
        {
            32
        } else {
            16
        };
        default_max_active_sessions(working_set_bytes).max(wide_floor)
    } else {
        default_max_active_sessions(working_set_bytes)
    };
    let max_active_sessions = base_active_sessions.min(cfg.max_concurrency.max(1));
    let max_prefix_cache = cfg.max_prefix_cache.min(32);

    tracing::info!(
        device = model.device_name(),
        load_secs = format_args!("{load_secs:.2}"),
        warmup_secs = format_args!("{warmup_secs:.2}"),
        dense_bits = %cfg.dense_bits,
        vocab_filter = %cfg.vocab_filter,
        active_vocab = model.active_vocab(),
        lm_head_bits = model.lm_head_bits(),
        ple_bits = %cfg.ple_bits,
        ple_resident = cfg.ple_resident,
        ple_disk = model.has_disk_ple(),
        wired_mib = model.wired_bytes() / (1024 * 1024),
        kernel_library_kb = model.kernel_library_bytes() / 1024,
        has_matrix_units = caps.has_matrix_units,
        has_native_bf16 = caps.has_native_bf16,
        is_wide_gpu = caps.is_wide_gpu,
        has_mtp = model.has_mtp(),
        has_dflash2 = model.dflash2().is_some(),
        mtp_enabled = cfg.mtp_enabled,
        mtp_draft_depth = cfg.mtp_draft_depth,
        prefix_cache_entries = max_prefix_cache,
        prefix_cache_tokens = prefix_token_budget,
        max_active_sessions,
        "qwen4-gpu actor loaded and warmed up the model"
    );

    let mut peak_gpu_bytes = model.current_allocated_bytes();
    update_gpu_metrics(&model, &metrics, &mut peak_gpu_bytes);

    let eos_ids = model.config().all_eos_token_ids();
    let info = EngineInfo {
        chip_brand: model.device_name().to_owned(),
        nax_verified: caps.has_matrix_units,
        mtp_available: model.has_mtp(),
        mtp_draft_depth: cfg.mtp_draft_depth,
        num_layers: model.config().text_config.num_hidden_layers,
        vocab_size: i32::try_from(model.config().text_config.vocab_size).unwrap_or(248_320),
        supports_vision: model.supports_vision(),
        image_token_id: model.config().image_token_id,
        vision_config: model.vision_config().cloned(),
    };
    let wired_bytes = model
        .wired_bytes()
        .max(model.current_allocated_bytes() as u64);
    let accelerator_name = model.prefill_accelerator_name().map(str::to_owned);
    if ready_tx
        .send(Ok((info, wired_bytes, accelerator_name)))
        .is_err()
    {
        return;
    }

    let state_pool = StatePool::new(cfg.max_states, state_token_budget);
    let mut prefix_cache =
        PrefixCache::with_recycle_pool(max_prefix_cache, prefix_token_budget, max_active_sessions);
    let prefix_l3_bytes = prefix_disk_budget_bytes_from_env();
    prefix_cache.configure_l3(prefix_l3_bytes, Arc::clone(&metrics));
    let batched_mtp_k_override: Option<usize> = std::env::var("TENSA_BATCHED_MTP_K")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&k| k <= 3);

    let mut st = ActorLoopState {
        model,
        cfg,
        eos_ids,
        message_end_tokens,
        metrics: Arc::clone(&metrics),
        peak_gpu_bytes,
        max_active_sessions,
        state_pool,
        prefix_cache,
        vision_embed_cache: VisionEmbedCache::new(DEFAULT_VISION_EMBED_CACHE_BYTES),
        pending_gens: VecDeque::new(),
        active_sessions: Vec::new(),
        batched_ws: None,
        prefill_cursor: 0,
        consecutive_short_prefills: 0,
        consecutive_short_admits: 0,
        keepwarm_interval: keepwarm_interval_from_env(),
        pad_caches: Vec::new(),
        pad_bucket: 0,
        adaptive_mtp: tensa_qwen4::engine::AdaptiveMtpController::new(batched_mtp_k_override),
        adaptive_dflash2: tensa_qwen4::engine::AdaptiveDFlash2Controller::from_env(),
        rx,
        shutdown,
    };

    st.run_event_loop();

    st.prefix_cache.clear_disk_l3(&st.model);
    let peak = st.peak_gpu_bytes;
    let ActorLoopState {
        model,
        batched_ws,
        active_sessions,
        pending_gens,
        state_pool,
        prefix_cache,
        pad_caches,
        ..
    } = st;
    shared_ctx.with_autoreleasepool(|| {
        drop(batched_ws);
        drop(active_sessions);
        drop(pending_gens);
        drop(pad_caches);
        drop(state_pool);
        drop(prefix_cache);
        drop(model);
    });
    metrics.set_active_states(0);
    metrics.set_gpu_memory(shared_ctx.current_allocated_bytes(), peak);
    tracing::info!(
        allocated_mib = shared_ctx.current_allocated_bytes() / (1024 * 1024),
        "qwen4-gpu actor shut down cleanly and reclaimed GPU memory"
    );
}

impl ActorLoopState {
    fn dispatch(&mut self, cmd: ActorCommand) {
        dispatch_or_enqueue(
            cmd,
            &self.model,
            &self.metrics,
            &mut self.peak_gpu_bytes,
            &mut self.state_pool,
            &mut self.prefix_cache,
            &mut self.pending_gens,
        );
    }

    fn drain_incoming(&mut self) {
        while let Ok(cmd) = self.rx.try_recv() {
            if matches!(cmd, ActorCommand::Shutdown) {
                self.shutdown.store(true, Ordering::Release);
                break;
            }
            self.dispatch(cmd);
        }
    }

    fn run_event_loop(&mut self) {
        while !self.shutdown.load(Ordering::Acquire) {
            if self.active_sessions.is_empty() && self.pending_gens.is_empty() {
                if !self.pad_caches.is_empty() {
                    for c in self.pad_caches.drain(..) {
                        self.prefix_cache.recycle_cache(c);
                    }
                    self.pad_bucket = 0;
                }
                let first = if self.keepwarm_interval > Duration::ZERO {
                    match self.rx.recv_timeout(self.keepwarm_interval) {
                        Ok(cmd) => cmd,
                        Err(flume::RecvTimeoutError::Timeout) => {
                            if let Err(err) = self.model.keepwarm_tick() {
                                tracing::debug!(error = %err, "idle keepwarm GPU tick failed");
                            } else {
                                self.metrics.record_keepwarm_tick();
                                tracing::debug!(
                                    keepwarm_ms = self.keepwarm_interval.as_millis(),
                                    "completed idle GPU residency keepwarm heartbeat"
                                );
                            }
                            continue;
                        }
                        Err(flume::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    let Ok(cmd) = self.rx.recv() else {
                        break;
                    };
                    cmd
                };
                if matches!(first, ActorCommand::Shutdown) {
                    break;
                }
                self.dispatch(first);
            }
            self.drain_incoming();
            self.coalesce_cold_burst();
            if self.shutdown.load(Ordering::Acquire) {
                break;
            }

            let burst_cold_start = self
                .active_sessions
                .iter()
                .all(|s| s.session.generated_len() <= 1);
            let has_active_prefill = self.active_sessions.iter().any(|s| s.session.is_prefill());

            if self.try_packed_batched_prefill(burst_cold_start, has_active_prefill) {
                continue;
            }

            self.admit_pending_sessions(burst_cold_start, has_active_prefill);
            if self.active_sessions.is_empty() {
                continue;
            }

            if self.step_chunked_prefill(burst_cold_start) {
                continue;
            }

            self.step_decode_dispatch();
        }
    }

    fn coalesce_cold_burst(&mut self) {
        if self.active_sessions.is_empty()
            && self.pending_gens.len() == 1
            && self.max_active_sessions > 1
            && !self.shutdown.load(Ordering::Acquire)
        {
            match self.rx.recv_timeout(Duration::from_micros(500)) {
                Ok(ActorCommand::Shutdown) => {
                    self.shutdown.store(true, Ordering::Release);
                }
                Ok(cmd) => {
                    self.dispatch(cmd);
                    self.drain_incoming();
                }
                Err(flume::RecvTimeoutError::Timeout) => {}
                Err(flume::RecvTimeoutError::Disconnected) => {
                    self.shutdown.store(true, Ordering::Release);
                }
            }
        }
        if self.active_sessions.is_empty()
            && self.pending_gens.len() >= 2
            && self.pending_gens.len() < self.max_active_sessions
            && !self.shutdown.load(Ordering::Acquire)
        {
            let coalesce_deadline = Instant::now() + Duration::from_millis(8);
            while self.pending_gens.len() < self.max_active_sessions {
                let Some(rem) = coalesce_deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                let step_wait = rem.min(Duration::from_micros(1_500));
                match self.rx.recv_timeout(step_wait) {
                    Ok(ActorCommand::Shutdown) => {
                        self.shutdown.store(true, Ordering::Release);
                        break;
                    }
                    Ok(cmd) => {
                        self.dispatch(cmd);
                        self.drain_incoming();
                    }
                    Err(_) => break,
                }
            }
        }
    }

    /// Returns `true` if the loop should `continue` immediately to pack more cold-start bursts.
    fn try_packed_batched_prefill(
        &mut self,
        burst_cold_start: bool,
        has_active_prefill: bool,
    ) -> bool {
        if has_active_prefill
            || self.active_sessions.len() + 2 > self.max_active_sessions
            || self.pending_gens.len() < 2
        {
            return false;
        }
        const PACKED_PREFILL_MAX_TOKENS: usize = 2048;
        const PACKED_PREFILL_MAX_PROMPTS: usize = 32;
        const MIN_PACK_SKIP_PREFIX_HIT: usize = 128;
        const MIN_SHARED_PREFIX_FOR_SERIAL_CLONE: usize = 128;

        let remaining_slots = self
            .max_active_sessions
            .saturating_sub(self.active_sessions.len())
            .min(PACKED_PREFILL_MAX_PROMPTS);
        let is_packable = |req: &GenerateCommand, pc: &PrefixCache| -> bool {
            let hit_len = pc.longest_match_len_mm(&req.prompt_ids, &req.image_spans);
            let major_cache_hit = hit_len >= MIN_PACK_SKIP_PREFIX_HIT;
            !req.cancel.load(Ordering::Relaxed)
                && req.image_spans.is_empty()
                && req.images.is_empty()
                && req.base_state_id.is_none()
                && req.matcher.is_none()
                && !req.prompt_ids.is_empty()
                && req.prompt_ids.len() <= PACKED_PREFILL_MAX_TOKENS
                && !major_cache_hit
                && !tensa_qwen4::engine::SamplingConfig::from_sampling_params(&req.params)
                    .has_penalties()
        };
        let shares_prefix_with_other = |idx: usize, queue: &VecDeque<GenerateCommand>| -> bool {
            let p = &queue[idx].prompt_ids;
            if p.len() < MIN_SHARED_PREFIX_FOR_SERIAL_CLONE {
                return false;
            }
            let head = &p[..MIN_SHARED_PREFIX_FOR_SERIAL_CLONE];
            queue.iter().enumerate().any(|(j, other)| {
                j != idx && other.prompt_ids.get(..MIN_SHARED_PREFIX_FOR_SERIAL_CLONE) == Some(head)
            })
        };

        let mut pack_count = 0_usize;
        let mut pack_tokens = 0_usize;
        for idx in 0..self.pending_gens.len().min(remaining_slots) {
            let req = &self.pending_gens[idx];
            if !is_packable(req, &self.prefix_cache)
                || shares_prefix_with_other(idx, &self.pending_gens)
            {
                break;
            }
            let next_toks = pack_tokens.saturating_add(req.prompt_ids.len());
            if next_toks > PACKED_PREFILL_MAX_TOKENS {
                break;
            }
            pack_tokens = next_toks;
            pack_count += 1;
        }
        if pack_count < 2 || self.model.always_uses_paged_kv() {
            return false;
        }

        let prefill_t0 = Instant::now();
        let mut batch_reqs: Vec<GenerateCommand> = Vec::with_capacity(pack_count);
        let mut batch_caches: Vec<EngineCache> = Vec::with_capacity(pack_count);
        let mut batch_prompts_i32: Vec<Vec<i32>> = Vec::with_capacity(pack_count);
        let mut alloc_ok = true;
        for _ in 0..pack_count {
            let Some(req) = self.pending_gens.pop_front() else {
                break;
            };
            self.prefix_cache.make_room_for(req.prompt_ids.len());
            let init_ctx =
                u32::try_from(req.prompt_ids.len() + req.params.max_tokens.min(512) + 64)
                    .unwrap_or(1024)
                    .next_power_of_two()
                    .max(512);
            let cache_res = match self.prefix_cache.pop_recycled_live() {
                Some(mut c) => self
                    .model
                    .reset_cache_for_batched_prefill(&mut c, init_ctx)
                    .map(|()| c),
                None => self.model.new_cache_for_batched_prefill(init_ctx),
            };
            match cache_res {
                Ok(c) => {
                    let p_i32: Vec<i32> = req
                        .prompt_ids
                        .iter()
                        .map(|&id| i32::try_from(id).unwrap_or(0))
                        .collect();
                    batch_prompts_i32.push(p_i32);
                    batch_caches.push(c);
                    batch_reqs.push(req);
                }
                Err(e) => {
                    self.metrics.record_failure();
                    let _ = req
                        .tx
                        .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                    alloc_ok = false;
                    break;
                }
            }
        }
        if !alloc_ok || batch_reqs.len() < 2 {
            for req in batch_reqs.into_iter().rev() {
                self.pending_gens.push_front(req);
            }
            return false;
        }

        let max_ctx = batch_caches.iter().map(|c| c.max_ctx).max().unwrap_or(4096);
        let init_b = u32::try_from(self.max_active_sessions.max(batch_reqs.len())).unwrap_or(16);
        let ws_opt = match self.batched_ws.as_mut() {
            Some(ws) => Ok(ws),
            None => self
                .model
                .new_batched_decode_workspace(init_b, max_ctx)
                .map(|ws| self.batched_ws.insert(ws)),
        };
        let ws = match ws_opt {
            Ok(ws) => ws,
            Err(e) => {
                let msg = e.to_string();
                for req in batch_reqs {
                    self.metrics.record_failure();
                    let _ = req
                        .tx
                        .send(TokenEvent::Error(ActorError::internal(msg.clone())));
                }
                return false;
            }
        };

        let prompt_slices: Vec<&[i32]> = batch_prompts_i32.iter().map(Vec::as_slice).collect();
        let slot_views: Vec<tensa_qwen4::engine::BatchedSlotSampling<'static, EngineBackend>> =
            batch_reqs
                .iter()
                .map(|req| {
                    let sc = tensa_qwen4::engine::SamplingConfig::from_sampling_params(&req.params);
                    let init_seed = (sc
                        .seed
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(1)
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407)
                        >> 32) as u32;
                    tensa_qwen4::engine::BatchedSlotSampling {
                        sampling: sc,
                        step_seed: init_seed,
                        penalty_bufs: None,
                        grammar_mask: None,
                    }
                })
                .collect();
        let mut cache_refs: Vec<&mut EngineCache> = batch_caches.iter_mut().collect();
        match self.model.prefill_batched_sampled(
            &prompt_slices,
            &mut cache_refs,
            Some(&slot_views),
            ws,
        ) {
            Ok(first_toks) => {
                let ttft_secs = prefill_t0.elapsed().as_secs_f64();
                tracing::debug!(
                    pack_count = batch_reqs.len(),
                    pack_tokens,
                    prefill_ms = format_args!("{:.1}", ttft_secs * 1e3),
                    "packed batched prefill complete"
                );
                for ((req, cache), first_tok) in
                    batch_reqs.into_iter().zip(batch_caches).zip(first_toks)
                {
                    let (header_cp, pregen_cp) =
                        classify_checkpoints(req.prompt_ids.len(), &req.checkpoint_offsets);
                    let tx = req.tx.clone();
                    let cancel = Arc::clone(&req.cancel);
                    match EngineSession::from_batched_prefill(
                        &self.model,
                        &req.prompt_ids,
                        first_tok,
                        ttft_secs,
                        &req.params,
                        &self.eos_ids,
                        self.cfg.mtp_enabled,
                        self.cfg.mtp_draft_depth,
                        &cancel,
                        |t| tx.send(TokenEvent::Token(t)).is_ok(),
                    ) {
                        Ok((session, StreamStepOutcome::Continue)) => {
                            self.active_sessions.push(ActiveSession {
                                req,
                                cache,
                                grammar: None,
                                session,
                                header_checkpoint_len: header_cp,
                                pregen_checkpoint_len: pregen_cp,
                            });
                        }
                        Ok((_session, StreamStepOutcome::Finished(stats))) => {
                            finalize_generation(
                                &self.model,
                                &self.message_end_tokens,
                                &self.metrics,
                                &mut self.peak_gpu_bytes,
                                &mut self.state_pool,
                                &mut self.prefix_cache,
                                req,
                                cache,
                                pregen_cp,
                                stats,
                            );
                        }
                        Err(e) => {
                            self.metrics.record_failure();
                            let _ = req
                                .tx
                                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                        }
                    }
                }
                burst_cold_start
                    && self.active_sessions.len() < self.max_active_sessions
                    && (!self.pending_gens.is_empty() || !self.rx.is_empty())
            }
            Err(e) => {
                let msg = e.to_string();
                for req in batch_reqs {
                    self.metrics.record_failure();
                    let _ = req
                        .tx
                        .send(TokenEvent::Error(ActorError::internal(msg.clone())));
                }
                false
            }
        }
    }

    fn admit_pending_sessions(&mut self, burst_cold_start: bool, has_active_prefill: bool) {
        while self.active_sessions.len() < self.max_active_sessions {
            if burst_cold_start
                && (has_active_prefill
                    || self.active_sessions.iter().any(|s| s.session.is_prefill()))
            {
                break;
            }
            let active_prefill_prompts: Vec<&[u32]> = self
                .active_sessions
                .iter()
                .filter(|s| {
                    s.session.is_prefill() && s.req.base_state_id.is_none() && !s.req.cache_drop
                })
                .map(|s| s.req.prompt_ids.as_slice())
                .collect();
            let decision = select_next_admissible_with_stats(
                &self.pending_gens,
                &active_prefill_prompts,
                &self.prefix_cache,
                self.consecutive_short_admits,
            );
            if decision.deferred_follower {
                self.metrics.record_wait_for_leader_dedup();
            }
            if decision.prioritized_short {
                self.metrics.record_short_prompt_prioritized();
            }
            let Some((pick_idx, is_short)) = decision.pick else {
                break;
            };
            let Some(req) = self.pending_gens.remove(pick_idx) else {
                break;
            };
            if is_short {
                self.consecutive_short_admits = self.consecutive_short_admits.saturating_add(1);
            } else {
                self.consecutive_short_admits = 0;
            }
            if let Some(session) = start_active_session(
                &self.model,
                &self.cfg,
                &self.eos_ids,
                &self.message_end_tokens,
                &self.metrics,
                &mut self.peak_gpu_bytes,
                &mut self.state_pool,
                &mut self.prefix_cache,
                &mut self.vision_embed_cache,
                &mut self.active_sessions,
                &self.pending_gens,
                req,
            ) {
                self.active_sessions.push(session);
            }
        }
    }

    /// Returns `true` when consecutive short prefills should coalesce before decode.
    fn step_chunked_prefill(&mut self, burst_cold_start: bool) -> bool {
        let prefill_idx = if !self.active_sessions.is_empty() {
            let n = self.active_sessions.len();
            let start = self.prefill_cursor % n;
            let short_pick = if self.consecutive_short_prefills < MAX_CONSECUTIVE_SHORT_ADMITS {
                (0..n)
                    .map(|off| (start + off) % n)
                    .find(|&idx| self.active_sessions[idx].session.is_short_prefill())
            } else {
                None
            };
            short_pick.or_else(|| {
                (0..n)
                    .map(|off| (start + off) % n)
                    .find(|&idx| self.active_sessions[idx].session.is_prefill())
            })
        } else {
            None
        };
        if let Some(idx) = prefill_idx {
            self.prefill_cursor = idx.wrapping_add(1);
            let was_short_prefill = self.active_sessions[idx].session.is_short_prefill();
            let has_other_sessions =
                self.active_sessions.len() > 1 || !self.pending_gens.is_empty();
            let mut active = self.active_sessions.remove(idx);
            let solo_budget = self.model.prefill_accelerator_solo_window_chunks();
            active
                .session
                .set_prefill_window_budget(if has_other_sessions { 1 } else { solo_budget });
            let outcome = step_solo_session(
                &self.model,
                &mut active,
                PREFILL_CHUNK_QUANTUM,
                &mut self.prefix_cache,
            );
            handle_session_outcome(
                &self.model,
                &self.message_end_tokens,
                &self.metrics,
                &mut self.peak_gpu_bytes,
                &mut self.state_pool,
                &mut self.prefix_cache,
                &mut self.active_sessions,
                active,
                outcome,
            );
            let has_waiting_peers = (self.active_sessions.len() < self.max_active_sessions
                && (!self.pending_gens.is_empty() || !self.rx.is_empty()))
                || self
                    .active_sessions
                    .iter()
                    .any(|s| s.session.is_short_prefill());
            let burst_limit = if burst_cold_start {
                self.max_active_sessions.saturating_mul(2)
            } else {
                32
            };
            if was_short_prefill
                && has_waiting_peers
                && self.consecutive_short_prefills < burst_limit
            {
                self.consecutive_short_prefills += 1;
                return true;
            }
            self.consecutive_short_prefills = 0;
        } else {
            self.consecutive_short_prefills = 0;
        }
        false
    }

    fn step_decode_dispatch(&mut self) {
        let decode_indices: Vec<usize> = self
            .active_sessions
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.session.is_decode_ready().then_some(i))
            .collect();

        let has_paged_decode = decode_indices.iter().any(|&i| {
            self.active_sessions[i].cache.paged_kv_config().is_some()
                || self.active_sessions[i].cache.rope_delta != 0
        });
        if has_paged_decode && decode_indices.len() >= 2 {
            let idx = decode_indices[0];
            let mut active = self.active_sessions.remove(idx);
            let outcome = step_solo_session(&self.model, &mut active, 1, &mut self.prefix_cache);
            handle_session_outcome(
                &self.model,
                &self.message_end_tokens,
                &self.metrics,
                &mut self.peak_gpu_bytes,
                &mut self.state_pool,
                &mut self.prefix_cache,
                &mut self.active_sessions,
                active,
                outcome,
            );
        } else if decode_indices.len() == 1 && self.active_sessions.len() == 1 {
            let mut active = self.active_sessions.remove(0);
            let quantum = if self.pending_gens.is_empty() {
                SOLO_DECODE_QUANTUM
            } else {
                1
            };
            let outcome =
                step_solo_session(&self.model, &mut active, quantum, &mut self.prefix_cache);
            handle_session_outcome(
                &self.model,
                &self.message_end_tokens,
                &self.metrics,
                &mut self.peak_gpu_bytes,
                &mut self.state_pool,
                &mut self.prefix_cache,
                &mut self.active_sessions,
                active,
                outcome,
            );
        } else if decode_indices.len() == 1 {
            let idx = decode_indices[0];
            let mut active = self.active_sessions.remove(idx);
            let outcome = step_solo_session(&self.model, &mut active, 1, &mut self.prefix_cache);
            handle_session_outcome(
                &self.model,
                &self.message_end_tokens,
                &self.metrics,
                &mut self.peak_gpu_bytes,
                &mut self.state_pool,
                &mut self.prefix_cache,
                &mut self.active_sessions,
                active,
                outcome,
            );
        } else if decode_indices.len() >= 2 {
            self.run_batched_decode_round(decode_indices.len());
        }
    }
}
