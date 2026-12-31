use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    pub(crate) fn run_generic_startup_page_in(&self) {
        let t_pi = Instant::now();
        let h_bytes = (self.config.text_config.hc_count as usize)
            .saturating_mul(self.config.text_config.hidden_size as usize)
            .saturating_mul(2);
        if let (Ok(mut id_buf), Ok(tmp_h)) = (
            self.ctx.alloc_buffer(4, Placement::Host),
            self.ctx.alloc_buffer(h_bytes, Placement::DeviceUntracked),
        ) && id_buf.write_slice(&[0_i32]).is_ok()
            && let Ok(mut b) = self.ctx.begin_concurrent_batch(true)
            && self
                .pipes
                .embedding_tile(
                    &mut b,
                    id_buf.view(),
                    self.embed.w_q.view(),
                    self.embed.scales.view(),
                    self.embed.biases.view(),
                    tmp_h.view(),
                    EmbedParams {
                        s: 1,
                        d: self.config.text_config.hidden_size,
                        hc: self.config.text_config.hc_count,
                        bits: self.embed.bits,
                        g: self.embed.group_size,
                    },
                )
                .is_ok()
            && b.commit_and_wait().is_ok()
        {
            tracing::info!(
                gpu_page_in_ms = format_args!("{:.1}", t_pi.elapsed().as_secs_f64() * 1e3),
                "completed startup GPU residency page-in"
            );
        }
    }

    /// Returns the active external prefill accelerator name, if one is attached (`clade:DES-566`).
    #[must_use]
    pub fn prefill_accelerator_name(&self) -> Option<&str> {
        self.prefill_accelerator
            .as_deref()
            .map(PrefillAccelerator::name)
    }

    /// Returns the cumulative number of 512-token chunks processed by the attached external
    /// prefill accelerator.
    #[must_use]
    pub fn prefill_accelerated_chunks(&self) -> usize {
        self.prefill_accelerated_chunks.load(Ordering::Relaxed)
    }

    /// Returns the preferred solo cooperative prefill window budget (in 512-token chunks) for the
    /// attached external prefill accelerator, defaulting to `4` when none is attached.
    #[must_use]
    pub fn prefill_accelerator_solo_window_chunks(&self) -> usize {
        self.prefill_accelerator
            .as_deref()
            .map_or(DEFAULT_SOLO_PREFILL_WINDOW_CHUNKS, |a| {
                a.preferred_solo_window_chunks().max(1)
            })
    }

    pub(crate) fn prefill_context(&self) -> Qwen4PrefillContext<'_, B> {
        Qwen4PrefillContext::new(self)
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn layer_ref(&self, idx: usize) -> Option<&Layer<B>> {
        self.layers.get(idx)
    }

    pub(crate) fn eos_token_id(&self) -> i32 {
        self.eos_token_id
    }

    pub(crate) fn has_accelerator_runtime_blocker(&self) -> bool {
        self.lora_adapter.is_some() || self.expert_cache.is_some()
    }

    pub(crate) fn all_raw_routed_moe(&self) -> bool {
        self.layers
            .iter()
            .all(|l| matches!(l.mlp.routed, MoeRoutedWeights::Raw { .. }))
    }

    pub(crate) fn ple_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.ple.is_some().then_some(i))
            .collect()
    }

    pub(crate) fn for_each_routed_weight_buffer(&self, f: &mut dyn FnMut(&B::Buffer)) {
        for layer in &self.layers {
            f(&layer.mlp.gate_w);
            if let MoeRoutedWeights::Raw {
                switch_gate_w,
                switch_gate_s,
                switch_gate_b,
                switch_up_w,
                switch_up_s,
                switch_up_b,
                switch_down_w,
                switch_down_s,
                switch_down_b,
            } = &layer.mlp.routed
            {
                f(switch_gate_w);
                f(switch_gate_s);
                f(switch_gate_b);
                f(switch_up_w);
                f(switch_up_s);
                f(switch_up_b);
                f(switch_down_w);
                f(switch_down_s);
                f(switch_down_b);
            }
        }
    }

    pub(crate) fn can_use_prefill_accelerator(
        &self,
        cache: &ModelCache<B>,
        prefill_chunk: usize,
    ) -> bool {
        self.prefill_accelerator.is_some()
            && !self.has_accelerator_runtime_blocker()
            && cache_allows_prefill_accelerator(cache, prefill_chunk)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_run_prefill_accelerator_window(
        &self,
        token_ids: &[i32],
        max_chunks: usize,
        prefill_chunk: usize,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        ids_buf: &mut B::Buffer,
        prefill_h_buf: Option<&B::Buffer>,
        prev_chunk_last_h: Option<&B::Buffer>,
        had_prev_chunk_h: &mut bool,
        cancel: &AtomicBool,
    ) -> Result<usize> {
        let Some(accel) = self.prefill_accelerator.as_deref() else {
            return Ok(0);
        };
        if !self.can_use_prefill_accelerator(cache, prefill_chunk) || max_chunks == 0 {
            return Ok(0);
        }
        let available_chunks = (token_ids.len() / 512).min(max_chunks);
        let min_chunks = accel.min_window_chunks().max(1);
        if available_chunks < min_chunks {
            return Ok(0);
        }
        let window_tokens = &token_ids[..available_chunks * 512];
        let ctx = self.prefill_context();
        let consumed = accel.prefill_window(
            &ctx,
            window_tokens,
            cache,
            scratch,
            ids_buf,
            prefill_h_buf,
            prev_chunk_last_h,
            had_prev_chunk_h,
            cancel,
        )?;
        if consumed > window_tokens.len() || !consumed.is_multiple_of(512) {
            return Err(EngineError::InvalidInput(format!(
                "prefill accelerator `{}` returned invalid consumed token count {consumed} \
                 (window={})",
                accel.name(),
                window_tokens.len()
            )));
        }
        if consumed > 0 {
            self.prefill_accelerated_chunks
                .fetch_add(consumed / 512, Ordering::Relaxed);
        }
        Ok(consumed)
    }

    /// Returns the attached DFlash2 parallel block draft model, if loaded.
    #[must_use]
    pub fn dflash2(&self) -> Option<&DFlash2Model<B>> {
        self.dflash2.as_deref()
    }

    /// Returns live statistics of the optional bounded SLRU GPU Slab Expert Cache (`None` when
    /// running in full-resident mode).
    #[must_use]
    pub fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.expert_cache.as_deref().map(ExpertSlabCache::stats)
    }

    /// Returns the active output vocabulary size (`<= config.text_config.vocab_size`).
    #[must_use]
    pub const fn active_vocab(&self) -> u32 {
        self.lm_head.out_dim()
    }

    /// Returns the configured paged KV activation policy (`Auto` by default: `> 32K` -> paged Q4 +
    /// NVMe, `<= 32K` -> lossless contiguous BF16).
    #[must_use]
    pub const fn paged_kv_policy(&self) -> PagedKvPolicy {
        self.paged_kv_policy
    }

    /// Returns `true` when Layer-1 PLE n-gram rows are streamed on demand via `pread`
    /// (`TENSA_PLE_DISK=1` / `--ple-disk`) instead of resident in GPU memory.
    #[must_use]
    pub fn has_disk_ple(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(
                l.ple.as_ref().map(|p| p.table.active_ref()),
                Some(PleTableRef::Disk(_))
            )
        })
    }

    /// Returns `true` when routed MoE experts are served through the bounded SLRU slab cache.
    #[must_use]
    pub const fn has_expert_cache(&self) -> bool {
        self.expert_cache.is_some()
    }

    /// Returns `true` when paged KV is forced on for all context lengths (`PagedKvPolicy::On`).
    #[must_use]
    pub const fn always_uses_paged_kv(&self) -> bool {
        matches!(self.paged_kv_policy, PagedKvPolicy::On)
    }

    /// Returns `true` when a session sized for `max_ctx` tokens should use paged Q4 + NVMe KV.
    #[must_use]
    pub const fn should_use_paged_kv(&self, max_ctx: u32) -> bool {
        match self.paged_kv_policy {
            PagedKvPolicy::Off => false,
            PagedKvPolicy::On => true,
            PagedKvPolicy::Auto => max_ctx > self.paged_kv_threshold,
        }
    }

    /// Returns the configured QSA KV storage mode used when paged KV is active.
    #[must_use]
    pub const fn paged_kv_mode(&self) -> QsaKvMode {
        self.paged_kv_mode
    }

    /// Returns the configured storage precision for Gated DeltaNet recurrent states.
    #[must_use]
    pub const fn gdn_state_dtype(&self) -> GdnStateDtype {
        self.gdn_state_dtype
    }

    /// Returns this model's deterministic KV snapshot compatibility fingerprint.
    #[must_use]
    pub const fn snapshot_fingerprint(&self) -> &ModelFingerprint {
        &self.snapshot_fingerprint
    }

    /// Returns the root directory used for persisted KV snapshots.
    #[must_use]
    pub fn kv_snapshot_dir(&self) -> &Path {
        &self.kv_snapshot_dir
    }

    /// Atomically persists `cache` (and optional prefix `token_ids`) as named snapshot `name`
    /// under `self.kv_snapshot_dir()`.
    ///
    /// # Errors
    ///
    /// Propagates validation, overwrite-conflict, GPU sync, or filesystem errors.
    pub fn save_cache_snapshot(
        &self,
        cache: &mut ModelCache<B>,
        token_ids: &[u32],
        name: &str,
        overwrite: bool,
    ) -> Result<SavedSnapshotInfo> {
        save_cache_snapshot(
            &*self.ctx,
            &self.config.text_config,
            &self.snapshot_fingerprint,
            cache,
            self.eos_token_id,
            token_ids,
            &self.kv_snapshot_dir,
            name,
            overwrite,
        )
    }

    /// Loads persisted snapshot `name` from `self.kv_snapshot_dir()` into a ready GPU
    /// [`ModelCache`] (mounting `kv_pages.spill` read-only with a lazy CoW overlay for
    /// `PagedQ4Nvme` snapshots).
    ///
    /// # Errors
    ///
    /// Propagates validation, missing-snapshot, fingerprint-mismatch, checksum, or IO errors.
    pub fn load_cache_snapshot(&self, name: &str) -> Result<LoadedSnapshot<B>> {
        load_cache_snapshot(
            &*self.ctx,
            &self.config.text_config,
            &self.snapshot_fingerprint,
            &self.kv_snapshot_dir,
            name,
            self.paged_kv_spill_dir.as_deref(),
            Some(self.paged_kv_hot_tokens),
        )
    }

    /// Lists all persisted KV snapshots under `self.kv_snapshot_dir()`.
    ///
    /// # Errors
    ///
    /// Propagates directory read errors.
    pub fn list_cache_snapshots(&self) -> Result<Vec<SavedSnapshotInfo>> {
        list_cache_snapshots(&self.kv_snapshot_dir, Some(&self.snapshot_fingerprint))
    }

    /// Deletes persisted KV snapshot `name` from `self.kv_snapshot_dir()`.
    ///
    /// # Errors
    ///
    /// Propagates validation or filesystem errors.
    pub fn delete_cache_snapshot(&self, name: &str) -> Result<bool> {
        delete_cache_snapshot(&self.kv_snapshot_dir, name)
    }

    /// Whether single-graph `K = 2` Batched MTP (`verify3`) is supported on this backend.
    #[must_use]
    pub fn supports_batched_mtp_k2(&self) -> bool {
        self.mtp.is_some()
            && self.pipes.has_gdn_verify3_batched()
            && self.config.text_config.linear_key_head_dim == 128
    }

    /// Returns the loaded `lm_head` quantization bit-width (`8`, `6`, or `4`).
    #[must_use]
    pub const fn lm_head_bits(&self) -> u32 {
        self.lm_head.bits()
    }

    #[inline]
    pub(super) fn vocab_c2o(&self) -> Option<B::View<'_>> {
        self.vocab_map.as_ref().map(|m| m.compact_to_orig.view())
    }

    /// Maps an original full-vocabulary token ID to its compact active-vocabulary index (or
    /// returns `Some(orig)` when no vocabulary filter is active).
    #[must_use]
    pub(crate) fn orig_to_compact_id(&self, orig: u32) -> Option<u32> {
        match &self.vocab_map {
            Some(vm) => vm.orig_to_compact(orig),
            None => (orig < self.active_vocab()).then_some(orig),
        }
    }

    /// Builds GPU penalty `(tok_ids, tok_counts, unique_n)` buffers, automatically remapping
    /// original token IDs to compact indices when `--vocab-filter` is active.
    pub(crate) fn build_penalty_bufs(
        &self,
        freq_map: &HashMap<u32, u32>,
    ) -> Result<Option<PenaltyBuffers<B>>> {
        if freq_map.is_empty() {
            return Ok(None);
        }
        let mut ids = Vec::with_capacity(freq_map.len());
        let mut cnts = Vec::with_capacity(freq_map.len());
        for (&orig_id, &cnt) in freq_map {
            let mapped = match &self.vocab_map {
                Some(vm) => match vm.orig_to_compact(orig_id) {
                    Some(c) => c,
                    None => continue,
                },
                None => orig_id,
            };
            ids.push(mapped);
            cnts.push(cnt);
        }
        if ids.is_empty() {
            return Ok(None);
        }
        let n = u32::try_from(ids.len()).unwrap_or(0);
        Ok(Some((
            self.ctx.buffer_from_slice(&ids)?,
            self.ctx.buffer_from_slice(&cnts)?,
            n,
        )))
    }

    /// Opens an unretained batch for decode / MTP steps, enabling concurrent DAG execution when
    /// the backend's [`tensa_qwen4_backend::LaunchTuning::concurrent_decode`] opts into it.
    pub(crate) fn begin_decode_batch(&self) -> Result<B::Batch> {
        Ok(self.ctx.begin(BatchOptions {
            concurrent: self.pipes.tuning().concurrent_decode,
            caller_keeps_alive: true,
        })?)
    }

    /// Reference to the underlying backend `B`.
    #[must_use]
    pub fn ctx(&self) -> &B {
        self.ctx.as_ref()
    }

    /// Shared handle to the underlying backend `B`.
    #[must_use]
    pub fn shared_ctx(&self) -> Arc<B> {
        Arc::clone(&self.ctx)
    }

    /// Reference to the preloaded kernel set.
    #[must_use]
    pub const fn pipes(&self) -> &Qwen4Kernels<B> {
        &self.pipes
    }

    /// Whether this checkpoint includes an embedded Lightning MTP draft head.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Primary EOS token ID (`i32`) used for PLE n-gram boundary clamping.
    #[must_use]
    pub const fn primary_eos_id(&self) -> i32 {
        self.eos_token_id
    }

    /// Parsed [`Qwen4Config`].
    #[must_use]
    pub const fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Host Apple Silicon GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Backend-neutral hardware capabilities of the GPU running this model.
    #[must_use]
    pub fn device_caps(&self) -> DeviceCaps {
        self.ctx.caps()
    }

    /// Device-recommended maximum GPU working-set size in bytes.
    #[must_use]
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.ctx.recommended_max_working_set_bytes()
    }

    /// Total weight bytes kept resident by the backend residency set.
    #[must_use]
    pub fn wired_bytes(&self) -> u64 {
        self._residency
            .as_ref()
            .map_or(0, ResidencySet::allocated_bytes)
    }

    /// Current total GPU bytes allocated on the device.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.ctx.current_allocated_bytes()
    }

    /// Size in bytes of the loaded Qwen4 kernel library.
    #[must_use]
    pub fn kernel_library_bytes(&self) -> usize {
        self.pipes.library_bytes()
    }

    /// Deep-clones an existing [`ModelCache`] on GPU (for `/v1/state/fork` and `PrefixCache`).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or command-buffer errors.
    pub fn clone_cache(&self, cache: &ModelCache<B>) -> Result<ModelCache<B>> {
        cache.clone_on_gpu(
            &*self.ctx,
            &self.pipes,
            &self.config.text_config,
            self.eos_token_id,
        )
    }

    /// Compresses dense BF16 QSA layers inside a frozen `PrefixCache` snapshot into compact
    /// symmetric INT8 (`LayerCache::QsaFrozenQ8`, `clade:DES-477` V4-P3), cutting KV memory by
    /// `>= 2x` (plus trimming `max_ctx - offset` slack). Enabled by default; opt-out via
    /// `TENSA_PREFIX_CACHE_Q8=0`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or kernel dispatch errors.
    pub fn compress_cache_for_prefix(&self, cache: &mut ModelCache<B>) -> Result<usize> {
        let disabled = std::env::var("TENSA_PREFIX_CACHE_Q8")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
        if disabled || !self.pipes.has_qsa_kv_q8() {
            return Ok(0);
        }
        cache.compress_qsa_to_q8(&*self.ctx, &self.pipes, &self.config.text_config)
    }

    /// Resets a recycled [`ModelCache`] in place for a new request without reallocating its
    /// underlying GPU buffers (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or capacity-growth errors.
    pub fn reset_cache(&self, cache: &mut ModelCache<B>, required_ctx: u32) -> Result<()> {
        if self.should_use_paged_kv(required_ctx) != cache.is_paged() {
            *cache = self.new_cache(required_ctx)?;
            return Ok(());
        }
        cache.reset_in_place(
            &*self.ctx,
            &self.pipes,
            &self.config.text_config,
            required_ctx,
            self.eos_token_id,
        )
    }

    /// Resets a recycled [`ModelCache`] into a contiguous (non-paged) QSA layout for multimodal
    /// sessions (`clade:DES-508`), reallocating if the recycled cache was paged.
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or allocation errors.
    pub fn reset_contiguous_cache(
        &self,
        cache: &mut ModelCache<B>,
        required_ctx: u32,
    ) -> Result<()> {
        if cache.is_paged() {
            *cache = self.new_contiguous_cache(required_ctx)?;
            return Ok(());
        }
        cache.reset_in_place(
            &*self.ctx,
            &self.pipes,
            &self.config.text_config,
            required_ctx,
            self.eos_token_id,
        )
    }

    /// Resets a recycled [`ModelCache`] in place for [`Self::prefill_batched_sampled`], skipping
    /// all 60 GDN `cuMemsetD8Async` calls when varlen batched GDN prefill (`zero_init = 1`) is
    /// available (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or capacity-growth errors.
    pub fn reset_cache_for_batched_prefill(
        &self,
        cache: &mut ModelCache<B>,
        required_ctx: u32,
    ) -> Result<()> {
        if self.pipes.has_gdn_varlen_prefill()
            && self.config.text_config.linear_key_head_dim == 128
            && self.config.text_config.linear_conv_kernel_dim == 4
        {
            cache.reset_in_place_lazy(
                &*self.ctx,
                &self.pipes,
                &self.config.text_config,
                required_ctx,
                self.eos_token_id,
            )
        } else {
            self.reset_cache(cache, required_ctx)
        }
    }

    /// Allocates a fresh 40-layer GPU cache for [`Self::prefill_batched_sampled`], deferring GDN
    /// zero-initialization to `gdn_varlen_prefill_batched(zero_init=1)` when available
    /// (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_cache_for_batched_prefill(&self, max_ctx: u32) -> Result<ModelCache<B>> {
        let lazy = self.pipes.has_gdn_varlen_prefill()
            && self.config.text_config.linear_key_head_dim == 128
            && self.config.text_config.linear_conv_kernel_dim == 4;
        ModelCache::new_for_batched_prefill(
            &*self.ctx,
            &self.config.text_config,
            max_ctx,
            self.eos_token_id,
            self.gdn_state_dtype,
            lazy,
        )
    }

    /// Allocates a fresh 40-layer GPU cache for up to `max_ctx` tokens.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_cache(&self, max_ctx: u32) -> Result<ModelCache<B>> {
        if self.should_use_paged_kv(max_ctx) {
            let hot_pages = self.paged_kv_hot_tokens.div_ceil(PAGE_TOKENS).max(1);
            let mut pcfg =
                PagedKvConfig::new(max_ctx.max(PAGE_TOKENS), hot_pages, self.paged_kv_mode)?;
            if let Some(ref dir) = self.paged_kv_spill_dir {
                pcfg = pcfg.with_spill_dir(dir.clone());
            }
            return ModelCache::new_paged(
                &*self.ctx,
                &self.config.text_config,
                &pcfg,
                self.eos_token_id,
                self.gdn_state_dtype,
            );
        }
        ModelCache::new_with_gdn_dtype(
            &*self.ctx,
            &self.config.text_config,
            max_ctx,
            self.eos_token_id,
            self.gdn_state_dtype,
        )
    }

    /// Allocates a fresh contiguous (non-paged) 40-layer GPU cache for up to `max_ctx` tokens,
    /// bypassing [`Self::should_use_paged_kv`] for multimodal MRoPE sessions (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_contiguous_cache(&self, max_ctx: u32) -> Result<ModelCache<B>> {
        ModelCache::new_with_gdn_dtype(
            &*self.ctx,
            &self.config.text_config,
            max_ctx,
            self.eos_token_id,
            self.gdn_state_dtype,
        )
    }

    /// Allocates a static GPU [`Scratch`] arena for sequences up to `max_s`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_scratch(&self, max_s: u32) -> Result<Scratch<B>> {
        Scratch::with_max_ctx_and_vocab(
            &*self.ctx,
            &self.config.text_config,
            max_s,
            16_384,
            self.active_vocab(),
        )
    }

    /// Allocates a static GPU [`Scratch`] arena for sequences up to `max_s` and context
    /// up to `max_ctx`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_scratch_for_ctx(&self, max_s: u32, max_ctx: u32) -> Result<Scratch<B>> {
        Scratch::with_max_ctx_and_vocab(
            &*self.ctx,
            &self.config.text_config,
            max_s,
            max_ctx,
            self.active_vocab(),
        )
    }
}
