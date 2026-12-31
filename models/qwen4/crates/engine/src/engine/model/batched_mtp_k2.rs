use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Returns `true` when Single-Graph `K = 2` Batched MTP (`Draft1(B) -> Draft2(B) ->
    /// Verify(3B)` with 3-way O(1) pointer swap) can run on all `caches` within the device VRAM
    /// budget (`clade:RFC-131` M3).
    #[must_use]
    pub fn can_batched_mtp_k2(&self, caches: &[&mut ModelCache<B>]) -> bool {
        let tc = &self.config.text_config;
        if !self.supports_batched_mtp_k2()
            || !self.pipes.has_batched_slot_tables()
            || caches.len() < 2
            || caches.len() > 32
        {
            return false;
        }
        // VRAM safety guard so 40 GB GPUs never OOM when allocating `2 * B` speculative GDN states
        // plus `3 * B` verify scratch.
        let working_set = self.ctx.recommended_max_working_set_bytes();
        if working_set > 0 {
            let gdn_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.mixer, Mixer::Gdn(_)))
                .count();
            let gdn_rec_bytes = self
                .gdn_state_dtype
                .state_bytes(
                    tc.linear_num_value_heads as usize,
                    tc.linear_value_head_dim as usize,
                    tc.linear_key_head_dim as usize,
                )
                .unwrap_or(0);
            let spec_copies = usize::from(
                !(self.pipes.has_gdn_verify_1write() && tc.linear_conv_kernel_dim == 4),
            ) + 1;
            let est_k2_bytes = gdn_layers
                .saturating_mul(caches.len())
                .saturating_mul(spec_copies)
                .saturating_mul(gdn_rec_bytes)
                .saturating_add(320 * 1024 * 1024);
            if u64::try_from(est_k2_bytes).unwrap_or(u64::MAX) > working_set / 4 {
                return false;
            }
        }
        caches.iter().all(|c| {
            let aligned_mtp = match c.mtp_layer.as_ref() {
                Some(LayerCache::Qsa { offset, .. }) => {
                    c.processed_tokens > 0 && *offset == c.processed_tokens - 1
                }
                _ => false,
            };
            aligned_mtp
                && c.last_h.is_some()
                && c.processed_tokens.saturating_add(3) <= tc.indexer_budget
        })
    }

    /// Lazily allocates `ws.mtp_k2` sized for `min_b.max(8).min(ws.max_batch)` concurrent K=2 MTP
    /// slots (`B <= 32`, `clade:RFC-131` M3).
    fn ensure_batched_mtp_k2_workspace(
        &self,
        ws: &mut BatchedDecodeWorkspace<B>,
        min_b: u32,
    ) -> Result<()> {
        if ws.mtp_k2.as_ref().is_some_and(|m| m.cap >= min_b) {
            return Ok(());
        }
        ws.drain_pending()?;
        let tc = &self.config.text_config;
        let cap = min_b.max(8).min(ws.max_batch);
        let cap_usize = cap as usize;
        let two_cap_usize = cap_usize.saturating_mul(2);
        let three_cap = cap.saturating_mul(3);
        let three_cap_usize = three_cap as usize;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let hc_d_bytes = (hc_d as usize).saturating_mul(2);

        let verify_scratch = Scratch::for_batched_decode(
            &*self.ctx,
            tc,
            three_cap,
            ws.max_ctx,
            self.active_vocab(),
        )?;
        let io_2b = two_cap_usize.saturating_mul(4).max(16);
        let io_3b = three_cap_usize.saturating_mul(4).max(16);
        let draft_h_in = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let draft_h1_out = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let prime_ids_buf = self.ctx.alloc_buffer(io_2b, Placement::Host)?;
        let verify_ids_buf = self.ctx.alloc_buffer(io_3b, Placement::Host)?;
        let verify_out_buf = self.ctx.alloc_buffer(io_3b, Placement::Host)?;
        let verify_accepted_buf = self.ctx.alloc_zeroed_buffer(io_3b, Placement::Host)?;
        let sample_slot_descs = self.ctx.alloc_zeroed_buffer(
            cap_usize
                .saturating_mul(std::mem::size_of::<BatchedSampleSlotDesc>())
                .max(64),
            Placement::Host,
        )?;
        let draft_dist_buf = self.ctx.alloc_zeroed_buffer(
            two_cap_usize
                .saturating_mul(MTP_SPARSE_DIST_M as usize)
                .saturating_mul(8)
                .max(64),
            Placement::Device,
        )?;
        let verify_h_out = self
            .ctx
            .alloc_buffer(three_cap_usize * hc_d_bytes, Placement::Device)?;

        let conv_dim =
            (2 * tc.linear_num_key_heads + tc.linear_num_value_heads) * tc.linear_key_head_dim;
        let gdn_conv_bytes =
            ((tc.linear_conv_kernel_dim.saturating_sub(1)) as usize) * (conv_dim as usize) * 2;
        let gdn_rec_bytes = self
            .gdn_state_dtype
            .state_bytes(
                tc.linear_num_value_heads as usize,
                tc.linear_value_head_dim as usize,
                tc.linear_key_head_dim as usize,
            )
            .ok_or_else(|| {
                EngineError::InvalidInput("GDN recurrent state size overflow".to_owned())
            })?;
        let ple_conv_slots =
            ((tc.ple_conv_kernel_size.saturating_sub(1)) as usize).saturating_mul(tc.ngram_size);
        let ple_conv_bytes = ple_conv_slots.saturating_mul(hc_d_bytes).max(64);
        let ple_tail_bytes = tc.ngram_size.saturating_sub(1).saturating_mul(4).max(16);

        let align64 = |n: usize| (n + 63) & !63;
        let mut cursor = 0_usize;
        let last_h_gather_off = cursor;
        cursor += align64(cap_usize * 16);
        let mtp_draft1_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mtp_draft2_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);

        let use_gdn_1write = self.pipes.has_gdn_verify_1write() && tc.linear_conv_kernel_dim == 4;
        let replay_layer_bytes = two_cap_usize
            .saturating_mul(tc.linear_num_value_heads as usize)
            .saturating_mul(GDN_REPLAY_HEAD_BYTES);
        let mut prime_cursor =
            align64(cap_usize * 16) + 2 * align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mut spec1_gdn_rec = Vec::with_capacity(self.layers.len());
        let mut spec2_gdn_rec = Vec::with_capacity(self.layers.len());
        let mut spec1_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec2_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec1_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec2_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec1_ple_tail = Vec::with_capacity(self.layers.len());
        let mut spec2_ple_tail = Vec::with_capacity(self.layers.len());
        let mut gdn_pre0_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_pre1_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_pre2_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_ver3_offs = Vec::with_capacity(self.layers.len());
        let mut replay_gdn_qkvgb = Vec::with_capacity(self.layers.len());
        let mut gdn_ver1w_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_replay_offs = Vec::with_capacity(self.layers.len());
        let mut qsa_ver3_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver0_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver1_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver2_offs = Vec::with_capacity(self.layers.len());

        for layer in &self.layers {
            if layer.ple.is_some() {
                let mut pc1 = Vec::with_capacity(cap_usize);
                let mut pc2 = Vec::with_capacity(cap_usize);
                let mut pt1 = Vec::with_capacity(cap_usize);
                let mut pt2 = Vec::with_capacity(cap_usize);
                for _ in 0..cap_usize {
                    pc1.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pc2.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pt1.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                    pt2.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                }
                spec1_ple_conv.push(pc1);
                spec2_ple_conv.push(pc2);
                spec1_ple_tail.push(pt1);
                spec2_ple_tail.push(pt2);
                ple_ver0_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver1_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver2_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
            } else {
                spec1_ple_conv.push(Vec::new());
                spec2_ple_conv.push(Vec::new());
                spec1_ple_tail.push(Vec::new());
                spec2_ple_tail.push(Vec::new());
                ple_ver0_offs.push(usize::MAX);
                ple_ver1_offs.push(usize::MAX);
                ple_ver2_offs.push(usize::MAX);
            }
            match layer.mixer {
                Mixer::Gdn(_) => {
                    let mut r1 = Vec::with_capacity(cap_usize);
                    let mut r2 = Vec::with_capacity(if use_gdn_1write { 0 } else { cap_usize });
                    let mut c1 = Vec::with_capacity(cap_usize);
                    let mut c2 = Vec::with_capacity(cap_usize);
                    for _ in 0..cap_usize {
                        r1.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_rec_bytes, Placement::Device)?,
                        );
                        if !use_gdn_1write {
                            r2.push(
                                self.ctx
                                    .alloc_zeroed_buffer(gdn_rec_bytes, Placement::Device)?,
                            );
                        }
                        c1.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                        c2.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                    }
                    spec1_gdn_rec.push(r1);
                    spec2_gdn_rec.push(r2);
                    spec1_gdn_conv.push(c1);
                    spec2_gdn_conv.push(c2);
                    if use_gdn_1write {
                        gdn_pre0_offs.push(usize::MAX);
                        gdn_pre1_offs.push(usize::MAX);
                        gdn_pre2_offs.push(usize::MAX);
                        gdn_ver3_offs.push(usize::MAX);
                        gdn_ver1w_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES);
                        gdn_replay_offs.push(prime_cursor);
                        prime_cursor += align64(cap_usize * GDN_VERIFY2_SLOT_DESC_BYTES);
                        replay_gdn_qkvgb.push(Some(
                            self.ctx
                                .alloc_buffer(replay_layer_bytes.max(64), Placement::Device)?,
                        ));
                    } else {
                        gdn_pre0_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_SLOT_DESC_BYTES);
                        gdn_pre1_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_SLOT_DESC_BYTES);
                        gdn_pre2_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_SLOT_DESC_BYTES);
                        gdn_ver3_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_VERIFY3_SLOT_DESC_BYTES);
                        gdn_ver1w_offs.push(usize::MAX);
                        gdn_replay_offs.push(usize::MAX);
                        replay_gdn_qkvgb.push(None);
                    }
                    qsa_ver3_offs.push(usize::MAX);
                }
                Mixer::Qsa(_) => {
                    spec1_gdn_rec.push(Vec::new());
                    spec2_gdn_rec.push(Vec::new());
                    spec1_gdn_conv.push(Vec::new());
                    spec2_gdn_conv.push(Vec::new());
                    gdn_pre0_offs.push(usize::MAX);
                    gdn_pre1_offs.push(usize::MAX);
                    gdn_pre2_offs.push(usize::MAX);
                    gdn_ver3_offs.push(usize::MAX);
                    gdn_ver1w_offs.push(usize::MAX);
                    gdn_replay_offs.push(usize::MAX);
                    replay_gdn_qkvgb.push(None);
                    qsa_ver3_offs.push(cursor);
                    cursor += align64(three_cap_usize * QSA_SLOT_DESC_BYTES);
                }
            }
        }

        let dummy_mtp_qsa = ModelCache::new_qsa_layer(&*self.ctx, tc, 4)?;
        let slot_table = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
        let prime_slot_table = self
            .ctx
            .alloc_buffer(prime_cursor.max(64), Placement::Host)?;
        let replay_steps_buf = if use_gdn_1write {
            Some(
                self.ctx
                    .alloc_zeroed_buffer(cap_usize.saturating_mul(4).max(16), Placement::Host)?,
            )
        } else {
            None
        };
        ws.mtp_k2 = Some(BatchedMtpK2Workspace {
            cap,
            verify_scratch,
            draft_h_in,
            draft_h1_out,
            prime_ids_buf,
            verify_ids_buf,
            verify_out_buf,
            verify_accepted_buf,
            sample_slot_descs,
            draft_dist_buf,
            verify_h_out,
            spec1_gdn_rec,
            spec2_gdn_rec,
            spec1_gdn_conv,
            spec2_gdn_conv,
            spec1_ple_conv,
            spec2_ple_conv,
            spec1_ple_tail,
            spec2_ple_tail,
            dummy_mtp_qsa,
            slot_table,
            prime_slot_table,
            last_h_gather_off,
            last_h_scatter_off: 0,
            mtp_draft1_qsa_off,
            mtp_draft2_qsa_off,
            mtp_prime1_qsa_off: align64(cap_usize * 16),
            mtp_prime2_qsa_off: align64(cap_usize * 16) + align64(cap_usize * QSA_SLOT_DESC_BYTES),
            gdn_pre0_offs,
            gdn_pre1_offs,
            gdn_pre2_offs,
            gdn_ver3_offs,
            use_gdn_1write,
            replay_gdn_qkvgb,
            replay_steps_buf,
            gdn_ver1w_offs,
            gdn_replay_offs,
            qsa_ver3_offs,
            ple_ver0_offs,
            ple_ver1_offs,
            ple_ver2_offs,
        });
        Ok(())
    }

    /// Runs ONE lossless Single-Graph `K = 2` Batched MTP speculative decode cycle across `B`
    /// concurrent greedy sequences (`B >= 2`, up to `3` tokens emitted per slot):
    /// 1. **Unified Graph (`Draft1(B) -> Draft2(B) -> Verify(3B)`)**: zero intermediate sync; reads
    ///    each GDN `rec_state` ONCE via `gdn_step_norm_gated_verify3_batched` and writes post-tok0
    ///    in-place, post-draft1 to `spec1`, post-draft2 to `spec2`.
    /// 2. **3-Way O(1) Pointer-Swap Commit**: swaps `spec2` (2 accepts), `spec1` (1 accept), or
    ///    keeps in-place (0 accepts), then runs fixed-shape MTP `Prime1`/`Prime2` + `last_h` copy.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn step_batched_mtp_k2_decode(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_mtp_k2_decode_sampled(cur_toks, eos_ids, max_accept, None, caches, ws)
    }

    /// Runs ONE lossless zero-copy 3-way pointer-swap `K = 2` Batched MTP speculative decode cycle
    /// supporting both greedy and per-slot stochastic temperature/top-p/top-k/min-p sampling
    /// (`clade:RFC-129` M2) inside ONE constant CUDA Graph!
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    /// Returns `true` when an official DFlash2 parallel block draft model is attached.
    #[must_use]
    pub const fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Returns `true` when Batched Continuous-Batching DFlash2 (`B = 2..=8`, `K = 2`,
    /// `clade:DES-477` V4-P4) can run across all `caches` sharing the single 259 MiB MXFP4
    /// DFlash2 draft model while keeping per-slot RING8 state isolated.
    ///
    /// Opt-out via `TENSA_BATCHED_DFLASH2=0`.
    #[must_use]
    pub fn can_batched_dflash2(&self, caches: &[&mut ModelCache<B>]) -> bool {
        let disabled = std::env::var("TENSA_BATCHED_DFLASH2")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
        if disabled
            || !self.pipes.has_batched_slot_tables()
            || !self.pipes.has_dflash2()
            || caches.len() < 2
            || caches.len() > 8
        {
            return false;
        }
        let Some(df) = self.dflash2.as_deref() else {
            return false;
        };
        if !df.has_gpu_selector() || df.max_drafts() < 2 {
            return false;
        }
        let sparse_thresh = self.config.text_config.indexer_budget;
        caches.iter().all(|c| {
            c.layers.iter().all(|l| match l {
                LayerCache::DeltaNet { .. } => true,
                LayerCache::Qsa { offset, .. } => offset.saturating_add(4) <= sparse_thresh,
                LayerCache::QsaFrozenQ8 { .. }
                | LayerCache::QsaPaged { .. }
                | LayerCache::QsaPagedQ4 { .. } => false,
            })
        })
    }

    /// Executes one Batched Continuous-Batching DFlash2 (`B = 2..=8`, `K = 2`) speculative decode
    /// step (`clade:DES-477` V4-P4):
    /// 1. Encodes all `B` slots' isolated RING8 DFlash2 draft proposals (`K = 2` tokens each) in
    ///    ONE shared concurrent GPU command buffer sharing the immutable 259 MiB MXFP4 weights.
    /// 2. Runs ONE fused 40-layer batched `3 * B` target verify pass (`gdn_verify_1write` + batched
    ///    QSA/PLE/MoE + DFlash2 feature capture + greedy argmax or exact Leviathan verify).
    /// 3. Commits each slot via O(1) swap / sparse GDN reject replay and feeds ONLY each slot's
    ///    committed captured feature rows into its isolated [`DFlash2Session`].
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU backend errors.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batched_dflash2_k2_decode(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        caches: &mut [&mut ModelCache<B>],
        df_sessions: &mut [&mut DFlash2Session<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_k2_impl(
            cur_toks,
            eos_ids,
            max_accept,
            slots,
            caches,
            Some(df_sessions),
            ws,
        )
    }

    /// Executes one Single-Graph `K = 2` Batched MTP speculative decode step across `B` slots
    /// (`Draft1(B) -> Draft2(B) -> Verify(3B)`) with optional per-slot stochastic Leviathan
    /// verification.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU backend errors.
    pub fn step_batched_mtp_k2_decode_sampled(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_k2_impl(cur_toks, eos_ids, max_accept, slots, caches, None, ws)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn step_batched_k2_impl(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        caches: &mut [&mut ModelCache<B>],
        mut df_sessions: Option<&mut [&mut DFlash2Session<B>]>,
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        let b = caches.len();
        if b < 2
            || cur_toks.len() != b
            || max_accept.len() != b
            || slots.is_some_and(|s| s.len() != b)
            || df_sessions.as_ref().is_some_and(|d| d.len() != b)
        {
            return Err(EngineError::InvalidInput(format!(
                "batched K=2 decode length mismatch: b={b}, cur_toks={}, max_accept={}",
                cur_toks.len(),
                max_accept.len()
            )));
        }
        let is_dflash2 = df_sessions.is_some();
        let use_stochastic = slots.is_some_and(|sl| sl.iter().any(|s| !s.sampling.is_greedy()));
        if !is_dflash2 && self.mtp.is_none() {
            return Err(EngineError::InvalidInput(
                "batched MTP K=2 requested on model without MTP head".to_owned(),
            ));
        }
        let df_model = if is_dflash2 {
            Some(self.dflash2.as_deref().ok_or_else(|| {
                EngineError::InvalidInput(
                    "batched DFlash2 K=2 requested without loaded DFlash2 model".to_owned(),
                )
            })?)
        } else {
            None
        };
        let b_u32 = u32::try_from(b)
            .map_err(|_| EngineError::InvalidInput(format!("batch size {b} overflows u32")))?;
        let tc = &self.config.text_config;
        let hc = tc.hc_count;
        let d = tc.hidden_size;
        let _hc_d = hc.checked_mul(d).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let r_idx = tc.indexer_compress_ratio.max(1);

        let mut max_ctx_needed = ws.max_ctx;
        for cache in caches.iter_mut() {
            let need = cache.processed_tokens.saturating_add(6);
            if need > cache.max_ctx {
                ws.drain_pending()?;
            }
            cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
            max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
        }
        self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;
        self.ensure_batched_mtp_k2_workspace(ws, b_u32)?;
        if let Some(df) = df_model {
            let cap_bytes = (3 * b) * (df.config().concat_dim() as usize) * 2;
            let need_realloc = ws
                .dflash2_cap_buf
                .as_ref()
                .is_none_or(|(cap, _)| *cap < cap_bytes);
            if need_realloc {
                let buf = self.ctx.alloc_zeroed_buffer(cap_bytes, Placement::Host)?;
                ws.dflash2_cap_buf = Some((cap_bytes, buf));
            }
        }
        let async_prime = ws.async_prime && !is_dflash2;
        let mut prev_prime = ws.pending_prime.take();

        // Phase 0 (Batched DFlash2): run all `B` isolated RING8 draft passes in ONE shared
        // concurrent GPU command buffer sharing the 259 MiB MXFP4 DFlash2 weights!
        let mut df_verify_ids = Vec::new();
        let mut df_dist_packed = Vec::new();
        if let (Some(df), Some(df_list)) = (df_model, df_sessions.as_deref_mut()) {
            let mut anchor_emb = vec![0.0_f32; tc.hidden_size as usize];
            let mut draft_batch = self.ctx.begin_concurrent_batch(true)?;
            for (slot_i, df_sess) in df_list.iter_mut().enumerate() {
                let anchor_tok = cur_toks[slot_i].cast_unsigned();
                self.embed_row_f32_into(anchor_tok, &mut anchor_emb)?;
                let (samp, seed) = slots.and_then(|sl| sl.get(slot_i)).map_or_else(
                    || {
                        (
                            SamplingConfig::default(),
                            0xD1F2_u32.wrapping_add(slot_i as u32),
                        )
                    },
                    |s| (s.sampling, s.step_seed ^ 0xD1F2_u32),
                );
                let _ = df.encode_propose_into(
                    &*self.ctx,
                    &self.pipes,
                    &mut draft_batch,
                    df_sess,
                    anchor_tok,
                    &anchor_emb,
                    &self.lm_head,
                    self.vocab_map.as_deref(),
                    None,
                    2,
                    samp,
                    seed,
                )?;
            }
            draft_batch.commit_and_wait()?;
            df_verify_ids.resize(3 * b, 0_i32);
            df_verify_ids[..b].copy_from_slice(&cur_toks[..b]);
            if use_stochastic {
                df_dist_packed.resize(2 * b * DFLASH2_SPARSE_M, [u32::MAX, 0_u32]);
            }
            let mut slot_drafts = [0_u32; 2];
            let mut slot_dist = [[u32::MAX, 0_u32]; 2 * DFLASH2_SPARSE_M];
            for (slot_i, df_sess) in df_list.iter().enumerate() {
                df_sess.s_draft_ids.read_into(&mut slot_drafts)?;
                df_verify_ids[b + slot_i] = i32::try_from(slot_drafts[0]).unwrap_or(0);
                df_verify_ids[2 * b + slot_i] = i32::try_from(slot_drafts[1]).unwrap_or(0);
                if use_stochastic {
                    df_sess.s_draft_dist.read_into(&mut slot_dist)?;
                    let dst0 = slot_i * DFLASH2_SPARSE_M;
                    let dst1 = (b + slot_i) * DFLASH2_SPARSE_M;
                    df_dist_packed[dst0..dst0 + DFLASH2_SPARSE_M]
                        .copy_from_slice(&slot_dist[..DFLASH2_SPARSE_M]);
                    df_dist_packed[dst1..dst1 + DFLASH2_SPARSE_M]
                        .copy_from_slice(&slot_dist[DFLASH2_SPARSE_M..2 * DFLASH2_SPARSE_M]);
                }
            }
        }

        let Some(mtp_ws) = ws.mtp_k2.as_mut() else {
            return Err(EngineError::InvalidInput(
                "failed to initialize batched MTP K=2 workspace".to_owned(),
            ));
        };

        let write_u64 = |dst: &mut [u8], off: usize, v: u64| {
            dst[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        };
        let write_u32 = |dst: &mut [u8], off: usize, v: u32| {
            dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        };

        // 1. Populate unified Draft1(B) + Draft2(B) + Verify(3B) slot table & initial tokens.
        if is_dflash2 {
            mtp_ws.verify_ids_buf.write_slice(&df_verify_ids)?;
            if use_stochastic {
                mtp_ws.draft_dist_buf.write_slice(&df_dist_packed)?;
            }
        } else {
            mtp_ws.verify_ids_buf.write_slice(cur_toks)?;
        }
        if use_stochastic && let Some(sl) = slots {
            let descs: Vec<BatchedSampleSlotDesc> = sl
                .iter()
                .map(|s| BatchedSampleSlotDesc {
                    inv_temp: if s.sampling.is_greedy() {
                        0.0
                    } else {
                        1.0 / s.sampling.temperature
                    },
                    top_p: s.sampling.top_p,
                    min_p: s.sampling.min_p,
                    top_k: s.sampling.top_k,
                    rng_seed: s.step_seed,
                    ..BatchedSampleSlotDesc::default()
                })
                .collect();
            mtp_ws.sample_slot_descs.write_slice(&descs)?;
        }
        {
            let bytes = mtp_ws.slot_table.as_mut_bytes()?;
            if !is_dflash2 {
                for (slot_i, cache) in caches.iter().enumerate() {
                    let Some(LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        offset,
                        max_ctx,
                    }) = cache.mtp_layer.as_ref()
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing mtp_layer QSA cache on batched MTP K=2 slot".to_owned(),
                        ));
                    };
                    let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                        k_cache.view().gpu_address(),
                        v_cache.view().gpu_address(),
                        pending_k.view().gpu_address(),
                        block_keys.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for batched MTP K=2 QSA cache".to_owned(),
                        ));
                    };
                    let Some(last_h) = cache.last_h.as_ref() else {
                        return Err(EngineError::InvalidInput(
                            "missing last_h on batched MTP K=2 slot".to_owned(),
                        ));
                    };
                    let Some(lh_addr) = last_h.view().gpu_address() else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU address for batched MTP K=2 last_h".to_owned(),
                        ));
                    };
                    let lh_off = mtp_ws.last_h_gather_off + slot_i * 16;
                    write_u64(bytes, lh_off, lh_addr);
                    write_u32(bytes, lh_off + 8, u32::try_from(slot_i).unwrap_or(0));
                    write_u32(bytes, lh_off + 12, 0);
                    for (base_off, pos_off) in [
                        (mtp_ws.mtp_draft1_qsa_off, *offset),
                        (mtp_ws.mtp_draft2_qsa_off, *offset + 1),
                    ] {
                        let off = base_off + slot_i * QSA_SLOT_DESC_BYTES;
                        write_u64(bytes, off, kc);
                        write_u64(bytes, off + 8, vc);
                        write_u64(bytes, off + 16, pk);
                        write_u64(bytes, off + 24, bk);
                        write_u32(bytes, off + 32, pos_off);
                        write_u32(bytes, off + 36, *max_ctx);
                        write_u32(bytes, off + 40, (pos_off + 1) / r_idx);
                        write_u32(bytes, off + 44, 0);
                    }
                }
            }
            for (li, layer) in self.layers.iter().enumerate() {
                if layer.ple.is_some() && mtp_ws.ple_ver0_offs[li] != usize::MAX {
                    for (slot_i, cache) in caches.iter().enumerate() {
                        let LayerCache::DeltaNet {
                            ple_ngram_tail: Some(ple_nt),
                            ple_conv_state: Some(ple_cs),
                            ple_active,
                            ..
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing PLE cache on batched MTP K=2 verify".to_owned(),
                            ));
                        };
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        let (
                            Some(p_nt),
                            Some(n_nt),
                            Some(s1_nt),
                            Some(s2_nt),
                            Some(p_cs),
                            Some(n_cs),
                            Some(s1_cs),
                            Some(s2_cs),
                        ) = (
                            ple_nt[cur_p].view().gpu_address(),
                            ple_nt[nxt_p].view().gpu_address(),
                            mtp_ws.spec1_ple_tail[li][slot_i].view().gpu_address(),
                            mtp_ws.spec2_ple_tail[li][slot_i].view().gpu_address(),
                            ple_cs[cur_p].view().gpu_address(),
                            ple_cs[nxt_p].view().gpu_address(),
                            mtp_ws.spec1_ple_conv[li][slot_i].view().gpu_address(),
                            mtp_ws.spec2_ple_conv[li][slot_i].view().gpu_address(),
                        )
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing GPU addresses for batched MTP K=2 PLE".to_owned(),
                            ));
                        };
                        let off0 = mtp_ws.ple_ver0_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off0, p_nt);
                        write_u64(bytes, off0 + 8, n_nt);
                        write_u64(bytes, off0 + 16, p_cs);
                        write_u64(bytes, off0 + 24, n_cs);
                        let off1 = mtp_ws.ple_ver1_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off1, n_nt);
                        write_u64(bytes, off1 + 8, s1_nt);
                        write_u64(bytes, off1 + 16, n_cs);
                        write_u64(bytes, off1 + 24, s1_cs);
                        let off2 = mtp_ws.ple_ver2_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off2, s1_nt);
                        write_u64(bytes, off2 + 8, s2_nt);
                        write_u64(bytes, off2 + 16, s1_cs);
                        write_u64(bytes, off2 + 24, s2_cs);
                    }
                }
                match &layer.mixer {
                    Mixer::Gdn(_) => {
                        for (slot_i, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_state,
                                conv_active,
                                recurrent_state,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN cache on batched MTP K=2 verify".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            if mtp_ws.use_gdn_1write {
                                let (
                                    Some(p_c),
                                    Some(n_c),
                                    Some(s1_c),
                                    Some(s2_c),
                                    Some(rec),
                                    Some(s1_rec),
                                ) = (
                                    conv_state[cur_c].view().gpu_address(),
                                    conv_state[nxt_c].view().gpu_address(),
                                    mtp_ws.spec1_gdn_conv[li][slot_i].view().gpu_address(),
                                    mtp_ws.spec2_gdn_conv[li][slot_i].view().gpu_address(),
                                    recurrent_state.view().gpu_address(),
                                    mtp_ws.spec1_gdn_rec[li][slot_i].view().gpu_address(),
                                )
                                else {
                                    return Err(EngineError::InvalidInput(
                                        "missing GPU addresses for batched MTP K=2 1-write GDN"
                                            .to_owned(),
                                    ));
                                };
                                let off1w = mtp_ws.gdn_ver1w_offs[li]
                                    + slot_i * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES;
                                write_u64(bytes, off1w, p_c);
                                write_u64(bytes, off1w + 8, n_c);
                                write_u64(bytes, off1w + 16, s1_c);
                                write_u64(bytes, off1w + 24, s2_c);
                                write_u64(bytes, off1w + 32, 0);
                                write_u64(bytes, off1w + 40, rec);
                                write_u64(bytes, off1w + 48, s1_rec);
                                write_u64(bytes, off1w + 56, 0);
                            } else {
                                let (
                                    Some(p_c),
                                    Some(n_c),
                                    Some(s1_c),
                                    Some(s2_c),
                                    Some(rec),
                                    Some(s1_rec),
                                    Some(s2_rec),
                                ) = (
                                    conv_state[cur_c].view().gpu_address(),
                                    conv_state[nxt_c].view().gpu_address(),
                                    mtp_ws.spec1_gdn_conv[li][slot_i].view().gpu_address(),
                                    mtp_ws.spec2_gdn_conv[li][slot_i].view().gpu_address(),
                                    recurrent_state.view().gpu_address(),
                                    mtp_ws.spec1_gdn_rec[li][slot_i].view().gpu_address(),
                                    mtp_ws.spec2_gdn_rec[li][slot_i].view().gpu_address(),
                                )
                                else {
                                    return Err(EngineError::InvalidInput(
                                        "missing GPU addresses for batched MTP K=2 GDN".to_owned(),
                                    ));
                                };
                                let off0 = mtp_ws.gdn_pre0_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off0, p_c);
                                write_u64(bytes, off0 + 8, n_c);
                                write_u64(bytes, off0 + 16, rec);
                                let off1 = mtp_ws.gdn_pre1_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off1, n_c);
                                write_u64(bytes, off1 + 8, s1_c);
                                write_u64(bytes, off1 + 16, s1_rec);
                                let off2 = mtp_ws.gdn_pre2_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off2, s1_c);
                                write_u64(bytes, off2 + 8, s2_c);
                                write_u64(bytes, off2 + 16, s2_rec);
                                let off3 =
                                    mtp_ws.gdn_ver3_offs[li] + slot_i * GDN_VERIFY3_SLOT_DESC_BYTES;
                                write_u64(bytes, off3, rec);
                                write_u64(bytes, off3 + 8, s1_rec);
                                write_u64(bytes, off3 + 16, s2_rec);
                            }
                        }
                    }
                    Mixer::Qsa(_) => {
                        for (slot_i, cache) in caches.iter().enumerate() {
                            let LayerCache::Qsa {
                                k_cache,
                                v_cache,
                                pending_k,
                                block_keys,
                                offset,
                                max_ctx,
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched QSA cache on batched MTP K=2 verify".to_owned(),
                                ));
                            };
                            let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                                k_cache.view().gpu_address(),
                                v_cache.view().gpu_address(),
                                pending_k.view().gpu_address(),
                                block_keys.view().gpu_address(),
                            ) else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP K=2 QSA".to_owned(),
                                ));
                            };
                            for (tok_j, pos_off) in [
                                (slot_i, *offset),
                                (b + slot_i, *offset + 1),
                                (2 * b + slot_i, *offset + 2),
                            ] {
                                let off = mtp_ws.qsa_ver3_offs[li] + tok_j * QSA_SLOT_DESC_BYTES;
                                write_u64(bytes, off, kc);
                                write_u64(bytes, off + 8, vc);
                                write_u64(bytes, off + 16, pk);
                                write_u64(bytes, off + 24, bk);
                                write_u32(bytes, off + 32, pos_off);
                                write_u32(bytes, off + 36, *max_ctx);
                                write_u32(bytes, off + 40, (pos_off + 1) / r_idx);
                                write_u32(bytes, off + 44, 0);
                            }
                        }
                    }
                }
            }
        }

        // Release `mtp_ws` borrow before invoking Phase 2 graph & Phase 3 commit helpers.
        let _ = mtp_ws;
        self.encode_batched_k2_graph(caches, ws, b, is_dflash2, df_model, use_stochastic)?;
        // Draft1 accurately wrote `(last_h, cur_tok)` into every slot's `mtp_layer` at `prev_off`.
        // (Draft2 speculatively wrote at `prev_off + 1` using approximate `h_d1`, which Prime1 will
        // overwrite with true `h_0` if accepted >= 1, or ignore if accepted == 0!)
        if let Some(p) = prev_prime.take() {
            p.wait()?;
        }
        if !is_dflash2 {
            for cache in caches.iter_mut() {
                if let Some(LayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut() {
                    *offset += 1;
                }
            }
        }

        self.commit_batched_k2(
            caches,
            ws,
            eos_ids,
            max_accept,
            b,
            async_prime,
            df_model,
            df_sessions,
            use_stochastic,
        )
    }
}
