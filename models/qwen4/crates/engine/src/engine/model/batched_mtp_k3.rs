use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Returns `true` when Single-Graph `K = 3` Batched MTP (`Draft1(B) -> Draft2(B) ->
    /// Draft3(B) -> Verify(4B)` backed by 1-Write Optimistic GDN Verify + Sparse Reject Replay,
    /// `clade:RFC-132` P3) can run on all `caches` within the device VRAM budget.
    #[must_use]
    pub fn can_batched_mtp_k3(&self, caches: &[&mut ModelCache<B>]) -> bool {
        let tc = &self.config.text_config;
        if !self.supports_batched_mtp_k2()
            || !self.pipes.has_batched_slot_tables()
            || !self.pipes.has_gdn_verify_1write()
            || tc.linear_conv_kernel_dim != 4
            || caches.len() < 2
            || caches.len() > 32
        {
            return false;
        }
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
            // 1-Write GDN only allocates ONE speculative recurrent state copy + 4*B scratch.
            let est_k3_bytes = gdn_layers
                .saturating_mul(caches.len())
                .saturating_mul(gdn_rec_bytes)
                .saturating_add(512 * 1024 * 1024);
            if u64::try_from(est_k3_bytes).unwrap_or(u64::MAX) > working_set / 4 {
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
                && c.processed_tokens.saturating_add(4) <= tc.indexer_budget
        })
    }

    /// Lazily allocates `ws.mtp_k3` sized for `min_b.max(8).min(ws.max_batch)` concurrent K=3 MTP
    /// slots (`B <= 32`, `clade:RFC-132` P3).
    #[allow(clippy::too_many_lines)]
    fn ensure_batched_mtp_k3_workspace(
        &self,
        ws: &mut BatchedDecodeWorkspace<B>,
        min_b: u32,
    ) -> Result<()> {
        if ws.mtp_k3.as_ref().is_some_and(|m| m.cap >= min_b) {
            return Ok(());
        }
        ws.drain_pending()?;
        let tc = &self.config.text_config;
        let cap = min_b.max(8).min(ws.max_batch);
        let cap_usize = cap as usize;
        let three_cap_usize = cap_usize.saturating_mul(3);
        let four_cap = cap.saturating_mul(4);
        let four_cap_usize = four_cap as usize;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let hc_d_bytes = (hc_d as usize).saturating_mul(2);

        let verify_scratch =
            Scratch::for_batched_decode(&*self.ctx, tc, four_cap, ws.max_ctx, self.active_vocab())?;
        let io_3b = three_cap_usize.saturating_mul(4).max(16);
        let io_4b = four_cap_usize.saturating_mul(4).max(16);
        let draft_h_in = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let draft_h1_out = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let draft_h2_out = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let prime_ids_buf = self.ctx.alloc_buffer(io_3b, Placement::Host)?;
        let verify_ids_buf = self.ctx.alloc_buffer(io_4b, Placement::Host)?;
        let verify_out_buf = self.ctx.alloc_buffer(io_4b, Placement::Host)?;
        let verify_accepted_buf = self.ctx.alloc_zeroed_buffer(io_4b, Placement::Host)?;
        let sample_slot_descs = self.ctx.alloc_zeroed_buffer(
            cap_usize
                .saturating_mul(std::mem::size_of::<BatchedSampleSlotDesc>())
                .max(64),
            Placement::Host,
        )?;
        let draft_dist_buf = self.ctx.alloc_zeroed_buffer(
            three_cap_usize
                .saturating_mul(MTP_SPARSE_DIST_M as usize)
                .saturating_mul(8)
                .max(64),
            Placement::Device,
        )?;
        let verify_h_out = self
            .ctx
            .alloc_buffer(four_cap_usize * hc_d_bytes, Placement::Device)?;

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
        let replay_layer_bytes = three_cap_usize
            .saturating_mul(tc.linear_num_value_heads as usize)
            .saturating_mul(GDN_REPLAY_HEAD_BYTES);

        let align64 = |n: usize| (n + 63) & !63;
        let mut cursor = 0_usize;
        let last_h_gather_off = cursor;
        cursor += align64(cap_usize * 16);
        let mtp_draft1_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mtp_draft2_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mtp_draft3_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);

        let mut prime_cursor =
            align64(cap_usize * 16) + 3 * align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mut spec_gdn_rec = Vec::with_capacity(self.layers.len());
        let mut spec1_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec2_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec3_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec1_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec2_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec3_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec1_ple_tail = Vec::with_capacity(self.layers.len());
        let mut spec2_ple_tail = Vec::with_capacity(self.layers.len());
        let mut spec3_ple_tail = Vec::with_capacity(self.layers.len());
        let mut replay_gdn_qkvgb = Vec::with_capacity(self.layers.len());
        let mut gdn_ver1w_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_replay_offs = Vec::with_capacity(self.layers.len());
        let mut qsa_ver4_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver0_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver1_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver2_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver3_offs = Vec::with_capacity(self.layers.len());

        for layer in &self.layers {
            if layer.ple.is_some() {
                let mut pc1 = Vec::with_capacity(cap_usize);
                let mut pc2 = Vec::with_capacity(cap_usize);
                let mut pc3 = Vec::with_capacity(cap_usize);
                let mut pt1 = Vec::with_capacity(cap_usize);
                let mut pt2 = Vec::with_capacity(cap_usize);
                let mut pt3 = Vec::with_capacity(cap_usize);
                for _ in 0..cap_usize {
                    pc1.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pc2.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pc3.push(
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
                    pt3.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                }
                spec1_ple_conv.push(pc1);
                spec2_ple_conv.push(pc2);
                spec3_ple_conv.push(pc3);
                spec1_ple_tail.push(pt1);
                spec2_ple_tail.push(pt2);
                spec3_ple_tail.push(pt3);
                ple_ver0_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver1_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver2_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver3_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
            } else {
                spec1_ple_conv.push(Vec::new());
                spec2_ple_conv.push(Vec::new());
                spec3_ple_conv.push(Vec::new());
                spec1_ple_tail.push(Vec::new());
                spec2_ple_tail.push(Vec::new());
                spec3_ple_tail.push(Vec::new());
                ple_ver0_offs.push(usize::MAX);
                ple_ver1_offs.push(usize::MAX);
                ple_ver2_offs.push(usize::MAX);
                ple_ver3_offs.push(usize::MAX);
            }
            match layer.mixer {
                Mixer::Gdn(_) => {
                    let mut r1 = Vec::with_capacity(cap_usize);
                    let mut c1 = Vec::with_capacity(cap_usize);
                    let mut c2 = Vec::with_capacity(cap_usize);
                    let mut c3 = Vec::with_capacity(cap_usize);
                    for _ in 0..cap_usize {
                        r1.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_rec_bytes, Placement::Device)?,
                        );
                        c1.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                        c2.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                        c3.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                    }
                    spec_gdn_rec.push(r1);
                    spec1_gdn_conv.push(c1);
                    spec2_gdn_conv.push(c2);
                    spec3_gdn_conv.push(c3);
                    gdn_ver1w_offs.push(cursor);
                    cursor += align64(cap_usize * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES);
                    gdn_replay_offs.push(prime_cursor);
                    prime_cursor += align64(cap_usize * GDN_VERIFY2_SLOT_DESC_BYTES);
                    replay_gdn_qkvgb.push(Some(
                        self.ctx
                            .alloc_buffer(replay_layer_bytes.max(64), Placement::Device)?,
                    ));
                    qsa_ver4_offs.push(usize::MAX);
                }
                Mixer::Qsa(_) => {
                    spec_gdn_rec.push(Vec::new());
                    spec1_gdn_conv.push(Vec::new());
                    spec2_gdn_conv.push(Vec::new());
                    spec3_gdn_conv.push(Vec::new());
                    gdn_ver1w_offs.push(usize::MAX);
                    gdn_replay_offs.push(usize::MAX);
                    replay_gdn_qkvgb.push(None);
                    qsa_ver4_offs.push(cursor);
                    cursor += align64(four_cap_usize * QSA_SLOT_DESC_BYTES);
                }
            }
        }

        let dummy_mtp_qsa = ModelCache::new_qsa_layer(&*self.ctx, tc, 4)?;
        let slot_table = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
        let prime_slot_table = self
            .ctx
            .alloc_buffer(prime_cursor.max(64), Placement::Host)?;
        let replay_steps_buf = self
            .ctx
            .alloc_zeroed_buffer(cap_usize.saturating_mul(4).max(16), Placement::Host)?;
        let p_qsa_stride = align64(cap_usize * QSA_SLOT_DESC_BYTES);
        ws.mtp_k3 = Some(BatchedMtpK3Workspace {
            cap,
            verify_scratch,
            draft_h_in,
            draft_h1_out,
            draft_h2_out,
            prime_ids_buf,
            verify_ids_buf,
            verify_out_buf,
            verify_accepted_buf,
            sample_slot_descs,
            draft_dist_buf,
            verify_h_out,
            spec_gdn_rec,
            spec1_gdn_conv,
            spec2_gdn_conv,
            spec3_gdn_conv,
            spec1_ple_conv,
            spec2_ple_conv,
            spec3_ple_conv,
            spec1_ple_tail,
            spec2_ple_tail,
            spec3_ple_tail,
            replay_gdn_qkvgb,
            replay_steps_buf,
            dummy_mtp_qsa,
            slot_table,
            prime_slot_table,
            last_h_gather_off,
            last_h_scatter_off: 0,
            mtp_draft1_qsa_off,
            mtp_draft2_qsa_off,
            mtp_draft3_qsa_off,
            mtp_prime1_qsa_off: align64(cap_usize * 16),
            mtp_prime2_qsa_off: align64(cap_usize * 16) + p_qsa_stride,
            mtp_prime3_qsa_off: align64(cap_usize * 16) + 2 * p_qsa_stride,
            gdn_ver1w_offs,
            gdn_replay_offs,
            qsa_ver4_offs,
            ple_ver0_offs,
            ple_ver1_offs,
            ple_ver2_offs,
            ple_ver3_offs,
        });
        Ok(())
    }

    /// Runs ONE lossless Single-Graph `K = 3` Batched MTP speculative decode cycle across `B`
    /// concurrent greedy sequences (`B >= 2`, up to `4` tokens emitted per slot, `clade:RFC-132`
    /// P3).
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    pub fn step_batched_mtp_k3_decode(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_mtp_k3_decode_sampled(cur_toks, eos_ids, max_accept, None, caches, ws)
    }

    /// Runs ONE lossless Single-Graph `K = 3` Batched MTP speculative decode cycle (`Draft1(B) ->
    /// Draft2(B) -> Draft3(B) -> Verify(4B)` backed by 1-Write Optimistic GDN Verify + Sparse
    /// Reject Replay, `clade:RFC-132` P3) supporting both greedy and per-slot stochastic sampling.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn step_batched_mtp_k3_decode_sampled(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        let b = caches.len();
        if b < 2
            || cur_toks.len() != b
            || max_accept.len() != b
            || slots.is_some_and(|s| s.len() != b)
        {
            return Err(EngineError::InvalidInput(format!(
                "batched MTP K=3 decode length mismatch: b={b}, cur_toks={}, max_accept={}",
                cur_toks.len(),
                max_accept.len()
            )));
        }
        let use_stochastic = slots.is_some_and(|sl| sl.iter().any(|s| !s.sampling.is_greedy()));
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(EngineError::InvalidInput(
                "batched MTP K=3 requested on model without MTP head".to_owned(),
            ));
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
            let need = cache.processed_tokens.saturating_add(8);
            if need > cache.max_ctx {
                ws.drain_pending()?;
            }
            cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
            max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
        }
        self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;
        self.ensure_batched_mtp_k3_workspace(ws, b_u32)?;
        let async_prime = ws.async_prime;
        let mut prev_prime = ws.pending_prime.take();

        let Some(mtp_ws) = ws.mtp_k3.as_mut() else {
            return Err(EngineError::InvalidInput(
                "failed to initialize batched MTP K=3 workspace".to_owned(),
            ));
        };

        let write_u64 = |dst: &mut [u8], off: usize, v: u64| {
            dst[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        };
        let write_u32 = |dst: &mut [u8], off: usize, v: u32| {
            dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        };

        // 1. Populate unified Draft1(B) + Draft2(B) + Draft3(B) + Verify(4B) slot table.
        mtp_ws.verify_ids_buf.write_slice(cur_toks)?;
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
                        "missing mtp_layer QSA cache on batched MTP K=3 slot".to_owned(),
                    ));
                };
                let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                    k_cache.view().gpu_address(),
                    v_cache.view().gpu_address(),
                    pending_k.view().gpu_address(),
                    block_keys.view().gpu_address(),
                ) else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU addresses for batched MTP K=3 QSA cache".to_owned(),
                    ));
                };
                let Some(lh_addr) = cache.last_h.as_ref().and_then(|b| b.view().gpu_address())
                else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU address for batched MTP K=3 last_h".to_owned(),
                    ));
                };
                let lh_off = mtp_ws.last_h_gather_off + slot_i * 16;
                write_u64(bytes, lh_off, lh_addr);
                write_u32(bytes, lh_off + 8, u32::try_from(slot_i).unwrap_or(0));
                write_u32(bytes, lh_off + 12, 0);
                for (base_off, pos_off) in [
                    (mtp_ws.mtp_draft1_qsa_off, *offset),
                    (mtp_ws.mtp_draft2_qsa_off, *offset + 1),
                    (mtp_ws.mtp_draft3_qsa_off, *offset + 2),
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
                                "missing PLE cache on batched MTP K=3 verify".to_owned(),
                            ));
                        };
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        let (
                            Some(p_nt),
                            Some(n_nt),
                            Some(s1_nt),
                            Some(s2_nt),
                            Some(s3_nt),
                            Some(p_cs),
                            Some(n_cs),
                            Some(s1_cs),
                            Some(s2_cs),
                            Some(s3_cs),
                        ) = (
                            ple_nt[cur_p].view().gpu_address(),
                            ple_nt[nxt_p].view().gpu_address(),
                            mtp_ws.spec1_ple_tail[li][slot_i].view().gpu_address(),
                            mtp_ws.spec2_ple_tail[li][slot_i].view().gpu_address(),
                            mtp_ws.spec3_ple_tail[li][slot_i].view().gpu_address(),
                            ple_cs[cur_p].view().gpu_address(),
                            ple_cs[nxt_p].view().gpu_address(),
                            mtp_ws.spec1_ple_conv[li][slot_i].view().gpu_address(),
                            mtp_ws.spec2_ple_conv[li][slot_i].view().gpu_address(),
                            mtp_ws.spec3_ple_conv[li][slot_i].view().gpu_address(),
                        )
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing GPU addresses for batched MTP K=3 PLE".to_owned(),
                            ));
                        };
                        for (base, nt_in, nt_out, cs_in, cs_out) in [
                            (mtp_ws.ple_ver0_offs[li], p_nt, n_nt, p_cs, n_cs),
                            (mtp_ws.ple_ver1_offs[li], n_nt, s1_nt, n_cs, s1_cs),
                            (mtp_ws.ple_ver2_offs[li], s1_nt, s2_nt, s1_cs, s2_cs),
                            (mtp_ws.ple_ver3_offs[li], s2_nt, s3_nt, s2_cs, s3_cs),
                        ] {
                            let off = base + slot_i * PLE_SLOT_DESC_BYTES;
                            write_u64(bytes, off, nt_in);
                            write_u64(bytes, off + 8, nt_out);
                            write_u64(bytes, off + 16, cs_in);
                            write_u64(bytes, off + 24, cs_out);
                        }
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
                                    "mismatched GDN cache on batched MTP K=3 verify".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            let (
                                Some(p_c),
                                Some(n_c),
                                Some(s1_c),
                                Some(s2_c),
                                Some(s3_c),
                                Some(rec),
                                Some(s_rec),
                            ) = (
                                conv_state[cur_c].view().gpu_address(),
                                conv_state[nxt_c].view().gpu_address(),
                                mtp_ws.spec1_gdn_conv[li][slot_i].view().gpu_address(),
                                mtp_ws.spec2_gdn_conv[li][slot_i].view().gpu_address(),
                                mtp_ws.spec3_gdn_conv[li][slot_i].view().gpu_address(),
                                recurrent_state.view().gpu_address(),
                                mtp_ws.spec_gdn_rec[li][slot_i].view().gpu_address(),
                            )
                            else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP K=3 GDN".to_owned(),
                                ));
                            };
                            let off1w = mtp_ws.gdn_ver1w_offs[li]
                                + slot_i * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES;
                            write_u64(bytes, off1w, p_c);
                            write_u64(bytes, off1w + 8, n_c);
                            write_u64(bytes, off1w + 16, s1_c);
                            write_u64(bytes, off1w + 24, s2_c);
                            write_u64(bytes, off1w + 32, s3_c);
                            write_u64(bytes, off1w + 40, rec);
                            write_u64(bytes, off1w + 48, s_rec);
                            write_u64(bytes, off1w + 56, 0);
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
                                    "mismatched QSA cache on batched MTP K=3 verify".to_owned(),
                                ));
                            };
                            let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                                k_cache.view().gpu_address(),
                                v_cache.view().gpu_address(),
                                pending_k.view().gpu_address(),
                                block_keys.view().gpu_address(),
                            ) else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP K=3 QSA".to_owned(),
                                ));
                            };
                            for (tok_j, pos_off) in [
                                (slot_i, *offset),
                                (b + slot_i, *offset + 1),
                                (2 * b + slot_i, *offset + 2),
                                (3 * b + slot_i, *offset + 3),
                            ] {
                                let off = mtp_ws.qsa_ver4_offs[li] + tok_j * QSA_SLOT_DESC_BYTES;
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

        let _ = mtp_ws;
        self.encode_batched_k3_graph(mtp, caches, ws, b, use_stochastic)?;
        if let Some(p) = prev_prime.take() {
            p.wait()?;
        }
        for cache in caches.iter_mut() {
            if let Some(LayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        self.commit_batched_k3(
            mtp,
            caches,
            ws,
            eos_ids,
            max_accept,
            b,
            async_prime,
            use_stochastic,
        )
    }
}
