use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Returns `true` when zero-copy pointer-swap `K = 1` Batched MTP speculative decoding can run
    /// on all `caches` (requires embedded MTP head, Metal/CUDA pointer-table batched kernels, `D ==
    /// 128`, `B >= 2`, aligned `mtp_layer` + `last_h` on every cache, and dense QSA context `<=
    /// indexer_budget`).
    #[must_use]
    pub fn can_batched_mtp(&self, caches: &[&mut ModelCache<B>]) -> bool {
        let tc = &self.config.text_config;
        if self.mtp.is_none()
            || !self.pipes.has_batched_slot_tables()
            || tc.linear_key_head_dim != 128
            || caches.len() < 2
        {
            return false;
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
                && c.processed_tokens.saturating_add(2) <= tc.indexer_budget
        })
    }

    /// Lazily allocates `ws.mtp` sized for `ws.max_batch` concurrent K=1 MTP slots.
    fn ensure_batched_mtp_workspace(&self, ws: &mut BatchedDecodeWorkspace<B>) -> Result<()> {
        if ws.mtp.is_some() {
            return Ok(());
        }
        let tc = &self.config.text_config;
        let cap = ws.max_batch;
        let cap_usize = cap as usize;
        let two_cap = cap.saturating_mul(2);
        let two_cap_usize = two_cap as usize;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let hc_d_bytes = (hc_d as usize).saturating_mul(2);

        let verify_scratch =
            Scratch::for_batched_decode(&*self.ctx, tc, two_cap, ws.max_ctx, self.active_vocab())?;
        let io_b = cap_usize.saturating_mul(4).max(16);
        let io_2b = two_cap_usize.saturating_mul(4).max(16);
        let draft_h_in = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let prime_ids_buf = self.ctx.alloc_buffer(io_b, Placement::Host)?;
        let verify_ids_buf = self.ctx.alloc_buffer(io_2b, Placement::Host)?;
        let verify_out_buf = self.ctx.alloc_buffer(io_2b, Placement::Host)?;
        let verify_accepted_buf = self.ctx.alloc_zeroed_buffer(io_2b, Placement::Host)?;
        let sample_slot_descs = self.ctx.alloc_zeroed_buffer(
            cap_usize
                .saturating_mul(std::mem::size_of::<BatchedSampleSlotDesc>())
                .max(64),
            Placement::Host,
        )?;
        let draft_dist_buf = self.ctx.alloc_zeroed_buffer(
            cap_usize
                .saturating_mul(MTP_SPARSE_DIST_M as usize)
                .saturating_mul(8)
                .max(64),
            Placement::Device,
        )?;
        let verify_h_out = self
            .ctx
            .alloc_buffer(two_cap_usize * hc_d_bytes, Placement::Device)?;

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
        let mtp_draft_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);

        let use_gdn_1write = self.pipes.has_gdn_verify_1write() && tc.linear_conv_kernel_dim == 4;
        let replay_layer_bytes = cap_usize
            .saturating_mul(tc.linear_num_value_heads as usize)
            .saturating_mul(GDN_REPLAY_HEAD_BYTES);
        let mut prime_cursor = align64(cap_usize * 16) + align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mut spec_gdn_rec = Vec::with_capacity(self.layers.len());
        let mut spec_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec_ple_tail = Vec::with_capacity(self.layers.len());
        let mut gdn_pre0_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_pre1_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_ver2_offs = Vec::with_capacity(self.layers.len());
        let mut replay_gdn_qkvgb = Vec::with_capacity(self.layers.len());
        let mut gdn_ver1w_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_replay_offs = Vec::with_capacity(self.layers.len());
        let mut qsa_ver2_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver0_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver1_offs = Vec::with_capacity(self.layers.len());

        for layer in &self.layers {
            if layer.ple.is_some() {
                let mut pc = Vec::with_capacity(cap_usize);
                let mut pt = Vec::with_capacity(cap_usize);
                for _ in 0..cap_usize {
                    pc.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pt.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                }
                spec_ple_conv.push(pc);
                spec_ple_tail.push(pt);
                ple_ver0_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver1_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
            } else {
                spec_ple_conv.push(Vec::new());
                spec_ple_tail.push(Vec::new());
                ple_ver0_offs.push(usize::MAX);
                ple_ver1_offs.push(usize::MAX);
            }
            match layer.mixer {
                Mixer::Gdn(_) => {
                    let mut recs = Vec::with_capacity(cap_usize);
                    let mut convs = Vec::with_capacity(cap_usize);
                    for _ in 0..cap_usize {
                        recs.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_rec_bytes, Placement::Device)?,
                        );
                        convs.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                    }
                    spec_gdn_rec.push(recs);
                    spec_gdn_conv.push(convs);
                    if use_gdn_1write {
                        gdn_pre0_offs.push(usize::MAX);
                        gdn_pre1_offs.push(usize::MAX);
                        gdn_ver2_offs.push(usize::MAX);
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
                        gdn_ver2_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_VERIFY2_SLOT_DESC_BYTES);
                        gdn_ver1w_offs.push(usize::MAX);
                        gdn_replay_offs.push(usize::MAX);
                        replay_gdn_qkvgb.push(None);
                    }
                    qsa_ver2_offs.push(usize::MAX);
                }
                Mixer::Qsa(_) => {
                    spec_gdn_rec.push(Vec::new());
                    spec_gdn_conv.push(Vec::new());
                    gdn_pre0_offs.push(usize::MAX);
                    gdn_pre1_offs.push(usize::MAX);
                    gdn_ver2_offs.push(usize::MAX);
                    gdn_ver1w_offs.push(usize::MAX);
                    gdn_replay_offs.push(usize::MAX);
                    replay_gdn_qkvgb.push(None);
                    qsa_ver2_offs.push(cursor);
                    cursor += align64(two_cap_usize * QSA_SLOT_DESC_BYTES);
                }
            }
        }

        let dummy_mtp_qsa = ModelCache::new_qsa_layer(&*self.ctx, tc, 4)?;
        let slot_table = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
        let prime_slot_table = self
            .ctx
            .alloc_buffer(prime_cursor.max(64), Placement::Host)?;
        let replay_steps_buf = if use_gdn_1write {
            Some(self.ctx.alloc_zeroed_buffer(io_b, Placement::Host)?)
        } else {
            None
        };
        ws.mtp = Some(BatchedMtpWorkspace {
            verify_scratch,
            draft_h_in,
            prime_ids_buf,
            verify_ids_buf,
            verify_out_buf,
            verify_accepted_buf,
            sample_slot_descs,
            draft_dist_buf,
            verify_h_out,
            spec_gdn_rec,
            spec_gdn_conv,
            spec_ple_conv,
            spec_ple_tail,
            dummy_mtp_qsa,
            slot_table,
            prime_slot_table,
            last_h_gather_off,
            last_h_scatter_off: 0,
            mtp_prime_qsa_off: align64(cap_usize * 16),
            mtp_draft_qsa_off,
            gdn_pre0_offs,
            gdn_pre1_offs,
            gdn_ver2_offs,
            use_gdn_1write,
            replay_gdn_qkvgb,
            replay_steps_buf,
            gdn_ver1w_offs,
            gdn_replay_offs,
            qsa_ver2_offs,
            ple_ver0_offs,
            ple_ver1_offs,
        });
        Ok(())
    }

    /// Runs ONE lossless zero-copy pointer-swap `K = 1` Batched MTP speculative decode cycle
    /// across `B` concurrent greedy sequences (`B >= 2`):
    /// 1. **Batched 1-layer MTP Draft** (`S = B`, `~0.45 ms`): drafts 1 candidate token per slot.
    /// 2. **Batched 40-layer Main Model Verify** (`S = 2 * B`, `[B accepted | B draft]` layout):
    ///    reads each GDN `rec_state` ONCE, writes accepted state in-place and speculative state to
    ///    `spec_gdn_rec` (100% CUDA Graph captured!).
    /// 3. **Zero-Copy Commit**:
    ///    - Accepted slots (`draft == pred_0`, not EOS, `max_accept >= 2`): O(1) pointer swap of
    ///      `rec_state` / `conv_state` / `ple`, QSA `offset += 2`, emits `[draft, pred_1]`, primes
    ///      `(h_0, draft)` into `cache.mtp_layer` (`< 0.08 ms`).
    ///    - Rejected slots (or EOS / 1-token cap): zero rollback (accepted state already
    ///      in-place!), QSA `offset += 1`, emits `[pred_0]`.
    ///
    /// Leaves every `cache` in exact aligned state (`mtp_layer.offset == processed_tokens - 1`,
    /// `last_h` updated) so sessions can join, leave, or finish on any step with zero drift.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn step_batched_mtp_decode(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_mtp_decode_sampled(cur_toks, eos_ids, max_accept, None, caches, ws)
    }

    /// Runs ONE lossless zero-copy pointer-swap `K = 1` Batched MTP speculative decode cycle
    /// supporting both greedy (`slots = None` or all greedy) and per-slot stochastic
    /// temperature/top-p/top-k/min-p sampling (`clade:RFC-129` M2) inside ONE constant CUDA Graph!
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn step_batched_mtp_decode_sampled(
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
                "batched MTP decode length mismatch: b={b}, cur_toks={}, max_accept={}",
                cur_toks.len(),
                max_accept.len()
            )));
        }
        let use_stochastic = slots.is_some_and(|sl| sl.iter().any(|s| !s.sampling.is_greedy()));
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(EngineError::InvalidInput(
                "batched MTP requested on model without MTP head".to_owned(),
            ));
        };
        let b_u32 = u32::try_from(b)
            .map_err(|_| EngineError::InvalidInput(format!("batch size {b} overflows u32")))?;
        let tc = &self.config.text_config;
        let hc = tc.hc_count;
        let d = tc.hidden_size;
        let hc_d = hc.checked_mul(d).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let hc_d_bytes = (hc_d as usize) * 2;
        let r_idx = tc.indexer_compress_ratio.max(1);

        let mut max_ctx_needed = ws.max_ctx;
        for cache in caches.iter_mut() {
            let need = cache.processed_tokens.saturating_add(4);
            if need > cache.max_ctx {
                ws.drain_pending()?;
            }
            cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
            max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
        }
        self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;
        self.ensure_batched_mtp_workspace(ws)?;
        let async_prime = ws.async_prime;
        let mut prev_prime = ws.pending_prime.take();

        let Some(mtp_ws) = ws.mtp.as_mut() else {
            return Err(EngineError::InvalidInput(
                "failed to initialize batched MTP workspace".to_owned(),
            ));
        };

        let write_u64 = |dst: &mut [u8], off: usize, v: u64| {
            dst[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        };
        let write_u32 = |dst: &mut [u8], off: usize, v: u32| {
            dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        };

        // -------------------------------------------------------------------
        // 1. Populate Unified Draft (`S = B`) + Verify (`S = 2 * B`) Slot Table & Input Tokens
        //    Token layout in `verify_ids_buf`: `[cur_tok[0..B], draft_tok[0..B]]`. Draft's
        //    `argmax_bf16_mapped` writes `draft_tok[0..B]` directly into `verify_ids_buf[B..2B]` on
        //    GPU so Draft + 40-layer Verify execute as ONE fused CUDA Graph with ZERO intermediate
        //    host-device synchronization!
        // -------------------------------------------------------------------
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
                        "missing mtp_layer QSA cache on batched MTP slot".to_owned(),
                    ));
                };
                let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                    k_cache.view().gpu_address(),
                    v_cache.view().gpu_address(),
                    pending_k.view().gpu_address(),
                    block_keys.view().gpu_address(),
                ) else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU addresses for batched MTP QSA cache".to_owned(),
                    ));
                };
                let Some(last_h) = cache.last_h.as_ref() else {
                    return Err(EngineError::InvalidInput(
                        "missing last_h on batched MTP slot".to_owned(),
                    ));
                };
                let Some(lh_addr) = last_h.view().gpu_address() else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU address for batched MTP last_h".to_owned(),
                    ));
                };
                let lh_off = mtp_ws.last_h_gather_off + slot_i * 16;
                write_u64(bytes, lh_off, lh_addr);
                write_u32(bytes, lh_off + 8, u32::try_from(slot_i).unwrap_or(0));
                write_u32(bytes, lh_off + 12, 0);
                let off = mtp_ws.mtp_draft_qsa_off + slot_i * QSA_SLOT_DESC_BYTES;
                write_u64(bytes, off, kc);
                write_u64(bytes, off + 8, vc);
                write_u64(bytes, off + 16, pk);
                write_u64(bytes, off + 24, bk);
                write_u32(bytes, off + 32, *offset);
                write_u32(bytes, off + 36, *max_ctx);
                write_u32(bytes, off + 40, (*offset + 1) / r_idx);
                write_u32(bytes, off + 44, 0);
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
                                "missing PLE cache on batched MTP verify".to_owned(),
                            ));
                        };
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        let (
                            Some(p_nt),
                            Some(n_nt),
                            Some(s_nt),
                            Some(p_cs),
                            Some(n_cs),
                            Some(s_cs),
                        ) = (
                            ple_nt[cur_p].view().gpu_address(),
                            ple_nt[nxt_p].view().gpu_address(),
                            mtp_ws.spec_ple_tail[li][slot_i].view().gpu_address(),
                            ple_cs[cur_p].view().gpu_address(),
                            ple_cs[nxt_p].view().gpu_address(),
                            mtp_ws.spec_ple_conv[li][slot_i].view().gpu_address(),
                        )
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing GPU addresses for batched MTP PLE".to_owned(),
                            ));
                        };
                        let off0 = mtp_ws.ple_ver0_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off0, p_nt);
                        write_u64(bytes, off0 + 8, n_nt);
                        write_u64(bytes, off0 + 16, p_cs);
                        write_u64(bytes, off0 + 24, n_cs);
                        let off1 = mtp_ws.ple_ver1_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off1, n_nt);
                        write_u64(bytes, off1 + 8, s_nt);
                        write_u64(bytes, off1 + 16, n_cs);
                        write_u64(bytes, off1 + 24, s_cs);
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
                                    "mismatched GDN cache on batched MTP verify".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            let (Some(p_c), Some(n_c), Some(s_c), Some(rec), Some(spec_rec)) = (
                                conv_state[cur_c].view().gpu_address(),
                                conv_state[nxt_c].view().gpu_address(),
                                mtp_ws.spec_gdn_conv[li][slot_i].view().gpu_address(),
                                recurrent_state.view().gpu_address(),
                                mtp_ws.spec_gdn_rec[li][slot_i].view().gpu_address(),
                            ) else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP GDN".to_owned(),
                                ));
                            };
                            if mtp_ws.use_gdn_1write {
                                let off1w = mtp_ws.gdn_ver1w_offs[li]
                                    + slot_i * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES;
                                write_u64(bytes, off1w, p_c);
                                write_u64(bytes, off1w + 8, n_c);
                                write_u64(bytes, off1w + 16, s_c);
                                write_u64(bytes, off1w + 24, 0);
                                write_u64(bytes, off1w + 32, 0);
                                write_u64(bytes, off1w + 40, rec);
                                write_u64(bytes, off1w + 48, spec_rec);
                                write_u64(bytes, off1w + 56, 0);
                            } else {
                                let off0 = mtp_ws.gdn_pre0_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off0, p_c);
                                write_u64(bytes, off0 + 8, n_c);
                                write_u64(bytes, off0 + 16, rec);
                                let off1 = mtp_ws.gdn_pre1_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off1, n_c);
                                write_u64(bytes, off1 + 8, s_c);
                                write_u64(bytes, off1 + 16, spec_rec);
                                let off2 =
                                    mtp_ws.gdn_ver2_offs[li] + slot_i * GDN_VERIFY2_SLOT_DESC_BYTES;
                                write_u64(bytes, off2, rec);
                                write_u64(bytes, off2 + 8, spec_rec);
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
                                    "mismatched QSA cache on batched MTP verify".to_owned(),
                                ));
                            };
                            let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                                k_cache.view().gpu_address(),
                                v_cache.view().gpu_address(),
                                pending_k.view().gpu_address(),
                                block_keys.view().gpu_address(),
                            ) else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP QSA".to_owned(),
                                ));
                            };
                            // Token 0 at `[slot_i]` (`offset`), Token 1 at `[b + slot_i]` (`offset
                            // + 1`)
                            for (tok_j, pos_off) in [(slot_i, *offset), (b + slot_i, *offset + 1)] {
                                let off = mtp_ws.qsa_ver2_offs[li] + tok_j * QSA_SLOT_DESC_BYTES;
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

        // -------------------------------------------------------------------
        // 2. Fused 1-Layer MTP Draft (`S = B`) + 40-Layer Verify (`S = 2 * B`) in ONE GPU Graph!
        // -------------------------------------------------------------------
        self.encode_batched_mtp_k1_graph(mtp, caches, mtp_ws, &ws.scratch, b, use_stochastic)?;

        // Every slot's `mtp_layer` just consumed `(last_h, cur_tok)` during Draft inside the fused
        // graph. The previous cycle's async Prime completed before this Draft+Verify ran on the
        // same FIFO stream, so draining its handle here is instantaneous (~0 us) and guarantees
        // `prime_slot_table` / `prime_ids_buf` are safe to overwrite.
        if let Some(p) = prev_prime.take() {
            p.wait()?;
        }
        for cache in caches.iter_mut() {
            if let Some(LayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        // -------------------------------------------------------------------
        // 3. Zero-Copy O(1) Pointer-Swap Commit + Lightweight MTP Prime
        // -------------------------------------------------------------------
        let mut outcomes = Vec::with_capacity(b);
        let mut accepted_indices: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut last_h_src_rows: Vec<u32> = Vec::with_capacity(b);
        let mut gdn_replay_steps: Vec<u32> = vec![0_u32; b];

        for slot_i in 0..b {
            let pred0 = mtp_ws.verify_out_buf.read_scalar::<u32>(slot_i)?;
            let pred1 = mtp_ws.verify_out_buf.read_scalar::<u32>(b + slot_i)?;
            let draft = mtp_ws.verify_ids_buf.read_scalar::<u32>(b + slot_i)?;
            let can_emit_two = max_accept[slot_i] >= 2 && !eos_ids.contains(&pred0);
            let draft_accepted = if use_stochastic {
                mtp_ws.verify_accepted_buf.read_scalar::<u32>(slot_i)? != 0
            } else {
                draft == pred0
            };
            let accepted = draft_accepted && can_emit_two;

            if accepted {
                // O(1) zero-copy pointer swap of speculative states into `caches[slot_i]`!
                for (li, layer) in self.layers.iter().enumerate() {
                    match &mut caches[slot_i].layers[li] {
                        LayerCache::DeltaNet {
                            conv_state,
                            conv_active,
                            recurrent_state,
                            ple_ngram_tail,
                            ple_conv_state,
                            ple_active,
                        } => {
                            let nxt_c = 1 - *conv_active;
                            std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec_gdn_conv[li][slot_i],
                            );
                            *conv_active = nxt_c;
                            std::mem::swap(recurrent_state, &mut mtp_ws.spec_gdn_rec[li][slot_i]);
                            if layer.ple.is_some()
                                && let (Some(ple_nt), Some(ple_cs)) =
                                    (ple_ngram_tail.as_mut(), ple_conv_state.as_mut())
                            {
                                let nxt_p = 1 - *ple_active;
                                std::mem::swap(
                                    &mut ple_nt[nxt_p],
                                    &mut mtp_ws.spec_ple_tail[li][slot_i],
                                );
                                std::mem::swap(
                                    &mut ple_cs[nxt_p],
                                    &mut mtp_ws.spec_ple_conv[li][slot_i],
                                );
                                *ple_active = nxt_p;
                            }
                        }
                        LayerCache::Qsa { offset, .. }
                        | LayerCache::QsaFrozenQ8 { offset, .. }
                        | LayerCache::QsaPaged { offset, .. }
                        | LayerCache::QsaPagedQ4 { offset, .. } => {
                            *offset += 2;
                        }
                    }
                }
                caches[slot_i].processed_tokens += 2;
                accepted_indices.push((slot_i, i32::try_from(draft).unwrap_or(0)));
                last_h_src_rows.push(u32::try_from(b + slot_i).unwrap_or(0));
                outcomes.push(BatchedMtpSlotOutcome {
                    emitted: [draft, pred1, 0, 0],
                    count: 2,
                    drafted: 1,
                    accepted_drafts: 1,
                });
            } else {
                // Rejected (or EOS / 1-token cap): conv/PLE post-tok0 state is ALREADY in-place;
                // under 1-Write Optimistic GDN (`clade:RFC-132` P1), swap untouched S_t into
                // `spec_gdn_rec` and replay 1 step into `recurrent_state` inside Prime!
                for (li, layer) in self.layers.iter().enumerate() {
                    match &mut caches[slot_i].layers[li] {
                        LayerCache::DeltaNet {
                            conv_active,
                            recurrent_state,
                            ple_active,
                            ..
                        } => {
                            *conv_active = 1 - *conv_active;
                            if mtp_ws.use_gdn_1write {
                                std::mem::swap(
                                    recurrent_state,
                                    &mut mtp_ws.spec_gdn_rec[li][slot_i],
                                );
                            }
                            if layer.ple.is_some() {
                                *ple_active = 1 - *ple_active;
                            }
                        }
                        LayerCache::Qsa { offset, .. }
                        | LayerCache::QsaFrozenQ8 { offset, .. }
                        | LayerCache::QsaPaged { offset, .. }
                        | LayerCache::QsaPagedQ4 { offset, .. } => {
                            *offset += 1;
                        }
                    }
                }
                if mtp_ws.use_gdn_1write {
                    gdn_replay_steps[slot_i] = 1;
                }
                caches[slot_i].processed_tokens += 1;
                last_h_src_rows.push(u32::try_from(slot_i).unwrap_or(0));
                outcomes.push(BatchedMtpSlotOutcome {
                    emitted: [pred0, 0, 0, 0],
                    count: 1,
                    drafted: 1,
                    accepted_drafts: 0,
                });
            }
        }

        // Update every slot's `cache.last_h` + prime `(h_0, draft)` into `mtp_layer` at FIXED
        // `s = B` (routing rejected slots to `dummy_mtp_qsa` so the Prime batch stays 100%
        // CUDA Graph captured instead of busting the graph cache on variable `n_acc`!).
        let n_acc = accepted_indices.len();
        if n_acc > 0 {
            let mut prime_ids = vec![0_i32; b];
            let mut is_accepted = vec![false; b];
            for &(slot_i, id) in &accepted_indices {
                prime_ids[slot_i] = id;
                is_accepted[slot_i] = true;
            }
            mtp_ws.prime_ids_buf.write_slice(&prime_ids)?;
            let LayerCache::Qsa {
                k_cache: dk,
                v_cache: dv,
                pending_k: dpk,
                block_keys: dbk,
                max_ctx: dmax,
                ..
            } = &mtp_ws.dummy_mtp_qsa
            else {
                return Err(EngineError::InvalidInput(
                    "invalid dummy_mtp_qsa cache".to_owned(),
                ));
            };
            let (Some(dk_a), Some(dv_a), Some(dpk_a), Some(dbk_a)) = (
                dk.view().gpu_address(),
                dv.view().gpu_address(),
                dpk.view().gpu_address(),
                dbk.view().gpu_address(),
            ) else {
                return Err(EngineError::InvalidInput(
                    "missing dummy_mtp_qsa GPU addresses".to_owned(),
                ));
            };
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for slot_i in 0..b {
                let off = mtp_ws.mtp_prime_qsa_off + slot_i * QSA_SLOT_DESC_BYTES;
                if is_accepted[slot_i] {
                    let Some(LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        offset,
                        max_ctx,
                    }) = caches[slot_i].mtp_layer.as_ref()
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing mtp_layer QSA cache on prime".to_owned(),
                        ));
                    };
                    let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                        k_cache.view().gpu_address(),
                        v_cache.view().gpu_address(),
                        pending_k.view().gpu_address(),
                        block_keys.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses on prime".to_owned(),
                        ));
                    };
                    write_u64(bytes, off, kc);
                    write_u64(bytes, off + 8, vc);
                    write_u64(bytes, off + 16, pk);
                    write_u64(bytes, off + 24, bk);
                    write_u32(bytes, off + 32, *offset);
                    write_u32(bytes, off + 36, *max_ctx);
                    write_u32(bytes, off + 40, (*offset + 1) / r_idx);
                    write_u32(bytes, off + 44, 0);
                } else {
                    write_u64(bytes, off, dk_a);
                    write_u64(bytes, off + 8, dv_a);
                    write_u64(bytes, off + 16, dpk_a);
                    write_u64(bytes, off + 24, dbk_a);
                    write_u32(bytes, off + 32, 0);
                    write_u32(bytes, off + 36, *dmax);
                    write_u32(bytes, off + 40, 0);
                    write_u32(bytes, off + 44, 0);
                }
            }
        }
        if mtp_ws.use_gdn_1write {
            if let Some(ref mut rs_buf) = mtp_ws.replay_steps_buf {
                rs_buf.write_slice(&gdn_replay_steps)?;
            }
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for (li, layer) in self.layers.iter().enumerate() {
                if !matches!(layer.mixer, Mixer::Gdn(_)) {
                    continue;
                }
                for (slot_i, cache) in caches.iter().enumerate() {
                    let LayerCache::DeltaNet {
                        recurrent_state, ..
                    } = &cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "mismatched GDN cache on K=1 replay".to_owned(),
                        ));
                    };
                    let (Some(src_rec), Some(dst_rec)) = (
                        mtp_ws.spec_gdn_rec[li][slot_i].view().gpu_address(),
                        recurrent_state.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for K=1 GDN replay".to_owned(),
                        ));
                    };
                    let off = mtp_ws.gdn_replay_offs[li] + slot_i * GDN_VERIFY2_SLOT_DESC_BYTES;
                    write_u64(bytes, off, src_rec);
                    write_u64(bytes, off + 8, dst_rec);
                }
            }
        }
        {
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for (slot_i, cache) in caches.iter().enumerate() {
                let Some(lh_addr) = cache.last_h.as_ref().and_then(|b| b.view().gpu_address())
                else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU address for batched MTP last_h scatter".to_owned(),
                    ));
                };
                let sc_off = mtp_ws.last_h_scatter_off + slot_i * 16;
                write_u64(bytes, sc_off, lh_addr);
                write_u32(bytes, sc_off + 8, last_h_src_rows[slot_i]);
                write_u32(bytes, sc_off + 12, 0);
            }
        }
        let new_pending = {
            let mut batch = self.ctx.begin_concurrent_batch(false)?;
            Self::register_indirect_mtp_qsa(&mut batch, caches, mtp_ws)?;
            let scatter_slots_v = mtp_ws
                .prime_slot_table
                .slice(mtp_ws.last_h_scatter_off, b * 16)?;
            self.pipes.mtp_scatter_bf16_rows_batched(
                &mut batch,
                mtp_ws.verify_h_out.view(),
                scatter_slots_v,
                b_u32,
                hc_d,
            )?;
            if mtp_ws.use_gdn_1write
                && let Some(ref rs_buf) = mtp_ws.replay_steps_buf
            {
                let gdn_replay_p = GdnParams {
                    s: b_u32,
                    hk: tc.linear_num_key_heads,
                    hv: tc.linear_num_value_heads,
                    d: tc.linear_key_head_dim,
                    conv_k: tc.linear_conv_kernel_dim,
                    in_stride: 0,
                    z_off: 0,
                    b_off: 0,
                    a_off: 0,
                    use_sigmoid: 0,
                    eps: tc.rms_norm_eps,
                };
                for (li, layer) in self.layers.iter().enumerate() {
                    if !matches!(layer.mixer, Mixer::Gdn(_)) {
                        continue;
                    }
                    let rep_slots = mtp_ws
                        .prime_slot_table
                        .slice(mtp_ws.gdn_replay_offs[li], b * GDN_VERIFY2_SLOT_DESC_BYTES)?;
                    let rep_in = mtp_ws.replay_gdn_qkvgb[li]
                        .as_ref()
                        .ok_or_else(|| {
                            EngineError::InvalidInput("missing K=1 GDN replay buffer".to_owned())
                        })?
                        .view();
                    self.pipes.gdn_reject_replay_batched(
                        &mut batch,
                        rep_in,
                        rep_slots,
                        rs_buf.view(),
                        gdn_replay_p,
                        self.gdn_state_dtype.storage_mode(),
                    )?;
                }
            }
            if n_acc > 0 {
                // `verify_h_out[0..B]` already holds `[h_0[0], h_0[1], ..., h_0[B-1]]`
                // contiguously! Zero extra copies needed for `prime_h_in` — pass
                // `verify_h_out[0..B]` directly!
                let prime_slots_v = mtp_ws
                    .prime_slot_table
                    .slice(mtp_ws.mtp_prime_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                mtp.encode_batched_step(
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    mtp_ws.verify_h_out.slice(0, b * hc_d_bytes)?,
                    mtp_ws.prime_ids_buf.view(),
                    b_u32,
                    prime_slots_v,
                    &ws.scratch,
                    None,
                    None,
                )?;
            }
            if async_prime {
                Some(batch.commit_async())
            } else {
                batch.commit_and_wait()?;
                None
            }
        };
        ws.pending_prime = new_pending;
        for &(slot_i, _) in &accepted_indices {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        Ok(outcomes)
    }
}
