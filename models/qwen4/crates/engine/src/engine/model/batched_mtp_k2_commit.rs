use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Executes Phase 3 of `K = 2` Batched MTP / Batched DFlash2:
    /// 3-way zero-copy O(1) pointer-swap commit, sparse GDN reject replay, and fixed-shape
    /// Prime1/2.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn commit_batched_k2(
        &self,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
        eos_ids: &[u32],
        max_accept: &[usize],
        b: usize,
        async_prime: bool,
        df_model: Option<&DFlash2Model<B>>,
        df_sessions: Option<&mut [&mut DFlash2Session<B>]>,
        use_stochastic: bool,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        let Some(mtp_ws) = ws.mtp_k2.as_mut() else {
            return Err(EngineError::InvalidInput(
                "missing K=2 BatchedMtpK2Workspace".to_owned(),
            ));
        };
        let tc = &self.config.text_config;
        let b_u32 = b as u32;
        let d = tc.hidden_size;
        let hc_d = tc.hc_count * d;
        let hc_d_bytes = (hc_d as usize) * 2;
        let r_idx = tc.indexer_compress_ratio.max(1);
        let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };

        // 3. 3-Way Zero-Copy O(1) Pointer-Swap Commit + Fixed-Shape Prime1/Prime2
        let mut outcomes = Vec::with_capacity(b);
        let mut prime1_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut prime2_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut last_h_src_rows: Vec<u32> = Vec::with_capacity(b);
        let mut gdn_replay_steps: Vec<u32> = vec![0_u32; b];

        for slot_i in 0..b {
            let pred0 = mtp_ws.verify_out_buf.read_scalar::<u32>(slot_i)?;
            let pred1 = mtp_ws.verify_out_buf.read_scalar::<u32>(b + slot_i)?;
            let pred2 = mtp_ws.verify_out_buf.read_scalar::<u32>(2 * b + slot_i)?;
            let draft1 = mtp_ws.verify_ids_buf.read_scalar::<u32>(b + slot_i)?;
            let draft2 = mtp_ws.verify_ids_buf.read_scalar::<u32>(2 * b + slot_i)?;

            let acc1_gpu = if use_stochastic {
                mtp_ws.verify_accepted_buf.read_scalar::<u32>(slot_i)? != 0
            } else {
                draft1 == pred0
            };
            let acc2_gpu = if use_stochastic {
                mtp_ws.verify_accepted_buf.read_scalar::<u32>(b + slot_i)? != 0
            } else {
                draft2 == pred1
            };
            let acc1 = acc1_gpu && max_accept[slot_i] >= 2 && !eos_ids.contains(&pred0);
            let acc2 = acc1 && acc2_gpu && max_accept[slot_i] >= 3 && !eos_ids.contains(&pred1);

            if acc2 {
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
                                &mut mtp_ws.spec2_gdn_conv[li][slot_i],
                            );
                            *conv_active = nxt_c;
                            if mtp_ws.use_gdn_1write {
                                std::mem::swap(
                                    recurrent_state,
                                    &mut mtp_ws.spec1_gdn_rec[li][slot_i],
                                );
                            } else {
                                std::mem::swap(
                                    recurrent_state,
                                    &mut mtp_ws.spec2_gdn_rec[li][slot_i],
                                );
                            }
                            if layer.ple.is_some()
                                && let (Some(ple_nt), Some(ple_cs)) =
                                    (ple_ngram_tail.as_mut(), ple_conv_state.as_mut())
                            {
                                let nxt_p = 1 - *ple_active;
                                std::mem::swap(
                                    &mut ple_nt[nxt_p],
                                    &mut mtp_ws.spec2_ple_tail[li][slot_i],
                                );
                                std::mem::swap(
                                    &mut ple_cs[nxt_p],
                                    &mut mtp_ws.spec2_ple_conv[li][slot_i],
                                );
                                *ple_active = nxt_p;
                            }
                        }
                        LayerCache::Qsa { offset, .. }
                        | LayerCache::QsaFrozenQ8 { offset, .. }
                        | LayerCache::QsaPaged { offset, .. }
                        | LayerCache::QsaPagedQ4 { offset, .. } => {
                            *offset += 3;
                        }
                    }
                }
                caches[slot_i].processed_tokens += 3;
                prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                prime2_slots.push((slot_i, i32::try_from(draft2).unwrap_or(0)));
                last_h_src_rows.push(u32::try_from(2 * b + slot_i).unwrap_or(0));
                outcomes.push(BatchedMtpSlotOutcome {
                    emitted: [draft1, draft2, pred2, 0],
                    count: 3,
                    drafted: 2,
                    accepted_drafts: 2,
                });
            } else if acc1 {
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
                                &mut mtp_ws.spec1_gdn_conv[li][slot_i],
                            );
                            *conv_active = nxt_c;
                            // Under 1-write, `spec1_gdn_rec` receives untouched S_t and Prime
                            // replays 2 steps into `recurrent_state` (`S_{t+2}`).
                            std::mem::swap(recurrent_state, &mut mtp_ws.spec1_gdn_rec[li][slot_i]);
                            if layer.ple.is_some()
                                && let (Some(ple_nt), Some(ple_cs)) =
                                    (ple_ngram_tail.as_mut(), ple_conv_state.as_mut())
                            {
                                let nxt_p = 1 - *ple_active;
                                std::mem::swap(
                                    &mut ple_nt[nxt_p],
                                    &mut mtp_ws.spec1_ple_tail[li][slot_i],
                                );
                                std::mem::swap(
                                    &mut ple_cs[nxt_p],
                                    &mut mtp_ws.spec1_ple_conv[li][slot_i],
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
                if mtp_ws.use_gdn_1write {
                    gdn_replay_steps[slot_i] = 2;
                }
                caches[slot_i].processed_tokens += 2;
                prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                last_h_src_rows.push(u32::try_from(b + slot_i).unwrap_or(0));
                outcomes.push(BatchedMtpSlotOutcome {
                    emitted: [draft1, pred1, 0, 0],
                    count: 2,
                    drafted: 2,
                    accepted_drafts: 1,
                });
            } else {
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
                                    &mut mtp_ws.spec1_gdn_rec[li][slot_i],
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
                    drafted: 2,
                    accepted_drafts: 0,
                });
            }
        }

        // Batched DFlash2 finish path: run ONLY sparse GDN reject replay (if any slot rejected
        // under 1-write) and feed each slot's committed rows of `dflash2_cap_buf` into its
        // isolated `DFlash2Session`!
        if let (Some(df), Some(df_list)) = (df_model, df_sessions) {
            let needs_replay = mtp_ws.use_gdn_1write && gdn_replay_steps.iter().any(|&s| s > 0);
            if needs_replay {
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
                                "mismatched GDN cache on batched DFlash2 replay".to_owned(),
                            ));
                        };
                        let (Some(src_rec), Some(dst_rec)) = (
                            mtp_ws.spec1_gdn_rec[li][slot_i].view().gpu_address(),
                            recurrent_state.view().gpu_address(),
                        ) else {
                            return Err(EngineError::InvalidInput(
                                "missing GPU addresses for batched DFlash2 GDN replay".to_owned(),
                            ));
                        };
                        let off = mtp_ws.gdn_replay_offs[li] + slot_i * GDN_VERIFY2_SLOT_DESC_BYTES;
                        write_u64(bytes, off, src_rec);
                        write_u64(bytes, off + 8, dst_rec);
                    }
                }
                let mut batch = self.ctx.begin_concurrent_batch(false)?;
                Self::register_indirect_caches_k2(&mut batch, caches, mtp_ws)?;
                if let Some(ref rs_buf) = mtp_ws.replay_steps_buf {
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
                                EngineError::InvalidInput(
                                    "missing K=2 GDN replay buffer".to_owned(),
                                )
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
                batch.commit_and_wait()?;
            }
            if let Some((_, ref cap_buf)) = ws.dflash2_cap_buf {
                let concat_dim = df.config().concat_dim() as usize;
                let mut cap_all = vec![0_u16; 3 * b * concat_dim];
                cap_buf.read_into(&mut cap_all)?;
                let mut slot_rows = Vec::with_capacity(3 * concat_dim);
                for (slot_i, (df_sess, outcome)) in
                    df_list.iter_mut().zip(outcomes.iter()).enumerate()
                {
                    let committed = usize::from(outcome.accepted_drafts) + 1;
                    slot_rows.clear();
                    for seg in 0..committed {
                        let off = (seg * b + slot_i) * concat_dim;
                        slot_rows.extend_from_slice(&cap_all[off..off + concat_dim]);
                    }
                    df_sess.push_captured_bf16(&slot_rows)?;
                }
            }
            return Ok(outcomes);
        }

        let Some(mtp) = self.mtp.as_ref() else {
            return Err(EngineError::InvalidInput(
                "batched MTP K=2 requested on model without MTP head".to_owned(),
            ));
        };
        let has_p1 = !prime1_slots.is_empty();
        let has_p2 = !prime2_slots.is_empty();
        if has_p1 {
            let mut prime_ids = vec![0_i32; 2 * b];
            let mut is_p1 = vec![false; b];
            let mut is_p2 = vec![false; b];
            for &(slot_i, id) in &prime1_slots {
                prime_ids[slot_i] = id;
                is_p1[slot_i] = true;
            }
            for &(slot_i, id) in &prime2_slots {
                prime_ids[b + slot_i] = id;
                is_p2[slot_i] = true;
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
                let off1 = mtp_ws.mtp_prime1_qsa_off + slot_i * QSA_SLOT_DESC_BYTES;
                let off2 = mtp_ws.mtp_prime2_qsa_off + slot_i * QSA_SLOT_DESC_BYTES;
                if is_p1[slot_i] {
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
                    write_u64(bytes, off1, kc);
                    write_u64(bytes, off1 + 8, vc);
                    write_u64(bytes, off1 + 16, pk);
                    write_u64(bytes, off1 + 24, bk);
                    write_u32(bytes, off1 + 32, *offset);
                    write_u32(bytes, off1 + 36, *max_ctx);
                    write_u32(bytes, off1 + 40, (*offset + 1) / r_idx);
                    write_u32(bytes, off1 + 44, 0);
                    if is_p2[slot_i] {
                        let off_next = *offset + 1;
                        write_u64(bytes, off2, kc);
                        write_u64(bytes, off2 + 8, vc);
                        write_u64(bytes, off2 + 16, pk);
                        write_u64(bytes, off2 + 24, bk);
                        write_u32(bytes, off2 + 32, off_next);
                        write_u32(bytes, off2 + 36, *max_ctx);
                        write_u32(bytes, off2 + 40, (off_next + 1) / r_idx);
                        write_u32(bytes, off2 + 44, 0);
                    } else {
                        write_u64(bytes, off2, dk_a);
                        write_u64(bytes, off2 + 8, dv_a);
                        write_u64(bytes, off2 + 16, dpk_a);
                        write_u64(bytes, off2 + 24, dbk_a);
                        write_u32(bytes, off2 + 32, 0);
                        write_u32(bytes, off2 + 36, *dmax);
                        write_u32(bytes, off2 + 40, 0);
                        write_u32(bytes, off2 + 44, 0);
                    }
                } else {
                    for off in [off1, off2] {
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
                            "mismatched GDN cache on K=2 replay".to_owned(),
                        ));
                    };
                    let (Some(src_rec), Some(dst_rec)) = (
                        mtp_ws.spec1_gdn_rec[li][slot_i].view().gpu_address(),
                        recurrent_state.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for K=2 GDN replay".to_owned(),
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
                        "missing GPU address for batched MTP K=2 last_h scatter".to_owned(),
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
            Self::register_indirect_mtp_qsa_k2(&mut batch, caches, mtp_ws)?;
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
                            EngineError::InvalidInput("missing K=2 GDN replay buffer".to_owned())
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
            if has_p1 {
                let p1_slots = mtp_ws
                    .prime_slot_table
                    .slice(mtp_ws.mtp_prime1_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                mtp.encode_batched_step(
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    mtp_ws.verify_h_out.slice(0, b * hc_d_bytes)?,
                    mtp_ws.prime_ids_buf.slice(0, b * 4)?,
                    b_u32,
                    p1_slots,
                    &ws.scratch,
                    None,
                    None,
                )?;
                if has_p2 {
                    batch.barrier()?;
                    let p2_slots = mtp_ws
                        .prime_slot_table
                        .slice(mtp_ws.mtp_prime2_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                    mtp.encode_batched_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        mtp_ws.verify_h_out.slice(b * hc_d_bytes, b * hc_d_bytes)?,
                        mtp_ws.prime_ids_buf.slice(b * 4, b * 4)?,
                        b_u32,
                        p2_slots,
                        &ws.scratch,
                        None,
                        None,
                    )?;
                }
            }
            if async_prime {
                Some(batch.commit_async())
            } else {
                batch.commit_and_wait()?;
                None
            }
        };
        ws.pending_prime = new_pending;
        for &(slot_i, _) in &prime1_slots {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }
        for &(slot_i, _) in &prime2_slots {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        Ok(outcomes)
    }
}
