use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Executes Phase 3 of `K = 3` Batched MTP:
    /// 4-way zero-copy O(1) pointer-swap commit, sparse GDN reject replay, and fixed-shape
    /// Prime1/2/3.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn commit_batched_k3(
        &self,
        mtp: &MtpHead<B>,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
        eos_ids: &[u32],
        max_accept: &[usize],
        b: usize,
        async_prime: bool,
        use_stochastic: bool,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        let Some(mtp_ws) = ws.mtp_k3.as_mut() else {
            return Err(EngineError::InvalidInput(
                "missing K=3 BatchedMtpK3Workspace".to_owned(),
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

        // 3. 4-Way O(1) Pointer-Swap Commit + Sparse Reject Replay + Fixed-Shape Prime1/2/3
        let mut outcomes = Vec::with_capacity(b);
        let mut prime1_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut prime2_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut prime3_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut last_h_src_rows: Vec<u32> = Vec::with_capacity(b);
        let mut gdn_replay_steps: Vec<u32> = vec![0_u32; b];

        for slot_i in 0..b {
            let pred0 = mtp_ws.verify_out_buf.read_scalar::<u32>(slot_i)?;
            let pred1 = mtp_ws.verify_out_buf.read_scalar::<u32>(b + slot_i)?;
            let pred2 = mtp_ws.verify_out_buf.read_scalar::<u32>(2 * b + slot_i)?;
            let pred3 = mtp_ws.verify_out_buf.read_scalar::<u32>(3 * b + slot_i)?;
            let draft1 = mtp_ws.verify_ids_buf.read_scalar::<u32>(b + slot_i)?;
            let draft2 = mtp_ws.verify_ids_buf.read_scalar::<u32>(2 * b + slot_i)?;
            let draft3 = mtp_ws.verify_ids_buf.read_scalar::<u32>(3 * b + slot_i)?;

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
            let acc3_gpu = if use_stochastic {
                mtp_ws
                    .verify_accepted_buf
                    .read_scalar::<u32>(2 * b + slot_i)?
                    != 0
            } else {
                draft3 == pred2
            };
            let acc1 = acc1_gpu && max_accept[slot_i] >= 2 && !eos_ids.contains(&pred0);
            let acc2 = acc1 && acc2_gpu && max_accept[slot_i] >= 3 && !eos_ids.contains(&pred1);
            let acc3 = acc2 && acc3_gpu && max_accept[slot_i] >= 4 && !eos_ids.contains(&pred2);

            let accept_level: u32 = if acc3 {
                3
            } else if acc2 {
                2
            } else if acc1 {
                1
            } else {
                0
            };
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
                        match accept_level {
                            3 => std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec3_gdn_conv[li][slot_i],
                            ),
                            2 => std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec2_gdn_conv[li][slot_i],
                            ),
                            1 => std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec1_gdn_conv[li][slot_i],
                            ),
                            _ => {}
                        }
                        *conv_active = nxt_c;
                        // Unconditional 1-write swap: `acc3` commits `S_{t+4}` directly;
                        // `acc2`/`acc1`/`acc0` place untouched `S_t` in `spec_gdn_rec` for Prime
                        // replay of 3/2/1 steps into `recurrent_state`!
                        std::mem::swap(recurrent_state, &mut mtp_ws.spec_gdn_rec[li][slot_i]);
                        if layer.ple.is_some()
                            && let (Some(ple_nt), Some(ple_cs)) =
                                (ple_ngram_tail.as_mut(), ple_conv_state.as_mut())
                        {
                            let nxt_p = 1 - *ple_active;
                            match accept_level {
                                3 => {
                                    std::mem::swap(
                                        &mut ple_nt[nxt_p],
                                        &mut mtp_ws.spec3_ple_tail[li][slot_i],
                                    );
                                    std::mem::swap(
                                        &mut ple_cs[nxt_p],
                                        &mut mtp_ws.spec3_ple_conv[li][slot_i],
                                    );
                                }
                                2 => {
                                    std::mem::swap(
                                        &mut ple_nt[nxt_p],
                                        &mut mtp_ws.spec2_ple_tail[li][slot_i],
                                    );
                                    std::mem::swap(
                                        &mut ple_cs[nxt_p],
                                        &mut mtp_ws.spec2_ple_conv[li][slot_i],
                                    );
                                }
                                1 => {
                                    std::mem::swap(
                                        &mut ple_nt[nxt_p],
                                        &mut mtp_ws.spec1_ple_tail[li][slot_i],
                                    );
                                    std::mem::swap(
                                        &mut ple_cs[nxt_p],
                                        &mut mtp_ws.spec1_ple_conv[li][slot_i],
                                    );
                                }
                                _ => {}
                            }
                            *ple_active = nxt_p;
                        }
                    }
                    LayerCache::Qsa { offset, .. }
                    | LayerCache::QsaFrozenQ8 { offset, .. }
                    | LayerCache::QsaPaged { offset, .. }
                    | LayerCache::QsaPagedQ4 { offset, .. } => {
                        *offset += accept_level + 1;
                    }
                }
            }
            caches[slot_i].processed_tokens += accept_level + 1;
            match accept_level {
                3 => {
                    gdn_replay_steps[slot_i] = 0;
                    prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                    prime2_slots.push((slot_i, i32::try_from(draft2).unwrap_or(0)));
                    prime3_slots.push((slot_i, i32::try_from(draft3).unwrap_or(0)));
                    last_h_src_rows.push(u32::try_from(3 * b + slot_i).unwrap_or(0));
                    outcomes.push(BatchedMtpSlotOutcome {
                        emitted: [draft1, draft2, draft3, pred3],
                        count: 4,
                        drafted: 3,
                        accepted_drafts: 3,
                    });
                }
                2 => {
                    gdn_replay_steps[slot_i] = 3;
                    prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                    prime2_slots.push((slot_i, i32::try_from(draft2).unwrap_or(0)));
                    last_h_src_rows.push(u32::try_from(2 * b + slot_i).unwrap_or(0));
                    outcomes.push(BatchedMtpSlotOutcome {
                        emitted: [draft1, draft2, pred2, 0],
                        count: 3,
                        drafted: 3,
                        accepted_drafts: 2,
                    });
                }
                1 => {
                    gdn_replay_steps[slot_i] = 2;
                    prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                    last_h_src_rows.push(u32::try_from(b + slot_i).unwrap_or(0));
                    outcomes.push(BatchedMtpSlotOutcome {
                        emitted: [draft1, pred1, 0, 0],
                        count: 2,
                        drafted: 3,
                        accepted_drafts: 1,
                    });
                }
                _ => {
                    gdn_replay_steps[slot_i] = 1;
                    last_h_src_rows.push(u32::try_from(slot_i).unwrap_or(0));
                    outcomes.push(BatchedMtpSlotOutcome {
                        emitted: [pred0, 0, 0, 0],
                        count: 1,
                        drafted: 3,
                        accepted_drafts: 0,
                    });
                }
            }
        }

        let has_p1 = !prime1_slots.is_empty();
        let has_p2 = !prime2_slots.is_empty();
        let has_p3 = !prime3_slots.is_empty();
        if has_p1 {
            let mut prime_ids = vec![0_i32; 3 * b];
            let mut is_p1 = vec![false; b];
            let mut is_p2 = vec![false; b];
            let mut is_p3 = vec![false; b];
            for &(slot_i, id) in &prime1_slots {
                prime_ids[slot_i] = id;
                is_p1[slot_i] = true;
            }
            for &(slot_i, id) in &prime2_slots {
                prime_ids[b + slot_i] = id;
                is_p2[slot_i] = true;
            }
            for &(slot_i, id) in &prime3_slots {
                prime_ids[2 * b + slot_i] = id;
                is_p3[slot_i] = true;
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
                let offs = [
                    (
                        mtp_ws.mtp_prime1_qsa_off + slot_i * QSA_SLOT_DESC_BYTES,
                        is_p1[slot_i],
                        0_u32,
                    ),
                    (
                        mtp_ws.mtp_prime2_qsa_off + slot_i * QSA_SLOT_DESC_BYTES,
                        is_p2[slot_i],
                        1_u32,
                    ),
                    (
                        mtp_ws.mtp_prime3_qsa_off + slot_i * QSA_SLOT_DESC_BYTES,
                        is_p3[slot_i],
                        2_u32,
                    ),
                ];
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
                            "missing mtp_layer QSA cache on K=3 prime".to_owned(),
                        ));
                    };
                    let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                        k_cache.view().gpu_address(),
                        v_cache.view().gpu_address(),
                        pending_k.view().gpu_address(),
                        block_keys.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses on K=3 prime".to_owned(),
                        ));
                    };
                    for (off, active, delta) in offs {
                        if active {
                            let pos = *offset + delta;
                            write_u64(bytes, off, kc);
                            write_u64(bytes, off + 8, vc);
                            write_u64(bytes, off + 16, pk);
                            write_u64(bytes, off + 24, bk);
                            write_u32(bytes, off + 32, pos);
                            write_u32(bytes, off + 36, *max_ctx);
                            write_u32(bytes, off + 40, (pos + 1) / r_idx);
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
                } else {
                    for (off, _, _) in offs {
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
        mtp_ws.replay_steps_buf.write_slice(&gdn_replay_steps)?;
        {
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
                            "mismatched GDN cache on K=3 replay".to_owned(),
                        ));
                    };
                    let (Some(src_rec), Some(dst_rec)) = (
                        mtp_ws.spec_gdn_rec[li][slot_i].view().gpu_address(),
                        recurrent_state.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for K=3 GDN replay".to_owned(),
                        ));
                    };
                    let off = mtp_ws.gdn_replay_offs[li] + slot_i * GDN_VERIFY2_SLOT_DESC_BYTES;
                    write_u64(bytes, off, src_rec);
                    write_u64(bytes, off + 8, dst_rec);
                }
            }
            for (slot_i, cache) in caches.iter().enumerate() {
                let Some(lh_addr) = cache.last_h.as_ref().and_then(|b| b.view().gpu_address())
                else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU address for batched MTP K=3 last_h scatter".to_owned(),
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
            Self::register_indirect_mtp_qsa_k3(&mut batch, caches, mtp_ws)?;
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
                        EngineError::InvalidInput("missing K=3 GDN replay buffer".to_owned())
                    })?
                    .view();
                self.pipes.gdn_reject_replay_batched(
                    &mut batch,
                    rep_in,
                    rep_slots,
                    mtp_ws.replay_steps_buf.view(),
                    gdn_replay_p,
                    self.gdn_state_dtype.storage_mode(),
                )?;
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
                    if has_p3 {
                        batch.barrier()?;
                        let p3_slots = mtp_ws
                            .prime_slot_table
                            .slice(mtp_ws.mtp_prime3_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                        mtp.encode_batched_step(
                            &mut batch,
                            &self.pipes,
                            tc,
                            &self.embed,
                            mtp_ws
                                .verify_h_out
                                .slice(2 * b * hc_d_bytes, b * hc_d_bytes)?,
                            mtp_ws.prime_ids_buf.slice(2 * b * 4, b * 4)?,
                            b_u32,
                            p3_slots,
                            &ws.scratch,
                            None,
                            None,
                        )?;
                    }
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
        for &(slot_i, _) in &prime3_slots {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        Ok(outcomes)
    }
}
