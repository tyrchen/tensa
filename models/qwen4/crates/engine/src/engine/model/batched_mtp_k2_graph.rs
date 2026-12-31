use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Encodes and executes Phase 2 of `K = 2` Batched MTP / Batched DFlash2:
    /// single fused GPU graph `Draft1(B) -> Draft2(B) -> 40-Layer Verify(3B) -> Sample/Argmax(3B)`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn encode_batched_k2_graph(
        &self,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
        b: usize,
        is_dflash2: bool,
        df_model: Option<&DFlash2Model<B>>,
        use_stochastic: bool,
    ) -> Result<()> {
        let Some(mtp_ws) = ws.mtp_k2.as_mut() else {
            return Err(EngineError::InvalidInput(
                "missing K=2 BatchedMtpK2Workspace".to_owned(),
            ));
        };
        let tc = &self.config.text_config;
        let b_u32 = b as u32;
        let s3_u32 = 3 * b_u32;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let hc_d = hc * d;
        let d_bytes = (d as usize) * 2;
        let hc_d_bytes = (hc_d as usize) * 2;

        let scratch = &mtp_ws.verify_scratch;
        let a = &scratch.arena;
        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let k_v = a.view(scratch.k_buf)?;
        let v_v = a.view(scratch.v_buf)?;
        let g_v = a.view(scratch.g_buf)?;
        let beta_v = a.view(scratch.beta_buf)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let block_out_v = a.view(scratch.block_out)?;
        let moe_accum_v = a.view(scratch.moe_accum_f32)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let logits_v = a.view(scratch.logits)?;
        let ple_emb_v = a.view(scratch.ple_emb)?;
        let ple_key_v = a.view(scratch.ple_key)?;
        let ple_val_v = a.view(scratch.ple_val)?;
        let ple_gated_v = a.view(scratch.ple_gated)?;
        let ple_cin_v = a.view(scratch.ple_conv_in)?;

        let lr = tc.hc_lowrank_dim;
        let norm_p = HcNormParams {
            s: s3_u32,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let rotary_dim = tc.rotary_dim();
        let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
        let qsa_scale = (tc.head_dim as f32).sqrt().recip();
        let gdn_qk_row_bytes =
            (tc.linear_num_key_heads as usize) * (tc.linear_key_head_dim as usize) * 2;
        let gdn_v_row_bytes =
            (tc.linear_num_value_heads as usize) * (tc.linear_value_head_dim as usize) * 2;
        let gdn_hv_f32_bytes = (tc.linear_num_value_heads as usize) * 4;
        let st_v = mtp_ws.slot_table.view();

        let mut batch = self.ctx.begin_concurrent_batch(false)?;
        Self::register_indirect_caches_k2(&mut batch, caches, mtp_ws)?;
        let draft1_v = mtp_ws.verify_ids_buf.slice(b * 4, b * 4)?;
        let draft2_v = mtp_ws.verify_ids_buf.slice(2 * b * 4, b * 4)?;
        let sparse_m_active = if is_dflash2 {
            DFLASH2_SPARSE_M as u32
        } else {
            MTP_SPARSE_DIST_M
        };
        let dist_seg_bytes = b * (sparse_m_active as usize) * 8;
        let sd_bytes = b * std::mem::size_of::<BatchedSampleSlotDesc>();
        if !is_dflash2 && let Some(mtp) = self.mtp.as_ref() {
            let gather_slots_v = mtp_ws.slot_table.slice(mtp_ws.last_h_gather_off, b * 16)?;
            self.pipes.mtp_gather_bf16_rows_batched(
                &mut batch,
                gather_slots_v,
                mtp_ws.draft_h_in.view(),
                b_u32,
                hc_d,
            )?;
            batch.barrier()?;
            // Draft 1: `(last_h, tok0) -> (draft_h1_out, draft1 into verify_ids[B..2B])`
            let mtp_d1_slots = mtp_ws
                .slot_table
                .slice(mtp_ws.mtp_draft1_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
            let tok0_v = mtp_ws.verify_ids_buf.slice(0, b * 4)?;
            let d1_stoch = if use_stochastic {
                Some((
                    mtp_ws.sample_slot_descs.slice(0, sd_bytes)?,
                    mtp_ws.draft_dist_buf.slice(0, dist_seg_bytes)?,
                    0x11_u32,
                ))
            } else {
                None
            };
            mtp.encode_batched_step_sampled(
                &mut batch,
                &self.pipes,
                tc,
                &self.embed,
                mtp_ws.draft_h_in.view(),
                tok0_v,
                b_u32,
                mtp_d1_slots,
                &ws.scratch,
                Some(draft1_v),
                Some(mtp_ws.draft_h1_out.view()),
                d1_stoch,
            )?;
            batch.barrier()?;
            // Draft 2: `(draft_h1_out, draft1) -> draft2 into verify_ids[2B..3B]`
            let mtp_d2_slots = mtp_ws
                .slot_table
                .slice(mtp_ws.mtp_draft2_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
            let d2_stoch = if use_stochastic {
                Some((
                    mtp_ws.sample_slot_descs.slice(0, sd_bytes)?,
                    mtp_ws
                        .draft_dist_buf
                        .slice(dist_seg_bytes, dist_seg_bytes)?,
                    0x22_u32,
                ))
            } else {
                None
            };
            mtp.encode_batched_step_sampled(
                &mut batch,
                &self.pipes,
                tc,
                &self.embed,
                mtp_ws.draft_h1_out.view(),
                draft1_v,
                b_u32,
                mtp_d2_slots,
                &ws.scratch,
                Some(draft2_v),
                None,
                d2_stoch,
            )?;
            batch.barrier()?;
        }
        let df_cap_view = match (df_model, ws.dflash2_cap_buf.as_ref()) {
            (Some(df), Some((_, buf))) => Some((df.target_layer_ids(), buf.view())),
            _ => None,
        };

        // 40-Layer Verify (`S = 3 * B`)
        self.pipes.embedding_tile(
            &mut batch,
            mtp_ws.verify_ids_buf.view(),
            self.embed.w_q.view(),
            self.embed.scales.view(),
            self.embed.biases.view(),
            h_view,
            EmbedParams {
                s: s3_u32,
                d,
                hc,
                bits: self.embed.bits,
                g: self.embed.group_size,
            },
        )?;
        batch.barrier()?;

        let mut pending_inj = inj_a_v;
        let mut has_pending = false;
        let mut pending_is_f32 = false;

        for (li, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                if has_pending {
                    let mix_p = HcMixParams {
                        s: s3_u32,
                        hc,
                        d,
                        lowrank: lr,
                        down_dim: lr + hc,
                        emit_inject: 0,
                    };
                    if pending_is_f32 {
                        self.pipes.hc_inject_add_f32(
                            &mut batch,
                            h_view,
                            moe_accum_v,
                            pending_inj,
                            mix_p,
                        )?;
                    } else {
                        self.pipes.hc_inject_add(
                            &mut batch,
                            h_view,
                            block_out_v,
                            pending_inj,
                            mix_p,
                        )?;
                    }
                    batch.barrier()?;
                    has_pending = false;
                    pending_is_f32 = false;
                }
                let ple_hash_p = PleHashParams {
                    s: b_u32,
                    ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                    heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                    num_heads: ple.num_heads,
                    head_dim: ple.head_dim,
                    bits: ple.bits,
                    group_size: ple.group_size,
                    _pad0: 0,
                    eos_token_id: i64::from(self.eos_token_id),
                    weight_scale: 1.0,
                    _pad1: 0,
                };
                let ple_offs = [
                    mtp_ws.ple_ver0_offs[li],
                    mtp_ws.ple_ver1_offs[li],
                    mtp_ws.ple_ver2_offs[li],
                ];
                match ple.table.active_ref() {
                    PleTableRef::Resident(ResidentPleBuffers {
                        mults,
                        head_sizes,
                        head_row_offs,
                        table_w,
                        table_s,
                        table_b,
                        ..
                    }) => {
                        for (seg, &poff) in ple_offs.iter().enumerate() {
                            let pv = st_v.subslice(poff, b * PLE_SLOT_DESC_BYTES)?;
                            self.pipes.ple_hash_lookup_batched(
                                &mut batch,
                                pv,
                                mtp_ws.verify_ids_buf.slice(seg * b * 4, b * 4)?,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v.subslice(seg * b * d_bytes, b * d_bytes)?,
                                ple_hash_p,
                            )?;
                            batch.barrier()?;
                        }
                    }
                    PleTableRef::Disk(disk) => {
                        let d_elems = d as usize;
                        disk.encode_lookup_segments(
                            &*self.ctx,
                            &mut batch,
                            &self.pipes,
                            3 * b,
                            i64::from(self.eos_token_id),
                            ple_emb_v,
                            true,
                            |dp, out, eos| {
                                for (slot_i, cache) in caches.iter_mut().enumerate() {
                                    let LayerCache::DeltaNet {
                                        ple_ngram_tail: Some(ple_nt),
                                        ple_active,
                                        ..
                                    } = &mut cache.layers[li]
                                    else {
                                        return Err(EngineError::InvalidInput(
                                            "missing PLE cache on batched MTP-K2 verify".to_owned(),
                                        ));
                                    };
                                    let cur_p = *ple_active;
                                    let [p0, p1] = ple_nt;
                                    let (nt_cur, nt_nxt) =
                                        if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                                    dp.lookup_one_slot_into(
                                        nt_cur,
                                        nt_nxt,
                                        mtp_ws.verify_ids_buf.slice(slot_i * 4, 4)?,
                                        1,
                                        eos,
                                        &mut out[slot_i * d_elems..(slot_i + 1) * d_elems],
                                    )?;
                                    dp.lookup_one_slot_into(
                                        nt_nxt,
                                        &mut mtp_ws.spec1_ple_tail[li][slot_i],
                                        mtp_ws.verify_ids_buf.slice((b + slot_i) * 4, 4)?,
                                        1,
                                        eos,
                                        &mut out
                                            [(b + slot_i) * d_elems..(b + slot_i + 1) * d_elems],
                                    )?;
                                    dp.lookup_one_slot_into(
                                        &mtp_ws.spec1_ple_tail[li][slot_i],
                                        &mut mtp_ws.spec2_ple_tail[li][slot_i],
                                        mtp_ws.verify_ids_buf.slice((2 * b + slot_i) * 4, 4)?,
                                        1,
                                        eos,
                                        &mut out[(2 * b + slot_i) * d_elems
                                            ..(2 * b + slot_i + 1) * d_elems],
                                    )?;
                                }
                                Ok(())
                            },
                        )?;
                        batch.barrier()?;
                    }
                }
                self.pipes.qmv_or_qmm(
                    &mut batch,
                    ple_emb_v,
                    ple.key_proj.as_view(),
                    ple_key_v,
                    s3_u32,
                )?;
                self.pipes.qmv_or_qmm(
                    &mut batch,
                    ple_emb_v,
                    ple.value_proj.as_view(),
                    ple_val_v,
                    s3_u32,
                )?;
                batch.barrier()?;
                let ple_gate_p3 = PleGateParams {
                    s: s3_u32,
                    hc,
                    d,
                    conv_k: tc.ple_conv_kernel_size,
                    dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                    eps: tc.rms_norm_eps,
                };
                self.pipes.ple_gate_norm(
                    &mut batch,
                    ple_key_v,
                    ple_val_v,
                    h_view,
                    ple.norm_key.view(),
                    ple.norm_query.view(),
                    ple.norm_conv.view(),
                    ple_gated_v,
                    ple_cin_v,
                    ple_gate_p3,
                )?;
                batch.barrier()?;
                let ple_gate_p1 = PleGateParams {
                    s: b_u32,
                    ..ple_gate_p3
                };
                for (seg, &poff) in ple_offs.iter().enumerate() {
                    let pv = st_v.subslice(poff, b * PLE_SLOT_DESC_BYTES)?;
                    self.pipes.ple_short_conv_add_batched(
                        &mut batch,
                        ple_cin_v.subslice(seg * b * hc_d_bytes, b * hc_d_bytes)?,
                        ple_gated_v.subslice(seg * b * hc_d_bytes, b * hc_d_bytes)?,
                        pv,
                        ple.conv_w.view(),
                        h_view.subslice(seg * b * hc_d_bytes, b * hc_d_bytes)?,
                        ple_gate_p1,
                    )?;
                    batch.barrier()?;
                }
            }

            let next_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                &mut batch,
                &self.pipes,
                &layer.attn_hc,
                h_view,
                h_alt_view,
                if has_pending {
                    Some(if pending_is_f32 {
                        PendingInject::F32(moe_accum_v, pending_inj)
                    } else {
                        PendingInject::Bf16(block_out_v, pending_inj)
                    })
                } else {
                    None
                },
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                next_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = next_inj;

            if li > 0
                && let Some((cap_ids, cap_dst)) = df_cap_view
                && let Some(cap_idx) = cap_ids.iter().position(|&id| id + 1 == li)
            {
                self.pipes.dflash_capture_slice_bf16(
                    &mut batch,
                    mixed_v,
                    cap_dst,
                    DFlashCaptureParams {
                        s: s3_u32,
                        d,
                        num_captures: cap_ids.len() as u32,
                        cap_idx: cap_idx as u32,
                    },
                )?;
            }

            match &layer.mixer {
                Mixer::Gdn(gdn) => {
                    let in_stride_bytes = (gdn.in_proj.out_dim() as usize) * 2;
                    gdn.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, s3_u32)?;
                    batch.barrier()?;
                    let gdn_p = GdnParams {
                        s: b_u32,
                        hk: tc.linear_num_key_heads,
                        hv: tc.linear_num_value_heads,
                        d: tc.linear_key_head_dim,
                        conv_k: tc.linear_conv_kernel_dim,
                        in_stride: gdn.in_proj.out_dim(),
                        z_off: gdn.splits[0],
                        b_off: gdn.splits[1],
                        a_off: gdn.splits[2],
                        use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                        eps: tc.rms_norm_eps,
                    };
                    if mtp_ws.use_gdn_1write {
                        let ver1w_v = st_v.subslice(
                            mtp_ws.gdn_ver1w_offs[li],
                            b * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES,
                        )?;
                        let replay_v = mtp_ws.replay_gdn_qkvgb[li]
                            .as_ref()
                            .ok_or_else(|| {
                                EngineError::InvalidInput(
                                    "missing K=2 GDN replay buffer".to_owned(),
                                )
                            })?
                            .view();
                        self.pipes.gdn_fused_verify_1write_batched(
                            &mut batch,
                            in_proj_v,
                            ver1w_v,
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            gdn.norm_w.view(),
                            attn_gated_v,
                            replay_v,
                            gdn_p,
                            3,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                        batch.barrier()?;
                    } else {
                        let pre_offs = [
                            mtp_ws.gdn_pre0_offs[li],
                            mtp_ws.gdn_pre1_offs[li],
                            mtp_ws.gdn_pre2_offs[li],
                        ];
                        for (seg, &goff) in pre_offs.iter().enumerate() {
                            let pv = st_v.subslice(goff, b * GDN_SLOT_DESC_BYTES)?;
                            self.pipes.gdn_pre_gbeta_batched(
                                &mut batch,
                                in_proj_v
                                    .subslice(seg * b * in_stride_bytes, b * in_stride_bytes)?,
                                pv,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v.subslice(seg * b * gdn_qk_row_bytes, b * gdn_qk_row_bytes)?,
                                k_v.subslice(seg * b * gdn_qk_row_bytes, b * gdn_qk_row_bytes)?,
                                v_v.subslice(seg * b * gdn_v_row_bytes, b * gdn_v_row_bytes)?,
                                g_v.subslice(seg * b * gdn_hv_f32_bytes, b * gdn_hv_f32_bytes)?,
                                beta_v
                                    .subslice(seg * b * gdn_hv_f32_bytes, b * gdn_hv_f32_bytes)?,
                                gdn_p,
                            )?;
                            batch.barrier()?;
                        }
                        let ver3_v = st_v
                            .subslice(mtp_ws.gdn_ver3_offs[li], b * GDN_VERIFY3_SLOT_DESC_BYTES)?;
                        self.pipes.gdn_step_norm_gated_verify3_batched(
                            &mut batch,
                            q_v,
                            k_v,
                            v_v,
                            g_v,
                            beta_v,
                            ver3_v,
                            in_proj_v,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            gdn_p,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                        batch.barrier()?;
                    }
                    gdn.encode_out_proj(
                        &self.pipes,
                        &mut batch,
                        attn_gated_v,
                        block_out_v,
                        s3_u32,
                    )?;
                    batch.barrier()?;
                }
                Mixer::Qsa(qsa) => {
                    qsa.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, s3_u32)?;
                    batch.barrier()?;
                    let qsa_slots_v =
                        st_v.subslice(mtp_ws.qsa_ver3_offs[li], 3 * b * QSA_SLOT_DESC_BYTES)?;
                    let qsa_p = QsaParams {
                        s: s3_u32,
                        hq: tc.num_attention_heads,
                        hk: tc.num_key_value_heads,
                        d: tc.head_dim,
                        in_stride: qsa.in_proj.out_dim(),
                        k_off: qsa.splits[0],
                        v_off: qsa.splits[1],
                        rotary_dim,
                        offset: 0,
                        max_ctx: 0,
                        eps: tc.rms_norm_eps,
                        log_theta_inv,
                        scale: qsa_scale,
                    };
                    self.pipes.qsa_qk_rope_kv_batched(
                        &mut batch,
                        in_proj_v,
                        qsa.q_norm.view(),
                        qsa.k_norm.view(),
                        q_v,
                        qsa_slots_v,
                        qsa_p,
                    )?;
                    batch.barrier()?;
                    self.pipes.qsa_dense_sdpa_gated_batched(
                        &mut batch,
                        q_v,
                        in_proj_v,
                        qsa_slots_v,
                        attn_gated_v,
                        qsa_p,
                    )?;
                    batch.barrier()?;
                    qsa.encode_o_proj(&self.pipes, &mut batch, attn_gated_v, block_out_v, s3_u32)?;
                    batch.barrier()?;
                }
            }

            let next_inj_mlp = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                &mut batch,
                &self.pipes,
                &layer.mlp_hc,
                h_view,
                h_alt_view,
                Some(PendingInject::Bf16(block_out_v, pending_inj)),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                next_inj_mlp,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = next_inj_mlp;
            has_pending = true;
            pending_is_f32 =
                encode_moe_block(&mut batch, &self.pipes, tc, &layer.mlp, scratch, s3_u32)?;
        }

        let final_h = encode_hc_block(
            &mut batch,
            &self.pipes,
            &self.final_hc,
            h_view,
            h_alt_view,
            Some(if pending_is_f32 {
                PendingInject::F32(moe_accum_v, pending_inj)
            } else {
                PendingInject::Bf16(block_out_v, pending_inj)
            }),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if final_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        if let Some((cap_ids, cap_dst)) = df_cap_view
            && let Some(cap_idx) = cap_ids.iter().position(|&id| id + 1 == self.layers.len())
        {
            self.pipes.dflash_capture_slice_bf16(
                &mut batch,
                mixed_v,
                cap_dst,
                DFlashCaptureParams {
                    s: s3_u32,
                    d,
                    num_captures: cap_ids.len() as u32,
                    cap_idx: cap_idx as u32,
                },
            )?;
        }
        if !is_dflash2 {
            self.pipes.copy_bf16_slice(
                &mut batch,
                h_view,
                mtp_ws.verify_h_out.view(),
                0,
                0,
                s3_u32 * hc_d,
            )?;
        }
        self.lm_head
            .encode_matmul(&self.pipes, &mut batch, mixed_v, logits_v, s3_u32)?;
        batch.barrier()?;
        if use_stochastic {
            let row_bytes = (self.active_vocab() as usize) * 2;
            let sd_v = mtp_ws.sample_slot_descs.slice(0, sd_bytes)?;
            let dist0_v = mtp_ws.draft_dist_buf.slice(0, dist_seg_bytes)?;
            let dist1_v = mtp_ws
                .draft_dist_buf
                .slice(dist_seg_bytes, dist_seg_bytes)?;
            // Concurrent: [verify+reject draft1 || verify+reject draft2 || bonus sample tok2]!
            self.pipes.mtp_verify_sample_batched(
                &mut batch,
                logits_v.subslice(0, b * row_bytes)?,
                sd_v,
                self.vocab_c2o(),
                draft1_v,
                dist0_v,
                mtp_ws.verify_out_buf.slice(0, b * 4)?,
                mtp_ws.verify_accepted_buf.slice(0, b * 4)?,
                BatchedMtpSampleParams {
                    b: b_u32,
                    v: self.active_vocab(),
                    use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                    sparse_m: sparse_m_active,
                    stage_salt: 0x33,
                    mode: 1,
                },
            )?;
            self.pipes.mtp_verify_sample_batched(
                &mut batch,
                logits_v.subslice(b * row_bytes, b * row_bytes)?,
                sd_v,
                self.vocab_c2o(),
                draft2_v,
                dist1_v,
                mtp_ws.verify_out_buf.slice(b * 4, b * 4)?,
                mtp_ws.verify_accepted_buf.slice(b * 4, b * 4)?,
                BatchedMtpSampleParams {
                    b: b_u32,
                    v: self.active_vocab(),
                    use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                    sparse_m: sparse_m_active,
                    stage_salt: 0x44,
                    mode: 1,
                },
            )?;
            self.pipes.mtp_verify_sample_batched(
                &mut batch,
                logits_v.subslice(2 * b * row_bytes, b * row_bytes)?,
                sd_v,
                self.vocab_c2o(),
                draft2_v,
                dist1_v,
                mtp_ws.verify_out_buf.slice(2 * b * 4, b * 4)?,
                mtp_ws.verify_accepted_buf.slice(2 * b * 4, b * 4)?,
                BatchedMtpSampleParams {
                    b: b_u32,
                    v: self.active_vocab(),
                    use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                    sparse_m: sparse_m_active,
                    stage_salt: 0x55,
                    mode: 2,
                },
            )?;
        } else {
            self.pipes.argmax_bf16_mapped(
                &mut batch,
                logits_v,
                mtp_ws.verify_out_buf.view(),
                self.vocab_c2o(),
                s3_u32,
                self.active_vocab(),
            )?;
        }
        batch.barrier()?;
        batch.commit_and_wait()?;
        Ok(())
    }
}
