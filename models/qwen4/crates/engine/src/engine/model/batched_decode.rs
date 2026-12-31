use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Encodes ONE iteration-level continuous-batching decode step for `B = caches.len()`
    /// independent active sequences into `batch` with ZERO extra barriers compared to `B = 1`.
    ///
    /// - Shared weight projections (`embedding_tile`, 81× `encode_hc_block`, 30× GDN `in_proj` /
    ///   `out_proj`, 10× QSA `in_proj` / `o_proj`, 40× `encode_moe_block`, `final_hc`, `lm_head`)
    ///   execute ONCE across `[B, ...]` so model weights are read once for all `B` sequences.
    /// - Stateful per-sequence kernels (Layer-1 PLE, 30× GDN recurrence, 10× QSA KV-append & SDPA)
    ///   are dispatched concurrently across `0..B` disjoint subslices inside each stage with a
    ///   single barrier per stage.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on mismatched batch sizes or propagates GPU errors.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn encode_batched_decode_step(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        caches: &mut [&mut ModelCache<B>],
        scratch: &Scratch<B>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        slots: &[BatchedSlotSampling<'_, B>],
    ) -> Result<()> {
        self.encode_batched_decode_step_inner(
            batch,
            token_ids,
            caches,
            scratch,
            out_tok_ids,
            out_probs,
            slots,
            None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn encode_batched_decode_step_inner(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        caches: &mut [&mut ModelCache<B>],
        scratch: &Scratch<B>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        slots: &[BatchedSlotSampling<'_, B>],
        slot_table: Option<(B::View<'_>, &[usize], &[usize])>,
    ) -> Result<()> {
        let b_usize = caches.len();
        if b_usize == 0 || slots.len() != b_usize {
            return Err(EngineError::InvalidInput(format!(
                "invalid batched decode count: caches={b_usize}, slots={}",
                slots.len()
            )));
        }
        let s = u32::try_from(b_usize).map_err(|_| {
            EngineError::InvalidInput(format!("batch size {b_usize} overflows u32"))
        })?;
        if s > scratch.max_s || s > scratch.logits_rows {
            return Err(EngineError::InvalidInput(format!(
                "batch size s={s} exceeds scratch capacity (max_s={}, logits_rows={})",
                scratch.max_s, scratch.logits_rows
            )));
        }

        let tc = &self.config.text_config;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let down_dim = lr
            .checked_add(hc)
            .ok_or_else(|| EngineError::InvalidConfig("hc lowrank + hc overflow".to_owned()))?;
        let hc_d = hc
            .checked_mul(d)
            .ok_or_else(|| EngineError::InvalidConfig("hc * hidden_size overflow".to_owned()))?;
        let a = &scratch.arena;

        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let block_out_v = a.view(scratch.block_out)?;
        let moe_accum_v = a.view(scratch.moe_accum_f32)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let k_v = a.view(scratch.k_buf)?;
        let v_v = a.view(scratch.v_buf)?;
        let g_v = a.view(scratch.g_buf)?;
        let beta_v = a.view(scratch.beta_buf)?;
        let gdn_y_v = a.view(scratch.gdn_y)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let logits_v = a.view(scratch.logits)?;

        // Precompute exact per-row byte strides for disjoint per-slot subslices.
        let d_bytes = (d as usize) * 2;
        let hc_d_bytes = (hc_d as usize) * 2;
        let gdn_qk_row_bytes =
            (tc.linear_num_key_heads as usize) * (tc.linear_key_head_dim as usize) * 2;
        let gdn_v_row_bytes =
            (tc.linear_num_value_heads as usize) * (tc.linear_value_head_dim as usize) * 2;
        let gdn_hv_f32_bytes = (tc.linear_num_value_heads as usize) * 4;
        let qsa_q_row_bytes = (tc.num_attention_heads as usize) * (tc.head_dim as usize) * 2;
        let idx_q_row_bytes = (tc.indexer_n_heads as usize) * (tc.indexer_head_dim as usize) * 2;
        let idx_scores_row_bytes = (scratch.max_idx_blocks as usize) * 4;
        let r = tc.indexer_compress_ratio.max(1);
        let idx_tok_cols = ((tc.indexer_budget / r) + 1) * r;
        let idx_tok_row_bytes = (idx_tok_cols as usize) * 4;
        let rotary_dim = tc.rotary_dim();
        let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
        let qsa_scale = (tc.head_dim as f32).sqrt().recip();
        let idx_scale = (tc.indexer_head_dim as f32).sqrt().recip();

        // 1. Batched Embedding Lookup + 4-Stream HC Tile -> h_stream[B, HC*D]
        let entered_with_prior_dispatches = batch.dispatch_count() > 0;
        self.pipes.embedding_tile(
            batch,
            token_ids,
            self.embed.w_q.view(),
            self.embed.scales.view(),
            self.embed.biases.view(),
            h_view,
            EmbedParams {
                s,
                d,
                hc,
                bits: self.embed.bits,
                g: self.embed.group_size,
            },
        )?;
        batch.barrier()?;

        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let mut has_pending = false;
        let mut pending_is_f32 = false;
        let mut pending_inj = inj_a_v;

        // 2. All 40 Decoder Layers inside ONE concurrent command list!
        for (li, layer) in self.layers.iter().enumerate() {
            // Optional Layer-1 PLE block
            if let Some(ref ple) = layer.ple {
                if has_pending {
                    let mix_p = HcMixParams {
                        s,
                        hc,
                        d,
                        lowrank: lr,
                        down_dim,
                        emit_inject: 0,
                    };
                    if pending_is_f32 {
                        self.pipes.hc_inject_add_f32(
                            batch,
                            h_view,
                            moe_accum_v,
                            pending_inj,
                            mix_p,
                        )?;
                    } else {
                        self.pipes
                            .hc_inject_add(batch, h_view, block_out_v, pending_inj, mix_p)?;
                    }
                    has_pending = false;
                    pending_is_f32 = false;
                }
                let ple_emb_v = a.view(scratch.ple_emb)?;
                let ple_key_v = a.view(scratch.ple_key)?;
                let ple_val_v = a.view(scratch.ple_val)?;
                let ple_gated_v = a.view(scratch.ple_gated)?;
                let ple_cin_v = a.view(scratch.ple_conv_in)?;
                let ple_hash_p = PleHashParams {
                    s: 1,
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
                // Batched or concurrent per-slot `ple_hash_lookup` (or zero-VRAM on-disk `pread`)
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
                        if let Some((st_v, _, ple_offs)) = slot_table {
                            let ple_slots_v =
                                st_v.subslice(ple_offs[li], b_usize * PLE_SLOT_DESC_BYTES)?;
                            self.pipes.ple_hash_lookup_batched(
                                batch,
                                ple_slots_v,
                                token_ids,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v,
                                PleHashParams { s, ..ple_hash_p },
                            )?;
                        } else {
                            for (b, cache) in caches.iter().enumerate() {
                                let LayerCache::DeltaNet {
                                    ple_ngram_tail: Some(ple_nt),
                                    ple_active,
                                    ..
                                } = &cache.layers[li]
                                else {
                                    return Err(EngineError::InvalidInput(
                                        "missing PLE cache state on PLE layer".to_owned(),
                                    ));
                                };
                                let cur_p = *ple_active;
                                let nxt_p = 1 - cur_p;
                                self.pipes.ple_hash_lookup(
                                    batch,
                                    ple_nt[cur_p].view(),
                                    token_ids.subslice(b * 4, 4)?,
                                    mults.view(),
                                    head_sizes.view(),
                                    head_row_offs.view(),
                                    table_w.view(),
                                    table_s.view(),
                                    table_b.view(),
                                    ple_emb_v.subslice(b * d_bytes, d_bytes)?,
                                    ple_nt[nxt_p].view(),
                                    ple_hash_p,
                                )?;
                            }
                        }
                    }
                    PleTableRef::Disk(disk) => {
                        let d_elems = d as usize;
                        disk.encode_lookup_segments(
                            &*self.ctx,
                            batch,
                            &self.pipes,
                            b_usize,
                            i64::from(self.eos_token_id),
                            ple_emb_v,
                            entered_with_prior_dispatches,
                            |dp, out, eos| {
                                for (b, cache) in caches.iter_mut().enumerate() {
                                    let LayerCache::DeltaNet {
                                        ple_ngram_tail: Some(ple_nt),
                                        ple_active,
                                        ..
                                    } = &mut cache.layers[li]
                                    else {
                                        return Err(EngineError::InvalidInput(
                                            "missing PLE cache state on PLE layer".to_owned(),
                                        ));
                                    };
                                    let cur_p = *ple_active;
                                    let [p0, p1] = ple_nt;
                                    let (nt_cur, nt_nxt) =
                                        if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                                    dp.lookup_one_slot_into(
                                        nt_cur,
                                        nt_nxt,
                                        token_ids.subslice(b * 4, 4)?,
                                        1,
                                        eos,
                                        &mut out[b * d_elems..(b + 1) * d_elems],
                                    )?;
                                }
                                Ok(())
                            },
                        )?;
                    }
                }
                batch.barrier()?;
                // Batched `ple.key_proj` & `ple.value_proj` (`s = B`)
                self.pipes
                    .qmv_or_qmm(batch, ple_emb_v, ple.key_proj.as_view(), ple_key_v, s)?;
                self.pipes
                    .qmv_or_qmm(batch, ple_emb_v, ple.value_proj.as_view(), ple_val_v, s)?;
                batch.barrier()?;
                // Batched `ple_gate_norm` (`s = B`, stateless across slots!)
                let ple_gate_p_batched = PleGateParams {
                    s,
                    hc,
                    d,
                    conv_k: tc.ple_conv_kernel_size,
                    dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                    eps: tc.rms_norm_eps,
                };
                self.pipes.ple_gate_norm(
                    batch,
                    ple_key_v,
                    ple_val_v,
                    h_view,
                    ple.norm_key.view(),
                    ple.norm_query.view(),
                    ple.norm_conv.view(),
                    ple_gated_v,
                    ple_cin_v,
                    ple_gate_p_batched,
                )?;
                batch.barrier()?;
                // Batched or concurrent per-slot `ple_short_conv_add`
                if let Some((st_v, _, ple_offs)) = slot_table {
                    let ple_slots_v = st_v.subslice(ple_offs[li], b_usize * PLE_SLOT_DESC_BYTES)?;
                    self.pipes.ple_short_conv_add_batched(
                        batch,
                        ple_cin_v,
                        ple_gated_v,
                        ple_slots_v,
                        ple.conv_w.view(),
                        h_view,
                        ple_gate_p_batched,
                    )?;
                    for cache in caches.iter_mut() {
                        if let LayerCache::DeltaNet { ple_active, .. } = &mut cache.layers[li] {
                            *ple_active = 1 - *ple_active;
                        }
                    }
                } else {
                    let ple_gate_p_single = PleGateParams {
                        s: 1,
                        ..ple_gate_p_batched
                    };
                    for (b, cache) in caches.iter_mut().enumerate() {
                        let LayerCache::DeltaNet {
                            ple_conv_state: Some(ple_cs),
                            ple_active,
                            ..
                        } = &mut cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing PLE conv cache state on PLE layer".to_owned(),
                            ));
                        };
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        self.pipes.ple_short_conv_add(
                            batch,
                            ple_cin_v.subslice(b * hc_d_bytes, hc_d_bytes)?,
                            ple_gated_v.subslice(b * hc_d_bytes, hc_d_bytes)?,
                            ple_cs[cur_p].view(),
                            ple.conv_w.view(),
                            ple_cs[nxt_p].view(),
                            h_view.subslice(b * hc_d_bytes, hc_d_bytes)?,
                            ple_gate_p_single,
                        )?;
                        *ple_active = nxt_p;
                    }
                }
                batch.barrier()?;
            }

            // Attention Hyper-Connection (`s = B`)
            let next_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                batch,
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

            // Sequence Mixer (GDN or QSA): shared `in_proj`/`out_proj` (`s = B`), concurrent
            // per-slot stateful kernels (`s = 1` × `B`)!
            match &layer.mixer {
                Mixer::Gdn(gdn) => {
                    let in_stride_bytes = (gdn.in_proj.out_dim() as usize) * 2;
                    let gdn_p_single = GdnParams {
                        s: 1,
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
                    // Batched `gdn.in_proj` (`s = B`)
                    gdn.encode_in_proj(&self.pipes, batch, mixed_v, in_proj_v, s)?;
                    batch.barrier()?;

                    // Stage 1 & 2(+3): mega-fused single-launch `gdn_fused_step_batched` on SM80+
                    // (eliminates `gdn_pre_gbeta_batched`, 30 barriers/step, and all intermediate
                    // `q/k/v/g/beta` HBM round-trips!), or two-stage pointer-table GDN on Metal.
                    let mut fused_norm = false;
                    if let Some((st_v, layer_offs, _)) = slot_table {
                        let gdn_slots_v =
                            st_v.subslice(layer_offs[li], b_usize * GDN_SLOT_DESC_BYTES)?;
                        let gdn_p_batched = GdnParams { s, ..gdn_p_single };
                        if self.pipes.has_gdn_fused_step_batched()
                            && gdn_p_batched.d == 128
                            && gdn_p_batched.conv_k == 4
                        {
                            self.pipes.gdn_fused_step_batched(
                                batch,
                                in_proj_v,
                                gdn_slots_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                gdn.norm_w.view(),
                                attn_gated_v,
                                gdn_p_batched,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                            fused_norm = true;
                        } else {
                            self.pipes.gdn_pre_gbeta_batched(
                                batch,
                                in_proj_v,
                                gdn_slots_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v,
                                k_v,
                                v_v,
                                g_v,
                                beta_v,
                                gdn_p_batched,
                            )?;
                            batch.barrier()?;
                            if gdn_p_batched.d == 128 {
                                self.pipes.gdn_step_norm_gated_batched_typed(
                                    batch,
                                    q_v,
                                    k_v,
                                    v_v,
                                    g_v,
                                    beta_v,
                                    gdn_slots_v,
                                    in_proj_v,
                                    gdn.norm_w.view(),
                                    attn_gated_v,
                                    gdn_p_batched,
                                    self.gdn_state_dtype.storage_mode(),
                                )?;
                                fused_norm = true;
                            } else {
                                self.pipes.gdn_step_batched(
                                    batch,
                                    q_v,
                                    k_v,
                                    v_v,
                                    g_v,
                                    beta_v,
                                    gdn_slots_v,
                                    gdn_y_v,
                                    gdn_p_batched,
                                )?;
                            }
                        }
                        batch.barrier()?;
                        for cache in caches.iter_mut() {
                            if let LayerCache::DeltaNet { conv_active, .. } = &mut cache.layers[li]
                            {
                                *conv_active = 1 - *conv_active;
                            }
                        }
                    } else {
                        // Stage 1: concurrent per-slot `gdn_pre_gbeta` (`s = 1` × `B`)
                        for (b, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_state,
                                conv_active,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN layer cache slot".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            self.pipes.gdn_pre_gbeta(
                                batch,
                                in_proj_v.subslice(b * in_stride_bytes, in_stride_bytes)?,
                                conv_state[cur_c].view(),
                                conv_state[nxt_c].view(),
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v.subslice(b * gdn_qk_row_bytes, gdn_qk_row_bytes)?,
                                k_v.subslice(b * gdn_qk_row_bytes, gdn_qk_row_bytes)?,
                                v_v.subslice(b * gdn_v_row_bytes, gdn_v_row_bytes)?,
                                g_v.subslice(b * gdn_hv_f32_bytes, gdn_hv_f32_bytes)?,
                                beta_v.subslice(b * gdn_hv_f32_bytes, gdn_hv_f32_bytes)?,
                                gdn_p_single,
                            )?;
                        }
                        batch.barrier()?;

                        // Stage 2: concurrent per-slot in-place `gdn_step_only` (`s = 1` × `B`)
                        for (b, cache) in caches.iter_mut().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_active,
                                recurrent_state,
                                ..
                            } = &mut cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN layer cache slot".to_owned(),
                                ));
                            };
                            *conv_active = 1 - *conv_active;
                            self.pipes.gdn_step_only_typed(
                                batch,
                                q_v.subslice(b * gdn_qk_row_bytes, gdn_qk_row_bytes)?,
                                k_v.subslice(b * gdn_qk_row_bytes, gdn_qk_row_bytes)?,
                                v_v.subslice(b * gdn_v_row_bytes, gdn_v_row_bytes)?,
                                g_v.subslice(b * gdn_hv_f32_bytes, gdn_hv_f32_bytes)?,
                                beta_v.subslice(b * gdn_hv_f32_bytes, gdn_hv_f32_bytes)?,
                                recurrent_state.view(),
                                gdn_y_v.subslice(b * gdn_v_row_bytes, gdn_v_row_bytes)?,
                                recurrent_state.view(),
                                gdn_p_single,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                        }
                        batch.barrier()?;
                    }

                    // Stage 3: batched stateless `gdn_norm_gated` (`s = B`) when not fused above.
                    if !fused_norm {
                        self.pipes.gdn_norm_gated(
                            batch,
                            gdn_y_v,
                            in_proj_v,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            GdnParams { s, ..gdn_p_single },
                        )?;
                        batch.barrier()?;
                    }

                    // Batched `gdn.out_proj` (`s = B`)
                    gdn.encode_out_proj(&self.pipes, batch, attn_gated_v, block_out_v, s)?;
                    batch.barrier()?;
                }
                Mixer::Qsa(qsa) => {
                    let in_stride_bytes = (qsa.in_proj.out_dim() as usize) * 2;
                    let q_idx_v = a.view(scratch.k_buf)?;
                    let scores_v = a.view(scratch.idx_scores)?;
                    let tok_idx_v = a.view(scratch.idx_tok_ids)?;

                    // Batched `qsa.in_proj` (`s = B`)
                    qsa.encode_in_proj(&self.pipes, batch, mixed_v, in_proj_v, s)?;
                    batch.barrier()?;

                    // Collect per-slot QSA params and determine which slots use sparse indexing.
                    let mut slot_qsa_params: Vec<(QsaParams, IndexerParams, bool)> =
                        Vec::with_capacity(b_usize);
                    let mut any_indexed = false;
                    for cache in caches.iter() {
                        let LayerCache::Qsa {
                            offset, max_ctx, ..
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "mismatched QSA layer cache slot".to_owned(),
                            ));
                        };
                        let new_offset = *offset + 1;
                        let n_blocks = new_offset / r;
                        let use_indexed =
                            new_offset > tc.indexer_budget && n_blocks <= scratch.max_idx_blocks;
                        any_indexed |= use_indexed;
                        let qsa_p = QsaParams {
                            s: 1,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: *offset,
                            max_ctx: *max_ctx,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: qsa_scale,
                        };
                        let idx_p = IndexerParams {
                            s: 1,
                            in_stride: qsa.in_proj.out_dim(),
                            idx_off: qsa.splits[2],
                            n_heads: tc.indexer_n_heads,
                            head_dim: tc.indexer_head_dim,
                            rotary_dim,
                            r,
                            prev_offset: *offset,
                            n_blocks,
                            block_topk: tc.indexer_budget / r,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: idx_scale,
                        };
                        slot_qsa_params.push((qsa_p, idx_p, use_indexed));
                    }

                    // Fast pointer-table dense QSA path (`!any_indexed`): 3 launches total with
                    // invariant uniforms (zero per-step CUDA Graph node mutations!).
                    if !any_indexed && let Some((st_v, layer_offs, _)) = slot_table {
                        let qsa_slots_v =
                            st_v.subslice(layer_offs[li], b_usize * QSA_SLOT_DESC_BYTES)?;
                        let qsa_p_batched = QsaParams {
                            s,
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
                        let idx_p_batched = IndexerParams {
                            s,
                            in_stride: qsa.in_proj.out_dim(),
                            idx_off: qsa.splits[2],
                            n_heads: tc.indexer_n_heads,
                            head_dim: tc.indexer_head_dim,
                            rotary_dim,
                            r,
                            prev_offset: 0,
                            n_blocks: 0,
                            block_topk: tc.indexer_budget / r,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: idx_scale,
                        };
                        self.pipes.qsa_indexer_update_batched(
                            batch,
                            in_proj_v,
                            qsa.idx_k_norm.view(),
                            qsa_slots_v,
                            idx_p_batched,
                        )?;
                        self.pipes.qsa_qk_rope_kv_batched(
                            batch,
                            in_proj_v,
                            qsa.q_norm.view(),
                            qsa.k_norm.view(),
                            q_v,
                            qsa_slots_v,
                            qsa_p_batched,
                        )?;
                        batch.barrier()?;
                        self.pipes.qsa_dense_sdpa_gated_batched(
                            batch,
                            q_v,
                            in_proj_v,
                            qsa_slots_v,
                            attn_gated_v,
                            qsa_p_batched,
                        )?;
                        batch.barrier()?;
                        for cache in caches.iter_mut() {
                            if let LayerCache::Qsa { offset, .. } = &mut cache.layers[li] {
                                *offset = offset.saturating_add(1);
                            }
                        }
                    } else {
                        // Stage 1: concurrent `qsa_indexer_update` + `qsa_qk_rope_kv` (+ `prep_q`
                        // for indexed slots) across all `0..B`!
                        for (b, (cache, &(qsa_p, idx_p, use_indexed))) in
                            caches.iter().zip(slot_qsa_params.iter()).enumerate()
                        {
                            let LayerCache::Qsa {
                                k_cache,
                                v_cache,
                                pending_k,
                                block_keys,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched QSA layer cache slot".to_owned(),
                                ));
                            };
                            let ip_b = in_proj_v.subslice(b * in_stride_bytes, in_stride_bytes)?;
                            self.pipes.qsa_indexer_update(
                                batch,
                                ip_b,
                                qsa.idx_k_norm.view(),
                                pending_k.view(),
                                block_keys.view(),
                                idx_p,
                            )?;
                            self.pipes.qsa_qk_rope_kv(
                                batch,
                                ip_b,
                                qsa.q_norm.view(),
                                qsa.k_norm.view(),
                                q_v.subslice(b * qsa_q_row_bytes, qsa_q_row_bytes)?,
                                k_cache.view(),
                                v_cache.view(),
                                qsa_p,
                            )?;
                            if use_indexed {
                                self.pipes.qsa_indexer_prep_q(
                                    batch,
                                    ip_b,
                                    qsa.idx_q_norm.view(),
                                    q_idx_v.subslice(b * idx_q_row_bytes, idx_q_row_bytes)?,
                                    idx_p,
                                )?;
                            }
                        }
                        batch.barrier()?;

                        // Optional Stage 2a/2b for long-context sparse-indexed slots
                        if any_indexed {
                            for (b, (cache, &(_, idx_p, use_indexed))) in
                                caches.iter().zip(slot_qsa_params.iter()).enumerate()
                            {
                                if !use_indexed {
                                    continue;
                                }
                                let LayerCache::Qsa { block_keys, .. } = &cache.layers[li] else {
                                    continue;
                                };
                                self.pipes.qsa_indexer_score(
                                    batch,
                                    q_idx_v.subslice(b * idx_q_row_bytes, idx_q_row_bytes)?,
                                    block_keys.view(),
                                    scores_v
                                        .subslice(b * idx_scores_row_bytes, idx_scores_row_bytes)?,
                                    idx_p,
                                )?;
                            }
                            batch.barrier()?;
                            for (b, &(_, idx_p, use_indexed)) in slot_qsa_params.iter().enumerate()
                            {
                                if !use_indexed {
                                    continue;
                                }
                                self.pipes.qsa_indexer_topk(
                                    batch,
                                    scores_v
                                        .subslice(b * idx_scores_row_bytes, idx_scores_row_bytes)?,
                                    tok_idx_v.subslice(b * idx_tok_row_bytes, idx_tok_row_bytes)?,
                                    idx_p,
                                )?;
                            }
                            batch.barrier()?;
                        }

                        // Stage 3: concurrent per-slot SDPA (`dense` or `indexed`) + advance offset
                        for (b, (cache, &(qsa_p, idx_p, use_indexed))) in
                            caches.iter_mut().zip(slot_qsa_params.iter()).enumerate()
                        {
                            let LayerCache::Qsa {
                                k_cache,
                                v_cache,
                                offset,
                                ..
                            } = &mut cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched QSA layer cache slot".to_owned(),
                                ));
                            };
                            let ip_b = in_proj_v.subslice(b * in_stride_bytes, in_stride_bytes)?;
                            let q_b = q_v.subslice(b * qsa_q_row_bytes, qsa_q_row_bytes)?;
                            let ag_b =
                                attn_gated_v.subslice(b * qsa_q_row_bytes, qsa_q_row_bytes)?;
                            if use_indexed {
                                self.pipes.qsa_indexed_sdpa_only(
                                    batch,
                                    q_b,
                                    k_cache.view(),
                                    v_cache.view(),
                                    ip_b,
                                    tok_idx_v.subslice(b * idx_tok_row_bytes, idx_tok_row_bytes)?,
                                    ag_b,
                                    qsa_p,
                                    idx_p,
                                )?;
                            } else {
                                self.pipes.qsa_dense_sdpa_gated_only(
                                    batch,
                                    q_b,
                                    k_cache.view(),
                                    v_cache.view(),
                                    ip_b,
                                    ag_b,
                                    qsa_p,
                                )?;
                            }
                            *offset = offset.saturating_add(1);
                        }
                        batch.barrier()?;
                    }

                    // Batched `qsa.o_proj` (`s = B`)
                    qsa.encode_o_proj(&self.pipes, batch, attn_gated_v, block_out_v, s)?;
                    batch.barrier()?;
                }
            }

            // MLP Hyper-Connection (`s = B`)
            let mlp_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                batch,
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
                mlp_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = mlp_inj;
            has_pending = true;

            // End-to-End Fused 256-Expert MoE + Shared Expert (`s = B`, grouped MoE when `B >= 8`)
            pending_is_f32 = encode_moe_block(batch, &self.pipes, tc, &layer.mlp, scratch, s)?;
        }

        for cache in caches.iter_mut() {
            cache.processed_tokens = cache.processed_tokens.saturating_add(1);
        }

        // 3. Batched Final Hyper-Connection + `lm_head` (`s = B`)
        let final_h = encode_hc_block(
            batch,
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
            HcNormParams {
                s,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;
        let _ = final_h;

        self.lm_head
            .encode_matmul(&self.pipes, batch, mixed_v, logits_v, s)?;
        batch.barrier()?;

        self.encode_batched_logits_sampling(batch, scratch, logits_v, out_tok_ids, out_probs, slots)
    }
}
