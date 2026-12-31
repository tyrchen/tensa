use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Allocates reusable GPU verify-trace rollback buffers for speculative depth `max_m = K + 1`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_verify_trace(&self, max_m: u32) -> Result<VerifyTrace<B>> {
        VerifyTrace::new_with_gdn_dtype(
            &*self.ctx,
            &self.config.text_config,
            max_m,
            self.gdn_state_dtype,
        )
    }

    /// Encodes a complete 40-layer forward pass + final HC mixer + `lm_head` + `gpu_argmax_bf16`
    /// into ONE single `B::Batch` (`MTLComputeCommandEncoder`) with ZERO heap allocations!
    ///
    /// # Errors
    ///
    /// Propagates encoder or buffer view errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward_and_argmax(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        out_tok_ids: B::View<'_>,
        last_only: bool,
    ) -> Result<()> {
        self.encode_forward_core(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            None,
            None,
            out_tok_ids,
            None,
            SamplingConfig::default(),
            0,
            None,
            None,
            last_only,
        )
    }

    /// Full-featured 40-layer forward + sampling pass supporting:
    /// - Optional [`VerifyTrace`] (for zero-copy MTP verify & `~0.35 ms` partial rollback)
    /// - Optional `save_h_out` (captures post-layer-39 4-stream hidden state `[S, 8192]` for MTP)
    /// - Greedy argmax OR GPU Top-P/Top-K/Min-P/Temperature sampling + penalties + `llguidance`
    ///   grammar bitmask!
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or cache-overflow errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward_core(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
    ) -> Result<()> {
        self.encode_forward_impl(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            trace,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            true,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_impl(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
    ) -> Result<()> {
        self.encode_forward_with_verify(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            trace,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            compute_logits,
            dflash_capture,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_with_verify(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
        dflash_leviathan: Option<DFlashLeviathanViews<'_, B>>,
    ) -> Result<()> {
        if cache.gdn_state_dtype != self.gdn_state_dtype {
            return Err(EngineError::InvalidInput(format!(
                "ModelCache gdn_state_dtype ({:?}) does not match Qwen4Model gdn_state_dtype \
                 ({:?})",
                cache.gdn_state_dtype, self.gdn_state_dtype
            )));
        }
        self.encode_forward_with_verify_tree(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            trace,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            compute_logits,
            dflash_capture,
            dflash_leviathan,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn encode_forward_with_verify_tree(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
        dflash_leviathan: Option<DFlashLeviathanViews<'_, B>>,
        dflash_tree_sample: Option<DFlashTreeSampleViews<'_, B>>,
        spec_tree: Option<SpecTreeMetaW8>,
    ) -> Result<()> {
        self.encode_forward_with_verify_tree_mm(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            trace,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            compute_logits,
            dflash_capture,
            dflash_leviathan,
            dflash_tree_sample,
            spec_tree,
            None,
        )
    }

    /// Multimodal chunk prefill forward pass (`clade:DES-508`): injects visual embeddings into
    /// `h_stream` and drives QSA attention & sparse indexer with exact 3D Interleaved MRoPE.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_multimodal_chunk(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
        mm: MultimodalChunkInput<'_, B>,
    ) -> Result<()> {
        self.encode_forward_with_verify_tree_mm(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            None,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            compute_logits,
            dflash_capture,
            None,
            None,
            None,
            Some(mm),
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn encode_forward_with_verify_tree_mm(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
        dflash_leviathan: Option<DFlashLeviathanViews<'_, B>>,
        dflash_tree_sample: Option<DFlashTreeSampleViews<'_, B>>,
        spec_tree: Option<SpecTreeMetaW8>,
        mm: Option<MultimodalChunkInput<'_, B>>,
    ) -> Result<()> {
        if s == 0 || s > scratch.max_s {
            return Err(EngineError::InvalidInput(format!(
                "sequence length s={s} exceeds scratch.max_s={}",
                scratch.max_s
            )));
        }
        let tc = &self.config.text_config;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let down_dim = lr
            .checked_add(hc)
            .ok_or_else(|| EngineError::InvalidConfig("hc lowrank + hc overflow".to_owned()))?;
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

        struct PendingBatchGuard<P: PendingWork>(Option<P>);
        impl<P: PendingWork> PendingBatchGuard<P> {
            fn wait(mut self) -> Result<()> {
                if let Some(p) = self.0.take() {
                    p.wait()?;
                }
                Ok(())
            }
        }
        impl<P: PendingWork> Drop for PendingBatchGuard<P> {
            fn drop(&mut self) {
                if let Some(p) = self.0.take() {
                    let _ = p.wait();
                }
            }
        }

        // 1. Quantized Embedding Lookup + 4-Stream HC Tile -> h_stream[S, HC*D]
        let entered_with_prior_dispatches = batch.dispatch_count() > 0;
        // Overlap Layer-0 GPU execution with CPU Layer-1 Disk PLE `pread` lookup on standalone
        // solo/short passes (`!entered_with_prior_dispatches && s <= 4`): commit Layer 0
        // asynchronously right before `disk.encode_lookup_solo` so GPU runs Layer 0 concurrently
        // while CPU hashes/reads Layer-1 PLE and encodes Layers 1..39. Skip for:
        // - prior GPU dispatches (e.g. MTP draft+verify) to avoid extra sync round-trips,
        // - prefill chunks (`s > 4`) where Layer-0 GPU time >> CPU encode time (waiting on
        //   `pending_l0` before returning `batch` would introduce a GPU idle bubble),
        // - paged MoE / paged KV sessions where mid-pass flushes would contend for the 2 Metal 4
        //   command slots while `pending_l0` holds one slot.
        let overlap_disk_ple_l1 = !entered_with_prior_dispatches
            && s <= 4
            && spec_tree.is_none()
            && !self.has_expert_cache()
            && !cache.is_paged()
            && self.layers.first().is_some_and(|l| l.ple.is_none())
            && self
                .layers
                .get(1)
                .and_then(|l| l.ple.as_ref())
                .is_some_and(|p| matches!(p.table.active_ref(), PleTableRef::Disk(_)));
        let mut pending_l0: PendingBatchGuard<<B::Batch as CommandList>::Pending> =
            PendingBatchGuard(None);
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
        if let Some(mm_in) = mm
            && let Some((vis_embeds, vis_slots, num_vis)) = mm_in.vis_scatter
            && num_vis > 0
        {
            self.pipes.vision_scatter_hc_tile(
                batch,
                vis_embeds,
                vis_slots,
                h_view,
                VisionScatterParams { num_vis, d, hc, s },
            )?;
            batch.barrier()?;
        }

        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let mut has_pending = false;
        let mut pending_is_f32 = false;
        let mut pending_inj = inj_a_v;

        // 2. All 40 Decoder Layers inside ONE concurrent command list (splitting only when a
        //    `PagedQ4Nvme` layer has spilled cold pages to NVMe)!
        let rope_delta = cache.rope_delta;
        let straddle_anchor = (cache.pending_pos_0_block, cache.pending_pos_0);
        let mm_qsa = mm.map(|m| m.qsa);
        if (mm_qsa.is_some() || rope_delta != 0) && cache.is_paged() {
            return Err(EngineError::InvalidInput(
                "multimodal MRoPE / rope_delta requires contiguous LayerCache::Qsa; paged KV \
                 caches are not supported for vision sessions"
                    .to_owned(),
            ));
        }
        let host_tok_idx_buf = &mut cache.host_tok_idx_buf;
        let q4_accum_buf = &mut cache.q4_accum_buf;
        for (li, (layer, lcache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            // Optional Layer-1 PLE block
            if let Some(ref ple) = layer.ple {
                // Concurrent: `[hc_inject_add || ple_hash_lookup]`!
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
                let LayerCache::DeltaNet {
                    ple_conv_state: Some(ple_cs),
                    ple_ngram_tail: Some(ple_nt),
                    ple_active,
                    ..
                } = lcache
                else {
                    return Err(EngineError::InvalidInput(
                        "missing PLE cache state on PLE layer".to_owned(),
                    ));
                };
                let cur_p = *ple_active;
                let nxt_p = 1 - cur_p;
                let ple_emb_v = a.view(scratch.ple_emb)?;
                let ple_key_v = a.view(scratch.ple_key)?;
                let ple_val_v = a.view(scratch.ple_val)?;
                let ple_gated_v = a.view(scratch.ple_gated)?;
                let ple_cin_v = trace
                    .map(|tr| tr.ple_conv_in.view())
                    .unwrap_or(a.view(scratch.ple_conv_in)?);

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
                        let ple_hash_p = PleHashParams {
                            s,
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
                        if let Some(tree) = spec_tree {
                            self.pipes.ple_hash_lookup_tree_w8(
                                batch,
                                ple_nt[cur_p].view(),
                                token_ids,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v,
                                ple_hash_p,
                                tree,
                            )?;
                        } else {
                            self.pipes.ple_hash_lookup(
                                batch,
                                ple_nt[cur_p].view(),
                                token_ids,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v,
                                ple_nt[nxt_p].view(),
                                ple_hash_p,
                            )?;
                        }
                    }
                    PleTableRef::Disk(disk) => {
                        let [p0, p1] = ple_nt;
                        let (nt_cur, nt_nxt) = if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                        if let Some(tree) = spec_tree {
                            disk.encode_lookup_solo_tree_w8(
                                &*self.ctx,
                                batch,
                                &self.pipes,
                                nt_cur,
                                token_ids,
                                i64::from(self.eos_token_id),
                                ple_emb_v,
                                tree,
                                entered_with_prior_dispatches,
                            )?;
                        } else {
                            let flush_here = if overlap_disk_ple_l1 && li == 1 {
                                pending_l0.0 = Some(
                                    std::mem::replace(batch, self.begin_decode_batch()?)
                                        .commit_async(),
                                );
                                false
                            } else {
                                entered_with_prior_dispatches
                            };
                            disk.encode_lookup_solo(
                                &*self.ctx,
                                batch,
                                &self.pipes,
                                nt_cur,
                                nt_nxt,
                                token_ids,
                                s,
                                i64::from(self.eos_token_id),
                                ple_emb_v,
                                flush_here,
                            )?;
                        }
                    }
                }
                batch.barrier()?;
                // Concurrent: `[ple.key_proj || ple.value_proj]`!
                self.pipes
                    .qmv_or_qmm(batch, ple_emb_v, ple.key_proj.as_view(), ple_key_v, s)?;
                self.pipes
                    .qmv_or_qmm(batch, ple_emb_v, ple.value_proj.as_view(), ple_val_v, s)?;
                batch.barrier()?;
                let ple_gate_p = PleGateParams {
                    s,
                    hc,
                    d,
                    conv_k: tc.ple_conv_kernel_size,
                    dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                    eps: tc.rms_norm_eps,
                };
                if let Some(tree) = spec_tree {
                    self.pipes.ple_gate_and_conv_tree_w8(
                        batch,
                        ple_key_v,
                        ple_val_v,
                        h_view,
                        ple.norm_key.view(),
                        ple.norm_query.view(),
                        ple.norm_conv.view(),
                        ple.conv_w.view(),
                        ple_cs[cur_p].view(),
                        ple_gated_v,
                        ple_cin_v,
                        ple_gate_p,
                        tree,
                    )?;
                } else {
                    self.pipes.ple_gate_and_conv(
                        batch,
                        ple_key_v,
                        ple_val_v,
                        h_view,
                        ple.norm_key.view(),
                        ple.norm_query.view(),
                        ple.norm_conv.view(),
                        ple.conv_w.view(),
                        ple_cs[cur_p].view(),
                        ple_cs[nxt_p].view(),
                        ple_gated_v,
                        ple_cin_v,
                        ple_gate_p,
                    )?;
                    *ple_active = nxt_p;
                }
                batch.barrier()?;
            }

            // Attention Hyper-Connection (fusing previous MLP's deferred inject into norm!)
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

            // Optional DFlash2 target feature capture: layer `li`'s `attn_hc` mixed output is
            // the post-layer hidden feature for target layer `li - 1` (`clade:RES-236`).
            if li > 0
                && let Some((cap_ids, cap_dst)) = dflash_capture
                && let Some(cap_idx) = cap_ids.iter().position(|&id| id + 1 == li)
            {
                self.pipes.dflash_capture_slice_bf16(
                    batch,
                    mixed_v,
                    cap_dst,
                    DFlashCaptureParams {
                        s,
                        d,
                        num_captures: cap_ids.len() as u32,
                        cap_idx: cap_idx as u32,
                    },
                )?;
            }

            // Sequence Mixer (Gated DeltaNet or QSA) -> block_out[S, D]
            match (&layer.mixer, lcache) {
                (
                    Mixer::Gdn(gdn),
                    LayerCache::DeltaNet {
                        conv_state,
                        conv_active,
                        recurrent_state,
                        ..
                    },
                ) => {
                    let gtr = trace.and_then(|tr| tr.gdn.get(li).and_then(Option::as_ref));
                    let ip_dst = gtr.map_or(in_proj_v, |t| t.in_proj.view());
                    let q_dst = gtr.map_or(q_v, |t| t.q.view());
                    let k_dst = gtr.map_or(k_v, |t| t.k.view());
                    let v_dst = gtr.map_or(v_v, |t| t.v.view());
                    let g_dst = gtr.map_or(g_v, |t| t.g.view());
                    let b_dst = gtr.map_or(beta_v, |t| t.beta.view());

                    gdn.encode_in_proj(&self.pipes, batch, mixed_v, ip_dst, s)?;
                    batch.barrier()?;
                    let cur_c = *conv_active;
                    let nxt_c = 1 - cur_c;
                    // Single-copy `recurrent_state`: in-place during non-verify, staged into
                    // `gtr.rec_next` during speculative verify (`clade:RFC-69`)!
                    let rec_out = gtr.map_or_else(|| recurrent_state.view(), |t| t.rec_next.view());
                    let gdn_p = GdnParams {
                        s,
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
                    if let Some(tree) = spec_tree {
                        self.pipes.gdn_pre_gbeta_tree_w8(
                            batch,
                            ip_dst,
                            conv_state[cur_c].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            gdn_p,
                            tree,
                        )?;
                        batch.barrier()?;
                        self.pipes.gdn_step_tree_w8(
                            batch,
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            recurrent_state.view(),
                            gdn_y_v,
                            gdn_p,
                            tree,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                        batch.barrier()?;
                        self.pipes.gdn_norm_gated(
                            batch,
                            gdn_y_v,
                            ip_dst,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            gdn_p,
                        )?;
                    } else if self.gdn_state_dtype.is_compact() {
                        self.pipes.gdn_pre_gbeta(
                            batch,
                            ip_dst,
                            conv_state[cur_c].view(),
                            conv_state[nxt_c].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            gdn_p,
                        )?;
                        batch.barrier()?;
                        self.pipes.gdn_step_and_norm_gated_typed(
                            batch,
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            recurrent_state.view(),
                            gdn_y_v,
                            rec_out,
                            ip_dst,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            gdn_p,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                        *conv_active = nxt_c;
                    } else {
                        self.pipes.gdn_core(
                            batch,
                            ip_dst,
                            conv_state[cur_c].view(),
                            conv_state[nxt_c].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            gdn.norm_w.view(),
                            recurrent_state.view(),
                            rec_out,
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            gdn_y_v,
                            attn_gated_v,
                            gdn_p,
                        )?;
                        *conv_active = nxt_c;
                    }
                    batch.barrier()?;
                    gdn.encode_out_proj(&self.pipes, batch, attn_gated_v, block_out_v, s)?;
                    batch.barrier()?;
                }
                (Mixer::Qsa(qsa), qcache) => {
                    if let (Some(tree), Some(saved_idx_k)) = (
                        spec_tree,
                        trace.and_then(|tr| tr.qsa_idx_k.get(li).and_then(Option::as_ref)),
                    ) {
                        encode_qsa_block_tree_w8(
                            batch,
                            &self.pipes,
                            tc,
                            qsa,
                            qcache,
                            scratch,
                            saved_idx_k.view(),
                            s,
                            tree,
                        )?;
                    } else if matches!(
                        qcache,
                        LayerCache::QsaPagedQ4 {
                            cold_store: Some(_),
                            ..
                        }
                    ) {
                        encode_qsa_block_nvme(
                            &*self.ctx,
                            batch,
                            &self.pipes,
                            tc,
                            qsa,
                            qcache,
                            scratch,
                            host_tok_idx_buf,
                            q4_accum_buf,
                            s,
                        )?;
                    } else {
                        encode_qsa_block_with_mrope(
                            batch,
                            &self.pipes,
                            tc,
                            qsa,
                            qcache,
                            scratch,
                            s,
                            rope_delta,
                            straddle_anchor,
                            mm_qsa,
                        )?;
                    }
                }
                _ => {
                    return Err(EngineError::InvalidInput(
                        "mismatched layer mixer and cache slot".to_owned(),
                    ));
                }
            }

            // MLP Hyper-Connection (fusing attention's deferred inject into norm!)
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

            // End-to-End Fused 256-Expert MoE + Shared Expert -> block_out[S, D] / moe_accum_f32
            pending_is_f32 = if let (MoeRoutedWeights::Paged { layer_idx }, Some(ec)) =
                (&layer.mlp.routed, &self.expert_cache)
            {
                encode_moe_block_paged(
                    &*self.ctx,
                    batch,
                    &self.pipes,
                    tc,
                    &layer.mlp,
                    scratch,
                    s,
                    *layer_idx,
                    ec,
                )?;
                false
            } else {
                encode_moe_block(batch, &self.pipes, tc, &layer.mlp, scratch, s)?
            };
        }
        cache.processed_tokens = cache.processed_tokens.saturating_add(s);

        self.encode_forward_head_and_sample(
            batch,
            s,
            scratch,
            h_view,
            h_alt_view,
            pending_inj,
            pending_is_f32,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            compute_logits,
            dflash_capture,
            dflash_leviathan,
            dflash_tree_sample,
        )?;
        pending_l0.wait()?;
        Ok(())
    }
}
