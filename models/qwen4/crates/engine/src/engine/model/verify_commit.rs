use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// O(1) zero-copy commit after full speculative acceptance (`accepted == cur_k`): swaps the 30
    /// DeltaNet `recurrent_state` GPU buffer handles with `trace.gdn[li].rec_next` in nanoseconds!
    pub(crate) fn swap_commit_verify_state(cache: &mut ModelCache<B>, trace: &mut VerifyTrace<B>) {
        for (lcache, gtr_opt) in cache.layers.iter_mut().zip(trace.gdn.iter_mut()) {
            if let (
                LayerCache::DeltaNet {
                    recurrent_state, ..
                },
                Some(gtr),
            ) = (lcache, gtr_opt.as_mut())
            {
                std::mem::swap(recurrent_state, &mut gtr.rec_next);
            }
        }
    }

    /// O(1) CPU metadata rollback for QSA KV offsets and `processed_tokens` right after partial
    /// speculative acceptance (`committed_len = accepted + 1 <= K`).
    pub(crate) fn apply_partial_qsa_rollback(
        cache: &mut ModelCache<B>,
        prev_qsa_offsets: &[u32],
        prev_processed: u32,
        committed_len: u32,
    ) {
        for (li, lcache) in cache.layers.iter_mut().enumerate() {
            if let (Some(offset), Some(&prev_off)) =
                (lcache.qsa_offset_mut(), prev_qsa_offsets.get(li))
            {
                *offset = prev_off.saturating_add(committed_len);
            }
        }
        cache.processed_tokens = prev_processed.saturating_add(committed_len);
    }

    /// Encodes all 30 DeltaNet + 1 PLE partial-accept rollbacks directly into `batch` (0.00 ms
    /// deferred rollback running CONCURRENTLY with the next cycle's MTP draft, `clade:RFC-69`!).
    /// Uses `trace.y_scratch` so it is 100% disjoint from `Scratch` and `cache.mtp_layer`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_rollback_partial_verify(
        &self,
        batch: &mut B::Batch,
        cache: &mut ModelCache<B>,
        trace: &VerifyTrace<B>,
        verify_ids: B::View<'_>,
        committed_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let conv_dim =
            (2 * tc.linear_num_key_heads + tc.linear_num_value_heads) * tc.linear_key_head_dim;
        let conv_keep = tc.linear_conv_kernel_dim - 1;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let ple_keep = (tc.ple_conv_kernel_size - 1) * u32::try_from(tc.ngram_size).unwrap_or(3);
        let tail_len = u32::try_from(tc.ngram_size.saturating_sub(1)).unwrap_or(2);
        let y_scratch = trace.y_scratch.view();

        for (li, (layer, lcache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            if let (
                Mixer::Gdn(gdn),
                LayerCache::DeltaNet {
                    conv_state,
                    conv_active,
                    recurrent_state,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active,
                },
            ) = (&layer.mixer, lcache)
            {
                let Some(gtr) = trace.gdn.get(li).and_then(Option::as_ref) else {
                    continue;
                };
                // `recurrent_state` still holds the untouched pre-verify matrix (verify wrote
                // `gtr.rec_next`!). Replay `committed_len` steps in-place!
                let rb_gdn_p = GdnParams {
                    s: committed_len,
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
                self.pipes.gdn_step_only_typed(
                    batch,
                    gtr.q.view(),
                    gtr.k.view(),
                    gtr.v.view(),
                    gtr.g.view(),
                    gtr.beta.view(),
                    recurrent_state.view(),
                    y_scratch,
                    recurrent_state.view(),
                    rb_gdn_p,
                    self.gdn_state_dtype.storage_mode(),
                )?;

                let cur_c = *conv_active;
                let prev_c = 1 - cur_c;
                self.pipes.gdn_conv_rollback(
                    batch,
                    conv_state[prev_c].view(),
                    gtr.in_proj.view(),
                    conv_state[cur_c].view(),
                    conv_dim,
                    gdn.in_proj.out_dim(),
                    conv_keep,
                    committed_len,
                )?;

                if let (Some(ple_cs), Some(ple_nt)) = (ple_conv_state, ple_ngram_tail) {
                    let cur_p = *ple_active;
                    let prev_p = 1 - cur_p;
                    self.pipes.ple_rollback(
                        batch,
                        ple_cs[prev_p].view(),
                        trace.ple_conv_in.view(),
                        ple_cs[cur_p].view(),
                        ple_nt[prev_p].view(),
                        verify_ids,
                        ple_nt[cur_p].view(),
                        hc_d,
                        ple_keep,
                        tail_len,
                        committed_len,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Returns `true` when equal-width `W <= 8` speculative tree verification can run on `cache`.
    #[must_use]
    pub(crate) fn can_use_spec_tree(&self, cache: &ModelCache<B>, max_d: usize) -> bool {
        let tc = &self.config.text_config;
        max_d > 1
            && self.pipes.has_spec_tree_w8()
            && !cache.is_paged()
            && self.gdn_state_dtype != GdnStateDtype::Fp16
            && tc.linear_key_head_dim == 128
            && cache
                .processed_tokens
                .saturating_add(max_d as u32)
                .saturating_add(1)
                <= tc.indexer_budget
    }

    /// Dispatches a deferred chain partial rollback or equal-width tree commit into `batch`.
    pub(crate) fn encode_pending_dflash_commit(
        &self,
        batch: &mut B::Batch,
        cache: &mut ModelCache<B>,
        trace: &VerifyTrace<B>,
        verify_ids: B::View<'_>,
        pending: PendingDFlashCommit,
    ) -> Result<()> {
        match pending {
            PendingDFlashCommit::Chain(rb_len) => {
                self.encode_rollback_partial_verify(batch, cache, trace, verify_ids, rb_len)
            }
            PendingDFlashCommit::Tree {
                meta,
                prev_qsa_offsets,
                needs_kv_compact,
            } => self.encode_commit_tree_verify(
                batch,
                cache,
                trace,
                verify_ids,
                meta,
                &prev_qsa_offsets,
                needs_kv_compact,
            ),
        }
    }

    /// Commits an equal-width `W <= 8` tree verification accept along `tree.accepted_rows`
    /// (`clade:DES-476` P3): replays GDN recurrent & conv states, PLE conv & n-gram tail,
    /// compacts QSA KV in-place when a side branch was accepted, and updates QSA indexer keys!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_commit_tree_verify(
        &self,
        batch: &mut B::Batch,
        cache: &mut ModelCache<B>,
        trace: &VerifyTrace<B>,
        verify_ids: B::View<'_>,
        tree: SpecTreeMetaW8,
        prev_qsa_offsets: &[u32],
        needs_kv_compact: bool,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let conv_dim =
            (2 * tc.linear_num_key_heads + tc.linear_num_value_heads) * tc.linear_key_head_dim;
        let conv_keep = tc.linear_conv_kernel_dim - 1;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let ple_keep = (tc.ple_conv_kernel_size - 1) * u32::try_from(tc.ngram_size).unwrap_or(3);
        let tail_len = u32::try_from(tc.ngram_size.saturating_sub(1)).unwrap_or(2);
        let rotary_dim = tc.rotary_dim();
        let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
        let r = tc.indexer_compress_ratio.max(1);

        for (li, (layer, lcache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            match (&layer.mixer, lcache) {
                (
                    Mixer::Gdn(gdn),
                    LayerCache::DeltaNet {
                        conv_state,
                        conv_active,
                        recurrent_state,
                        ple_conv_state,
                        ple_ngram_tail,
                        ple_active,
                    },
                ) => {
                    let Some(gtr) = trace.gdn.get(li).and_then(Option::as_ref) else {
                        continue;
                    };
                    let rb_gdn_p = GdnParams {
                        s: tree.accepted_len,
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
                    self.pipes.gdn_replay_rows_typed(
                        batch,
                        gtr.q.view(),
                        gtr.k.view(),
                        gtr.v.view(),
                        gtr.g.view(),
                        gtr.beta.view(),
                        recurrent_state.view(),
                        rb_gdn_p,
                        tree,
                        self.gdn_state_dtype.storage_mode(),
                    )?;

                    let cur_c = *conv_active;
                    let nxt_c = 1 - cur_c;
                    self.pipes.gdn_conv_rollback_rows(
                        batch,
                        conv_state[cur_c].view(),
                        gtr.in_proj.view(),
                        conv_state[nxt_c].view(),
                        conv_dim,
                        gdn.in_proj.out_dim(),
                        conv_keep,
                        tree,
                    )?;
                    *conv_active = nxt_c;

                    if let (Some(ple_cs), Some(ple_nt)) = (ple_conv_state, ple_ngram_tail) {
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        self.pipes.ple_rollback_rows(
                            batch,
                            ple_cs[cur_p].view(),
                            trace.ple_conv_in.view(),
                            ple_cs[nxt_p].view(),
                            ple_nt[cur_p].view(),
                            verify_ids,
                            ple_nt[nxt_p].view(),
                            hc_d,
                            ple_keep,
                            tail_len,
                            tree,
                        )?;
                        *ple_active = nxt_p;
                    }
                }
                (
                    Mixer::Qsa(qsa),
                    LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        max_ctx,
                        ..
                    },
                ) => {
                    let prev_off = prev_qsa_offsets.get(li).copied().unwrap_or(0);
                    if needs_kv_compact {
                        let qsa_p = QsaParams {
                            s: tree.width,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: prev_off,
                            max_ctx: *max_ctx,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: (tc.head_dim as f32).sqrt().recip(),
                        };
                        self.pipes.qsa_compact_tree_kv(
                            batch,
                            k_cache.view(),
                            v_cache.view(),
                            qsa_p,
                            tree,
                        )?;
                    }
                    if let Some(saved_idx_k) = trace.qsa_idx_k.get(li).and_then(Option::as_ref) {
                        let new_off = prev_off.saturating_add(tree.accepted_len);
                        let idx_p = IndexerParams {
                            s: tree.accepted_len,
                            in_stride: qsa.in_proj.out_dim(),
                            idx_off: qsa.splits[2],
                            n_heads: tc.indexer_n_heads,
                            head_dim: tc.indexer_head_dim,
                            rotary_dim,
                            r,
                            prev_offset: prev_off,
                            n_blocks: new_off / r,
                            block_topk: tc.indexer_budget / r,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: (tc.indexer_head_dim as f32).sqrt().recip(),
                        };
                        self.pipes.qsa_indexer_update_rows(
                            batch,
                            saved_idx_k.view(),
                            qsa.idx_k_norm.view(),
                            pending_k.view(),
                            block_keys.view(),
                            idx_p,
                            tree,
                        )?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}
