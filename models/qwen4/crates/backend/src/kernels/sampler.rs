//! Argmax, fused LM-head argmax, MTP token helpers, penalties, and Top-P sampling launchers.

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, QuantView, Result,
};
use tensa_ops::InferArgmaxParams;

use super::{ARGMAX_MULTIBLOCK_BLOCKS, FUSED_ATOMIC_MAX_S, LM_HEAD_ARGMAX_TILES, Qwen4Kernels};
use crate::params::{BatchedMtpSampleParams, SampleParams, TreeDeltaPenaltyParams};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes vectorized single-pass GPU argmax over BF16 `logits[S, V] -> out_ids[S]` (`u32`),
    /// optionally remapping compact vocabulary indices to original token IDs via `vocab_map`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn argmax_bf16(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        out_ids: B::View<'_>,
        s: u32,
        vocab: u32,
    ) -> Result<()> {
        self.argmax_bf16_mapped(batch, logits, out_ids, None, s, vocab)
    }

    /// Returns `true` when fused `lm_head + Stage-1 Tile-Argmax` is available for affine `w`
    /// (`S == 1`, `bits in {4, 6, 8}`, `vocab >= 4096`; `S >= 2` keeps hardware NAX / specialized
    /// small-M `qmm`).
    #[must_use]
    pub const fn can_fuse_lm_head_argmax(&self, s: u32, bits: u32, vocab: u32) -> bool {
        s == 1
            && self.lm_head_argmax_qmv.is_some()
            && self.argmax_bf16_stage2.is_some()
            && self.argmax_partial_vals.is_some()
            && self.argmax_partial_idxs.is_some()
            && matches!(bits, 8 | 6 | 4)
            && vocab >= 4096
    }

    /// Returns `true` when fused `lm_head + Stage-1 Tile-Argmax` is both supported and preferred
    /// by this device's [`LaunchTuning::fuse_lm_head_argmax`] heuristic.
    #[must_use]
    pub const fn prefer_fused_lm_head_argmax(&self, s: u32, bits: u32, vocab: u32) -> bool {
        self.quant.tuning().fuse_lm_head_argmax && self.can_fuse_lm_head_argmax(s, bits, vocab)
    }

    /// Encodes fused affine `lm_head + Stage-1 Tile-Argmax` -> explicit `batch.barrier()` ->
    /// `gpu_argmax_bf16_stage2_native`, eliminating the `[S, V]` BF16 logits DRAM round-trip
    /// (`clade:DES-476` P2, portable M1–M5+, zero cross-TG atomics).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the fused kernel is unavailable or unsupported.
    pub fn lm_head_argmax_affine(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out_ids: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantParams {
            m: u32,
            n: u32,
            k: u32,
            g: u32,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ArgmaxParams {
            s: u32,
            v: u32,
            use_vocab_map: u32,
        }
        let Some(stage2) = &self.argmax_bf16_stage2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax_affine",
                reason: "2-stage argmax stage2 kernel unavailable".to_owned(),
            });
        };
        let (Some(pvals), Some(pidxs)) = (&self.argmax_partial_vals, &self.argmax_partial_idxs)
        else {
            return Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax_affine",
                reason: "argmax partial scratch buffers unavailable".to_owned(),
            });
        };
        let slot = match w.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "lm_head_argmax_affine",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        let stage1 = if s == 1 {
            self.lm_head_argmax_qmv.as_ref().map(|ks| &ks[slot])
        } else {
            None
        };
        let Some(stage1) = stage1 else {
            return Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax_affine",
                reason: format!("fused lm_head argmax unavailable for s={s}"),
            });
        };
        let qp = QuantParams {
            m: s,
            n: w.out_dim,
            k: w.in_dim,
            g: w.group_size,
        };
        batch.set_kernel(stage1)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, pvals.view())?;
        batch.set_buffer(5, pidxs.view())?;
        batch.set_bytes(6, &qp)?;
        batch.dispatch_threadgroups((LM_HEAD_ARGMAX_TILES as usize, 1, 1), (32, 4, 1))?;
        batch.barrier()?;

        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        let ap = ArgmaxParams {
            s,
            v: w.out_dim,
            use_vocab_map,
        };
        batch.set_kernel(stage2)?;
        batch.set_buffer(0, pvals.view())?;
        batch.set_buffer(1, pidxs.view())?;
        batch.set_buffer(2, out_ids)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(4, &ap)?;
        batch.set_bytes(5, &LM_HEAD_ARGMAX_TILES)?;
        batch.dispatch_threadgroups((s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes GPU argmax with optional compact-to-original vocabulary index remapping
    /// (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn argmax_bf16_mapped(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        out_ids: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ArgmaxParams {
            s: u32,
            v: u32,
            use_vocab_map: u32,
        }
        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        if let (Some(ops), Some(stage2), Some(pvals), Some(pidxs)) = (
            &self.ops,
            &self.argmax_bf16_stage2,
            &self.argmax_partial_vals,
            &self.argmax_partial_idxs,
        ) && s > 0
            && s <= FUSED_ATOMIC_MAX_S
            && vocab >= 4096
        {
            let stage1_params = InferArgmaxParams {
                m: s,
                n: vocab,
                num_blocks: ARGMAX_MULTIBLOCK_BLOCKS,
            };
            batch.set_kernel(&ops.argmax_stage1_bf16)?;
            batch.set_buffer(0, logits)?;
            batch.set_buffer(1, pvals.view())?;
            batch.set_buffer(2, pidxs.view())?;
            batch.set_bytes(3, &stage1_params)?;
            batch.dispatch_threadgroups(
                (ARGMAX_MULTIBLOCK_BLOCKS as usize, s as usize, 1),
                (256, 1, 1),
            )?;
            batch.barrier()?;

            let params = ArgmaxParams {
                s,
                v: vocab,
                use_vocab_map,
            };
            batch.set_kernel(stage2)?;
            batch.set_buffer(0, pvals.view())?;
            batch.set_buffer(1, pidxs.view())?;
            batch.set_buffer(2, out_ids)?;
            batch.set_buffer(3, map_view)?;
            batch.set_bytes(4, &params)?;
            batch.set_bytes(5, &ARGMAX_MULTIBLOCK_BLOCKS)?;
            return batch.dispatch_threadgroups((s as usize, 1, 1), (256, 1, 1));
        }
        if let (Some(kernel), Some(pvals), Some(pidxs), Some(done)) = (
            &self.argmax_bf16_multiblock,
            &self.argmax_partial_vals,
            &self.argmax_partial_idxs,
            &self.argmax_done,
        ) && s > 0
            && s <= FUSED_ATOMIC_MAX_S
            && vocab >= 4096
        {
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, logits)?;
            batch.set_buffer(1, out_ids)?;
            batch.set_buffer(2, map_view)?;
            batch.set_buffer(3, pvals.view())?;
            batch.set_buffer(4, pidxs.view())?;
            batch.set_buffer(5, done.view())?;
            batch.set_bytes(
                6,
                &ArgmaxParams {
                    s,
                    v: vocab,
                    use_vocab_map,
                },
            )?;
            return batch.dispatch_threadgroups(
                (ARGMAX_MULTIBLOCK_BLOCKS as usize, s as usize, 1),
                (256, 1, 1),
            );
        }
        batch.set_kernel(&self.argmax_bf16)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, out_ids)?;
        batch.set_buffer(2, map_view)?;
        batch.set_bytes(
            3,
            &ArgmaxParams {
                s,
                v: vocab,
                use_vocab_map,
            },
        )?;
        batch.dispatch_threadgroups((s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes stateless single-threadgroup-per-row GPU argmax (no shared atomic scratch), safe to
    /// dispatch concurrently across multiple disjoint rows in the same command list during
    /// heterogeneous batched sampling.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn argmax_bf16_single_block_mapped(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        out_ids: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ArgmaxParams {
            s: u32,
            v: u32,
            use_vocab_map: u32,
        }
        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.argmax_bf16)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, out_ids)?;
        batch.set_buffer(2, map_view)?;
        batch.set_bytes(
            3,
            &ArgmaxParams {
                s,
                v: vocab,
                use_vocab_map,
            },
        )?;
        batch.dispatch_threadgroups((s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes MTP broadcast fusion `out[s, c, d] = proj_emb[s, d] + proj_hid[s, c, d]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn mtp_add_broadcast(
        &self,
        batch: &mut B::Batch,
        proj_emb: B::View<'_>,
        proj_hid: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MtpAddParams {
            s: u32,
            hc: u32,
            d: u32,
        }
        batch.set_kernel(&self.mtp_add_broadcast)?;
        batch.set_buffer(0, proj_emb)?;
        batch.set_buffer(1, proj_hid)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &MtpAddParams { s, hc, d })?;
        let d4 = (d / 4) as usize;
        batch.dispatch_threads((d4, hc as usize, s as usize), (d4.min(256), 1, 1))
    }

    /// Encodes GPU-side token ID slot copy `dst[dst_idx] = src[src_idx]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn mtp_pack_token(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        src_idx: u32,
        dst_idx: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PackTokParams {
            src_idx: u32,
            dst_idx: u32,
        }
        batch.set_kernel(&self.mtp_pack_token)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &PackTokParams { src_idx, dst_idx })?;
        batch.dispatch_threads((1, 1, 1), (1, 1, 1))
    }

    /// Encodes fast vectorized BF16 slice copy (`count_elems` must be a multiple of 4).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn copy_bf16_slice(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        src_elem_off: u32,
        dst_elem_off: u32,
        count_elems: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct CopySliceParams {
            src_b4_off: u32,
            dst_b4_off: u32,
            count_b4: u32,
        }
        let count_b4 = count_elems / 4;
        batch.set_kernel(&self.mtp_copy_bf16_slice)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(
            2,
            &CopySliceParams {
                src_b4_off: src_elem_off / 4,
                dst_b4_off: dst_elem_off / 4,
                count_b4,
            },
        )?;
        let n = count_b4 as usize;
        batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Gathers `num_slots` per-slot BF16 rows of `row_elems` (multiple of 4) from indirect
    /// `slots[s].ptr` pointers into contiguous `dst[num_slots, row_elems]` in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors or missing batched-slot kernels.
    pub fn mtp_gather_bf16_rows_batched(
        &self,
        batch: &mut B::Batch,
        slots: B::View<'_>,
        dst: B::View<'_>,
        num_slots: u32,
        row_elems: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct BatchedRowCopyParams {
            num_slots: u32,
            row_b4: u32,
        }
        let Some(ref bs) = self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "mtp_gather_bf16_rows_batched_native",
                reason: "batched slot kernels unavailable on this backend".to_owned(),
            });
        };
        let row_b4 = row_elems / 4;
        batch.set_kernel(&bs.mtp_gather_rows)?;
        batch.set_buffer(0, slots)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &BatchedRowCopyParams { num_slots, row_b4 })?;
        let rx = row_b4 as usize;
        batch.dispatch_threads((rx, num_slots as usize, 1), (rx.min(256), 1, 1))
    }

    /// Scatters `num_slots` selected rows `src[slots[s].row_idx, row_elems]` into each slot's
    /// `slots[s].ptr` buffer in ONE launch with zero variable scalar arguments (100% graph-stable).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors or missing batched-slot kernels.
    pub fn mtp_scatter_bf16_rows_batched(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        slots: B::View<'_>,
        num_slots: u32,
        row_elems: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct BatchedRowCopyParams {
            num_slots: u32,
            row_b4: u32,
        }
        let Some(ref bs) = self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "mtp_scatter_bf16_rows_batched_native",
                reason: "batched slot kernels unavailable on this backend".to_owned(),
            });
        };
        let row_b4 = row_elems / 4;
        batch.set_kernel(&bs.mtp_scatter_rows)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, slots)?;
        batch.set_bytes(2, &BatchedRowCopyParams { num_slots, row_b4 })?;
        let rx = row_b4 as usize;
        batch.dispatch_threads((rx, num_slots as usize, 1), (rx.min(256), 1, 1))
    }

    /// Encodes BF16 -> F32 logits conversion with optional `llguidance` u32 grammar bitmask.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn logits_bf16_to_f32_mask(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        grammar_mask: B::View<'_>,
        logits_f32: B::View<'_>,
        s: u32,
        vocab: u32,
        has_mask: bool,
        mask_words: u32,
    ) -> Result<()> {
        self.logits_bf16_to_f32_mask_mapped(
            batch,
            logits_bf16,
            grammar_mask,
            logits_f32,
            None,
            s,
            vocab,
            has_mask,
            mask_words,
        )
    }

    /// Encodes BF16 -> F32 logits conversion + `llguidance` u32 bitmask with optional
    /// compact-to-orig vocabulary remapping (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn logits_bf16_to_f32_mask_mapped(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        grammar_mask: B::View<'_>,
        logits_f32: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
        has_mask: bool,
        mask_words: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PenaltyMaskParams {
            s: u32,
            v: u32,
            has_mask: u32,
            mask_words: u32,
            use_vocab_map: u32,
        }
        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.logits_bf16_to_f32_mask)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, grammar_mask)?;
        batch.set_buffer(2, logits_f32)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(
            4,
            &PenaltyMaskParams {
                s,
                v: vocab,
                has_mask: u32::from(has_mask),
                mask_words,
                use_vocab_map,
            },
        )?;
        batch.dispatch_threads((vocab as usize, s as usize, 1), (256, 1, 1))
    }

    /// Encodes BF16 -> F32 logits conversion with per-row `llguidance` u32 bitmasks for `W <= 8`
    /// tree verification (`clade:DES-478` V5-P1). `row_mask_bits` bit `s` enables reading
    /// `grammar_masks[s * mask_words ..]` for tree node `s`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn logits_bf16_to_f32_tree_masks_mapped(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        grammar_masks: B::View<'_>,
        logits_f32: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
        row_mask_bits: u8,
        mask_words: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PenaltyMaskParams {
            s: u32,
            v: u32,
            has_mask: u32,
            mask_words: u32,
            use_vocab_map: u32,
        }
        let use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        let has_mask = if row_mask_bits == 0 {
            0u32
        } else {
            2u32 | (u32::from(row_mask_bits) << 8)
        };
        batch.set_kernel(&self.logits_bf16_to_f32_mask)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, grammar_masks)?;
        batch.set_buffer(2, logits_f32)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(
            4,
            &PenaltyMaskParams {
                s,
                v: vocab,
                has_mask,
                mask_words,
                use_vocab_map,
            },
        )?;
        batch.dispatch_threads((vocab as usize, s as usize, 1), (256, 1, 1))
    }

    /// Encodes exact ancestor-incremental tree penalty adjustment on F32 logits (`W <= 8`,
    /// `clade:DES-478` V5-P1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the kernel is unavailable.
    pub fn logits_apply_tree_delta_penalties(
        &self,
        batch: &mut B::Batch,
        logits_f32: B::View<'_>,
        params: TreeDeltaPenaltyParams,
    ) -> Result<()> {
        let Some(k) = &self.p4.logits_tree_delta_penalties else {
            return Err(BackendError::InvalidArgs {
                kernel: "logits_apply_tree_delta_penalties",
                reason: "tree delta penalty kernel unavailable on this backend".to_owned(),
            });
        };
        if params.width <= 1 || params.width > 8 {
            return Ok(());
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, logits_f32)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((params.width as usize, 1, 1), (params.width as usize, 1, 1))
    }

    /// Encodes in-place repetition, presence, and frequency penalties on F32 logits.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn logits_apply_penalties(
        &self,
        batch: &mut B::Batch,
        logits_f32: B::View<'_>,
        tok_ids: B::View<'_>,
        tok_counts: B::View<'_>,
        s: u32,
        vocab: u32,
        unique_count: u32,
        rep_penalty: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PenaltyApplyParams {
            s: u32,
            v: u32,
            unique_count: u32,
            rep_penalty: f32,
            presence_penalty: f32,
            frequency_penalty: f32,
        }
        if unique_count == 0 {
            return Ok(());
        }
        batch.set_kernel(&self.logits_apply_penalties)?;
        batch.set_buffer(0, logits_f32)?;
        batch.set_buffer(1, tok_ids)?;
        batch.set_buffer(2, tok_counts)?;
        batch.set_bytes(
            3,
            &PenaltyApplyParams {
                s,
                v: vocab,
                unique_count,
                rep_penalty,
                presence_penalty,
                frequency_penalty,
            },
        )?;
        let n = unique_count as usize;
        batch.dispatch_threads((n, s as usize, 1), (n.min(256), 1, 1))
    }

    /// Encodes single-kernel GPU Top-P / Top-K / Min-P / Temperature categorical sampling.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn sample_top_p(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        out_ids: B::View<'_>,
        out_probs: B::View<'_>,
        params: SampleParams,
    ) -> Result<()> {
        self.sample_top_p_mapped(batch, logits_raw, out_ids, out_probs, None, params)
    }

    /// Encodes GPU Top-P sampling with optional compact-to-original vocabulary remapping
    /// (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn sample_top_p_mapped(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        out_ids: B::View<'_>,
        out_probs: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        mut params: SampleParams,
    ) -> Result<()> {
        params.use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.sample_top_p)?;
        batch.set_buffer(0, logits_raw)?;
        batch.set_buffer(1, out_ids)?;
        batch.set_buffer(2, out_probs)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes exact target-distribution probability lookup for drafted tokens (Leviathan
    /// verification).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn target_prob_of_token(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        draft_ids: B::View<'_>,
        out_target_probs: B::View<'_>,
        params: SampleParams,
    ) -> Result<()> {
        self.target_prob_of_token_mapped(
            batch,
            logits_raw,
            draft_ids,
            out_target_probs,
            None,
            params,
        )
    }

    /// Encodes exact target-distribution probability lookup with optional `orig_to_compact` mapping
    /// (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn target_prob_of_token_mapped(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        draft_ids: B::View<'_>,
        out_target_probs: B::View<'_>,
        orig_to_compact: Option<B::View<'_>>,
        mut params: SampleParams,
    ) -> Result<()> {
        params.use_vocab_map = u32::from(orig_to_compact.is_some());
        let map_view = match orig_to_compact {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.target_prob_of_token)?;
        batch.set_buffer(0, logits_raw)?;
        batch.set_buffer(1, draft_ids)?;
        batch.set_buffer(2, out_target_probs)?;
        batch.set_buffer(3, map_view)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes batched speculative draft sampling (`clade:RFC-129` M2): draws per-slot draft
    /// tokens from sparse truncated distributions `Q_s` (`M = params.sparse_m <= 64`) using
    /// per-slot `BatchedSampleSlotDesc` parameters (greedy when `inv_temp <= 0.0`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_draft_sample_batched(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        slot_descs: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        out_draft_ids: B::View<'_>,
        out_draft_dist: B::View<'_>,
        mut params: BatchedMtpSampleParams,
    ) -> Result<()> {
        params.use_vocab_map = u32::from(vocab_map.is_some());
        params.mode = 0;
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.mtp_draft_sample_batched)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, slot_descs)?;
        batch.set_buffer(2, map_view)?;
        batch.set_buffer(3, out_draft_ids)?;
        batch.set_buffer(4, out_draft_dist)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((params.b as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes batched speculative verify + exact residual Gumbel-Max rejection sampling
    /// (`params.mode = 1`) or bonus sampling (`params.mode = 2`, `clade:RFC-129` M2).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_verify_sample_batched(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        slot_descs: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        draft_ids: B::View<'_>,
        draft_dist: B::View<'_>,
        out_tok_ids: B::View<'_>,
        out_accepted: B::View<'_>,
        mut params: BatchedMtpSampleParams,
    ) -> Result<()> {
        params.use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(view) => B::reborrow(view),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(&self.mtp_verify_sample_batched)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, slot_descs)?;
        batch.set_buffer(2, map_view)?;
        batch.set_buffer(3, draft_ids)?;
        batch.set_buffer(4, draft_dist)?;
        batch.set_buffer(5, out_tok_ids)?;
        batch.set_buffer(6, out_accepted)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((params.b as usize, 1, 1), (256, 1, 1))
    }
}
