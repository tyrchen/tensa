use std::{sync::atomic::Ordering, time::Instant};

use tensa_qwen4_backend::{
    Backend, BatchOptions, CommandList, DFlashTopKEntry, DeviceBuffer, Qwen4Kernels,
};

use super::{
    DFLASH2_MAX_BLOCK, DFlash2Model, DFlash2Session, DraftProposal, build_best_first_tree_w8,
    config::CodebookStorage,
    quant::{bf16_le_to_f32, f32_to_bf16_bits, select_bpe_prefix_tier, select_unary},
};
use crate::engine::{
    error::{EngineError, Result},
    model::LinearWeight,
    mtp::SamplingConfig,
    vocab::VocabProjectionMap,
};

impl<B: Backend> DFlash2Model<B> {
    /// Runs one full DFlash2 draft proposal anchored at `anchor_tok`, optionally overlapping a
    /// caller-supplied GPU pre-pass (e.g. deferred target GDN/PLE partial rollback touching only
    /// target `cache`) inside the SAME concurrent Metal 4.1 command buffer!
    ///
    /// When GPU INT8 codebooks are active, runs `dflash_selector_walk_i8` on GPU (emitting both
    /// `sess.s_draft_ids` and exact sparse `q` distributions in `sess.s_draft_dist` for lossless
    /// Leviathan rejection sampling), reads back only 56 bytes (`ids` + `probs`), and applies exact
    /// per-step Dinkelbach depth truncation BEFORE launching expensive 256-expert MoE target
    /// verification.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_with_sampling<F>(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        sess: &mut DFlash2Session<B>,
        anchor_tok: u32,
        anchor_emb: &[f32],
        lm_head: &LinearWeight<B>,
        vocab_map: Option<&VocabProjectionMap<B>>,
        max_drafts: usize,
        sampling: SamplingConfig,
        selector_seed: u32,
        overlap_fn: F,
    ) -> Result<Vec<u32>>
    where
        F: FnOnce(&mut B::Batch) -> Result<()>,
    {
        let cap_drafts = max_drafts.min(self.max_drafts());
        if cap_drafts == 0 {
            let mut batch = ctx.begin(BatchOptions {
                concurrent: true,
                caller_keeps_alive: true,
            })?;
            overlap_fn(&mut batch)?;
            if batch.dispatch_count() > 0 {
                batch.commit_and_wait()?;
            }
            return Ok(Vec::new());
        }
        let c = &self.config;
        let drafts = if self.throughput_sizing && cap_drafts > 5 {
            if sess.full_accept_streak > 0 {
                sess.full_accept_streak -= 1;
                cap_drafts
            } else {
                ((sess.ema_chosen + 2.5).ceil() as usize).clamp(4, cap_drafts)
            }
        } else {
            cap_drafts
        };
        let started = Instant::now();
        let t0 = Instant::now();
        let mut batch = ctx.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })?;
        // Overlap disjoint target work (e.g. deferred GDN/PLE partial rollback) concurrently with
        // the 2.5 ms DFlash2 draft pass!
        overlap_fn(&mut batch)?;
        let use_gpu_sel = self.has_gpu_selector();
        let _ = self.encode_propose_into(
            ctx,
            pipes,
            &mut batch,
            sess,
            anchor_tok,
            anchor_emb,
            lm_head,
            vocab_map,
            None,
            drafts,
            sampling,
            selector_seed,
        )?;
        let t_enc = t0.elapsed().as_micros();
        batch.commit_and_wait()?;
        let t_gpu = t0.elapsed().as_micros();

        let t_sel0 = Instant::now();
        let mut probs = [0.0_f32; DFLASH2_MAX_BLOCK];
        let mut tokens = if use_gpu_sel {
            let mut ids = vec![0_u32; drafts];
            sess.s_draft_ids.read_into(&mut ids)?;
            let mut p_host = vec![0.0_f32; drafts];
            sess.s_probs.read_into(&mut p_host)?;
            probs[..drafts].copy_from_slice(&p_host);
            ids
        } else {
            let k = c.selector_top_k as usize;
            let rank = c.selector_rank as usize;
            let mut proj_raw = vec![0_u16; drafts * rank];
            sess.s_proj_bf16.read_into(&mut proj_raw)?;
            let proj_host: Vec<f32> = proj_raw
                .into_iter()
                .map(|bits| f32::from_bits(u32::from(bits) << 16))
                .collect();
            let mut topk_host = vec![DFlashTopKEntry::default(); drafts * k];
            sess.s_topk_out.read_into(&mut topk_host)?;

            if let Some(vm) = vocab_map {
                let mut c2o = vec![0_u32; vm.active_vocab as usize];
                vm.compact_to_orig.read_into(&mut c2o)?;
                for entry in &mut topk_host {
                    if let Some(&orig) = c2o.get(entry.id as usize) {
                        entry.id = orig;
                    }
                }
            }
            if self.use_selector {
                self.select_candidates(anchor_tok, drafts, &proj_host, &topk_host, &mut probs)?
            } else {
                select_unary(drafts, k, &topk_host, &mut probs)
            }
        };
        let t_sel = t_sel0.elapsed().as_micros();
        let call_n = self.calls.load(Ordering::Relaxed);
        if call_n.is_multiple_of(40) {
            tracing::debug!(
                call = call_n,
                drafts,
                total_ctx = sess.fed,
                enc_us = t_enc,
                gpu_us = t_gpu.saturating_sub(t_enc),
                sel_us = t_sel,
                total_us = started.elapsed().as_micros(),
                "DFlash2 step breakdown"
            );
        }

        let elapsed_us = started.elapsed().as_micros() as u64;
        let elapsed_ms = (elapsed_us as f32) * 1e-3;
        sess.est_draft_ms = 0.8 * sess.est_draft_ms + 0.2 * elapsed_ms.clamp(0.3, 12.0);
        sess.depth_model.last_draft_ms = elapsed_ms.clamp(0.3, 12.0);

        if self.throughput_sizing && !tokens.is_empty() {
            let best_j = sess.depth_model.choose_depth(
                &probs[..tokens.len()],
                1,
                sess.sharp,
                sess.est_draft_ms,
            );
            sess.ema_chosen = 0.72 * sess.ema_chosen + 0.28 * (best_j as f32);
            if best_j == drafts && drafts < cap_drafts {
                sess.full_accept_streak = sess.full_accept_streak.max(1);
            }
            tokens.truncate(best_j);
        }
        sess.last_was_tree = false;
        sess.last_proposed = tokens.len();
        sess.last_probs[..tokens.len()].copy_from_slice(&probs[..tokens.len()]);
        self.total_us.fetch_add(elapsed_us, Ordering::Relaxed);
        Ok(tokens)
    }

    /// Runs one DFlash2 draft proposal returning either a zero-overhead linear chain or a
    /// branching equal-width `W <= 8` best-first tree (`clade:DES-476` P3).
    ///
    /// Automatically falls back to [`Self::propose_with_sampling`] when `allow_tree` is `false`,
    /// `TENSA_DFLASH2_TREE=0`, stochastic sampling is active, or GPU INT8 codebooks are disabled.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_tree_or_chain<F>(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        sess: &mut DFlash2Session<B>,
        anchor_tok: u32,
        anchor_emb: &[f32],
        lm_head: &LinearWeight<B>,
        vocab_map: Option<&VocabProjectionMap<B>>,
        max_drafts: usize,
        sampling: SamplingConfig,
        selector_seed: u32,
        allow_tree: bool,
        overlap_fn: F,
    ) -> Result<DraftProposal>
    where
        F: FnOnce(&mut B::Batch) -> Result<()>,
    {
        let stoch_tree_ok = !sampling.is_greedy() && self.use_stoch_tree;
        if !allow_tree
            || !self.use_tree
            || (!sampling.is_greedy() && !stoch_tree_ok)
            || !self.has_gpu_selector()
            || max_drafts <= 1
        {
            return self
                .propose_with_sampling(
                    ctx,
                    pipes,
                    sess,
                    anchor_tok,
                    anchor_emb,
                    lm_head,
                    vocab_map,
                    max_drafts,
                    sampling,
                    selector_seed,
                    overlap_fn,
                )
                .map(DraftProposal::Chain);
        }

        let cap_drafts = max_drafts.min(self.max_drafts());
        let c = &self.config;
        let h = c.hidden_size as usize;
        if anchor_emb.len() != h {
            return Err(EngineError::InvalidInput(format!(
                "DFlash2 anchor_emb len {} != hidden_size {h}",
                anchor_emb.len()
            )));
        }
        let drafts = if self.throughput_sizing && cap_drafts > 5 {
            if sess.full_accept_streak > 0 {
                sess.full_accept_streak -= 1;
                cap_drafts
            } else {
                ((sess.ema_chosen + 2.5).ceil() as usize).clamp(4, cap_drafts)
            }
        } else {
            cap_drafts
        };

        let started = Instant::now();
        self.ingest_pending_up_to(ctx, pipes, sess, DFLASH2_MAX_BLOCK)?;
        let tail_rows = sess.pending.len() / sess.concat_dim;
        if tail_rows > 0 {
            sess.s_ctx_bf16.write_slice(&sess.pending)?;
        }

        let block_len = self.backbone_len(drafts) as usize;
        sess.host_h_f32[..h].copy_from_slice(anchor_emb);
        for (dst, &v) in sess.host_h_bf16[..h].iter_mut().zip(anchor_emb.iter()) {
            *dst = f32_to_bf16_bits(v);
        }
        sess.s_h.write_slice(&sess.host_h_f32[..block_len * h])?;
        sess.s_h_bf16
            .write_slice(&sess.host_h_bf16[..block_len * h])?;

        sess.observe_tokens(&[anchor_tok]);
        let active_vocab = lm_head.out_dim();
        let (head_prefix, head_tail_start) =
            if self.vocab_subset && vocab_map.is_none() && (active_vocab as usize) >= 163_840 {
                select_bpe_prefix_tier(sess.seen_max_regular, sess.tail_start, active_vocab)
            } else {
                (0_u32, 0_u32)
            };

        let mut batch = ctx.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })?;
        overlap_fn(&mut batch)?;
        self.encode_draft_graph(
            pipes,
            &mut batch,
            sess,
            anchor_tok,
            tail_rows,
            drafts,
            lm_head,
            vocab_map,
            head_prefix,
            head_tail_start,
            None,
            true,
            sampling,
            selector_seed,
        )?;
        batch.commit_and_wait()?;

        sess.fed += tail_rows;
        sess.pending.clear();
        self.ingest_tokens.fetch_add(tail_rows, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);

        let cid_len = drafts * 16;
        let lp_len = drafts * 16 * 16;
        sess.s_lattice_ids
            .read_into(&mut sess.host_cand_ids[..cid_len])?;
        sess.s_lattice_lps
            .read_into(&mut sess.host_logprobs[..lp_len])?;

        // First expand the full `drafts`-node best-first frontier to obtain exact per-node
        // path log-probabilities in best-first order, then size via Dinkelbach renewal reward!
        let k_lim = c.selector_top_k as usize;
        let full_tree = build_best_first_tree_w8(
            anchor_tok,
            &sess.host_cand_ids[..cid_len],
            &sess.host_logprobs[..lp_len],
            drafts,
            k_lim,
            drafts,
        );
        let mut sorted_lps: Vec<f32> = full_tree.path_logprobs[1..].to_vec();
        sorted_lps.sort_by(|a, b| b.total_cmp(a));

        let elapsed_us = started.elapsed().as_micros() as u64;
        let elapsed_ms = (elapsed_us as f32) * 1e-3;
        sess.est_draft_ms = 0.8 * sess.est_draft_ms + 0.2 * elapsed_ms.clamp(0.3, 12.0);
        sess.depth_model.last_draft_ms = elapsed_ms.clamp(0.3, 12.0);

        let chosen_n = if self.throughput_sizing && !sorted_lps.is_empty() {
            let best_n =
                sess.depth_model
                    .choose_tree_nodes(&sorted_lps, 1, sess.sharp, sess.est_draft_ms);
            sess.ema_chosen = 0.72 * sess.ema_chosen + 0.28 * (best_n as f32);
            if best_n == drafts && drafts < cap_drafts {
                sess.full_accept_streak = sess.full_accept_streak.max(1);
            }
            best_n
        } else {
            full_tree.n_nodes()
        };

        let tree = if chosen_n == full_tree.n_nodes() {
            full_tree
        } else {
            build_best_first_tree_w8(
                anchor_tok,
                &sess.host_cand_ids[..cid_len],
                &sess.host_logprobs[..lp_len],
                drafts,
                k_lim,
                chosen_n,
            )
        };
        let n_nodes = tree.n_nodes();
        sess.last_was_tree = true;
        sess.last_proposed = n_nodes;
        for (i, &lp) in tree.path_logprobs[1..]
            .iter()
            .take(DFLASH2_MAX_BLOCK)
            .enumerate()
        {
            sess.last_tree_lps[i] = lp;
        }
        self.drafted_tokens.fetch_add(n_nodes, Ordering::Relaxed);
        self.total_us.fetch_add(elapsed_us, Ordering::Relaxed);

        // Greedy chains use the zero-overhead chain verify path (`lm_head_argmax_affine`);
        // stochastic trees (even single-chain shapes) return `DraftProposal::Tree` so the
        // 3-pass exact deterministic-set kernel `gpu_tree_verify_sample_w8_native` handles them
        // uniformly with zero extra passes!
        if sampling.is_greedy() && tree.is_chain() {
            Ok(DraftProposal::Chain(tree.tokens[1..].to_vec()))
        } else {
            Ok(DraftProposal::Tree(tree))
        }
    }

    fn read_codebook_row(
        &self,
        cb: &CodebookStorage<B>,
        tok_id: u32,
        rank: usize,
        raw_scratch: &mut Vec<u8>,
        dst: &mut [f32],
    ) -> Result<()> {
        match cb {
            CodebookStorage::GpuInt8 { .. } => {
                return Err(EngineError::InvalidConfig(
                    "CPU read_codebook_row called with GPU INT8 codebook".to_owned(),
                ));
            }
            CodebookStorage::Ram { bytes, row_bytes } => {
                let off = (tok_id as usize).saturating_mul(*row_bytes);
                let row = bytes.get(off..off + *row_bytes).ok_or_else(|| {
                    EngineError::InvalidInput(format!("codebook tok_id {tok_id} out of bounds"))
                })?;
                for r in 0..rank {
                    dst[r] = bf16_le_to_f32(row[2 * r], row[2 * r + 1]);
                }
            }
            CodebookStorage::Disk(disk) => {
                raw_scratch.resize(disk.row_bytes, 0);
                let off = disk
                    .file_offset
                    .saturating_add((tok_id as u64).saturating_mul(disk.row_bytes as u64));
                self.repo.read_slice_at(disk.shard_idx, off, raw_scratch)?;
                for r in 0..rank {
                    dst[r] = bf16_le_to_f32(raw_scratch[2 * r], raw_scratch[2 * r + 1]);
                }
            }
        }
        Ok(())
    }

    fn select_candidates(
        &self,
        anchor: u32,
        drafts: usize,
        proj: &[f32],
        topk: &[DFlashTopKEntry],
        probs: &mut [f32; DFLASH2_MAX_BLOCK],
    ) -> Result<Vec<u32>> {
        let k = self.config.selector_top_k as usize;
        let rank = self.config.selector_rank as usize;
        let mut raw_scratch = Vec::new();
        let mut pred_row = vec![0.0_f32; rank];
        let mut succ_row = vec![0.0_f32; rank];
        let mut ph = vec![0.0_f32; rank];
        let mut scores = [0.0_f32; 16];
        let mut pred = anchor;
        let mut out = Vec::with_capacity(drafts);

        for p in 0..drafts {
            self.read_codebook_row(&self.pred_cb, pred, rank, &mut raw_scratch, &mut pred_row)?;
            let proj_row = &proj[p * rank..(p + 1) * rank];
            for r in 0..rank {
                ph[r] = proj_row[r] * pred_row[r];
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_id = 0_u32;
            for c in 0..k {
                let entry = topk[p * k + c];
                let cid = entry.id as usize;
                if cid >= self.config.vocab_size || !entry.val.is_finite() {
                    scores[c] = f32::NEG_INFINITY;
                    continue;
                }
                self.read_codebook_row(
                    &self.succ_cb,
                    entry.id,
                    rank,
                    &mut raw_scratch,
                    &mut succ_row,
                )?;
                let mut edge = 0.0_f32;
                for r in 0..rank {
                    edge += ph[r] * succ_row[r];
                }
                let score = entry.val + edge;
                scores[c] = score;
                if score > best_score {
                    best_score = score;
                    best_id = entry.id;
                }
            }
            let mut denom = 0.0_f32;
            for &sc in &scores[..k] {
                if sc.is_finite() {
                    denom += (sc - best_score).exp();
                }
            }
            probs[p] = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            pred = best_id;
            out.push(best_id);
        }
        Ok(out)
    }
}
