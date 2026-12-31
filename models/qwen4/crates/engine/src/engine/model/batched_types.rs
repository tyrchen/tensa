use super::prelude::*;

/// Per-slot sampling configuration and optional penalty/grammar GPU views for one sequence inside
/// [`Qwen4Model::encode_batched_decode_step`].
pub struct BatchedSlotSampling<'a, B: Backend> {
    /// Sampling hyperparameters (`temperature`, `top_p`, `top_k`, `min_p`, penalties).
    pub sampling: SamplingConfig,
    /// Deterministic Philox RNG seed for this sequence's current decode step.
    pub step_seed: u32,
    /// Optional `(token_ids, token_counts, unique_count)` penalty views on GPU.
    pub penalty_bufs: Option<(B::View<'a>, B::View<'a>, u32)>,
    /// Optional `(bitmask, mask_words)` `llguidance` grammar mask view on GPU.
    pub grammar_mask: Option<(B::View<'a>, u32)>,
}

impl<B: Backend> std::fmt::Debug for BatchedSlotSampling<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchedSlotSampling")
            .field("sampling", &self.sampling)
            .field("step_seed", &self.step_seed)
            .field(
                "penalty_unique",
                &self.penalty_bufs.as_ref().map(|(_, _, n)| *n),
            )
            .field(
                "grammar_words",
                &self.grammar_mask.as_ref().map(|(_, w)| *w),
            )
            .finish()
    }
}

impl<B: Backend> Default for BatchedSlotSampling<'_, B> {
    fn default() -> Self {
        Self {
            sampling: SamplingConfig::default(),
            step_seed: 0,
            penalty_bufs: None,
            grammar_mask: None,
        }
    }
}

/// Byte size of one `GdnSlotDesc` entry (`prev_conv`, `new_conv`, `rec_state`).
pub(super) const GDN_SLOT_DESC_BYTES: usize = 24;
/// Byte size of one `GdnVerify2SlotDesc` entry (`rec_state`, `spec_state`).
pub(super) const GDN_VERIFY2_SLOT_DESC_BYTES: usize = 16;
/// Byte size of one `GdnVerify3SlotDesc` entry (`rec_state`, `spec1_state`, `spec2_state`).
pub(super) const GDN_VERIFY3_SLOT_DESC_BYTES: usize = 24;
/// Byte size of one `GdnVerify1WriteSlotDesc` entry (`prev_conv`, `new_conv[4]`, `rec_state`,
/// `spec_state`, `_pad`).
pub(super) const GDN_VERIFY_1WRITE_SLOT_DESC_BYTES: usize = 64;
/// Byte size of one `GdnReplayHead` entry (`q[128]`, `k[128]`, `v[128]`, `g`, `beta`, `_pad[2]`).
pub(super) const GDN_REPLAY_HEAD_BYTES: usize = 784;
/// Byte size of one `QsaSlotDesc` entry (`k_cache`, `v_cache`, `pending_k`, `block_keys`,
/// `offset`, `max_ctx`, `n_blocks`, `_pad`).
pub(super) const QSA_SLOT_DESC_BYTES: usize = 48;
/// Byte size of one `PleSlotDesc` entry (`prev_tail`, `new_tail`, `prev_conv`, `new_conv`).
pub(super) const PLE_SLOT_DESC_BYTES: usize = 32;

/// Deferred block output waiting to be injected into the next Hyper-Connection norm (or
/// standalone `hc_inject_add`): either standard BF16 (`block_out`) or L2-hot FP32 (`moe_accum_f32`)
/// emitted directly by split-queue Marlin MoE `atomicAdd`.
pub(crate) enum PendingInject<'a, B: Backend> {
    Bf16(B::View<'a>, B::View<'a>),
    F32(B::View<'a>, B::View<'a>),
}

impl<B: Backend> Clone for PendingInject<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for PendingInject<'_, B> {}

/// Per-slot outcome of one K=1, K=2, or K=3 Batched MTP speculative decode cycle (`1..=4` emitted
/// tokens).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchedMtpSlotOutcome {
    /// Emitted tokens in order (`emitted[..count as usize]`).
    pub emitted: [u32; 4],
    /// Number of emitted tokens (`1` on reject / stop boundary, `2` on 1 accept, `3` on 2 accepts,
    /// `4` on 3 accepts).
    pub count: u8,
    /// Number of draft tokens proposed in this cycle (`1` for K=1, `2` for K=2, `3` for K=3).
    pub drafted: u8,
    /// Number of draft tokens accepted in this cycle (`0`, `1`, `2`, or `3`).
    pub accepted_drafts: u8,
}

impl BatchedMtpSlotOutcome {
    /// Slice of emitted tokens (`len` in `1..=4`).
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.emitted[..usize::from(self.count).min(4)]
    }
}

/// Lazily allocated GPU workspace for zero-copy pointer-swap `K = 1` Batched MTP (`B >= 2`):
/// owns speculative per-slot GDN/PLE state buffers (swapped in O(1) on accept, zero-cost no-op on
/// reject), `2 * max_batch` verify scratch, and mapped host pointer tables for 100% CUDA Graph
/// execution.
pub(super) struct BatchedMtpWorkspace<B: Backend> {
    pub(super) verify_scratch: Scratch<B>,
    pub(super) draft_h_in: B::Buffer,
    pub(super) prime_ids_buf: B::Buffer,
    /// Shared `[2 * max_batch]` token-ID buffer: `[0..B]` holds current input tokens for Draft &
    /// Verify, and Draft's `argmax_bf16_mapped` writes candidate draft tokens directly into
    /// `[B..2B]` on GPU so Draft + 40-layer Verify execute as ONE fused CUDA Graph with zero
    /// intermediate host-device synchronization!
    pub(super) verify_ids_buf: B::Buffer,
    pub(super) verify_out_buf: B::Buffer,
    pub(super) verify_accepted_buf: B::Buffer,
    pub(super) sample_slot_descs: B::Buffer,
    pub(super) draft_dist_buf: B::Buffer,
    pub(super) verify_h_out: B::Buffer,
    pub(super) spec_gdn_rec: Vec<Vec<B::Buffer>>,
    pub(super) spec_gdn_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec_ple_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec_ple_tail: Vec<Vec<B::Buffer>>,
    pub(super) dummy_mtp_qsa: LayerCache<B>,
    pub(super) slot_table: B::Buffer,
    /// Dedicated host-visible slot table for Prime + `last_h` scatter so async Prime
    /// (`commit_async`) never aliases with Cycle `t+1` Draft+Verify `slot_table` writes
    /// (`clade:RFC-129` M3).
    pub(super) prime_slot_table: B::Buffer,
    pub(super) last_h_gather_off: usize,
    pub(super) last_h_scatter_off: usize,
    pub(super) mtp_prime_qsa_off: usize,
    pub(super) mtp_draft_qsa_off: usize,
    pub(super) gdn_pre0_offs: Vec<usize>,
    pub(super) gdn_pre1_offs: Vec<usize>,
    pub(super) gdn_ver2_offs: Vec<usize>,
    /// True when Mega-Fused 1-Write Optimistic GDN Verify + Sparse Reject Replay is active
    /// (`clade:RFC-132` P1).
    pub(super) use_gdn_1write: bool,
    /// Per-layer replay records `[1, cap, HV]` (`GdnReplayHead`) written by 1-Write Verify and
    /// consumed by Sparse Reject Replay in Prime.
    pub(super) replay_gdn_qkvgb: Vec<Option<B::Buffer>>,
    /// Host-visible per-slot replay step counts `[cap]` (`0` = accepted, `1` = rejected).
    pub(super) replay_steps_buf: Option<B::Buffer>,
    /// Per-layer byte offset inside `slot_table` for `GdnVerify1WriteSlotDesc`.
    pub(super) gdn_ver1w_offs: Vec<usize>,
    /// Per-layer byte offset inside `prime_slot_table` for `GdnVerify2SlotDesc` `(src, dst)`.
    pub(super) gdn_replay_offs: Vec<usize>,
    pub(super) qsa_ver2_offs: Vec<usize>,
    pub(super) ple_ver0_offs: Vec<usize>,
    pub(super) ple_ver1_offs: Vec<usize>,
}

/// Token input source for [`Qwen4Model::submit_batched_decode_async`] (`clade:RFC-129` M3).
#[derive(Debug, Clone, Copy)]
pub enum BatchedTokenInput<'a> {
    /// Upload fresh host token IDs `[B]` into `ws.ids_buf` (used on step 0 of a quantum).
    Host(&'a [i32]),
    /// Read token IDs directly on GPU from `ws.out_tok_ring[ring_idx]` emitted by the previous
    /// in-flight step — zero CPU↔GPU roundtrip!
    DeviceRing(usize),
}

/// Handle to an asynchronously submitted batched decode step (`clade:RFC-129` M3).
#[derive(Debug)]
pub struct PendingBatchedDecode<B: Backend> {
    pub(super) pending: <B::Batch as CommandList>::Pending,
    pub(super) ring_idx: usize,
    pub(super) batch_size: usize,
}

impl<B: Backend> PendingBatchedDecode<B> {
    /// Returns the ping-pong ring index (`0` or `1`) where this step writes its sampled token IDs.
    #[must_use]
    pub const fn ring_idx(&self) -> usize {
        self.ring_idx
    }

    /// Waits for the GPU step to complete and reads its `B` sampled token IDs into `out` without
    /// heap reallocation.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or readback errors.
    pub fn wait_and_read(self, ws: &BatchedDecodeWorkspace<B>, out: &mut Vec<u32>) -> Result<()> {
        self.pending.wait()?;
        out.clear();
        let buf = ws.out_tok_ring_buf(self.ring_idx);
        for i in 0..self.batch_size {
            out.push(buf.read_scalar::<u32>(i)?);
        }
        Ok(())
    }
}

/// Reusable GPU scratch and host-visible I/O buffers for iteration-level continuous-batching
/// decode steps (`B` concurrent sequences stepped together in one GPU command list).
pub struct BatchedDecodeWorkspace<B: Backend> {
    /// Overlaid activation + full `[max_batch, active_vocab]` logits arena.
    pub scratch: Scratch<B>,
    /// Host-visible input token IDs `[max_batch]` (`i32`).
    pub ids_buf: B::Buffer,
    /// Host-visible sampled output token IDs `[max_batch]` (`u32`, ping-pong slot 0).
    pub out_tok_buf: B::Buffer,
    /// Ping-pong slot 1 for 1-step-ahead async overlap (`clade:RFC-129` M3).
    pub(super) out_tok_alt: B::Buffer,
    /// Host-visible sampled output probabilities `[max_batch]` (`f32`, ping-pong slot 0).
    pub out_prob_buf: B::Buffer,
    /// Ping-pong slot 1 output probabilities (`clade:RFC-129` M3).
    pub(super) out_prob_alt: B::Buffer,
    /// Optional host-visible indirect slot pointer table for batched GDN/QSA/PLE kernels
    /// (`<= 64 KiB` on CUDA -> zero-migration mapped host buffer, zero graph parameter updates;
    /// ping-pong slot 0).
    pub(super) slot_table: Option<B::Buffer>,
    /// Ping-pong slot 1 indirect slot pointer table (`clade:RFC-129` M3).
    pub(super) slot_table_alt: Option<B::Buffer>,
    /// Per-layer byte offset inside `slot_table` for GDN (`GdnSlotDesc`) or QSA (`QsaSlotDesc`).
    pub(super) layer_slot_offs: Vec<usize>,
    /// Per-layer byte offset inside `slot_table` for PLE (`PleSlotDesc`, `usize::MAX` if none).
    pub(super) ple_slot_offs: Vec<usize>,
    /// Optional lazily allocated K=1 Batched MTP workspace (`max_s = 2 * max_batch`).
    pub(super) mtp: Option<BatchedMtpWorkspace<B>>,
    /// Optional lazily allocated K=2 Batched MTP workspace (`max_s = 3 * max_batch`).
    pub(super) mtp_k2: Option<BatchedMtpK2Workspace<B>>,
    /// Optional lazily allocated K=3 Batched MTP workspace (`max_s = 4 * max_batch`, backed by
    /// 1-Write Optimistic GDN Verify + Sparse Reject Replay, `clade:RFC-132` P3).
    pub(super) mtp_k3: Option<BatchedMtpK3Workspace<B>>,
    /// In-flight asynchronous MTP Prime batch overlapping with CPU SSE emission & next-step prep
    /// (`clade:RFC-129` M3).
    pub(super) pending_prime: Option<<B::Batch as CommandList>::Pending>,
    /// Enables async MTP Prime submission when the caller guarantees [`Self::drain_pending`]
    /// before retiring/cloning caches.
    pub(super) async_prime: bool,
    /// Lazily cached reusable prefill scratch arena `(cap_total_s, cap_max_ctx, scratch)` so
    /// burst `prefill_batched_sampled` avoids allocating a ~250 MiB arena per burst
    /// (`clade:RFC-131` M0).
    pub(super) prefill_scratch: Option<(u32, u32, Scratch<B>)>,
    /// Lazily cached device buffer for MTP prefill hidden-state capture `(cap_bytes, buf)`.
    pub(super) prefill_h_save: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible flat token-ID buffer for packed prefill `(cap_tokens, buf)`.
    pub(super) prefill_ids_buf: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible flat shifted token-ID buffer for packed MTP prefill priming
    /// `(cap_tokens, buf)` (`clade:RFC-132`).
    pub(super) prefill_mtp_ids_buf: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible per-layer descriptor table for Mega-Fused Varlen Batched GDN
    /// Prefill `(cap_bytes, buf)` (`clade:RFC-132`).
    pub(super) prefill_gdn_descs: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible per-slot sampling descriptors for 1-launch batched prefill
    /// sampling `(cap_slots, buf)` (`clade:RFC-132`).
    pub(super) prefill_sample_descs: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible feature capture buffer for Batched Continuous-Batching DFlash2
    /// (`[3 * B, concat_dim]` BF16, `clade:DES-477` V4-P4).
    pub(super) dflash2_cap_buf: Option<(usize, B::Buffer)>,
    /// Provisioned maximum batch size (`scratch.max_s`).
    pub max_batch: u32,
    /// Provisioned maximum context length for sparse indexer scratch.
    pub max_ctx: u32,
}

impl<B: Backend> BatchedDecodeWorkspace<B> {
    /// Enables or disables asynchronous MTP Prime submission (`clade:RFC-129` M3).
    pub const fn set_async_prime(&mut self, enabled: bool) {
        self.async_prime = enabled;
    }

    /// Waits for any in-flight asynchronous MTP Prime work to finish on GPU.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors from the pending Prime batch.
    pub fn drain_pending(&mut self) -> Result<()> {
        if let Some(pending) = self.pending_prime.take() {
            pending.wait()?;
        }
        Ok(())
    }

    pub(crate) fn out_tok_ring_buf(&self, ring_idx: usize) -> &B::Buffer {
        if ring_idx & 1 == 0 {
            &self.out_tok_buf
        } else {
            &self.out_tok_alt
        }
    }

    pub(crate) fn out_prob_ring_buf(&self, ring_idx: usize) -> &B::Buffer {
        if ring_idx & 1 == 0 {
            &self.out_prob_buf
        } else {
            &self.out_prob_alt
        }
    }
}

impl<B: Backend> Drop for BatchedDecodeWorkspace<B> {
    fn drop(&mut self) {
        if let Some(pending) = self.pending_prime.take() {
            let _ = pending.wait();
        }
    }
}

/// Lazily allocated GPU workspace for Single-Graph `K = 2` Batched MTP (`Draft1(B) -> Draft2(B) ->
/// Verify(3B)` with 3-way O(1) pointer swap on CUDA SM80+).
pub(super) struct BatchedMtpK2Workspace<B: Backend> {
    pub(super) cap: u32,
    pub(super) verify_scratch: Scratch<B>,
    pub(super) draft_h_in: B::Buffer,
    pub(super) draft_h1_out: B::Buffer,
    pub(super) prime_ids_buf: B::Buffer,
    pub(super) verify_ids_buf: B::Buffer,
    pub(super) verify_out_buf: B::Buffer,
    pub(super) verify_accepted_buf: B::Buffer,
    pub(super) sample_slot_descs: B::Buffer,
    pub(super) draft_dist_buf: B::Buffer,
    pub(super) verify_h_out: B::Buffer,
    pub(super) spec1_gdn_rec: Vec<Vec<B::Buffer>>,
    pub(super) spec2_gdn_rec: Vec<Vec<B::Buffer>>,
    pub(super) spec1_gdn_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec2_gdn_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec1_ple_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec2_ple_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec1_ple_tail: Vec<Vec<B::Buffer>>,
    pub(super) spec2_ple_tail: Vec<Vec<B::Buffer>>,
    pub(super) dummy_mtp_qsa: LayerCache<B>,
    pub(super) slot_table: B::Buffer,
    /// Dedicated host-visible slot table for K=2 Prime1/Prime2 + `last_h` scatter (`clade:RFC-129`
    /// M3).
    pub(super) prime_slot_table: B::Buffer,
    pub(super) last_h_gather_off: usize,
    pub(super) last_h_scatter_off: usize,
    pub(super) mtp_draft1_qsa_off: usize,
    pub(super) mtp_draft2_qsa_off: usize,
    pub(super) mtp_prime1_qsa_off: usize,
    pub(super) mtp_prime2_qsa_off: usize,
    pub(super) gdn_pre0_offs: Vec<usize>,
    pub(super) gdn_pre1_offs: Vec<usize>,
    pub(super) gdn_pre2_offs: Vec<usize>,
    pub(super) gdn_ver3_offs: Vec<usize>,
    /// True when Mega-Fused 1-Write Optimistic GDN Verify + Sparse Reject Replay is active
    /// (`clade:RFC-132` P1, also eliminating `spec2_gdn_rec` = saving ~487 MiB VRAM!).
    pub(super) use_gdn_1write: bool,
    /// Per-layer replay records `[2, cap, HV]` (`GdnReplayHead`) for steps `0..2`.
    pub(super) replay_gdn_qkvgb: Vec<Option<B::Buffer>>,
    /// Host-visible per-slot replay step counts `[cap]` (`0` = acc2, `2` = acc1, `1` = acc0).
    pub(super) replay_steps_buf: Option<B::Buffer>,
    /// Per-layer byte offset inside `slot_table` for `GdnVerify1WriteSlotDesc`.
    pub(super) gdn_ver1w_offs: Vec<usize>,
    /// Per-layer byte offset inside `prime_slot_table` for `GdnVerify2SlotDesc` `(src, dst)`.
    pub(super) gdn_replay_offs: Vec<usize>,
    pub(super) qsa_ver3_offs: Vec<usize>,
    pub(super) ple_ver0_offs: Vec<usize>,
    pub(super) ple_ver1_offs: Vec<usize>,
    pub(super) ple_ver2_offs: Vec<usize>,
}

/// Lazily allocated GPU workspace for Single-Graph `K = 3` Batched MTP (`Draft1(B) -> Draft2(B)
/// -> Draft3(B) -> Verify(4B)` backed by 1-Write Optimistic GDN Verify + Sparse Reject Replay,
/// `clade:RFC-132` P3). Requires ONLY ONE speculative GDN recurrent buffer per slot (`487 MiB`
/// at `B=32`) instead of 3!
pub(super) struct BatchedMtpK3Workspace<B: Backend> {
    pub(super) cap: u32,
    pub(super) verify_scratch: Scratch<B>,
    pub(super) draft_h_in: B::Buffer,
    pub(super) draft_h1_out: B::Buffer,
    pub(super) draft_h2_out: B::Buffer,
    pub(super) prime_ids_buf: B::Buffer,
    pub(super) verify_ids_buf: B::Buffer,
    pub(super) verify_out_buf: B::Buffer,
    pub(super) verify_accepted_buf: B::Buffer,
    pub(super) sample_slot_descs: B::Buffer,
    pub(super) draft_dist_buf: B::Buffer,
    pub(super) verify_h_out: B::Buffer,
    pub(super) spec_gdn_rec: Vec<Vec<B::Buffer>>,
    pub(super) spec1_gdn_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec2_gdn_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec3_gdn_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec1_ple_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec2_ple_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec3_ple_conv: Vec<Vec<B::Buffer>>,
    pub(super) spec1_ple_tail: Vec<Vec<B::Buffer>>,
    pub(super) spec2_ple_tail: Vec<Vec<B::Buffer>>,
    pub(super) spec3_ple_tail: Vec<Vec<B::Buffer>>,
    pub(super) replay_gdn_qkvgb: Vec<Option<B::Buffer>>,
    pub(super) replay_steps_buf: B::Buffer,
    pub(super) dummy_mtp_qsa: LayerCache<B>,
    pub(super) slot_table: B::Buffer,
    pub(super) prime_slot_table: B::Buffer,
    pub(super) last_h_gather_off: usize,
    pub(super) last_h_scatter_off: usize,
    pub(super) mtp_draft1_qsa_off: usize,
    pub(super) mtp_draft2_qsa_off: usize,
    pub(super) mtp_draft3_qsa_off: usize,
    pub(super) mtp_prime1_qsa_off: usize,
    pub(super) mtp_prime2_qsa_off: usize,
    pub(super) mtp_prime3_qsa_off: usize,
    pub(super) gdn_ver1w_offs: Vec<usize>,
    pub(super) gdn_replay_offs: Vec<usize>,
    pub(super) qsa_ver4_offs: Vec<usize>,
    pub(super) ple_ver0_offs: Vec<usize>,
    pub(super) ple_ver1_offs: Vec<usize>,
    pub(super) ple_ver2_offs: Vec<usize>,
    pub(super) ple_ver3_offs: Vec<usize>,
}

impl<B: Backend> std::fmt::Debug for BatchedDecodeWorkspace<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchedDecodeWorkspace")
            .field("max_batch", &self.max_batch)
            .field("max_ctx", &self.max_ctx)
            .finish_non_exhaustive()
    }
}
