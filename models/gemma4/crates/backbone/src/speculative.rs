//! Multi-token speculative verification (`verify_speculative_step`) and immutable GPU prefix
//! KV snapshot/restore (`Gemma4KvSnapshot`) for [`Gemma4Backbone`].
//!
//! - **Speculative verify**: processes `[cur_tok, drafts[0..K]]` (`M = K + 1 <= MAX_BATCH_DECODE`)
//!   in ONE batched forward pass across both non-shared and KV-shared layers, delegates exact
//!   greedy or lossless Leviathan rejection sampling to
//!   [`tensa_ops::verify_draft_tokens_full_logits`], and rolls `KvCache` back in O(1) via
//!   [`KvCache::truncate`] with zero ghost state.
//! - **Prefix KV snapshot/restore**: captures an immutable device-resident copy of `0..prefix_len`
//!   KV rows (both full-attention linear buffers and sliding-window ring buffers) in one GPU D2D
//!   batch and restores it cleanly into any active serving slot with zero cross-request leakage.
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
pub use tensa_ops::speculative::{
    NgramSpecDrafter, SpeculativeDecoderConfig, SpeculativeError, SpeculativeRng,
    SpeculativeSamplingMode, SpeculativeStats, SpeculativeVerifyOutcome,
};

use crate::{
    backbone::{BackboneScratch, Gemma4Backbone},
    batch_decode::{BatchReadoutScratch, MAX_BATCH_DECODE},
    config::LayerAttentionType,
    error::{Gemma4Error, Result},
    kernels::Gemma4Backend,
    kv_cache::{CacheToken, KvCache, TruncateOutcome},
};

/// Maximum draft tokens verified in a single batched Gemma 4 speculative verification pass
/// (`M = K + 1 <= MAX_BATCH_DECODE`).
pub const MAX_GEMMA4_SPEC_DRAFTS: usize = MAX_BATCH_DECODE - 1;

/// Immutable GPU-resident KV cache snapshot for a prefix of length `seq_len` tokens.
///
/// Restoring a snapshot copies the exact prefix KV rows into a caller's [`KvCache`] in one D2D GPU
/// batch without mutating the snapshot, allowing concurrent requests with identical system prompts
/// to reuse the same prefix with zero cross-request leakage.
pub struct Gemma4KvSnapshot<B: Backend> {
    k: Vec<B::Buffer>,
    v: Vec<B::Buffer>,
    layer_rows: Vec<usize>,
    layer_types: Vec<LayerAttentionType>,
    layer_widths: Vec<usize>,
    seq_len: usize,
    tokens: Vec<CacheToken>,
    memory_bytes: usize,
}

impl<B: Backend> std::fmt::Debug for Gemma4KvSnapshot<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4KvSnapshot")
            .field("layers", &self.k.len())
            .field("seq_len", &self.seq_len)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> Gemma4KvSnapshot<B> {
    /// Logical prefix token length captured in this snapshot.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Exact logical [`CacheToken`] sequence captured in this snapshot.
    #[must_use]
    pub fn tokens(&self) -> &[CacheToken] {
        &self.tokens
    }

    /// Total GPU device bytes occupied by this immutable snapshot.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }
}

impl<B: Gemma4Backend> Gemma4Backbone<B> {
    /// Executes one multi-token speculative verification pass over `[cur_tok, drafts[0..K]]`
    /// (`1 <= K <= MAX_GEMMA4_SPEC_DRAFTS`) in a single batched forward pass, runs exact lossless
    /// greedy or rejection sampling via [`tensa_ops::verify_draft_tokens_full_logits`], and rolls
    /// `kv` back in O(1) to the exact accepted prefix `[cur_tok, drafts[0..accepted]]`.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid draft length, KV capacity overflow, non-finite logits,
    /// or GPU execution failures.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn verify_speculative_step(
        &self,
        kv: &mut KvCache<B>,
        cur_tok: u32,
        drafts: &[u32],
        mode: SpeculativeSamplingMode,
        rng: &mut SpeculativeRng,
    ) -> Result<SpeculativeVerifyOutcome> {
        if drafts.is_empty() || drafts.len() > MAX_GEMMA4_SPEC_DRAFTS {
            return Err(Gemma4Error::InvalidRequest(format!(
                "speculative draft count {} must be in 1..={MAX_GEMMA4_SPEC_DRAFTS}",
                drafts.len()
            )));
        }

        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let vocab = tc.vocab_size;
        let m = drafts.len() + 1;
        let base_pos = kv.seq_len();
        let final_pos = base_pos
            .checked_add(m)
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        kv.ensure_full_capacity(dev, &self.kernels, final_pos)?;

        let vocab_max = u32::try_from(vocab.saturating_sub(1)).unwrap_or(0);
        let mut verify_ids = Vec::with_capacity(m);
        verify_ids.push(cur_tok.min(vocab_max));
        for &tok in drafts {
            verify_ids.push(tok.min(vocab_max));
        }
        let verify_cache_tokens: Vec<CacheToken> =
            verify_ids.iter().copied().map(CacheToken::Text).collect();

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, final_pos)?;
        if sc.batch_readout.is_none() {
            sc.batch_readout = Some(BatchReadoutScratch::allocate(dev, tc)?);
        }

        let BackboneScratch {
            rope,
            chunk: ts,
            readout,
            batch_readout,
            ..
        } = &mut *sc;
        let Some(br) = batch_readout.as_mut() else {
            return Err(Gemma4Error::Config(
                "batch readout scratch unavailable".to_owned(),
            ));
        };

        dev.write_device_slice(&mut br.ids_host, &verify_ids)?;

        let lm_head = self.weights.readout_weight();
        let mut batch = dev.begin_batch()?;
        self.kernels.embed_weight_scaled(
            &mut batch,
            br.ids_host.slice(0, m * 4)?,
            &self.weights.embed_tokens,
            ts.hidden.view(),
            m as u32,
            d as u32,
            vocab as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        self.encode_ple_and_layers_inner(
            &mut batch,
            rope,
            ts,
            readout,
            kv,
            Some(br.ids_host.slice(0, m * 4)?),
            false,
            m,
            base_pos,
            true,
            Some(br.final_norm.slice(0, m * d * 2)?),
        )?;

        self.kernels.linear_weight_fwd(
            &mut batch,
            br.final_norm.slice(0, m * d * 2)?,
            lm_head,
            br.logits.slice(0, m * vocab * 2)?,
            m as u32,
            vocab as u32,
            d as u32,
        )?;
        batch.commit_and_wait()?;

        let mut raw_logits = vec![0_u8; m * vocab * 2];
        dev.read_device_bytes_at(&br.logits, 0, &mut raw_logits)?;
        drop(sc);

        let softcap = if tc.final_logit_softcapping.is_finite() && tc.final_logit_softcapping > 0.0
        {
            tc.final_logit_softcapping
        } else {
            0.0
        };
        let mut logits_f32 = Vec::with_capacity(m * vocab);
        for &pair in raw_logits.as_chunks::<2>().0 {
            let mut v = bf16::from_le_bytes(pair).to_f32();
            if softcap > 0.0 && v.is_finite() {
                v = softcap * (v / softcap).tanh();
            }
            logits_f32.push(v);
        }

        let outcome =
            tensa_ops::verify_draft_tokens_full_logits(drafts, &logits_f32, vocab, mode, rng)
                .map_err(|err| Gemma4Error::InvalidRequest(err.to_string()))?;

        // Commit all `M` tokens, then rollback via `KvCache::truncate` to the exact accepted
        // prefix `[cur_tok, drafts[0..accepted]]` so sliding-window ring bounds are explicitly
        // validated and zero rejected positions remain live.
        kv.commit_tokens(&verify_cache_tokens);
        let accepted_seq_len = base_pos + outcome.committed_input_len();
        if matches!(
            kv.truncate(accepted_seq_len),
            TruncateOutcome::NeedsRecompute { .. }
        ) {
            return Err(Gemma4Error::InvalidRequest(
                "speculative KV rollback exceeded sliding-window ring headroom".to_owned(),
            ));
        }

        Ok(outcome)
    }

    /// Captures an immutable GPU-resident snapshot of `kv` at logical prefix length `prefix_len`
    /// (`1 <= prefix_len <= kv.seq_len()`) in a single D2D GPU batch.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error::InvalidRequest`] if `prefix_len` is out of bounds or if
    /// sliding-window rows for `prefix_len` were already overwritten in the ring buffer.
    #[allow(clippy::cast_possible_truncation)]
    pub fn snapshot_kv_prefix(
        &self,
        kv: &KvCache<B>,
        prefix_len: usize,
    ) -> Result<Gemma4KvSnapshot<B>> {
        if prefix_len == 0 || prefix_len > kv.seq_len() {
            return Err(Gemma4Error::InvalidRequest(format!(
                "invalid KV snapshot prefix_len={prefix_len} for seq_len={}",
                kv.seq_len()
            )));
        }
        if kv.has_sliding && kv.seq_len() > kv.ring_capacity() && prefix_len < kv.seq_len() {
            return Err(Gemma4Error::InvalidRequest(format!(
                "cannot snapshot interior prefix_len={prefix_len} after sliding ring wrap \
                 (seq_len={}, ring_capacity={})",
                kv.seq_len(),
                kv.ring_capacity()
            )));
        }

        let dev = self.dev.as_ref();
        let num_layers = kv.k.len();
        let mut k_bufs = Vec::with_capacity(num_layers);
        let mut v_bufs = Vec::with_capacity(num_layers);
        let mut layer_rows = Vec::with_capacity(num_layers);
        let mut memory_bytes = 0_usize;

        let mut batch = dev.begin_batch()?;
        for l in 0..num_layers {
            let width = kv.layer_widths[l];
            let rows = match kv.layer_types[l] {
                LayerAttentionType::FullAttention => prefix_len,
                LayerAttentionType::SlidingAttention => prefix_len.min(kv.ring_capacity()),
            };
            let bytes = rows
                .checked_mul(width)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| Gemma4Error::InvalidRequest("KV snapshot byte overflow".into()))?
                .max(64);
            let k_dst = dev.alloc_buffer(bytes, Placement::Device)?;
            let v_dst = dev.alloc_buffer(bytes, Placement::Device)?;
            if rows > 0 {
                self.kernels.scatter_rows(
                    &mut batch,
                    kv.k[l].slice(0, bytes)?,
                    k_dst.view(),
                    rows as u32,
                    width as u32,
                    0,
                )?;
                self.kernels.scatter_rows(
                    &mut batch,
                    kv.v[l].slice(0, bytes)?,
                    v_dst.view(),
                    rows as u32,
                    width as u32,
                    0,
                )?;
            }
            memory_bytes = memory_bytes.saturating_add(k_dst.len_bytes() + v_dst.len_bytes());
            k_bufs.push(k_dst);
            v_bufs.push(v_dst);
            layer_rows.push(rows);
        }
        batch.commit_and_wait()?;

        Ok(Gemma4KvSnapshot {
            k: k_bufs,
            v: v_bufs,
            layer_rows,
            layer_types: kv.layer_types.clone(),
            layer_widths: kv.layer_widths.clone(),
            seq_len: prefix_len,
            tokens: kv.tokens[..prefix_len].to_vec(),
            memory_bytes,
        })
    }

    /// Restores an immutable [`Gemma4KvSnapshot`] into `kv` in a single D2D GPU batch, replacing
    /// any previous contents of `kv` cleanly with zero cross-request leakage.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error::InvalidRequest`] if snapshot geometry or sequence capacity does not
    /// match `kv`, or propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn restore_kv_snapshot(
        &self,
        kv: &mut KvCache<B>,
        snap: &Gemma4KvSnapshot<B>,
    ) -> Result<()> {
        if snap.k.len() != kv.k.len()
            || snap.layer_types != kv.layer_types
            || snap.layer_widths != kv.layer_widths
        {
            return Err(Gemma4Error::InvalidRequest(
                "KV snapshot geometry does not match target KvCache".to_owned(),
            ));
        }
        let dev = self.dev.as_ref();
        kv.clear();
        kv.ensure_full_capacity(dev, &self.kernels, snap.seq_len)?;

        let mut batch = dev.begin_batch()?;
        for l in 0..snap.k.len() {
            let rows = snap.layer_rows[l];
            let width = snap.layer_widths[l];
            if rows > 0 {
                let bytes = rows
                    .checked_mul(width)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| Gemma4Error::InvalidRequest("KV restore byte overflow".into()))?
                    .max(64);
                self.kernels.scatter_rows(
                    &mut batch,
                    snap.k[l].slice(0, bytes)?,
                    kv.k[l].view(),
                    rows as u32,
                    width as u32,
                    0,
                )?;
                self.kernels.scatter_rows(
                    &mut batch,
                    snap.v[l].slice(0, bytes)?,
                    kv.v[l].view(),
                    rows as u32,
                    width as u32,
                    0,
                )?;
            }
        }
        batch.commit_and_wait()?;

        kv.seq_len = snap.seq_len;
        kv.tokens.clone_from(&snap.tokens);
        Ok(())
    }
}
