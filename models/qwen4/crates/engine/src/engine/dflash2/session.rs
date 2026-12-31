use tensa_qwen4_backend::Backend;

use super::{DFLASH2_MAX_BLOCK, DFlash2DepthModel, config::DFlash2KvRing, quant::f32_to_bf16_bits};
use crate::engine::error::{EngineError, Result};

/// Reusable per-request DFlash2 KV ring buffers, scratch buffers, and adaptive depth state.
#[derive(Debug)]
pub struct DFlash2Session<B: Backend> {
    /// Per-layer sliding-window KV ring (RING8 INT8 default or BF16 via
    /// `TENSA_DFLASH2_RING=bf16`).
    pub(super) kv_ring: DFlash2KvRing<B>,
    /// Reusable GPU scratch buffers for one DFlash2 step (`<= 8` tokens).
    /// All intermediate activations stay in BF16 while residual `s_h` stays in FP32.
    pub(super) s_ctx_bf16: B::Buffer,
    pub(super) s_h_ctx_bf16: B::Buffer,
    pub(super) s_h: B::Buffer,
    pub(super) s_h_bf16: B::Buffer,
    pub(super) s_x_bf16: B::Buffer,
    pub(super) s_dyn_bf16: B::Buffer,
    pub(super) s_x_prep_bf16: B::Buffer,
    pub(super) s_q_bf16: B::Buffer,
    pub(super) s_pk_bf16: B::Buffer,
    pub(super) s_pv_bf16: B::Buffer,
    pub(super) s_attn_bf16: B::Buffer,
    pub(super) s_branch_bf16: B::Buffer,
    pub(super) s_gate_bf16: B::Buffer,
    pub(super) s_up_bf16: B::Buffer,
    pub(super) s_mlp_bf16: B::Buffer,
    pub(super) s_norm_bf16: B::Buffer,
    pub(super) s_proj_bf16: B::Buffer,
    pub(super) s_logits_bf16: B::Buffer,
    pub(super) s_tail_logits_bf16: B::Buffer,
    pub(super) s_topk_tiles: B::Buffer,
    pub(super) s_topk_out: B::Buffer,
    /// Single-sync GPU selector outputs (`out_verify_ids` scratch for standalone `propose`,
    /// `draft_ids`, sparse `q` distribution `draft_dist[drafts * DFLASH2_SPARSE_M]`, and `probs`).
    pub(super) s_verify_ids: B::Buffer,
    pub(crate) s_draft_ids: B::Buffer,
    pub(crate) s_draft_dist: B::Buffer,
    pub(crate) s_probs: B::Buffer,
    /// Full selector lattice outputs (`cand_ids[8 * 16]` + `logprobs[8 * 16 * 16]`) for best-first
    /// equal-width `W <= 8` draft trees (`clade:DES-476` P3).
    pub(super) s_lattice_ids: B::Buffer,
    pub(super) s_lattice_lps: B::Buffer,
    /// Pre-filled reusable host staging buffers (`rows 1..8` pre-populated with `mask_embedding`)
    /// eliminating per-cycle 96 KiB allocations & BF16 conversions (`clade:DES-477` V4-P2).
    pub(super) host_h_f32: Vec<f32>,
    pub(super) host_h_bf16: Vec<u16>,
    pub(super) host_cand_ids: Vec<u32>,
    pub(super) host_logprobs: Vec<f32>,
    /// Number of target context tokens already ingested into `kv_ring`.
    pub(super) fed: usize,
    /// Pending captured target feature rows (`[n_pending * concat_dim]` raw BF16 bits).
    pub(super) pending: Vec<u16>,
    pub(super) concat_dim: usize,
    pub(super) window: usize,
    /// Adaptive BPE vocabulary subset tracker.
    pub(super) seen_max_regular: u32,
    pub(super) tail_start: u32,
    /// Online renewal-reward depth estimator.
    pub depth_model: DFlash2DepthModel,
    pub(super) sharp: f32,
    pub(super) est_draft_ms: f32,
    pub(super) ema_chosen: f32,
    pub(super) full_accept_streak: u8,
    pub(super) last_probs: [f32; DFLASH2_MAX_BLOCK],
    pub(super) last_tree_lps: [f32; DFLASH2_MAX_BLOCK],
    pub(super) last_was_tree: bool,
    pub(super) last_proposed: usize,
}

impl<B: Backend> DFlash2Session<B> {
    /// Resets session state for a fresh request while reusing all allocated GPU buffers.
    pub fn reset(&mut self) {
        self.fed = 0;
        self.pending.clear();
        self.seen_max_regular = 0;
        self.full_accept_streak = 0;
        self.last_proposed = 0;
    }

    /// Number of target tokens already ingested plus buffered pending rows.
    #[must_use]
    pub fn fed_and_pending(&self) -> usize {
        self.fed + self.pending.len() / self.concat_dim.max(1)
    }

    /// Appends committed target captured feature rows (`[rows * concat_dim]` raw BF16 bits).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `flat_bf16.len()` is not a multiple of
    /// `concat_dim`.
    pub fn push_captured_bf16(&mut self, flat_bf16: &[u16]) -> Result<()> {
        if self.concat_dim == 0 || !flat_bf16.len().is_multiple_of(self.concat_dim) {
            return Err(EngineError::InvalidInput(format!(
                "DFlash2 captured bf16 len {} not divisible by concat_dim {}",
                flat_bf16.len(),
                self.concat_dim
            )));
        }
        self.pending.extend_from_slice(flat_bf16);
        let keep_ctx = self.window.saturating_sub(1);
        let pending_rows = self.pending.len() / self.concat_dim;
        if pending_rows > keep_ctx {
            let drop_rows = pending_rows - keep_ctx;
            self.pending.drain(..drop_rows * self.concat_dim);
            self.fed += drop_rows;
        }
        Ok(())
    }

    /// Appends committed target captured feature rows (`[rows * concat_dim]` FP32), converting
    /// to BF16 bits on ingest.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `flat_rows.len()` is not a multiple of
    /// `concat_dim`.
    pub fn push_captured_flat(&mut self, flat_rows: &[f32]) -> Result<()> {
        let bf16_bits: Vec<u16> = flat_rows.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        self.push_captured_bf16(&bf16_bits)
    }

    /// Advances the logical position counter for prompt prefix tokens dropped outside DFlash2's
    /// sliding window during long-context prefill.
    pub fn skip_context(&mut self, rows: usize) {
        self.fed += rows;
    }

    /// Observes prompt tokens using the 92nd-percentile regular token ID so an isolated chat
    /// template marker does not widen the BPE prefix tier on Latin/code prompts, while non-Latin
    /// prompts widen immediately.
    pub fn observe_prompt_tokens(&mut self, tokens: &[u32]) {
        let mut regs: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|&id| id < self.tail_start)
            .collect();
        if regs.is_empty() {
            return;
        }
        regs.sort_unstable();
        let idx = (regs.len().saturating_sub(1) * 92) / 100;
        let p92 = regs[idx];
        if p92 > self.seen_max_regular {
            self.seen_max_regular = p92;
        }
    }

    /// Updates observed token IDs for lossless self-adapting BPE vocabulary subsetting.
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            if tok < self.tail_start && tok > self.seen_max_regular {
                self.seen_max_regular = tok;
            }
        }
    }

    /// Feeds target verification telemetry into the online depth model & sharpness calibrator.
    pub fn observe_verify(&mut self, verified: usize, accepted: usize, verify_ms: f32) {
        self.depth_model
            .observe_verify(verified, accepted, verify_ms);
        let m = verified.min(self.last_proposed).min(DFLASH2_MAX_BLOCK);
        if m == 0 {
            return;
        }
        // Online cumulative acceptance sharpness calibration (matching Dinkelbach E[accepted]
        // for both chains and branching trees!).
        let mut pred = 0.0_f32;
        if self.last_was_tree {
            for &lp in &self.last_tree_lps[..m] {
                pred += (lp * self.sharp).exp().clamp(0.0, 1.0);
            }
        } else {
            let mut cum = 1.0_f32;
            for &p in &self.last_probs[..m] {
                cum *= p.clamp(1e-6, 1.0).powf(self.sharp);
                pred += cum;
            }
        }
        let err = (pred - (accepted as f32)) / ((m as f32) + 1.0);
        self.sharp = (self.sharp * (0.35 * err).exp()).clamp(0.5, 2.5);
        if verified > 0 && accepted == verified {
            self.ema_chosen = self.ema_chosen.max((verified + 2) as f32);
            self.full_accept_streak = 2;
        }
    }
}
