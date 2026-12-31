use tensa_qwen4_backend::{ArenaSlot, Backend, Placement, ScratchArena};

use super::GdnStateDtype;
use crate::engine::{
    config::TextConfig,
    error::{EngineError, Result},
};

/// Static activation slots carved inside ONE [`ScratchArena<B>`] for sequence lengths up to
/// `max_s`.
#[derive(Debug)]
pub struct Scratch<B: Backend> {
    /// Backing contiguous GPU arena (`Placement::Device`).
    pub arena: ScratchArena<B>,
    /// Maximum sequence length supported by this arena (`8` for decode/MTP, `256` for prefill).
    pub max_s: u32,
    /// Number of output logit rows provisioned in `logits` and `logits_f32` (`max_s` for
    /// decode/MTP/continuous-batching scratch, `1` for `last_only` prefill scratch).
    pub logits_rows: u32,
    /// Maximum QSA indexer block count supported in `idx_scores`.
    pub max_idx_blocks: u32,
    /// 4-stream HC residual state `[max_s, HC*D]` (BF16).
    pub h_stream: ArenaSlot,
    /// Alternate 4-stream HC residual state `[max_s, HC*D]` (BF16) for race-free ping-pong in
    /// fused `hc_inject_norm_down`.
    pub h_stream_alt: ArenaSlot,
    /// Grouped RMSNorm output `[max_s, HC*D]` (BF16).
    pub normed: ArenaSlot,
    /// HC down-projection `[max_s, lowrank + HC]` (BF16).
    pub hc_down: ArenaSlot,
    /// HC scaled SiLU `[max_s, lowrank]` (BF16).
    pub hc_w: ArenaSlot,
    /// HC up-projection `[max_s, HC*D]` (BF16).
    pub hc_up: ArenaSlot,
    /// Mixed block input `[max_s, D]` (BF16).
    pub mixed_in: ArenaSlot,
    /// Pending deferred inject weights `[max_s, HC]` (BF16).
    pub inject_a: ArenaSlot,
    /// Secondary inject weights ping-pong `[max_s, HC]` (BF16).
    pub inject_b: ArenaSlot,
    /// Block output (`[max_s, D]`, BF16) awaiting deferred inject into next HC norm.
    pub block_out: ArenaSlot,
    /// Persistent L2-hot FP32 MoE accumulator (`[max_s, D]`, FP32) emitted by split-queue Marlin
    /// MoE `atomicAdd` and consumed directly by `hc_inject_and_norm_f32` / `hc_inject_add_f32`
    /// without aliasing Overlay A (`normed`) or Overlay G (`logits`).
    pub moe_accum_f32: ArenaSlot,
    /// Fused `in_proj` output (`[max_s, max(12352, 10880)]`, BF16).
    pub in_proj_all: ArenaSlot,
    /// GDN/QSA `q` buffer (`[max_s, max(2048, 4096)]`, BF16).
    pub q_buf: ArenaSlot,
    /// GDN `k` buffer (`[max_s, 2048]`, BF16).
    pub k_buf: ArenaSlot,
    /// GDN `v` buffer (`[max_s, 4096]`, BF16).
    pub v_buf: ArenaSlot,
    /// GDN `g` buffer (`[max_s, 32]`, FP32).
    pub g_buf: ArenaSlot,
    /// GDN `beta` buffer (`[max_s, 32]`, FP32).
    pub beta_buf: ArenaSlot,
    /// GDN recurrence output `y` (`[max_s, 4096]`, BF16).
    pub gdn_y: ArenaSlot,
    /// GDN/QSA gated attention output before `out_proj`/`o_proj` (`[max_s, 4096]`, BF16).
    pub attn_gated: ArenaSlot,
    /// QSA sparse indexer block scores `[max_s, max_idx_blocks]` (FP32).
    pub idx_scores: ArenaSlot,
    /// QSA sparse indexer selected token indices `[max_s, (block_topk + 1) * r]` (I32).
    pub idx_tok_ids: ArenaSlot,
    /// MoE router logits `[max_s, 256]` (FP32).
    pub moe_logits: ArenaSlot,
    /// MoE top-k expert indices `[max_s, 8]` (I32).
    pub moe_top_idx: ArenaSlot,
    /// MoE top-k softmax weights `[max_s, 8]` (FP32).
    pub moe_top_w: ArenaSlot,
    /// Fused MoE `gate+up+SwiGLU` intermediate `[max_s, 8, 512]` (BF16).
    pub moe_inter: ArenaSlot,
    /// Expert-grouped MoE prefill bucket offsets `[E + 1]` (U32).
    pub moe_expert_offsets: ArenaSlot,
    /// Expert-grouped MoE prefill sorted slot indices `[max_s * top_k]` (U32).
    pub moe_sorted_slots: ArenaSlot,
    /// Expert-grouped MoE prefill per-slot weighted down-proj output `[max_s * top_k, D]` (BF16).
    pub moe_expert_out: ArenaSlot,
    /// Shared expert fused `gate_up` `[max_s, 1024]` (BF16).
    pub shared_gu: ArenaSlot,
    /// Shared expert SwiGLU act `[max_s, 512]` (BF16).
    pub shared_act: ArenaSlot,
    /// Shared expert output `[max_s, D]` (BF16).
    pub shared_out: ArenaSlot,
    /// Shared expert scalar gate logit `[max_s, 1]` (BF16).
    pub shared_gate: ArenaSlot,
    /// PLE n-gram embedding `[max_s, 2048]` (BF16).
    pub ple_emb: ArenaSlot,
    /// PLE key projection `[max_s, HC*D]` (BF16).
    pub ple_key: ArenaSlot,
    /// PLE value projection `[max_s, D]` (BF16).
    pub ple_val: ArenaSlot,
    /// PLE gated residual `[max_s, HC*D]` (BF16).
    pub ple_gated: ArenaSlot,
    /// PLE normalized conv input `[max_s, HC*D]` (BF16).
    pub ple_conv_in: ArenaSlot,
    /// MTP token embedding `[max_s, D]` (BF16).
    pub mtp_emb: ArenaSlot,
    /// MTP normed token embedding `[max_s, D]` (BF16).
    pub mtp_emb_norm: ArenaSlot,
    /// MTP projected embedding `[max_s, D]` (BF16).
    pub mtp_proj_emb: ArenaSlot,
    /// MTP normed 4-stream hidden `[max_s, HC*D]` (BF16).
    pub mtp_hid_norm: ArenaSlot,
    /// MTP projected hidden `[max_s, HC*D]` (BF16).
    pub mtp_proj_hid: ArenaSlot,
    /// Final `lm_head` BF16 logits `[max_s, vocab_size]` (BF16).
    pub logits: ArenaSlot,
    /// Optional preprocessed F32 logits `[max_s, active_vocab]` (FP32) for penalties/grammar mask.
    pub logits_f32: ArenaSlot,
    /// Persistent tiny dummy sink for unused sampling probabilities (never aliases `logits`).
    pub sample_probs_dummy: ArenaSlot,
}

impl<B: Backend> Scratch<B> {
    /// Allocates ONE static [`ScratchArena<B>`] covering all intermediate activations for
    /// `1..=max_s` and contexts up to `max_ctx` (sizing QSA sparse indexer score scratch cleanly).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(ctx: &B, cfg: &TextConfig, max_s: u32) -> Result<Self> {
        Self::with_max_ctx_and_vocab(ctx, cfg, max_s, 16_384, cfg.vocab_size)
    }

    /// Allocates ONE static [`ScratchArena<B>`] sized explicitly for `(max_s, max_ctx)`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn with_max_ctx(ctx: &B, cfg: &TextConfig, max_s: u32, max_ctx: u32) -> Result<Self> {
        Self::with_max_ctx_and_vocab(ctx, cfg, max_s, max_ctx, cfg.vocab_size)
    }

    /// Allocates ONE overlaid `PrivateUntracked` [`ScratchArena<B>`] sized explicitly for
    /// `(max_s, max_ctx, active_vocab)` (`clade:RFC-69`):
    /// - Persistent slots (`h_stream`, `block_out`, `mixed_in`, `inject_a/b`, `sample_probs_dummy`)
    ///   never alias anything.
    /// - Mutually exclusive stage overlays (HC, GDN, QSA, MoE, PLE, MTP, Logits) reuse the same GPU
    ///   memory, cutting `S=512` scratch from ~172 MiB to ~47 MiB (SLC-resident!).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn with_max_ctx_and_vocab(
        ctx: &B,
        cfg: &TextConfig,
        max_s: u32,
        max_ctx: u32,
        active_vocab: u32,
    ) -> Result<Self> {
        Self::with_layout(ctx, cfg, max_s, max_ctx, active_vocab, max_s <= 8)
    }

    /// Allocates ONE overlaid `PrivateUntracked` [`ScratchArena<B>`] for iteration-level
    /// continuous-batching decode up to `max_batch` concurrent requests, provisioning full
    /// `[max_batch, active_vocab]` BF16 and F32 logit overlays so all slots are projected and
    /// sampled in parallel.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn for_batched_decode(
        ctx: &B,
        cfg: &TextConfig,
        max_batch: u32,
        max_ctx: u32,
        active_vocab: u32,
    ) -> Result<Self> {
        Self::with_layout(ctx, cfg, max_batch.max(1), max_ctx, active_vocab, true)
    }

    fn with_layout(
        ctx: &B,
        cfg: &TextConfig,
        max_s: u32,
        max_ctx: u32,
        active_vocab: u32,
        all_logits_rows: bool,
    ) -> Result<Self> {
        #[inline]
        const fn align256(n: usize) -> usize {
            let x = if n < 16 { 16 } else { n };
            (x + 255) & !255
        }

        let s = max_s as usize;
        let d = cfg.hidden_size as usize;
        let hc = cfg.hc_count as usize;
        let lr = cfg.hc_lowrank_dim as usize;
        let gdn_conv = ((2 * cfg.linear_num_key_heads + cfg.linear_num_value_heads)
            * cfg.linear_key_head_dim) as usize;
        let gdn_v = (cfg.linear_num_value_heads * cfg.linear_value_head_dim) as usize;
        let gdn_stride = gdn_conv + gdn_v + 2 * (cfg.linear_num_value_heads as usize);
        let qsa_q = (cfg.num_attention_heads * cfg.head_dim) as usize;
        let qsa_kv = (cfg.num_key_value_heads * cfg.head_dim) as usize;
        let idx_dim = ((cfg.indexer_n_heads + 1) * cfg.indexer_head_dim) as usize;
        let qsa_stride = 2 * qsa_q + 2 * qsa_kv + idx_dim;
        let max_in_stride = gdn_stride.max(qsa_stride);
        let vocab = active_vocab.max(1) as usize;
        let r = cfg.indexer_compress_ratio.max(1);
        let max_idx_blocks = (max_ctx / r).max(1024) + 16;
        let idx_tok_cols = ((cfg.indexer_budget / r) + 1) * r;

        let logits_rows = if all_logits_rows { s } else { 1 };
        let logits_rows_u32 = if all_logits_rows { max_s } else { 1 };
        let logits_bf16_bytes = logits_rows * vocab * 2;
        let logits_f32_bytes = logits_rows * vocab * 4;
        let moe_grouped_out_bytes = (s * (cfg.num_experts_per_tok as usize) * d * 2).max(256);
        let moe_offsets_bytes = ((cfg.num_experts as usize) * 2 + 2) * 4;
        let moe_slots_bytes = (s * (cfg.num_experts_per_tok as usize) * 4).max(256);

        // Compute exact worst-case size across Persistent + max(Overlay A..G).
        let sz_persist = align256(s * hc * d * 2) * 2
            + align256(s * d * 2)
            + align256(s * d * 2)
            + align256(s * d * 4)
            + align256(s * hc * 2) * 2
            + align256(s.max(8) * 4);
        let sz_hc = align256(s * hc * d * 2)
            + align256(s * (lr + hc) * 2)
            + align256(s * lr * 2)
            + align256(s * hc * d * 2);
        let sz_seq = align256(s * max_in_stride * 2)
            + align256(s * qsa_q.max(gdn_v) * 2)
            + align256(s * gdn_v * 2)
            + align256(s * qsa_q.max(gdn_v) * 2)
            + (align256(s * gdn_v * 2)
                + align256(s * (cfg.linear_num_value_heads as usize) * 4) * 2
                + align256(s * gdn_v * 2))
            .max(
                align256(s * (max_idx_blocks as usize) * 4)
                    + align256(s * (idx_tok_cols as usize) * 4),
            );
        let sz_moe = align256(s * (cfg.num_experts as usize) * 4)
            + align256(s * (cfg.num_experts_per_tok as usize) * 4) * 2
            + align256(
                s * (cfg.num_experts_per_tok as usize) * (cfg.moe_intermediate_size as usize) * 2,
            )
            + align256(moe_offsets_bytes)
            + align256(moe_slots_bytes)
            + align256(moe_grouped_out_bytes)
            + align256(s * 2 * (cfg.shared_expert_intermediate_size as usize) * 2)
            + align256(s * (cfg.shared_expert_intermediate_size as usize) * 2)
            + align256(s * d * 2)
            + align256(s * 2);
        let sz_ple = align256(s * d * 2) * 2 + align256(s * hc * d * 2) * 3;
        let sz_mtp = align256(s * d * 2) * 3 + align256(s * hc * d * 2) * 2;
        let sz_logits = align256(logits_bf16_bytes) + align256(logits_f32_bytes);

        let est_bytes = sz_persist
            + sz_hc
                .max(sz_seq)
                .max(sz_moe)
                .max(sz_ple)
                .max(sz_mtp)
                .max(sz_logits)
            + 4096;

        let mut arena = ScratchArena::new(ctx, est_bytes, Placement::DeviceUntracked)?;

        // Persistent slots (live across phase boundaries; never aliased).
        let h_stream = arena.reserve(s * hc * d * 2)?;
        let h_stream_alt = arena.reserve(s * hc * d * 2)?;
        let mixed_in = arena.reserve(s * d * 2)?;
        let block_out = arena.reserve(s * d * 2)?;
        let moe_accum_f32 = arena.reserve(s * d * 4)?;
        let inject_a = arena.reserve(s * hc * 2)?;
        let inject_b = arena.reserve(s * hc * 2)?;
        let sample_probs_dummy = arena.reserve(s.max(8) * 4)?;
        let overlay_base = arena.checkpoint();

        // Overlay A: Hyper-Connections
        let normed = arena.reserve(s * hc * d * 2)?;
        let hc_down = arena.reserve(s * (lr + hc) * 2)?;
        let hc_w = arena.reserve(s * lr * 2)?;
        let hc_up = arena.reserve(s * hc * d * 2)?;

        // Overlay B/C: Sequence Mixer (GDN & QSA share `in_proj_all`, `q_buf`, `k_buf`,
        // `attn_gated`, then overlay GDN-only vs QSA-indexer-only slots).
        arena.rewind_to(overlay_base);
        let in_proj_all = arena.reserve(s * max_in_stride * 2)?;
        let q_buf = arena.reserve(s * qsa_q.max(gdn_v) * 2)?;
        let k_buf = arena.reserve(s * gdn_v * 2)?;
        let attn_gated = arena.reserve(s * qsa_q.max(gdn_v) * 2)?;
        let seq_sub_base = arena.checkpoint();
        // GDN-only sub-overlay
        let v_buf = arena.reserve(s * gdn_v * 2)?;
        let g_buf = arena.reserve(s * (cfg.linear_num_value_heads as usize) * 4)?;
        let beta_buf = arena.reserve(s * (cfg.linear_num_value_heads as usize) * 4)?;
        let gdn_y = arena.reserve(s * gdn_v * 2)?;
        // QSA-indexer-only sub-overlay
        arena.rewind_to(seq_sub_base);
        let idx_scores = arena.reserve(s * (max_idx_blocks as usize) * 4)?;
        let idx_tok_ids = arena.reserve(s * (idx_tok_cols as usize) * 4)?;

        // Overlay D: MoE + Shared Expert
        arena.rewind_to(overlay_base);
        let moe_logits = arena.reserve(s * (cfg.num_experts as usize) * 4)?;
        let moe_top_idx = arena.reserve(s * (cfg.num_experts_per_tok as usize) * 4)?;
        let moe_top_w = arena.reserve(s * (cfg.num_experts_per_tok as usize) * 4)?;
        let moe_inter = arena.reserve(
            s * (cfg.num_experts_per_tok as usize) * (cfg.moe_intermediate_size as usize) * 2,
        )?;
        let moe_expert_offsets = arena.reserve(moe_offsets_bytes)?;
        let moe_sorted_slots = arena.reserve(moe_slots_bytes)?;
        let moe_expert_out = arena.reserve(moe_grouped_out_bytes)?;
        let shared_gu =
            arena.reserve(s * 2 * (cfg.shared_expert_intermediate_size as usize) * 2)?;
        let shared_act = arena.reserve(s * (cfg.shared_expert_intermediate_size as usize) * 2)?;
        let shared_out = arena.reserve(s * d * 2)?;
        let shared_gate = arena.reserve(s * 2)?;

        // Overlay E: Layer-1 PLE
        arena.rewind_to(overlay_base);
        let ple_emb = arena.reserve(s * d * 2)?;
        let ple_key = arena.reserve(s * hc * d * 2)?;
        let ple_val = arena.reserve(s * d * 2)?;
        let ple_gated = arena.reserve(s * hc * d * 2)?;
        let ple_conv_in = arena.reserve(s * hc * d * 2)?;

        // Overlay F: Lightning MTP pre-layer projections
        arena.rewind_to(overlay_base);
        let mtp_emb = arena.reserve(s * d * 2)?;
        let mtp_emb_norm = arena.reserve(s * d * 2)?;
        let mtp_proj_emb = arena.reserve(s * d * 2)?;
        let mtp_hid_norm = arena.reserve(s * hc * d * 2)?;
        let mtp_proj_hid = arena.reserve(s * hc * d * 2)?;

        // Overlay G: Output logits & sampling scratch
        arena.rewind_to(overlay_base);
        let logits = arena.reserve(logits_bf16_bytes)?;
        let logits_f32 = arena.reserve(logits_f32_bytes)?;

        Ok(Self {
            arena,
            max_s,
            logits_rows: logits_rows_u32,
            max_idx_blocks,
            h_stream,
            h_stream_alt,
            normed,
            hc_down,
            hc_w,
            hc_up,
            mixed_in,
            inject_a,
            inject_b,
            block_out,
            moe_accum_f32,
            in_proj_all,
            q_buf,
            k_buf,
            v_buf,
            g_buf,
            beta_buf,
            gdn_y,
            attn_gated,
            idx_scores,
            idx_tok_ids,
            moe_logits,
            moe_top_idx,
            moe_top_w,
            moe_inter,
            moe_expert_offsets,
            moe_sorted_slots,
            moe_expert_out,
            shared_gu,
            shared_act,
            shared_out,
            shared_gate,
            ple_emb,
            ple_key,
            ple_val,
            ple_gated,
            ple_conv_in,
            mtp_emb,
            mtp_emb_norm,
            mtp_proj_emb,
            mtp_hid_norm,
            mtp_proj_hid,
            logits,
            logits_f32,
            sample_probs_dummy,
        })
    }
}

/// Per-layer verify rollback trace for one DeltaNet layer during speculative verification
/// (`M = K + 1 <= 8` tokens).
#[derive(Debug)]
pub struct GdnLayerVerifyTrace<B: Backend> {
    /// Saved fused `in_proj` `[max_m, in_stride]` (BF16) for exact Conv1d rollback.
    pub in_proj: B::Buffer,
    /// Saved L2-normed `q` `[max_m, HK * D]` (BF16).
    pub q: B::Buffer,
    /// Saved L2-normed `k` `[max_m, HK * D]` (BF16).
    pub k: B::Buffer,
    /// Saved `v` `[max_m, HV * D]` (BF16).
    pub v: B::Buffer,
    /// Saved decay `g` `[max_m, HV]` (FP32).
    pub g: B::Buffer,
    /// Saved update gate `beta` `[max_m, HV]` (FP32).
    pub beta: B::Buffer,
    /// Staging FP32 recurrent matrix `[Hv, Dv, Dk]` written during speculative verify:
    /// swapped into [`LayerCache::DeltaNet::recurrent_state`] in O(1) on full accept, or
    /// discarded on partial accept while the cache retains its untouched pre-verify state!
    pub rec_next: B::Buffer,
}

/// Reusable GPU verify-trace + DeltaNet staging buffers (~78 MiB total, allocated once per active
/// speculative generation instead of duplicating 60 MiB per cached session) enabling **0.00 ms**
/// full-accept handle swap and **0.00 ms** concurrent deferred partial rollback (`clade:RFC-69`)!
#[derive(Debug)]
pub struct VerifyTrace<B: Backend> {
    /// Per-layer DeltaNet trace slots (indexed by `layer_idx`, `Some` for DeltaNet layers).
    pub gdn: Vec<Option<GdnLayerVerifyTrace<B>>>,
    /// Per-layer QSA raw indexer key capture `[max_m, idx_hd]` (BF16, indexed by `layer_idx`,
    /// `Some` for QSA layers) used by equal-width tree verification (`clade:DES-476` P3) so
    /// `pending_k` and `block_keys` are updated strictly along the accepted root-to-node path.
    pub qsa_idx_k: Vec<Option<B::Buffer>>,
    /// Saved PLE `conv_in` `[max_m, HC * D]` (BF16) for Layer-1 PLE rollback.
    pub ple_conv_in: B::Buffer,
    /// Dedicated `y` scratch `[max_m, HV * Dv]` (BF16) for deferred DeltaNet partial rollback so
    /// rollback runs 100% disjoint from `Scratch` (concurrent with MTP drafting!).
    pub y_scratch: B::Buffer,
    /// Maximum verify width `M = K + 1`.
    pub max_m: u32,
    /// Storage precision of `gdn[..].rec_next`.
    pub gdn_state_dtype: GdnStateDtype,
}

impl<B: Backend> VerifyTrace<B> {
    /// Allocates reusable GPU verify-trace buffers for speculative depth up to `max_m = K + 1`
    /// using default FP32 GDN recurrent state storage.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(ctx: &B, cfg: &TextConfig, max_m: u32) -> Result<Self> {
        Self::new_with_gdn_dtype(ctx, cfg, max_m, GdnStateDtype::Fp32)
    }

    /// Allocates reusable GPU verify-trace buffers with an explicit [`GdnStateDtype`].
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_with_gdn_dtype(
        ctx: &B,
        cfg: &TextConfig,
        max_m: u32,
        gdn_state_dtype: GdnStateDtype,
    ) -> Result<Self> {
        let overflow = || EngineError::InvalidConfig("VerifyTrace buffer size overflow".to_owned());
        let checked_bytes = |dims: &[usize]| -> Result<usize> {
            dims.iter()
                .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(overflow)
        };
        let m = max_m as usize;
        let hk = cfg.linear_num_key_heads as usize;
        let hv = cfg.linear_num_value_heads as usize;
        let kd = cfg.linear_key_head_dim as usize;
        let vd = cfg.linear_value_head_dim as usize;
        let conv_dim = hk
            .checked_mul(2)
            .and_then(|v| v.checked_add(hv))
            .and_then(|v| v.checked_mul(kd))
            .ok_or_else(overflow)?;
        let hv_vd = hv.checked_mul(vd).ok_or_else(overflow)?;
        let two_hv = hv.checked_mul(2).ok_or_else(overflow)?;
        let in_stride = conv_dim
            .checked_add(hv_vd)
            .and_then(|v| v.checked_add(two_hv))
            .ok_or_else(overflow)?;
        let _ = hv_vd.checked_mul(kd).ok_or_else(overflow)?;
        let hc_d = (cfg.hc_count as usize)
            .checked_mul(cfg.hidden_size as usize)
            .ok_or_else(overflow)?;

        let in_proj_bytes = checked_bytes(&[m, in_stride, 2])?;
        let qk_bytes = checked_bytes(&[m, hk, kd, 2])?;
        let v_bytes = checked_bytes(&[m, hv_vd, 2])?;
        let g_beta_bytes = checked_bytes(&[m, hv, 4])?;
        let rec_bytes = gdn_state_dtype
            .state_bytes(
                cfg.linear_num_value_heads as usize,
                cfg.linear_value_head_dim as usize,
                cfg.linear_key_head_dim as usize,
            )
            .ok_or_else(|| {
                EngineError::InvalidInput("verify trace GDN recurrent state overflow".to_owned())
            })?;
        let ple_conv_bytes = checked_bytes(&[m, hc_d, 2])?;
        let idx_k_bytes = checked_bytes(&[m, cfg.indexer_head_dim as usize, 2])?.max(16);

        let mut gdn = Vec::with_capacity(cfg.num_hidden_layers);
        let mut qsa_idx_k = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(i) {
                gdn.push(None);
                qsa_idx_k.push(Some(
                    ctx.alloc_buffer(idx_k_bytes, Placement::DeviceUntracked)?,
                ));
            } else {
                qsa_idx_k.push(None);
                gdn.push(Some(GdnLayerVerifyTrace {
                    in_proj: ctx.alloc_buffer(in_proj_bytes, Placement::DeviceUntracked)?,
                    q: ctx.alloc_buffer(qk_bytes, Placement::DeviceUntracked)?,
                    k: ctx.alloc_buffer(qk_bytes, Placement::DeviceUntracked)?,
                    v: ctx.alloc_buffer(v_bytes, Placement::DeviceUntracked)?,
                    g: ctx.alloc_buffer(g_beta_bytes, Placement::DeviceUntracked)?,
                    beta: ctx.alloc_buffer(g_beta_bytes, Placement::DeviceUntracked)?,
                    rec_next: ctx.alloc_buffer(rec_bytes, Placement::DeviceUntracked)?,
                }));
            }
        }
        let ple_conv_in = ctx.alloc_buffer(ple_conv_bytes, Placement::DeviceUntracked)?;
        let y_scratch = ctx.alloc_buffer(v_bytes, Placement::DeviceUntracked)?;
        Ok(Self {
            gdn,
            qsa_idx_k,
            ple_conv_in,
            y_scratch,
            max_m,
            gdn_state_dtype,
        })
    }
}
