//! Pre-allocated GPU hybrid state cache, speculative verify rollback trace, and static
//! [`ScratchArena<B>`] layout (`clade:DES-398` Phases M2 + M3).
//!
//! Zero per-token GPU allocations: every intermediate activation across all 40 decoder layers +
//! Lightning MTP head maps to a compile-time-known 256-byte-aligned [`ArenaSlot`], and every
//! recurrent/conv/KV/indexer state lives in pre-allocated `Placement::Device` GPU buffers.

use tensa_qwen4_backend::{
    ArenaSlot, Backend, CommandList, DeviceBuffer, DeviceKind, Placement, QsaKvQ8Params,
    Qwen4Kernels, ScratchArena,
};

use crate::engine::{
    config::TextConfig,
    error::{EngineError, Result},
    nvme_store::{NvmeColdStore, default_spill_dir},
    paged_kv::{PageTable, PagedKvConfig, QsaKvMode, q4_page_bytes},
};

/// Maximum tokens written in a single paged QSA step (`4096 * 4 B = 16 KiB` per layer).
pub const MAX_PAGED_WRITE_SLOTS: usize = 4096;

/// Storage precision for Gated DeltaNet recurrent states `[Hv, Dv, Dk]`.
///
/// Recurrence math always runs in FP32 registers:
/// - `Fp32`: lossless FP32 storage (`4 bytes/elem`, `60 MiB/session`).
/// - `Fp16`: half-bandwidth FP16 storage (`2 bytes/elem`, `30 MiB/session`, CUDA SM80+).
/// - `Int8PerRow`: quarter-bandwidth per-`[Hv, Dv]`-row INT8 storage with inline trailing FP16
///   scales (`1.0156 bytes/elem`, `15.23 MiB/session`, Metal 4 & CUDA SM80+, `clade:RFC-129` M0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GdnStateDtype {
    /// Lossless FP32 storage (`4 bytes/elem`, default).
    #[default]
    Fp32,
    /// Opt-in FP16 storage with FP32 register accumulation (`2 bytes/elem`, CUDA SM80+).
    Fp16,
    /// Opt-in Per-Row INT8 storage with inline trailing FP16 row scales (`clade:RFC-129` M0).
    Int8PerRow,
}

impl GdnStateDtype {
    /// Parses `TENSA_GDN_STATE_DTYPE` strings (`"fp32"`, `"fp16"`, `"int8"`, `"int8_per_row"`).
    #[must_use]
    pub fn from_env_str(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("fp32") {
            Some(Self::Fp32)
        } else if s.eq_ignore_ascii_case("fp16") {
            Some(Self::Fp16)
        } else if s.eq_ignore_ascii_case("int8") || s.eq_ignore_ascii_case("int8_per_row") {
            Some(Self::Int8PerRow)
        } else {
            None
        }
    }

    /// Total byte size of ONE GDN layer recurrent state buffer `[hv, dv, dk]`.
    #[must_use]
    pub const fn state_bytes(self, hv: usize, dv: usize, dk: usize) -> Option<usize> {
        let Some(rows) = hv.checked_mul(dv) else {
            return None;
        };
        match self {
            Self::Fp32 => match rows.checked_mul(dk) {
                Some(elems) => elems.checked_mul(4),
                None => None,
            },
            Self::Fp16 => match rows.checked_mul(dk) {
                Some(elems) => elems.checked_mul(2),
                None => None,
            },
            Self::Int8PerRow => match dk.checked_add(2) {
                Some(row_bytes) => rows.checked_mul(row_bytes),
                None => None,
            },
        }
    }

    /// Returns `true` when recurrent states are stored in FP16.
    #[must_use]
    pub const fn is_fp16(self) -> bool {
        matches!(self, Self::Fp16)
    }

    /// Returns `true` when recurrent states are stored in Per-Row INT8.
    #[must_use]
    pub const fn is_int8(self) -> bool {
        matches!(self, Self::Int8PerRow)
    }

    /// Returns `true` for any compressed recurrent state (`Fp16` or `Int8PerRow`).
    #[must_use]
    pub const fn is_compact(self) -> bool {
        !matches!(self, Self::Fp32)
    }

    /// Compact kernel dispatch code (`0 = Fp32`, `1 = Fp16`, `2 = Int8PerRow`).
    #[must_use]
    pub const fn storage_mode(self) -> u8 {
        match self {
            Self::Fp32 => 0,
            Self::Fp16 => 1,
            Self::Int8PerRow => 2,
        }
    }
}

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

/// Per-layer native GPU state slot.
#[derive(Debug)]
pub enum LayerCache<B: Backend> {
    /// Gated DeltaNet single-copy FP32 recurrent state (halved from 120 -> 60 MiB/session via
    /// [`VerifyTrace::gdn`] staging!) + ping-pong conv1d state (+ optional Layer-1 PLE state).
    DeltaNet {
        /// Ping-pong causal conv1d state `[2]` of `[conv_k - 1, conv_dim]` (BF16).
        conv_state: [B::Buffer; 2],
        /// Active index (`0` or `1`) in `conv_state`.
        conv_active: usize,
        /// Single-copy FP32 recurrent matrix `[Hv, Dv, Dk]` (updated in-place during
        /// decode/prefill and swapped O(1) with `VerifyTrace::rec_next` on full MTP accept!).
        recurrent_state: B::Buffer,
        /// Optional PLE dilated conv state ping-pong `[2]` of `[(ple_k - 1) * ngram_size, HC*D]`.
        ple_conv_state: Option<[B::Buffer; 2]>,
        /// Optional PLE rolling n-gram token tail ping-pong `[2]` of `[ngram_size - 1]` (I32).
        ple_ngram_tail: Option<[B::Buffer; 2]>,
        /// Active ping-pong index (`0` or `1`) for PLE states.
        ple_active: usize,
    },
    /// QSA pre-allocated KV cache (`[HK, max_ctx, D]` BF16) + compact sparse `IndexerCache`.
    Qsa {
        /// Key cache `[HK, max_ctx, D]` (BF16).
        k_cache: B::Buffer,
        /// Value cache `[HK, max_ctx, D]` (BF16).
        v_cache: B::Buffer,
        /// Sparse indexer trailing partial keys `[r, idx_head_dim]` (BF16).
        pending_k: B::Buffer,
        /// Sparse indexer compressed block keys `[max_blocks, idx_head_dim]` (BF16).
        block_keys: B::Buffer,
        /// Maximum token capacity along time axis.
        max_ctx: u32,
        /// Number of valid KV tokens currently stored.
        offset: u32,
    },
    /// Frozen symmetric-INT8 compressed QSA KV snapshot stored inside `PrefixCache`
    /// (`clade:DES-477` V4-P3). Cuts KV RAM by `>= 2x` (plus trims `max_ctx - offset` slack);
    /// transparently GPU-dequantized into live BF16 `LayerCache::Qsa` on `clone_on_gpu`!
    QsaFrozenQ8 {
        /// Quantized key cache `[HK, offset, D]` (`i8`).
        k_i8: B::Buffer,
        /// Quantized value cache `[HK, offset, D]` (`i8`).
        v_i8: B::Buffer,
        /// Per-(head, token) symmetric FP32 key scales `[HK, offset]`.
        k_scales: B::Buffer,
        /// Per-(head, token) symmetric FP32 value scales `[HK, offset]`.
        v_scales: B::Buffer,
        /// Sparse indexer trailing partial keys `[r, idx_head_dim]` (BF16).
        pending_k: B::Buffer,
        /// Sparse indexer compressed block keys `[max_blocks, idx_head_dim]` (BF16).
        block_keys: B::Buffer,
        /// Original live `max_ctx` capacity before compression.
        orig_max_ctx: u32,
        /// Exact number of valid compressed KV tokens stored.
        offset: u32,
    },
    /// Paged QSA KV hot pool (`[HK, hot_tokens, D]` BF16) + compact sparse `IndexerCache` +
    /// host/GPU logical->physical page table (`clade:DES-458`, Phase 1).
    QsaPaged {
        /// Key hot-pool cache `[HK, hot_tokens, D]` (BF16).
        k_pool: B::Buffer,
        /// Value hot-pool cache `[HK, hot_tokens, D]` (BF16).
        v_pool: B::Buffer,
        /// Sparse indexer trailing partial keys `[r, idx_head_dim]` (BF16).
        pending_k: B::Buffer,
        /// Sparse indexer compressed block keys `[max_blocks, idx_head_dim]` (BF16).
        block_keys: B::Buffer,
        /// Reusable host-visible write-slot buffer `[MAX_PAGED_WRITE_SLOTS]` (`u32`).
        dst_slots_buf: B::Buffer,
        /// Reusable host-visible logical->physical page map `[num_logical_pages]` (`i32`).
        page_table_buf: B::Buffer,
        /// Host-side page table, clock-LRU eviction, dirty tracking, and per-step pinning.
        page_table: PageTable,
        /// Number of valid logical KV tokens currently stored.
        offset: u32,
    },
    /// Paged Group-32 Q4 QSA KV hot pool (`40 KiB/page` for `HK=2, D=256`) + INT8 split
    /// `IndexerCache` (`block_keys_i8` + `block_scales`) (`clade:DES-458`,
    /// Phase 2).
    QsaPagedQ4 {
        /// Contiguous Q4 physical page pool (`[hot_pages, page_bytes]`).
        kv_pool: B::Buffer,
        /// Exact byte size of one physical 64-token Q4 page (`40,960` for `HK=2, D=256`).
        page_bytes: usize,
        /// Sparse indexer trailing partial keys `[r, idx_head_dim]` (BF16).
        pending_k: B::Buffer,
        /// Sparse indexer INT8 compressed block keys `[max_blocks, idx_head_dim]` (`i8`).
        block_keys_i8: B::Buffer,
        /// Sparse indexer per-block symmetric scales `[max_blocks]` (`bf16`).
        block_scales: B::Buffer,
        /// Reusable host-visible write-slot buffer `[MAX_PAGED_WRITE_SLOTS]` (`u32`).
        dst_slots_buf: B::Buffer,
        /// Reusable host-visible logical->physical page map `[num_logical_pages]` (`i32`).
        page_table_buf: B::Buffer,
        /// Host-side page table, clock-LRU eviction, dirty tracking, and per-step pinning.
        page_table: PageTable,
        /// Optional NVMe cold page store for [`QsaKvMode::PagedQ4Nvme`] (`< 1 GiB` at 1M tokens).
        cold_store: Option<NvmeColdStore>,
        /// Number of valid logical KV tokens currently stored.
        offset: u32,
    },
}

impl<B: Backend> LayerCache<B> {
    /// Returns the valid logical KV token count if this is a QSA layer (`Qsa`, `QsaPaged`, or
    /// `QsaPagedQ4`).
    #[must_use]
    pub const fn qsa_offset(&self) -> Option<u32> {
        match self {
            Self::Qsa { offset, .. }
            | Self::QsaFrozenQ8 { offset, .. }
            | Self::QsaPaged { offset, .. }
            | Self::QsaPagedQ4 { offset, .. } => Some(*offset),
            Self::DeltaNet { .. } => None,
        }
    }

    /// Returns a mutable reference to the valid logical KV token count if this is a QSA layer.
    #[must_use]
    pub const fn qsa_offset_mut(&mut self) -> Option<&mut u32> {
        match self {
            Self::Qsa { offset, .. }
            | Self::QsaFrozenQ8 { offset, .. }
            | Self::QsaPaged { offset, .. }
            | Self::QsaPagedQ4 { offset, .. } => Some(offset),
            Self::DeltaNet { .. } => None,
        }
    }
}

/// Rolling host-side tail of committed target captured features (`<= sliding_window - 1` tokens)
/// attached to [`ModelCache`] so `PrefixCache` hits and `/v1/state/*` forks resume DFlash2
/// parallel speculative decoding immediately without re-prefilling (`clade:DES-474` Phase 5).
#[derive(Debug, Clone)]
pub struct DFlash2TailContext {
    /// Width of one concatenated multi-layer captured feature vector (`C * D`, e.g. `10,240`).
    pub concat_dim: usize,
    /// Flattened BF16 captured features for the last `len <= sliding_window - 1` committed tokens.
    pub bf16_features: Vec<u16>,
    /// Most recent committed token IDs for DFlash2 candidate-selector n-gram history.
    pub recent_tokens: Vec<u32>,
    /// `ModelCache::processed_tokens` value this tail context is aligned to.
    pub aligned_processed: u32,
}

impl DFlash2TailContext {
    /// Creates an empty tail context for a DFlash2 model with concatenated feature width
    /// `concat_dim`.
    #[must_use]
    pub const fn new(concat_dim: usize) -> Self {
        Self {
            concat_dim,
            bf16_features: Vec::new(),
            recent_tokens: Vec::new(),
            aligned_processed: 0,
        }
    }

    /// Appends committed BF16 feature rows (`[rows * concat_dim]`) and trims to the last
    /// `max_rows`.
    pub fn push_features(&mut self, rows_bf16: &[u16], max_rows: usize) {
        if self.concat_dim == 0 || max_rows == 0 || rows_bf16.is_empty() {
            return;
        }
        self.bf16_features.extend_from_slice(rows_bf16);
        let max_elems = max_rows.saturating_mul(self.concat_dim);
        if self.bf16_features.len() > max_elems {
            let drop_elems = self.bf16_features.len() - max_elems;
            self.bf16_features.drain(..drop_elems);
        }
    }

    /// Appends committed token IDs and trims to the last `max_tokens`.
    pub fn push_tokens(&mut self, toks: &[u32], max_tokens: usize) {
        if max_tokens == 0 || toks.is_empty() {
            return;
        }
        self.recent_tokens.extend_from_slice(toks);
        if self.recent_tokens.len() > max_tokens {
            let drop_n = self.recent_tokens.len() - max_tokens;
            self.recent_tokens.drain(..drop_n);
        }
    }
}

/// Complete 40-layer GPU inference state (+ optional 1-layer MTP QSA cache) for one
/// generation session.
#[derive(Debug)]
pub struct ModelCache<B: Backend> {
    /// One GPU state slot per decoder layer (`len == 40`).
    pub layers: Vec<LayerCache<B>>,
    /// Optional 1-layer QSA cache for the embedded Lightning MTP draft head.
    pub mtp_layer: Option<LayerCache<B>>,
    /// Saved 4-stream hidden state of the last committed token `[1, HC*D]` (BF16) for MTP
    /// continuation.
    pub last_h: Option<B::Buffer>,
    /// Optional rolling tail of captured target features for DFlash2 prefix-cache resumption.
    pub dflash2_tail: Option<DFlash2TailContext>,
    /// Total tokens processed so far.
    pub processed_tokens: u32,
    /// Interleaved MRoPE position delta (`max_pos + 1 - seq_len`, `0` for text-only sessions,
    /// typically negative after images, `clade:DES-508`). Subsequent 1D decode token at KV slot
    /// `kv_pos` uses logical RoPE position `kv_pos as i32 + rope_delta`.
    pub rope_delta: i32,
    /// Exact 3D `(T, H, W)` MRoPE coordinates of the 0th token currently buffered in each QSA
    /// layer's `pending_k` partial block (used when `processed_tokens % r != 0` across multimodal
    /// chunk boundaries, `clade:DES-508`).
    pub pending_pos_0: [i32; 3],
    /// Block index (`processed_tokens / r`) whose 0th token carries [`Self::pending_pos_0`], so
    /// post-image decode preserves the exact 3D anchor even across MTP verify rollbacks.
    pub pending_pos_0_block: Option<u32>,
    /// Trailing partial block 3D `(T, H, W)` coordinates for `mtp_layer` (`clade:DES-508`).
    pub mtp_pending_pos_0: [i32; 3],
    /// Block index owning [`Self::mtp_pending_pos_0`] in `mtp_layer`.
    pub mtp_pending_pos_0_block: Option<u32>,
    /// Maximum context capacity allocated.
    pub max_ctx: u32,
    /// Storage precision of every GDN layer's `recurrent_state`.
    pub gdn_state_dtype: GdnStateDtype,
    /// When `true`, GDN `recurrent_state` and `conv_state` hold stale/uninitialized bytes from a
    /// lazy allocation or recycle and MUST either be consumed with `zero_init = 1` in
    /// `gdn_varlen_prefill_batched` or cleared via [`Self::flush_dirty_gdn`] before reading
    /// (`clade:RFC-132`).
    pub gdn_state_dirty: bool,
    /// Shared host-visible `tok_indices` staging buffer for NVMe cold-page fault readback/upload
    /// (`Some` only when `PagedQ4Nvme` is active, lazily grown as needed).
    pub host_tok_idx_buf: Option<B::Buffer>,
    /// Shared FP32 multi-pass online-softmax accumulator `[S, HQ, 258]` (lazily allocated only
    /// when a query's selected pages exceed `hot_pages`).
    pub q4_accum_buf: Option<B::Buffer>,
}

impl<B: Backend> ModelCache<B> {
    #[cfg(test)]
    pub(crate) fn empty_for_tests() -> Self {
        Self {
            layers: Vec::new(),
            mtp_layer: None,
            last_h: None,
            dflash2_tail: None,
            processed_tokens: 0,
            rope_delta: 0,
            pending_pos_0: [0, 0, 0],
            pending_pos_0_block: None,
            mtp_pending_pos_0: [0, 0, 0],
            mtp_pending_pos_0_block: None,
            max_ctx: 4096,
            gdn_state_dtype: GdnStateDtype::Fp32,
            gdn_state_dirty: false,
            host_tok_idx_buf: None,
            q4_accum_buf: None,
        }
    }

    /// Allocates a single QSA layer cache slot packed into one aligned GPU allocation (shared by
    /// main QSA layers and the 1-layer MTP head).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_qsa_layer(ctx: &B, cfg: &TextConfig, max_ctx: u32) -> Result<LayerCache<B>> {
        let overflow =
            || EngineError::InvalidConfig("QSA layer cache buffer size overflow".to_owned());
        let align256 = |n: usize| n.checked_add(255).map(|v| v & !255).ok_or_else(overflow);
        let kv_bytes = (cfg.num_key_value_heads as usize)
            .checked_mul(max_ctx as usize)
            .and_then(|v| v.checked_mul(cfg.head_dim as usize))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim as usize;
        let max_blocks = ((max_ctx / r) as usize)
            .checked_add(2)
            .ok_or_else(overflow)?;
        let pending_bytes = (r as usize)
            .checked_mul(idx_d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let block_keys_bytes = max_blocks
            .checked_mul(idx_d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let off_k = 0_usize;
        let off_v = align256(kv_bytes)?;
        let off_pk = off_v
            .checked_add(align256(kv_bytes)?)
            .ok_or_else(overflow)?;
        let off_bk = off_pk
            .checked_add(align256(pending_bytes)?)
            .ok_or_else(overflow)?;
        let total = off_bk
            .checked_add(align256(block_keys_bytes)?)
            .ok_or_else(overflow)?;
        let arena = ctx.alloc_buffer(total, Placement::DeviceUntracked)?;
        Ok(LayerCache::Qsa {
            k_cache: arena.slice_owned(off_k, kv_bytes)?,
            v_cache: arena.slice_owned(off_v, kv_bytes)?,
            pending_k: arena.slice_owned(off_pk, pending_bytes)?,
            block_keys: arena.slice_owned(off_bk, block_keys_bytes)?,
            max_ctx,
            offset: 0,
        })
    }

    /// Allocates a single paged QSA layer cache slot (`PagedBf16`, `PagedQ4`, or `PagedQ4Nvme`,
    /// `clade:DES-458`, Phases 1–3).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn new_qsa_paged_layer(
        ctx: &B,
        cfg: &TextConfig,
        paged_cfg: &PagedKvConfig,
    ) -> Result<LayerCache<B>> {
        let cold_store = if paged_cfg.mode == QsaKvMode::PagedQ4Nvme {
            let page_bytes =
                q4_page_bytes(cfg.num_key_value_heads, cfg.head_dim).ok_or_else(|| {
                    EngineError::InvalidConfig("PagedQ4Nvme page_bytes overflow".to_owned())
                })?;
            let dir = paged_cfg
                .spill_dir
                .clone()
                .unwrap_or_else(default_spill_dir);
            Some(NvmeColdStore::create_single(
                &dir,
                page_bytes,
                paged_cfg.num_logical_pages(),
                paged_cfg.max_spill_bytes,
            )?)
        } else {
            None
        };
        Self::new_qsa_paged_layer_with_store(ctx, cfg, paged_cfg, cold_store)
    }

    /// Allocates a single paged QSA layer cache slot with an optional pre-created session
    /// [`NvmeColdStore`].
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn new_qsa_paged_layer_with_store(
        ctx: &B,
        cfg: &TextConfig,
        paged_cfg: &PagedKvConfig,
        cold_store: Option<NvmeColdStore>,
    ) -> Result<LayerCache<B>> {
        let overflow =
            || EngineError::InvalidConfig("Paged QSA layer cache buffer size overflow".to_owned());
        let align256 = |n: usize| n.checked_add(255).map(|v| v & !255).ok_or_else(overflow);
        let page_table = PageTable::new(paged_cfg.max_ctx, paged_cfg.hot_pages)?;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim as usize;
        let max_blocks = ((paged_cfg.max_ctx / r) as usize)
            .checked_add(2)
            .ok_or_else(overflow)?;
        let pending_bytes = (r as usize)
            .checked_mul(idx_d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let dst_slots_buf = ctx.alloc_zeroed_buffer(
            MAX_PAGED_WRITE_SLOTS.checked_mul(4).ok_or_else(overflow)?,
            Placement::Host,
        )?;
        let pt_bytes = (page_table.num_logical_pages() as usize)
            .max(1)
            .checked_mul(4)
            .ok_or_else(overflow)?;
        let mut page_table_buf = ctx.alloc_buffer(pt_bytes, Placement::Host)?;
        page_table_buf.write_slice(page_table.logical_to_phys_slice())?;

        match paged_cfg.mode {
            QsaKvMode::PagedQ4 | QsaKvMode::PagedQ4Nvme => {
                if cfg.head_dim != 256 {
                    return Err(EngineError::InvalidConfig(format!(
                        "PagedQ4 QSA requires head_dim=256, got {}",
                        cfg.head_dim
                    )));
                }
                let page_bytes =
                    q4_page_bytes(cfg.num_key_value_heads, cfg.head_dim).ok_or_else(overflow)?;
                let pool_bytes = (paged_cfg.hot_pages as usize)
                    .checked_mul(page_bytes)
                    .ok_or_else(overflow)?;
                let bk_i8_bytes = max_blocks.checked_mul(idx_d).ok_or_else(overflow)?;
                let bk_scale_bytes = max_blocks.checked_mul(2).ok_or_else(overflow)?;

                let off_pk = 0_usize;
                let off_bk_i8 = align256(pending_bytes)?;
                let off_bk_sc = off_bk_i8
                    .checked_add(align256(bk_i8_bytes)?)
                    .ok_or_else(overflow)?;
                let idx_total = off_bk_sc
                    .checked_add(align256(bk_scale_bytes)?)
                    .ok_or_else(overflow)?;

                // Backend-optimal hot-pool placement:
                // - Apple Metal (unified memory): `Placement::Host`
                //   (`MTLResourceStorageModeShared`) enables zero-copy direct `pread`/`pwrite`
                //   between NVMe and GPU memory.
                // - NVIDIA CUDA (discrete VRAM): `Placement::DeviceUntracked` keeps hot pages in
                //   full-bandwidth HBM with zero UVM page faults, using 40 KiB async PCIe DMA
                //   (`cuMemcpyDtoH` / `cuMemcpyHtoDAsync`) only on cold-page evictions/faults.
                let pool_placement = if cold_store.is_some() && ctx.caps().kind == DeviceKind::Metal
                {
                    Placement::Host
                } else {
                    Placement::DeviceUntracked
                };
                let kv_pool = ctx.alloc_buffer(pool_bytes, pool_placement)?;
                let idx_arena = ctx.alloc_buffer(idx_total, Placement::DeviceUntracked)?;
                Ok(LayerCache::QsaPagedQ4 {
                    kv_pool,
                    page_bytes,
                    pending_k: idx_arena.slice_owned(off_pk, pending_bytes)?,
                    block_keys_i8: idx_arena.slice_owned(off_bk_i8, bk_i8_bytes)?,
                    block_scales: idx_arena.slice_owned(off_bk_sc, bk_scale_bytes)?,
                    dst_slots_buf,
                    page_table_buf,
                    page_table,
                    cold_store,
                    offset: 0,
                })
            }
            QsaKvMode::PagedBf16 | QsaKvMode::ContiguousBf16 => {
                let hot_tokens = page_table.hot_tokens() as usize;
                let kv_bytes = (cfg.num_key_value_heads as usize)
                    .checked_mul(hot_tokens)
                    .and_then(|v| v.checked_mul(cfg.head_dim as usize))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(overflow)?;
                let block_keys_bytes = max_blocks
                    .checked_mul(idx_d)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(overflow)?;
                let off_k = 0_usize;
                let off_v = align256(kv_bytes)?;
                let off_pk = off_v
                    .checked_add(align256(kv_bytes)?)
                    .ok_or_else(overflow)?;
                let off_bk = off_pk
                    .checked_add(align256(pending_bytes)?)
                    .ok_or_else(overflow)?;
                let total = off_bk
                    .checked_add(align256(block_keys_bytes)?)
                    .ok_or_else(overflow)?;
                let arena = ctx.alloc_buffer(total, Placement::DeviceUntracked)?;
                Ok(LayerCache::QsaPaged {
                    k_pool: arena.slice_owned(off_k, kv_bytes)?,
                    v_pool: arena.slice_owned(off_v, kv_bytes)?,
                    pending_k: arena.slice_owned(off_pk, pending_bytes)?,
                    block_keys: arena.slice_owned(off_bk, block_keys_bytes)?,
                    dst_slots_buf,
                    page_table_buf,
                    page_table,
                    offset: 0,
                })
            }
        }
    }

    /// Allocates a fresh zero-initialized 40-layer GPU cache with paged QSA layers (`PagedBf16`,
    /// `PagedQ4`, or `PagedQ4Nvme`).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU buffer allocation errors.
    pub fn new_paged(
        ctx: &B,
        cfg: &TextConfig,
        paged_cfg: &PagedKvConfig,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
    ) -> Result<Self> {
        if paged_cfg.mode == QsaKvMode::ContiguousBf16 {
            return Self::new_with_gdn_dtype(
                ctx,
                cfg,
                paged_cfg.max_ctx,
                eos_token_id,
                gdn_state_dtype,
            );
        }
        Self::new_inner(
            ctx,
            cfg,
            paged_cfg.max_ctx,
            eos_token_id,
            gdn_state_dtype,
            false,
            Some(paged_cfg),
            None,
        )
    }

    /// Allocates a `PagedQ4Nvme` [`ModelCache`] attaching pre-opened per-layer [`NvmeColdStore`]
    /// handles (e.g., mounted read-only snapshot base + lazy CoW overlay).
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer allocation or store-count mismatch errors.
    pub fn new_paged_with_stores(
        ctx: &B,
        cfg: &TextConfig,
        paged_cfg: &PagedKvConfig,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
        stores: Vec<NvmeColdStore>,
    ) -> Result<Self> {
        Self::new_inner(
            ctx,
            cfg,
            paged_cfg.max_ctx,
            eos_token_id,
            gdn_state_dtype,
            false,
            Some(paged_cfg),
            Some(stores),
        )
    }

    /// Allocates a fresh zero-initialized 40-layer GPU cache sized for up to `max_ctx` tokens
    /// using default FP32 GDN recurrent state storage.
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer allocation errors.
    pub fn new(ctx: &B, cfg: &TextConfig, max_ctx: u32, eos_token_id: i32) -> Result<Self> {
        Self::new_with_gdn_dtype(ctx, cfg, max_ctx, eos_token_id, GdnStateDtype::Fp32)
    }

    /// Allocates a fresh zero-initialized 40-layer GPU cache with an explicit [`GdnStateDtype`].
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer allocation errors.
    pub fn new_with_gdn_dtype(
        ctx: &B,
        cfg: &TextConfig,
        max_ctx: u32,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
    ) -> Result<Self> {
        Self::new_inner(
            ctx,
            cfg,
            max_ctx,
            eos_token_id,
            gdn_state_dtype,
            false,
            None,
            None,
        )
    }

    /// Allocates a 40-layer GPU cache for batched prefill; when `lazy_gdn_zero` is `true`, GDN
    /// `conv_state` and `recurrent_state` buffers are allocated without zeroing (`gdn_state_dirty
    /// = true`), letting `gdn_varlen_prefill_batched(zero_init=1)` initialize them in registers
    /// with zero `cuMemsetD8Async` overhead (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU buffer allocation errors.
    pub fn new_for_batched_prefill(
        ctx: &B,
        cfg: &TextConfig,
        max_ctx: u32,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
        lazy_gdn_zero: bool,
    ) -> Result<Self> {
        Self::new_inner(
            ctx,
            cfg,
            max_ctx,
            eos_token_id,
            gdn_state_dtype,
            lazy_gdn_zero,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        ctx: &B,
        cfg: &TextConfig,
        max_ctx: u32,
        eos_token_id: i32,
        gdn_state_dtype: GdnStateDtype,
        lazy_gdn_zero: bool,
        paged_cfg: Option<&PagedKvConfig>,
        preopened_stores: Option<Vec<NvmeColdStore>>,
    ) -> Result<Self> {
        let overflow = || EngineError::InvalidConfig("ModelCache buffer size overflow".to_owned());
        let conv_dim = (cfg.linear_num_key_heads as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(cfg.linear_num_value_heads as usize))
            .and_then(|v| v.checked_mul(cfg.linear_key_head_dim as usize))
            .ok_or_else(overflow)?;
        let conv_keep = cfg.linear_conv_kernel_dim.saturating_sub(1) as usize;
        let conv_bytes = conv_keep
            .checked_mul(conv_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let rec_bytes = gdn_state_dtype
            .state_bytes(
                cfg.linear_num_value_heads as usize,
                cfg.linear_value_head_dim as usize,
                cfg.linear_key_head_dim as usize,
            )
            .ok_or_else(overflow)?;
        let hc_d = (cfg.hc_count as usize)
            .checked_mul(cfg.hidden_size as usize)
            .ok_or_else(overflow)?;
        let ple_keep = (cfg.ple_conv_kernel_size.saturating_sub(1) as usize)
            .checked_mul(cfg.ngram_size)
            .ok_or_else(overflow)?;
        let ple_conv_bytes = ple_keep
            .checked_mul(hc_d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let ngram_keep = cfg.ngram_size.saturating_sub(1);

        let qsa_count = (0..cfg.num_hidden_layers)
            .filter(|&i| cfg.is_full_attention(i))
            .count();
        let mut session_cold_stores: Vec<NvmeColdStore> = if let Some(stores) = preopened_stores {
            if stores.len() != qsa_count {
                return Err(EngineError::InvalidInput(format!(
                    "expected {qsa_count} QSA cold stores, got {}",
                    stores.len()
                )));
            }
            stores
        } else {
            match paged_cfg {
                Some(pcfg) if pcfg.mode == QsaKvMode::PagedQ4Nvme => {
                    let page_bytes = q4_page_bytes(cfg.num_key_value_heads, cfg.head_dim)
                        .ok_or_else(overflow)?;
                    let dir = pcfg.spill_dir.clone().unwrap_or_else(default_spill_dir);
                    NvmeColdStore::create_session_stores(
                        &dir,
                        page_bytes,
                        pcfg.num_logical_pages(),
                        qsa_count,
                        pcfg.max_spill_bytes,
                    )?
                }
                _ => Vec::new(),
            }
        };
        let mut cold_iter = session_cold_stores.drain(..);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(i) {
                if let Some(pcfg) = paged_cfg {
                    layers.push(Self::new_qsa_paged_layer_with_store(
                        ctx,
                        cfg,
                        pcfg,
                        cold_iter.next(),
                    )?);
                } else {
                    layers.push(Self::new_qsa_layer(ctx, cfg, max_ctx)?);
                }
            } else {
                let (ple_conv_state, ple_ngram_tail) = if cfg.ple_index_for_layer(i).is_some() {
                    let eos_u32 = u32::from_ne_bytes(eos_token_id.to_ne_bytes());
                    (
                        Some([
                            ctx.alloc_zeroed_buffer(ple_conv_bytes, Placement::DeviceUntracked)?,
                            ctx.alloc_zeroed_buffer(ple_conv_bytes, Placement::DeviceUntracked)?,
                        ]),
                        Some([
                            ctx.alloc_filled_u32_buffer(ngram_keep, eos_u32, Placement::Host)?,
                            ctx.alloc_filled_u32_buffer(ngram_keep, eos_u32, Placement::Host)?,
                        ]),
                    )
                } else {
                    (None, None)
                };
                let alloc_gdn = |bytes: usize| -> Result<B::Buffer> {
                    if lazy_gdn_zero {
                        ctx.alloc_buffer(bytes, Placement::DeviceUntracked)
                    } else {
                        ctx.alloc_zeroed_buffer(bytes, Placement::DeviceUntracked)
                    }
                    .map_err(Into::into)
                };
                layers.push(LayerCache::DeltaNet {
                    conv_state: [alloc_gdn(conv_bytes)?, alloc_gdn(conv_bytes)?],
                    conv_active: 0,
                    recurrent_state: alloc_gdn(rec_bytes)?,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active: 0,
                });
            }
        }

        Ok(Self {
            layers,
            mtp_layer: None,
            last_h: None,
            dflash2_tail: None,
            processed_tokens: 0,
            rope_delta: 0,
            pending_pos_0: [0, 0, 0],
            pending_pos_0_block: None,
            mtp_pending_pos_0: [0, 0, 0],
            mtp_pending_pos_0_block: None,
            max_ctx,
            gdn_state_dtype,
            gdn_state_dirty: lazy_gdn_zero,
            host_tok_idx_buf: None,
            q4_accum_buf: None,
        })
    }

    /// Zeroes any lazily deferred GDN `conv_state` / `recurrent_state` buffers if
    /// `self.gdn_state_dirty` is set (safety guard for non-varlen prefill paths).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset errors.
    pub fn flush_dirty_gdn(&mut self, ctx: &B) -> Result<()> {
        if !self.gdn_state_dirty {
            return Ok(());
        }
        for layer in &mut self.layers {
            if let LayerCache::DeltaNet {
                conv_state,
                conv_active,
                recurrent_state,
                ..
            } = layer
            {
                ctx.zero_buffer(&mut conv_state[*conv_active])?;
                ctx.zero_buffer(recurrent_state)?;
            }
        }
        self.gdn_state_dirty = false;
        Ok(())
    }

    /// Resets a recycled [`ModelCache`] in place for batched varlen prefill: skips all 60 GDN
    /// `conv_state` / `recurrent_state` and 11 QSA `pending_k` memsets (2,300+ driver calls at
    /// `B = 32`!) by marking `gdn_state_dirty = true` for
    /// `gdn_varlen_prefill_batched(zero_init=1)`, resetting only Layer-1 PLE buffers
    /// (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or capacity-growth errors.
    pub fn reset_in_place_lazy(
        &mut self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
        required_ctx: u32,
        eos_token_id: i32,
    ) -> Result<()> {
        let eos_u32 = u32::from_ne_bytes(eos_token_id.to_ne_bytes());
        for layer in &mut self.layers {
            match layer {
                LayerCache::DeltaNet {
                    conv_active,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active,
                    ..
                } => {
                    *conv_active = 0;
                    *ple_active = 0;
                    if let Some(pc) = ple_conv_state {
                        ctx.zero_buffer(&mut pc[0])?;
                    }
                    if let Some(pt) = ple_ngram_tail {
                        ctx.fill_u32_buffer(&mut pt[0], eos_u32)?;
                    }
                }
                LayerCache::Qsa { offset, .. } | LayerCache::QsaFrozenQ8 { offset, .. } => {
                    *offset = 0;
                }
                LayerCache::QsaPaged {
                    page_table, offset, ..
                } => {
                    *offset = 0;
                    page_table.reset();
                }
                LayerCache::QsaPagedQ4 {
                    page_table,
                    cold_store,
                    offset,
                    ..
                } => {
                    *offset = 0;
                    page_table.reset();
                    if let Some(cs) = cold_store.as_mut() {
                        cs.reset();
                    }
                }
            }
        }
        match self.mtp_layer.as_mut() {
            Some(LayerCache::Qsa { offset, .. }) => {
                *offset = 0;
            }
            Some(LayerCache::QsaPaged {
                page_table, offset, ..
            }) => {
                *offset = 0;
                page_table.reset();
            }
            Some(LayerCache::QsaPagedQ4 {
                page_table,
                cold_store,
                offset,
                ..
            }) => {
                *offset = 0;
                page_table.reset();
                if let Some(cs) = cold_store.as_mut() {
                    cs.reset();
                }
            }
            _ => {}
        }
        self.processed_tokens = 0;
        self.rope_delta = 0;
        self.pending_pos_0 = [0, 0, 0];
        self.pending_pos_0_block = None;
        self.mtp_pending_pos_0 = [0, 0, 0];
        self.mtp_pending_pos_0_block = None;
        self.dflash2_tail = None;
        self.gdn_state_dirty = true;
        self.ensure_capacity(ctx, pipes, cfg, required_ctx)?;
        Ok(())
    }

    /// Resets all recurrent, convolutional, PLE, and QSA offsets in place so a recycled
    /// [`ModelCache`] can be reused by a new request without `cuMemAllocAsync` / `cuMemFreeAsync`
    /// pool churn (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or capacity-growth errors.
    pub fn reset_in_place(
        &mut self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
        required_ctx: u32,
        eos_token_id: i32,
    ) -> Result<()> {
        let eos_u32 = u32::from_ne_bytes(eos_token_id.to_ne_bytes());
        for layer in &mut self.layers {
            match layer {
                LayerCache::DeltaNet {
                    conv_state,
                    conv_active,
                    recurrent_state,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active,
                } => {
                    *conv_active = 0;
                    ctx.zero_buffer(&mut conv_state[0])?;
                    ctx.zero_buffer(recurrent_state)?;
                    *ple_active = 0;
                    if let Some(pc) = ple_conv_state {
                        ctx.zero_buffer(&mut pc[0])?;
                    }
                    if let Some(pt) = ple_ngram_tail {
                        ctx.fill_u32_buffer(&mut pt[0], eos_u32)?;
                    }
                }
                LayerCache::Qsa {
                    pending_k, offset, ..
                }
                | LayerCache::QsaFrozenQ8 {
                    pending_k, offset, ..
                } => {
                    *offset = 0;
                    ctx.zero_buffer(pending_k)?;
                }
                LayerCache::QsaPaged {
                    pending_k,
                    page_table,
                    offset,
                    ..
                } => {
                    *offset = 0;
                    page_table.reset();
                    ctx.zero_buffer(pending_k)?;
                }
                LayerCache::QsaPagedQ4 {
                    pending_k,
                    page_table,
                    cold_store,
                    offset,
                    ..
                } => {
                    *offset = 0;
                    page_table.reset();
                    if let Some(cs) = cold_store.as_mut() {
                        cs.reset();
                    }
                    ctx.zero_buffer(pending_k)?;
                }
            }
        }
        match self.mtp_layer.as_mut() {
            Some(LayerCache::Qsa {
                pending_k, offset, ..
            }) => {
                *offset = 0;
                ctx.zero_buffer(pending_k)?;
            }
            Some(LayerCache::QsaPaged {
                pending_k,
                page_table,
                offset,
                ..
            }) => {
                *offset = 0;
                page_table.reset();
                ctx.zero_buffer(pending_k)?;
            }
            Some(LayerCache::QsaPagedQ4 {
                pending_k,
                page_table,
                cold_store,
                offset,
                ..
            }) => {
                *offset = 0;
                page_table.reset();
                if let Some(cs) = cold_store.as_mut() {
                    cs.reset();
                }
                ctx.zero_buffer(pending_k)?;
            }
            _ => {}
        }
        self.processed_tokens = 0;
        self.rope_delta = 0;
        self.pending_pos_0 = [0, 0, 0];
        self.pending_pos_0_block = None;
        self.mtp_pending_pos_0 = [0, 0, 0];
        self.mtp_pending_pos_0_block = None;
        self.dflash2_tail = None;
        self.gdn_state_dirty = false;
        self.ensure_capacity(ctx, pipes, cfg, required_ctx)?;
        Ok(())
    }

    /// Ensures all QSA KV caches (and the embedded MTP QSA layer if present) have capacity for at
    /// least `required_ctx` tokens, growing dynamically on GPU via powers of two without losing
    /// existing KV entries or DeltaNet states.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or copy errors.
    pub fn ensure_capacity(
        &mut self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
        required_ctx: u32,
    ) -> Result<()> {
        if required_ctx <= self.max_ctx {
            return Ok(());
        }
        let overflow =
            || EngineError::InvalidConfig("ModelCache capacity growth overflow".to_owned());
        let new_max = if required_ctx <= 8192 {
            required_ctx
                .next_power_of_two()
                .max(self.max_ctx.saturating_mul(2))
                .max(512)
        } else {
            required_ctx
                .max(self.max_ctx.saturating_add(4096))
                .div_ceil(4096)
                .checked_mul(4096)
                .ok_or_else(overflow)?
        };
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim;
        let new_max_blocks = new_max
            .div_ceil(r)
            .max(1)
            .checked_add(2)
            .ok_or_else(overflow)?;

        let kv_bytes = (hk as usize)
            .checked_mul(new_max as usize)
            .and_then(|v| v.checked_mul(hd as usize))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let block_keys_bytes = (new_max_blocks as usize)
            .checked_mul(idx_d as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;

        // Keep old buffers alive until `commit_and_wait()` completes!
        let mut old_keepalive: Vec<B::Buffer> =
            Vec::with_capacity(self.layers.len().saturating_mul(3).saturating_add(3));
        let mut batch = ctx.begin_concurrent_batch(true)?;
        let mut grow_qsa = |b: &mut B::Batch, layer: &mut LayerCache<B>| -> Result<()> {
            match layer {
                LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    block_keys,
                    max_ctx,
                    offset,
                    ..
                } => {
                    let old_max = *max_ctx;
                    let cur_off = *offset;
                    let new_k = ctx.alloc_buffer(kv_bytes, Placement::DeviceUntracked)?;
                    let new_v = ctx.alloc_buffer(kv_bytes, Placement::DeviceUntracked)?;
                    let new_bk = ctx.alloc_buffer(block_keys_bytes, Placement::DeviceUntracked)?;
                    if cur_off > 0 {
                        let copy_elems = cur_off.checked_mul(hd).ok_or_else(overflow)?;
                        for h in 0..hk {
                            let src_off = h
                                .checked_mul(old_max)
                                .and_then(|v| v.checked_mul(hd))
                                .ok_or_else(overflow)?;
                            let dst_off = h
                                .checked_mul(new_max)
                                .and_then(|v| v.checked_mul(hd))
                                .ok_or_else(overflow)?;
                            pipes.copy_bf16_slice(
                                b,
                                k_cache.view(),
                                new_k.view(),
                                src_off,
                                dst_off,
                                copy_elems,
                            )?;
                            pipes.copy_bf16_slice(
                                b,
                                v_cache.view(),
                                new_v.view(),
                                src_off,
                                dst_off,
                                copy_elems,
                            )?;
                        }
                        let cur_blocks = cur_off / r;
                        if cur_blocks > 0 {
                            let copy_bk_elems =
                                cur_blocks.checked_mul(idx_d).ok_or_else(overflow)?;
                            pipes.copy_bf16_slice(
                                b,
                                block_keys.view(),
                                new_bk.view(),
                                0,
                                0,
                                copy_bk_elems,
                            )?;
                        }
                    }
                    old_keepalive.push(std::mem::replace(k_cache, new_k));
                    old_keepalive.push(std::mem::replace(v_cache, new_v));
                    old_keepalive.push(std::mem::replace(block_keys, new_bk));
                    *max_ctx = new_max;
                }
                LayerCache::QsaPaged {
                    block_keys,
                    page_table_buf,
                    page_table,
                    offset,
                    ..
                } => {
                    let cur_off = *offset;
                    let new_bk = ctx.alloc_buffer(block_keys_bytes, Placement::DeviceUntracked)?;
                    if cur_off > 0 {
                        let cur_blocks = cur_off / r;
                        if cur_blocks > 0 {
                            let copy_bk_elems =
                                cur_blocks.checked_mul(idx_d).ok_or_else(overflow)?;
                            pipes.copy_bf16_slice(
                                b,
                                block_keys.view(),
                                new_bk.view(),
                                0,
                                0,
                                copy_bk_elems,
                            )?;
                        }
                    }
                    old_keepalive.push(std::mem::replace(block_keys, new_bk));
                    page_table.grow_max_ctx(new_max);
                    let pt_bytes = (page_table.num_logical_pages() as usize)
                        .max(1)
                        .checked_mul(4)
                        .ok_or_else(overflow)?;
                    if pt_bytes > page_table_buf.len_bytes() {
                        let mut new_pt_buf = ctx.alloc_buffer(pt_bytes, Placement::Host)?;
                        new_pt_buf.write_slice(page_table.logical_to_phys_slice())?;
                        old_keepalive.push(std::mem::replace(page_table_buf, new_pt_buf));
                    }
                }
                LayerCache::QsaPagedQ4 {
                    block_keys_i8,
                    block_scales,
                    page_table_buf,
                    page_table,
                    cold_store,
                    offset,
                    ..
                } => {
                    let cur_off = *offset;
                    let bk_i8_bytes = (new_max_blocks as usize)
                        .checked_mul(idx_d as usize)
                        .ok_or_else(overflow)?;
                    let bk_sc_bytes = (new_max_blocks as usize)
                        .checked_mul(2)
                        .ok_or_else(overflow)?;
                    let new_bk_i8 = ctx.alloc_buffer(bk_i8_bytes, Placement::DeviceUntracked)?;
                    let new_bk_sc = ctx.alloc_buffer(bk_sc_bytes, Placement::DeviceUntracked)?;
                    if cur_off > 0 {
                        let cur_blocks = cur_off / r;
                        if cur_blocks > 0 {
                            let copy_i8_bf16 =
                                cur_blocks.checked_mul(idx_d / 2).ok_or_else(overflow)?;
                            pipes.copy_bf16_slice(
                                b,
                                block_keys_i8.view(),
                                new_bk_i8.view(),
                                0,
                                0,
                                copy_i8_bf16,
                            )?;
                            pipes.copy_bf16_slice(
                                b,
                                block_scales.view(),
                                new_bk_sc.view(),
                                0,
                                0,
                                cur_blocks,
                            )?;
                        }
                    }
                    old_keepalive.push(std::mem::replace(block_keys_i8, new_bk_i8));
                    old_keepalive.push(std::mem::replace(block_scales, new_bk_sc));
                    page_table.grow_max_ctx(new_max);
                    if let Some(cs) = cold_store.as_mut() {
                        cs.grow_logical_pages(page_table.num_logical_pages());
                    }
                    let pt_bytes = (page_table.num_logical_pages() as usize)
                        .max(1)
                        .checked_mul(4)
                        .ok_or_else(overflow)?;
                    if pt_bytes > page_table_buf.len_bytes() {
                        let mut new_pt_buf = ctx.alloc_buffer(pt_bytes, Placement::Host)?;
                        new_pt_buf.write_slice(page_table.logical_to_phys_slice())?;
                        old_keepalive.push(std::mem::replace(page_table_buf, new_pt_buf));
                    }
                }
                LayerCache::DeltaNet { .. } | LayerCache::QsaFrozenQ8 { .. } => {}
            }
            Ok(())
        };

        for layer in &mut self.layers {
            grow_qsa(&mut batch, layer)?;
        }
        if let Some(ref mut mtp) = self.mtp_layer {
            grow_qsa(&mut batch, mtp)?;
        }
        batch.commit_and_wait()?;
        drop(old_keepalive);
        self.max_ctx = new_max;
        Ok(())
    }

    /// Deep-clones the active GPU state into a brand-new independent [`ModelCache`] entirely
    /// on GPU (copying only active `[0..offset]` KV slices per QSA head so forks remain
    /// sub-millisecond!), used by `PrefixCache` and `/v1/state/*` snapshots in Phase M4.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or command-buffer errors.
    pub fn clone_on_gpu(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
        eos_token_id: i32,
    ) -> Result<Self> {
        let paged_cfg = self.layers.iter().find_map(|l| match l {
            LayerCache::QsaPaged { page_table, .. } => PagedKvConfig::new(
                self.max_ctx.max(page_table.max_ctx()),
                page_table.hot_pages(),
                QsaKvMode::PagedBf16,
            )
            .ok(),
            LayerCache::QsaPagedQ4 {
                page_table,
                cold_store,
                ..
            } => PagedKvConfig::new(
                self.max_ctx.max(page_table.max_ctx()),
                page_table.hot_pages(),
                if cold_store.is_some() {
                    QsaKvMode::PagedQ4Nvme
                } else {
                    QsaKvMode::PagedQ4
                },
            )
            .ok(),
            _ => None,
        });
        let dst_max_ctx = self
            .processed_tokens
            .saturating_add(256)
            .next_power_of_two()
            .clamp(512, self.max_ctx.max(512));
        // For `PagedQ4Nvme`, avoid creating a redundant new spill file: allocate `PagedQ4`
        // Host-placed pools and attach zero-copy CoW forks of `self`'s cold stores below!
        let mut dst = if let Some(ref pcfg) = paged_cfg {
            if pcfg.mode == QsaKvMode::PagedQ4Nvme {
                let mut dst_q4 = Self::new_paged(
                    ctx,
                    cfg,
                    &PagedKvConfig::new(pcfg.max_ctx, pcfg.hot_pages, QsaKvMode::PagedQ4)?,
                    eos_token_id,
                    self.gdn_state_dtype,
                )?;
                for (s_l, d_l) in self.layers.iter().zip(dst_q4.layers.iter_mut()) {
                    if let (
                        LayerCache::QsaPagedQ4 {
                            cold_store: Some(scs),
                            ..
                        },
                        LayerCache::QsaPagedQ4 {
                            kv_pool: dkv,
                            page_bytes,
                            cold_store: dcs,
                            page_table: dpt,
                            ..
                        },
                    ) = (s_l, d_l)
                    {
                        let pool_placement = if ctx.caps().kind == DeviceKind::Metal {
                            Placement::Host
                        } else {
                            Placement::DeviceUntracked
                        };
                        *dkv = ctx.alloc_buffer(
                            (dpt.hot_pages() as usize) * (*page_bytes),
                            pool_placement,
                        )?;
                        *dcs = Some(scs.fork_cow()?);
                    }
                }
                dst_q4
            } else {
                Self::new_paged(ctx, cfg, pcfg, eos_token_id, self.gdn_state_dtype)?
            }
        } else {
            Self::new_with_gdn_dtype(ctx, cfg, dst_max_ctx, eos_token_id, self.gdn_state_dtype)?
        };
        dst.processed_tokens = self.processed_tokens;
        dst.rope_delta = self.rope_delta;
        dst.pending_pos_0 = self.pending_pos_0;
        dst.pending_pos_0_block = self.pending_pos_0_block;
        dst.mtp_pending_pos_0 = self.mtp_pending_pos_0;
        dst.mtp_pending_pos_0_block = self.mtp_pending_pos_0_block;
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim;
        let mut batch = ctx.begin_concurrent_batch(true)?;

        let copy_buf = |b: &mut B::Batch, src_b: &B::Buffer, dst_b: &B::Buffer| -> Result<()> {
            let n_bf16 = u32::try_from(src_b.len_bytes() / 2).unwrap_or(0);
            if n_bf16 >= 4 {
                pipes.copy_bf16_slice(b, src_b.view(), dst_b.view(), 0, 0, n_bf16)?;
            }
            Ok(())
        };

        let copy_qsa_active = |b: &mut B::Batch,
                               sk: &B::Buffer,
                               sv: &B::Buffer,
                               spk: &B::Buffer,
                               sbk: &B::Buffer,
                               so: u32,
                               smax: u32,
                               dk: &B::Buffer,
                               dv: &B::Buffer,
                               dpk: &B::Buffer,
                               dbk: &B::Buffer,
                               dmax: u32|
         -> Result<()> {
            if so > 0 {
                // Quantize copy lengths to coarse buckets (64 tokens / 4 indexer blocks) so
                // `clone_on_gpu` reuses one cached CUDA graph instead of re-instantiating a
                // 128-launch graph for every distinct integer `processed_tokens` (`clade:RFC-132`).
                let copy_toks = so.next_multiple_of(64).min(smax).min(dmax);
                let copy_elems = copy_toks * hd;
                for h in 0..hk {
                    let src_off = h * smax * hd;
                    let dst_off = h * dmax * hd;
                    pipes.copy_bf16_slice(b, sk.view(), dk.view(), src_off, dst_off, copy_elems)?;
                    pipes.copy_bf16_slice(b, sv.view(), dv.view(), src_off, dst_off, copy_elems)?;
                }
                let cur_blocks = so / r;
                if cur_blocks > 0 {
                    let max_blocks = (smax / r).min(dmax / r);
                    let copy_blocks = cur_blocks.next_multiple_of(4).min(max_blocks);
                    pipes.copy_bf16_slice(b, sbk.view(), dbk.view(), 0, 0, copy_blocks * idx_d)?;
                }
            }
            copy_buf(b, spk, dpk)?;
            Ok(())
        };

        for (s_layer, d_layer) in self.layers.iter().zip(dst.layers.iter_mut()) {
            match (s_layer, d_layer) {
                (
                    LayerCache::DeltaNet {
                        conv_state: sc,
                        conv_active: sca,
                        recurrent_state: sr,
                        ple_conv_state: spc,
                        ple_ngram_tail: spt,
                        ple_active: spa,
                    },
                    LayerCache::DeltaNet {
                        conv_state: dc,
                        conv_active: dca,
                        recurrent_state: dr,
                        ple_conv_state: dpc,
                        ple_ngram_tail: dpt,
                        ple_active: dpa,
                    },
                ) => {
                    copy_buf(&mut batch, &sc[*sca], &dc[0])?;
                    *dca = 0;
                    copy_buf(&mut batch, sr, dr)?;
                    if let (Some(sp), Some(dp)) = (spc, dpc) {
                        copy_buf(&mut batch, &sp[*spa], &dp[0])?;
                    }
                    if let (Some(st), Some(dt)) = (spt, dpt) {
                        copy_buf(&mut batch, &st[*spa], &dt[0])?;
                    }
                    *dpa = 0;
                }
                (
                    LayerCache::Qsa {
                        k_cache: sk,
                        v_cache: sv,
                        pending_k: spk,
                        block_keys: sbk,
                        max_ctx: smax,
                        offset: so,
                    },
                    LayerCache::Qsa {
                        k_cache: dk,
                        v_cache: dv,
                        pending_k: dpk,
                        block_keys: dbk,
                        max_ctx: dmax,
                        offset: doff,
                    },
                ) => {
                    copy_qsa_active(
                        &mut batch, sk, sv, spk, sbk, *so, *smax, dk, dv, dpk, dbk, *dmax,
                    )?;
                    *doff = *so;
                }
                (
                    LayerCache::QsaFrozenQ8 {
                        k_i8,
                        v_i8,
                        k_scales,
                        v_scales,
                        pending_k: spk,
                        block_keys: sbk,
                        orig_max_ctx,
                        offset: so,
                    },
                    LayerCache::Qsa {
                        k_cache: dk,
                        v_cache: dv,
                        pending_k: dpk,
                        block_keys: dbk,
                        max_ctx: dmax,
                        offset: doff,
                    },
                ) => {
                    if *so > 0 {
                        let copy_len = (*so).min(*dmax);
                        pipes.qsa_kv_dequantize_q8(
                            &mut batch,
                            k_i8.view(),
                            v_i8.view(),
                            k_scales.view(),
                            v_scales.view(),
                            dk.view(),
                            dv.view(),
                            QsaKvQ8Params {
                                hk,
                                len: copy_len,
                                src_max_ctx: *so,
                                dst_max_ctx: *dmax,
                                d: hd,
                                pad0: 0,
                            },
                        )?;
                        let cur_blocks = *so / r;
                        if cur_blocks > 0 {
                            let max_blocks = (*orig_max_ctx / r).min(*dmax / r);
                            let copy_blocks = cur_blocks.next_multiple_of(4).min(max_blocks);
                            pipes.copy_bf16_slice(
                                &mut batch,
                                sbk.view(),
                                dbk.view(),
                                0,
                                0,
                                copy_blocks * idx_d,
                            )?;
                        }
                    }
                    copy_buf(&mut batch, spk, dpk)?;
                    *doff = *so;
                }
                (
                    LayerCache::QsaPaged {
                        k_pool: sk,
                        v_pool: sv,
                        pending_k: spk,
                        block_keys: sbk,
                        page_table: spt,
                        offset: so,
                        ..
                    },
                    LayerCache::QsaPaged {
                        k_pool: dk,
                        v_pool: dv,
                        pending_k: dpk,
                        block_keys: dbk,
                        page_table_buf: dpt_buf,
                        page_table: dpt,
                        offset: doff,
                        ..
                    },
                ) => {
                    copy_buf(&mut batch, sk, dk)?;
                    copy_buf(&mut batch, sv, dv)?;
                    copy_buf(&mut batch, spk, dpk)?;
                    let cur_blocks = *so / r;
                    if cur_blocks > 0 {
                        let copy_blocks = cur_blocks
                            .next_multiple_of(4)
                            .min(spt.max_ctx() / r)
                            .min(dpt.max_ctx() / r);
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk.view(),
                            dbk.view(),
                            0,
                            0,
                            copy_blocks * idx_d,
                        )?;
                    }
                    *dpt = spt.clone();
                    dpt_buf.write_slice(dpt.logical_to_phys_slice())?;
                    *doff = *so;
                }
                (
                    LayerCache::QsaPagedQ4 {
                        kv_pool: skv,
                        pending_k: spk,
                        block_keys_i8: sbk_i8,
                        block_scales: sbk_sc,
                        page_table: spt,
                        offset: so,
                        ..
                    },
                    LayerCache::QsaPagedQ4 {
                        kv_pool: dkv,
                        pending_k: dpk,
                        block_keys_i8: dbk_i8,
                        block_scales: dbk_sc,
                        page_table_buf: dpt_buf,
                        page_table: dpt,
                        offset: doff,
                        ..
                    },
                ) => {
                    copy_buf(&mut batch, skv, dkv)?;
                    copy_buf(&mut batch, spk, dpk)?;
                    let cur_blocks = *so / r;
                    if cur_blocks > 0 {
                        let copy_blocks = cur_blocks
                            .next_multiple_of(4)
                            .min(spt.max_ctx() / r)
                            .min(dpt.max_ctx() / r);
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk_i8.view(),
                            dbk_i8.view(),
                            0,
                            0,
                            copy_blocks * (idx_d / 2),
                        )?;
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk_sc.view(),
                            dbk_sc.view(),
                            0,
                            0,
                            copy_blocks,
                        )?;
                    }
                    *dpt = spt.clone();
                    dpt_buf.write_slice(dpt.logical_to_phys_slice())?;
                    *doff = *so;
                }
                _ => {}
            }
        }

        match &self.mtp_layer {
            Some(LayerCache::Qsa {
                k_cache: sk,
                v_cache: sv,
                pending_k: spk,
                block_keys: sbk,
                max_ctx: smax,
                offset: so,
            }) => {
                let mtp_dst_max = (*so)
                    .saturating_add(256)
                    .next_power_of_two()
                    .clamp(512, (*smax).max(512))
                    .max(dst_max_ctx);
                let mut dm = Self::new_qsa_layer(ctx, cfg, mtp_dst_max)?;
                if let LayerCache::Qsa {
                    k_cache: dk,
                    v_cache: dv,
                    pending_k: dpk,
                    block_keys: dbk,
                    max_ctx: dmax,
                    offset: doff,
                } = &mut dm
                {
                    copy_qsa_active(
                        &mut batch, sk, sv, spk, sbk, *so, *smax, dk, dv, dpk, dbk, *dmax,
                    )?;
                    *doff = *so;
                }
                dst.mtp_layer = Some(dm);
            }
            Some(LayerCache::QsaFrozenQ8 {
                k_i8,
                v_i8,
                k_scales,
                v_scales,
                pending_k: spk,
                block_keys: sbk,
                orig_max_ctx,
                offset: so,
            }) => {
                let mtp_dst_max = (*so)
                    .saturating_add(256)
                    .next_power_of_two()
                    .clamp(512, (*orig_max_ctx).max(512))
                    .max(dst_max_ctx);
                let mut dm = Self::new_qsa_layer(ctx, cfg, mtp_dst_max)?;
                if let LayerCache::Qsa {
                    k_cache: dk,
                    v_cache: dv,
                    pending_k: dpk,
                    block_keys: dbk,
                    max_ctx: dmax,
                    offset: doff,
                } = &mut dm
                {
                    if *so > 0 {
                        let copy_len = (*so).min(*dmax);
                        pipes.qsa_kv_dequantize_q8(
                            &mut batch,
                            k_i8.view(),
                            v_i8.view(),
                            k_scales.view(),
                            v_scales.view(),
                            dk.view(),
                            dv.view(),
                            QsaKvQ8Params {
                                hk,
                                len: copy_len,
                                src_max_ctx: *so,
                                dst_max_ctx: *dmax,
                                d: hd,
                                pad0: 0,
                            },
                        )?;
                        let cur_blocks = *so / r;
                        if cur_blocks > 0 {
                            let max_blocks = (*orig_max_ctx / r).min(*dmax / r);
                            let copy_blocks = cur_blocks.next_multiple_of(4).min(max_blocks);
                            pipes.copy_bf16_slice(
                                &mut batch,
                                sbk.view(),
                                dbk.view(),
                                0,
                                0,
                                copy_blocks * idx_d,
                            )?;
                        }
                    }
                    copy_buf(&mut batch, spk, dpk)?;
                    *doff = *so;
                }
                dst.mtp_layer = Some(dm);
            }
            Some(LayerCache::QsaPaged {
                k_pool: sk,
                v_pool: sv,
                pending_k: spk,
                block_keys: sbk,
                page_table: spt,
                offset: so,
                ..
            }) => {
                let pcfg =
                    PagedKvConfig::new(spt.max_ctx(), spt.hot_pages(), QsaKvMode::PagedBf16)?;
                let mut dm = Self::new_qsa_paged_layer(ctx, cfg, &pcfg)?;
                if let LayerCache::QsaPaged {
                    k_pool: dk,
                    v_pool: dv,
                    pending_k: dpk,
                    block_keys: dbk,
                    page_table_buf: dpt_buf,
                    page_table: dpt,
                    offset: doff,
                    ..
                } = &mut dm
                {
                    copy_buf(&mut batch, sk, dk)?;
                    copy_buf(&mut batch, sv, dv)?;
                    copy_buf(&mut batch, spk, dpk)?;
                    let cur_blocks = *so / r;
                    if cur_blocks > 0 {
                        let copy_blocks = cur_blocks
                            .next_multiple_of(4)
                            .min(spt.max_ctx() / r)
                            .min(dpt.max_ctx() / r);
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk.view(),
                            dbk.view(),
                            0,
                            0,
                            copy_blocks * idx_d,
                        )?;
                    }
                    *dpt = spt.clone();
                    dpt_buf.write_slice(dpt.logical_to_phys_slice())?;
                    *doff = *so;
                }
                dst.mtp_layer = Some(dm);
            }
            Some(LayerCache::QsaPagedQ4 {
                kv_pool: skv,
                pending_k: spk,
                block_keys_i8: sbk_i8,
                block_scales: sbk_sc,
                page_table: spt,
                cold_store: scs,
                offset: so,
                ..
            }) => {
                let mode = if scs.is_some() {
                    QsaKvMode::PagedQ4Nvme
                } else {
                    QsaKvMode::PagedQ4
                };
                let pcfg = PagedKvConfig::new(spt.max_ctx(), spt.hot_pages(), mode)?;
                let cow_store = match scs {
                    Some(cs) => Some(cs.fork_cow()?),
                    None => None,
                };
                let mut dm = Self::new_qsa_paged_layer_with_store(ctx, cfg, &pcfg, cow_store)?;
                if let LayerCache::QsaPagedQ4 {
                    kv_pool: dkv,
                    pending_k: dpk,
                    block_keys_i8: dbk_i8,
                    block_scales: dbk_sc,
                    page_table_buf: dpt_buf,
                    page_table: dpt,
                    offset: doff,
                    ..
                } = &mut dm
                {
                    copy_buf(&mut batch, skv, dkv)?;
                    copy_buf(&mut batch, spk, dpk)?;
                    let cur_blocks = *so / r;
                    if cur_blocks > 0 {
                        let copy_blocks = cur_blocks
                            .next_multiple_of(4)
                            .min(spt.max_ctx() / r)
                            .min(dpt.max_ctx() / r);
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk_i8.view(),
                            dbk_i8.view(),
                            0,
                            0,
                            copy_blocks * (idx_d / 2),
                        )?;
                        pipes.copy_bf16_slice(
                            &mut batch,
                            sbk_sc.view(),
                            dbk_sc.view(),
                            0,
                            0,
                            copy_blocks,
                        )?;
                    }
                    *dpt = spt.clone();
                    dpt_buf.write_slice(dpt.logical_to_phys_slice())?;
                    *doff = *so;
                }
                dst.mtp_layer = Some(dm);
            }
            _ => {}
        }

        if let Some(lh) = &self.last_h {
            let dh = ctx.alloc_buffer(lh.len_bytes(), Placement::DeviceUntracked)?;
            copy_buf(&mut batch, lh, &dh)?;
            dst.last_h = Some(dh);
        }
        dst.dflash2_tail = self.dflash2_tail.clone();

        batch.commit_and_wait()?;
        Ok(dst)
    }

    /// Returns `true` if any QSA layer inside this cache is stored in frozen symmetric-INT8
    /// `PrefixCache` form (`LayerCache::QsaFrozenQ8`, `clade:DES-477` V4-P3).
    #[must_use]
    pub fn is_qsa_frozen_q8(&self) -> bool {
        self.layers
            .iter()
            .chain(self.mtp_layer.iter())
            .any(|l| matches!(l, LayerCache::QsaFrozenQ8 { .. }))
    }

    /// Compresses dense BF16 QSA layers (`offset >= 64`) in-place into compact symmetric INT8
    /// `LayerCache::QsaFrozenQ8` snapshots (`[HK, offset, D]` INT8 + `[HK, offset]` FP32 scales),
    /// freeing the oversized BF16 buffers immediately and returning net bytes saved
    /// (`clade:DES-477` V4-P3).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or kernel dispatch errors.
    pub fn compress_qsa_to_q8(
        &mut self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        cfg: &TextConfig,
    ) -> Result<usize> {
        if !pipes.has_qsa_kv_q8() {
            return Ok(0);
        }
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let has_compressible = self
            .layers
            .iter()
            .chain(self.mtp_layer.iter())
            .any(|l| matches!(l, LayerCache::Qsa { offset, .. } if *offset >= 64));
        if !has_compressible {
            return Ok(0);
        }

        let mut old_keepalive: Vec<B::Buffer> = Vec::new();
        let mut saved_bytes = 0_usize;
        let mut batch = ctx.begin_concurrent_batch(true)?;

        let mut compress_layer = |layer: &mut LayerCache<B>| -> Result<()> {
            let (orig_max_ctx, offset) = match layer {
                LayerCache::Qsa {
                    max_ctx, offset, ..
                } if *offset >= 64 => (*max_ctx, *offset),
                _ => return Ok(()),
            };
            let q8_bytes = (hk as usize) * (offset as usize) * (hd as usize);
            let sc_bytes = (hk as usize) * (offset as usize) * 4;
            let k_i8 = ctx.alloc_buffer(q8_bytes, Placement::DeviceUntracked)?;
            let v_i8 = ctx.alloc_buffer(q8_bytes, Placement::DeviceUntracked)?;
            let k_scales = ctx.alloc_buffer(sc_bytes, Placement::DeviceUntracked)?;
            let v_scales = ctx.alloc_buffer(sc_bytes, Placement::DeviceUntracked)?;

            let params = QsaKvQ8Params {
                hk,
                len: offset,
                src_max_ctx: orig_max_ctx,
                dst_max_ctx: offset,
                d: hd,
                pad0: 0,
            };
            if let LayerCache::Qsa {
                k_cache, v_cache, ..
            } = layer
            {
                pipes.qsa_kv_quantize_q8(
                    &mut batch,
                    k_cache.view(),
                    v_cache.view(),
                    k_i8.view(),
                    v_i8.view(),
                    k_scales.view(),
                    v_scales.view(),
                    params,
                )?;
            }

            let dummy_p = ctx.alloc_buffer(4, Placement::DeviceUntracked)?;
            let dummy_b = ctx.alloc_buffer(4, Placement::DeviceUntracked)?;
            let old = std::mem::replace(
                layer,
                LayerCache::QsaFrozenQ8 {
                    k_i8,
                    v_i8,
                    k_scales,
                    v_scales,
                    pending_k: dummy_p,
                    block_keys: dummy_b,
                    orig_max_ctx,
                    offset,
                },
            );
            if let (
                LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    pending_k,
                    block_keys,
                    ..
                },
                LayerCache::QsaFrozenQ8 {
                    pending_k: dst_p,
                    block_keys: dst_b,
                    ..
                },
            ) = (old, layer)
            {
                let orig_kv = k_cache.len_bytes() + v_cache.len_bytes();
                let new_kv = q8_bytes * 2 + sc_bytes * 2;
                saved_bytes = saved_bytes.saturating_add(orig_kv.saturating_sub(new_kv));
                *dst_p = pending_k;
                *dst_b = block_keys;
                old_keepalive.push(k_cache);
                old_keepalive.push(v_cache);
            }
            Ok(())
        };

        for layer in &mut self.layers {
            compress_layer(layer)?;
        }
        if let Some(mtp) = self.mtp_layer.as_mut() {
            compress_layer(mtp)?;
        }
        batch.commit_and_wait()?;
        drop(old_keepalive);
        Ok(saved_bytes)
    }

    /// Approximate GPU memory footprint in bytes (for `/v1/state/*` & `PrefixCache` budgets).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = 0_usize;
        for l in &self.layers {
            match l {
                LayerCache::DeltaNet {
                    conv_state,
                    recurrent_state,
                    ple_conv_state,
                    ..
                } => {
                    total += conv_state[0].len_bytes() * 2 + recurrent_state.len_bytes();
                    if let Some(p) = ple_conv_state {
                        total += p[0].len_bytes() * 2;
                    }
                }
                LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    block_keys,
                    ..
                } => {
                    total += k_cache.len_bytes() + v_cache.len_bytes() + block_keys.len_bytes();
                }
                LayerCache::QsaFrozenQ8 {
                    k_i8,
                    v_i8,
                    k_scales,
                    v_scales,
                    block_keys,
                    ..
                } => {
                    total += k_i8.len_bytes()
                        + v_i8.len_bytes()
                        + k_scales.len_bytes()
                        + v_scales.len_bytes()
                        + block_keys.len_bytes();
                }
                LayerCache::QsaPaged {
                    k_pool,
                    v_pool,
                    block_keys,
                    dst_slots_buf,
                    page_table_buf,
                    ..
                } => {
                    total += k_pool.len_bytes()
                        + v_pool.len_bytes()
                        + block_keys.len_bytes()
                        + dst_slots_buf.len_bytes()
                        + page_table_buf.len_bytes();
                }
                LayerCache::QsaPagedQ4 {
                    kv_pool,
                    block_keys_i8,
                    block_scales,
                    dst_slots_buf,
                    page_table_buf,
                    ..
                } => {
                    total += kv_pool.len_bytes()
                        + block_keys_i8.len_bytes()
                        + block_scales.len_bytes()
                        + dst_slots_buf.len_bytes()
                        + page_table_buf.len_bytes();
                }
            }
        }
        if let Some(ref b) = self.host_tok_idx_buf {
            total += b.len_bytes();
        }
        if let Some(ref b) = self.q4_accum_buf {
            total += b.len_bytes();
        }
        total
    }

    /// Returns `true` if this cache uses paged QSA storage (`QsaPaged` or `QsaPagedQ4`).
    #[must_use]
    pub fn is_paged(&self) -> bool {
        self.paged_kv_config().is_some()
    }

    /// Returns the effective paged KV configuration if this cache uses paged QSA layers.
    #[must_use]
    pub fn paged_kv_config(&self) -> Option<PagedKvConfig> {
        self.layers.iter().find_map(|l| match l {
            LayerCache::QsaPaged { page_table, .. } => PagedKvConfig::new(
                self.max_ctx.max(page_table.max_ctx()),
                page_table.hot_pages(),
                QsaKvMode::PagedBf16,
            )
            .ok(),
            LayerCache::QsaPagedQ4 {
                page_table,
                cold_store,
                ..
            } => PagedKvConfig::new(
                self.max_ctx.max(page_table.max_ctx()),
                page_table.hot_pages(),
                if cold_store.is_some() {
                    QsaKvMode::PagedQ4Nvme
                } else {
                    QsaKvMode::PagedQ4
                },
            )
            .ok(),
            _ => None,
        })
    }

    /// Allocates an MTP QSA layer matching this cache's QSA storage mode (contiguous BF16,
    /// paged BF16, paged Q4, or paged Q4 + NVMe).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn new_mtp_layer(&self, ctx: &B, cfg: &TextConfig) -> Result<LayerCache<B>> {
        if let Some(pcfg) = self.paged_kv_config() {
            if pcfg.mode == QsaKvMode::PagedQ4Nvme
                && let Some(sibling_cs) = self.layers.iter().find_map(|l| match l {
                    LayerCache::QsaPagedQ4 {
                        cold_store: Some(cs),
                        ..
                    } => Some(cs),
                    _ => None,
                })
            {
                let mtp_cs = sibling_cs.new_sibling()?;
                return Self::new_qsa_paged_layer_with_store(ctx, cfg, &pcfg, Some(mtp_cs));
            }
            Self::new_qsa_paged_layer(ctx, cfg, &pcfg)
        } else {
            Self::new_qsa_layer(ctx, cfg, self.max_ctx)
        }
    }

    /// Returns a safe prefill chunk size capped so a single chunk never touches more logical pages
    /// than fit simultaneously in the GPU hot pool.
    #[must_use]
    pub fn max_prefill_chunk(&self, default_chunk: usize) -> usize {
        match self.paged_kv_config() {
            Some(cfg) => {
                let max_toks = (cfg.hot_pages.saturating_sub(1).max(1) as usize)
                    .saturating_mul(crate::engine::paged_kv::PAGE_TOKENS as usize);
                default_chunk.min(max_toks).max(1)
            }
            None => default_chunk,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GdnStateDtype;

    #[test]
    fn test_should_compute_gdn_state_bytes_and_parse_env_dtype() {
        assert_eq!(
            GdnStateDtype::Fp32.state_bytes(32, 128, 128),
            Some(2_097_152)
        );
        assert_eq!(
            GdnStateDtype::Fp16.state_bytes(32, 128, 128),
            Some(1_048_576)
        );
        assert_eq!(
            GdnStateDtype::Int8PerRow.state_bytes(32, 128, 128),
            Some(532_480)
        );
        assert_eq!(
            GdnStateDtype::from_env_str("fp32"),
            Some(GdnStateDtype::Fp32)
        );
        assert_eq!(
            GdnStateDtype::from_env_str("fp16"),
            Some(GdnStateDtype::Fp16)
        );
        assert_eq!(
            GdnStateDtype::from_env_str("int8"),
            Some(GdnStateDtype::Int8PerRow)
        );
        assert_eq!(
            GdnStateDtype::from_env_str("int8_per_row"),
            Some(GdnStateDtype::Int8PerRow)
        );
        assert_eq!(GdnStateDtype::from_env_str("unknown"), None);
        assert_eq!(GdnStateDtype::Int8PerRow.storage_mode(), 2);
        assert!(GdnStateDtype::Int8PerRow.is_compact());
        assert!(GdnStateDtype::Fp16.is_compact());
        assert!(!GdnStateDtype::Fp32.is_compact());
    }

    #[test]
    fn test_should_keep_1m_q4_paged_memory_budget_under_1_gib() {
        use crate::engine::paged_kv::{PAGE_TOKENS, q4_page_bytes};
        // Qwen4-35B-A3B exact dimensions:
        // 30 GDN layers + 10 QSA layers (HK=2, D=256, r=4, idx_d=128), max_ctx = 1,048,576,
        // hot_pages = 256 (16,384 hot tokens per QSA layer).
        let max_ctx: usize = 1_048_576;
        let hot_pages: usize = 256;
        let gdn_layers: usize = 30;
        let qsa_layers: usize = 10;

        let page_bytes = q4_page_bytes(2, 256).expect("valid page bytes");
        assert_eq!(page_bytes, 40_960);
        assert_eq!(page_bytes % 4096, 0);

        let gdn_bytes = gdn_layers
            * (GdnStateDtype::Fp16.state_bytes(32, 128, 128).expect("gdn") + 2 * 3 * 8192 * 2);
        let q4_pool_bytes = qsa_layers * hot_pages * page_bytes;
        let max_blocks = max_ctx / 4 + 2;
        let idx_q8_bytes = qsa_layers * max_blocks * (128 + 2);
        let page_table_bytes = qsa_layers * (max_ctx / PAGE_TOKENS as usize) * 4;
        let total_cache_bytes = gdn_bytes + q4_pool_bytes + idx_q8_bytes + page_table_bytes;
        // Must stay comfortably below 1 GiB (1,073,741,824 B), leaving > 500 MiB for scratch/MTP.
        assert!(
            total_cache_bytes < 550 * 1024 * 1024,
            "1M Q4 paged cache bytes {total_cache_bytes} exceeded 550 MiB target"
        );
    }

    #[test]
    fn test_should_trim_dflash2_tail_context_to_sliding_window() {
        let mut tail = super::DFlash2TailContext::new(4);
        tail.push_features(&[1, 2, 3, 4, 5, 6, 7, 8], 3);
        tail.push_features(&[9, 10, 11, 12, 13, 14, 15, 16], 3);
        assert_eq!(
            tail.bf16_features,
            vec![5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        );
        tail.push_tokens(&[10, 20, 30], 3);
        tail.push_tokens(&[40, 50], 3);
        assert_eq!(tail.recent_tokens, vec![30, 40, 50]);
    }
}
