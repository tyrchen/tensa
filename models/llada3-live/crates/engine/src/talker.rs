//! Native Metal / CUDA 28-layer Qwen3 Talker Backbone + 19-layer Temporal Codebook MTP +
//! FeedbackRouter + Scheme-2 FP32 RoPE Delta KV Reindex engine (`clade:RFC-175`, `clade:DES-598`,
//! `clade:PLAN-147`).
//!
//! Executes each 80 ms speech frame (`12.5 Hz`) in a single-submission GPU path using
//! `SharedInferOps` (`qk_norm_rope_scatter_kv`, `causal_gqa_attn`), `SharedMlaOps` (interleaved
//! RoPE & elementwise sigmoid attention gating), and `SharedRopeShiftOps` (Scheme-2 Anchor+Recent
//! KV eviction with FP32 RoPE delta rotation).
#![forbid(unsafe_code)]

use std::{
    collections::{HashSet, VecDeque},
    fmt,
    sync::Arc,
};

use half::bf16;
use rand::{Rng, SeedableRng, rngs::StdRng};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    AudioInferBiasActParams, InferArgmaxParams, InferCausalAttnParams, InferQkRopeParams,
    InferSampleCodec0Params, InferSampleTopKParams, MlaRopeLayout,
};

use crate::{
    config::Llada3TalkerRootConfig,
    error::{Llada3Error, Result},
    ops::Llada3Ops,
    talker_weights::{MtpLayerWeights, TalkerWeights},
};

/// Sampling hyperparameters for Talker Codec0 and 15 residual MTP codebooks.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct TalkerSamplingConfig {
    /// Sampling temperature (`<= 0.0` selects deterministic greedy decoding).
    pub temperature: f32,
    /// Top-K candidate truncation for Codec0 (`50`).
    pub top_k: usize,
    /// Nucleus top-p cutoff for Codec0 (`0.95`).
    pub top_p: f32,
    /// Top-K candidate truncation for residual MTP codebooks (`50`).
    pub mtp_top_k: usize,
    /// Repetition penalty applied to recently generated Codec0 tokens (`1.05`).
    pub repetition_penalty: f32,
    /// Sliding repetition-penalty window length (`64`, `0` = entire chunk).
    pub sliding_seen: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for TalkerSamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.70,
            top_k: 30,
            top_p: 0.90,
            mtp_top_k: 50,
            repetition_penalty: 1.05,
            sliding_seen: 128,
            seed: 43,
        }
    }
}

impl TalkerSamplingConfig {
    /// Deterministic greedy decoding configuration (zero-sync single-CommandList MTP path).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            mtp_top_k: 1,
            repetition_penalty: 1.0,
            sliding_seen: 0,
            seed: 0,
        }
    }
}

/// Outcome of one 80 ms Talker frame step.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TalkerFrameResult {
    /// Emitted one full acoustic frame (`num_codebooks` tokens: `[codec0, res1..resN]`).
    Codes(Vec<u32>),
    /// Segment boundary EOS (`codec_seg_eos_id`) — triggers Scheme-2 KV Reindex between chunks.
    SegmentEos,
    /// Final utterance EOS (`codec_eos_token_id`).
    Eos,
}

struct KvLayerPool<B: Backend> {
    k_pool: B::Buffer,
    v_pool: B::Buffer,
}

/// Bounded-memory GPU KV cache and feedback state for one Talker utterance session.
pub struct TalkerCache<B: Backend> {
    cfg: Llada3TalkerRootConfig,
    max_seq: usize,
    backbone_kv: Vec<KvLayerPool<B>>,
    mtp_kv: Vec<KvLayerPool<B>>,
    backbone_stage_k: B::Buffer,
    backbone_stage_v: B::Buffer,
    mtp_stage_k: B::Buffer,
    mtp_stage_v: B::Buffer,
    /// Current Backbone feedback embedding `[1, hidden]` BF16 (`codec0_emb + sum(fb[1..])`).
    feedback_buf: B::Buffer,
    /// Current MTP detail embedding `[1, hidden]` BF16.
    detail_buf: B::Buffer,
    /// Current valid Backbone KV length.
    kv_len: usize,
    /// Current valid MTP KV length.
    mtp_kv_len: usize,
    /// Immutable prefix length (`plen`).
    prefix_len: usize,
    /// Anchor prefix end (`min(chunk0_end, plen + anchor_frames)`).
    anchor_end: usize,
    /// Number of Scheme-2 RoPE Delta KV Reindex evictions performed.
    evictions: usize,
    /// Recently emitted Codec0 tokens for repetition penalty.
    seen_ring: VecDeque<u32>,
}

impl<B: Backend> fmt::Debug for TalkerCache<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TalkerCache")
            .field("max_seq", &self.max_seq)
            .field("kv_len", &self.kv_len)
            .field("mtp_kv_len", &self.mtp_kv_len)
            .field("prefix_len", &self.prefix_len)
            .field("anchor_end", &self.anchor_end)
            .field("evictions", &self.evictions)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> TalkerCache<B> {
    /// Allocates GPU KV pools for all Backbone and Temporal MTP layers up to `max_seq` frames.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or validation errors.
    pub fn new(dev: &B, cfg: &Llada3TalkerRootConfig, max_seq: usize) -> Result<Self> {
        cfg.validate()?;
        if max_seq < 4 || max_seq > cfg.max_past {
            return Err(Llada3Error::invalid_arg(
                "max_seq",
                format!("must be in 4..={}", cfg.max_past),
            ));
        }
        let tc = &cfg.talker_config;
        let mc = &cfg.mtp_config;
        let bb_kv_bytes = max_seq * tc.num_key_value_heads * tc.head_dim * 2;
        let mut backbone_kv = Vec::with_capacity(tc.num_hidden_layers);
        for _ in 0..tc.num_hidden_layers {
            backbone_kv.push(KvLayerPool {
                k_pool: dev.alloc_zeroed_buffer(bb_kv_bytes, Placement::Device)?,
                v_pool: dev.alloc_zeroed_buffer(bb_kv_bytes, Placement::Device)?,
            });
        }

        let mtp_layers = mc.shared_layers + (mc.num_codebooks - 1);
        let mtp_kv_bytes = max_seq * mc.num_kv_heads * mc.head_dim * 2;
        let mut mtp_kv = Vec::with_capacity(mtp_layers);
        for _ in 0..mtp_layers {
            mtp_kv.push(KvLayerPool {
                k_pool: dev.alloc_zeroed_buffer(mtp_kv_bytes, Placement::Device)?,
                v_pool: dev.alloc_zeroed_buffer(mtp_kv_bytes, Placement::Device)?,
            });
        }

        let bb_stage_rows = cfg.default_keep_recent_frames.max(max_seq);
        let mtp_stage_rows = cfg.default_mtp_keep_recent_frames.max(max_seq);
        Ok(Self {
            cfg: cfg.clone(),
            max_seq,
            backbone_kv,
            mtp_kv,
            backbone_stage_k: dev.alloc_zeroed_buffer(
                bb_stage_rows * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            backbone_stage_v: dev.alloc_zeroed_buffer(
                bb_stage_rows * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            mtp_stage_k: dev.alloc_zeroed_buffer(
                mtp_stage_rows * mc.num_kv_heads * mc.head_dim * 2,
                Placement::Device,
            )?,
            mtp_stage_v: dev.alloc_zeroed_buffer(
                mtp_stage_rows * mc.num_kv_heads * mc.head_dim * 2,
                Placement::Device,
            )?,
            feedback_buf: dev.alloc_zeroed_buffer(tc.hidden_size * 2, Placement::Device)?,
            detail_buf: dev.alloc_zeroed_buffer(tc.hidden_size * 2, Placement::Device)?,
            kv_len: 0,
            mtp_kv_len: 0,
            prefix_len: 0,
            anchor_end: 0,
            evictions: 0,
            seen_ring: VecDeque::new(),
        })
    }

    /// Current valid Backbone KV cache length.
    #[must_use]
    pub const fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// Current valid Temporal MTP KV cache length.
    #[must_use]
    pub const fn mtp_kv_len(&self) -> usize {
        self.mtp_kv_len
    }

    /// Number of Scheme-2 KV Reindex compactions performed so far.
    #[must_use]
    pub const fn evictions(&self) -> usize {
        self.evictions
    }

    /// Resets session counters (e.g., on barge-in `<listen>`).
    pub fn reset(&mut self) {
        self.kv_len = 0;
        self.mtp_kv_len = 0;
        self.prefix_len = 0;
        self.anchor_end = 0;
        self.evictions = 0;
        self.seen_ring.clear();
    }

    /// Sets the anchor prefix end (called after chunk 0 completes).
    pub fn set_anchor_end(&mut self, anchor_end: usize) {
        self.anchor_end = anchor_end.min(self.kv_len);
    }

    /// Applies Scheme-2 Anchor+Recent FP32 RoPE Delta KV Reindex directly on GPU across all
    /// Backbone layers (half-split RoPE) and Temporal MTP layers (interleaved RoPE).
    ///
    /// Returns `true` if Backbone KV compaction actually occurred.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch or synchronization errors.
    pub fn apply_kv_reindex(
        &mut self,
        dev: &B,
        ops: &Llada3Ops<B>,
        chunk_start_kv: usize,
        keep_recent_frames: usize,
        mtp_keep_recent_frames: usize,
    ) -> Result<bool> {
        let recent_start = self
            .anchor_end
            .max(chunk_start_kv.max(self.kv_len.saturating_sub(keep_recent_frames)));
        if recent_start <= self.anchor_end || recent_start >= self.kv_len {
            return Ok(false);
        }

        let tc = &self.cfg.talker_config;
        let mc = &self.cfg.mtp_config;
        let keep = self.kv_len - recent_start;
        let delta = -i32::try_from(recent_start - self.anchor_end)
            .map_err(|_| Llada3Error::invalid_arg("kv_reindex", "delta overflow"))?;

        let bb_kv_w = tc.num_key_value_heads * tc.head_dim;
        let bb_dst_byte_off = self.anchor_end * bb_kv_w * 2;
        let bb_copy_elems = u32::try_from(keep * bb_kv_w)
            .map_err(|_| Llada3Error::invalid_arg("kv_reindex", "backbone copy overflow"))?;

        let mut batch = dev.begin_batch()?;
        for layer_kv in &self.backbone_kv {
            ops.rope_shift.shift_kv_bf16(
                &mut batch,
                layer_kv.k_pool.view(),
                layer_kv.v_pool.view(),
                self.backbone_stage_k.view(),
                self.backbone_stage_v.view(),
                keep,
                tc.num_key_value_heads,
                tc.head_dim,
                recent_start,
                0,
                delta,
                false,
                tc.rope_theta,
            )?;
            batch.barrier()?;
            ops.infer.copy(
                &mut batch,
                self.backbone_stage_k.slice(0, keep * bb_kv_w * 2)?,
                layer_kv.k_pool.slice(bb_dst_byte_off, keep * bb_kv_w * 2)?,
                bb_copy_elems,
            )?;
            ops.infer.copy(
                &mut batch,
                self.backbone_stage_v.slice(0, keep * bb_kv_w * 2)?,
                layer_kv.v_pool.slice(bb_dst_byte_off, keep * bb_kv_w * 2)?,
                bb_copy_elems,
            )?;
            batch.barrier()?;
        }

        let mut new_mtp_len = self.mtp_kv_len;
        if self.mtp_kv_len > self.prefix_len + mtp_keep_recent_frames && mtp_keep_recent_frames > 0
        {
            let m_recent = self.mtp_kv_len - mtp_keep_recent_frames;
            let m_delta = -i32::try_from(m_recent - self.prefix_len)
                .map_err(|_| Llada3Error::invalid_arg("kv_reindex", "mtp delta overflow"))?;
            let m_kv_w = mc.num_kv_heads * mc.head_dim;
            let m_dst_byte_off = self.prefix_len * m_kv_w * 2;
            let m_copy_elems = u32::try_from(mtp_keep_recent_frames * m_kv_w)
                .map_err(|_| Llada3Error::invalid_arg("kv_reindex", "mtp copy overflow"))?;

            for layer_kv in &self.mtp_kv {
                ops.rope_shift.shift_kv_bf16(
                    &mut batch,
                    layer_kv.k_pool.view(),
                    layer_kv.v_pool.view(),
                    self.mtp_stage_k.view(),
                    self.mtp_stage_v.view(),
                    mtp_keep_recent_frames,
                    mc.num_kv_heads,
                    mc.head_dim,
                    m_recent,
                    0,
                    m_delta,
                    true,
                    mc.rope_theta,
                )?;
                batch.barrier()?;
                ops.infer.copy(
                    &mut batch,
                    self.mtp_stage_k
                        .slice(0, mtp_keep_recent_frames * m_kv_w * 2)?,
                    layer_kv
                        .k_pool
                        .slice(m_dst_byte_off, mtp_keep_recent_frames * m_kv_w * 2)?,
                    m_copy_elems,
                )?;
                ops.infer.copy(
                    &mut batch,
                    self.mtp_stage_v
                        .slice(0, mtp_keep_recent_frames * m_kv_w * 2)?,
                    layer_kv
                        .v_pool
                        .slice(m_dst_byte_off, mtp_keep_recent_frames * m_kv_w * 2)?,
                    m_copy_elems,
                )?;
                batch.barrier()?;
            }
            new_mtp_len = self.prefix_len + mtp_keep_recent_frames;
        }

        batch.commit_and_wait()?;
        self.kv_len = self.anchor_end + keep;
        self.mtp_kv_len = new_mtp_len;
        self.evictions = self.evictions.saturating_add(1);
        Ok(true)
    }

    /// Reads raw cached Backbone keys for layer `layer_idx` in `[0..self.kv_len]` as BF16 bytes
    /// (for numerical KV Reindex equivalence verification).
    ///
    /// # Errors
    ///
    /// Propagates bounds or GPU readback errors.
    pub fn read_backbone_k_bf16(&self, dev: &B, layer_idx: usize) -> Result<Vec<u8>> {
        let pool = self
            .backbone_kv
            .get(layer_idx)
            .ok_or_else(|| Llada3Error::invalid_arg("layer_idx", "out of range"))?;
        let tc = &self.cfg.talker_config;
        let bytes = self.kv_len * tc.num_key_value_heads * tc.head_dim * 2;
        let mut out = vec![0u8; bytes];
        if bytes > 0 {
            dev.read_device_bytes_at(&pool.k_pool, 0, &mut out)?;
        }
        Ok(out)
    }

    /// Reads raw cached MTP keys for layer `layer_idx` in `[0..self.mtp_kv_len]` as BF16 bytes.
    ///
    /// # Errors
    ///
    /// Propagates bounds or GPU readback errors.
    pub fn read_mtp_k_bf16(&self, dev: &B, layer_idx: usize) -> Result<Vec<u8>> {
        let pool = self
            .mtp_kv
            .get(layer_idx)
            .ok_or_else(|| Llada3Error::invalid_arg("layer_idx", "out of range"))?;
        let mc = &self.cfg.mtp_config;
        let bytes = self.mtp_kv_len * mc.num_kv_heads * mc.head_dim * 2;
        let mut out = vec![0u8; bytes];
        if bytes > 0 {
            dev.read_device_bytes_at(&pool.k_pool, 0, &mut out)?;
        }
        Ok(out)
    }
}

struct TalkerScratch<B: Backend> {
    max_t: usize,
    // Host-visible upload/readback buffers
    id_in: B::Buffer,
    rope_pos: B::Buffer,
    write_slots: B::Buffer,
    // Backbone scratch
    text_emb_tmp: B::Buffer,
    text_proj_tmp: B::Buffer,
    text_add_buf: B::Buffer,
    hidden: B::Buffer,
    norm: B::Buffer,
    qkv: B::Buffer,
    q_out: B::Buffer,
    attn_out: B::Buffer,
    proj_out: B::Buffer,
    ffn_gate: B::Buffer,
    ffn_up: B::Buffer,
    ffn_mid: B::Buffer,
    final_hidden: B::Buffer,
    codec_logits: B::Buffer,
    // MTP scratch
    mtp_h: B::Buffer,
    mtp_extra: B::Buffer,
    mtp_e: B::Buffer,
    mtp_zero: B::Buffer,
    mtp_merge_in: B::Buffer,
    mtp_merged: B::Buffer,
    mtp_norm: B::Buffer,
    mtp_qkvg: B::Buffer,
    mtp_q_norm: B::Buffer,
    mtp_k_norm: B::Buffer,
    mtp_q_rot: B::Buffer,
    mtp_gate: B::Buffer,
    mtp_attn_out: B::Buffer,
    mtp_proj_out: B::Buffer,
    mtp_ffn_gate: B::Buffer,
    mtp_ffn_up: B::Buffer,
    mtp_ffn_mid: B::Buffer,
    mtp_head_in: B::Buffer,
    mtp_logits: B::Buffer,
    // GPU argmax / Codec0 sampler & FeedbackRouter scratch
    seen_bits: B::Buffer,
    argmax_vals: B::Buffer,
    argmax_idxs: B::Buffer,
    mtp_code_ids: B::Buffer,
    fb_tmp: B::Buffer,
    next_fb: B::Buffer,
    next_detail: B::Buffer,
}

impl<B: Backend> TalkerScratch<B> {
    fn new(dev: &B, cfg: &Llada3TalkerRootConfig, max_t: usize) -> Result<Self> {
        let tc = &cfg.talker_config;
        let mc = &cfg.mtp_config;
        let q_w = tc.num_attention_heads * tc.head_dim;
        let kv_w = tc.num_key_value_heads * tc.head_dim;
        let mq_w = mc.num_heads * mc.head_dim;
        let mkv_w = mc.num_kv_heads * mc.head_dim;
        let mqkvg = mq_w + 2 * mkv_w + if mc.attention_gate { mq_w } else { 0 };
        let argmax_blocks = 32usize;

        Ok(Self {
            max_t,
            id_in: dev.alloc_zeroed_buffer(max_t.max(16) * 4, Placement::Host)?,
            rope_pos: dev.alloc_zeroed_buffer(max_t * 4, Placement::Host)?,
            write_slots: dev.alloc_zeroed_buffer(max_t * 4, Placement::Host)?,
            text_emb_tmp: dev
                .alloc_zeroed_buffer(max_t * tc.text_hidden_size * 2, Placement::Device)?,
            text_proj_tmp: dev
                .alloc_zeroed_buffer(max_t * tc.text_hidden_size * 2, Placement::Device)?,
            text_add_buf: dev.alloc_zeroed_buffer(max_t * tc.hidden_size * 2, Placement::Device)?,
            hidden: dev.alloc_zeroed_buffer(max_t * tc.hidden_size * 2, Placement::Device)?,
            norm: dev.alloc_zeroed_buffer(max_t * tc.hidden_size * 2, Placement::Device)?,
            qkv: dev.alloc_zeroed_buffer(max_t * (q_w + 2 * kv_w) * 2, Placement::Device)?,
            q_out: dev.alloc_zeroed_buffer(max_t * q_w * 2, Placement::Device)?,
            attn_out: dev.alloc_zeroed_buffer(max_t * q_w * 2, Placement::Device)?,
            proj_out: dev.alloc_zeroed_buffer(max_t * tc.hidden_size * 2, Placement::Device)?,
            ffn_gate: dev
                .alloc_zeroed_buffer(max_t * tc.intermediate_size * 2, Placement::Device)?,
            ffn_up: dev.alloc_zeroed_buffer(max_t * tc.intermediate_size * 2, Placement::Device)?,
            ffn_mid: dev
                .alloc_zeroed_buffer(max_t * tc.intermediate_size * 2, Placement::Device)?,
            final_hidden: dev.alloc_zeroed_buffer(max_t * tc.hidden_size * 2, Placement::Device)?,
            codec_logits: dev.alloc_zeroed_buffer(tc.vocab_size * 2, Placement::Host)?,
            mtp_h: dev.alloc_zeroed_buffer(max_t * mc.dim * 2, Placement::Device)?,
            mtp_extra: dev.alloc_zeroed_buffer(max_t * mc.dim * 2, Placement::Device)?,
            mtp_e: dev.alloc_zeroed_buffer(max_t * mc.dim * 2, Placement::Device)?,
            mtp_zero: dev
                .alloc_zeroed_buffer((max_t * mc.dim).max(tc.hidden_size) * 2, Placement::Device)?,
            mtp_merge_in: dev.alloc_zeroed_buffer(max_t * 2 * mc.dim * 2, Placement::Device)?,
            mtp_merged: dev.alloc_zeroed_buffer(max_t * mc.dim * 2, Placement::Device)?,
            mtp_norm: dev.alloc_zeroed_buffer(max_t * mc.dim * 2, Placement::Device)?,
            mtp_qkvg: dev.alloc_zeroed_buffer(max_t * mqkvg * 2, Placement::Device)?,
            mtp_q_norm: dev.alloc_zeroed_buffer(max_t * mq_w * 2, Placement::Device)?,
            mtp_k_norm: dev.alloc_zeroed_buffer(max_t * mkv_w * 2, Placement::Device)?,
            mtp_q_rot: dev.alloc_zeroed_buffer(max_t * mq_w * 2, Placement::Device)?,
            mtp_gate: dev.alloc_zeroed_buffer(max_t * mq_w * 2, Placement::Device)?,
            mtp_attn_out: dev.alloc_zeroed_buffer(max_t * mq_w * 2, Placement::Device)?,
            mtp_proj_out: dev.alloc_zeroed_buffer(max_t * mc.dim * 2, Placement::Device)?,
            mtp_ffn_gate: dev
                .alloc_zeroed_buffer(max_t * mc.intermediate_size * 2, Placement::Device)?,
            mtp_ffn_up: dev
                .alloc_zeroed_buffer(max_t * mc.intermediate_size * 2, Placement::Device)?,
            mtp_ffn_mid: dev
                .alloc_zeroed_buffer(max_t * mc.intermediate_size * 2, Placement::Device)?,
            mtp_head_in: dev.alloc_zeroed_buffer(mc.dim * 2, Placement::Device)?,
            mtp_logits: dev.alloc_zeroed_buffer(mc.vocab_size * 2, Placement::Host)?,
            seen_bits: dev.alloc_zeroed_buffer(128 * 4, Placement::Host)?,
            argmax_vals: dev.alloc_zeroed_buffer(argmax_blocks * 4, Placement::Device)?,
            argmax_idxs: dev.alloc_zeroed_buffer(argmax_blocks * 4, Placement::Device)?,
            mtp_code_ids: dev.alloc_zeroed_buffer(mc.num_codebooks * 4, Placement::Host)?,
            fb_tmp: dev.alloc_zeroed_buffer(tc.hidden_size * 2, Placement::Device)?,
            next_fb: dev.alloc_zeroed_buffer(tc.hidden_size * 2, Placement::Device)?,
            next_detail: dev.alloc_zeroed_buffer(tc.hidden_size * 2, Placement::Device)?,
        })
    }
}

/// Native GPU inference engine for the 28-layer Talker Backbone + 19-layer Temporal MTP +
/// FeedbackRouter.
pub struct TalkerEngine<B: Backend> {
    dev: Arc<B>,
    ops: Arc<Llada3Ops<B>>,
    weights: Arc<TalkerWeights<B>>,
    scratch: TalkerScratch<B>,
}

impl<B: Backend> fmt::Debug for TalkerEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TalkerEngine")
            .field("backbone_layers", &self.weights.backbone_layers.len())
            .field("mtp_shared", &self.weights.mtp_shared.len())
            .field("mtp_residual", &self.weights.mtp_residual.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> TalkerEngine<B> {
    /// Creates a new Talker engine with preallocated GPU scratch up to `max_prefill_tokens`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(
        dev: Arc<B>,
        ops: Arc<Llada3Ops<B>>,
        weights: impl Into<Arc<TalkerWeights<B>>>,
        max_prefill_tokens: usize,
    ) -> Result<Self> {
        let weights = weights.into();
        let max_t = max_prefill_tokens.max(16);
        let scratch = TalkerScratch::new(dev.as_ref(), &weights.cfg, max_t)?;
        Ok(Self {
            dev,
            ops,
            weights,
            scratch,
        })
    }

    /// Returns the Talker configuration.
    #[must_use]
    pub fn config(&self) -> &Llada3TalkerRootConfig {
        &self.weights.cfg
    }

    /// Returns the Talker GPU weights.
    #[must_use]
    pub fn weights(&self) -> &TalkerWeights<B> {
        &self.weights
    }

    /// Returns the shared `tensa-ops` kernel bundle.
    #[must_use]
    pub fn ops(&self) -> &Llada3Ops<B> {
        &self.ops
    }

    /// Allocates a fresh KV cache bounded by `max_seq`.
    ///
    /// # Errors
    ///
    /// Propagates allocation or validation errors.
    pub fn create_cache(&self, max_seq: usize) -> Result<TalkerCache<B>> {
        TalkerCache::new(self.dev.as_ref(), &self.weights.cfg, max_seq)
    }

    /// Prefills a composite Talker utterance header matching upstream
    /// `[role_text..., (ctrl_codec + tts_pad)..., (speaker_codec + tts_pad), (codec_pad +
    /// tts_bos)]` and seeds `feedback = embed_codec(codec_bos)` into `cache`.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on oversized header or propagates GPU errors.
    pub fn prefill_composite_header(
        &mut self,
        role_text_ids: &[u32],
        ctrl_codec_ids: &[u32],
        speaker_codec_id: u32,
        cache: &mut TalkerCache<B>,
    ) -> Result<()> {
        let tc = &self.weights.cfg.talker_config;
        let plen = role_text_ids.len() + ctrl_codec_ids.len() + 2;
        if plen == 0 || plen > self.scratch.max_t {
            return Err(Llada3Error::invalid_arg(
                "header",
                format!(
                    "composite header length {plen} must be in 1..={}",
                    self.scratch.max_t
                ),
            ));
        }
        if plen + 2 > cache.max_seq {
            return Err(Llada3Error::invalid_arg(
                "header",
                "composite header exceeds cache capacity",
            ));
        }
        cache.reset();

        // Build paired text token IDs for every header slot:
        // [role..., tts_pad (for each ctrl), tts_pad (for speaker), tts_bos (for codec_pad)]
        let mut text_ids = Vec::with_capacity(plen);
        text_ids.extend_from_slice(role_text_ids);
        for _ in 0..ctrl_codec_ids.len() + 1 {
            text_ids.push(self.weights.cfg.tts_pad_token_id);
        }
        text_ids.push(self.weights.cfg.tts_bos_token_id);

        // Codec IDs for the suffix slots `[role_len..plen)`: `[ctrl..., speaker, codec_pad]`
        let codec_suffix_len = ctrl_codec_ids.len() + 2;
        let mut codec_ids = Vec::with_capacity(codec_suffix_len);
        codec_ids.extend_from_slice(ctrl_codec_ids);
        codec_ids.push(speaker_codec_id);
        codec_ids.push(tc.codec_pad_id);

        let positions: Vec<u32> = (0..plen as u32).collect();
        write_u32_buf(&mut self.scratch.id_in, &text_ids)?;
        write_u32_buf(&mut self.scratch.rope_pos, &positions)?;
        write_u32_buf(&mut self.scratch.write_slots, &positions)?;

        {
            let mut batch = self.dev.begin_batch()?;
            Self::encode_embed_text(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                plen,
                self.scratch.hidden.slice(0, plen * tc.hidden_size * 2)?,
            )?;
            batch.commit_and_wait()?;
        }

        // Add codec embeddings onto suffix positions `[role_len..plen)`
        write_u32_buf(&mut self.scratch.id_in, &codec_ids)?;
        {
            let mut batch = self.dev.begin_batch()?;
            self.ops.embed_bf16(
                &mut batch,
                self.scratch.id_in.slice(0, codec_suffix_len * 4)?,
                self.weights.codec_embedding.view(),
                self.scratch
                    .text_add_buf
                    .slice(0, codec_suffix_len * tc.hidden_size * 2)?,
                codec_suffix_len,
                tc.hidden_size,
                tc.vocab_size,
            )?;
            batch.barrier()?;
            let role_off = role_text_ids.len() * tc.hidden_size * 2;
            self.ops.infer.residual_add(
                &mut batch,
                self.scratch
                    .hidden
                    .slice(role_off, codec_suffix_len * tc.hidden_size * 2)?,
                self.scratch
                    .text_add_buf
                    .slice(0, codec_suffix_len * tc.hidden_size * 2)?,
                (codec_suffix_len * tc.hidden_size) as u32,
            )?;
            batch.barrier()?;
            Self::encode_backbone(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                0,
                plen,
                cache,
                false,
            )?;
            Self::encode_mtp_prefill(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                plen,
                cache,
            )?;
            batch.commit_and_wait()?;
        }

        self.set_feedback_codec(tc.codec_bos_id, cache)?;
        cache.kv_len = plen;
        cache.mtp_kv_len = plen;
        cache.prefix_len = plen;
        cache.anchor_end = plen;
        Ok(())
    }

    /// Prefills a speaker/role header of `text_ids` and seeds `feedback = embed_codec(codec_bos)`
    /// into `cache` (runs Backbone + 19-layer Temporal MTP prefix in one GPU submission).
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on empty or oversized prefix, or propagates GPU errors.
    pub fn prefill_prefix(&mut self, text_ids: &[u32], cache: &mut TalkerCache<B>) -> Result<()> {
        if text_ids.is_empty() || text_ids.len() > self.scratch.max_t {
            return Err(Llada3Error::invalid_arg(
                "text_ids",
                format!("prefix length must be in 1..={}", self.scratch.max_t),
            ));
        }
        let plen = text_ids.len();
        if plen + 2 > cache.max_seq {
            return Err(Llada3Error::invalid_arg(
                "text_ids",
                "prefix exceeds cache capacity",
            ));
        }
        cache.reset();
        let tc = &self.weights.cfg.talker_config;

        write_u32_buf(&mut self.scratch.id_in, text_ids)?;
        let positions: Vec<u32> = (0..plen as u32).collect();
        write_u32_buf(&mut self.scratch.rope_pos, &positions)?;
        write_u32_buf(&mut self.scratch.write_slots, &positions)?;

        let mut batch = self.dev.begin_batch()?;
        // 1. Project text prefix embeddings into `scratch.hidden`
        Self::encode_embed_text(
            &self.ops,
            &self.weights,
            &self.scratch,
            &mut batch,
            plen,
            self.scratch.hidden.view(),
        )?;
        // 2. Run 28L Talker Backbone
        Self::encode_backbone(
            &self.ops,
            &self.weights,
            &self.scratch,
            &mut batch,
            0,
            plen,
            cache,
            false,
        )?;
        // 3. Prefill 19L Temporal MTP with `has_audio = false`
        Self::encode_mtp_prefill(
            &self.ops,
            &self.weights,
            &self.scratch,
            &mut batch,
            plen,
            cache,
        )?;
        batch.commit_and_wait()?;

        // 4. Initialize feedback = codec_bos_emb, detail = 0
        self.set_feedback_codec(tc.codec_bos_id, cache)?;
        cache.kv_len = plen;
        cache.mtp_kv_len = plen;
        cache.prefix_len = plen;
        cache.anchor_end = plen;
        Ok(())
    }

    /// Sets `cache.feedback_buf = embed_codec(codec_id)` and zeros `cache.detail_buf` (used at
    /// utterance start with `codec_bos_id` and after `SegmentEos` with `codec_seg_eos_id`).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    pub fn set_feedback_codec(&mut self, codec_id: u32, cache: &mut TalkerCache<B>) -> Result<()> {
        let tc = &self.weights.cfg.talker_config;
        write_u32_buf(&mut self.scratch.id_in, &[codec_id])?;
        let mut batch = self.dev.begin_batch()?;
        self.ops.embed_bf16(
            &mut batch,
            self.scratch.id_in.slice(0, 4)?,
            self.weights.codec_embedding.view(),
            cache.feedback_buf.view(),
            1,
            tc.hidden_size,
            tc.vocab_size,
        )?;
        // Zero detail_buf by copying zeros from zeroed scratch slice
        self.ops.infer.copy(
            &mut batch,
            self.scratch.mtp_zero.slice(0, tc.hidden_size * 2)?,
            cache.detail_buf.view(),
            tc.hidden_size as u32,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Runs one 80 ms streaming Talker frame step (Backbone + Codec0 sampling + 19-layer Temporal
    /// MTP + FeedbackRouter).
    ///
    /// When `sampling.temperature <= 0.0` (greedy), the entire 19-layer Temporal MTP + argmax +
    /// FeedbackRouter runs in **one single GPU CommandList** with zero intermediate host syncs.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::KvCacheOverflow`] if `cache` is full or propagates GPU errors.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frame(
        &mut self,
        text_token_id: u32,
        allow_eos: bool,
        allow_seg_eos: bool,
        sampling: &TalkerSamplingConfig,
        rng: &mut StdRng,
        cache: &mut TalkerCache<B>,
    ) -> Result<TalkerFrameResult> {
        let tc = &self.weights.cfg.talker_config;
        let mc = &self.weights.cfg.mtp_config;
        if cache.kv_len + 1 >= cache.max_seq || cache.mtp_kv_len + 1 >= cache.max_seq {
            return Err(Llada3Error::ContextExhausted {
                required: cache.kv_len.max(cache.mtp_kv_len) + 1,
                capacity: cache.max_seq,
            });
        }

        // Fast zero-sync single-CommandList path: when neither EOS nor SegmentEos is allowed,
        // `codec0` is guaranteed to lie in `0..mc.vocab_size` so Backbone 28L + GPU Codec0
        // sampling (with repetition bitmask + top-k + top-p) + 19L Temporal MTP + FeedbackRouter
        // all execute inside ONE single CommandList (`1` commit_and_wait per 80 ms frame!).
        let can_fuse_single_batch = !allow_eos
            && !allow_seg_eos
            && mc.vocab_size <= 4096
            && (sampling.temperature <= 0.0
                || (sampling.top_k > 0
                    && sampling.top_k <= 64
                    && sampling.mtp_top_k > 0
                    && sampling.mtp_top_k <= 64));

        write_u32_buf(&mut self.scratch.id_in, &[text_token_id])?;
        let pos_u = cache.kv_len as u32;
        write_u32_buf(&mut self.scratch.rope_pos, &[pos_u])?;
        write_u32_buf(&mut self.scratch.write_slots, &[pos_u])?;

        if can_fuse_single_batch {
            let has_rep = !cache.seen_ring.is_empty()
                && sampling.repetition_penalty > 0.0
                && sampling.repetition_penalty != 1.0;
            if has_rep {
                let mut bits = [0u32; 128];
                for &id in &cache.seen_ring {
                    let idx = id as usize;
                    if idx < mc.vocab_size {
                        bits[idx >> 5] |= 1u32 << (idx & 31);
                    }
                }
                write_u32_buf(&mut self.scratch.seen_bits, &bits)?;
            }

            let inv_t = if sampling.temperature <= 0.0 {
                0.0
            } else {
                1.0 / sampling.temperature
            };
            let codec0_seed: u64 = rng.random();
            let mut batch = self.dev.begin_batch()?;
            Self::encode_embed_text(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                1,
                self.scratch.text_add_buf.view(),
            )?;
            batch.barrier()?;
            self.ops.infer.copy(
                &mut batch,
                cache.feedback_buf.view(),
                self.scratch.hidden.slice(0, tc.hidden_size * 2)?,
                tc.hidden_size as u32,
            )?;
            batch.barrier()?;
            self.ops.infer.residual_add(
                &mut batch,
                self.scratch.hidden.slice(0, tc.hidden_size * 2)?,
                self.scratch.text_add_buf.slice(0, tc.hidden_size * 2)?,
                tc.hidden_size as u32,
            )?;
            batch.barrier()?;
            Self::encode_backbone(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                cache.kv_len,
                1,
                cache,
                true,
            )?;
            self.ops.infer.sample_codec0(
                &mut batch,
                self.scratch.codec_logits.view(),
                self.scratch.seen_bits.view(),
                self.scratch.mtp_code_ids.slice(0, 4)?,
                InferSampleCodec0Params {
                    n_acoustic: mc.vocab_size as u32,
                    top_k: sampling.top_k.min(mc.vocab_size) as u32,
                    inv_temperature: inv_t,
                    top_p: sampling.top_p,
                    repetition_penalty: sampling.repetition_penalty,
                    seed_lo: codec0_seed as u32,
                    seed_hi: (codec0_seed >> 32) as u32,
                    has_seen_mask: u32::from(has_rep),
                },
            )?;
            batch.barrier()?;
            self.encode_mtp_and_feedback_in_batch(&mut batch, sampling, rng, cache)?;
            batch.commit_and_wait()?;

            let mut raw = vec![0u8; mc.num_codebooks * 4];
            self.dev
                .read_device_bytes_at(&self.scratch.mtp_code_ids, 0, &mut raw)?;
            let codes: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let codec0 = codes[0];
            let cap = if sampling.sliding_seen > 0 {
                sampling.sliding_seen
            } else {
                mc.vocab_size
            };
            if cache.seen_ring.len() >= cap {
                cache.seen_ring.pop_front();
            }
            cache.seen_ring.push_back(codec0);
            cache.kv_len += 1;
            cache.mtp_kv_len += 1;
            return Ok(TalkerFrameResult::Codes(codes));
        }

        // Step 1 (host-checked EOS / SegmentEos path): Backbone step in 1 CommandList
        {
            let mut batch = self.dev.begin_batch()?;
            Self::encode_embed_text(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                1,
                self.scratch.text_add_buf.view(),
            )?;
            batch.barrier()?;
            self.ops.infer.copy(
                &mut batch,
                cache.feedback_buf.view(),
                self.scratch.hidden.slice(0, tc.hidden_size * 2)?,
                tc.hidden_size as u32,
            )?;
            batch.barrier()?;
            self.ops.infer.residual_add(
                &mut batch,
                self.scratch.hidden.slice(0, tc.hidden_size * 2)?,
                self.scratch.text_add_buf.slice(0, tc.hidden_size * 2)?,
                tc.hidden_size as u32,
            )?;
            batch.barrier()?;
            Self::encode_backbone(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                cache.kv_len,
                1,
                cache,
                true,
            )?;
            batch.commit_and_wait()?;
        }

        // Sample Codec0 from `codec_logits`
        let logits_f32 =
            read_bf16_as_f32(self.dev.as_ref(), &self.scratch.codec_logits, tc.vocab_size)?;
        let codec0 = sample_codec0(
            &logits_f32,
            &cache.seen_ring,
            allow_eos,
            allow_seg_eos,
            mc.vocab_size,
            tc.codec_eos_token_id,
            tc.codec_seg_eos_id,
            sampling,
            rng,
        );

        if codec0 == tc.codec_eos_token_id {
            return Ok(TalkerFrameResult::Eos);
        }
        if codec0 == tc.codec_seg_eos_id {
            cache.kv_len += 1;
            cache.seen_ring.clear();
            self.set_feedback_codec(tc.codec_seg_eos_id, cache)?;
            return Ok(TalkerFrameResult::SegmentEos);
        }

        // Update seen repetition window (bounded even when `sliding_seen == 0`)
        let cap = if sampling.sliding_seen > 0 {
            sampling.sliding_seen
        } else {
            mc.vocab_size
        };
        if cache.seen_ring.len() >= cap {
            cache.seen_ring.pop_front();
        }
        cache.seen_ring.push_back(codec0);

        // Step 2: 19-layer Temporal MTP + FeedbackRouter
        let codes = if sampling.temperature <= 0.0 {
            self.run_mtp_greedy_single_batch(codec0, cache)?
        } else {
            self.run_mtp_sampled(codec0, sampling, rng, cache)?
        };

        cache.kv_len += 1;
        cache.mtp_kv_len += 1;
        Ok(TalkerFrameResult::Codes(codes))
    }

    /// Encodes all 19 Temporal MTP layers, GPU-side greedy argmax or Top-K stochastic sampling,
    /// and FeedbackRouter directly into an active `batch` (expects `mtp_code_ids[0]` to already
    /// hold `codec0` on GPU).
    fn encode_mtp_and_feedback_in_batch(
        &self,
        batch: &mut B::Batch,
        sampling: &TalkerSamplingConfig,
        rng: &mut StdRng,
        cache: &TalkerCache<B>,
    ) -> Result<()> {
        let tc = &self.weights.cfg.talker_config;
        let mc = &self.weights.cfg.mtp_config;
        let n_res = mc.num_codebooks - 1;
        let m_pos = cache.mtp_kv_len;
        let greedy = sampling.temperature <= 0.0;
        let inv_t = if greedy {
            0.0
        } else {
            1.0 / sampling.temperature
        };
        let argmax_blocks = 32u32.min((mc.vocab_size as u32).div_ceil(256)).max(1);

        self.ops.linear_weight(
            batch,
            &self.weights.mtp_hidden_proj,
            self.scratch.final_hidden.slice(0, tc.hidden_size * 2)?,
            self.scratch.mtp_h.slice(0, mc.dim * 2)?,
            1,
        )?;
        self.ops.linear_weight(
            batch,
            &self.weights.mtp_detail_proj,
            cache.detail_buf.view(),
            self.scratch.mtp_extra.slice(0, mc.dim * 2)?,
            1,
        )?;
        batch.barrier()?;

        let mut kv_idx = 0usize;
        for (j, layer) in self.weights.mtp_shared.iter().enumerate() {
            Self::encode_mtp_layer(
                &self.ops,
                mc,
                layer,
                &self.scratch,
                batch,
                Some(self.scratch.mtp_code_ids.slice(0, 4)?),
                j == 0,
                m_pos,
                1,
                &cache.mtp_kv[kv_idx],
            )?;
            kv_idx += 1;
        }

        for (k, (layer, head)) in self
            .weights
            .mtp_residual
            .iter()
            .zip(self.weights.mtp_heads.iter())
            .enumerate()
        {
            Self::encode_mtp_layer(
                &self.ops,
                mc,
                layer,
                &self.scratch,
                batch,
                Some(self.scratch.mtp_code_ids.slice(k * 4, 4)?),
                false,
                m_pos,
                1,
                &cache.mtp_kv[kv_idx],
            )?;
            kv_idx += 1;

            let head_in_view = if mc.residual_stream
                && let Some(ref fn_w) = layer.final_norm
            {
                self.ops.rmsnorm_bf16(
                    batch,
                    self.scratch.mtp_h.slice(0, mc.dim * 2)?,
                    fn_w.view(),
                    self.scratch.mtp_head_in.view(),
                    1,
                    mc.dim,
                    mc.norm_eps,
                )?;
                batch.barrier()?;
                self.scratch.mtp_head_in.view()
            } else {
                self.scratch.mtp_h.slice(0, mc.dim * 2)?
            };

            self.ops
                .linear_weight(batch, head, head_in_view, self.scratch.mtp_logits.view(), 1)?;
            batch.barrier()?;
            if greedy {
                self.ops.infer.argmax_two_stage(
                    batch,
                    self.scratch.mtp_logits.view(),
                    self.scratch.argmax_vals.view(),
                    self.scratch.argmax_idxs.view(),
                    self.scratch.mtp_code_ids.slice((k + 1) * 4, 4)?,
                    InferArgmaxParams {
                        m: 1,
                        n: mc.vocab_size as u32,
                        num_blocks: argmax_blocks,
                    },
                )?;
            } else {
                let seed: u64 = rng.random();
                self.ops.infer.sample_topk(
                    batch,
                    self.scratch.mtp_logits.view(),
                    self.scratch.mtp_code_ids.slice((k + 1) * 4, 4)?,
                    InferSampleTopKParams {
                        n: mc.vocab_size as u32,
                        top_k: sampling.mtp_top_k.min(mc.vocab_size) as u32,
                        inv_temperature: inv_t,
                        seed_lo: seed as u32,
                        seed_hi: (seed >> 32) as u32,
                        pad0: 0,
                    },
                )?;
            }
            batch.barrier()?;
        }

        Self::encode_feedback_router(&self.ops, &self.weights, &self.scratch, batch, n_res, cache)
    }

    /// Runs the entire 19-layer Temporal MTP + GPU argmax + FeedbackRouter in ONE CommandList.
    fn run_mtp_greedy_single_batch(
        &mut self,
        codec0: u32,
        cache: &mut TalkerCache<B>,
    ) -> Result<Vec<u32>> {
        let mc = &self.weights.cfg.mtp_config;
        write_u32_buf(&mut self.scratch.mtp_code_ids, &[codec0])?;
        let mut batch = self.dev.begin_batch()?;
        let mut dummy_rng = make_talker_rng(0);
        let greedy_cfg = TalkerSamplingConfig {
            temperature: 0.0,
            ..TalkerSamplingConfig::default()
        };
        self.encode_mtp_and_feedback_in_batch(&mut batch, &greedy_cfg, &mut dummy_rng, cache)?;
        batch.commit_and_wait()?;

        let mut raw = vec![0u8; mc.num_codebooks * 4];
        self.dev
            .read_device_bytes_at(&self.scratch.mtp_code_ids, 0, &mut raw)?;
        let codes = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        Ok(codes)
    }

    /// Runs all 19 Temporal MTP layers + GPU-side Top-K stochastic sampling + FeedbackRouter
    /// inside ONE single CommandList (eliminates 15 per-codebook host sync roundtrips per frame).
    fn run_mtp_sampled(
        &mut self,
        codec0: u32,
        sampling: &TalkerSamplingConfig,
        rng: &mut StdRng,
        cache: &mut TalkerCache<B>,
    ) -> Result<Vec<u32>> {
        let tc = &self.weights.cfg.talker_config;
        let mc = &self.weights.cfg.mtp_config;
        let n_res = mc.num_codebooks - 1;
        let m_pos = cache.mtp_kv_len;

        // Fast zero-sync single-CommandList GPU path when vocab <= 4096 and top_k in 1..=64
        if mc.vocab_size <= 4096 && sampling.mtp_top_k > 0 && sampling.mtp_top_k <= 64 {
            write_u32_buf(&mut self.scratch.mtp_code_ids, &[codec0])?;
            let mut batch = self.dev.begin_batch()?;
            self.encode_mtp_and_feedback_in_batch(&mut batch, sampling, rng, cache)?;
            batch.commit_and_wait()?;

            let mut raw = vec![0u8; mc.num_codebooks * 4];
            self.dev
                .read_device_bytes_at(&self.scratch.mtp_code_ids, 0, &mut raw)?;
            let codes = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            return Ok(codes);
        }

        // Fallback host-sampled path for out-of-range vocab_size or top_k > 64
        let mut codes = Vec::with_capacity(mc.num_codebooks);
        codes.push(codec0);
        write_u32_buf(&mut self.scratch.mtp_code_ids, &[codec0])?;

        // Run projections + 4 shared layers in 1 CommandList
        {
            let mut batch = self.dev.begin_batch()?;
            self.ops.linear_weight(
                &mut batch,
                &self.weights.mtp_hidden_proj,
                self.scratch.final_hidden.slice(0, tc.hidden_size * 2)?,
                self.scratch.mtp_h.slice(0, mc.dim * 2)?,
                1,
            )?;
            self.ops.linear_weight(
                &mut batch,
                &self.weights.mtp_detail_proj,
                cache.detail_buf.view(),
                self.scratch.mtp_extra.slice(0, mc.dim * 2)?,
                1,
            )?;
            batch.barrier()?;
            for (j, layer) in self.weights.mtp_shared.iter().enumerate() {
                Self::encode_mtp_layer(
                    &self.ops,
                    mc,
                    layer,
                    &self.scratch,
                    &mut batch,
                    Some(self.scratch.mtp_code_ids.slice(0, 4)?),
                    j == 0,
                    m_pos,
                    1,
                    &cache.mtp_kv[j],
                )?;
            }
            batch.commit_and_wait()?;
        }

        // Run each residual codebook layer + top-k sample
        for (k, (layer, head)) in self
            .weights
            .mtp_residual
            .iter()
            .zip(self.weights.mtp_heads.iter())
            .enumerate()
        {
            let prev_id = *codes.last().unwrap_or(&codec0);
            write_u32_buf_at(&mut self.scratch.mtp_code_ids, k * 4, &[prev_id])?;
            {
                let mut batch = self.dev.begin_batch()?;
                Self::encode_mtp_layer(
                    &self.ops,
                    mc,
                    layer,
                    &self.scratch,
                    &mut batch,
                    Some(self.scratch.mtp_code_ids.slice(k * 4, 4)?),
                    false,
                    m_pos,
                    1,
                    &cache.mtp_kv[mc.shared_layers + k],
                )?;
                let head_in_view = if mc.residual_stream
                    && let Some(ref fn_w) = layer.final_norm
                {
                    self.ops.rmsnorm_bf16(
                        &mut batch,
                        self.scratch.mtp_h.slice(0, mc.dim * 2)?,
                        fn_w.view(),
                        self.scratch.mtp_head_in.view(),
                        1,
                        mc.dim,
                        mc.norm_eps,
                    )?;
                    batch.barrier()?;
                    self.scratch.mtp_head_in.view()
                } else {
                    self.scratch.mtp_h.slice(0, mc.dim * 2)?
                };
                self.ops.linear_weight(
                    &mut batch,
                    head,
                    head_in_view,
                    self.scratch.mtp_logits.view(),
                    1,
                )?;
                batch.commit_and_wait()?;
            }
            let logits_f32 =
                read_bf16_as_f32(self.dev.as_ref(), &self.scratch.mtp_logits, mc.vocab_size)?;
            let chosen = sample_topk(&logits_f32, sampling.temperature, sampling.mtp_top_k, rng);
            codes.push(chosen);
        }

        // Write all sampled codes and update FeedbackRouter in 1 CommandList
        write_u32_buf(&mut self.scratch.mtp_code_ids, &codes)?;
        {
            let mut batch = self.dev.begin_batch()?;
            Self::encode_feedback_router(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                n_res,
                cache,
            )?;
            batch.commit_and_wait()?;
        }

        Ok(codes)
    }

    fn encode_embed_text(
        ops: &Llada3Ops<B>,
        w: &TalkerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        seq_len: usize,
        out_view: B::View<'_>,
    ) -> Result<()> {
        let tc = &w.cfg.talker_config;
        ops.embed_bf16(
            batch,
            s.id_in.slice(0, seq_len * 4)?,
            w.text_embedding.view(),
            s.text_emb_tmp.slice(0, seq_len * tc.text_hidden_size * 2)?,
            seq_len,
            tc.text_hidden_size,
            tc.text_vocab_size,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &w.text_projection.fc1,
            s.text_emb_tmp.slice(0, seq_len * tc.text_hidden_size * 2)?,
            s.text_proj_tmp
                .slice(0, seq_len * tc.text_hidden_size * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        if let Some(ref bias1) = w.text_projection.fc1_bias {
            ops.audio.add_bias_act(
                batch,
                s.text_proj_tmp
                    .slice(0, seq_len * tc.text_hidden_size * 2)?,
                bias1.view(),
                ops.dummy_view(),
                AudioInferBiasActParams {
                    m: seq_len as u32,
                    n: tc.text_hidden_size as u32,
                    mode: 0,
                },
            )?;
            batch.barrier()?;
        }
        ops.audio.silu_act(
            batch,
            s.text_proj_tmp
                .slice(0, seq_len * tc.text_hidden_size * 2)?,
            (seq_len * tc.text_hidden_size) as u32,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &w.text_projection.fc2,
            s.text_proj_tmp
                .slice(0, seq_len * tc.text_hidden_size * 2)?,
            B::reborrow(out_view),
            seq_len,
        )?;
        batch.barrier()?;
        if let Some(ref bias2) = w.text_projection.fc2_bias {
            ops.audio.add_bias_act(
                batch,
                out_view,
                bias2.view(),
                ops.dummy_view(),
                AudioInferBiasActParams {
                    m: seq_len as u32,
                    n: tc.hidden_size as u32,
                    mode: 0,
                },
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_backbone(
        ops: &Llada3Ops<B>,
        w: &TalkerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        start_pos: usize,
        seq_len: usize,
        cache: &TalkerCache<B>,
        compute_logits: bool,
    ) -> Result<()> {
        let tc = &w.cfg.talker_config;
        let h = tc.hidden_size;
        let q_w = tc.num_attention_heads * tc.head_dim;
        let kv_w = tc.num_key_value_heads * tc.head_dim;
        let qkv_w = q_w + 2 * kv_w;
        let scale = 1.0 / (tc.head_dim as f32).sqrt();

        for (idx, layer) in w.backbone_layers.iter().enumerate() {
            ops.rmsnorm_bf16(
                batch,
                s.hidden.slice(0, seq_len * h * 2)?,
                layer.input_norm.view(),
                s.norm.slice(0, seq_len * h * 2)?,
                seq_len,
                h,
                tc.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.linear_weight(
                batch,
                &layer.qkv_proj,
                s.norm.slice(0, seq_len * h * 2)?,
                s.qkv.slice(0, seq_len * qkv_w * 2)?,
                seq_len,
            )?;
            batch.barrier()?;
            ops.infer.qk_norm_rope_scatter_kv(
                batch,
                s.qkv.slice(0, seq_len * qkv_w * 2)?,
                layer.q_norm.view(),
                layer.k_norm.view(),
                s.rope_pos.slice(0, seq_len * 4)?,
                s.write_slots.slice(0, seq_len * 4)?,
                s.q_out.slice(0, seq_len * q_w * 2)?,
                cache.backbone_kv[idx].k_pool.view(),
                cache.backbone_kv[idx].v_pool.view(),
                InferQkRopeParams {
                    m: seq_len as u32,
                    n_heads: tc.num_attention_heads as u32,
                    n_kv: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    eps: tc.rms_norm_eps,
                    rope_theta: tc.rope_theta,
                    has_qk_norm: 1,
                },
            )?;
            batch.barrier()?;
            ops.infer.causal_gqa_attn(
                batch,
                s.q_out.slice(0, seq_len * q_w * 2)?,
                cache.backbone_kv[idx].k_pool.view(),
                cache.backbone_kv[idx].v_pool.view(),
                s.attn_out.slice(0, seq_len * q_w * 2)?,
                InferCausalAttnParams {
                    m: seq_len as u32,
                    start_pos: start_pos as u32,
                    n_heads: tc.num_attention_heads as u32,
                    n_kv: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    scale,
                },
            )?;
            batch.barrier()?;
            ops.linear_weight(
                batch,
                &layer.o_proj,
                s.attn_out.slice(0, seq_len * q_w * 2)?,
                s.proj_out.slice(0, seq_len * h * 2)?,
                seq_len,
            )?;
            batch.barrier()?;
            ops.infer.residual_add(
                batch,
                s.hidden.slice(0, seq_len * h * 2)?,
                s.proj_out.slice(0, seq_len * h * 2)?,
                (seq_len * h) as u32,
            )?;
            batch.barrier()?;

            // SwiGLU MLP
            ops.rmsnorm_bf16(
                batch,
                s.hidden.slice(0, seq_len * h * 2)?,
                layer.post_norm.view(),
                s.norm.slice(0, seq_len * h * 2)?,
                seq_len,
                h,
                tc.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.linear_weight(
                batch,
                &layer.gate_proj,
                s.norm.slice(0, seq_len * h * 2)?,
                s.ffn_gate.slice(0, seq_len * tc.intermediate_size * 2)?,
                seq_len,
            )?;
            ops.linear_weight(
                batch,
                &layer.up_proj,
                s.norm.slice(0, seq_len * h * 2)?,
                s.ffn_up.slice(0, seq_len * tc.intermediate_size * 2)?,
                seq_len,
            )?;
            batch.barrier()?;
            ops.swiglu_bf16(
                batch,
                s.ffn_gate.slice(0, seq_len * tc.intermediate_size * 2)?,
                s.ffn_up.slice(0, seq_len * tc.intermediate_size * 2)?,
                s.ffn_mid.slice(0, seq_len * tc.intermediate_size * 2)?,
                seq_len * tc.intermediate_size,
            )?;
            batch.barrier()?;
            ops.linear_weight(
                batch,
                &layer.down_proj,
                s.ffn_mid.slice(0, seq_len * tc.intermediate_size * 2)?,
                s.proj_out.slice(0, seq_len * h * 2)?,
                seq_len,
            )?;
            batch.barrier()?;
            ops.infer.residual_add(
                batch,
                s.hidden.slice(0, seq_len * h * 2)?,
                s.proj_out.slice(0, seq_len * h * 2)?,
                (seq_len * h) as u32,
            )?;
            batch.barrier()?;
        }

        ops.rmsnorm_bf16(
            batch,
            s.hidden.slice(0, seq_len * h * 2)?,
            w.backbone_norm.view(),
            s.final_hidden.slice(0, seq_len * h * 2)?,
            seq_len,
            h,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        if compute_logits {
            let last_off = (seq_len - 1) * h * 2;
            ops.linear_weight(
                batch,
                &w.codec_head,
                s.final_hidden.slice(last_off, h * 2)?,
                s.codec_logits.view(),
                1,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    fn encode_mtp_prefill(
        ops: &Llada3Ops<B>,
        w: &TalkerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        seq_len: usize,
        cache: &TalkerCache<B>,
    ) -> Result<()> {
        let tc = &w.cfg.talker_config;
        let mc = &w.cfg.mtp_config;
        ops.linear_weight(
            batch,
            &w.mtp_hidden_proj,
            s.final_hidden.slice(0, seq_len * tc.hidden_size * 2)?,
            s.mtp_h.slice(0, seq_len * mc.dim * 2)?,
            seq_len,
        )?;
        ops.infer.copy(
            batch,
            s.mtp_zero.slice(0, seq_len * mc.dim * 2)?,
            s.mtp_extra.slice(0, seq_len * mc.dim * 2)?,
            (seq_len * mc.dim) as u32,
        )?;
        batch.barrier()?;

        let mut kv_idx = 0usize;
        for (i, layer) in w.mtp_shared.iter().enumerate() {
            Self::encode_mtp_layer(
                ops,
                mc,
                layer,
                s,
                batch,
                None,
                i == 0,
                0,
                seq_len,
                &cache.mtp_kv[kv_idx],
            )?;
            kv_idx += 1;
        }
        for layer in &w.mtp_residual {
            Self::encode_mtp_layer(
                ops,
                mc,
                layer,
                s,
                batch,
                None,
                false,
                0,
                seq_len,
                &cache.mtp_kv[kv_idx],
            )?;
            kv_idx += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_layer(
        ops: &Llada3Ops<B>,
        mc: &crate::config::TemporalMtpConfig,
        layer: &MtpLayerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        code_ids_view: Option<B::View<'_>>,
        add_extra: bool,
        start_pos: usize,
        seq_len: usize,
        layer_kv: &KvLayerPool<B>,
    ) -> Result<()> {
        let dim = mc.dim;
        let q_w = mc.num_heads * mc.head_dim;
        let kv_w = mc.num_kv_heads * mc.head_dim;
        let qkvg_w = q_w + 2 * kv_w + if mc.attention_gate { q_w } else { 0 };
        let scale = 1.0 / (mc.head_dim as f32).sqrt();

        // 1. Code embedding + optional extra detail
        if let Some(ids) = code_ids_view {
            ops.embed_bf16(
                batch,
                ids,
                layer.embedding.view(),
                s.mtp_e.slice(0, seq_len * dim * 2)?,
                seq_len,
                dim,
                mc.vocab_size,
            )?;
        } else {
            ops.infer.copy(
                batch,
                s.mtp_zero.slice(0, seq_len * dim * 2)?,
                s.mtp_e.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
        }
        batch.barrier()?;
        if add_extra {
            ops.infer.residual_add(
                batch,
                s.mtp_e.slice(0, seq_len * dim * 2)?,
                s.mtp_extra.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
            batch.barrier()?;
        }

        // 2. Merge(concat(e_norm(e), h_norm(h)))
        for t in 0..seq_len {
            let row_off = t * dim * 2;
            let merge_off = t * 2 * dim * 2;
            ops.rmsnorm_bf16(
                batch,
                s.mtp_e.slice(row_off, dim * 2)?,
                layer.e_norm.view(),
                s.mtp_merge_in.slice(merge_off, dim * 2)?,
                1,
                dim,
                mc.norm_eps,
            )?;
            ops.rmsnorm_bf16(
                batch,
                s.mtp_h.slice(row_off, dim * 2)?,
                layer.h_norm.view(),
                s.mtp_merge_in.slice(merge_off + dim * 2, dim * 2)?,
                1,
                dim,
                mc.norm_eps,
            )?;
        }
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &layer.merge,
            s.mtp_merge_in.slice(0, seq_len * 2 * dim * 2)?,
            s.mtp_merged.slice(0, seq_len * dim * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        if mc.residual_stream {
            ops.infer.residual_add(
                batch,
                s.mtp_h.slice(0, seq_len * dim * 2)?,
                s.mtp_merged.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
        } else {
            ops.infer.copy(
                batch,
                s.mtp_merged.slice(0, seq_len * dim * 2)?,
                s.mtp_h.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
        }
        batch.barrier()?;

        // 3. Temporal Attention (qkvg + QK-Norm + interleaved RoPE + GQA + sigmoid gate)
        ops.rmsnorm_bf16(
            batch,
            s.mtp_h.slice(0, seq_len * dim * 2)?,
            layer.attn_norm.view(),
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            seq_len,
            dim,
            mc.norm_eps,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &layer.qkvg,
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            s.mtp_qkvg.slice(0, seq_len * qkvg_w * 2)?,
            seq_len,
        )?;
        batch.barrier()?;

        for t in 0..seq_len {
            let row_b = t * qkvg_w * 2;
            ops.rmsnorm_bf16(
                batch,
                s.mtp_qkvg.slice(row_b, q_w * 2)?,
                layer.q_norm.view(),
                s.mtp_q_norm.slice(t * q_w * 2, q_w * 2)?,
                mc.num_heads,
                mc.head_dim,
                mc.norm_eps,
            )?;
            ops.rmsnorm_bf16(
                batch,
                s.mtp_qkvg.slice(row_b + q_w * 2, kv_w * 2)?,
                layer.k_norm.view(),
                s.mtp_k_norm.slice(t * kv_w * 2, kv_w * 2)?,
                mc.num_kv_heads,
                mc.head_dim,
                mc.norm_eps,
            )?;
            ops.infer.copy(
                batch,
                s.mtp_qkvg.slice(row_b + (q_w + kv_w) * 2, kv_w * 2)?,
                layer_kv
                    .v_pool
                    .slice((start_pos + t) * kv_w * 2, kv_w * 2)?,
                kv_w as u32,
            )?;
            if mc.attention_gate {
                ops.infer.copy(
                    batch,
                    s.mtp_qkvg.slice(row_b + (q_w + 2 * kv_w) * 2, q_w * 2)?,
                    s.mtp_gate.slice(t * q_w * 2, q_w * 2)?,
                    q_w as u32,
                )?;
            }
        }
        batch.barrier()?;

        ops.mla.rope_bf16(
            batch,
            s.mtp_q_norm.slice(0, seq_len * q_w * 2)?,
            s.mtp_q_rot.slice(0, seq_len * q_w * 2)?,
            seq_len,
            mc.num_heads,
            mc.head_dim,
            start_pos,
            MlaRopeLayout::InterleavedToInterleaved,
            mc.rope_theta,
        )?;
        ops.mla.rope_bf16(
            batch,
            s.mtp_k_norm.slice(0, seq_len * kv_w * 2)?,
            layer_kv
                .k_pool
                .slice(start_pos * kv_w * 2, seq_len * kv_w * 2)?,
            seq_len,
            mc.num_kv_heads,
            mc.head_dim,
            start_pos,
            MlaRopeLayout::InterleavedToInterleaved,
            mc.rope_theta,
        )?;
        batch.barrier()?;

        ops.infer.causal_gqa_attn(
            batch,
            s.mtp_q_rot.slice(0, seq_len * q_w * 2)?,
            layer_kv.k_pool.view(),
            layer_kv.v_pool.view(),
            s.mtp_attn_out.slice(0, seq_len * q_w * 2)?,
            InferCausalAttnParams {
                m: seq_len as u32,
                start_pos: start_pos as u32,
                n_heads: mc.num_heads as u32,
                n_kv: mc.num_kv_heads as u32,
                head_dim: mc.head_dim as u32,
                scale,
            },
        )?;
        batch.barrier()?;

        if mc.attention_gate {
            ops.mla.head_gate_bf16(
                batch,
                s.mtp_attn_out.slice(0, seq_len * q_w * 2)?,
                s.mtp_gate.slice(0, seq_len * q_w * 2)?,
                seq_len,
                q_w,
                1,
            )?;
            batch.barrier()?;
        }

        ops.linear_weight(
            batch,
            &layer.out_proj,
            s.mtp_attn_out.slice(0, seq_len * q_w * 2)?,
            s.mtp_proj_out.slice(0, seq_len * dim * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        ops.infer.residual_add(
            batch,
            s.mtp_h.slice(0, seq_len * dim * 2)?,
            s.mtp_proj_out.slice(0, seq_len * dim * 2)?,
            (seq_len * dim) as u32,
        )?;
        batch.barrier()?;

        // 4. SwiGLU FFN
        ops.rmsnorm_bf16(
            batch,
            s.mtp_h.slice(0, seq_len * dim * 2)?,
            layer.ffn_norm.view(),
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            seq_len,
            dim,
            mc.norm_eps,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &layer.gate,
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            s.mtp_ffn_gate
                .slice(0, seq_len * mc.intermediate_size * 2)?,
            seq_len,
        )?;
        ops.linear_weight(
            batch,
            &layer.up,
            s.mtp_norm.slice(0, seq_len * dim * 2)?,
            s.mtp_ffn_up.slice(0, seq_len * mc.intermediate_size * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        ops.swiglu_bf16(
            batch,
            s.mtp_ffn_gate
                .slice(0, seq_len * mc.intermediate_size * 2)?,
            s.mtp_ffn_up.slice(0, seq_len * mc.intermediate_size * 2)?,
            s.mtp_ffn_mid.slice(0, seq_len * mc.intermediate_size * 2)?,
            seq_len * mc.intermediate_size,
        )?;
        batch.barrier()?;
        ops.linear_weight(
            batch,
            &layer.down,
            s.mtp_ffn_mid.slice(0, seq_len * mc.intermediate_size * 2)?,
            s.mtp_proj_out.slice(0, seq_len * dim * 2)?,
            seq_len,
        )?;
        batch.barrier()?;
        ops.infer.residual_add(
            batch,
            s.mtp_h.slice(0, seq_len * dim * 2)?,
            s.mtp_proj_out.slice(0, seq_len * dim * 2)?,
            (seq_len * dim) as u32,
        )?;
        batch.barrier()?;

        if !mc.residual_stream
            && let Some(ref fn_w) = layer.final_norm
        {
            ops.rmsnorm_bf16(
                batch,
                s.mtp_h.slice(0, seq_len * dim * 2)?,
                fn_w.view(),
                s.mtp_norm.slice(0, seq_len * dim * 2)?,
                seq_len,
                dim,
                mc.norm_eps,
            )?;
            batch.barrier()?;
            ops.infer.copy(
                batch,
                s.mtp_norm.slice(0, seq_len * dim * 2)?,
                s.mtp_h.slice(0, seq_len * dim * 2)?,
                (seq_len * dim) as u32,
            )?;
            batch.barrier()?;
        }

        Ok(())
    }

    fn encode_feedback_router(
        ops: &Llada3Ops<B>,
        w: &TalkerWeights<B>,
        s: &TalkerScratch<B>,
        batch: &mut B::Batch,
        n_res: usize,
        cache: &TalkerCache<B>,
    ) -> Result<()> {
        let tc = &w.cfg.talker_config;
        let mc = &w.cfg.mtp_config;
        let h = tc.hidden_size;

        // next_fb = codec_embedding[codec0]
        ops.embed_bf16(
            batch,
            s.mtp_code_ids.slice(0, 4)?,
            w.codec_embedding.view(),
            s.next_fb.view(),
            1,
            h,
            tc.vocab_size,
        )?;
        ops.infer.copy(
            batch,
            s.mtp_zero.slice(0, h * 2)?,
            s.next_detail.view(),
            h as u32,
        )?;
        batch.barrier()?;

        for k in 0..n_res {
            let codebook_idx = k + 1;
            ops.embed_bf16(
                batch,
                s.mtp_code_ids.slice(codebook_idx * 4, 4)?,
                w.feedback_embeddings[k].view(),
                s.fb_tmp.view(),
                1,
                h,
                mc.vocab_size,
            )?;
            batch.barrier()?;
            if codebook_idx < w.cfg.feedback_codebooks {
                ops.infer
                    .residual_add(batch, s.next_fb.view(), s.fb_tmp.view(), h as u32)?;
            } else {
                ops.infer
                    .residual_add(batch, s.next_detail.view(), s.fb_tmp.view(), h as u32)?;
            }
            batch.barrier()?;
        }

        ops.infer
            .copy(batch, s.next_fb.view(), cache.feedback_buf.view(), h as u32)?;
        ops.infer.copy(
            batch,
            s.next_detail.view(),
            cache.detail_buf.view(),
            h as u32,
        )?;
        batch.barrier()?;
        Ok(())
    }
}

fn write_u32_buf<D: DeviceBuffer<B>, B: Backend>(buf: &mut D, vals: &[u32]) -> Result<()> {
    buf.write_slice(vals)?;
    Ok(())
}

fn write_u32_buf_at<D: DeviceBuffer<B>, B: Backend>(
    buf: &mut D,
    offset: usize,
    vals: &[u32],
) -> Result<()> {
    let dst = buf.as_mut_bytes()?;
    let end = offset.saturating_add(vals.len() * 4);
    if end > dst.len() {
        return Err(Llada3Error::invalid_arg(
            "write_u32_buf_at",
            "write exceeds buffer length",
        ));
    }
    for (i, &v) in vals.iter().enumerate() {
        let p = offset + i * 4;
        dst[p..p + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

/// Creates a seeded deterministic PRNG for Talker sampling.
#[must_use]
pub fn make_talker_rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

fn read_bf16_as_f32<B: Backend>(dev: &B, buf: &B::Buffer, len: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; len * 2];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b).to_f32())
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn sample_codec0(
    logits: &[f32],
    seen: &VecDeque<u32>,
    allow_eos: bool,
    allow_seg_eos: bool,
    acoustic_vocab: usize,
    eos_id: u32,
    seg_eos_id: u32,
    cfg: &TalkerSamplingConfig,
    rng: &mut StdRng,
) -> u32 {
    let mut x = logits.to_vec();
    if cfg.repetition_penalty != 1.0 && cfg.repetition_penalty > 0.0 && !seen.is_empty() {
        // Penalize each unique seen token at most once (matches upstream boolean `seen_mask`).
        let unique: HashSet<u32> = seen.iter().copied().collect();
        for id in unique {
            if let Some(slot) = x.get_mut(id as usize) {
                if *slot < 0.0 {
                    *slot *= cfg.repetition_penalty;
                } else {
                    *slot /= cfg.repetition_penalty;
                }
            }
        }
    }

    for (idx, v) in x.iter_mut().enumerate() {
        let id = idx as u32;
        let allowed = idx < acoustic_vocab
            || (allow_eos && id == eos_id)
            || (allow_seg_eos && id == seg_eos_id);
        if !allowed {
            *v = f32::NEG_INFINITY;
        }
    }

    if cfg.temperature <= 0.0 {
        return argmax_f32(&x);
    }

    let inv_t = 1.0 / cfg.temperature;
    let mut pairs: Vec<(usize, f32)> = x
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let topk_applied = cfg.top_k > 0 && cfg.top_k < pairs.len();
    if topk_applied {
        pairs.truncate(cfg.top_k);
    }

    let max_v = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = pairs.iter().map(|&(i, v)| (i, (v - max_v).exp())).collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 {
        return probs[0].0 as u32;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    if topk_applied && cfg.top_p < 1.0 && cfg.top_p > 0.0 {
        let mut cum = 0.0_f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            if cum > cfg.top_p && keep > 0 {
                break;
            }
            cum += p;
            keep += 1;
        }
        probs.truncate(keep.max(1));
        let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
        if renorm > 0.0 {
            for (_, p) in &mut probs {
                *p /= renorm;
            }
        }
    }

    let u: f32 = rng.random_range(0.0_f32..1.0_f32);
    let mut acc = 0.0_f32;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            return idx as u32;
        }
    }
    probs.last().map_or(0, |&(i, _)| i as u32)
}

fn sample_topk(logits: &[f32], temperature: f32, top_k: usize, rng: &mut StdRng) -> u32 {
    if temperature <= 0.0 {
        return argmax_f32(logits);
    }
    let inv_t = 1.0 / temperature;
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 && top_k < pairs.len() {
        pairs.truncate(top_k);
    }
    let max_v = pairs[0].1;
    let weights: Vec<(usize, f32)> = pairs.iter().map(|&(i, v)| (i, (v - max_v).exp())).collect();
    let sum: f32 = weights.iter().map(|(_, w)| *w).sum();
    if sum <= 0.0 {
        return weights[0].0 as u32;
    }
    let u: f32 = rng.random_range(0.0_f32..1.0_f32) * sum;
    let mut acc = 0.0_f32;
    for &(idx, w) in &weights {
        acc += w;
        if u <= acc {
            return idx as u32;
        }
    }
    weights.last().map_or(0, |&(i, _)| i as u32)
}

fn argmax_f32(xs: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}
