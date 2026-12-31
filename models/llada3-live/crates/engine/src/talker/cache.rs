//! Bounded-memory GPU KV caches, Scheme-2 RoPE Delta KV Reindex, and scratch buffers for Talker.

use std::{collections::VecDeque, fmt};

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};

use crate::{
    config::Llada3TalkerRootConfig,
    error::{Llada3Error, Result},
    ops::Llada3Ops,
};

pub(super) struct KvLayerPool<B: Backend> {
    pub(super) k_pool: B::Buffer,
    pub(super) v_pool: B::Buffer,
}

/// Bounded-memory GPU KV cache and feedback state for one Talker utterance session.
pub struct TalkerCache<B: Backend> {
    cfg: Llada3TalkerRootConfig,
    pub(super) max_seq: usize,
    pub(super) backbone_kv: Vec<KvLayerPool<B>>,
    pub(super) mtp_kv: Vec<KvLayerPool<B>>,
    backbone_stage_k: B::Buffer,
    backbone_stage_v: B::Buffer,
    mtp_stage_k: B::Buffer,
    mtp_stage_v: B::Buffer,
    /// Current Backbone feedback embedding `[1, hidden]` BF16 (`codec0_emb + sum(fb[1..])`).
    pub(super) feedback_buf: B::Buffer,
    /// Current MTP detail embedding `[1, hidden]` BF16.
    pub(super) detail_buf: B::Buffer,
    /// Current valid Backbone KV length.
    pub(super) kv_len: usize,
    /// Current valid MTP KV length.
    pub(super) mtp_kv_len: usize,
    /// Immutable prefix length (`plen`).
    pub(super) prefix_len: usize,
    /// Anchor prefix end (`min(chunk0_end, plen + anchor_frames)`).
    pub(super) anchor_end: usize,
    /// Number of Scheme-2 RoPE Delta KV Reindex evictions performed.
    evictions: usize,
    /// Recently emitted Codec0 tokens for repetition penalty.
    pub(super) seen_ring: VecDeque<u32>,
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

pub(super) struct TalkerScratch<B: Backend> {
    pub(super) max_t: usize,
    // Host-visible upload/readback buffers
    pub(super) id_in: B::Buffer,
    pub(super) rope_pos: B::Buffer,
    pub(super) write_slots: B::Buffer,
    // Backbone scratch
    pub(super) text_emb_tmp: B::Buffer,
    pub(super) text_proj_tmp: B::Buffer,
    pub(super) text_add_buf: B::Buffer,
    pub(super) hidden: B::Buffer,
    pub(super) norm: B::Buffer,
    pub(super) qkv: B::Buffer,
    pub(super) q_out: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) proj_out: B::Buffer,
    pub(super) ffn_gate: B::Buffer,
    pub(super) ffn_up: B::Buffer,
    pub(super) ffn_mid: B::Buffer,
    pub(super) final_hidden: B::Buffer,
    pub(super) codec_logits: B::Buffer,
    // MTP scratch
    pub(super) mtp_h: B::Buffer,
    pub(super) mtp_extra: B::Buffer,
    pub(super) mtp_e: B::Buffer,
    pub(super) mtp_zero: B::Buffer,
    pub(super) mtp_merge_in: B::Buffer,
    pub(super) mtp_merged: B::Buffer,
    pub(super) mtp_norm: B::Buffer,
    pub(super) mtp_qkvg: B::Buffer,
    pub(super) mtp_q_norm: B::Buffer,
    pub(super) mtp_k_norm: B::Buffer,
    pub(super) mtp_q_rot: B::Buffer,
    pub(super) mtp_gate: B::Buffer,
    pub(super) mtp_attn_out: B::Buffer,
    pub(super) mtp_proj_out: B::Buffer,
    pub(super) mtp_ffn_gate: B::Buffer,
    pub(super) mtp_ffn_up: B::Buffer,
    pub(super) mtp_ffn_mid: B::Buffer,
    pub(super) mtp_head_in: B::Buffer,
    pub(super) mtp_logits: B::Buffer,
    // GPU argmax / Codec0 sampler & FeedbackRouter scratch
    pub(super) seen_bits: B::Buffer,
    pub(super) argmax_vals: B::Buffer,
    pub(super) argmax_idxs: B::Buffer,
    pub(super) mtp_code_ids: B::Buffer,
    pub(super) fb_tmp: B::Buffer,
    pub(super) next_fb: B::Buffer,
    pub(super) next_detail: B::Buffer,
}

impl<B: Backend> TalkerScratch<B> {
    pub(super) fn new(dev: &B, cfg: &Llada3TalkerRootConfig, max_t: usize) -> Result<Self> {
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
