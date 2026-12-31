//! Per-session KV / GDN recurrent state (`LmState`), speculative verification scratch
//! (`SpecVerifyCapture`), and multi-row stage logits (`StageBlockLogits`).

use tensa_ops::{DecodeStepGraph, DecodeStepGraphStats};

use super::LoopedQwen35Config;
use crate::{
    lm::error::{LmError, LmResult},
    metal_runtime::{
        DeviceContext, MetalBuffer, MetalContext, ScratchArena, gdn_attn::gdn_wy_scratch_bytes,
    },
};

/// Per-logical-visit mutable recurrent / KV cache state.
#[derive(Debug)]
pub(super) enum VisitState {
    Gdn {
        conv_state: MetalBuffer,
        recurrent_state_f32: MetalBuffer,
        has_conv_state: bool,
    },
    FullAttn {
        k_cache: MetalBuffer,
        v_cache: MetalBuffer,
    },
}

/// Mutable sequence state for one active Looped Qwen3.5 generation session.
#[derive(Debug)]
pub struct LmState {
    pub(super) visits: Vec<VisitState>,
    pub(super) arena: ScratchArena,
    pub(super) tok_buf: MetalBuffer,
    pub(super) pos_dev: MetalBuffer,
    pub(super) kv_len_dev: MetalBuffer,
    pub(super) pos: usize,
    pub(super) max_seq_len: usize,
    pub(super) decode_graph: DecodeStepGraph<DeviceContext>,
}

impl LmState {
    const PREFILL_CHUNK: usize = 256;

    /// Allocates independent per-logical-visit KV caches, strict-FP32 GDN states, and a reusable
    /// scratch arena for zero-allocation decoding.
    ///
    /// # Errors
    /// Returns [`LmError::Metal`] if buffer allocation fails.
    pub fn new(ctx: &MetalContext, cfg: &LoopedQwen35Config) -> LmResult<Self> {
        let map = cfg.logical_layer_map();
        let mut visits = Vec::with_capacity(map.len());
        let conv_dim = cfg.gdn_conv_dim();
        let conv_state_bytes = (cfg.gdn_conv_kernel - 1)
            .saturating_mul(conv_dim)
            .saturating_mul(2);
        let rec_state_bytes = cfg
            .gdn_num_v_heads
            .saturating_mul(cfg.gdn_head_k_dim)
            .saturating_mul(cfg.gdn_head_v_dim)
            .saturating_mul(4);
        let kv_cache_bytes = cfg
            .max_seq_len
            .saturating_mul(cfg.num_kv_heads)
            .saturating_mul(cfg.head_dim)
            .saturating_mul(2);

        for phys in map {
            if cfg.is_full_attention(phys) {
                visits.push(VisitState::FullAttn {
                    k_cache: ctx.alloc_buffer(kv_cache_bytes)?,
                    v_cache: ctx.alloc_buffer(kv_cache_bytes)?,
                });
            } else {
                visits.push(VisitState::Gdn {
                    conv_state: ctx.buffer_from_bytes(&vec![0u8; conv_state_bytes])?,
                    recurrent_state_f32: ctx.buffer_from_bytes(&vec![0u8; rec_state_bytes])?,
                    has_conv_state: false,
                });
            }
        }

        // Scratch arena sized cleanly for prefill chunks (including Chunkwise WY GDN scratch)
        // and single-step decode.
        let wy_bytes = gdn_wy_scratch_bytes(
            Self::PREFILL_CHUNK,
            cfg.gdn_num_v_heads,
            cfg.gdn_head_k_dim,
            cfg.gdn_head_v_dim,
        );
        let arena_bytes = (64 * 1024 * 1024usize).max(wy_bytes.saturating_add(48 * 1024 * 1024));
        let arena = ScratchArena::new(ctx, arena_bytes)?;
        let tok_buf = ctx.alloc_buffer(Self::PREFILL_CHUNK * 4)?;
        let pos_dev = ctx.alloc_buffer(4)?;
        let kv_len_dev = ctx.alloc_buffer(4)?;
        Ok(Self {
            visits,
            arena,
            tok_buf,
            pos_dev,
            kv_len_dev,
            pos: 0,
            max_seq_len: cfg.max_seq_len,
            decode_graph: DecodeStepGraph::new(ctx.shared_context()),
        })
    }

    /// Zero-update CUDA decode graph capture/replay telemetry counters for this session state.
    #[must_use]
    pub const fn decode_graph_stats(&self) -> DecodeStepGraphStats {
        self.decode_graph.stats()
    }

    /// Enables or disables zero-update CUDA decode graph capture/replay for this session state.
    pub fn set_decode_graph_enabled(&mut self, enabled: bool) {
        self.decode_graph.set_enabled(enabled);
    }

    /// Current cached sequence length in tokens.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Resets position and zeroes all GDN recurrent and conv states for a fresh generation.
    ///
    /// # Errors
    /// Returns [`LmError::Metal`] if zeroing fails.
    pub fn reset(&mut self) -> LmResult<()> {
        self.pos = 0;
        self.arena.reset();
        self.decode_graph.invalidate();
        for v in &mut self.visits {
            if let VisitState::Gdn {
                conv_state,
                recurrent_state_f32,
                has_conv_state,
            } = v
            {
                let conv_zeros = vec![0u8; conv_state.byte_len()];
                conv_state.write_bytes(0, &conv_zeros)?;
                let rec_zeros = vec![0u8; recurrent_state_f32.byte_len()];
                recurrent_state_f32.write_bytes(0, &rec_zeros)?;
                *has_conv_state = false;
            }
        }
        Ok(())
    }
}

/// Reusable GPU scratch capturing per-GDN-visit inputs and target layer taps during
/// non-destructive speculative verification so [`super::LoopedQwen35Model::commit_verified_prefix`]
/// advances GDN recurrent & conv states by exact `keep_len` tokens with zero linear re-compute.
#[derive(Debug)]
pub struct SpecVerifyCapture {
    pub(super) max_width: usize,
    pub(super) gdn_qkv: Vec<MetalBuffer>,
    pub(super) gdn_mixed: Vec<MetalBuffer>,
    pub(super) gdn_b: Vec<MetalBuffer>,
    pub(super) gdn_a: Vec<MetalBuffer>,
    pub(super) dummy_conv_out: MetalBuffer,
    pub(super) dummy_gdn_y: MetalBuffer,
    pub(super) taps_cat: MetalBuffer,
    pub(super) num_taps: usize,
    hidden_size: usize,
    pub(super) last_width: usize,
}

impl SpecVerifyCapture {
    /// Allocates reusable speculative verification capture buffers for `cfg` up to `max_width`
    /// tokens per round (`<= 8` for `ACE-Music-V1-Flash`).
    ///
    /// # Errors
    /// Returns [`LmError::Metal`] if buffer allocation fails.
    pub fn new(
        ctx: &MetalContext,
        cfg: &LoopedQwen35Config,
        max_width: usize,
        num_taps: usize,
    ) -> LmResult<Self> {
        let max_w = max_width.max(1);
        let n_taps = num_taps.max(1);
        let conv_dim = cfg.gdn_conv_dim();
        let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
        let gdn_visits = cfg
            .logical_layer_map()
            .into_iter()
            .filter(|&p| !cfg.is_full_attention(p))
            .count();

        let mut gdn_qkv = Vec::with_capacity(gdn_visits);
        let mut gdn_mixed = Vec::with_capacity(gdn_visits);
        let mut gdn_b = Vec::with_capacity(gdn_visits);
        let mut gdn_a = Vec::with_capacity(gdn_visits);
        for _ in 0..gdn_visits {
            gdn_qkv.push(ctx.alloc_buffer(max_w * conv_dim * 2)?);
            gdn_mixed.push(ctx.alloc_buffer(max_w * conv_dim * 2)?);
            gdn_b.push(ctx.alloc_buffer(max_w * cfg.gdn_num_v_heads * 2)?);
            gdn_a.push(ctx.alloc_buffer(max_w * cfg.gdn_num_v_heads * 2)?);
        }
        let dummy_conv_out = ctx.alloc_buffer(max_w * conv_dim * 2)?;
        let dummy_gdn_y = ctx.alloc_buffer(max_w * val_dim * 4)?;
        let taps_cat = ctx.alloc_buffer(max_w * n_taps * cfg.hidden_size * 2)?;
        Ok(Self {
            max_width: max_w,
            gdn_qkv,
            gdn_mixed,
            gdn_b,
            gdn_a,
            dummy_conv_out,
            dummy_gdn_y,
            taps_cat,
            num_taps: n_taps,
            hidden_size: cfg.hidden_size,
            last_width: 0,
        })
    }

    /// Returns a GPU slice covering the leading `keep_len` rows of captured concatenated target
    /// taps (`[keep_len, num_taps * hidden_size]` BF16) for feeding
    /// `DSparkDrafter::update_context`.
    ///
    /// # Errors
    /// Returns [`LmError::Config`] if `keep_len > last_width`.
    pub fn taps_slice(&self, keep_len: usize) -> LmResult<crate::metal_runtime::BufferSlice<'_>> {
        if keep_len > self.last_width {
            return Err(LmError::Config(format!(
                "requested {keep_len} tap rows exceeds last verified width {}",
                self.last_width
            )));
        }
        let row_bytes = self.num_taps * self.hidden_size * 2;
        Ok(self.taps_cat.subslice(0, keep_len * row_bytes)?)
    }
}

/// Multi-row stage-sliced logits returned by speculative block verification and drafting.
#[derive(Debug, Clone)]
pub enum StageBlockLogits {
    /// `Stage::Music` sliced logits (`[rows, music_count]` plus per-row `eos` and `im_end`).
    Music {
        /// Number of rows.
        rows: usize,
        /// Number of music vocabulary entries (`last_music_id - first_music_id + 1`).
        music_count: usize,
        /// Flattened `[rows, music_count]` FP32 music logits.
        music: Vec<f32>,
        /// Per-row `eos_token_id` FP32 logits (`[rows]`).
        eos: Vec<f32>,
        /// Per-row `im_end_token_id` FP32 logits (`[rows]`).
        im_end: Vec<f32>,
    },
    /// Full-vocabulary `[rows, vocab_size]` FP32 logits (`Stage::Plan` / `Stage::Abc`).
    Full {
        /// Number of rows.
        rows: usize,
        /// Vocabulary size (`vocab.vocab_size`).
        vocab_size: usize,
        /// Flattened `[rows, vocab_size]` FP32 logits.
        logits: Vec<f32>,
    },
}
