//! Looped Qwen3.5-2B language model on native Apple Metal 3/4 (`clade:DES-438`, `clade:RES-186`).
//!
//! Expands 24 physical layers (`18 GDN + 6 Full Attention`) into `16 + 8 * loop_depth` logical
//! visits with orthogonal boundary injection (`orthoinj`), strict-FP32 GDN recurrent state per
//! logical visit, and 32,770-row sliced LM head in the `music` stage.

use std::sync::Arc;

use half::bf16;
use rayon::prelude::*;
use tensa_ops::{DecodeStepGraph, DecodeStepGraphStats, decode_graph_key};

use crate::{
    core::{LoopDepth, Stage, WeightPrecision},
    lm::{
        error::{LmError, LmResult},
        sampler::VocabLayout,
    },
    metal_runtime::{
        DeviceContext, LinearWeight, MetalBuffer, MetalContext, MetalResidencySet,
        QUANT_GROUP_SIZE, SafetensorsReader, ScratchArena,
        gdn_attn::{
            CausalConv1dParams, GdnScanParams, SdpaParams, encode_causal_conv1d_silu_bf16,
            encode_gdn_chunkwise_wy_f32, encode_gdn_recurrent_scan_f32, encode_kv_cache_write_bf16,
            encode_kv_cache_write_devpos_bf16, encode_partial_rope_bf16,
            encode_partial_rope_devpos_bf16, encode_sdpa_gqa_gated_bf16,
            encode_sdpa_gqa_gated_devlen_bf16, encode_split_q_gate_bf16, gdn_wy_scratch_bytes,
        },
        ops::{
            encode_add_bf16, encode_add_rmsnorm_offset_bf16, encode_bf16_to_f32,
            encode_embed_lookup_bf16, encode_embed_lookup_int4_g32_bf16, encode_linear,
            encode_linear_bf16, encode_linear_int4_g32_slices, encode_loop_ortho_inject_bf16,
            encode_loop_ortho_inject_devpos_bf16, encode_rmsnorm_gated_bf16,
            encode_rmsnorm_offset_bf16, encode_scale_rows_bf16_by_f32, encode_scatter_tap_bf16,
            encode_swiglu_split_bf16,
        },
    },
};

/// Architectural hyperparameters for Looped Qwen3.5 (`ACE-Music-V1-Flash`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopedQwen35Config {
    /// Model hidden size (`2048`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate size (`6144`).
    pub intermediate_size: usize,
    /// Number of physical layers (`24`).
    pub num_physical_layers: usize,
    /// Index of prelude end / recurrent core start (`8`).
    pub core_start: usize,
    /// Index of recurrent core end / coda start (`16`).
    pub core_end: usize,
    /// Interval for full attention layers (`4`: physical layers 3, 7, 11, 15, 19, 23).
    pub full_attention_interval: usize,
    /// Full attention query heads (`8`).
    pub num_q_heads: usize,
    /// Full attention key/value heads (`2`).
    pub num_kv_heads: usize,
    /// Full attention head dimension (`256`).
    pub head_dim: usize,
    /// Partial `NeoX` `RoPE` dimension (`64`).
    pub rotary_dim: usize,
    /// `RoPE` base frequency (`10_000_000.0`).
    pub rope_theta: f32,
    /// GDN key/query heads (`16`).
    pub gdn_num_k_heads: usize,
    /// GDN value heads (`16`).
    pub gdn_num_v_heads: usize,
    /// GDN key/query head dim (`128`).
    pub gdn_head_k_dim: usize,
    /// GDN value head dim (`128`).
    pub gdn_head_v_dim: usize,
    /// GDN causal depthwise conv kernel size (`4`).
    pub gdn_conv_kernel: usize,
    /// Tied vocabulary size (`280_845`).
    pub vocab_size: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Maximum KV cache sequence capacity (`24_576`).
    pub max_seq_len: usize,
    /// Number of passes through the recurrent core (`1`, `2`, or `3`).
    pub loop_depth: LoopDepth,
}

impl LoopedQwen35Config {
    /// Exact upstream `ACE-Music-V1-Flash` 2B configuration (`clade:RES-186`).
    #[must_use]
    pub const fn flash_2b(loop_depth: LoopDepth) -> Self {
        Self {
            hidden_size: 2_048,
            intermediate_size: 6_144,
            num_physical_layers: 24,
            core_start: 8,
            core_end: 16,
            full_attention_interval: 4,
            num_q_heads: 8,
            num_kv_heads: 2,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            gdn_num_k_heads: 16,
            gdn_num_v_heads: 16,
            gdn_head_k_dim: 128,
            gdn_head_v_dim: 128,
            gdn_conv_kernel: 4,
            vocab_size: 280_845,
            rms_norm_eps: 1e-6,
            max_seq_len: 24_576,
            loop_depth,
        }
    }

    /// Whether physical layer `phys_idx` is a full-attention layer (`(i + 1) % interval == 0`).
    #[must_use]
    pub const fn is_full_attention(&self, phys_idx: usize) -> bool {
        self.full_attention_interval > 0
            && (phys_idx + 1).is_multiple_of(self.full_attention_interval)
    }

    /// Total GDN conv channels (`2 * H_k * D_k + H_v * D_v`).
    #[must_use]
    pub const fn gdn_conv_dim(&self) -> usize {
        self.gdn_num_k_heads * self.gdn_head_k_dim * 2 + self.gdn_num_v_heads * self.gdn_head_v_dim
    }

    /// Ordered physical layer indices across prelude, repeated core, and coda.
    #[must_use]
    pub fn logical_layer_map(&self) -> Vec<usize> {
        let mut map = Vec::new();
        map.extend(0..self.core_start);
        for _ in 0..(self.loop_depth as usize) {
            map.extend(self.core_start..self.core_end);
        }
        map.extend(self.core_end..self.num_physical_layers);
        map
    }
}

/// GPU weights for one GDN (`linear_attn`) physical layer.
#[derive(Debug)]
pub struct GdnLayerWeights {
    /// Zero-centered `input_layernorm` (`1 + w`).
    pub input_layernorm: MetalBuffer,
    /// `in_proj_qkv` `[conv_dim, H]`.
    pub in_proj_qkv: LinearWeight,
    /// `in_proj_z` `[value_dim, H]`.
    pub in_proj_z: LinearWeight,
    /// `in_proj_b` `[num_v_heads, H]`.
    pub in_proj_b: LinearWeight,
    /// `in_proj_a` `[num_v_heads, H]`.
    pub in_proj_a: LinearWeight,
    /// Causal depthwise Conv1d weight `[conv_dim, K]` (BF16).
    pub conv1d_weight: MetalBuffer,
    /// `A_log` `[num_v_heads]` (FP32).
    pub a_log_f32: MetalBuffer,
    /// `dt_bias` `[num_v_heads]` (FP32).
    pub dt_bias_f32: MetalBuffer,
    /// Plain (NO `+1`) `linear_attn.norm` `[head_v_dim]` (BF16).
    pub norm_weight: MetalBuffer,
    /// `out_proj` `[H, value_dim]`.
    pub out_proj: LinearWeight,
    /// Zero-centered `post_attention_layernorm` (`1 + w`).
    pub post_layernorm: MetalBuffer,
    /// Stacked `mlp.gate_proj` + `mlp.up_proj` `[2 * intermediate, H]`.
    pub mlp_gate_up: LinearWeight,
    /// `mlp.down_proj` `[H, intermediate]`.
    pub mlp_down: LinearWeight,
}

/// GPU weights for one Full Attention (`self_attn`) physical layer.
#[derive(Debug)]
pub struct FullAttnLayerWeights {
    /// Zero-centered `input_layernorm` (`1 + w`).
    pub input_layernorm: MetalBuffer,
    /// Output-gated `q_proj` `[2 * num_q_heads * head_dim, H]`.
    pub q_proj: LinearWeight,
    /// `k_proj` `[num_kv_heads * head_dim, H]`.
    pub k_proj: LinearWeight,
    /// `v_proj` `[num_kv_heads * head_dim, H]`.
    pub v_proj: LinearWeight,
    /// Zero-centered `q_norm` (`1 + w`) `[head_dim]`.
    pub q_norm: MetalBuffer,
    /// Zero-centered `k_norm` (`1 + w`) `[head_dim]`.
    pub k_norm: MetalBuffer,
    /// `o_proj` `[H, num_q_heads * head_dim]`.
    pub o_proj: LinearWeight,
    /// Zero-centered `post_attention_layernorm` (`1 + w`).
    pub post_layernorm: MetalBuffer,
    /// Stacked `mlp.gate_proj` + `mlp.up_proj` `[2 * intermediate, H]`.
    pub mlp_gate_up: LinearWeight,
    /// `mlp.down_proj` `[H, intermediate]`.
    pub mlp_down: LinearWeight,
}

/// Physical decoder layer weights.
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "fixed 24-layer Vec kept inline for cache locality"
)]
pub enum PhysicalLayerWeights {
    /// Gated Delta Net (linear attention) layer.
    Gdn(GdnLayerWeights),
    /// GQA full attention layer with sigmoid output gate.
    FullAttn(FullAttnLayerWeights),
}

/// Precomputed loop boundary weights (`lm/loop/weights.safetensors`).
#[derive(Debug)]
pub struct LoopBoundaryWeights {
    /// `projection.weight` `[H, H]`.
    pub projection: LinearWeight,
    /// Precomputed FP32 `scale = softplus(dt_bias)` `[H]`.
    pub scale_f32: MetalBuffer,
    /// Precomputed FP32 `decay = exp(-scale * exp(log_a))` `[H]`.
    pub decay_f32: MetalBuffer,
    /// Initial loop state `[max_seq_len, H]` (BF16).
    pub initial_state: MetalBuffer,
    /// Orthogonal projection epsilon (`Some(1e-6)` for `orthoinj`, `None` for additive).
    pub ortho_eps: Option<f32>,
}

/// Per-logical-visit mutable recurrent / KV cache state.
#[derive(Debug)]
enum VisitState {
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
    visits: Vec<VisitState>,
    arena: ScratchArena,
    tok_buf: MetalBuffer,
    pos_dev: MetalBuffer,
    kv_len_dev: MetalBuffer,
    pos: usize,
    max_seq_len: usize,
    decode_graph: DecodeStepGraph<DeviceContext>,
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
/// non-destructive speculative verification so [`LoopedQwen35Model::commit_verified_prefix`]
/// advances GDN recurrent & conv states by exact `keep_len` tokens with zero linear re-compute.
#[derive(Debug)]
pub struct SpecVerifyCapture {
    max_width: usize,
    gdn_qkv: Vec<MetalBuffer>,
    gdn_mixed: Vec<MetalBuffer>,
    gdn_b: Vec<MetalBuffer>,
    gdn_a: Vec<MetalBuffer>,
    dummy_conv_out: MetalBuffer,
    dummy_gdn_y: MetalBuffer,
    taps_cat: MetalBuffer,
    num_taps: usize,
    hidden_size: usize,
    last_width: usize,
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

/// Tied token embedding / LM-head table stored in either BF16 or group-32 affine INT4.
#[derive(Debug)]
pub(crate) enum EmbedTable {
    Bf16(MetalBuffer),
    Int4G32 {
        packed: MetalBuffer,
        scales: MetalBuffer,
        q_biases: MetalBuffer,
    },
}

impl EmbedTable {
    fn add_to_residency(&self, residency: &mut MetalResidencySet) {
        match self {
            Self::Bf16(buf) => residency.add_buffer(buf),
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
            } => {
                residency.add_buffer(packed);
                residency.add_buffer(scales);
                residency.add_buffer(q_biases);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_lookup(
        &self,
        ctx: &MetalContext,
        batch: &crate::metal_runtime::CommandBatch,
        tok_slice: crate::metal_runtime::BufferSlice<'_>,
        out: crate::metal_runtime::BufferSlice<'_>,
        seq_len: usize,
        h_dim: usize,
        vocab_size: usize,
    ) -> LmResult<()> {
        match self {
            Self::Bf16(buf) => {
                encode_embed_lookup_bf16(
                    ctx,
                    batch,
                    buf.as_slice(),
                    tok_slice,
                    out,
                    seq_len,
                    h_dim,
                    vocab_size,
                )?;
            }
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
            } => {
                encode_embed_lookup_int4_g32_bf16(
                    ctx,
                    batch,
                    packed.as_slice(),
                    scales.as_slice(),
                    q_biases.as_slice(),
                    tok_slice,
                    out,
                    seq_len,
                    h_dim,
                    vocab_size,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_head_slice_rows(
        &self,
        ctx: &MetalContext,
        batch: &crate::metal_runtime::CommandBatch,
        input: crate::metal_runtime::BufferSlice<'_>,
        output: crate::metal_runtime::BufferSlice<'_>,
        rows: usize,
        row_start: usize,
        row_count: usize,
        h_dim: usize,
    ) -> LmResult<()> {
        if rows == 0 || row_count == 0 {
            return Ok(());
        }
        match self {
            Self::Bf16(buf) => {
                let slice = buf.subslice(row_start * h_dim * 2, row_count * h_dim * 2)?;
                encode_linear_bf16(
                    ctx, batch, input, slice, None, output, rows, h_dim, row_count,
                )?;
            }
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
            } => {
                let packed_row_bytes = (h_dim / 8) * 4;
                let meta_row_bytes = (h_dim / QUANT_GROUP_SIZE) * 2;
                let p_slice =
                    packed.subslice(row_start * packed_row_bytes, row_count * packed_row_bytes)?;
                let s_slice =
                    scales.subslice(row_start * meta_row_bytes, row_count * meta_row_bytes)?;
                let b_slice =
                    q_biases.subslice(row_start * meta_row_bytes, row_count * meta_row_bytes)?;
                encode_linear_int4_g32_slices(
                    ctx, batch, input, p_slice, s_slice, b_slice, output, rows, h_dim, row_count,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_head_slice(
        &self,
        ctx: &MetalContext,
        batch: &crate::metal_runtime::CommandBatch,
        input: crate::metal_runtime::BufferSlice<'_>,
        output: crate::metal_runtime::BufferSlice<'_>,
        row_start: usize,
        row_count: usize,
        h_dim: usize,
    ) -> LmResult<()> {
        self.encode_head_slice_rows(ctx, batch, input, output, 1, row_start, row_count, h_dim)
    }

    /// Projects `rows` normalized hidden states `[rows, h_dim]` through the stage-sliced LM head,
    /// commits `batch`, and reads back [`StageBlockLogits`] in FP32.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn project_stage_rows_and_commit(
        &self,
        ctx: &MetalContext,
        batch: crate::metal_runtime::CommandBatch,
        arena: &ScratchArena,
        normed_hidden: crate::metal_runtime::BufferSlice<'_>,
        rows: usize,
        h_dim: usize,
        vocab_size: usize,
        active_stage: Stage,
        vocab: &VocabLayout,
    ) -> LmResult<StageBlockLogits> {
        match active_stage {
            Stage::Music => {
                let music_count =
                    (vocab.last_music_id.saturating_sub(vocab.first_music_id) as usize) + 1;
                let total_music = rows * music_count;
                let logits_bf16 = arena.alloc_elems::<bf16>(total_music)?;
                let logits_f32 = arena.alloc_elems::<f32>(total_music)?;
                let eos_bf16 = arena.alloc_elems::<bf16>(rows)?;
                let im_end_bf16 = arena.alloc_elems::<bf16>(rows)?;

                self.encode_head_slice_rows(
                    ctx,
                    &batch,
                    normed_hidden,
                    logits_bf16,
                    rows,
                    vocab.first_music_id as usize,
                    music_count,
                    h_dim,
                )?;
                self.encode_head_slice_rows(
                    ctx,
                    &batch,
                    normed_hidden,
                    eos_bf16,
                    rows,
                    vocab.eos_token_id as usize,
                    1,
                    h_dim,
                )?;
                self.encode_head_slice_rows(
                    ctx,
                    &batch,
                    normed_hidden,
                    im_end_bf16,
                    rows,
                    vocab.im_end_token_id as usize,
                    1,
                    h_dim,
                )?;
                encode_bf16_to_f32(ctx, &batch, logits_bf16, logits_f32, total_music)?;
                batch.commit_and_wait()?;

                let music = logits_f32.read_vec::<f32>(total_music)?;
                let eos: Vec<f32> = eos_bf16
                    .read_vec::<bf16>(rows)?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                let im_end: Vec<f32> = im_end_bf16
                    .read_vec::<bf16>(rows)?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                Ok(StageBlockLogits::Music {
                    rows,
                    music_count,
                    music,
                    eos,
                    im_end,
                })
            }
            Stage::Plan => {
                let prefix_rows = (vocab.first_music_id as usize).min(vocab_size);
                let tail_start = (vocab.last_music_id as usize)
                    .saturating_add(1)
                    .min(vocab_size);
                let tail_rows = vocab_size.saturating_sub(tail_start);

                let pref_bf16 = if prefix_rows > 0 {
                    let b = arena.alloc_elems::<bf16>(rows * prefix_rows)?;
                    self.encode_head_slice_rows(
                        ctx,
                        &batch,
                        normed_hidden,
                        b,
                        rows,
                        0,
                        prefix_rows,
                        h_dim,
                    )?;
                    Some(b)
                } else {
                    None
                };
                let tail_bf16 = if tail_rows > 0 {
                    let b = arena.alloc_elems::<bf16>(rows * tail_rows)?;
                    self.encode_head_slice_rows(
                        ctx,
                        &batch,
                        normed_hidden,
                        b,
                        rows,
                        tail_start,
                        tail_rows,
                        h_dim,
                    )?;
                    Some(b)
                } else {
                    None
                };
                batch.commit_and_wait()?;

                let mut full = vec![f32::NEG_INFINITY; rows * vocab_size];
                if let Some(pb) = pref_bf16 {
                    let p_vals = pb.read_vec::<bf16>(rows * prefix_rows)?;
                    for r in 0..rows {
                        let src = &p_vals[r * prefix_rows..(r + 1) * prefix_rows];
                        let dst = &mut full[r * vocab_size..r * vocab_size + prefix_rows];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = s.to_f32();
                        }
                    }
                }
                if let Some(tb) = tail_bf16 {
                    let t_vals = tb.read_vec::<bf16>(rows * tail_rows)?;
                    for r in 0..rows {
                        let src = &t_vals[r * tail_rows..(r + 1) * tail_rows];
                        let dst = &mut full
                            [r * vocab_size + tail_start..r * vocab_size + tail_start + tail_rows];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = s.to_f32();
                        }
                    }
                }
                Ok(StageBlockLogits::Full {
                    rows,
                    vocab_size,
                    logits: full,
                })
            }
            Stage::Abc => {
                let text_rows = (vocab.text_limit as usize).min(vocab_size);
                let text_bf16 = if text_rows > 0 {
                    let b = arena.alloc_elems::<bf16>(rows * text_rows)?;
                    self.encode_head_slice_rows(
                        ctx,
                        &batch,
                        normed_hidden,
                        b,
                        rows,
                        0,
                        text_rows,
                        h_dim,
                    )?;
                    Some(b)
                } else {
                    None
                };
                batch.commit_and_wait()?;

                let mut full = vec![f32::NEG_INFINITY; rows * vocab_size];
                if let Some(tb) = text_bf16 {
                    let vals = tb.read_vec::<bf16>(rows * text_rows)?;
                    for r in 0..rows {
                        let src = &vals[r * text_rows..(r + 1) * text_rows];
                        let dst = &mut full[r * vocab_size..r * vocab_size + text_rows];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = s.to_f32();
                        }
                    }
                }
                Ok(StageBlockLogits::Full {
                    rows,
                    vocab_size,
                    logits: full,
                })
            }
        }
    }
}

/// Complete Looped Qwen3.5 language model resident on native Apple Metal.
#[derive(Debug)]
pub struct LoopedQwen35Model {
    ctx: Arc<MetalContext>,
    cfg: LoopedQwen35Config,
    embed_tokens: EmbedTable,
    layers: Vec<PhysicalLayerWeights>,
    loop_boundary: LoopBoundaryWeights,
    final_norm: MetalBuffer,
    _residency: MetalResidencySet,
}

impl LoopedQwen35Model {
    /// Assembles a resident [`LoopedQwen35Model`] from loaded GPU buffers and pins them into a
    /// [`MetalResidencySet`].
    ///
    /// # Errors
    /// Returns [`LmError::Config`] if layer count mismatches config or residency creation fails.
    pub fn from_parts(
        ctx: Arc<MetalContext>,
        cfg: LoopedQwen35Config,
        embed_tokens: MetalBuffer,
        layers: Vec<PhysicalLayerWeights>,
        loop_boundary: LoopBoundaryWeights,
        final_norm: MetalBuffer,
    ) -> LmResult<Self> {
        Self::from_parts_embed(
            ctx,
            cfg,
            EmbedTable::Bf16(embed_tokens),
            layers,
            loop_boundary,
            final_norm,
        )
    }

    fn from_parts_embed(
        ctx: Arc<MetalContext>,
        cfg: LoopedQwen35Config,
        embed_tokens: EmbedTable,
        layers: Vec<PhysicalLayerWeights>,
        loop_boundary: LoopBoundaryWeights,
        final_norm: MetalBuffer,
    ) -> LmResult<Self> {
        if layers.len() != cfg.num_physical_layers {
            return Err(LmError::Config(format!(
                "expected {} physical layers, got {}",
                cfg.num_physical_layers,
                layers.len()
            )));
        }
        let mut residency = ctx.new_residency_set(512)?;
        embed_tokens.add_to_residency(&mut residency);
        residency.add_buffer(&final_norm);
        loop_boundary.projection.add_to_residency(&mut residency);
        residency.add_buffer(&loop_boundary.scale_f32);
        residency.add_buffer(&loop_boundary.decay_f32);
        residency.add_buffer(&loop_boundary.initial_state);
        for layer in &layers {
            match layer {
                PhysicalLayerWeights::Gdn(g) => {
                    residency.add_buffer(&g.input_layernorm);
                    g.in_proj_qkv.add_to_residency(&mut residency);
                    g.in_proj_z.add_to_residency(&mut residency);
                    g.in_proj_b.add_to_residency(&mut residency);
                    g.in_proj_a.add_to_residency(&mut residency);
                    residency.add_buffer(&g.conv1d_weight);
                    residency.add_buffer(&g.a_log_f32);
                    residency.add_buffer(&g.dt_bias_f32);
                    residency.add_buffer(&g.norm_weight);
                    g.out_proj.add_to_residency(&mut residency);
                    residency.add_buffer(&g.post_layernorm);
                    g.mlp_gate_up.add_to_residency(&mut residency);
                    g.mlp_down.add_to_residency(&mut residency);
                }
                PhysicalLayerWeights::FullAttn(a) => {
                    residency.add_buffer(&a.input_layernorm);
                    a.q_proj.add_to_residency(&mut residency);
                    a.k_proj.add_to_residency(&mut residency);
                    a.v_proj.add_to_residency(&mut residency);
                    residency.add_buffer(&a.q_norm);
                    residency.add_buffer(&a.k_norm);
                    a.o_proj.add_to_residency(&mut residency);
                    residency.add_buffer(&a.post_layernorm);
                    a.mlp_gate_up.add_to_residency(&mut residency);
                    a.mlp_down.add_to_residency(&mut residency);
                }
            }
        }
        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            cfg,
            embed_tokens,
            layers,
            loop_boundary,
            final_norm,
            _residency: residency,
        })
    }

    /// Loads a `LoopedQwen35Model` directly from safetensors shards (`lm/*.safetensors`) and the
    /// loop boundary checkpoint (`lm/loop/weights.safetensors`), optionally quantizing 2D linear
    /// projections on-load into group-32 INT8/INT4 (`clade:DES-438`).
    ///
    /// # Errors
    /// Returns [`LmError`] on missing/non-finite weights, shape mismatch, or Metal failure.
    #[allow(clippy::too_many_lines)]
    pub fn from_safetensors(
        ctx: Arc<MetalContext>,
        lm_reader: &SafetensorsReader,
        loop_reader: &SafetensorsReader,
        loop_initial_state: Option<&SafetensorsReader>,
        cfg: LoopedQwen35Config,
        precision: WeightPrecision,
        ortho_eps: Option<f32>,
    ) -> LmResult<Self> {
        let root = if lm_reader.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else if lm_reader.contains("language_model.model.embed_tokens.weight") {
            "language_model.model"
        } else {
            "model"
        };

        let embed_name = format!("{root}.embed_tokens.weight");
        let embed_tokens = if lm_reader.is_mlx_int4(&embed_name)
            || (precision == WeightPrecision::Int4
                && cfg.hidden_size.is_multiple_of(QUANT_GROUP_SIZE))
        {
            match lm_reader.load_linear_flex(
                &ctx,
                &embed_name,
                None,
                false,
                WeightPrecision::Int4,
            )? {
                LinearWeight::Int4G32 {
                    packed,
                    scales,
                    q_biases,
                    ..
                } => EmbedTable::Int4G32 {
                    packed,
                    scales,
                    q_biases,
                },
                LinearWeight::Bf16 { weight, .. } => EmbedTable::Bf16(weight),
                other => {
                    return Err(LmError::Config(format!(
                        "unexpected embed_tokens weight format: {other:?}"
                    )));
                }
            }
        } else {
            EmbedTable::Bf16(lm_reader.load_bf16_buffer(&ctx, &embed_name)?)
        };
        let final_norm = lm_reader.load_bf16_buffer(&ctx, &format!("{root}.norm.weight"))?;

        let mut layers = Vec::with_capacity(cfg.num_physical_layers);
        for i in 0..cfg.num_physical_layers {
            let lp = format!("{root}.layers.{i}");
            let input_layernorm =
                lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.input_layernorm.weight"))?;
            let post_layernorm = lm_reader
                .load_bf16_buffer(&ctx, &format!("{lp}.post_attention_layernorm.weight"))?;
            let mlp_gate_up = lm_reader.load_stacked_linear_flex(
                &ctx,
                &format!("{lp}.mlp.gate_proj.weight"),
                &format!("{lp}.mlp.up_proj.weight"),
                precision,
            )?;
            let mlp_down = lm_reader.load_linear_flex(
                &ctx,
                &format!("{lp}.mlp.down_proj.weight"),
                None,
                false,
                precision,
            )?;

            if cfg.is_full_attention(i) {
                let q_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.q_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let k_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.k_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let v_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.v_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let o_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.o_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let q_norm =
                    lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.self_attn.q_norm.weight"))?;
                let k_norm =
                    lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.self_attn.k_norm.weight"))?;
                layers.push(PhysicalLayerWeights::FullAttn(FullAttnLayerWeights {
                    input_layernorm,
                    q_proj,
                    k_proj,
                    v_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                    post_layernorm,
                    mlp_gate_up,
                    mlp_down,
                }));
            } else {
                let in_proj_qkv = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_qkv.weight"),
                    None,
                    false,
                    precision,
                )?;
                let in_proj_z = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_z.weight"),
                    None,
                    false,
                    precision,
                )?;
                let in_proj_b = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_b.weight"),
                    None,
                    false,
                    WeightPrecision::Bf16,
                )?;
                let in_proj_a = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_a.weight"),
                    None,
                    false,
                    WeightPrecision::Bf16,
                )?;
                let conv1d_weight =
                    lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.linear_attn.conv1d.weight"))?;
                let a_log_f32 =
                    lm_reader.load_f32_buffer(&ctx, &format!("{lp}.linear_attn.A_log"))?;
                let dt_bias_f32 =
                    lm_reader.load_f32_buffer(&ctx, &format!("{lp}.linear_attn.dt_bias"))?;
                let norm_weight =
                    lm_reader.load_bf16_buffer(&ctx, &format!("{lp}.linear_attn.norm.weight"))?;
                let out_proj = lm_reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.out_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                layers.push(PhysicalLayerWeights::Gdn(GdnLayerWeights {
                    input_layernorm,
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_b,
                    in_proj_a,
                    conv1d_weight,
                    a_log_f32,
                    dt_bias_f32,
                    norm_weight,
                    out_proj,
                    post_layernorm,
                    mlp_gate_up,
                    mlp_down,
                }));
            }
        }

        // Loop boundary weights (`lm/loop/weights.safetensors`)
        let projection = loop_reader.load_linear_flex(
            &ctx,
            "projection.weight",
            None,
            false,
            WeightPrecision::Bf16,
        )?;
        let log_a = loop_reader.load_f32_vec("log_a")?;
        let dt_bias = loop_reader.load_f32_vec("dt_bias")?;
        if log_a.len() != cfg.hidden_size || dt_bias.len() != cfg.hidden_size {
            return Err(LmError::Config(format!(
                "loop boundary log_a ({}) / dt_bias ({}) != hidden_size ({})",
                log_a.len(),
                dt_bias.len(),
                cfg.hidden_size
            )));
        }
        if log_a.iter().any(|v| !v.is_finite()) || dt_bias.iter().any(|v| !v.is_finite()) {
            return Err(LmError::Config(
                "loop boundary contains non-finite log_a or dt_bias".to_owned(),
            ));
        }

        let mut scale_vec = Vec::with_capacity(cfg.hidden_size);
        let mut decay_vec = Vec::with_capacity(cfg.hidden_size);
        for (&la, &db) in log_a.iter().zip(dt_bias.iter()) {
            // Numerically stable softplus(db)
            #[allow(clippy::cast_possible_truncation)]
            let sp = if db > 20.0 {
                db
            } else {
                f64::from(db).exp().ln_1p() as f32
            };
            #[allow(clippy::cast_possible_truncation)]
            let dec = (-f64::from(sp) * f64::from(la).exp()).exp() as f32;
            scale_vec.push(sp);
            decay_vec.push(dec);
        }
        let scale_f32 = ctx.buffer_from_slice(&scale_vec)?;
        let decay_f32 = ctx.buffer_from_slice(&decay_vec)?;

        let initial_state = if let Some(init_reader) = loop_initial_state
            && init_reader.contains("initial_state")
        {
            init_reader.load_bf16_buffer(&ctx, "initial_state")?
        } else {
            // Deterministic seeded initial loop state `[max_seq_len, hidden_size]` ~ N(0,
            // 1/sqrt(H)) computed in parallel via O(1) SplitMix64 state indexing (bit-identical).
            let total_init = cfg.max_seq_len.saturating_mul(cfg.hidden_size);
            #[allow(clippy::cast_precision_loss)]
            let inv_sqrt_h = 1.0f64 / (cfg.hidden_size as f64).sqrt();
            let mix_u01 = |step: u64| -> f64 {
                let mut z = 42u64.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                #[allow(clippy::cast_precision_loss)]
                let u = ((z >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
                u
            };
            let mut init_vals = vec![bf16::ZERO; total_init];
            init_vals
                .par_chunks_mut(2)
                .enumerate()
                .for_each(|(pair_idx, dst)| {
                    let s0 = (pair_idx as u64) * 2 + 1;
                    let u1 = mix_u01(s0).max(1e-12);
                    let u2 = mix_u01(s0 + 1);
                    let r = (-2.0 * u1.ln()).sqrt() * inv_sqrt_h;
                    let theta = 2.0 * std::f64::consts::PI * u2;
                    #[allow(clippy::cast_possible_truncation)]
                    if let Some(first) = dst.first_mut() {
                        *first = bf16::from_f32((r * theta.cos()) as f32);
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    if let Some(second) = dst.get_mut(1) {
                        *second = bf16::from_f32((r * theta.sin()) as f32);
                    }
                });
            ctx.buffer_from_slice(&init_vals)?
        };

        let loop_boundary = LoopBoundaryWeights {
            projection,
            scale_f32,
            decay_f32,
            initial_state,
            ortho_eps,
        };
        Self::from_parts_embed(ctx, cfg, embed_tokens, layers, loop_boundary, final_norm)
    }

    /// Returns the active model configuration.
    #[must_use]
    pub const fn config(&self) -> &LoopedQwen35Config {
        &self.cfg
    }

    /// Runs one forward step (single-token decode or chunked multi-token prefill) through all
    /// `16 + 8 * loop_depth` logical layers, returning FP32 logits for the final token of
    /// `token_ids`.
    ///
    /// Long prefills (`> 256` tokens, e.g. `<abc>` scores) are automatically chunked at `256`
    /// tokens per command batch so scratch memory stays comfortably within the 64 MiB
    /// `ScratchArena`, and only the final token row is projected through the LM head.
    ///
    /// # Errors
    /// Returns [`LmError`] on context overflow, empty input, or GPU execution error.
    pub fn forward_logits(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
    ) -> LmResult<Vec<f32>> {
        const PREFILL_CHUNK: usize = 256;
        if token_ids.is_empty() {
            return Err(LmError::Config("token_ids must not be empty".to_owned()));
        }
        let next_pos = lm_state.pos.saturating_add(token_ids.len());
        if next_pos > lm_state.max_seq_len {
            return Err(LmError::ContextOverflow {
                current: next_pos,
                limit: lm_state.max_seq_len,
            });
        }

        let mut offset = 0usize;
        while offset < token_ids.len() {
            let end = (offset + PREFILL_CHUNK).min(token_ids.len());
            let is_last_chunk = end == token_ids.len();
            let chunk = token_ids
                .get(offset..end)
                .ok_or_else(|| LmError::Config("invalid prefill chunk bounds".to_owned()))?;
            let maybe_logits =
                self.forward_chunk(lm_state, chunk, active_stage, vocab, is_last_chunk)?;
            if let Some(logits) = maybe_logits {
                return Ok(logits);
            }
            offset = end;
        }
        Err(LmError::Config(
            "prefill loop exited without logits".to_owned(),
        ))
    }

    /// Runs one forward step for `Stage::Music`, returning only the active `32,768` music logits
    /// plus `(eos_logit, im_end_logit)` without allocating a 280k-element full-vocabulary vector.
    ///
    /// # Errors
    /// Returns [`LmError`] on context overflow, empty input, or GPU execution error.
    pub fn forward_music_logits_sliced(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        vocab: &VocabLayout,
    ) -> LmResult<(Vec<f32>, f32, f32)> {
        const PREFILL_CHUNK: usize = 256;
        if token_ids.is_empty() {
            return Err(LmError::Config("token_ids must not be empty".to_owned()));
        }
        let next_pos = lm_state.pos.saturating_add(token_ids.len());
        if next_pos > lm_state.max_seq_len {
            return Err(LmError::ContextOverflow {
                current: next_pos,
                limit: lm_state.max_seq_len,
            });
        }
        let mut offset = 0usize;
        while offset < token_ids.len() {
            let end = (offset + PREFILL_CHUNK).min(token_ids.len());
            let is_last_chunk = end == token_ids.len();
            let chunk = token_ids
                .get(offset..end)
                .ok_or_else(|| LmError::Config("invalid prefill chunk bounds".to_owned()))?;
            let maybe = self.forward_chunk_music_sliced(lm_state, chunk, vocab, is_last_chunk)?;
            if let Some(res) = maybe {
                return Ok(res);
            }
            offset = end;
        }
        Err(LmError::Config(
            "prefill loop exited without music logits".to_owned(),
        ))
    }

    /// Exposes the shared tied embedding / LM-head table for zero-copy reuse by `DSparkDrafter`.
    pub(crate) const fn embed_table(&self) -> &EmbedTable {
        &self.embed_tokens
    }

    /// Prefills `token_ids` while capturing the `tap_layers` hidden states for `DSparkDrafter`,
    /// invoking `on_taps(taps_cat_slice, chunk_len)` after each chunk, and returns the final
    /// prompt token's stage-sliced logits (`StageBlockLogits` with `rows == 1`).
    ///
    /// # Errors
    /// Returns [`LmError`] on context overflow, empty input, or GPU execution error.
    pub fn prefill_with_taps<F>(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        tap_layers: &[usize],
        mut on_taps: F,
    ) -> LmResult<StageBlockLogits>
    where
        F: FnMut(crate::metal_runtime::BufferSlice<'_>, usize) -> LmResult<()>,
    {
        const PREFILL_CHUNK: usize = 256;
        if token_ids.is_empty() {
            return Err(LmError::Config("token_ids must not be empty".to_owned()));
        }
        let next_pos = lm_state.pos.saturating_add(token_ids.len());
        if next_pos > lm_state.max_seq_len {
            return Err(LmError::ContextOverflow {
                current: next_pos,
                limit: lm_state.max_seq_len,
            });
        }
        let max_chunk = token_ids.len().min(PREFILL_CHUNK);
        let tap_row_bytes = tap_layers.len() * self.cfg.hidden_size * 2;
        let taps_buf = self.ctx.alloc_buffer((max_chunk * tap_row_bytes).max(4))?;

        let mut offset = 0usize;
        while offset < token_ids.len() {
            let end = (offset + PREFILL_CHUNK).min(token_ids.len());
            let is_last_chunk = end == token_ids.len();
            let chunk = token_ids
                .get(offset..end)
                .ok_or_else(|| LmError::Config("invalid prefill chunk bounds".to_owned()))?;
            let taps_slice = taps_buf.subslice(0, chunk.len() * tap_row_bytes)?;
            let maybe = self.forward_chunk_with_spec(
                lm_state,
                chunk,
                active_stage,
                vocab,
                is_last_chunk,
                active_stage == Stage::Music,
                Some((tap_layers, taps_slice)),
                None,
            )?;
            on_taps(taps_slice, chunk.len())?;
            if let Some(res) = maybe {
                return match res {
                    ChunkLogits::Block(blk) => Ok(blk),
                    ChunkLogits::MusicSliced(music, eos, im_end) => Ok(StageBlockLogits::Music {
                        rows: 1,
                        music_count: music.len(),
                        music,
                        eos: vec![eos],
                        im_end: vec![im_end],
                    }),
                    ChunkLogits::Full(logits) => Ok(StageBlockLogits::Full {
                        rows: 1,
                        vocab_size: self.cfg.vocab_size,
                        logits,
                    }),
                };
            }
            offset = end;
        }
        Err(LmError::Config(
            "prefill_with_taps exited without logits".to_owned(),
        ))
    }

    /// Runs a non-destructive speculative verification pass over `token_ids` (`[anchor, d_0, ..,
    /// d_{k-1}]`, `1 <= W <= capture.max_width`):
    ///
    /// - Full-attention KV caches write positions `[pos..pos+W)` (rejected tail overwritten next
    ///   round) and attend causally.
    /// - GDN layers leave `conv_state` and `recurrent_state_f32` **untouched** (`update_state =
    ///   false`, `commit_len = 0`) while recording per-visit `(qkv, mixed, b, a)` in `capture`.
    /// - Captures `tap_layers` into `capture.taps_cat` (`[W, num_taps * H]`).
    /// - Returns stage-sliced logits for ALL `W` rows without advancing `lm_state.pos`.
    ///
    /// Follow with [`Self::commit_verified_prefix`] once `accepted` is known.
    ///
    /// # Errors
    /// Returns [`LmError`] on context overflow, oversized width, or GPU execution error.
    pub fn verify_block_with_taps(
        &self,
        lm_state: &mut LmState,
        capture: &mut SpecVerifyCapture,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        tap_layers: &[usize],
    ) -> LmResult<StageBlockLogits> {
        let w = token_ids.len();
        if w == 0 || w > capture.max_width {
            return Err(LmError::Config(format!(
                "verify block width {w} must be in 1..={}",
                capture.max_width
            )));
        }
        if tap_layers.len() != capture.num_taps {
            return Err(LmError::Config(format!(
                "tap_layers len {} != capture.num_taps {}",
                tap_layers.len(),
                capture.num_taps
            )));
        }
        let next_pos = lm_state.pos.saturating_add(w);
        if next_pos > lm_state.max_seq_len {
            return Err(LmError::ContextOverflow {
                current: next_pos,
                limit: lm_state.max_seq_len,
            });
        }
        capture.last_width = w;
        let maybe = self.forward_chunk_with_spec(
            lm_state,
            token_ids,
            active_stage,
            vocab,
            true,
            active_stage == Stage::Music,
            None,
            Some((tap_layers, capture)),
        )?;
        match maybe {
            Some(ChunkLogits::Block(blk)) => Ok(blk),
            _ => Err(LmError::Config(
                "verify_block_with_taps did not return block logits".to_owned(),
            )),
        }
    }

    /// Commits the leading `keep_len` tokens (`1..=capture.last_width`) of the last
    /// [`Self::verify_block_with_taps`] call by advancing every GDN visit's `conv_state` and
    /// FP32 `recurrent_state_f32` in one GPU batch and incrementing `lm_state.pos += keep_len`.
    ///
    /// # Errors
    /// Returns [`LmError`] if `keep_len` is out of bounds or GPU dispatch fails.
    pub fn commit_verified_prefix(
        &self,
        lm_state: &mut LmState,
        capture: &SpecVerifyCapture,
        keep_len: usize,
    ) -> LmResult<()> {
        if keep_len == 0 || keep_len > capture.last_width {
            return Err(LmError::Config(format!(
                "commit keep_len {keep_len} must be in 1..={}",
                capture.last_width
            )));
        }
        let conv_dim = self.cfg.gdn_conv_dim();
        let val_dim = self.cfg.gdn_num_v_heads * self.cfg.gdn_head_v_dim;
        let layer_map = self.cfg.logical_layer_map();
        let batch = self.ctx.begin_unretained_batch()?;
        let mut gdn_idx = 0usize;

        for (logical_idx, &phys_idx) in layer_map.iter().enumerate() {
            let Some(layer) = self.layers.get(phys_idx) else {
                return Err(LmError::Config(format!(
                    "physical layer index {phys_idx} out of bounds"
                )));
            };
            let Some(vstate) = lm_state.visits.get_mut(logical_idx) else {
                return Err(LmError::Config(format!(
                    "logical visit index {logical_idx} out of bounds"
                )));
            };
            if let (
                PhysicalLayerWeights::Gdn(g),
                VisitState::Gdn {
                    conv_state,
                    recurrent_state_f32,
                    has_conv_state,
                },
            ) = (layer, vstate)
            {
                let qkv = capture
                    .gdn_qkv
                    .get(gdn_idx)
                    .ok_or_else(|| LmError::Config("missing captured gdn_qkv".to_owned()))?
                    .subslice(0, keep_len * conv_dim * 2)?;
                let mixed = capture
                    .gdn_mixed
                    .get(gdn_idx)
                    .ok_or_else(|| LmError::Config("missing captured gdn_mixed".to_owned()))?
                    .subslice(0, keep_len * conv_dim * 2)?;
                let b_buf = capture
                    .gdn_b
                    .get(gdn_idx)
                    .ok_or_else(|| LmError::Config("missing captured gdn_b".to_owned()))?
                    .subslice(0, keep_len * self.cfg.gdn_num_v_heads * 2)?;
                let a_buf = capture
                    .gdn_a
                    .get(gdn_idx)
                    .ok_or_else(|| LmError::Config("missing captured gdn_a".to_owned()))?
                    .subslice(0, keep_len * self.cfg.gdn_num_v_heads * 2)?;
                let dummy_conv = capture
                    .dummy_conv_out
                    .subslice(0, keep_len * conv_dim * 2)?;
                let dummy_y = capture.dummy_gdn_y.subslice(0, keep_len * val_dim * 4)?;

                encode_causal_conv1d_silu_bf16(
                    &self.ctx,
                    &batch,
                    qkv,
                    g.conv1d_weight.as_slice(),
                    conv_state.as_slice(),
                    dummy_conv,
                    CausalConv1dParams {
                        seq_len: keep_len,
                        channels: conv_dim,
                        kernel_size: self.cfg.gdn_conv_kernel,
                        has_state: *has_conv_state,
                        update_state: true,
                        reverse: false,
                    },
                )?;
                *has_conv_state = true;

                encode_gdn_recurrent_scan_f32(
                    &self.ctx,
                    &batch,
                    mixed,
                    b_buf,
                    a_buf,
                    g.a_log_f32.as_slice(),
                    g.dt_bias_f32.as_slice(),
                    recurrent_state_f32.as_slice(),
                    dummy_y,
                    GdnScanParams {
                        seq_len: keep_len,
                        commit_len: keep_len,
                        num_k_heads: self.cfg.gdn_num_k_heads,
                        num_v_heads: self.cfg.gdn_num_v_heads,
                        head_k_dim: self.cfg.gdn_head_k_dim,
                        head_v_dim: self.cfg.gdn_head_v_dim,
                    },
                )?;
                gdn_idx += 1;
            }
        }
        batch.commit_and_wait()?;
        lm_state.pos = lm_state.pos.saturating_add(keep_len);
        Ok(())
    }

    fn forward_chunk_music_sliced(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        vocab: &VocabLayout,
        compute_logits: bool,
    ) -> LmResult<Option<(Vec<f32>, f32, f32)>> {
        self.forward_chunk_inner(
            lm_state,
            token_ids,
            Stage::Music,
            vocab,
            compute_logits,
            true,
        )
        .map(|opt| match opt {
            Some(ChunkLogits::MusicSliced(v, e, i)) => Some((v, e, i)),
            _ => None,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn forward_chunk(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        compute_logits: bool,
    ) -> LmResult<Option<Vec<f32>>> {
        self.forward_chunk_inner(
            lm_state,
            token_ids,
            active_stage,
            vocab,
            compute_logits,
            false,
        )
        .map(|opt| match opt {
            Some(ChunkLogits::Full(v)) => Some(v),
            _ => None,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn forward_chunk_inner(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        compute_logits: bool,
        music_sliced_only: bool,
    ) -> LmResult<Option<ChunkLogits>> {
        self.forward_chunk_with_spec(
            lm_state,
            token_ids,
            active_stage,
            vocab,
            compute_logits,
            music_sliced_only,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn forward_chunk_with_spec(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        compute_logits: bool,
        music_sliced_only: bool,
        prefill_taps: Option<(&[usize], crate::metal_runtime::BufferSlice<'_>)>,
        verify_spec: Option<(&[usize], &SpecVerifyCapture)>,
    ) -> LmResult<Option<ChunkLogits>> {
        let is_verify = verify_spec.is_some();
        let seq_len = token_ids.len();
        let pos_offset = lm_state.pos;
        let next_pos = pos_offset.saturating_add(seq_len);
        tracing::trace!(
            stage = %active_stage,
            seq_len,
            pos_offset,
            compute_logits,
            is_verify,
            logical_layers = self.cfg.loop_depth.logical_layers(),
            "dispatching Looped Qwen3.5 forward batch"
        );

        let state = lm_state;

        // Zero-update CUDA Graph fast path for single-token autoregressive decode (`seq_len == 1`,
        // all GDN conv states warmed, no verify/tap capture): all per-step scalars (`pos_dev`,
        // `kv_len_dev`) live in fixed device buffers and arena allocations start at offset 0.
        let all_gdn_warmed = state.visits.iter().all(|v| {
            !matches!(
                v,
                VisitState::Gdn {
                    has_conv_state: false,
                    ..
                }
            )
        });
        if seq_len == 1 && compute_logits && !is_verify && prefill_taps.is_none() && all_gdn_warmed
        {
            return self.forward_solo_decode_graphed(
                state,
                token_ids,
                active_stage,
                vocab,
                music_sliced_only,
            );
        }

        state.arena.reset();
        let h_dim = self.cfg.hidden_size;
        let inter_dim = self.cfg.intermediate_size;
        let conv_dim = self.cfg.gdn_conv_dim();
        let gdn_val_dim = self.cfg.gdn_num_v_heads * self.cfg.gdn_head_v_dim;
        let q_total = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_total = self.cfg.num_kv_heads * self.cfg.head_dim;

        state.tok_buf.write_slice(0, token_ids)?;
        if seq_len == 1 {
            state.pos_dev.write_slice(0, &[pos_offset as u32])?;
            state.kv_len_dev.write_slice(0, &[next_pos as u32])?;
        }
        let tok_slice = state.tok_buf.subslice(0, seq_len * 4)?;
        let hidden = state.arena.alloc_elems::<bf16>(seq_len * h_dim)?;
        let norm_buf = state.arena.alloc_elems::<bf16>(seq_len * h_dim)?;
        let mixer_out = state.arena.alloc_elems::<bf16>(seq_len * h_dim)?;
        let loop_write = state.arena.alloc_elems::<bf16>(seq_len * h_dim)?;

        // Shared GDN scratch
        let qkv_buf = state.arena.alloc_elems::<bf16>(seq_len * conv_dim)?;
        let mixed_buf = state.arena.alloc_elems::<bf16>(seq_len * conv_dim)?;
        let z_buf = state.arena.alloc_elems::<bf16>(seq_len * gdn_val_dim)?;
        let b_buf = state
            .arena
            .alloc_elems::<bf16>(seq_len * self.cfg.gdn_num_v_heads)?;
        let a_buf = state
            .arena
            .alloc_elems::<bf16>(seq_len * self.cfg.gdn_num_v_heads)?;
        let gdn_y_f32 = state.arena.alloc_elems::<f32>(seq_len * gdn_val_dim)?;
        let gdn_normed = state.arena.alloc_elems::<bf16>(seq_len * gdn_val_dim)?;
        let wy_scratch = if seq_len >= 32 {
            let need = gdn_wy_scratch_bytes(
                seq_len,
                self.cfg.gdn_num_v_heads,
                self.cfg.gdn_head_k_dim,
                self.cfg.gdn_head_v_dim,
            );
            state.arena.alloc(need).ok()
        } else {
            None
        };

        // Shared FullAttn scratch
        let q_gate_buf = state.arena.alloc_elems::<bf16>(seq_len * 2 * q_total)?;
        let q_buf = state.arena.alloc_elems::<bf16>(seq_len * q_total)?;
        let gate_buf = state.arena.alloc_elems::<bf16>(seq_len * q_total)?;
        let k_buf = state.arena.alloc_elems::<bf16>(seq_len * kv_total)?;
        let v_buf = state.arena.alloc_elems::<bf16>(seq_len * kv_total)?;
        let attn_out = state.arena.alloc_elems::<bf16>(seq_len * q_total)?;

        // Shared MLP scratch (fused gate+up -> swiglu_split)
        let mlp_gate_up = state.arena.alloc_elems::<bf16>(seq_len * 2 * inter_dim)?;
        let mlp_act = state.arena.alloc_elems::<bf16>(seq_len * inter_dim)?;

        let batch = self.ctx.begin_unretained_batch()?;

        self.embed_tokens.encode_lookup(
            &self.ctx,
            &batch,
            tok_slice,
            hidden,
            seq_len,
            h_dim,
            self.cfg.vocab_size,
        )?;

        let layer_map = self.cfg.logical_layer_map();
        let mut core_visit_idx = 0usize;
        let mut gdn_visit_idx = 0usize;

        for (logical_idx, &phys_idx) in layer_map.iter().enumerate() {
            // Loop boundary injection before every entry to physical layer `core_start`.
            if phys_idx == self.cfg.core_start {
                if core_visit_idx == 0 {
                    encode_linear(
                        &self.ctx,
                        &batch,
                        hidden,
                        &self.loop_boundary.projection,
                        loop_write,
                        seq_len,
                    )?;
                    encode_scale_rows_bf16_by_f32(
                        &self.ctx,
                        &batch,
                        loop_write,
                        self.loop_boundary.scale_f32.as_slice(),
                        loop_write,
                        seq_len,
                        h_dim,
                    )?;
                    if seq_len == 1 {
                        // Graph-invariant decode: keep `initial_state` at base offset 0 and read
                        // `pos_offset` from `state.pos_dev[0]` (zero pointer drift in CUDA Graph).
                        encode_loop_ortho_inject_devpos_bf16(
                            &self.ctx,
                            &batch,
                            self.loop_boundary.initial_state.as_slice(),
                            loop_write,
                            self.loop_boundary.decay_f32.as_slice(),
                            hidden,
                            state.pos_dev.as_slice(),
                            1,
                            h_dim,
                            self.loop_boundary.ortho_eps,
                        )?;
                    } else {
                        let init_slice = self
                            .loop_boundary
                            .initial_state
                            .subslice(pos_offset * h_dim * 2, seq_len * h_dim * 2)?;
                        encode_loop_ortho_inject_bf16(
                            &self.ctx,
                            &batch,
                            init_slice,
                            loop_write,
                            self.loop_boundary.decay_f32.as_slice(),
                            hidden,
                            seq_len,
                            h_dim,
                            self.loop_boundary.ortho_eps,
                        )?;
                    }
                } else {
                    encode_loop_ortho_inject_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        loop_write,
                        self.loop_boundary.decay_f32.as_slice(),
                        hidden,
                        seq_len,
                        h_dim,
                        self.loop_boundary.ortho_eps,
                    )?;
                }
                core_visit_idx += 1;
            }

            let Some(layer) = self.layers.get(phys_idx) else {
                return Err(LmError::Config(format!(
                    "physical layer index {phys_idx} out of bounds"
                )));
            };
            let Some(vstate) = state.visits.get_mut(logical_idx) else {
                return Err(LmError::Config(format!(
                    "logical visit index {logical_idx} out of bounds"
                )));
            };

            match (layer, vstate) {
                (
                    PhysicalLayerWeights::Gdn(g),
                    VisitState::Gdn {
                        conv_state,
                        recurrent_state_f32,
                        has_conv_state,
                    },
                ) => {
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        g.input_layernorm.as_slice(),
                        norm_buf,
                        seq_len,
                        h_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    let (cur_qkv, cur_mixed, cur_b, cur_a) = if let Some((_, cap)) = verify_spec {
                        let qkv_s = cap
                            .gdn_qkv
                            .get(gdn_visit_idx)
                            .ok_or_else(|| LmError::Config("missing capture gdn_qkv".to_owned()))?
                            .subslice(0, seq_len * conv_dim * 2)?;
                        let mix_s = cap
                            .gdn_mixed
                            .get(gdn_visit_idx)
                            .ok_or_else(|| LmError::Config("missing capture gdn_mixed".to_owned()))?
                            .subslice(0, seq_len * conv_dim * 2)?;
                        let b_s = cap
                            .gdn_b
                            .get(gdn_visit_idx)
                            .ok_or_else(|| LmError::Config("missing capture gdn_b".to_owned()))?
                            .subslice(0, seq_len * self.cfg.gdn_num_v_heads * 2)?;
                        let a_s = cap
                            .gdn_a
                            .get(gdn_visit_idx)
                            .ok_or_else(|| LmError::Config("missing capture gdn_a".to_owned()))?
                            .subslice(0, seq_len * self.cfg.gdn_num_v_heads * 2)?;
                        (qkv_s, mix_s, b_s, a_s)
                    } else {
                        (qkv_buf, mixed_buf, b_buf, a_buf)
                    };
                    gdn_visit_idx += 1;

                    encode_linear(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        &g.in_proj_qkv,
                        cur_qkv,
                        seq_len,
                    )?;
                    encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_z, z_buf, seq_len)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_b, cur_b, seq_len)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_a, cur_a, seq_len)?;

                    encode_causal_conv1d_silu_bf16(
                        &self.ctx,
                        &batch,
                        cur_qkv,
                        g.conv1d_weight.as_slice(),
                        conv_state.as_slice(),
                        cur_mixed,
                        CausalConv1dParams {
                            seq_len,
                            channels: conv_dim,
                            kernel_size: self.cfg.gdn_conv_kernel,
                            has_state: *has_conv_state,
                            update_state: !is_verify,
                            reverse: false,
                        },
                    )?;
                    if !is_verify {
                        *has_conv_state = true;
                    }

                    if is_verify {
                        encode_gdn_recurrent_scan_f32(
                            &self.ctx,
                            &batch,
                            cur_mixed,
                            cur_b,
                            cur_a,
                            g.a_log_f32.as_slice(),
                            g.dt_bias_f32.as_slice(),
                            recurrent_state_f32.as_slice(),
                            gdn_y_f32,
                            GdnScanParams {
                                seq_len,
                                commit_len: 0,
                                num_k_heads: self.cfg.gdn_num_k_heads,
                                num_v_heads: self.cfg.gdn_num_v_heads,
                                head_k_dim: self.cfg.gdn_head_k_dim,
                                head_v_dim: self.cfg.gdn_head_v_dim,
                            },
                        )?;
                    } else {
                        encode_gdn_chunkwise_wy_f32(
                            &self.ctx,
                            &batch,
                            cur_mixed,
                            cur_b,
                            cur_a,
                            g.a_log_f32.as_slice(),
                            g.dt_bias_f32.as_slice(),
                            recurrent_state_f32.as_slice(),
                            gdn_y_f32,
                            wy_scratch,
                            GdnScanParams {
                                seq_len,
                                commit_len: seq_len,
                                num_k_heads: self.cfg.gdn_num_k_heads,
                                num_v_heads: self.cfg.gdn_num_v_heads,
                                head_k_dim: self.cfg.gdn_head_k_dim,
                                head_v_dim: self.cfg.gdn_head_v_dim,
                            },
                        )?;
                    }

                    encode_rmsnorm_gated_bf16(
                        &self.ctx,
                        &batch,
                        gdn_y_f32,
                        z_buf,
                        g.norm_weight.as_slice(),
                        gdn_normed,
                        seq_len * self.cfg.gdn_num_v_heads,
                        self.cfg.gdn_head_v_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    encode_linear(
                        &self.ctx,
                        &batch,
                        gdn_normed,
                        &g.out_proj,
                        mixer_out,
                        seq_len,
                    )?;

                    // Fused residual add + post-attention RMSNorm + fused gate_up MLP
                    encode_add_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        mixer_out,
                        g.post_layernorm.as_slice(),
                        hidden,
                        norm_buf,
                        seq_len,
                        h_dim,
                        self.cfg.rms_norm_eps,
                    )?;
                    encode_linear(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        &g.mlp_gate_up,
                        mlp_gate_up,
                        seq_len,
                    )?;
                    encode_swiglu_split_bf16(
                        &self.ctx,
                        &batch,
                        mlp_gate_up,
                        mlp_act,
                        seq_len,
                        inter_dim,
                    )?;
                    encode_linear(&self.ctx, &batch, mlp_act, &g.mlp_down, mixer_out, seq_len)?;
                    encode_add_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        mixer_out,
                        hidden,
                        seq_len * h_dim,
                    )?;
                }
                (PhysicalLayerWeights::FullAttn(a), VisitState::FullAttn { k_cache, v_cache }) => {
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        a.input_layernorm.as_slice(),
                        norm_buf,
                        seq_len,
                        h_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    encode_linear(&self.ctx, &batch, norm_buf, &a.q_proj, q_gate_buf, seq_len)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &a.k_proj, k_buf, seq_len)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &a.v_proj, v_buf, seq_len)?;

                    encode_split_q_gate_bf16(
                        &self.ctx,
                        &batch,
                        q_gate_buf,
                        q_buf,
                        gate_buf,
                        seq_len,
                        self.cfg.num_q_heads,
                        self.cfg.head_dim,
                    )?;

                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        q_buf,
                        a.q_norm.as_slice(),
                        q_buf,
                        seq_len * self.cfg.num_q_heads,
                        self.cfg.head_dim,
                        self.cfg.rms_norm_eps,
                    )?;
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        k_buf,
                        a.k_norm.as_slice(),
                        k_buf,
                        seq_len * self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    #[allow(clippy::cast_precision_loss)]
                    let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
                    if seq_len == 1 {
                        // Graph-invariant single-token decode: read `pos_offset` and `kv_len` from
                        // device scratch buffers so CUDA Graph replay needs ZERO kernel param
                        // updates across every token.
                        encode_partial_rope_devpos_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            state.pos_dev.as_slice(),
                            1,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            self.cfg.rope_theta,
                        )?;
                        encode_partial_rope_devpos_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            state.pos_dev.as_slice(),
                            1,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            self.cfg.rope_theta,
                        )?;
                        encode_kv_cache_write_devpos_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            k_cache.as_slice(),
                            state.pos_dev.as_slice(),
                            1,
                            kv_total,
                            self.cfg.max_seq_len,
                        )?;
                        encode_kv_cache_write_devpos_bf16(
                            &self.ctx,
                            &batch,
                            v_buf,
                            v_cache.as_slice(),
                            state.pos_dev.as_slice(),
                            1,
                            kv_total,
                            self.cfg.max_seq_len,
                        )?;
                        encode_sdpa_gqa_gated_devlen_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            k_cache.as_slice(),
                            v_cache.as_slice(),
                            Some(gate_buf),
                            attn_out,
                            state.kv_len_dev.as_slice(),
                            state.pos_dev.as_slice(),
                            1,
                            self.cfg.num_q_heads,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            scale,
                            true,
                        )?;
                    } else {
                        encode_partial_rope_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            seq_len,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            pos_offset,
                            self.cfg.rope_theta,
                        )?;
                        encode_partial_rope_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            seq_len,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            pos_offset,
                            self.cfg.rope_theta,
                        )?;

                        encode_kv_cache_write_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            k_cache.as_slice(),
                            seq_len,
                            kv_total,
                            pos_offset,
                            self.cfg.max_seq_len,
                        )?;
                        encode_kv_cache_write_bf16(
                            &self.ctx,
                            &batch,
                            v_buf,
                            v_cache.as_slice(),
                            seq_len,
                            kv_total,
                            pos_offset,
                            self.cfg.max_seq_len,
                        )?;

                        encode_sdpa_gqa_gated_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            k_cache.as_slice(),
                            v_cache.as_slice(),
                            Some(gate_buf),
                            attn_out,
                            SdpaParams {
                                l_q: seq_len,
                                l_k: next_pos,
                                num_q_heads: self.cfg.num_q_heads,
                                num_kv_heads: self.cfg.num_kv_heads,
                                head_dim: self.cfg.head_dim,
                                scale,
                                is_causal: true,
                                q_offset: pos_offset,
                            },
                        )?;
                    }

                    encode_linear(&self.ctx, &batch, attn_out, &a.o_proj, mixer_out, seq_len)?;

                    // Fused residual add + post-attention RMSNorm + fused gate_up MLP
                    encode_add_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        mixer_out,
                        a.post_layernorm.as_slice(),
                        hidden,
                        norm_buf,
                        seq_len,
                        h_dim,
                        self.cfg.rms_norm_eps,
                    )?;
                    encode_linear(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        &a.mlp_gate_up,
                        mlp_gate_up,
                        seq_len,
                    )?;
                    encode_swiglu_split_bf16(
                        &self.ctx,
                        &batch,
                        mlp_gate_up,
                        mlp_act,
                        seq_len,
                        inter_dim,
                    )?;
                    encode_linear(&self.ctx, &batch, mlp_act, &a.mlp_down, mixer_out, seq_len)?;
                    encode_add_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        mixer_out,
                        hidden,
                        seq_len * h_dim,
                    )?;
                }
                _ => {
                    return Err(LmError::Config(
                        "visit state type mismatched physical layer type".to_owned(),
                    ));
                }
            }

            // Capture tapped residual stream immediately after logical layer `logical_idx`
            // (matches upstream `nanovllm/model.py` and `mlx_dspark/target.py`).
            if let Some((tap_layers, taps_dst)) = prefill_taps {
                if let Some(slot) = tap_layers.iter().position(|&v| v == logical_idx) {
                    encode_scatter_tap_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        taps_dst,
                        seq_len,
                        h_dim,
                        slot,
                        tap_layers.len(),
                    )?;
                }
            } else if let Some((tap_layers, cap)) = verify_spec
                && let Some(slot) = tap_layers.iter().position(|&v| v == logical_idx)
            {
                let taps_dst = cap
                    .taps_cat
                    .subslice(0, seq_len * tap_layers.len() * h_dim * 2)?;
                encode_scatter_tap_bf16(
                    &self.ctx,
                    &batch,
                    hidden,
                    taps_dst,
                    seq_len,
                    h_dim,
                    slot,
                    tap_layers.len(),
                )?;
            }
        }

        if !compute_logits {
            batch.commit_and_wait()?;
            if !is_verify {
                state.pos = next_pos;
            }
            return Ok(None);
        }

        if is_verify {
            // Normalize ALL `seq_len` verified rows and project in one tiled stage-sliced matmul.
            encode_rmsnorm_offset_bf16(
                &self.ctx,
                &batch,
                hidden,
                self.final_norm.as_slice(),
                norm_buf,
                seq_len,
                h_dim,
                self.cfg.rms_norm_eps,
            )?;
            let blk = self.embed_tokens.project_stage_rows_and_commit(
                &self.ctx,
                batch,
                &state.arena,
                norm_buf,
                seq_len,
                h_dim,
                self.cfg.vocab_size,
                active_stage,
                vocab,
            )?;
            return Ok(Some(ChunkLogits::Block(blk)));
        }

        // Final zero-centered RMSNorm (`1 + w`) on the last token row only, then project a single
        // row through the stage-sliced LM head.
        let last_hidden = hidden.subslice((seq_len - 1) * h_dim * 2, h_dim * 2)?;
        let last_norm = norm_buf.subslice(0, h_dim * 2)?;
        encode_rmsnorm_offset_bf16(
            &self.ctx,
            &batch,
            last_hidden,
            self.final_norm.as_slice(),
            last_norm,
            1,
            h_dim,
            self.cfg.rms_norm_eps,
        )?;

        match active_stage {
            Stage::Music => {
                // Project only `[first_music_id..=last_music_id]` plus the 2 stop tokens (~88%
                // bandwidth cut; 4x further cut when `embed_tokens` is Int4G32).
                let music_count =
                    (vocab.last_music_id.saturating_sub(vocab.first_music_id) as usize) + 1;
                let logits_bf16 = state.arena.alloc_elems::<bf16>(music_count)?;
                let logits_f32 = state.arena.alloc_elems::<f32>(music_count)?;
                let eos_out = state.arena.alloc_elems::<bf16>(1)?;
                let im_end_out = state.arena.alloc_elems::<bf16>(1)?;

                self.embed_tokens.encode_head_slice(
                    &self.ctx,
                    &batch,
                    last_norm,
                    logits_bf16,
                    vocab.first_music_id as usize,
                    music_count,
                    h_dim,
                )?;
                self.embed_tokens.encode_head_slice(
                    &self.ctx,
                    &batch,
                    last_norm,
                    eos_out,
                    vocab.eos_token_id as usize,
                    1,
                    h_dim,
                )?;
                self.embed_tokens.encode_head_slice(
                    &self.ctx,
                    &batch,
                    last_norm,
                    im_end_out,
                    vocab.im_end_token_id as usize,
                    1,
                    h_dim,
                )?;
                encode_bf16_to_f32(&self.ctx, &batch, logits_bf16, logits_f32, music_count)?;
                batch.commit_and_wait()?;

                state.pos = next_pos;
                let music_vals = logits_f32.read_vec::<f32>(music_count)?;
                let eos_val = eos_out
                    .read_vec::<bf16>(1)?
                    .first()
                    .map_or(f32::NEG_INFINITY, |v| v.to_f32());
                let im_end_val = im_end_out
                    .read_vec::<bf16>(1)?
                    .first()
                    .map_or(f32::NEG_INFINITY, |v| v.to_f32());

                if music_sliced_only {
                    return Ok(Some(ChunkLogits::MusicSliced(
                        music_vals, eos_val, im_end_val,
                    )));
                }
                let mut full = vec![f32::NEG_INFINITY; self.cfg.vocab_size];
                if let Some(dst) = full.get_mut(
                    (vocab.first_music_id as usize)..(vocab.first_music_id as usize) + music_count,
                ) {
                    dst.copy_from_slice(&music_vals);
                }
                if let Some(slot) = full.get_mut(vocab.eos_token_id as usize) {
                    *slot = eos_val;
                }
                if let Some(slot) = full.get_mut(vocab.im_end_token_id as usize) {
                    *slot = im_end_val;
                }
                Ok(Some(ChunkLogits::Full(full)))
            }
            Stage::Plan => {
                // Skip the 32,768 masked-out music rows `[first_music_id..=last_music_id]`.
                let v_sz = self.cfg.vocab_size;
                let prefix_rows = (vocab.first_music_id as usize).min(v_sz);
                let tail_start = (vocab.last_music_id as usize).saturating_add(1).min(v_sz);
                let tail_rows = v_sz.saturating_sub(tail_start);

                let pref_bf16 = state.arena.alloc_elems::<bf16>(prefix_rows)?;
                let pref_f32 = state.arena.alloc_elems::<f32>(prefix_rows)?;
                if prefix_rows > 0 {
                    self.embed_tokens.encode_head_slice(
                        &self.ctx,
                        &batch,
                        last_norm,
                        pref_bf16,
                        0,
                        prefix_rows,
                        h_dim,
                    )?;
                    encode_bf16_to_f32(&self.ctx, &batch, pref_bf16, pref_f32, prefix_rows)?;
                }
                let tail_f32 = if tail_rows > 0 {
                    let tb = state.arena.alloc_elems::<bf16>(tail_rows)?;
                    let tf = state.arena.alloc_elems::<f32>(tail_rows)?;
                    self.embed_tokens.encode_head_slice(
                        &self.ctx, &batch, last_norm, tb, tail_start, tail_rows, h_dim,
                    )?;
                    encode_bf16_to_f32(&self.ctx, &batch, tb, tf, tail_rows)?;
                    Some(tf)
                } else {
                    None
                };
                batch.commit_and_wait()?;

                state.pos = next_pos;
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if prefix_rows > 0 {
                    let p_vals = pref_f32.read_vec::<f32>(prefix_rows)?;
                    if let Some(dst) = full.get_mut(..prefix_rows) {
                        dst.copy_from_slice(&p_vals);
                    }
                }
                if let Some(tf) = tail_f32 {
                    let t_vals = tf.read_vec::<f32>(tail_rows)?;
                    if let Some(dst) = full.get_mut(tail_start..tail_start + tail_rows) {
                        dst.copy_from_slice(&t_vals);
                    }
                }
                Ok(Some(ChunkLogits::Full(full)))
            }
            Stage::Abc => {
                // Skip all rows >= text_limit (`apply_stage_vocab_mask` masks them to -inf).
                let v_sz = self.cfg.vocab_size;
                let text_rows = (vocab.text_limit as usize).min(v_sz);
                let logits_bf16 = state.arena.alloc_elems::<bf16>(text_rows)?;
                let logits_f32 = state.arena.alloc_elems::<f32>(text_rows)?;
                if text_rows > 0 {
                    self.embed_tokens.encode_head_slice(
                        &self.ctx,
                        &batch,
                        last_norm,
                        logits_bf16,
                        0,
                        text_rows,
                        h_dim,
                    )?;
                    encode_bf16_to_f32(&self.ctx, &batch, logits_bf16, logits_f32, text_rows)?;
                }
                batch.commit_and_wait()?;

                state.pos = next_pos;
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if text_rows > 0 {
                    let vals = logits_f32.read_vec::<f32>(text_rows)?;
                    if let Some(dst) = full.get_mut(..text_rows) {
                        dst.copy_from_slice(&vals);
                    }
                }
                Ok(Some(ChunkLogits::Full(full)))
            }
        }
    }

    /// Single-token autoregressive decode wrapped in [`DecodeStepGraph`] for zero-update CUDA
    /// Graph replay (`pos_dev` / `kv_len_dev` updated in fixed device buffers before launch).
    fn forward_solo_decode_graphed(
        &self,
        state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        music_sliced_only: bool,
    ) -> LmResult<Option<ChunkLogits>> {
        let pos_offset = state.pos;
        let next_pos = pos_offset.saturating_add(1);
        let h_dim = self.cfg.hidden_size;
        let inter_dim = self.cfg.intermediate_size;
        let conv_dim = self.cfg.gdn_conv_dim();
        let gdn_val_dim = self.cfg.gdn_num_v_heads * self.cfg.gdn_head_v_dim;
        let q_total = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_total = self.cfg.num_kv_heads * self.cfg.head_dim;

        state.tok_buf.write_slice(0, token_ids)?;
        state.pos_dev.write_slice(0, &[pos_offset as u32])?;
        state.kv_len_dev.write_slice(0, &[next_pos as u32])?;

        // Reserve deterministic fixed-offset arena slices BEFORE capture/replay so both eager and
        // replayed executions write outputs to identical addresses.
        state.arena.reset();
        let hidden = state.arena.alloc_elems::<bf16>(h_dim)?;
        let norm_buf = state.arena.alloc_elems::<bf16>(h_dim)?;
        let mixer_out = state.arena.alloc_elems::<bf16>(h_dim)?;
        let loop_write = state.arena.alloc_elems::<bf16>(h_dim)?;
        let qkv_buf = state.arena.alloc_elems::<bf16>(conv_dim)?;
        let mixed_buf = state.arena.alloc_elems::<bf16>(conv_dim)?;
        let z_buf = state.arena.alloc_elems::<bf16>(gdn_val_dim)?;
        let b_buf = state.arena.alloc_elems::<bf16>(self.cfg.gdn_num_v_heads)?;
        let a_buf = state.arena.alloc_elems::<bf16>(self.cfg.gdn_num_v_heads)?;
        let gdn_y_f32 = state.arena.alloc_elems::<f32>(gdn_val_dim)?;
        let gdn_normed = state.arena.alloc_elems::<bf16>(gdn_val_dim)?;
        let q_gate_buf = state.arena.alloc_elems::<bf16>(2 * q_total)?;
        let q_buf = state.arena.alloc_elems::<bf16>(q_total)?;
        let gate_buf = state.arena.alloc_elems::<bf16>(q_total)?;
        let k_buf = state.arena.alloc_elems::<bf16>(kv_total)?;
        let v_buf = state.arena.alloc_elems::<bf16>(kv_total)?;
        let attn_out = state.arena.alloc_elems::<bf16>(q_total)?;
        let mlp_gate_up = state.arena.alloc_elems::<bf16>(2 * inter_dim)?;
        let mlp_act = state.arena.alloc_elems::<bf16>(inter_dim)?;

        let v_sz = self.cfg.vocab_size;
        let music_count = (vocab.last_music_id.saturating_sub(vocab.first_music_id) as usize) + 1;
        let prefix_rows = (vocab.first_music_id as usize).min(v_sz);
        let tail_start = (vocab.last_music_id as usize).saturating_add(1).min(v_sz);
        let tail_rows = v_sz.saturating_sub(tail_start);
        let text_rows = (vocab.text_limit as usize).min(v_sz);

        enum StageSlices<'a> {
            Music {
                logits_bf16: crate::metal_runtime::BufferSlice<'a>,
                logits_f32: crate::metal_runtime::BufferSlice<'a>,
                eos_out: crate::metal_runtime::BufferSlice<'a>,
                im_end_out: crate::metal_runtime::BufferSlice<'a>,
            },
            Plan {
                pref_bf16: crate::metal_runtime::BufferSlice<'a>,
                pref_f32: crate::metal_runtime::BufferSlice<'a>,
                tail: Option<(
                    crate::metal_runtime::BufferSlice<'a>,
                    crate::metal_runtime::BufferSlice<'a>,
                )>,
            },
            Abc {
                logits_bf16: crate::metal_runtime::BufferSlice<'a>,
                logits_f32: crate::metal_runtime::BufferSlice<'a>,
            },
        }

        let stage_tag: u64 = match active_stage {
            Stage::Music => 1,
            Stage::Plan => 2,
            Stage::Abc => 3,
        };
        let stage_slices = match active_stage {
            Stage::Music => StageSlices::Music {
                logits_bf16: state.arena.alloc_elems::<bf16>(music_count)?,
                logits_f32: state.arena.alloc_elems::<f32>(music_count)?,
                eos_out: state.arena.alloc_elems::<bf16>(1)?,
                im_end_out: state.arena.alloc_elems::<bf16>(1)?,
            },
            Stage::Plan => StageSlices::Plan {
                pref_bf16: state.arena.alloc_elems::<bf16>(prefix_rows.max(1))?,
                pref_f32: state.arena.alloc_elems::<f32>(prefix_rows.max(1))?,
                tail: if tail_rows > 0 {
                    Some((
                        state.arena.alloc_elems::<bf16>(tail_rows)?,
                        state.arena.alloc_elems::<f32>(tail_rows)?,
                    ))
                } else {
                    None
                },
            },
            Stage::Abc => StageSlices::Abc {
                logits_bf16: state.arena.alloc_elems::<bf16>(text_rows.max(1))?,
                logits_f32: state.arena.alloc_elems::<f32>(text_rows.max(1))?,
            },
        };

        let tok_slice = state.tok_buf.subslice(0, 4)?;
        let pos_slice = state.pos_dev.as_slice();
        let kv_len_slice = state.kv_len_dev.as_slice();
        let visits_ref = &state.visits;
        let graph_key = decode_graph_key(&[
            stage_tag,
            vocab.first_music_id as u64,
            vocab.last_music_id as u64,
            vocab.text_limit as u64,
            self.cfg.loop_depth.logical_layers() as u64,
        ]);

        let mut graph = std::mem::replace(
            &mut state.decode_graph,
            DecodeStepGraph::new(self.ctx.shared_context()),
        );
        let run_res = graph.run_or_capture_sync(graph_key, || -> LmResult<()> {
            let batch = self.ctx.begin_unretained_batch()?;
            self.embed_tokens
                .encode_lookup(&self.ctx, &batch, tok_slice, hidden, 1, h_dim, v_sz)?;

            let layer_map = self.cfg.logical_layer_map();
            let mut core_visit_idx = 0usize;
            for (logical_idx, &phys_idx) in layer_map.iter().enumerate() {
                if phys_idx == self.cfg.core_start {
                    if core_visit_idx == 0 {
                        encode_linear(
                            &self.ctx,
                            &batch,
                            hidden,
                            &self.loop_boundary.projection,
                            loop_write,
                            1,
                        )?;
                        encode_scale_rows_bf16_by_f32(
                            &self.ctx,
                            &batch,
                            loop_write,
                            self.loop_boundary.scale_f32.as_slice(),
                            loop_write,
                            1,
                            h_dim,
                        )?;
                        encode_loop_ortho_inject_devpos_bf16(
                            &self.ctx,
                            &batch,
                            self.loop_boundary.initial_state.as_slice(),
                            loop_write,
                            self.loop_boundary.decay_f32.as_slice(),
                            hidden,
                            pos_slice,
                            1,
                            h_dim,
                            self.loop_boundary.ortho_eps,
                        )?;
                    } else {
                        encode_loop_ortho_inject_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            loop_write,
                            self.loop_boundary.decay_f32.as_slice(),
                            hidden,
                            1,
                            h_dim,
                            self.loop_boundary.ortho_eps,
                        )?;
                    }
                    core_visit_idx += 1;
                }

                let layer = self.layers.get(phys_idx).ok_or_else(|| {
                    LmError::Config(format!("physical layer index {phys_idx} out of bounds"))
                })?;
                let vstate = visits_ref.get(logical_idx).ok_or_else(|| {
                    LmError::Config(format!("logical visit index {logical_idx} out of bounds"))
                })?;

                match (layer, vstate) {
                    (
                        PhysicalLayerWeights::Gdn(g),
                        VisitState::Gdn {
                            conv_state,
                            recurrent_state_f32,
                            ..
                        },
                    ) => {
                        encode_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            g.input_layernorm.as_slice(),
                            norm_buf,
                            1,
                            h_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_qkv, qkv_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_z, z_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_b, b_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_a, a_buf, 1)?;
                        encode_causal_conv1d_silu_bf16(
                            &self.ctx,
                            &batch,
                            qkv_buf,
                            g.conv1d_weight.as_slice(),
                            conv_state.as_slice(),
                            mixed_buf,
                            CausalConv1dParams {
                                seq_len: 1,
                                channels: conv_dim,
                                kernel_size: self.cfg.gdn_conv_kernel,
                                has_state: true,
                                update_state: true,
                                reverse: false,
                            },
                        )?;
                        encode_gdn_chunkwise_wy_f32(
                            &self.ctx,
                            &batch,
                            mixed_buf,
                            b_buf,
                            a_buf,
                            g.a_log_f32.as_slice(),
                            g.dt_bias_f32.as_slice(),
                            recurrent_state_f32.as_slice(),
                            gdn_y_f32,
                            None,
                            GdnScanParams {
                                seq_len: 1,
                                commit_len: 1,
                                num_k_heads: self.cfg.gdn_num_k_heads,
                                num_v_heads: self.cfg.gdn_num_v_heads,
                                head_k_dim: self.cfg.gdn_head_k_dim,
                                head_v_dim: self.cfg.gdn_head_v_dim,
                            },
                        )?;
                        encode_rmsnorm_gated_bf16(
                            &self.ctx,
                            &batch,
                            gdn_y_f32,
                            z_buf,
                            g.norm_weight.as_slice(),
                            gdn_normed,
                            self.cfg.gdn_num_v_heads,
                            self.cfg.gdn_head_v_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, gdn_normed, &g.out_proj, mixer_out, 1)?;
                        encode_add_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            mixer_out,
                            g.post_layernorm.as_slice(),
                            hidden,
                            norm_buf,
                            1,
                            h_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.mlp_gate_up, mlp_gate_up, 1)?;
                        encode_swiglu_split_bf16(
                            &self.ctx,
                            &batch,
                            mlp_gate_up,
                            mlp_act,
                            1,
                            inter_dim,
                        )?;
                        encode_linear(&self.ctx, &batch, mlp_act, &g.mlp_down, mixer_out, 1)?;
                        encode_add_bf16(&self.ctx, &batch, hidden, mixer_out, hidden, h_dim)?;
                    }
                    (
                        PhysicalLayerWeights::FullAttn(a),
                        VisitState::FullAttn { k_cache, v_cache },
                    ) => {
                        encode_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            a.input_layernorm.as_slice(),
                            norm_buf,
                            1,
                            h_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, norm_buf, &a.q_proj, q_gate_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &a.k_proj, k_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &a.v_proj, v_buf, 1)?;
                        encode_split_q_gate_bf16(
                            &self.ctx,
                            &batch,
                            q_gate_buf,
                            q_buf,
                            gate_buf,
                            1,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                        )?;
                        encode_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            a.q_norm.as_slice(),
                            q_buf,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            a.k_norm.as_slice(),
                            k_buf,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        #[allow(clippy::cast_precision_loss)]
                        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
                        encode_partial_rope_devpos_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            pos_slice,
                            1,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            self.cfg.rope_theta,
                        )?;
                        encode_partial_rope_devpos_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            pos_slice,
                            1,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            self.cfg.rope_theta,
                        )?;
                        encode_kv_cache_write_devpos_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            k_cache.as_slice(),
                            pos_slice,
                            1,
                            kv_total,
                            self.cfg.max_seq_len,
                        )?;
                        encode_kv_cache_write_devpos_bf16(
                            &self.ctx,
                            &batch,
                            v_buf,
                            v_cache.as_slice(),
                            pos_slice,
                            1,
                            kv_total,
                            self.cfg.max_seq_len,
                        )?;
                        encode_sdpa_gqa_gated_devlen_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            k_cache.as_slice(),
                            v_cache.as_slice(),
                            Some(gate_buf),
                            attn_out,
                            kv_len_slice,
                            pos_slice,
                            1,
                            self.cfg.num_q_heads,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            scale,
                            true,
                        )?;
                        encode_linear(&self.ctx, &batch, attn_out, &a.o_proj, mixer_out, 1)?;
                        encode_add_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            mixer_out,
                            a.post_layernorm.as_slice(),
                            hidden,
                            norm_buf,
                            1,
                            h_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, norm_buf, &a.mlp_gate_up, mlp_gate_up, 1)?;
                        encode_swiglu_split_bf16(
                            &self.ctx,
                            &batch,
                            mlp_gate_up,
                            mlp_act,
                            1,
                            inter_dim,
                        )?;
                        encode_linear(&self.ctx, &batch, mlp_act, &a.mlp_down, mixer_out, 1)?;
                        encode_add_bf16(&self.ctx, &batch, hidden, mixer_out, hidden, h_dim)?;
                    }
                    _ => {
                        return Err(LmError::Config(
                            "visit state type mismatched physical layer type".to_owned(),
                        ));
                    }
                }
            }

            encode_rmsnorm_offset_bf16(
                &self.ctx,
                &batch,
                hidden,
                self.final_norm.as_slice(),
                norm_buf,
                1,
                h_dim,
                self.cfg.rms_norm_eps,
            )?;

            match &stage_slices {
                StageSlices::Music {
                    logits_bf16,
                    logits_f32,
                    eos_out,
                    im_end_out,
                } => {
                    self.embed_tokens.encode_head_slice(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        *logits_bf16,
                        vocab.first_music_id as usize,
                        music_count,
                        h_dim,
                    )?;
                    self.embed_tokens.encode_head_slice(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        *eos_out,
                        vocab.eos_token_id as usize,
                        1,
                        h_dim,
                    )?;
                    self.embed_tokens.encode_head_slice(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        *im_end_out,
                        vocab.im_end_token_id as usize,
                        1,
                        h_dim,
                    )?;
                    encode_bf16_to_f32(&self.ctx, &batch, *logits_bf16, *logits_f32, music_count)?;
                }
                StageSlices::Plan {
                    pref_bf16,
                    pref_f32,
                    tail,
                } => {
                    if prefix_rows > 0 {
                        self.embed_tokens.encode_head_slice(
                            &self.ctx,
                            &batch,
                            norm_buf,
                            *pref_bf16,
                            0,
                            prefix_rows,
                            h_dim,
                        )?;
                        encode_bf16_to_f32(&self.ctx, &batch, *pref_bf16, *pref_f32, prefix_rows)?;
                    }
                    if let Some((tb, tf)) = tail {
                        self.embed_tokens.encode_head_slice(
                            &self.ctx, &batch, norm_buf, *tb, tail_start, tail_rows, h_dim,
                        )?;
                        encode_bf16_to_f32(&self.ctx, &batch, *tb, *tf, tail_rows)?;
                    }
                }
                StageSlices::Abc {
                    logits_bf16,
                    logits_f32,
                } => {
                    if text_rows > 0 {
                        self.embed_tokens.encode_head_slice(
                            &self.ctx,
                            &batch,
                            norm_buf,
                            *logits_bf16,
                            0,
                            text_rows,
                            h_dim,
                        )?;
                        encode_bf16_to_f32(
                            &self.ctx,
                            &batch,
                            *logits_bf16,
                            *logits_f32,
                            text_rows,
                        )?;
                    }
                }
            }
            batch.commit_and_wait()?;
            Ok(())
        });
        state.decode_graph = graph;
        run_res?;

        state.pos = next_pos;
        match stage_slices {
            StageSlices::Music {
                logits_f32,
                eos_out,
                im_end_out,
                ..
            } => {
                let music_vals = logits_f32.read_vec::<f32>(music_count)?;
                let eos_val = eos_out
                    .read_vec::<bf16>(1)?
                    .first()
                    .map_or(f32::NEG_INFINITY, |v| v.to_f32());
                let im_end_val = im_end_out
                    .read_vec::<bf16>(1)?
                    .first()
                    .map_or(f32::NEG_INFINITY, |v| v.to_f32());
                if music_sliced_only {
                    return Ok(Some(ChunkLogits::MusicSliced(
                        music_vals, eos_val, im_end_val,
                    )));
                }
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if let Some(dst) = full.get_mut(
                    (vocab.first_music_id as usize)..(vocab.first_music_id as usize) + music_count,
                ) {
                    dst.copy_from_slice(&music_vals);
                }
                if let Some(slot) = full.get_mut(vocab.eos_token_id as usize) {
                    *slot = eos_val;
                }
                if let Some(slot) = full.get_mut(vocab.im_end_token_id as usize) {
                    *slot = im_end_val;
                }
                Ok(Some(ChunkLogits::Full(full)))
            }
            StageSlices::Plan { pref_f32, tail, .. } => {
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if prefix_rows > 0 {
                    let p_vals = pref_f32.read_vec::<f32>(prefix_rows)?;
                    if let Some(dst) = full.get_mut(..prefix_rows) {
                        dst.copy_from_slice(&p_vals);
                    }
                }
                if let Some((_, tf)) = tail {
                    let t_vals = tf.read_vec::<f32>(tail_rows)?;
                    if let Some(dst) = full.get_mut(tail_start..tail_start + tail_rows) {
                        dst.copy_from_slice(&t_vals);
                    }
                }
                Ok(Some(ChunkLogits::Full(full)))
            }
            StageSlices::Abc { logits_f32, .. } => {
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if text_rows > 0 {
                    let vals = logits_f32.read_vec::<f32>(text_rows)?;
                    if let Some(dst) = full.get_mut(..text_rows) {
                        dst.copy_from_slice(&vals);
                    }
                }
                Ok(Some(ChunkLogits::Full(full)))
            }
        }
    }
}

enum ChunkLogits {
    Full(Vec<f32>),
    MusicSliced(Vec<f32>, f32, f32),
    Block(StageBlockLogits),
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
mod tests {
    use super::*;
    use crate::{
        lm::sampler::{
            DeterministicRng, apply_stage_vocab_mask, apply_window_repetition_penalty,
            sample_from_logits,
        },
        metal_runtime::quantize_bf16_to_int4_g32,
    };

    fn make_bf16_buf(ctx: &MetalContext, len: usize, scale: f32) -> MetalBuffer {
        let vals: Vec<bf16> = (0..len)
            .map(|i| bf16::from_f32((((i * 13) % 29) as f32 - 14.0) * scale))
            .collect();
        ctx.buffer_from_slice(&vals)
            .unwrap_or_else(|_| unreachable!())
    }

    fn make_linear(ctx: &MetalContext, out_f: usize, in_f: usize, quant4: bool) -> LinearWeight {
        let vals: Vec<bf16> = (0..out_f * in_f)
            .map(|i| bf16::from_f32((((i * 7) % 19) as f32 - 9.0) * 0.02))
            .collect();
        if quant4 && in_f.is_multiple_of(32) {
            quantize_bf16_to_int4_g32(ctx, &vals, out_f, in_f, None)
                .unwrap_or_else(|_| unreachable!())
        } else {
            LinearWeight::Bf16 {
                weight: ctx
                    .buffer_from_slice(&vals)
                    .unwrap_or_else(|_| unreachable!()),
                bias: None,
                in_features: in_f,
                out_features: out_f,
            }
        }
    }

    #[test]
    fn test_should_run_synthetic_looped_qwen35_prefill_and_music_decode_on_metal() {
        let ctx = Arc::new(MetalContext::new().unwrap_or_else(|_| unreachable!()));
        // Mini 12-physical-layer looped Qwen3.5 (4 prelude + 4 core x 2 + 4 coda = 16 logical
        // layers)
        let cfg = LoopedQwen35Config {
            hidden_size: 64,
            intermediate_size: 128,
            num_physical_layers: 12,
            core_start: 4,
            core_end: 8,
            full_attention_interval: 4,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10_000_000.0,
            gdn_num_k_heads: 2,
            gdn_num_v_heads: 2,
            gdn_head_k_dim: 32,
            gdn_head_v_dim: 32,
            gdn_conv_kernel: 4,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            max_seq_len: 64,
            loop_depth: LoopDepth::Two,
        };
        let vocab = VocabLayout {
            vocab_size: 128,
            text_limit: 80,
            first_music_id: 88,
            last_music_id: 119,
            eos_token_id: 126,
            im_end_token_id: 127,
            think_end_token_id: 82,
        };

        let conv_dim = cfg.gdn_conv_dim();
        let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
        let q_tot = cfg.num_q_heads * cfg.head_dim;
        let kv_tot = cfg.num_kv_heads * cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.num_physical_layers);
        for i in 0..cfg.num_physical_layers {
            if cfg.is_full_attention(i) {
                layers.push(PhysicalLayerWeights::FullAttn(FullAttnLayerWeights {
                    input_layernorm: make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
                    q_proj: make_linear(&ctx, 2 * q_tot, cfg.hidden_size, true),
                    k_proj: make_linear(&ctx, kv_tot, cfg.hidden_size, true),
                    v_proj: make_linear(&ctx, kv_tot, cfg.hidden_size, true),
                    q_norm: make_bf16_buf(&ctx, cfg.head_dim, 0.01),
                    k_norm: make_bf16_buf(&ctx, cfg.head_dim, 0.01),
                    o_proj: make_linear(&ctx, cfg.hidden_size, q_tot, true),
                    post_layernorm: make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
                    mlp_gate_up: make_linear(
                        &ctx,
                        2 * cfg.intermediate_size,
                        cfg.hidden_size,
                        true,
                    ),
                    mlp_down: make_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, true),
                }));
            } else {
                layers.push(PhysicalLayerWeights::Gdn(GdnLayerWeights {
                    input_layernorm: make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
                    in_proj_qkv: make_linear(&ctx, conv_dim, cfg.hidden_size, true),
                    in_proj_z: make_linear(&ctx, val_dim, cfg.hidden_size, true),
                    in_proj_b: make_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, false),
                    in_proj_a: make_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, false),
                    conv1d_weight: make_bf16_buf(&ctx, conv_dim * cfg.gdn_conv_kernel, 0.05),
                    a_log_f32: ctx
                        .buffer_from_slice(&vec![-1.0f32; cfg.gdn_num_v_heads])
                        .unwrap_or_else(|_| unreachable!()),
                    dt_bias_f32: ctx
                        .buffer_from_slice(&vec![0.2f32; cfg.gdn_num_v_heads])
                        .unwrap_or_else(|_| unreachable!()),
                    norm_weight: ctx
                        .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_v_dim])
                        .unwrap_or_else(|_| unreachable!()),
                    out_proj: make_linear(&ctx, cfg.hidden_size, val_dim, true),
                    post_layernorm: make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
                    mlp_gate_up: make_linear(
                        &ctx,
                        2 * cfg.intermediate_size,
                        cfg.hidden_size,
                        true,
                    ),
                    mlp_down: make_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, true),
                }));
            }
        }

        let loop_boundary = LoopBoundaryWeights {
            projection: make_linear(&ctx, cfg.hidden_size, cfg.hidden_size, false),
            scale_f32: ctx
                .buffer_from_slice(&vec![0.5f32; cfg.hidden_size])
                .unwrap_or_else(|_| unreachable!()),
            decay_f32: ctx
                .buffer_from_slice(&vec![0.7f32; cfg.hidden_size])
                .unwrap_or_else(|_| unreachable!()),
            initial_state: make_bf16_buf(&ctx, cfg.max_seq_len * cfg.hidden_size, 0.01),
            ortho_eps: Some(1e-6),
        };

        let model = LoopedQwen35Model::from_parts(
            Arc::clone(&ctx),
            cfg,
            make_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 0.03),
            layers,
            loop_boundary,
            make_bf16_buf(&ctx, cfg.hidden_size, 0.01),
        );
        assert!(model.is_ok());

        if let Ok(model) = model {
            let state = LmState::new(&ctx, &cfg);
            assert!(state.is_ok());
            if let Ok(mut state) = state {
                // 1) Prefill 4 tokens in Plan stage
                let plan_logits =
                    model.forward_logits(&mut state, &[1, 2, 3, 4], Stage::Plan, &vocab);
                assert!(plan_logits.is_ok());
                assert_eq!(state.position(), 4);

                // 2) Generate 5 music tokens using sliced 34-row music head + exact f32 sampler
                let mut rng = DeterministicRng::new(42);
                let mut history = Vec::new();
                let mut cur = 88u32;
                let params = crate::core::SamplingParams::music_default();
                for _ in 0..5 {
                    let logits = model.forward_logits(&mut state, &[cur], Stage::Music, &vocab);
                    assert!(logits.is_ok());
                    if let Ok(mut logits) = logits {
                        apply_stage_vocab_mask(&mut logits, Stage::Music, &vocab);
                        apply_window_repetition_penalty(
                            &mut logits,
                            &history,
                            params.penalty,
                            params.window,
                        );
                        let tok = sample_from_logits(&logits, &params, &mut rng);
                        assert!(tok.is_ok());
                        if let Ok(tok) = tok {
                            assert!(
                                (tok >= vocab.first_music_id && tok <= vocab.last_music_id)
                                    || vocab.is_stop_token(Stage::Music, tok)
                            );
                            history.push(tok);
                            cur = tok;
                        }
                    }
                }
                assert_eq!(state.position(), 9);

                // 3) Prove non-destructive verify + partial commit (keep = 1, 3, 5) matches plain
                //    1-by-1 decode logits identically (zero GDN/conv/KV drift).
                let tap_layers = [1usize, 4, 8, 12, 15];
                for keep in [1usize, 3, 5] {
                    let mut st_ref = LmState::new(&ctx, &cfg).unwrap_or_else(|_| unreachable!());
                    let mut st_spec = LmState::new(&ctx, &cfg).unwrap_or_else(|_| unreachable!());
                    let mut cap =
                        SpecVerifyCapture::new(&ctx, &cfg, 6, 5).unwrap_or_else(|_| unreachable!());

                    let _ = model
                        .forward_logits(&mut st_ref, &[1, 2, 3, 4], Stage::Music, &vocab)
                        .unwrap_or_else(|_| unreachable!());
                    let _ = model
                        .prefill_with_taps(
                            &mut st_spec,
                            &[1, 2, 3, 4],
                            Stage::Music,
                            &vocab,
                            &tap_layers,
                            |_, _| Ok(()),
                        )
                        .unwrap_or_else(|_| unreachable!());

                    let block = [88u32, 91, 95, 102, 108];
                    let blk = model
                        .verify_block_with_taps(
                            &mut st_spec,
                            &mut cap,
                            &block,
                            Stage::Music,
                            &vocab,
                            &tap_layers,
                        )
                        .unwrap_or_else(|_| unreachable!());
                    assert_eq!(st_spec.position(), 4, "verify must not advance position");
                    model
                        .commit_verified_prefix(&mut st_spec, &cap, keep)
                        .unwrap_or_else(|_| unreachable!());
                    assert_eq!(st_spec.position(), 4 + keep);

                    let mut ref_last = None;
                    for &tok in &block[..keep] {
                        ref_last = Some(
                            model
                                .forward_music_logits_sliced(&mut st_ref, &[tok], &vocab)
                                .unwrap_or_else(|_| unreachable!()),
                        );
                    }
                    if let (
                        StageBlockLogits::Music {
                            music_count,
                            music: blk_m,
                            ..
                        },
                        Some((rm, _, _)),
                    ) = (&blk, &ref_last)
                    {
                        let row = &blk_m[(keep - 1) * music_count..keep * music_count];
                        let ver_err = row
                            .iter()
                            .zip(rm.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            ver_err < 1e-3,
                            "keep={keep} verify row drifted from 1-by-1 decode: ver_err={ver_err}"
                        );
                    }

                    // Next-token logits after partial commit must match plain decode identically.
                    let (ref_m, ref_eos, ref_im) = model
                        .forward_music_logits_sliced(&mut st_ref, &[111], &vocab)
                        .unwrap_or_else(|_| unreachable!());
                    let (spec_m, spec_eos, spec_im) = model
                        .forward_music_logits_sliced(&mut st_spec, &[111], &vocab)
                        .unwrap_or_else(|_| unreachable!());
                    let max_err = ref_m
                        .iter()
                        .zip(spec_m.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max)
                        .max((ref_eos - spec_eos).abs())
                        .max((ref_im - spec_im).abs());
                    assert!(
                        max_err < 1e-3,
                        "keep={keep} partial commit drifted from 1-by-1 decode: max_err={max_err}"
                    );
                }
            }
        }
    }
}
