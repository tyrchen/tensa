//! Native Metal/CUDA `DSpark` 5-layer speculative drafter (`Qwen3DSparkModel`, `clade:RES-186` §3).
//!
//! Architecture verified 1:1 against `ACE-Music/ACE-Music-V1-Flash` (`drafter/config.json`) and
//! `mlx-dspark 0.21.3`:
//! - **Plain Qwen3 `RMSNorm`** (`w * x / rms`, NO `+ 1.0` offset) on `hidden_norm`, `norm`,
//!   `input_layernorm`, `post_attention_layernorm`, `q_norm`, and `k_norm`.
//! - **Context fusion (`update_context`)**: `fused = hidden_norm(fc(concat_5_taps))` -> each of 5
//!   layers projects `k = rope_full(k_norm(k_proj(fused)))`, `v = v_proj(fused)` directly into
//!   preallocated per-layer `ctx_k / ctx_v` caches (NO `input_layernorm` on `fused`).
//! - **Parallel bidirectional block (`draft_block_base_logits`)**: `[anchor, mask * (B - 1)]`
//!   embedded via the target's shared `embed_tokens` (skipping 2.3 GiB of duplicate tables!),
//!   passes through 5 full-attention layers where each slot attends bidirectionally over
//!   `[ctx_k[0..ctx_len], k_blk[0..B]]`, normalized by `norm`, and projected via target's shared
//!   stage-sliced `lm_head` on slots `0..draft_count`.
//! - **Low-rank Markov head (`VanillaMarkov`)**: sequential `bias = markov_w2_stage @
//!   markov_w1[prev]` added to each slot's base logits before stage masking, windowed repetition
//!   penalty, and truncated FP32 sampling.

use std::sync::Arc;

use half::bf16;

use crate::{
    core::{SamplingParams, Stage, WeightPrecision},
    lm::{
        dspark::DSparkConfig,
        error::{LmError, LmResult},
        model::{LoopedQwen35Model, StageBlockLogits},
        sampler::{
            DeterministicRng, VocabLayout, apply_stage_vocab_mask, apply_window_repetition_penalty,
            sample_from_distribution, truncated_distribution, truncated_music_distribution,
        },
    },
    metal_runtime::{
        BufferSlice, LinearWeight, MetalBuffer, MetalContext, MetalResidencySet, SafetensorsReader,
        ScratchArena,
        gdn_attn::{
            SdpaParams, encode_kv_cache_write_bf16, encode_partial_rope_bf16,
            encode_sdpa_gqa_gated_bf16,
        },
        ops::{
            encode_add_bf16, encode_add_rmsnorm_plain_bf16, encode_bf16_to_f32, encode_linear,
            encode_linear_bf16, encode_rmsnorm_plain_bf16, encode_swiglu_split_bf16,
        },
    },
};

/// GPU weights for one `DSpark` Qwen3 full-attention layer (no output gate, plain `RMSNorm`).
#[derive(Debug)]
pub struct DSparkLayerWeights {
    /// Plain `input_layernorm` `[H]` (BF16).
    pub input_layernorm: MetalBuffer,
    /// `self_attn.q_proj` `[num_q_heads * head_dim, H]`.
    pub q_proj: LinearWeight,
    /// `self_attn.k_proj` `[num_kv_heads * head_dim, H]`.
    pub k_proj: LinearWeight,
    /// `self_attn.v_proj` `[num_kv_heads * head_dim, H]`.
    pub v_proj: LinearWeight,
    /// Plain `self_attn.q_norm` `[head_dim]` (BF16).
    pub q_norm: MetalBuffer,
    /// Plain `self_attn.k_norm` `[head_dim]` (BF16).
    pub k_norm: MetalBuffer,
    /// `self_attn.o_proj` `[H, num_q_heads * head_dim]`.
    pub o_proj: LinearWeight,
    /// Plain `post_attention_layernorm` `[H]` (BF16).
    pub post_layernorm: MetalBuffer,
    /// Stacked `mlp.gate_proj` + `mlp.up_proj` `[2 * intermediate, H]`.
    pub mlp_gate_up: LinearWeight,
    /// `mlp.down_proj` `[H, intermediate]`.
    pub mlp_down: LinearWeight,
}

/// Drafted tokens and their sparse truncated draft distributions (`(token_id, probability)`).
pub type DraftBlockOutput = (Vec<u32>, Vec<Vec<(u32, f32)>>);

/// Reusable per-session GPU context KV cache and scratch arena for [`DSparkDrafter`].
#[derive(Debug)]
pub struct DSparkState {
    ctx_k: Vec<MetalBuffer>,
    ctx_v: Vec<MetalBuffer>,
    ctx_len: usize,
    max_seq_len: usize,
    block_size: usize,
    block_tok_buf: MetalBuffer,
    arena: ScratchArena,
}

impl DSparkState {
    /// Allocates per-layer context KV caches (`[max_seq_len + block_size, kv_heads, head_dim]`)
    /// with reserved tail slots so block K/V writes in-place with zero context copy.
    ///
    /// # Errors
    /// Returns [`LmError::Metal`] if buffer allocation fails.
    pub fn new(ctx: &MetalContext, cfg: &DSparkConfig) -> LmResult<Self> {
        let total_slots = cfg.max_seq_len.saturating_add(cfg.block_size);
        let kv_bytes = total_slots
            .saturating_mul(cfg.num_kv_heads)
            .saturating_mul(cfg.head_dim)
            .saturating_mul(2);
        let mut ctx_k = Vec::with_capacity(cfg.num_layers);
        let mut ctx_v = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            ctx_k.push(ctx.alloc_buffer(kv_bytes)?);
            ctx_v.push(ctx.alloc_buffer(kv_bytes)?);
        }
        let block_tok_buf = ctx.alloc_buffer(cfg.block_size.saturating_mul(4).max(4))?;
        let arena = ScratchArena::new(ctx, 24 * 1024 * 1024)?;
        Ok(Self {
            ctx_k,
            ctx_v,
            ctx_len: 0,
            max_seq_len: cfg.max_seq_len,
            block_size: cfg.block_size,
            block_tok_buf,
            arena,
        })
    }

    /// Resets context length to `0` for a fresh generation stage (buffers are reused in place).
    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.arena.reset();
    }

    /// Current committed context length in tokens.
    #[must_use]
    pub const fn context_len(&self) -> usize {
        self.ctx_len
    }
}

/// Resident 5-layer `DSpark` speculative drafter running on native Metal / CUDA.
#[derive(Debug)]
pub struct DSparkDrafter {
    ctx: Arc<MetalContext>,
    cfg: DSparkConfig,
    fc: LinearWeight,
    hidden_norm: MetalBuffer,
    layers: Vec<DSparkLayerWeights>,
    final_norm: MetalBuffer,
    markov_w1: MetalBuffer,
    markov_w2: MetalBuffer,
    _residency: MetalResidencySet,
}

impl DSparkDrafter {
    /// Assembles a resident [`DSparkDrafter`] from loaded GPU buffers and pins them in residency.
    ///
    /// # Errors
    /// Returns [`LmError::Config`] if layer count mismatches config or residency setup fails.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        ctx: Arc<MetalContext>,
        cfg: DSparkConfig,
        fc: LinearWeight,
        hidden_norm: MetalBuffer,
        layers: Vec<DSparkLayerWeights>,
        final_norm: MetalBuffer,
        markov_w1: MetalBuffer,
        markov_w2: MetalBuffer,
    ) -> LmResult<Self> {
        if layers.len() != cfg.num_layers {
            return Err(LmError::Config(format!(
                "expected {} DSpark layers, got {}",
                cfg.num_layers,
                layers.len()
            )));
        }
        let mut residency = ctx.new_residency_set(128)?;
        fc.add_to_residency(&mut residency);
        residency.add_buffer(&hidden_norm);
        residency.add_buffer(&final_norm);
        residency.add_buffer(&markov_w1);
        residency.add_buffer(&markov_w2);
        for l in &layers {
            residency.add_buffer(&l.input_layernorm);
            l.q_proj.add_to_residency(&mut residency);
            l.k_proj.add_to_residency(&mut residency);
            l.v_proj.add_to_residency(&mut residency);
            residency.add_buffer(&l.q_norm);
            residency.add_buffer(&l.k_norm);
            l.o_proj.add_to_residency(&mut residency);
            residency.add_buffer(&l.post_layernorm);
            l.mlp_gate_up.add_to_residency(&mut residency);
            l.mlp_down.add_to_residency(&mut residency);
        }
        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            cfg,
            fc,
            hidden_norm,
            layers,
            final_norm,
            markov_w1,
            markov_w2,
            _residency: residency,
        })
    }

    /// Loads `drafter/model.safetensors` while skipping the 2.3 GiB duplicate `embed_tokens` and
    /// `lm_head` tables (reused directly from the target [`LoopedQwen35Model`]).
    ///
    /// Per `clade:RES-186` §3, linear projections default to `WeightPrecision::Int8` (preserving
    /// full acceptance rate while halving memory & caching in `QuantCache`), while `markov_w1` and
    /// `markov_w2` stay in BF16.
    ///
    /// # Errors
    /// Returns [`LmError`] if required tensors are missing or GPU allocation fails.
    pub fn from_safetensors(
        ctx: Arc<MetalContext>,
        reader: &SafetensorsReader,
        cfg: DSparkConfig,
        precision: WeightPrecision,
    ) -> LmResult<Self> {
        let linear_prec = match std::env::var("TENSA_ACE_DSPARK_PREC").as_deref() {
            Ok("bf16") => WeightPrecision::Bf16,
            Ok("int8") => WeightPrecision::Int8,
            Ok("int4") => WeightPrecision::Int4,
            _ => precision,
        };
        let fc = reader.load_linear_flex(&ctx, "fc.weight", None, false, linear_prec)?;
        let hidden_norm = reader.load_bf16_buffer(&ctx, "hidden_norm.weight")?;
        let final_norm = reader.load_bf16_buffer(&ctx, "norm.weight")?;
        let markov_w1 = reader.load_bf16_buffer(&ctx, "markov_head.markov_w1.weight")?;
        let markov_w2 = reader.load_bf16_buffer(&ctx, "markov_head.markov_w2.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("layers.{i}");
            let input_layernorm =
                reader.load_bf16_buffer(&ctx, &format!("{p}.input_layernorm.weight"))?;
            let q_proj = reader.load_linear_flex(
                &ctx,
                &format!("{p}.self_attn.q_proj.weight"),
                None,
                false,
                linear_prec,
            )?;
            let k_proj = reader.load_linear_flex(
                &ctx,
                &format!("{p}.self_attn.k_proj.weight"),
                None,
                false,
                linear_prec,
            )?;
            let v_proj = reader.load_linear_flex(
                &ctx,
                &format!("{p}.self_attn.v_proj.weight"),
                None,
                false,
                linear_prec,
            )?;
            let q_norm = reader.load_bf16_buffer(&ctx, &format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = reader.load_bf16_buffer(&ctx, &format!("{p}.self_attn.k_norm.weight"))?;
            let o_proj = reader.load_linear_flex(
                &ctx,
                &format!("{p}.self_attn.o_proj.weight"),
                None,
                false,
                linear_prec,
            )?;
            let post_layernorm =
                reader.load_bf16_buffer(&ctx, &format!("{p}.post_attention_layernorm.weight"))?;
            let mlp_gate_up = reader.load_stacked_linear_flex(
                &ctx,
                &format!("{p}.mlp.gate_proj.weight"),
                &format!("{p}.mlp.up_proj.weight"),
                linear_prec,
            )?;
            let mlp_down = reader.load_linear_flex(
                &ctx,
                &format!("{p}.mlp.down_proj.weight"),
                None,
                false,
                linear_prec,
            )?;
            layers.push(DSparkLayerWeights {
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
            });
        }

        Self::from_parts(
            ctx,
            cfg,
            fc,
            hidden_norm,
            layers,
            final_norm,
            markov_w1,
            markov_w2,
        )
    }

    /// Returns the drafter configuration.
    #[must_use]
    pub const fn config(&self) -> &DSparkConfig {
        &self.cfg
    }

    /// Projects `num_rows` concatenated target hidden taps (`[num_rows, 5 * H]` BF16) through
    /// `hidden_norm(fc(taps))` and appends each layer's rotated K and V to `state.ctx_k / ctx_v`.
    ///
    /// Matches `mlx_dspark/model.py::DSparkDrafter::update_context` verbatim (no `input_layernorm`
    /// applied to `fused`).
    ///
    /// # Errors
    /// Returns [`LmError`] on context overflow or GPU execution failure.
    pub fn update_context(
        &self,
        state: &mut DSparkState,
        taps_cat: BufferSlice<'_>,
        num_rows: usize,
    ) -> LmResult<()> {
        if num_rows == 0 {
            return Ok(());
        }
        let next_ctx = state.ctx_len.saturating_add(num_rows);
        if next_ctx > state.max_seq_len {
            return Err(LmError::ContextOverflow {
                current: next_ctx,
                limit: state.max_seq_len,
            });
        }

        state.arena.reset();
        let h_dim = self.cfg.hidden_size;
        let kv_total = self.cfg.num_kv_heads * self.cfg.head_dim;
        let total_slots = state.max_seq_len + state.block_size;

        let fused = state.arena.alloc_elems::<bf16>(num_rows * h_dim)?;
        let k_buf = state.arena.alloc_elems::<bf16>(num_rows * kv_total)?;
        let v_buf = state.arena.alloc_elems::<bf16>(num_rows * kv_total)?;

        let batch = self.ctx.begin_unretained_batch()?;
        encode_linear(&self.ctx, &batch, taps_cat, &self.fc, fused, num_rows)?;
        encode_rmsnorm_plain_bf16(
            &self.ctx,
            &batch,
            fused,
            self.hidden_norm.as_slice(),
            fused,
            num_rows,
            h_dim,
            self.cfg.rms_norm_eps,
        )?;

        for (layer, (ctx_k, ctx_v)) in self
            .layers
            .iter()
            .zip(state.ctx_k.iter().zip(state.ctx_v.iter()))
        {
            encode_linear(&self.ctx, &batch, fused, &layer.k_proj, k_buf, num_rows)?;
            encode_linear(&self.ctx, &batch, fused, &layer.v_proj, v_buf, num_rows)?;
            encode_rmsnorm_plain_bf16(
                &self.ctx,
                &batch,
                k_buf,
                layer.k_norm.as_slice(),
                k_buf,
                num_rows * self.cfg.num_kv_heads,
                self.cfg.head_dim,
                self.cfg.rms_norm_eps,
            )?;
            encode_partial_rope_bf16(
                &self.ctx,
                &batch,
                k_buf,
                num_rows,
                self.cfg.num_kv_heads,
                self.cfg.head_dim,
                self.cfg.head_dim,
                state.ctx_len,
                self.cfg.rope_theta,
            )?;
            encode_kv_cache_write_bf16(
                &self.ctx,
                &batch,
                k_buf,
                ctx_k.as_slice(),
                num_rows,
                kv_total,
                state.ctx_len,
                total_slots,
            )?;
            encode_kv_cache_write_bf16(
                &self.ctx,
                &batch,
                v_buf,
                ctx_v.as_slice(),
                num_rows,
                kv_total,
                state.ctx_len,
                total_slots,
            )?;
        }

        batch.commit_and_wait()?;
        state.ctx_len = next_ctx;
        Ok(())
    }

    /// Runs the 5-layer bidirectional draft block (`[anchor, mask * (block_size - 1)]`) over the
    /// cached target context and projects the leading `draft_count` slots through the target's
    /// stage-sliced LM head.
    ///
    /// # Errors
    /// Returns [`LmError`] on invalid `draft_count`, context overflow, or GPU execution error.
    #[allow(clippy::too_many_lines)]
    pub fn draft_block_base_logits(
        &self,
        state: &mut DSparkState,
        target: &LoopedQwen35Model,
        anchor: u32,
        draft_count: usize,
        active_stage: Stage,
        vocab: &VocabLayout,
    ) -> LmResult<StageBlockLogits> {
        let block_size = self.cfg.block_size;
        if draft_count == 0 || draft_count > block_size {
            return Err(LmError::Config(format!(
                "draft_count {draft_count} must be in 1..={block_size}"
            )));
        }
        let block_offset = state.ctx_len;
        let total_k = block_offset.saturating_add(block_size);
        let total_slots = state.max_seq_len.saturating_add(state.block_size);
        if total_k > total_slots {
            return Err(LmError::ContextOverflow {
                current: total_k,
                limit: total_slots,
            });
        }

        let mut block_ids = vec![self.cfg.mask_token_id; block_size];
        if let Some(slot0) = block_ids.first_mut() {
            *slot0 = anchor;
        }
        state.block_tok_buf.write_slice(0, &block_ids)?;
        let tok_slice = state.block_tok_buf.subslice(0, block_size * 4)?;

        state.arena.reset();
        let h_dim = self.cfg.hidden_size;
        let inter_dim = self.cfg.intermediate_size;
        let q_total = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_total = self.cfg.num_kv_heads * self.cfg.head_dim;

        let hidden = state.arena.alloc_elems::<bf16>(block_size * h_dim)?;
        let norm_buf = state.arena.alloc_elems::<bf16>(block_size * h_dim)?;
        let q_buf = state.arena.alloc_elems::<bf16>(block_size * q_total)?;
        let k_buf = state.arena.alloc_elems::<bf16>(block_size * kv_total)?;
        let v_buf = state.arena.alloc_elems::<bf16>(block_size * kv_total)?;
        let attn_out = state.arena.alloc_elems::<bf16>(block_size * q_total)?;
        let mixer_out = state.arena.alloc_elems::<bf16>(block_size * h_dim)?;
        let mlp_gate_up = state
            .arena
            .alloc_elems::<bf16>(block_size * 2 * inter_dim)?;
        let mlp_act = state.arena.alloc_elems::<bf16>(block_size * inter_dim)?;

        let batch = self.ctx.begin_unretained_batch()?;
        // Reuse target embed_tokens (NO hidden_norm on block input, per mlx_dspark/model.py).
        target.embed_table().encode_lookup(
            &self.ctx,
            &batch,
            tok_slice,
            hidden,
            block_size,
            h_dim,
            self.cfg.vocab_size,
        )?;

        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

        for (layer, (ctx_k, ctx_v)) in self
            .layers
            .iter()
            .zip(state.ctx_k.iter().zip(state.ctx_v.iter()))
        {
            encode_rmsnorm_plain_bf16(
                &self.ctx,
                &batch,
                hidden,
                layer.input_layernorm.as_slice(),
                norm_buf,
                block_size,
                h_dim,
                self.cfg.rms_norm_eps,
            )?;
            encode_linear(
                &self.ctx,
                &batch,
                norm_buf,
                &layer.q_proj,
                q_buf,
                block_size,
            )?;
            encode_linear(
                &self.ctx,
                &batch,
                norm_buf,
                &layer.k_proj,
                k_buf,
                block_size,
            )?;
            encode_linear(
                &self.ctx,
                &batch,
                norm_buf,
                &layer.v_proj,
                v_buf,
                block_size,
            )?;

            encode_rmsnorm_plain_bf16(
                &self.ctx,
                &batch,
                q_buf,
                layer.q_norm.as_slice(),
                q_buf,
                block_size * self.cfg.num_q_heads,
                self.cfg.head_dim,
                self.cfg.rms_norm_eps,
            )?;
            encode_rmsnorm_plain_bf16(
                &self.ctx,
                &batch,
                k_buf,
                layer.k_norm.as_slice(),
                k_buf,
                block_size * self.cfg.num_kv_heads,
                self.cfg.head_dim,
                self.cfg.rms_norm_eps,
            )?;
            encode_partial_rope_bf16(
                &self.ctx,
                &batch,
                q_buf,
                block_size,
                self.cfg.num_q_heads,
                self.cfg.head_dim,
                self.cfg.head_dim,
                block_offset,
                self.cfg.rope_theta,
            )?;
            encode_partial_rope_bf16(
                &self.ctx,
                &batch,
                k_buf,
                block_size,
                self.cfg.num_kv_heads,
                self.cfg.head_dim,
                self.cfg.head_dim,
                block_offset,
                self.cfg.rope_theta,
            )?;
            // Write block K/V into scratch tail [block_offset..total_k] (zero context copy!).
            encode_kv_cache_write_bf16(
                &self.ctx,
                &batch,
                k_buf,
                ctx_k.as_slice(),
                block_size,
                kv_total,
                block_offset,
                total_slots,
            )?;
            encode_kv_cache_write_bf16(
                &self.ctx,
                &batch,
                v_buf,
                ctx_v.as_slice(),
                block_size,
                kv_total,
                block_offset,
                total_slots,
            )?;

            // Bidirectional cross+self attention over [ctx_k[0..block_offset], k_blk[0..B]].
            encode_sdpa_gqa_gated_bf16(
                &self.ctx,
                &batch,
                q_buf,
                ctx_k.as_slice(),
                ctx_v.as_slice(),
                None,
                attn_out,
                SdpaParams {
                    l_q: block_size,
                    l_k: total_k,
                    num_q_heads: self.cfg.num_q_heads,
                    num_kv_heads: self.cfg.num_kv_heads,
                    head_dim: self.cfg.head_dim,
                    scale,
                    is_causal: false,
                    q_offset: block_offset,
                },
            )?;
            encode_linear(
                &self.ctx,
                &batch,
                attn_out,
                &layer.o_proj,
                mixer_out,
                block_size,
            )?;
            encode_add_rmsnorm_plain_bf16(
                &self.ctx,
                &batch,
                hidden,
                mixer_out,
                layer.post_layernorm.as_slice(),
                hidden,
                norm_buf,
                block_size,
                h_dim,
                self.cfg.rms_norm_eps,
            )?;
            encode_linear(
                &self.ctx,
                &batch,
                norm_buf,
                &layer.mlp_gate_up,
                mlp_gate_up,
                block_size,
            )?;
            encode_swiglu_split_bf16(
                &self.ctx,
                &batch,
                mlp_gate_up,
                mlp_act,
                block_size,
                inter_dim,
            )?;
            encode_linear(
                &self.ctx,
                &batch,
                mlp_act,
                &layer.mlp_down,
                mixer_out,
                block_size,
            )?;
            encode_add_bf16(
                &self.ctx,
                &batch,
                hidden,
                mixer_out,
                hidden,
                block_size * h_dim,
            )?;
        }

        // DeepSpec anchor-as-pos0 (`logits_start = 0`): normalize and score slots `0..draft_count`.
        let head_in = hidden.subslice(0, draft_count * h_dim * 2)?;
        let head_norm = norm_buf.subslice(0, draft_count * h_dim * 2)?;
        encode_rmsnorm_plain_bf16(
            &self.ctx,
            &batch,
            head_in,
            self.final_norm.as_slice(),
            head_norm,
            draft_count,
            h_dim,
            self.cfg.rms_norm_eps,
        )?;

        target.embed_table().project_stage_rows_and_commit(
            &self.ctx,
            batch,
            &state.arena,
            head_norm,
            draft_count,
            h_dim,
            self.cfg.vocab_size,
            active_stage,
            vocab,
        )
    }

    /// Computes one Markov transition bias slice `markov_w2[row_start..row_start+row_count] @
    /// markov_w1[prev_token]` on GPU and adds it in-place to `dst_logits`.
    fn add_markov_bias_slice(
        &self,
        state: &mut DSparkState,
        prev_token: u32,
        row_start: usize,
        row_count: usize,
        dst_logits: &mut [f32],
    ) -> LmResult<()> {
        if row_count == 0 || (prev_token as usize) >= self.cfg.vocab_size {
            return Ok(());
        }
        let rank = self.cfg.markov_rank;
        let prev_slice = self
            .markov_w1
            .subslice((prev_token as usize) * rank * 2, rank * 2)?;
        let w2_slice = self
            .markov_w2
            .subslice(row_start * rank * 2, row_count * rank * 2)?;
        state.arena.reset();
        let out_bf16 = state.arena.alloc_elems::<bf16>(row_count)?;
        let out_f32 = state.arena.alloc_elems::<f32>(row_count)?;

        let batch = self.ctx.begin_unretained_batch()?;
        encode_linear_bf16(
            &self.ctx, &batch, prev_slice, w2_slice, None, out_bf16, 1, rank, row_count,
        )?;
        encode_bf16_to_f32(&self.ctx, &batch, out_bf16, out_f32, row_count)?;
        batch.commit_and_wait()?;

        let bias = out_f32.read_vec::<f32>(row_count)?;
        for (dst, &b) in dst_logits.iter_mut().zip(bias.iter()) {
            *dst += b;
        }
        Ok(())
    }

    /// Computes Markov bias for `Stage::Plan` (`[0..prefix_rows)` and `[tail_start..vocab_size)`)
    /// in ONE fused GPU batch (eliminates 7 redundant GPU syncs per Plan round).
    fn add_markov_bias_plan(
        &self,
        state: &mut DSparkState,
        prev_token: u32,
        prefix_rows: usize,
        tail_start: usize,
        tail_rows: usize,
        row_slice: &mut [f32],
    ) -> LmResult<()> {
        if (prev_token as usize) >= self.cfg.vocab_size {
            return Ok(());
        }
        let rank = self.cfg.markov_rank;
        let prev_slice = self
            .markov_w1
            .subslice((prev_token as usize) * rank * 2, rank * 2)?;
        state.arena.reset();
        let pref_out = if prefix_rows > 0 {
            Some((
                state.arena.alloc_elems::<bf16>(prefix_rows)?,
                state.arena.alloc_elems::<f32>(prefix_rows)?,
            ))
        } else {
            None
        };
        let tail_out = if tail_rows > 0 {
            Some((
                state.arena.alloc_elems::<bf16>(tail_rows)?,
                state.arena.alloc_elems::<f32>(tail_rows)?,
            ))
        } else {
            None
        };
        let batch = self.ctx.begin_unretained_batch()?;
        if let Some((bf, f32_buf)) = pref_out {
            let w2 = self.markov_w2.subslice(0, prefix_rows * rank * 2)?;
            encode_linear_bf16(
                &self.ctx,
                &batch,
                prev_slice,
                w2,
                None,
                bf,
                1,
                rank,
                prefix_rows,
            )?;
            encode_bf16_to_f32(&self.ctx, &batch, bf, f32_buf, prefix_rows)?;
        }
        if let Some((bf, f32_buf)) = tail_out {
            let w2 = self
                .markov_w2
                .subslice(tail_start * rank * 2, tail_rows * rank * 2)?;
            encode_linear_bf16(
                &self.ctx, &batch, prev_slice, w2, None, bf, 1, rank, tail_rows,
            )?;
            encode_bf16_to_f32(&self.ctx, &batch, bf, f32_buf, tail_rows)?;
        }
        batch.commit_and_wait()?;
        if let Some((_, f32_buf)) = pref_out {
            let bias = f32_buf.read_vec::<f32>(prefix_rows)?;
            if let Some(dst) = row_slice.get_mut(..prefix_rows) {
                for (d, &b) in dst.iter_mut().zip(bias.iter()) {
                    *d += b;
                }
            }
        }
        if let Some((_, f32_buf)) = tail_out {
            let bias = f32_buf.read_vec::<f32>(tail_rows)?;
            if let Some(dst) = row_slice.get_mut(tail_start..tail_start + tail_rows) {
                for (d, &b) in dst.iter_mut().zip(bias.iter()) {
                    *d += b;
                }
            }
        }
        Ok(())
    }

    /// Computes Markov bias for `Stage::Music` (`32,768` music rows + `eos` + `im_end`) in ONE
    /// GPU batch (~0.06 ms on M5 Pro) and adds it in-place.
    fn add_markov_bias_music(
        &self,
        state: &mut DSparkState,
        prev_token: u32,
        vocab: &VocabLayout,
        music_logits: &mut [f32],
        eos_logit: &mut f32,
        im_end_logit: &mut f32,
    ) -> LmResult<()> {
        if (prev_token as usize) >= self.cfg.vocab_size {
            return Ok(());
        }
        let rank = self.cfg.markov_rank;
        let music_count = music_logits.len();
        let prev_slice = self
            .markov_w1
            .subslice((prev_token as usize) * rank * 2, rank * 2)?;
        let w2_music = self.markov_w2.subslice(
            (vocab.first_music_id as usize) * rank * 2,
            music_count * rank * 2,
        )?;
        let w2_eos = self
            .markov_w2
            .subslice((vocab.eos_token_id as usize) * rank * 2, rank * 2)?;
        let w2_im_end = self
            .markov_w2
            .subslice((vocab.im_end_token_id as usize) * rank * 2, rank * 2)?;

        state.arena.reset();
        let music_bf16 = state.arena.alloc_elems::<bf16>(music_count)?;
        let music_f32 = state.arena.alloc_elems::<f32>(music_count)?;
        let eos_bf16 = state.arena.alloc_elems::<bf16>(1)?;
        let im_end_bf16 = state.arena.alloc_elems::<bf16>(1)?;

        let batch = self.ctx.begin_unretained_batch()?;
        encode_linear_bf16(
            &self.ctx,
            &batch,
            prev_slice,
            w2_music,
            None,
            music_bf16,
            1,
            rank,
            music_count,
        )?;
        encode_linear_bf16(
            &self.ctx, &batch, prev_slice, w2_eos, None, eos_bf16, 1, rank, 1,
        )?;
        encode_linear_bf16(
            &self.ctx,
            &batch,
            prev_slice,
            w2_im_end,
            None,
            im_end_bf16,
            1,
            rank,
            1,
        )?;
        encode_bf16_to_f32(&self.ctx, &batch, music_bf16, music_f32, music_count)?;
        batch.commit_and_wait()?;

        let bias = music_f32.read_vec::<f32>(music_count)?;
        for (dst, &b) in music_logits.iter_mut().zip(bias.iter()) {
            *dst += b;
        }
        if let Some(v) = eos_bf16.read_vec::<bf16>(1)?.first() {
            *eos_logit += v.to_f32();
        }
        if let Some(v) = im_end_bf16.read_vec::<bf16>(1)?.first() {
            *im_end_logit += v.to_f32();
        }
        Ok(())
    }

    /// Runs one complete draft step: 5-layer parallel block forward followed by sequential Markov
    /// chaining and stage-masked truncated sampling, returning `(draft_tokens, draft_dists)` ready
    /// for [`crate::lm::verify_speculative_block`].
    ///
    /// # Errors
    /// Returns [`LmError`] on GPU or numerical sampling error.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_and_sample_block(
        &self,
        state: &mut DSparkState,
        target: &LoopedQwen35Model,
        anchor: u32,
        draft_count: usize,
        active_stage: Stage,
        vocab: &VocabLayout,
        recent_ids: &[u32],
        params: &SamplingParams,
        rng: &mut DeterministicRng,
    ) -> LmResult<DraftBlockOutput> {
        let base =
            self.draft_block_base_logits(state, target, anchor, draft_count, active_stage, vocab)?;

        let mut draft_tokens = Vec::with_capacity(draft_count);
        let mut draft_dists = Vec::with_capacity(draft_count);
        // Window history seen by draft slot `i` is `recent_ids` ++ `draft_tokens[0..i]`.
        let mut rolling_history: Vec<u32> = if params.window > 0 && params.penalty > 1.0 {
            let start = recent_ids.len().saturating_sub(params.window);
            let mut h = Vec::with_capacity(params.window + draft_count);
            if let Some(tail) = recent_ids.get(start..) {
                h.extend_from_slice(tail);
            }
            h
        } else {
            Vec::new()
        };

        let mut prev = anchor;
        match base {
            StageBlockLogits::Music {
                rows,
                music_count,
                mut music,
                mut eos,
                mut im_end,
            } => {
                for i in 0..rows {
                    let row_slice = music
                        .get_mut(i * music_count..(i + 1) * music_count)
                        .ok_or_else(|| {
                            LmError::Config("draft music row out of bounds".to_owned())
                        })?;
                    let mut eos_v = eos.get(i).copied().unwrap_or(f32::NEG_INFINITY);
                    let mut im_v = im_end.get(i).copied().unwrap_or(f32::NEG_INFINITY);
                    self.add_markov_bias_music(
                        state, prev, vocab, row_slice, &mut eos_v, &mut im_v,
                    )?;
                    if let Some(slot) = eos.get_mut(i) {
                        *slot = eos_v;
                    }
                    if let Some(slot) = im_end.get_mut(i) {
                        *slot = im_v;
                    }
                    let q_dist = truncated_music_distribution(
                        row_slice,
                        eos_v,
                        im_v,
                        vocab,
                        &rolling_history,
                        params,
                    )?;
                    let tok = sample_from_distribution(&q_dist, rng)?;
                    draft_tokens.push(tok);
                    draft_dists.push(q_dist);
                    if params.window > 0 && params.penalty > 1.0 {
                        rolling_history.push(tok);
                    }
                    prev = tok;
                }
            }
            StageBlockLogits::Full {
                rows,
                vocab_size,
                mut logits,
            } => {
                for i in 0..rows {
                    let row_slice = logits
                        .get_mut(i * vocab_size..(i + 1) * vocab_size)
                        .ok_or_else(|| {
                            LmError::Config("draft full row out of bounds".to_owned())
                        })?;
                    match active_stage {
                        Stage::Plan => {
                            let prefix_rows = (vocab.first_music_id as usize).min(vocab_size);
                            let tail_start = (vocab.last_music_id as usize)
                                .saturating_add(1)
                                .min(vocab_size);
                            let tail_rows = vocab_size.saturating_sub(tail_start);
                            self.add_markov_bias_plan(
                                state,
                                prev,
                                prefix_rows,
                                tail_start,
                                tail_rows,
                                row_slice,
                            )?;
                        }
                        Stage::Abc => {
                            let text_rows = (vocab.text_limit as usize).min(vocab_size);
                            if text_rows > 0
                                && let Some(text) = row_slice.get_mut(..text_rows)
                            {
                                self.add_markov_bias_slice(state, prev, 0, text_rows, text)?;
                            }
                        }
                        Stage::Music => {}
                    }
                    apply_stage_vocab_mask(row_slice, active_stage, vocab);
                    if params.window > 0 && params.penalty > 1.0 {
                        apply_window_repetition_penalty(
                            row_slice,
                            &rolling_history,
                            params.penalty,
                            params.window,
                        );
                    }
                    let q_dist = truncated_distribution(row_slice, params)?;
                    let tok = sample_from_distribution(&q_dist, rng)?;
                    draft_tokens.push(tok);
                    draft_dists.push(q_dist);
                    if params.window > 0 && params.penalty > 1.0 {
                        rolling_history.push(tok);
                    }
                    prev = tok;
                }
            }
        }
        Ok((draft_tokens, draft_dists))
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
mod tests {
    use super::*;
    use crate::{
        core::LoopDepth,
        lm::{
            FullAttnLayerWeights, GdnLayerWeights, LmState, LoopBoundaryWeights,
            LoopedQwen35Config, PhysicalLayerWeights, SpecVerifyCapture, verify_speculative_block,
        },
        metal_runtime::quantize_bf16_to_int8_g32,
    };

    fn make_bf16(ctx: &MetalContext, len: usize, scale: f32, bias: f32) -> MetalBuffer {
        let vals: Vec<bf16> = (0..len)
            .map(|i| bf16::from_f32(bias + (((i * 11) % 23) as f32 - 11.0) * scale))
            .collect();
        ctx.buffer_from_slice(&vals)
            .unwrap_or_else(|_| unreachable!())
    }

    fn make_q8(ctx: &MetalContext, out_f: usize, in_f: usize) -> LinearWeight {
        let vals: Vec<bf16> = (0..out_f * in_f)
            .map(|i| bf16::from_f32((((i * 7) % 19) as f32 - 9.0) * 0.02))
            .collect();
        quantize_bf16_to_int8_g32(ctx, &vals, out_f, in_f, None).unwrap_or_else(|_| unreachable!())
    }

    #[test]
    fn test_should_run_synthetic_dspark_update_context_draft_and_verify_round() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let ctx = Arc::new(ctx);
        let lm_cfg = LoopedQwen35Config {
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
        let conv_dim = lm_cfg.gdn_conv_dim();
        let val_dim = lm_cfg.gdn_num_v_heads * lm_cfg.gdn_head_v_dim;
        let q_tot = lm_cfg.num_q_heads * lm_cfg.head_dim;
        let kv_tot = lm_cfg.num_kv_heads * lm_cfg.head_dim;

        let mut lm_layers = Vec::with_capacity(lm_cfg.num_physical_layers);
        for i in 0..lm_cfg.num_physical_layers {
            if lm_cfg.is_full_attention(i) {
                lm_layers.push(PhysicalLayerWeights::FullAttn(FullAttnLayerWeights {
                    input_layernorm: make_bf16(&ctx, lm_cfg.hidden_size, 0.01, 0.0),
                    q_proj: make_q8(&ctx, 2 * q_tot, lm_cfg.hidden_size),
                    k_proj: make_q8(&ctx, kv_tot, lm_cfg.hidden_size),
                    v_proj: make_q8(&ctx, kv_tot, lm_cfg.hidden_size),
                    q_norm: make_bf16(&ctx, lm_cfg.head_dim, 0.01, 0.0),
                    k_norm: make_bf16(&ctx, lm_cfg.head_dim, 0.01, 0.0),
                    o_proj: make_q8(&ctx, lm_cfg.hidden_size, q_tot),
                    post_layernorm: make_bf16(&ctx, lm_cfg.hidden_size, 0.01, 0.0),
                    mlp_gate_up: make_q8(&ctx, 2 * lm_cfg.intermediate_size, lm_cfg.hidden_size),
                    mlp_down: make_q8(&ctx, lm_cfg.hidden_size, lm_cfg.intermediate_size),
                }));
            } else {
                lm_layers.push(PhysicalLayerWeights::Gdn(GdnLayerWeights {
                    input_layernorm: make_bf16(&ctx, lm_cfg.hidden_size, 0.01, 0.0),
                    in_proj_qkv: make_q8(&ctx, conv_dim, lm_cfg.hidden_size),
                    in_proj_z: make_q8(&ctx, val_dim, lm_cfg.hidden_size),
                    in_proj_b: make_q8(&ctx, lm_cfg.gdn_num_v_heads, lm_cfg.hidden_size),
                    in_proj_a: make_q8(&ctx, lm_cfg.gdn_num_v_heads, lm_cfg.hidden_size),
                    conv1d_weight: make_bf16(&ctx, conv_dim * lm_cfg.gdn_conv_kernel, 0.03, 0.0),
                    a_log_f32: ctx
                        .buffer_from_slice(&vec![-1.0f32; lm_cfg.gdn_num_v_heads])
                        .unwrap_or_else(|_| unreachable!()),
                    dt_bias_f32: ctx
                        .buffer_from_slice(&vec![0.2f32; lm_cfg.gdn_num_v_heads])
                        .unwrap_or_else(|_| unreachable!()),
                    norm_weight: make_bf16(&ctx, lm_cfg.gdn_head_v_dim, 0.0, 1.0),
                    out_proj: make_q8(&ctx, lm_cfg.hidden_size, val_dim),
                    post_layernorm: make_bf16(&ctx, lm_cfg.hidden_size, 0.01, 0.0),
                    mlp_gate_up: make_q8(&ctx, 2 * lm_cfg.intermediate_size, lm_cfg.hidden_size),
                    mlp_down: make_q8(&ctx, lm_cfg.hidden_size, lm_cfg.intermediate_size),
                }));
            }
        }
        let loop_boundary = LoopBoundaryWeights {
            projection: make_q8(&ctx, lm_cfg.hidden_size, lm_cfg.hidden_size),
            scale_f32: ctx
                .buffer_from_slice(&vec![0.5f32; lm_cfg.hidden_size])
                .unwrap_or_else(|_| unreachable!()),
            decay_f32: ctx
                .buffer_from_slice(&vec![0.7f32; lm_cfg.hidden_size])
                .unwrap_or_else(|_| unreachable!()),
            initial_state: make_bf16(&ctx, lm_cfg.max_seq_len * lm_cfg.hidden_size, 0.01, 0.0),
            ortho_eps: Some(1e-6),
        };
        let target = LoopedQwen35Model::from_parts(
            Arc::clone(&ctx),
            lm_cfg,
            make_bf16(&ctx, lm_cfg.vocab_size * lm_cfg.hidden_size, 0.03, 0.0),
            lm_layers,
            loop_boundary,
            make_bf16(&ctx, lm_cfg.hidden_size, 0.01, 0.0),
        )
        .unwrap_or_else(|_| unreachable!());

        let d_cfg = DSparkConfig {
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 128,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            block_size: 6,
            markov_rank: 32,
            mask_token_id: 125,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            max_seq_len: 64,
            target_taps: [1, 4, 8, 12, 15],
        };
        let mut d_layers = Vec::new();
        for _ in 0..d_cfg.num_layers {
            d_layers.push(DSparkLayerWeights {
                input_layernorm: make_bf16(&ctx, d_cfg.hidden_size, 0.02, 1.0),
                q_proj: make_q8(&ctx, d_cfg.num_q_heads * d_cfg.head_dim, d_cfg.hidden_size),
                k_proj: make_q8(&ctx, d_cfg.num_kv_heads * d_cfg.head_dim, d_cfg.hidden_size),
                v_proj: make_q8(&ctx, d_cfg.num_kv_heads * d_cfg.head_dim, d_cfg.hidden_size),
                q_norm: make_bf16(&ctx, d_cfg.head_dim, 0.02, 1.0),
                k_norm: make_bf16(&ctx, d_cfg.head_dim, 0.02, 1.0),
                o_proj: make_q8(&ctx, d_cfg.hidden_size, d_cfg.num_q_heads * d_cfg.head_dim),
                post_layernorm: make_bf16(&ctx, d_cfg.hidden_size, 0.02, 1.0),
                mlp_gate_up: make_q8(&ctx, 2 * d_cfg.intermediate_size, d_cfg.hidden_size),
                mlp_down: make_q8(&ctx, d_cfg.hidden_size, d_cfg.intermediate_size),
            });
        }
        let drafter = DSparkDrafter::from_parts(
            Arc::clone(&ctx),
            d_cfg,
            make_q8(&ctx, d_cfg.hidden_size, 5 * d_cfg.hidden_size),
            make_bf16(&ctx, d_cfg.hidden_size, 0.02, 1.0),
            d_layers,
            make_bf16(&ctx, d_cfg.hidden_size, 0.02, 1.0),
            make_bf16(&ctx, d_cfg.vocab_size * d_cfg.markov_rank, 0.02, 0.0),
            make_bf16(&ctx, d_cfg.vocab_size * d_cfg.markov_rank, 0.02, 0.0),
        )
        .unwrap_or_else(|_| unreachable!());

        let mut lm_state = LmState::new(&ctx, &lm_cfg).unwrap_or_else(|_| unreachable!());
        let mut d_state = DSparkState::new(&ctx, &d_cfg).unwrap_or_else(|_| unreachable!());
        let mut capture = SpecVerifyCapture::new(&ctx, &lm_cfg, d_cfg.block_size + 1, 5)
            .unwrap_or_else(|_| unreachable!());

        // Exercise full round on Stage::Music
        let _ = target
            .prefill_with_taps(
                &mut lm_state,
                &[1, 2, 3, 4],
                Stage::Music,
                &vocab,
                &d_cfg.target_taps,
                |taps, rows| drafter.update_context(&mut d_state, taps, rows),
            )
            .unwrap_or_else(|_| unreachable!());
        assert_eq!(d_state.context_len(), 4);

        let params = SamplingParams::music_default();
        let mut rng = DeterministicRng::new(99);
        let anchor = 90u32;
        let (draft_tokens, draft_dists) = drafter
            .draft_and_sample_block(
                &mut d_state,
                &target,
                anchor,
                4,
                Stage::Music,
                &vocab,
                &[anchor],
                &params,
                &mut rng,
            )
            .unwrap_or_else(|_| unreachable!());
        assert_eq!(draft_tokens.len(), 4);

        let mut verify_ids = vec![anchor];
        verify_ids.extend_from_slice(&draft_tokens);
        let blk = target
            .verify_block_with_taps(
                &mut lm_state,
                &mut capture,
                &verify_ids,
                Stage::Music,
                &vocab,
                &d_cfg.target_taps,
            )
            .unwrap_or_else(|_| unreachable!());
        let target_dists = match blk {
            StageBlockLogits::Music {
                rows,
                music_count,
                mut music,
                eos,
                im_end,
            } => {
                let mut dists = Vec::with_capacity(rows);
                let mut hist = vec![anchor];
                for i in 0..rows {
                    let row = &mut music[i * music_count..(i + 1) * music_count];
                    dists.push(
                        truncated_music_distribution(
                            row, eos[i], im_end[i], &vocab, &hist, &params,
                        )
                        .unwrap_or_else(|_| unreachable!()),
                    );
                    if i < draft_tokens.len() {
                        hist.push(draft_tokens[i]);
                    }
                }
                dists
            }
            StageBlockLogits::Full { .. } => unreachable!(),
        };
        let outcome =
            verify_speculative_block(&draft_tokens, &draft_dists, &target_dists, &mut rng)
                .unwrap_or_else(|_| unreachable!());
        let keep = outcome.accepted_count + 1;
        target
            .commit_verified_prefix(&mut lm_state, &capture, keep)
            .unwrap_or_else(|_| unreachable!());
        let taps_slice = capture.taps_slice(keep).unwrap_or_else(|_| unreachable!());
        drafter
            .update_context(&mut d_state, taps_slice, keep)
            .unwrap_or_else(|_| unreachable!());
        assert_eq!(lm_state.position(), 4 + keep);
        assert_eq!(d_state.context_len(), 4 + keep);
    }
}
