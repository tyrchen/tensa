//! Backend-generic unmasked **Bidirectional Qwen3** encoder engine (`BidirQwen3<B>`).
//!
//! Runs full bidirectional self-attention by binding `SharedInferOps::paged_gqa_attn` with
//! `max_seq_stride = 0` and `seq_lens[m] = seq_len` so all tokens attend globally across
//! `[0..seq_len)` inside one GPU command batch with zero extra attention kernels.

use std::{path::Path, sync::Arc};

use half::f16;
use tensa_core::{
    ArenaSlot, Backend, BackendError, CommandList, DeviceBuffer, Placement, ScratchArena,
};
use tensa_ops::{
    InferEmbedParams, InferNormParams, InferPagedAttnParams, InferQkRopeParams, InferSwiGluParams,
    SharedInferOps,
};

use crate::{
    dispatch::{compute_scratch_bytes, encode_quant_matmul, read_host_vec},
    error::Result,
    weights::{LoadedQwen3Weights, Qwen3Config, load_qwen3_weights},
};

/// Backend-generic unmasked **Bidirectional Qwen3** encoder backbone (e.g. token taggers,
/// listwise rerankers, bidirectional encoders) with lazy working-set allocation and
/// [`Self::trim_memory`].
#[derive(Debug)]
pub struct BidirQwen3<B: Backend> {
    ctx: Arc<B>,
    ops: SharedInferOps<B>,
    weights: LoadedQwen3Weights<B>,
    max_seq_len: usize,
    kv_layer_bytes: usize,
    scratch_bytes: usize,
    arena: Option<ScratchArena<B>>,
    kv_pool: Option<B::Buffer>,
    token_ids_buf: B::Buffer,
    rope_offsets_buf: B::Buffer,
    write_slots_buf: B::Buffer,
    slot_tables_buf: B::Buffer,
    seq_lens_buf: B::Buffer,
    hidden_out_buf: B::Buffer,
}

impl<B: Backend> BidirQwen3<B> {
    /// Loads a quantized bidirectional Qwen3 model from `model_dir` (and optional explicit
    /// `.safetensors` file) onto an existing backend `ctx` and pre-compiled `ops`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if weight loading or GPU staging allocation fails.
    pub fn load_with_backend(
        ctx: Arc<B>,
        ops: SharedInferOps<B>,
        model_dir: &Path,
        explicit_st_file: Option<&Path>,
        max_seq_len: usize,
    ) -> Result<Self> {
        let weights = load_qwen3_weights(ctx.as_ref(), model_dir, explicit_st_file)?;
        let cfg = &weights.config;
        let head_dim = cfg.effective_head_dim();
        let max_seq = max_seq_len.max(16);

        let kv_layer_bytes = max_seq * cfg.num_key_value_heads * head_dim * 2;
        let scratch_bytes = compute_scratch_bytes(cfg, max_seq, 0, 0);

        let token_ids_buf = ctx.alloc_buffer(max_seq * 4, Placement::Host)?;
        let mut rope_offsets_buf = ctx.alloc_buffer(max_seq * 4, Placement::Host)?;
        let mut write_slots_buf = ctx.alloc_buffer(max_seq * 4, Placement::Host)?;
        let mut slot_tables_buf = ctx.alloc_buffer(max_seq * 4, Placement::Host)?;
        let seq_lens_buf = ctx.alloc_buffer(max_seq * 4, Placement::Host)?;
        let hidden_out_buf = ctx.alloc_buffer(max_seq * cfg.hidden_size * 2, Placement::Host)?;

        let identity: Vec<u32> = (0..max_seq)
            .map(|i| u32::try_from(i).unwrap_or(0))
            .collect();
        rope_offsets_buf.write_slice(&identity)?;
        write_slots_buf.write_slice(&identity)?;
        slot_tables_buf.write_slice(&identity)?;

        Ok(Self {
            ctx,
            ops,
            weights,
            max_seq_len: max_seq,
            kv_layer_bytes,
            scratch_bytes,
            arena: None,
            kv_pool: None,
            token_ids_buf,
            rope_offsets_buf,
            write_slots_buf,
            slot_tables_buf,
            seq_lens_buf,
            hidden_out_buf,
        })
    }

    /// Returns parsed model hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        &self.weights.config
    }

    /// Returns the active GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Returns total packed weight arena size in bytes.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.weights.weight_bytes
    }

    /// Returns maximum supported sequence length.
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Releases device-private KV pool and scratchpad arena back to the OS/GPU while idle.
    pub fn trim_memory(&mut self) {
        self.ctx.with_autoreleasepool(|| {
            self.arena = None;
            self.kv_pool = None;
        });
    }

    fn ensure_working_memory(&mut self) -> Result<()> {
        if self.arena.is_none() {
            self.arena = Some(ScratchArena::new(
                self.ctx.as_ref(),
                self.scratch_bytes,
                Placement::Device,
            )?);
        }
        if self.kv_pool.is_none() {
            let total = self.weights.config.num_hidden_layers * 2 * self.kv_layer_bytes;
            self.kv_pool = Some(self.ctx.alloc_buffer(total, Placement::Device)?);
        }
        Ok(())
    }

    /// Runs one unmasked bidirectional forward pass + final `RMSNorm` over `token_ids` and returns
    /// row-major FP16 hidden states `[seq_len, hidden_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if `token_ids.len() > max_seq_len` or GPU execution fails.
    pub fn forward_hidden_f16(&mut self, token_ids: &[u32]) -> Result<Vec<f16>> {
        let s = token_ids.len();
        if s == 0 {
            return Ok(Vec::new());
        }
        if s > self.max_seq_len {
            return Err(BackendError::InvalidArgs {
                kernel: "BidirQwen3::forward_hidden_f16",
                reason: format!("seq_len {s} exceeds max_seq_len {}", self.max_seq_len),
            }
            .into());
        }

        self.ensure_working_memory()?;

        self.token_ids_buf.write_slice(token_ids)?;
        let s_u32 = u32::try_from(s).unwrap_or(1);
        let seq_lens = vec![s_u32; s];
        self.seq_lens_buf.write_slice(&seq_lens)?;

        let cfg = &self.weights.config;
        let h_u32 = u32::try_from(cfg.hidden_size).unwrap_or(1024);
        let vocab_u32 = u32::try_from(cfg.vocab_size).unwrap_or(51648);

        let slots = self.alloc_bidir_scratch_slots(s)?;
        let arena = self.arena.as_ref().ok_or_else(|| {
            BackendError::Execution("bidir scratch arena not initialized".to_owned())
        })?;
        let views = BidirScratchViews {
            hidden: arena.view(slots.hidden)?,
            normed: arena.view(slots.normed)?,
            qkv: arena.view(slots.qkv)?,
            q_rot: arena.view(slots.q_rot)?,
            attn: arena.view(slots.attn)?,
            mlp: arena.view(slots.mlp)?,
            gate_up_raw: slots.gate_up_raw.map(|sl| arena.view(sl)).transpose()?,
        };
        let cfg = &self.weights.config;
        let wa = &self.weights.weight_arena;

        let mut batch = self.ctx.begin_batch()?;

        self.ops.embed_lookup_quant(
            &mut batch,
            self.token_ids_buf.view(),
            self.weights.embed_tokens.w_q.view::<B>(wa)?,
            self.weights.embed_tokens.scales.view::<B>(wa)?,
            self.weights.embed_tokens.biases.view::<B>(wa)?,
            views.hidden,
            self.weights.embed_tokens.bits,
            InferEmbedParams {
                m: s_u32,
                hidden: h_u32,
                g: self.weights.embed_tokens.group_size,
                vocab_size: vocab_u32,
            },
        )?;

        let norm_p = InferNormParams {
            m: s_u32,
            d: h_u32,
            eps: cfg.rms_norm_eps,
        };
        for l_idx in 0..self.weights.layers.len() {
            self.encode_bidir_layer(&mut batch, l_idx, s, norm_p, &views)?;
        }

        self.ops.rms_norm(
            &mut batch,
            views.hidden,
            self.weights.final_norm.view::<B>(wa)?,
            self.hidden_out_buf.view(),
            norm_p,
        )?;

        batch.commit_and_wait()?;
        read_host_vec::<B, f16>(&self.hidden_out_buf, s * cfg.hidden_size)
    }

    /// Runs one unmasked bidirectional forward pass + final `RMSNorm` over `token_ids` and returns
    /// row-major FP32 hidden states `[seq_len, hidden_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Qwen3Error`] if `token_ids.len() > max_seq_len` or GPU execution fails.
    pub fn forward_hidden_f32(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let out_f16 = self.forward_hidden_f16(token_ids)?;
        Ok(out_f16.into_iter().map(f16::to_f32).collect())
    }

    fn alloc_bidir_scratch_slots(&mut self, s: usize) -> Result<BidirScratchSlots> {
        let cfg = &self.weights.config;
        let head_dim = cfg.effective_head_dim();
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;
        let arena = self.arena.as_mut().ok_or_else(|| {
            BackendError::Execution("bidir scratch arena not initialized".to_owned())
        })?;
        arena.reset();
        let need_gate_up_raw = s >= 8
            || self
                .weights
                .layers
                .iter()
                .any(|l| !matches!(l.gate_up_proj.bits, 3 | 4));
        Ok(BidirScratchSlots {
            hidden: arena.reserve(s * cfg.hidden_size * 2)?,
            normed: arena.reserve(s * cfg.hidden_size * 2)?,
            qkv: arena.reserve(s * qkv_stride * 2)?,
            q_rot: arena.reserve(s * q_dim * 2)?,
            attn: arena.reserve(s * q_dim * 2)?,
            mlp: arena.reserve(s * cfg.intermediate_size * 2)?,
            gate_up_raw: if need_gate_up_raw {
                Some(arena.reserve(s * cfg.intermediate_size * 4)?)
            } else {
                None
            },
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn encode_bidir_layer(
        &self,
        batch: &mut B::Batch,
        l_idx: usize,
        s: usize,
        norm_p: InferNormParams,
        v: &BidirScratchViews<'_, B>,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let layer = &self.weights.layers[l_idx];
        let wa = &self.weights.weight_arena;
        let kv_pool = self
            .kv_pool
            .as_ref()
            .ok_or_else(|| BackendError::Execution("bidir kv pool not initialized".to_owned()))?;
        let head_dim = cfg.effective_head_dim();
        let s_u32 = u32::try_from(s).unwrap_or(1);
        let n_heads_u32 = u32::try_from(cfg.num_attention_heads).unwrap_or(16);
        let n_kv_u32 = u32::try_from(cfg.num_key_value_heads).unwrap_or(8);
        let head_dim_u32 = u32::try_from(head_dim).unwrap_or(128);
        let attn_p = InferPagedAttnParams {
            m: s_u32,
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            max_seq_stride: 0,
            scale: 1.0_f32 / (head_dim as f32).sqrt(),
        };
        let qk_p = InferQkRopeParams {
            m: s_u32,
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            has_qk_norm: u32::from(layer.has_qk_norm),
        };

        let k_view = kv_pool.slice(l_idx * 2 * self.kv_layer_bytes, self.kv_layer_bytes)?;
        let v_view = kv_pool.slice((l_idx * 2 + 1) * self.kv_layer_bytes, self.kv_layer_bytes)?;

        self.ops.rms_norm(
            batch,
            v.hidden,
            layer.input_norm.view::<B>(wa)?,
            v.normed,
            norm_p,
        )?;
        encode_quant_matmul(
            &self.ops,
            batch,
            v.normed,
            wa,
            &layer.qkv_proj,
            v.qkv,
            s,
            false,
            false,
        )?;
        self.ops.qk_norm_rope_scatter_kv(
            batch,
            v.qkv,
            layer.q_norm.view::<B>(wa)?,
            layer.k_norm.view::<B>(wa)?,
            self.rope_offsets_buf.view(),
            self.write_slots_buf.view(),
            v.q_rot,
            k_view,
            v_view,
            qk_p,
        )?;
        self.ops.paged_gqa_attn(
            batch,
            v.q_rot,
            k_view,
            v_view,
            self.slot_tables_buf.view(),
            self.seq_lens_buf.view(),
            v.attn,
            attn_p,
        )?;
        encode_quant_matmul(
            &self.ops,
            batch,
            v.attn,
            wa,
            &layer.o_proj,
            v.hidden,
            s,
            true,
            false,
        )?;

        self.encode_bidir_mlp(batch, l_idx, s, norm_p, v)
    }

    fn encode_bidir_mlp(
        &self,
        batch: &mut B::Batch,
        l_idx: usize,
        s: usize,
        norm_p: InferNormParams,
        v: &BidirScratchViews<'_, B>,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let layer = &self.weights.layers[l_idx];
        let wa = &self.weights.weight_arena;
        let s_u32 = u32::try_from(s).unwrap_or(1);
        let inter_u32 = u32::try_from(cfg.intermediate_size).unwrap_or(3072);

        self.ops.rms_norm(
            batch,
            v.hidden,
            layer.post_attn_norm.view::<B>(wa)?,
            v.normed,
            norm_p,
        )?;

        let must_unfuse = !matches!(layer.gate_up_proj.bits, 3 | 4);
        let use_tiled_gu =
            s >= 8 && layer.gate_up_proj.bits == 4 && layer.gate_up_proj.in_dim.is_multiple_of(64);
        if (must_unfuse || use_tiled_gu)
            && let Some(raw_gu) = v.gate_up_raw
        {
            encode_quant_matmul(
                &self.ops,
                batch,
                v.normed,
                wa,
                &layer.gate_up_proj,
                raw_gu,
                s,
                false,
                false,
            )?;
            self.ops.swiglu_interleaved(
                batch,
                raw_gu,
                v.mlp,
                InferSwiGluParams {
                    m: s_u32,
                    inter: inter_u32,
                },
            )?;
        } else {
            encode_quant_matmul(
                &self.ops,
                batch,
                v.normed,
                wa,
                &layer.gate_up_proj,
                v.mlp,
                s,
                false,
                true,
            )?;
        }

        encode_quant_matmul(
            &self.ops,
            batch,
            v.mlp,
            wa,
            &layer.down_proj,
            v.hidden,
            s,
            true,
            false,
        )
    }
}

struct BidirScratchSlots {
    hidden: ArenaSlot,
    normed: ArenaSlot,
    qkv: ArenaSlot,
    q_rot: ArenaSlot,
    attn: ArenaSlot,
    mlp: ArenaSlot,
    gate_up_raw: Option<ArenaSlot>,
}

struct BidirScratchViews<'a, B: Backend> {
    hidden: B::View<'a>,
    normed: B::View<'a>,
    qkv: B::View<'a>,
    q_rot: B::View<'a>,
    attn: B::View<'a>,
    mlp: B::View<'a>,
    gate_up_raw: Option<B::View<'a>>,
}
