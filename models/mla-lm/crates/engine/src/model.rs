//! Absorbed MLA + DeepSeekMoE forward execution and [`HybridModelRunner`] integration
//! (`clade:RFC-176`, `clade:DES-604`).
//!
//! Executes the full absorbed MLA attention sequence (`split_2d_bf16`, `rope_bf16`,
//! `kv_append_bf16`, `batched_head_proj_bf16`, `attn_absorbed_bf16` / Split-KV FlashDecoding)
//! and delegates FFN / DeepSeekMoE execution to [`crate::moe`] with zero model-private shaders.
#![forbid(unsafe_code)]

use std::{fmt, path::Path, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_model_kit::{HybridDecoderEngine, HybridModelRunner, SamplerConfig, UnifiedStateCache};
use tensa_ops::MlaRopeLayout;

use crate::{
    config::MlaLmConfig,
    error::{MlaLmError, Result},
    moe::{encode_dense_swiglu, encode_moe_layer, read_device_f32s},
    ops::{MlaLmBackend, MlaLmOps},
    weights::{MlaAttentionWeights, MlaLmWeights, MlaMlpWeights, MlaQueryWeights},
};

/// Maximum Split-KV partitions for long-context single-token MLA decode.
const MLA_MAX_SPLITS: usize = 32;

/// Minimum sequence length at which Split-KV FlashDecoding engages during `t == 1` decode.
const MLA_SPLITKV_MIN_LEN: usize = 64;

/// Minimum device scratch buffer allocation in bytes.
const MIN_SCRATCH_BYTES: usize = 64;

pub(crate) struct MlaScratch<B: Backend> {
    pub(crate) cap_tokens: usize,
    pub(crate) token_ids: B::Buffer,
    pub(crate) hidden: B::Buffer,
    pub(crate) norm: B::Buffer,
    pub(crate) attn_out: B::Buffer,
    pub(crate) ffn_out: B::Buffer,
    pub(crate) shared_out: B::Buffer,
    pub(crate) mla_q_a: B::Buffer,
    pub(crate) mla_q_b: B::Buffer,
    pub(crate) mla_q_nope: B::Buffer,
    pub(crate) mla_q_rope_in: B::Buffer,
    pub(crate) mla_q_rope_out: B::Buffer,
    pub(crate) mla_q_abs: B::Buffer,
    pub(crate) mla_kv_a: B::Buffer,
    pub(crate) mla_c_kv: B::Buffer,
    pub(crate) mla_k_rope_in: B::Buffer,
    pub(crate) mla_k_rope_out: B::Buffer,
    pub(crate) mla_latent_out: B::Buffer,
    pub(crate) mla_v_out: B::Buffer,
    pub(crate) mla_split_o_f32: B::Buffer,
    pub(crate) mla_split_lse_f32: B::Buffer,
    pub(crate) mlp_gate: B::Buffer,
    pub(crate) mlp_up: B::Buffer,
    pub(crate) mlp_act: B::Buffer,
    pub(crate) moe_router_logits: B::Buffer,
    pub(crate) moe_topk_idx: B::Buffer,
    pub(crate) moe_topk_w: B::Buffer,
    pub(crate) moe_act: B::Buffer,
    pub(crate) logits_bf16: B::Buffer,
    pub(crate) logits_f32: B::Buffer,
}

fn checked_mul_bytes(dims: &[usize], elem_bytes: usize) -> Result<usize> {
    let mut acc = elem_bytes;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| MlaLmError::InvalidInput("scratch buffer byte size overflow".into()))?;
    }
    Ok(acc.max(MIN_SCRATCH_BYTES))
}

impl<B: Backend> MlaScratch<B> {
    fn new(dev: &B, cfg: &MlaLmConfig, cap_tokens: usize) -> Result<Self> {
        let t = cap_tokens.max(1);
        let d = cfg.hidden_size;
        let h = cfg.num_attention_heads;
        let dn = cfg.qk_nope_head_dim;
        let dr = cfg.qk_rope_head_dim;
        let dv = cfg.v_head_dim;
        let dk = cfg.kv_lora_rank;
        let qr = cfg.q_lora_rank.unwrap_or(1);
        let max_inter = cfg
            .intermediate_size
            .max(cfg.moe_intermediate_size)
            .max(cfg.effective_shared_intermediate_size())
            .max(1);
        let num_exp = cfg.n_routed_experts.max(1);
        let top_k = cfg.num_experts_per_tok.max(1);
        let moe_inter = cfg.moe_intermediate_size.max(1);

        let alloc = |dims: &[usize], elem_bytes: usize| -> Result<B::Buffer> {
            let bytes = checked_mul_bytes(dims, elem_bytes)?;
            Ok(dev.alloc_zeroed_buffer(bytes, Placement::Device)?)
        };

        Ok(Self {
            cap_tokens: t,
            token_ids: alloc(&[t], 4)?,
            hidden: alloc(&[t, d], 2)?,
            norm: alloc(&[t, d], 2)?,
            attn_out: alloc(&[t, d], 2)?,
            ffn_out: alloc(&[t, d], 2)?,
            shared_out: alloc(&[t, d], 2)?,
            mla_q_a: alloc(&[t, qr], 2)?,
            mla_q_b: alloc(&[t, h * (dn + dr)], 2)?,
            mla_q_nope: alloc(&[t, h, dn], 2)?,
            mla_q_rope_in: alloc(&[t, h, dr], 2)?,
            mla_q_rope_out: alloc(&[t, h, dr], 2)?,
            mla_q_abs: alloc(&[t, h, dk], 2)?,
            mla_kv_a: alloc(&[t, dk + dr], 2)?,
            mla_c_kv: alloc(&[t, dk], 2)?,
            mla_k_rope_in: alloc(&[t, dr], 2)?,
            mla_k_rope_out: alloc(&[t, dr], 2)?,
            mla_latent_out: alloc(&[t, h, dk], 2)?,
            mla_v_out: alloc(&[t, h, dv], 2)?,
            mla_split_o_f32: alloc(&[h, MLA_MAX_SPLITS, dk], 4)?,
            mla_split_lse_f32: alloc(&[h, MLA_MAX_SPLITS], 4)?,
            mlp_gate: alloc(&[t, max_inter], 2)?,
            mlp_up: alloc(&[t, max_inter], 2)?,
            mlp_act: alloc(&[t, max_inter], 2)?,
            moe_router_logits: alloc(&[t, num_exp], 2)?,
            moe_topk_idx: alloc(&[t, top_k], 4)?,
            moe_topk_w: alloc(&[t, top_k], 4)?,
            moe_act: alloc(&[t, top_k, moe_inter], 2)?,
            logits_bf16: alloc(&[cfg.vocab_size], 2)?,
            logits_f32: alloc(&[cfg.vocab_size], 4)?,
        })
    }
}

/// Backend-generic absorbed MLA + DeepSeekMoE language model implementing
/// [`tensa_model_kit::HybridModelRunner`].
pub struct MlaLmModel<B: Backend> {
    dev: Arc<B>,
    ops: MlaLmOps<B>,
    weights: MlaLmWeights<B>,
    scratch: MlaScratch<B>,
}

impl<B: Backend> fmt::Debug for MlaLmModel<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlaLmModel")
            .field("device", &self.dev.device_name())
            .field("config", &self.weights.config)
            .field("scratch_cap_tokens", &self.scratch.cap_tokens)
            .finish_non_exhaustive()
    }
}

impl<B: MlaLmBackend> MlaLmModel<B> {
    /// Auto-detects checkpoint format at `path` (SafeTensors BF16, 2D `BlockFp8`, or GGUF
    /// `deepseek2`), loads all shared `tensa-ops` pipelines and weights, and initializes scratch
    /// memory for up to `initial_scratch_tokens` tokens per forward call.
    ///
    /// # Errors
    ///
    /// Returns [`MlaLmError`] on config, weight, shader, or allocation failure.
    pub fn load_auto(dev: Arc<B>, path: &Path, initial_scratch_tokens: usize) -> Result<Self> {
        let ops = dev.load_mla_lm_ops()?;
        let weights = MlaLmWeights::load_auto(Arc::clone(&dev), path)?;
        Self::from_weights(dev, ops, weights, initial_scratch_tokens)
    }
}

impl<B: Backend> MlaLmModel<B> {
    /// Constructs a [`MlaLmModel<B>`] from already-loaded ops and weights.
    ///
    /// # Errors
    ///
    /// Returns [`MlaLmError`] if configuration validation or scratch buffer allocation fails.
    pub fn from_weights(
        dev: Arc<B>,
        ops: MlaLmOps<B>,
        weights: MlaLmWeights<B>,
        initial_scratch_tokens: usize,
    ) -> Result<Self> {
        weights.config.validate()?;
        let scratch = MlaScratch::new(dev.as_ref(), &weights.config, initial_scratch_tokens)?;
        Ok(Self {
            dev,
            ops,
            weights,
            scratch,
        })
    }

    /// Underlying compute device.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Validated model architecture configuration.
    #[must_use]
    pub const fn config(&self) -> &MlaLmConfig {
        &self.weights.config
    }

    /// Loaded device-resident model weights.
    #[must_use]
    pub const fn weights(&self) -> &MlaLmWeights<B> {
        &self.weights
    }

    /// Pre-compiled shared `tensa-ops` pipeline bundle.
    #[must_use]
    pub const fn ops(&self) -> &MlaLmOps<B> {
        &self.ops
    }

    /// Wraps this model into a turnkey [`HybridDecoderEngine<B, Self>`] with
    /// [`UnifiedStateCache<B>`] (`StateLayerLayout::LatentMlaKv` for every layer), deterministic
    /// sampling, $O(1)$ `rollback_to`, and prefix cache snapshot/restore.
    ///
    /// # Errors
    ///
    /// Propagates decoder configuration or state cache allocation errors.
    pub fn into_engine(
        self,
        max_seq_len: usize,
        sampler: SamplerConfig,
    ) -> Result<HybridDecoderEngine<B, Self>> {
        let dev = Arc::clone(&self.dev);
        let dec_cfg = self.weights.config.to_hybrid_decoder_config(max_seq_len);
        Ok(HybridDecoderEngine::new(dev, dec_cfg, sampler, self)?)
    }

    /// Evaluates `token_ids` at `cache.seq_len()..` using absorbed MLA attention and DeepSeekMoE,
    /// returning final-position FP32 vocabulary logits `[vocab_size]`.
    ///
    /// Does not call `cache.advance(...)` so callers and [`HybridDecoderEngine`] remain the single
    /// authority on logical sequence commits.
    ///
    /// # Errors
    ///
    /// Returns [`MlaLmError`] on empty input, out-of-range token IDs, cache mismatch/overflow, or
    /// backend execution failure.
    pub fn forward_logits(
        &mut self,
        token_ids: &[u32],
        cache: &mut UnifiedStateCache<B>,
    ) -> Result<Vec<f32>> {
        let t = token_ids.len();
        if t == 0 {
            return Err(MlaLmError::InvalidInput(
                "token_ids must not be empty".to_owned(),
            ));
        }
        let cfg = &self.weights.config;
        if cache.num_layers() != cfg.num_hidden_layers {
            return Err(MlaLmError::InvalidInput(format!(
                "state cache layer count {} != model num_hidden_layers {}",
                cache.num_layers(),
                cfg.num_hidden_layers
            )));
        }
        let start_pos = cache.seq_len();
        let kv_len = start_pos
            .checked_add(t)
            .ok_or_else(|| MlaLmError::InvalidInput("sequence length overflow".to_owned()))?;
        if kv_len > cache.max_seq_len() {
            return Err(MlaLmError::InvalidInput(format!(
                "requested kv_len {kv_len} exceeds state cache capacity {}",
                cache.max_seq_len()
            )));
        }
        for &tok in token_ids {
            if (tok as usize) >= cfg.vocab_size {
                return Err(MlaLmError::InvalidInput(format!(
                    "token_id {tok} out of bounds for vocab_size={}",
                    cfg.vocab_size
                )));
            }
        }

        if t > self.scratch.cap_tokens {
            self.scratch = MlaScratch::new(self.dev.as_ref(), cfg, t)?;
        }
        self.dev
            .write_device_slice(&mut self.scratch.token_ids, token_ids)?;

        let d = self.weights.config.hidden_size;
        let eps = self.weights.config.rms_norm_eps;
        let num_layers = self.weights.config.num_hidden_layers;
        let kv_lora_rank = self.weights.config.kv_lora_rank;
        let qk_rope_head_dim = self.weights.config.qk_rope_head_dim;
        let intermediate_size = self.weights.config.intermediate_size;
        let vocab_size = self.weights.config.vocab_size;

        let mut batch = self.dev.begin_batch()?;
        self.weights.embed_tokens.encode_lookup(
            &self.ops,
            &mut batch,
            self.scratch.token_ids.view(),
            self.scratch.hidden.view(),
            t,
        )?;
        batch.barrier()?;

        for layer_idx in 0..num_layers {
            self.ops.bf16.rmsnorm_bf16(
                &mut batch,
                self.scratch.hidden.view(),
                self.weights.layers[layer_idx].input_layernorm.view(),
                self.scratch.norm.view(),
                t,
                d,
                eps,
            )?;
            batch.barrier()?;

            let mla_cache = cache.mla_layer(layer_idx)?;
            if mla_cache.kv_lora_rank != kv_lora_rank || mla_cache.rope_dim != qk_rope_head_dim {
                return Err(MlaLmError::InvalidInput(format!(
                    "layer {layer_idx} cache geometry ({}, {}) != config ({kv_lora_rank}, \
                     {qk_rope_head_dim})",
                    mla_cache.kv_lora_rank, mla_cache.rope_dim,
                )));
            }
            self.encode_mla_attention(
                &mut batch,
                &self.weights.layers[layer_idx].attn,
                mla_cache.kv_cache.view(),
                mla_cache.capacity,
                t,
                start_pos,
            )?;

            self.ops.bf16.add_rmsnorm_bf16(
                &mut batch,
                self.scratch.hidden.view(),
                self.scratch.attn_out.view(),
                self.weights.layers[layer_idx]
                    .post_attention_layernorm
                    .view(),
                self.scratch.hidden.view(),
                self.scratch.norm.view(),
                1.0,
                t,
                d,
                eps,
            )?;
            batch.barrier()?;

            match &self.weights.layers[layer_idx].mlp {
                MlaMlpWeights::Dense(dense) => {
                    encode_dense_swiglu(
                        &self.ops,
                        &self.scratch,
                        &mut batch,
                        dense,
                        self.scratch.ffn_out.view(),
                        t,
                        intermediate_size,
                    )?;
                    self.ops.bf16.add_scaled_bf16(
                        &mut batch,
                        self.scratch.hidden.view(),
                        self.scratch.ffn_out.view(),
                        self.scratch.hidden.view(),
                        1.0,
                        t * d,
                    )?;
                    batch.barrier()?;
                }
                MlaMlpWeights::Moe {
                    router_weight,
                    e_score_correction_bias,
                    routed,
                    shared,
                } => {
                    batch = encode_moe_layer(
                        self.dev.as_ref(),
                        &self.ops,
                        &self.weights.config,
                        &mut self.scratch,
                        batch,
                        router_weight,
                        e_score_correction_bias.as_ref(),
                        routed,
                        shared.as_ref(),
                        t,
                    )?;
                }
            }
        }

        let last_off = (t - 1)
            .checked_mul(d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| MlaLmError::InvalidInput("last token byte offset overflow".into()))?;
        let last_len = d
            .checked_mul(2)
            .ok_or_else(|| MlaLmError::InvalidInput("hidden row byte size overflow".into()))?;
        let last_hidden = self.scratch.hidden.slice(last_off, last_len)?;
        self.ops.bf16.rmsnorm_bf16(
            &mut batch,
            last_hidden,
            self.weights.final_norm.view(),
            self.scratch.norm.view(),
            1,
            d,
            eps,
        )?;
        batch.barrier()?;

        match &self.weights.lm_head {
            Some(lm_head) => {
                lm_head.encode_matmul(
                    &self.ops,
                    &mut batch,
                    self.scratch.norm.view(),
                    self.scratch.logits_bf16.view(),
                    1,
                )?;
            }
            None => {
                self.weights.embed_tokens.encode_tied_lm_head(
                    &self.ops,
                    &mut batch,
                    self.scratch.norm.view(),
                    self.scratch.logits_bf16.view(),
                    1,
                )?;
            }
        }
        batch.barrier()?;
        self.ops.bf16.bf16_to_f32(
            &mut batch,
            self.scratch.logits_bf16.view(),
            self.scratch.logits_f32.view(),
            vocab_size,
        )?;
        batch.commit_and_wait()?;

        read_device_f32s(self.dev.as_ref(), &self.scratch.logits_f32, vocab_size)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mla_attention(
        &self,
        batch: &mut B::Batch,
        attn: &MlaAttentionWeights<B>,
        kv_cache: B::View<'_>,
        kv_capacity: usize,
        t: usize,
        start_pos: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let h = cfg.num_attention_heads;
        let dn = cfg.qk_nope_head_dim;
        let dr = cfg.qk_rope_head_dim;
        let dv = cfg.v_head_dim;
        let dk = cfg.kv_lora_rank;
        let eps = cfg.rms_norm_eps;

        match &attn.query {
            MlaQueryWeights::Direct(q_proj) => {
                q_proj.encode_matmul(
                    &self.ops,
                    batch,
                    self.scratch.norm.view(),
                    self.scratch.mla_q_b.view(),
                    t,
                )?;
            }
            MlaQueryWeights::Compressed {
                q_a_proj,
                q_a_layernorm,
                q_b_proj,
            } => {
                let qr = cfg.q_lora_rank.unwrap_or(1);
                q_a_proj.encode_matmul(
                    &self.ops,
                    batch,
                    self.scratch.norm.view(),
                    self.scratch.mla_q_a.view(),
                    t,
                )?;
                batch.barrier()?;
                self.ops.bf16.rmsnorm_bf16(
                    batch,
                    self.scratch.mla_q_a.view(),
                    q_a_layernorm.view(),
                    self.scratch.mla_q_a.view(),
                    t,
                    qr,
                    eps,
                )?;
                batch.barrier()?;
                q_b_proj.encode_matmul(
                    &self.ops,
                    batch,
                    self.scratch.mla_q_a.view(),
                    self.scratch.mla_q_b.view(),
                    t,
                )?;
            }
        }

        attn.kv_a_proj_with_mqa.encode_matmul(
            &self.ops,
            batch,
            self.scratch.norm.view(),
            self.scratch.mla_kv_a.view(),
            t,
        )?;
        batch.barrier()?;

        self.ops.mla.split_2d_bf16(
            batch,
            self.scratch.mla_kv_a.view(),
            self.scratch.mla_c_kv.view(),
            self.scratch.mla_k_rope_in.view(),
            t,
            dk,
            dr,
        )?;
        self.ops.mla.split_2d_bf16(
            batch,
            self.scratch.mla_q_b.view(),
            self.scratch.mla_q_nope.view(),
            self.scratch.mla_q_rope_in.view(),
            t * h,
            dn,
            dr,
        )?;
        batch.barrier()?;

        self.ops.bf16.rmsnorm_bf16(
            batch,
            self.scratch.mla_c_kv.view(),
            attn.kv_a_layernorm.view(),
            self.scratch.mla_c_kv.view(),
            t,
            dk,
            eps,
        )?;
        self.ops.mla.rope_bf16(
            batch,
            self.scratch.mla_k_rope_in.view(),
            self.scratch.mla_k_rope_out.view(),
            t,
            1,
            dr,
            start_pos,
            MlaRopeLayout::InterleavedToSplit,
            cfg.rope_theta,
        )?;
        self.ops.mla.rope_bf16(
            batch,
            self.scratch.mla_q_rope_in.view(),
            self.scratch.mla_q_rope_out.view(),
            t,
            h,
            dr,
            start_pos,
            MlaRopeLayout::InterleavedToSplit,
            cfg.rope_theta,
        )?;
        self.ops.mla.batched_head_proj_bf16(
            batch,
            self.scratch.mla_q_nope.view(),
            attn.w_uk.view(),
            self.scratch.mla_q_abs.view(),
            t,
            h,
            dn,
            dk,
        )?;
        batch.barrier()?;

        self.ops.mla.kv_append_bf16(
            batch,
            self.scratch.mla_c_kv.view(),
            self.scratch.mla_k_rope_out.view(),
            B::reborrow(kv_cache),
            t,
            dk,
            dr,
            start_pos,
            kv_capacity,
        )?;
        batch.barrier()?;

        let kv_len = start_pos + t;
        let scale = cfg.attention_scale();
        if t == 1 && kv_len >= MLA_SPLITKV_MIN_LEN {
            let num_splits = (kv_len / 32).clamp(4, MLA_MAX_SPLITS);
            self.ops.mla.decode_splitkv_bf16(
                batch,
                self.scratch.mla_q_abs.view(),
                self.scratch.mla_q_rope_out.view(),
                kv_cache,
                self.scratch.mla_split_o_f32.view(),
                self.scratch.mla_split_lse_f32.view(),
                self.scratch.mla_latent_out.view(),
                kv_len,
                h,
                dk,
                dr,
                num_splits,
                scale,
            )?;
        } else {
            self.ops.mla.attn_absorbed_bf16(
                batch,
                self.scratch.mla_q_abs.view(),
                self.scratch.mla_q_rope_out.view(),
                kv_cache,
                self.scratch.mla_latent_out.view(),
                t,
                kv_len,
                start_pos,
                h,
                dk,
                dr,
                scale,
                false,
            )?;
        }
        batch.barrier()?;

        self.ops.mla.batched_head_proj_bf16(
            batch,
            self.scratch.mla_latent_out.view(),
            attn.w_uv.view(),
            self.scratch.mla_v_out.view(),
            t,
            h,
            dk,
            dv,
        )?;
        batch.barrier()?;
        attn.o_proj.encode_matmul(
            &self.ops,
            batch,
            self.scratch.mla_v_out.view(),
            self.scratch.attn_out.view(),
            t,
        )?;
        batch.barrier()?;
        Ok(())
    }
}

impl<B: Backend> HybridModelRunner<B> for MlaLmModel<B> {
    fn forward_logits(
        &mut self,
        token_ids: &[u32],
        cache: &mut UnifiedStateCache<B>,
    ) -> tensa_model_kit::Result<Vec<f32>> {
        MlaLmModel::forward_logits(self, token_ids, cache).map_err(MlaLmError::into_model_kit_error)
    }
}
