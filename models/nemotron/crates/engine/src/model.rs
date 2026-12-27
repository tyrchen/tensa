//! Backend-generic `NemotronEngine<B>` and bounded pre-allocated `NemotronScratch<B>`
//! executing the dynamic 52-layer hybrid Mamba-2 + ReLU² MoE + NoPE Attention schedule
//! (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! Every prefill chunk or single-token decode step encodes the ENTIRE model forward pass into a
//! SINGLE GPU command batch (zero mid-forward host synchronization, fused `add_rmsnorm_bf16`
//! residual+RMSNorm, and zero-logit-materialization fused GPU `lm_head_argmax` on greedy decode).
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use tensa_core::{Backend, BatchOptions, CommandList, DeviceBuffer};

use crate::{
    cache::{NemotronCache, NemotronKvPrecision},
    config::{NemotronConfig, NemotronSchedule},
    error::{NemotronError, Result},
    model_scratch::NemotronScratch,
    ops::{NemotronBackend, NemotronOps},
    weights::{NemotronWeightBackend, NemotronWeightFormat, load_nemotron_weights},
};

/// Default chunk size for long prefills (`4 * 128 = 512` tokens = 1 Chunked SSD window).
pub const PREFILL_CHUNK_SIZE: usize = 512;

/// Minimum cached KV length at which `T == 1` decode switches to Split-KV FlashDecoding.
pub(crate) const SPLIT_KV_MIN_LEN: usize = 256;

/// Core `NemotronH` GPU inference engine generic over Apple Metal and NVIDIA CUDA.
#[derive(Debug)]
pub struct NemotronEngine<B: Backend> {
    pub(crate) dev: Arc<B>,
    pub(crate) cfg: NemotronConfig,
    pub(crate) schedule: NemotronSchedule,
    pub(crate) ops: NemotronOps<B>,
    pub(crate) weights: Arc<dyn NemotronWeightBackend<B>>,
    pub(crate) scratch: NemotronScratch<B>,
}

impl<B: NemotronBackend> NemotronEngine<B> {
    /// Loads `config.json`, detects weight format (`MLX-Affine` / `ModelOpt NVFP4` / `BF16`),
    /// loads all weights onto `dev`, and initializes `tensa-ops` pipelines + bounded scratch.
    ///
    /// # Errors
    ///
    /// Propagates config, weight, shader, or allocation errors.
    pub fn load_from_dir(dev: Arc<B>, dir: &Path) -> Result<Self> {
        let cfg = NemotronConfig::from_checkpoint_dir(dir)?;
        let ops = dev.load_nemotron_ops()?;
        let weights = load_nemotron_weights(dev.as_ref(), dir, &cfg)?;
        Self::from_parts(dev, cfg, ops, weights, PREFILL_CHUNK_SIZE)
    }
}

impl<B: Backend> NemotronEngine<B> {
    /// Builds an engine from pre-loaded components (useful for custom chunk sizes or tests).
    ///
    /// # Errors
    ///
    /// Propagates scratch buffer allocation errors.
    pub fn from_parts(
        dev: Arc<B>,
        cfg: NemotronConfig,
        ops: NemotronOps<B>,
        weights: Arc<dyn NemotronWeightBackend<B>>,
        max_chunk: usize,
    ) -> Result<Self> {
        let schedule = cfg.schedule();
        let scratch = NemotronScratch::new(dev.as_ref(), &cfg, &schedule, max_chunk)?;
        Ok(Self {
            dev,
            cfg,
            schedule,
            ops,
            weights,
            scratch,
        })
    }

    /// Reference to the backend device.
    #[must_use]
    pub fn device(&self) -> &Arc<B> {
        &self.dev
    }

    /// Parsed and validated model configuration.
    #[must_use]
    pub fn config(&self) -> &NemotronConfig {
        &self.cfg
    }

    /// Precomputed 52-layer block schedule.
    #[must_use]
    pub fn schedule(&self) -> &NemotronSchedule {
        &self.schedule
    }

    /// Active checkpoint weight format.
    #[must_use]
    pub fn weight_format(&self) -> NemotronWeightFormat {
        self.weights.format()
    }

    /// Total GPU-resident bytes held by weights + scratch (excluding per-session cache).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.weights.resident_bytes() + self.scratch.memory_bytes()
    }

    /// Allocates a fresh zeroed hybrid cache for `max_context` tokens.
    ///
    /// # Errors
    ///
    /// Propagates cache validation or GPU allocation errors.
    pub fn new_cache(
        &self,
        max_context: usize,
        precision: NemotronKvPrecision,
    ) -> Result<NemotronCache<B>> {
        NemotronCache::new(
            self.dev.as_ref(),
            &self.cfg,
            &self.schedule,
            max_context,
            precision,
        )
    }

    /// Runs a forward pass over `tokens` (automatically chunking at `max_chunk`), updates `cache`,
    /// and returns the FP32 logits `[vocab_size]` for the **last** token in `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] on empty `tokens`, out-of-range token IDs, or
    /// context overflow; returns [`NemotronError::Numerical`] if non-finite logits are produced.
    pub fn forward_last_logits_f32(
        &mut self,
        tokens: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<Vec<f32>> {
        self.validate_tokens_and_budget(tokens, cache)?;
        let chunk_sz = self.scratch.max_chunk;
        let total = tokens.len();
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + chunk_sz).min(total);
            let is_last = end == total;
            let slice = &tokens[offset..end];
            if is_last {
                return self.run_chunk_with_logits(slice, cache);
            }
            self.run_chunk_no_logits(slice, cache)?;
            offset = end;
        }
        Err(NemotronError::InvalidArgument(
            "tokens must not be empty".to_owned(),
        ))
    }

    /// Runs a prefill chunk updating `cache` without computing LM-head logits (for intermediate
    /// chunks when caller manages cancellation between chunks).
    ///
    /// # Errors
    ///
    /// Returns validation, context-overflow, or backend execution errors.
    pub fn prefill_chunk_no_logits(
        &mut self,
        tokens: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<()> {
        self.validate_tokens_and_budget(tokens, cache)?;
        let chunk_sz = self.scratch.max_chunk;
        for chunk in tokens.chunks(chunk_sz) {
            self.run_chunk_no_logits(chunk, cache)?;
        }
        Ok(())
    }

    /// Opens a concurrent unretained command batch so both Apple Metal
    /// (`MTLDispatchTypeConcurrent`) and NVIDIA CUDA (`GraphCache` concurrent DAG replay) overlap
    /// independent dispatches between explicit [`CommandList::barrier`] calls (3-stage MoE DAG,
    /// Attention Q/K/V, rollback copies).
    pub(crate) fn begin_exec_batch(&self) -> Result<B::Batch> {
        Ok(self.dev.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })?)
    }

    /// Single-token (`T == 1`) greedy decode fast path.
    ///
    /// Encodes all 52 layers + fused GPU `lm_head_argmax` into a SINGLE command batch and reads
    /// back only the 4-byte winning token ID (zero 256 KiB logits copy). Falls back cleanly to
    /// [`Self::forward_last_logits_f32`] if the weight backend does not support fused argmax.
    ///
    /// # Errors
    ///
    /// Propagates validation, context-overflow, numerical, or GPU errors.
    pub fn decode_greedy_step(&mut self, token: u32, cache: &mut NemotronCache<B>) -> Result<u32> {
        let tokens = [token];
        self.validate_tokens_and_budget(&tokens, cache)?;
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, &tokens)?;

        let mut enc = self.begin_exec_batch()?;
        self.encode_backbone(&mut enc, 1, cache)?;

        let d = self.cfg.hidden_size;
        let last_norm = self.scratch.norm_bf16.slice(0, d * 2)?;
        let used_fused = self.weights.lm_head_argmax_u32(
            &mut enc,
            &self.ops,
            last_norm,
            self.scratch.argmax_partial_vals.view(),
            self.scratch.argmax_partial_idxs.view(),
            self.scratch.argmax_out_host.view(),
        )?;

        if used_fused {
            enc.commit_and_wait()?;
            Self::commit_cache_after_batch(&tokens, cache);
            let best = self.scratch.argmax_out_host.read_scalar::<u32>(0)?;
            if (best as usize) >= self.cfg.vocab_size {
                return Err(NemotronError::Numerical(format!(
                    "fused GPU argmax produced out-of-range token {best}"
                )));
            }
            return Ok(best);
        }

        // Fallback when weight backend doesn't provide fused GPU argmax (e.g. NVFP4 lm_head).
        self.weights.lm_head_bf16(
            &mut enc,
            &self.ops,
            last_norm,
            self.scratch.logits_bf16.view(),
            1,
        )?;
        enc.barrier()?;
        self.ops.bf16_to_f32(
            &mut enc,
            self.scratch.logits_bf16.view(),
            self.scratch.logits_f32_host.view(),
            self.cfg.vocab_size,
        )?;
        enc.commit_and_wait()?;
        Self::commit_cache_after_batch(&tokens, cache);

        let logits = self.read_validated_logits()?;
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        Ok(best_id)
    }

    pub(crate) fn validate_tokens_and_budget(
        &self,
        tokens: &[u32],
        cache: &NemotronCache<B>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(NemotronError::InvalidArgument(
                "tokens must not be empty".to_owned(),
            ));
        }
        for &tok in tokens {
            if (tok as usize) >= self.cfg.vocab_size {
                return Err(NemotronError::InvalidArgument(format!(
                    "token id {tok} out of vocab range 0..{}",
                    self.cfg.vocab_size
                )));
            }
        }
        let end_pos = cache
            .seq_len()
            .checked_add(tokens.len())
            .ok_or_else(|| NemotronError::InvalidArgument("seq_len overflow".to_owned()))?;
        if end_pos > cache.max_context() {
            return Err(NemotronError::ContextExceeded {
                requested: end_pos,
                max_context: cache.max_context(),
            });
        }
        Ok(())
    }

    fn run_chunk_no_logits(&mut self, chunk: &[u32], cache: &mut NemotronCache<B>) -> Result<()> {
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, chunk)?;
        let mut enc = self.begin_exec_batch()?;
        self.encode_backbone(&mut enc, chunk.len(), cache)?;
        enc.commit_and_wait()?;
        Self::commit_cache_after_batch(chunk, cache);
        Ok(())
    }

    fn run_chunk_with_logits(
        &mut self,
        chunk: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<Vec<f32>> {
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, chunk)?;
        let mut enc = self.begin_exec_batch()?;
        self.encode_backbone(&mut enc, chunk.len(), cache)?;

        let d = self.cfg.hidden_size;
        let last_off = (chunk.len() - 1) * d * 2;
        let last_norm = self.scratch.norm_bf16.slice(last_off, d * 2)?;
        self.weights.lm_head_bf16(
            &mut enc,
            &self.ops,
            last_norm,
            self.scratch.logits_bf16.view(),
            1,
        )?;
        enc.barrier()?;
        self.ops.bf16_to_f32(
            &mut enc,
            self.scratch.logits_bf16.view(),
            self.scratch.logits_f32_host.view(),
            self.cfg.vocab_size,
        )?;
        enc.commit_and_wait()?;
        Self::commit_cache_after_batch(chunk, cache);
        self.read_validated_logits()
    }

    pub(crate) fn commit_cache_after_batch(chunk: &[u32], cache: &mut NemotronCache<B>) {
        for m in cache.mamba_slots_mut() {
            m.swap_conv();
        }
        cache.commit_tokens(chunk);
    }

    fn read_validated_logits(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.cfg.vocab_size];
        self.scratch.logits_f32_host.read_into(&mut out)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err(NemotronError::Numerical(
                "non-finite logit produced by NemotronEngine".to_owned(),
            ));
        }
        Ok(out)
    }

    fn encode_backbone(
        &self,
        enc: &mut B::Batch,
        t: usize,
        cache: &NemotronCache<B>,
    ) -> Result<()> {
        self.encode_backbone_with_stage(enc, t, cache, None)
    }
}
