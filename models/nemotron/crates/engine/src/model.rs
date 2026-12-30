//! Backend-generic `NemotronEngine<B>` and bounded pre-allocated `NemotronScratch<B>`
//! executing the dynamic 52-layer hybrid Mamba-2 + ReLU² MoE + NoPE Attention schedule
//! (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! Every prefill chunk or single-token decode step encodes the ENTIRE model forward pass into a
//! SINGLE GPU command batch (zero mid-forward host synchronization, fused `add_rmsnorm_bf16`
//! residual+RMSNorm, and zero-logit-materialization fused GPU `lm_head_argmax` on greedy decode).
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use tensa_core::{Backend, BatchOptions, CommandList, DeviceBuffer, PendingWork};
use tensa_ops::mamba2::SsmStatePrecision;

use crate::{
    cache::{NemotronCache, NemotronKvPrecision},
    config::{NemotronConfig, NemotronSchedule},
    error::{NemotronError, Result},
    model_scratch::NemotronScratch,
    ops::{NemotronBackend, NemotronOps},
    prefix_cache::NemotronPrefixCache,
    weights::{NemotronWeightBackend, NemotronWeightFormat, load_nemotron_weights},
};

/// In-flight single-sequence (`B == 1`) GPU decode submitted asynchronously via
/// [`NemotronEngine::submit_decode_greedy_async`] or [`NemotronEngine::submit_decode_topk_async`].
///
/// Holds no borrow on [`NemotronEngine`] or [`NemotronCache`] so serving actors can overlap
/// step-`t` CPU sampling/detokenization/SSE dispatch with step-`t+1` GPU execution.
#[derive(Debug)]
pub struct PendingSoloDecode<B: Backend> {
    pending: <B::Batch as CommandList>::Pending,
    token: u32,
    used_fused_argmax: bool,
    k_eff: usize,
}

/// Default chunk size for long prefills (`4 * 128 = 512` tokens = 1 Chunked SSD window).
pub const PREFILL_CHUNK_SIZE: usize = 512;

/// CUDA chunk size for long prefills (`4096` tokens): processes full 2K-4K prompts in a single
/// pass (eliminating redundant middle chunks at 2304-token prefix boundaries) while saturating
/// 64x128 Blackwell SM120a W4A4 grouped MoE Tensor Core tiles.
pub const CUDA_PREFILL_CHUNK_SIZE: usize = 4096;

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
        let max_chunk = if ops.is_cuda() {
            CUDA_PREFILL_CHUNK_SIZE
        } else {
            PREFILL_CHUNK_SIZE
        };
        Self::from_parts(dev, cfg, ops, weights, max_chunk)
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
        let engine = Self {
            dev,
            cfg,
            schedule,
            ops,
            weights,
            scratch,
        };
        // Pre-warm `cuBLASLt` BF16 handle + fixed bucket `lm_head` shapes (`m in [4, 8, 16, 32]`)
        // once at load time on CUDA so serving-time `B=4/8/16/32` incurs ZERO lazy cubin JIT
        // stalls. Variable-length prefill projections (`n < 16384`) run on zero-cold-start NVRTC
        // TC kernels.
        if engine.ops.is_cuda() && engine.scratch.max_chunk >= 16 && engine.cfg.hidden_size >= 64 {
            let d = engine.cfg.hidden_size;
            let v = engine.cfg.vocab_size;
            if let Ok(mut enc) = engine.begin_exec_batch() {
                for &m_w in &[4usize, 8, 16, 32] {
                    if m_w <= engine.scratch.max_chunk
                        && engine.scratch.norm_bf16.len_bytes() >= m_w * d * 2
                        && engine.scratch.logits_bf16.len_bytes() >= m_w * v * 2
                    {
                        let _ = engine.weights.lm_head_bf16(
                            &mut enc,
                            &engine.ops,
                            engine.scratch.norm_bf16.slice(0, m_w * d * 2)?,
                            engine.scratch.logits_bf16.slice(0, m_w * v * 2)?,
                            m_w,
                        );
                        let _ = enc.barrier();
                    }
                }
                let _ = enc.commit_and_wait();
            }
        }
        Ok(engine)
    }

    /// Maximum prefill chunk length supported by pre-allocated scratch buffers.
    #[must_use]
    pub const fn max_chunk(&self) -> usize {
        self.scratch.max_chunk
    }

    /// Reference to the backend device.
    #[must_use]
    pub fn device(&self) -> &Arc<B> {
        &self.dev
    }

    /// Reference to the pre-compiled `tensa-ops` kernel bundle.
    #[must_use]
    pub fn ops(&self) -> &NemotronOps<B> {
        &self.ops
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

    /// Allocates a fresh zeroed hybrid cache for `max_context` tokens using the config's
    /// configured [`SsmStatePrecision`].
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

    /// Allocates a fresh zeroed hybrid cache with an explicit [`SsmStatePrecision`] override.
    ///
    /// # Errors
    ///
    /// Propagates cache validation or GPU allocation errors.
    pub fn new_cache_with_ssm_precision(
        &self,
        max_context: usize,
        precision: NemotronKvPrecision,
        ssm_precision: SsmStatePrecision,
    ) -> Result<NemotronCache<B>> {
        NemotronCache::new_with_ssm_precision(
            self.dev.as_ref(),
            &self.cfg,
            &self.schedule,
            max_context,
            precision,
            ssm_precision,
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

    /// Runs a single-chunk prefill over `tokens`, captures a bit-exact device-resident prefix
    /// snapshot at chunk-aligned position `snap_rel` (`1 <= snap_rel < tokens.len()`) mid-pass
    /// inside the same GPU command batch (avoiding a separate 2-pass split), publishes it into
    /// `prefix_cache`, and returns the FP32 logits for the final token.
    ///
    /// Falls back transparently to a 2-pass capture + suffix forward if `tokens` exceeds
    /// `max_chunk` or `snap_rel` is not aligned to `chunk_size` / `>= conv_kernel - 1`.
    ///
    /// # Errors
    ///
    /// Returns validation, context-overflow, numerical, or GPU errors.
    pub fn forward_last_logits_with_mid_snapshot(
        &mut self,
        tokens: &[u32],
        cache: &mut NemotronCache<B>,
        snap_rel: usize,
        prefix_cache: &mut NemotronPrefixCache<B>,
    ) -> Result<Vec<f32>> {
        self.validate_tokens_and_budget(tokens, cache)?;
        let chunk_q = self
            .cfg
            .chunk_size
            .clamp(1, tensa_ops::MAMBA2_MAX_CHUNK_SIZE);
        let keep = self.cfg.conv_kernel.saturating_sub(1);
        let can_single_pass = tokens.len() <= self.scratch.max_chunk
            && snap_rel > 0
            && snap_rel < tokens.len()
            && snap_rel >= keep
            && snap_rel.is_multiple_of(chunk_q);
        if !can_single_pass {
            if snap_rel > 0 && snap_rel < tokens.len() {
                self.prefill_chunk_no_logits(&tokens[..snap_rel], cache)?;
                let _ = prefix_cache.capture_gpu(self.dev.as_ref(), &self.ops.mamba2, cache);
                return self.forward_last_logits_f32(&tokens[snap_rel..], cache);
            }
            return self.forward_last_logits_f32(tokens, cache);
        }

        let mut full_prefix = Vec::with_capacity(cache.seq_len() + snap_rel);
        full_prefix.extend_from_slice(cache.committed_tokens());
        full_prefix.extend_from_slice(&tokens[..snap_rel]);
        let target_opt =
            prefix_cache.prepare_mid_pass_snapshot(self.dev.as_ref(), cache, &full_prefix)?;
        let Some(target) = target_opt else {
            return self.run_chunk_with_logits(tokens, cache);
        };

        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, tokens)?;
        let mut enc = self.begin_exec_batch()?;
        self.encode_backbone_with_mid_snapshot(&mut enc, tokens.len(), cache, snap_rel, &target)?;

        let d = self.cfg.hidden_size;
        let last_off = (tokens.len() - 1) * d * 2;
        let last_norm = self.scratch.norm_bf16.slice(last_off, d * 2)?;
        self.weights.lm_head_bf16(
            &mut enc,
            &self.ops,
            last_norm,
            self.scratch.logits_bf16.view(),
            1,
        )?;
        // Overlap Attention KV mid-pass D2D copy with `lm_head_bf16` (zero added latency!).
        target.encode_attn_kv_copy(&mut enc, &self.ops.mamba2, cache)?;
        enc.barrier()?;
        self.ops.bf16_to_f32(
            &mut enc,
            self.scratch.logits_bf16.view(),
            self.scratch.logits_f32_host.view(),
            self.cfg.vocab_size,
        )?;
        enc.commit_and_wait()?;
        Self::commit_cache_after_batch(tokens, cache);
        let _ = prefix_cache.publish_mid_pass_snapshot(&full_prefix, target);
        self.read_validated_logits()
    }

    /// Runs a single-chunk prefill over `tokens` (with optional chunk-aligned mid-pass prefix
    /// snapshot at `snap_rel`) and executes GPU `lm_head_argmax` (`4 B` D2H when `pure_greedy`)
    /// or GPU `lm_head + bf16_logits_topk_f32` (`8 * k` B D2H) directly inside the same GPU
    /// command batch, avoiding 524 KiB FP32 logits D2H and 131K-vocab CPU scanning on prefill TTFT.
    ///
    /// # Errors
    ///
    /// Propagates validation, context-overflow, numerical, or GPU errors.
    pub fn forward_last_topk(
        &mut self,
        tokens: &[u32],
        cache: &mut NemotronCache<B>,
        top_k: usize,
        pure_greedy: bool,
        mid_snap: Option<(usize, &mut NemotronPrefixCache<B>)>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.validate_tokens_and_budget(tokens, cache)?;
        let chunk_sz = self.scratch.max_chunk;
        if tokens.len() > chunk_sz {
            let split = tokens.len() - chunk_sz;
            self.prefill_chunk_no_logits(&tokens[..split], cache)?;
            return self.forward_last_topk(&tokens[split..], cache, top_k, pure_greedy, None);
        }

        let mut prepared_mid = None;
        if let Some((snap_rel, prefix_cache)) = mid_snap {
            let chunk_q = self
                .cfg
                .chunk_size
                .clamp(1, tensa_ops::MAMBA2_MAX_CHUNK_SIZE);
            let keep = self.cfg.conv_kernel.saturating_sub(1);
            let can_single_pass = snap_rel > 0
                && snap_rel < tokens.len()
                && snap_rel >= keep
                && snap_rel.is_multiple_of(chunk_q);
            if can_single_pass {
                let mut full_prefix = Vec::with_capacity(cache.seq_len() + snap_rel);
                full_prefix.extend_from_slice(cache.committed_tokens());
                full_prefix.extend_from_slice(&tokens[..snap_rel]);
                if let Some(target) = prefix_cache.prepare_mid_pass_snapshot(
                    self.dev.as_ref(),
                    cache,
                    &full_prefix,
                )? {
                    prepared_mid = Some((snap_rel, full_prefix, target, prefix_cache));
                }
            } else if snap_rel > 0 && snap_rel < tokens.len() {
                self.prefill_chunk_no_logits(&tokens[..snap_rel], cache)?;
                let _ = prefix_cache.capture_gpu(self.dev.as_ref(), &self.ops.mamba2, cache);
                return self.forward_last_topk(
                    &tokens[snap_rel..],
                    cache,
                    top_k,
                    pure_greedy,
                    None,
                );
            }
        }

        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, tokens)?;
        let inplace_conv = tokens.len() == 1 && prepared_mid.is_none();
        if tokens.len() == 1 {
            self.prepare_solo_attn_devpos(cache)?;
        }
        let mut enc = self.begin_exec_batch()?;
        if let Some((snap_rel, _, ref target, _)) = prepared_mid {
            self.encode_backbone_with_mid_snapshot(
                &mut enc,
                tokens.len(),
                cache,
                snap_rel,
                target,
            )?;
        } else {
            self.encode_backbone(&mut enc, tokens.len(), cache)?;
        }

        let d = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let last_off = (tokens.len() - 1) * d * 2;
        let last_norm = self.scratch.norm_bf16.slice(last_off, d * 2)?;

        let used_fused_argmax = if pure_greedy {
            self.weights.lm_head_argmax_u32(
                &mut enc,
                &self.ops,
                last_norm,
                self.scratch.argmax_partial_vals.view(),
                self.scratch.argmax_partial_idxs.view(),
                self.scratch.argmax_out_host.view(),
            )?
        } else {
            false
        };

        let k_eff = top_k.clamp(1, tensa_ops::LOGITS_TOPK_MAX_K).min(v);
        if !used_fused_argmax {
            let logits_v = self.scratch.logits_bf16.slice(0, v * 2)?;
            self.weights
                .lm_head_bf16(&mut enc, &self.ops, last_norm, logits_v, 1)?;
        }
        if let Some((_, _, ref target, _)) = prepared_mid {
            target.encode_attn_kv_copy(&mut enc, &self.ops.mamba2, cache)?;
        }
        if !used_fused_argmax {
            enc.barrier()?;
            let logits_v = self.scratch.logits_bf16.slice(0, v * 2)?;
            let num_chunks = v.div_ceil(tensa_ops::LOGITS_TOPK_CHUNK_SIZE);
            self.ops.router.bf16_logits_topk_f32(
                &mut enc,
                logits_v,
                self.scratch
                    .topk_partial_vals
                    .slice(0, num_chunks * k_eff * 4)?,
                self.scratch
                    .topk_partial_idxs
                    .slice(0, num_chunks * k_eff * 4)?,
                self.scratch.topk_out_vals_host.slice(0, k_eff * 4)?,
                self.scratch.topk_out_idxs_host.slice(0, k_eff * 4)?,
                1,
                v,
                k_eff,
            )?;
        }
        enc.commit_and_wait()?;
        if inplace_conv {
            cache.commit_tokens(tokens);
        } else {
            Self::commit_cache_after_batch(tokens, cache);
        }
        if let Some((_, full_prefix, target, prefix_cache)) = prepared_mid {
            let _ = prefix_cache.publish_mid_pass_snapshot(&full_prefix, target);
        }

        if used_fused_argmax {
            let best = self.scratch.argmax_out_host.read_scalar::<u32>(0)?;
            if (best as usize) >= v {
                return Err(NemotronError::Numerical(format!(
                    "prefill fused GPU argmax produced out-of-range token {best}"
                )));
            }
            return Ok((vec![best], vec![0.0]));
        }

        let mut vals = vec![0.0f32; k_eff];
        let mut ids = vec![0u32; k_eff];
        self.scratch.topk_out_vals_host.read_into(&mut vals)?;
        self.scratch.topk_out_idxs_host.read_into(&mut ids)?;
        for (&id, &val) in ids.iter().zip(vals.iter()) {
            if !val.is_finite() {
                return Err(NemotronError::Numerical(
                    "non-finite logit produced during prefill top-k".to_owned(),
                ));
            }
            if (id as usize) >= v {
                return Err(NemotronError::Numerical(format!(
                    "prefill GPU top-k produced out-of-range token {id}"
                )));
            }
        }
        Ok((ids, vals))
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

    /// Writes single-sequence `[start_pos]` and `[kv_len]` into device scratch buffers for
    /// zero-graph-update `B == 1` attention decode.
    pub(crate) fn prepare_solo_attn_devpos(&mut self, cache: &NemotronCache<B>) -> Result<()> {
        let sp = cache.seq_len() as u32;
        self.dev
            .write_device_slice(&mut self.scratch.attn_start_pos_host, &[sp])?;
        self.dev
            .write_device_slice(&mut self.scratch.attn_kv_lens_host, &[sp + 1])?;
        Ok(())
    }

    /// Submits a single-token (`B == 1`) greedy decode pass asynchronously without waiting for
    /// GPU completion, returning a [`PendingSoloDecode`] handle that must be drained via
    /// [`Self::finish_decode_greedy`] before touching the engine or cache again.
    ///
    /// # Errors
    ///
    /// Propagates validation, context-overflow, or backend encoding errors.
    pub fn submit_decode_greedy_async(
        &mut self,
        token: u32,
        cache: &NemotronCache<B>,
    ) -> Result<PendingSoloDecode<B>> {
        let tokens = [token];
        self.validate_tokens_and_budget(&tokens, cache)?;
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, &tokens)?;
        self.prepare_solo_attn_devpos(cache)?;

        let mut enc = self.begin_exec_batch()?;
        self.encode_backbone(&mut enc, 1, cache)?;

        let d = self.cfg.hidden_size;
        let last_norm = self.scratch.norm_bf16.slice(0, d * 2)?;
        let used_fused_argmax = self.weights.lm_head_argmax_u32(
            &mut enc,
            &self.ops,
            last_norm,
            self.scratch.argmax_partial_vals.view(),
            self.scratch.argmax_partial_idxs.view(),
            self.scratch.argmax_out_host.view(),
        )?;
        if !used_fused_argmax {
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
        }
        let pending = enc.commit_async();
        Ok(PendingSoloDecode {
            pending,
            token,
            used_fused_argmax,
            k_eff: 1,
        })
    }

    /// Completes an in-flight [`PendingSoloDecode`] submitted by
    /// [`Self::submit_decode_greedy_async`], commits the cache, and returns the winning token ID.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or numerical validation errors.
    pub fn finish_decode_greedy(
        &mut self,
        pending: PendingSoloDecode<B>,
        cache: &mut NemotronCache<B>,
    ) -> Result<u32> {
        let PendingSoloDecode {
            pending,
            token,
            used_fused_argmax,
            ..
        } = pending;
        pending.wait()?;
        // Single-token decode updates conv_state in-place; no swap_conv needed.
        cache.commit_tokens(&[token]);

        if used_fused_argmax {
            let best = self.scratch.argmax_out_host.read_scalar::<u32>(0)?;
            if (best as usize) >= self.cfg.vocab_size {
                return Err(NemotronError::Numerical(format!(
                    "fused GPU argmax produced out-of-range token {best}"
                )));
            }
            return Ok(best);
        }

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

    /// Submits a single-token (`B == 1`) GPU Top-K decode pass asynchronously without waiting for
    /// GPU completion, returning a [`PendingSoloDecode`] handle that must be drained via
    /// [`Self::finish_decode_topk`] before touching the engine or cache again.
    ///
    /// # Errors
    ///
    /// Propagates validation, context-overflow, or backend encoding errors.
    pub fn submit_decode_topk_async(
        &mut self,
        token: u32,
        cache: &NemotronCache<B>,
        top_k: usize,
    ) -> Result<PendingSoloDecode<B>> {
        let tokens = [token];
        self.validate_tokens_and_budget(&tokens, cache)?;
        let k_eff = top_k
            .clamp(1, tensa_ops::LOGITS_TOPK_MAX_K)
            .min(self.cfg.vocab_size);
        let d = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;

        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, &tokens)?;
        self.prepare_solo_attn_devpos(cache)?;

        let mut enc = self.begin_exec_batch()?;
        self.encode_backbone(&mut enc, 1, cache)?;

        let last_norm = self.scratch.norm_bf16.slice(0, d * 2)?;
        let logits_v = self.scratch.logits_bf16.slice(0, v * 2)?;
        self.weights
            .lm_head_bf16(&mut enc, &self.ops, last_norm, logits_v, 1)?;
        enc.barrier()?;

        let num_chunks = v.div_ceil(tensa_ops::LOGITS_TOPK_CHUNK_SIZE);
        let part_bytes = num_chunks * k_eff * 4;
        let out_bytes = k_eff * 4;
        self.ops.router.bf16_logits_topk_f32(
            &mut enc,
            logits_v,
            self.scratch.topk_partial_vals.slice(0, part_bytes)?,
            self.scratch.topk_partial_idxs.slice(0, part_bytes)?,
            self.scratch.topk_out_vals_host.slice(0, out_bytes)?,
            self.scratch.topk_out_idxs_host.slice(0, out_bytes)?,
            1,
            v,
            k_eff,
        )?;
        let pending = enc.commit_async();
        Ok(PendingSoloDecode {
            pending,
            token,
            used_fused_argmax: false,
            k_eff,
        })
    }

    /// Completes an in-flight [`PendingSoloDecode`] submitted by
    /// [`Self::submit_decode_topk_async`], commits the cache, and returns Top-K `(ids, vals)`.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or numerical validation errors.
    pub fn finish_decode_topk(
        &mut self,
        pending: PendingSoloDecode<B>,
        cache: &mut NemotronCache<B>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let PendingSoloDecode {
            pending,
            token,
            k_eff,
            ..
        } = pending;
        pending.wait()?;
        cache.commit_tokens(&[token]);

        let v = self.cfg.vocab_size;
        let mut vals = vec![0.0f32; k_eff];
        let mut ids = vec![0u32; k_eff];
        self.read_host_prefix_f32(&self.scratch.topk_out_vals_host, &mut vals)?;
        self.read_host_prefix_u32(&self.scratch.topk_out_idxs_host, &mut ids)?;
        for (&id, &val) in ids.iter().zip(vals.iter()) {
            if !val.is_finite() {
                return Err(NemotronError::Numerical(
                    "non-finite logit produced during solo top-k decode".to_owned(),
                ));
            }
            if (id as usize) >= v {
                return Err(NemotronError::Numerical(format!(
                    "solo GPU top-k produced out-of-range token {id}"
                )));
            }
        }
        Ok((ids, vals))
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
        let pending = self.submit_decode_greedy_async(token, cache)?;
        self.finish_decode_greedy(pending, cache)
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
        if chunk.len() == 1 {
            self.prepare_solo_attn_devpos(cache)?;
        }
        let mut enc = self.begin_exec_batch()?;
        self.encode_backbone(&mut enc, chunk.len(), cache)?;
        enc.commit_and_wait()?;
        if chunk.len() == 1 {
            cache.commit_tokens(chunk);
        } else {
            Self::commit_cache_after_batch(chunk, cache);
        }
        Ok(())
    }

    fn run_chunk_with_logits(
        &mut self,
        chunk: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<Vec<f32>> {
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, chunk)?;
        if chunk.len() == 1 {
            self.prepare_solo_attn_devpos(cache)?;
        }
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
        if chunk.len() == 1 {
            cache.commit_tokens(chunk);
        } else {
            Self::commit_cache_after_batch(chunk, cache);
        }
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
