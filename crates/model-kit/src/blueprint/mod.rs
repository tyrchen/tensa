//! Declarative zero-boilerplate CausalLM engine (`DecoderBlueprint`, `BlueprintDecoderModel<B>`,
//! `BlueprintSession<B>`) compiling Hugging Face `config.json` for `llama`, `mistral`, `qwen2`,
//! `qwen3`, `qwen3_moe`, `mixtral`, `glm4`/`chatglm`, and `gemma2`/`gemma3`/`gemma4` onto shared
//! `tensa-ops` kernels + [`UnifiedKvCache<B>`] + [`DecodeStepGraph<B>`] + [`SamplerConfig`] with
//! zero custom shaders.
#![forbid(unsafe_code)]

mod cpu_exec;
mod exec;
mod gguf_spec;
mod gpu_ops;
mod kv_exec;
mod lora;
mod scratch;
mod spec;
mod weights;

use std::{fmt, path::Path, sync::Arc};

pub use gpu_ops::BlueprintOpsBackend;
use half::bf16;
pub use lora::{BlueprintLoraOverlay, BlueprintLoraTarget};
pub use spec::{
    ChannelMixerSpec, DecoderBlueprint, DecoderFamily, LayerBlueprint, MoeRouterSpec, NormSpec,
    PosEncodingSpec, TokenMixerSpec,
};
use tensa_core::{Backend, DeviceKind};
use tensa_ops::{
    DecodeStepGraph, DecodeStepGraphStats, LoadTimeQuantBits, MRoPePositions, MRoPeSectionSpec,
};

use self::{
    cpu_exec::{forward_cpu, read_embed_table_f32},
    exec::forward_gpu,
    gpu_ops::BlueprintGpuOps,
    scratch::BlueprintScratch,
    weights::BlueprintWeights,
};
use crate::{
    error::{ModelKitError, Result},
    kv_cache::{KvQuantMode, UnifiedKvCache},
    sampler::{SamplerConfig, SamplingRng, sample_next_token},
    weight_loader::ModelWeightLoader,
};

#[derive(Clone, Copy)]
pub(crate) enum BlueprintInput<'a> {
    Tokens(&'a [u32]),
    EmbedsBf16(&'a [half::bf16], usize),
}

impl BlueprintInput<'_> {
    pub(crate) const fn len(self) -> usize {
        match self {
            Self::Tokens(t) => t.len(),
            Self::EmbedsBf16(_, m) => m,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlueprintReadout {
    KvOnly,
    LastLogits,
    LastHidden,
    AllHidden,
    AllArgmax,
}

pub(crate) enum BlueprintOutput {
    None,
    Floats(Vec<f32>),
    Tokens(Vec<u32>),
}

enum BlueprintExecMode<B: Backend> {
    Gpu(BlueprintGpuOps<B>),
    Cpu,
}

impl<B: Backend> fmt::Debug for BlueprintExecMode<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gpu(ops) => f.debug_tuple("Gpu").field(ops).finish(),
            Self::Cpu => f.write_str("Cpu"),
        }
    }
}

/// Immutable, shareable declarative CausalLM model compiled from a Hugging Face checkpoint
/// directory (SafeTensors or GGUF) with zero custom shaders.
pub struct BlueprintDecoderModel<B: Backend> {
    dev: Arc<B>,
    blueprint: DecoderBlueprint,
    weights: BlueprintWeights<B>,
    exec: BlueprintExecMode<B>,
    lora: Option<Arc<BlueprintLoraOverlay<B>>>,
    default_kv_mode: KvQuantMode,
}

impl<B: Backend> fmt::Debug for BlueprintDecoderModel<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintDecoderModel")
            .field("device", &self.dev.device_name())
            .field("family", &self.blueprint.family)
            .field("layers", &self.blueprint.num_layers())
            .field("hidden_size", &self.blueprint.hidden_size)
            .field("vocab_size", &self.blueprint.vocab_size)
            .field("memory_bytes", &self.weights.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BlueprintDecoderModel<B> {
    /// Loads a declarative decoder model from `dir` using an optional pre-loaded `tensa-ops`
    /// kernel library (`None` selects the safe CPU execution path for `DeviceKind::Cpu`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on invalid `config.json`, missing/mismatched tensors, or GPU
    /// kernel resolution errors.
    pub fn load_from_dir_with_library(
        dev: Arc<B>,
        lib: Option<&B::Library>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        let blueprint = DecoderBlueprint::from_dir(dir)?;
        let loader =
            ModelWeightLoader::open_auto(Arc::clone(&dev), dir)?.with_default_quant(default_quant);
        Self::from_blueprint_and_loader(dev, lib, blueprint, loader, default_quant)
    }

    /// Loads a declarative decoder model from an explicit [`DecoderBlueprint`] and opened
    /// [`ModelWeightLoader<B>`] (e.g. for custom `config.json` adapters or explicit `.safetensors`
    /// files).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on invalid blueprint geometry, missing/mismatched tensors, or
    /// GPU kernel resolution errors.
    pub fn from_blueprint_and_loader(
        dev: Arc<B>,
        lib: Option<&B::Library>,
        blueprint: DecoderBlueprint,
        loader: ModelWeightLoader<B>,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        blueprint.validate()?;
        let weights = BlueprintWeights::load(&loader, &blueprint, default_quant)?;
        let exec = match lib {
            Some(library) => {
                let ops = BlueprintGpuOps::from_library(dev.as_ref(), library, &blueprint)?;
                BlueprintExecMode::Gpu(ops)
            }
            None => {
                if dev.caps().kind != DeviceKind::Cpu {
                    return Err(ModelKitError::InvalidConfig(
                        "GPU backend requires a loaded tensa-ops kernel library; call \
                         BlueprintDecoderModel::load_from_dir or pass Some(lib)"
                            .to_owned(),
                    ));
                }
                BlueprintExecMode::Cpu
            }
        };
        Ok(Self {
            dev,
            blueprint,
            weights,
            exec,
            lora: None,
            default_kv_mode: KvQuantMode::Bf16,
        })
    }

    /// Loads a declarative decoder model from an explicit [`DecoderBlueprint`] and
    /// [`ModelWeightLoader<B>`] onto any backend implementing [`BlueprintOpsBackend`].
    ///
    /// # Errors
    ///
    /// Propagates library loading, blueprint validation, or weight loading errors.
    pub fn load_with_spec(
        dev: Arc<B>,
        blueprint: DecoderBlueprint,
        loader: ModelWeightLoader<B>,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self>
    where
        B: BlueprintOpsBackend,
    {
        B::load_blueprint_decoder_with_spec(dev, blueprint, loader, default_quant)
    }

    /// Loads a declarative decoder model from `dir` onto any backend implementing
    /// [`BlueprintOpsBackend`] (`MetalContext` or `CudaContext`).
    ///
    /// # Errors
    ///
    /// Propagates library loading, config parsing, or weight loading errors.
    pub fn load_from_dir(dev: Arc<B>, dir: &Path, default_quant: LoadTimeQuantBits) -> Result<Self>
    where
        B: BlueprintOpsBackend,
    {
        B::load_blueprint_decoder(dev, dir, default_quant)
    }

    /// Borrows the compiled [`DecoderBlueprint`].
    #[must_use]
    pub const fn blueprint(&self) -> &DecoderBlueprint {
        &self.blueprint
    }

    /// Borrows the underlying compute backend.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Total weight footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.weights.memory_bytes
    }

    /// Configured default runtime [`KvQuantMode`] used by [`Self::new_session`].
    #[must_use]
    pub const fn kv_mode(&self) -> KvQuantMode {
        self.default_kv_mode
    }

    /// Sets the default runtime [`KvQuantMode`] for newly created sessions.
    #[must_use]
    pub const fn with_kv_mode(mut self, kv_mode: KvQuantMode) -> Self {
        self.default_kv_mode = kv_mode;
        self
    }

    /// Looks up scaled token embeddings `[tokens.len(), hidden_size]` as host `bf16` values.
    ///
    /// # Errors
    ///
    /// Propagates device read or dequantization errors.
    pub fn embed_tokens_bf16(&self, tokens: &[u32]) -> Result<Vec<bf16>> {
        let (d, v_size, scale) = (
            self.blueprint.hidden_size,
            self.blueprint.vocab_size,
            self.blueprint.embed_scale,
        );
        let tbl = read_embed_table_f32(self.dev.as_ref(), &self.weights.embed_tokens, v_size, d)?;
        let mut out = Vec::with_capacity(tokens.len().saturating_mul(d));
        for &tok in tokens {
            let tid = (tok as usize).min(v_size.saturating_sub(1));
            for &val in &tbl[tid * d..(tid + 1) * d] {
                out.push(bf16::from_f32(val * scale));
            }
        }
        Ok(out)
    }

    /// Mounts or clears an optional [`BlueprintLoraOverlay<B>`] on this model (zero cost when
    /// `None`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if any LoRA adapter dimension mismatches its base
    /// weight.
    pub fn mount_lora_overlay(
        &mut self,
        overlay: Option<Arc<BlueprintLoraOverlay<B>>>,
    ) -> Result<()> {
        if let Some(ref ov) = overlay {
            ov.validate_against_weights(&self.weights)?;
        }
        self.lora = overlay;
        Ok(())
    }

    /// Builder-style variant of [`Self::mount_lora_overlay`].
    ///
    /// # Errors
    ///
    /// Propagates [`Self::mount_lora_overlay`] validation errors.
    pub fn with_lora_overlay(
        mut self,
        overlay: Option<Arc<BlueprintLoraOverlay<B>>>,
    ) -> Result<Self> {
        self.mount_lora_overlay(overlay)?;
        Ok(self)
    }

    /// Returns the currently mounted model-level [`BlueprintLoraOverlay<B>`], if any.
    #[must_use]
    pub fn lora_overlay(&self) -> Option<&Arc<BlueprintLoraOverlay<B>>> {
        self.lora.as_ref()
    }

    /// Creates an isolated stateful [`BlueprintSession<B>`] backed by pre-allocated scratch
    /// buffers, [`UnifiedKvCache<B>`], [`DecodeStepGraph<B>`], and [`SamplerConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on invalid sampler/cache config or GPU allocation failure.
    pub fn new_session(
        self: &Arc<Self>,
        max_seq_len: usize,
        sampler_config: SamplerConfig,
    ) -> Result<BlueprintSession<B>> {
        self.new_session_with_kv_mode(max_seq_len, sampler_config, self.default_kv_mode)
    }

    /// Creates an isolated stateful [`BlueprintSession<B>`] with an explicit [`KvQuantMode`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on invalid sampler/cache config or GPU allocation failure.
    pub fn new_session_with_kv_mode(
        self: &Arc<Self>,
        max_seq_len: usize,
        sampler_config: SamplerConfig,
        kv_mode: KvQuantMode,
    ) -> Result<BlueprintSession<B>> {
        BlueprintSession::new_with_kv_mode(Arc::clone(self), max_seq_len, sampler_config, kv_mode)
    }
}

/// Stateful autoregressive prefill & decode session for [`BlueprintDecoderModel<B>`].
pub struct BlueprintSession<B: Backend> {
    model: Arc<BlueprintDecoderModel<B>>,
    kv_cache: UnifiedKvCache<B>,
    kv_mode: KvQuantMode,
    rope_pos_offset: i32,
    step_graph: DecodeStepGraph<B>,
    scratch: Option<BlueprintScratch<B>>,
    lora_overlay: Option<Arc<BlueprintLoraOverlay<B>>>,
    sampler_config: SamplerConfig,
    sampler_rng: SamplingRng,
    history: Vec<u32>,
    generated: Vec<u32>,
}

impl<B: Backend> fmt::Debug for BlueprintSession<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintSession")
            .field("family", &self.model.blueprint.family)
            .field("seq_len", &self.kv_cache.seq_len())
            .field("max_seq_len", &self.kv_cache.max_seq_len())
            .field("graph_stats", &self.step_graph.stats())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BlueprintSession<B> {
    /// Allocates a new [`BlueprintSession<B>`] with KV cache capacity `max_seq_len`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if configuration or device allocation fails.
    pub fn new(
        model: Arc<BlueprintDecoderModel<B>>,
        max_seq_len: usize,
        sampler_config: SamplerConfig,
    ) -> Result<Self> {
        let kv_mode = model.kv_mode();
        Self::new_with_kv_mode(model, max_seq_len, sampler_config, kv_mode)
    }

    /// Allocates a new [`BlueprintSession<B>`] with an explicit runtime [`KvQuantMode`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if configuration or device allocation fails.
    pub fn new_with_kv_mode(
        model: Arc<BlueprintDecoderModel<B>>,
        max_seq_len: usize,
        sampler_config: SamplerConfig,
        kv_mode: KvQuantMode,
    ) -> Result<Self> {
        sampler_config.validate()?;
        let kv_cfg = model
            .blueprint
            .kv_cache_config_with_mode(max_seq_len, kv_mode);
        let kv_cache = UnifiedKvCache::new(model.dev.as_ref(), kv_cfg)?;
        let step_graph = DecodeStepGraph::new(Arc::clone(&model.dev));
        let scratch = match &model.exec {
            BlueprintExecMode::Gpu(_) => {
                let mut sc = BlueprintScratch::allocate(
                    model.dev.as_ref(),
                    &model.blueprint,
                    kv_cache.max_seq_len(),
                    16,
                )?;
                if let Some(ref lo) = model.lora
                    && !lo.is_empty()
                {
                    let need =
                        tensa_ops::RuntimeLoraOverlay::<B>::scratch_bytes_fused(16, lo.max_rank());
                    sc.ensure_lora_scratch(model.dev.as_ref(), need)?;
                }
                Some(sc)
            }
            BlueprintExecMode::Cpu => None,
        };
        let sampler_rng = SamplingRng::new(sampler_config.seed);
        Ok(Self {
            model,
            kv_cache,
            kv_mode,
            rope_pos_offset: 0,
            step_graph,
            scratch,
            lora_overlay: None,
            sampler_config,
            sampler_rng,
            history: Vec::new(),
            generated: Vec::new(),
        })
    }

    /// Active runtime [`KvQuantMode`] backing this session's [`UnifiedKvCache<B>`].
    #[must_use]
    pub const fn kv_quant_mode(&self) -> KvQuantMode {
        self.kv_mode
    }

    /// Mounts or clears a per-session [`BlueprintLoraOverlay<B>`] override (zero cost when
    /// `None`; invalidates any previously captured decode graph).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on shape mismatch or GPU scratch allocation error.
    pub fn set_lora_overlay(
        &mut self,
        overlay: Option<Arc<BlueprintLoraOverlay<B>>>,
    ) -> Result<()> {
        if let Some(ref ov) = overlay {
            ov.validate_against_weights(&self.model.weights)?;
            if !ov.is_empty()
                && let Some(ref mut sc) = self.scratch
            {
                let need = tensa_ops::RuntimeLoraOverlay::<B>::scratch_bytes_fused(
                    sc.cap_m,
                    ov.max_rank(),
                );
                sc.ensure_lora_scratch(self.model.dev.as_ref(), need)?;
            }
        }
        self.lora_overlay = overlay;
        self.step_graph.invalidate();
        Ok(())
    }

    /// Returns the active [`BlueprintLoraOverlay<B>`] for this session (session override takes
    /// precedence over the model-level overlay).
    #[must_use]
    pub fn active_lora_overlay(&self) -> Option<&BlueprintLoraOverlay<B>> {
        self.lora_overlay.as_deref().or(self.model.lora.as_deref())
    }

    /// Borrows the underlying [`UnifiedKvCache<B>`].
    #[must_use]
    pub const fn kv_cache(&self) -> &UnifiedKvCache<B> {
        &self.kv_cache
    }

    /// Current logical sequence length committed in the KV cache.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.kv_cache.seq_len()
    }

    /// Captured decode-graph telemetry (`captures`, `replays`, `invalidations`).
    #[must_use]
    pub const fn graph_stats(&self) -> DecodeStepGraphStats {
        self.step_graph.stats()
    }

    /// Prompt + generated token history.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Tokens generated so far (excluding prompt tokens).
    #[must_use]
    pub fn generated(&self) -> &[u32] {
        &self.generated
    }

    /// Resets KV cache, token history, sampler RNG, and captured decode graph.
    ///
    /// # Errors
    ///
    /// Propagates KV cache clear errors.
    pub fn reset(&mut self) -> Result<()> {
        self.kv_cache.clear(self.model.dev.as_ref())?;
        self.rope_pos_offset = 0;
        self.step_graph.invalidate();
        self.sampler_rng = SamplingRng::new(self.sampler_config.seed);
        self.history.clear();
        self.generated.clear();
        Ok(())
    }

    /// Runs multimodal prefill over pre-merged BF16 embeddings with optional 3D mRoPE positions.
    ///
    /// # Errors
    ///
    /// Propagates validation, capacity, or forward errors.
    pub fn prefill_embeds_bf16_with_mrope_logits(
        &mut self,
        embeds_bf16: &[bf16],
        prompt_tokens: &[u32],
        mrope_positions: Option<&MRoPePositions>,
        mrope_spec: Option<MRoPeSectionSpec>,
    ) -> Result<Vec<f32>> {
        let seq_len = prompt_tokens.len();
        self.validate_span_len(seq_len, 0)?;
        let d = self.model.blueprint.hidden_size;
        if seq_len.checked_mul(d) != Some(embeds_bf16.len()) {
            return Err(ModelKitError::InvalidInput(format!(
                "embeds_bf16 len {} does not match [{seq_len}, {d}]",
                embeds_bf16.len()
            )));
        }
        self.reset()?;
        let mrope_arg = match (mrope_positions, mrope_spec) {
            (Some(pos), Some(spec)) => Some((pos.pos_ids.as_slice(), spec)),
            _ => None,
        };
        let has_sliding = self
            .model
            .blueprint
            .layers
            .iter()
            .any(|l| l.token_mixer.window_size().is_some());
        let logits = if has_sliding && seq_len > 1 {
            let mut last = Vec::new();
            for pos in 0..seq_len {
                let row = &embeds_bf16[pos * d..(pos + 1) * d];
                let step_mrope = mrope_arg.map(|(ids, spec)| (&ids[pos * 3..(pos + 1) * 3], spec));
                let mode = if pos + 1 == seq_len {
                    BlueprintReadout::LastLogits
                } else {
                    BlueprintReadout::KvOnly
                };
                if let BlueprintOutput::Floats(v) = self.run_forward_ext(
                    BlueprintInput::EmbedsBf16(row, 1),
                    pos,
                    step_mrope,
                    mode,
                    false,
                )? {
                    last = v;
                }
                self.kv_cache
                    .advance(self.model.dev.as_ref(), &[prompt_tokens[pos]])?;
            }
            last
        } else {
            let out = match self.run_forward_ext(
                BlueprintInput::EmbedsBf16(embeds_bf16, seq_len),
                0,
                mrope_arg,
                BlueprintReadout::LastLogits,
                false,
            )? {
                BlueprintOutput::Floats(v) => v,
                _ => {
                    return Err(ModelKitError::InvalidConfig(
                        "unexpected logits readout".to_owned(),
                    ));
                }
            };
            self.kv_cache
                .advance(self.model.dev.as_ref(), prompt_tokens)?;
            out
        };
        self.rope_pos_offset = mrope_positions.map_or(0, |p| p.rope_delta);
        self.history.extend_from_slice(prompt_tokens);
        Ok(logits)
    }

    /// Runs prompt prefill over `prompt_tokens`, populates [`UnifiedKvCache<B>`], and returns the
    /// final-position FP32 vocabulary logits `[vocab_size]` without sampling.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on empty prompts,
    /// [`ModelKitError::CacheCapacityExceeded`] if `prompt_tokens.len() > max_seq_len`, or
    /// propagates forward errors.
    pub fn prefill_logits(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>> {
        if prompt_tokens.is_empty() {
            return Err(ModelKitError::InvalidInput(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        if prompt_tokens.len() > self.kv_cache.max_seq_len() {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: prompt_tokens.len(),
                capacity: self.kv_cache.max_seq_len(),
            });
        }
        self.reset()?;

        let has_sliding = self
            .model
            .blueprint
            .layers
            .iter()
            .any(|l| l.token_mixer.window_size().is_some());

        let logits = if has_sliding && prompt_tokens.len() > 1 {
            // Sliding-window prefill processes token-by-token so every layer's ring buffer wraps
            // cleanly with zero extra prefill slot-table memory.
            let mut last = Vec::new();
            for (pos, &tok) in prompt_tokens.iter().enumerate() {
                last = self.forward_tokens(&[tok], pos)?;
                self.kv_cache.advance(self.model.dev.as_ref(), &[tok])?;
            }
            last
        } else {
            let out = self.forward_tokens(prompt_tokens, 0)?;
            self.kv_cache
                .advance(self.model.dev.as_ref(), prompt_tokens)?;
            out
        };
        self.history.extend_from_slice(prompt_tokens);
        Ok(logits)
    }

    /// Runs prompt prefill with $O(1)$ KV-cache prefix reuse when the model has full-attention
    /// layers and `prompt_tokens` shares a leading prefix with the live KV cache.
    ///
    /// Returns `(final_logits, cached_prompt_tokens)`.
    ///
    /// # Errors
    ///
    /// Propagates validation, capacity, or forward errors.
    pub fn prefill_with_prefix_reuse_logits(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Result<(Vec<f32>, usize)> {
        if prompt_tokens.is_empty() {
            return Err(ModelKitError::InvalidInput(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        if prompt_tokens.len() > self.kv_cache.max_seq_len() {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: prompt_tokens.len(),
                capacity: self.kv_cache.max_seq_len(),
            });
        }
        let has_sliding = self
            .model
            .blueprint
            .layers
            .iter()
            .any(|l| l.token_mixer.window_size().is_some());
        let common_prefix = self
            .kv_cache
            .tokens()
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let reuse_len = if has_sliding {
            0
        } else {
            common_prefix.min(prompt_tokens.len().saturating_sub(1))
        };
        if reuse_len > 0 {
            self.kv_cache.truncate(self.model.dev.as_ref(), reuse_len)?;
            self.history.truncate(reuse_len);
            self.generated.clear();
            let suffix = &prompt_tokens[reuse_len..];
            let logits = self.forward_tokens(suffix, reuse_len)?;
            self.kv_cache.advance(self.model.dev.as_ref(), suffix)?;
            self.history.extend_from_slice(suffix);
            Ok((logits, reuse_len))
        } else {
            let logits = self.prefill_logits(prompt_tokens)?;
            Ok((logits, 0))
        }
    }

    /// Runs prompt prefill and samples the first generated token ID according to `SamplerConfig`.
    ///
    /// # Errors
    ///
    /// Propagates prefill or sampling errors.
    pub fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<u32> {
        let mut logits = self.prefill_logits(prompt_tokens)?;
        let tok = sample_next_token(
            &mut logits,
            &self.history,
            &self.sampler_config,
            &mut self.sampler_rng,
        )?;
        self.generated.push(tok);
        self.history.push(tok);
        Ok(tok)
    }

    /// Evaluates one autoregressive decode step for `token_id` at `self.seq_len()`, updates
    /// [`UnifiedKvCache<B>`], and returns the raw FP32 vocabulary logits `[vocab_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::CacheCapacityExceeded`] when the KV cache is full or propagates
    /// forward errors.
    pub fn decode_step_logits(&mut self, token_id: u32) -> Result<Vec<f32>> {
        let pos = self.kv_cache.seq_len();
        if pos >= self.kv_cache.max_seq_len() {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: pos.saturating_add(1),
                capacity: self.kv_cache.max_seq_len(),
            });
        }
        let logits = self.forward_tokens(&[token_id], pos)?;
        self.kv_cache
            .advance(self.model.dev.as_ref(), &[token_id])?;
        Ok(logits)
    }

    /// Executes one autoregressive decode step consuming the last emitted token from `history` and
    /// sampling the next token ID via `SamplerConfig`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if called before [`Self::prefill`], or propagates
    /// forward/sampling errors.
    pub fn decode_step(&mut self) -> Result<u32> {
        let input_tok = *self.history.last().ok_or_else(|| {
            ModelKitError::InvalidInput("decode_step called before prefill".to_owned())
        })?;
        let mut logits = self.decode_step_logits(input_tok)?;
        let next_tok = sample_next_token(
            &mut logits,
            &self.history,
            &self.sampler_config,
            &mut self.sampler_rng,
        )?;
        self.generated.push(next_tok);
        self.history.push(next_tok);
        Ok(next_tok)
    }

    /// Runs prompt prefill followed by up to `max_new_tokens` autoregressive decode steps,
    /// stopping early if any EOS token in `blueprint.eos_token_ids` is emitted.
    ///
    /// # Errors
    ///
    /// Propagates prefill, decode, or sampling errors.
    pub fn generate(&mut self, prompt_tokens: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let first = self.prefill(prompt_tokens)?;
        if self.model.blueprint.eos_token_ids.contains(&first) {
            return Ok(self.generated.clone());
        }
        for _ in 1..max_new_tokens {
            if self.kv_cache.seq_len() >= self.kv_cache.max_seq_len() {
                break;
            }
            let tok = self.decode_step()?;
            if self.model.blueprint.eos_token_ids.contains(&tok) {
                break;
            }
        }
        Ok(self.generated.clone())
    }

    /// Runs causal prefill over `prompt_tokens` and returns row-major post-`final_norm` FP32
    /// hidden states `[prompt_tokens.len(), hidden_size]`.
    ///
    /// # Errors
    ///
    /// Propagates validation, capacity, or forward errors.
    pub fn prefill_hidden_f32(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>> {
        self.reset()?;
        self.forward_hidden_f32_at(prompt_tokens, 0, true, false)
    }

    /// Runs chunked causal forward over `tokens` starting at `start_pos` (KV-cache population
    /// only).
    ///
    /// # Errors
    /// Propagates validation, capacity, or forward errors.
    pub fn forward_kv_only_at(&mut self, tokens: &[u32], start_pos: usize) -> Result<()> {
        self.validate_span_len(tokens.len(), start_pos)?;
        for (i, chunk) in tokens.chunks(64).enumerate() {
            let _ = self.run_forward(
                BlueprintInput::Tokens(chunk),
                start_pos + i * 64,
                BlueprintReadout::KvOnly,
                false,
            )?;
        }
        Ok(())
    }

    /// Runs chunked causal forward over precomputed BF16 embeddings `[seq_len, hidden_size]`
    /// starting at `start_pos`, returning final-position FP32 logits if `return_logits` is `true`.
    ///
    /// # Errors
    /// Propagates validation, shape, capacity, or forward errors.
    pub fn forward_embeds_bf16_at(
        &mut self,
        embeds_bf16: &[half::bf16],
        seq_len: usize,
        start_pos: usize,
        return_logits: bool,
    ) -> Result<Vec<f32>> {
        self.validate_span_len(seq_len, start_pos)?;
        let d = self.model.blueprint.hidden_size;
        if seq_len.checked_mul(d) != Some(embeds_bf16.len()) {
            return Err(ModelKitError::InvalidInput(format!(
                "embeds_bf16 len {} does not match [{seq_len}, {d}]",
                embeds_bf16.len()
            )));
        }
        let last_mode = if return_logits {
            BlueprintReadout::LastLogits
        } else {
            BlueprintReadout::KvOnly
        };
        let mut off = 0;
        while off < seq_len {
            let len = (seq_len - off).min(64);
            let mode = if off + len == seq_len {
                last_mode
            } else {
                BlueprintReadout::KvOnly
            };
            let slice = &embeds_bf16[off * d..(off + len) * d];
            if let BlueprintOutput::Floats(v) = self.run_forward(
                BlueprintInput::EmbedsBf16(slice, len),
                start_pos + off,
                mode,
                false,
            )? {
                return Ok(v);
            }
            off += len;
        }
        Ok(Vec::new())
    }

    /// Runs chunked causal forward over `tokens` starting at `start_pos`, returning last-token
    /// FP32 vocabulary logits `[vocab_size]`.
    ///
    /// # Errors
    /// Propagates validation, capacity, or forward errors.
    pub fn forward_logits_at(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        self.run_chunked_floats(tokens, start_pos, BlueprintReadout::LastLogits, false)
    }

    /// Runs causal (or unmasked bidirectional when `bidirectional == true`) forward over `tokens`
    /// starting at `start_pos`, returning post-`final_norm` FP32 hidden states.
    ///
    /// # Errors
    /// Propagates validation, capacity, or forward errors.
    pub fn forward_hidden_f32_at(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        all_rows: bool,
        bidirectional: bool,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() && bidirectional {
            return Ok(Vec::new());
        }
        let mode = if all_rows {
            BlueprintReadout::AllHidden
        } else {
            BlueprintReadout::LastHidden
        };
        if bidirectional {
            self.validate_span_len(tokens.len(), start_pos)?;
            return match self.run_forward(BlueprintInput::Tokens(tokens), start_pos, mode, true)? {
                BlueprintOutput::Floats(v) => Ok(v),
                _ => Err(ModelKitError::InvalidConfig("unexpected readout".into())),
            };
        }
        self.run_chunked_floats(tokens, start_pos, mode, all_rows)
    }

    /// Runs causal forward over `tokens` starting at `start_pos` and returns per-position greedy
    /// `argmax` token IDs.
    ///
    /// # Errors
    /// Propagates validation, capacity, or forward errors.
    pub fn forward_argmax_seq_at(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_span_len(tokens.len(), start_pos)?;
        let mut out = Vec::with_capacity(tokens.len());
        for (i, chunk) in tokens.chunks(16).enumerate() {
            if let BlueprintOutput::Tokens(ids) = self.run_forward(
                BlueprintInput::Tokens(chunk),
                start_pos + i * 16,
                BlueprintReadout::AllArgmax,
                false,
            )? {
                out.extend_from_slice(&ids);
            }
        }
        Ok(out)
    }

    fn run_chunked_floats(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        final_mode: BlueprintReadout,
        collect_all: bool,
    ) -> Result<Vec<f32>> {
        self.validate_span_len(tokens.len(), start_pos)?;
        let mut out = Vec::new();
        let mut off = 0;
        while off < tokens.len() {
            let len = (tokens.len() - off).min(64);
            let mode = if collect_all || off + len == tokens.len() {
                final_mode
            } else {
                BlueprintReadout::KvOnly
            };
            if let BlueprintOutput::Floats(v) = self.run_forward(
                BlueprintInput::Tokens(&tokens[off..off + len]),
                start_pos + off,
                mode,
                false,
            )? {
                if !collect_all {
                    return Ok(v);
                }
                out.extend_from_slice(&v);
            }
            off += len;
        }
        Ok(out)
    }

    fn validate_span_len(&self, len: usize, start_pos: usize) -> Result<()> {
        if len == 0 {
            return Err(ModelKitError::InvalidInput(
                "input span must not be empty".into(),
            ));
        }
        let end_pos = start_pos
            .checked_add(len)
            .ok_or_else(|| ModelKitError::InvalidInput("start_pos + len overflowed".into()))?;
        if end_pos > self.kv_cache.max_seq_len() {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: end_pos,
                capacity: self.kv_cache.max_seq_len(),
            });
        }
        Ok(())
    }

    fn forward_tokens(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        match self.run_forward(
            BlueprintInput::Tokens(tokens),
            start_pos,
            BlueprintReadout::LastLogits,
            false,
        )? {
            BlueprintOutput::Floats(v) => Ok(v),
            _ => Err(ModelKitError::InvalidConfig(
                "unexpected logits readout".to_owned(),
            )),
        }
    }

    fn run_forward(
        &mut self,
        input: BlueprintInput<'_>,
        start_pos: usize,
        readout: BlueprintReadout,
        bidirectional: bool,
    ) -> Result<BlueprintOutput> {
        self.run_forward_ext(input, start_pos, None, readout, bidirectional)
    }

    fn run_forward_ext(
        &mut self,
        input: BlueprintInput<'_>,
        start_pos: usize,
        mrope: Option<(&[i32], MRoPeSectionSpec)>,
        readout: BlueprintReadout,
        bidirectional: bool,
    ) -> Result<BlueprintOutput> {
        let active_lora = self.lora_overlay.as_deref().or(self.model.lora.as_deref());
        let rope_offset = if mrope.is_some() {
            0
        } else {
            self.rope_pos_offset
        };
        match &self.model.exec {
            BlueprintExecMode::Gpu(ops) => {
                let scratch = self.scratch.as_mut().ok_or_else(|| {
                    ModelKitError::InvalidConfig("GPU scratch arena not initialized".to_owned())
                })?;
                forward_gpu(
                    self.model.dev.as_ref(),
                    ops,
                    &self.model.blueprint,
                    &self.model.weights,
                    active_lora,
                    &mut self.kv_cache,
                    &mut self.step_graph,
                    scratch,
                    input,
                    start_pos,
                    rope_offset,
                    mrope,
                    readout,
                    bidirectional,
                )
            }
            BlueprintExecMode::Cpu => forward_cpu(
                self.model.dev.as_ref(),
                &self.model.blueprint,
                &self.model.weights,
                active_lora,
                &mut self.kv_cache,
                input,
                start_pos,
                rope_offset,
                mrope,
                readout,
                bidirectional,
            ),
        }
    }
}
