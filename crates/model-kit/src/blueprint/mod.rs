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
mod lora;
mod scratch;
mod spec;
mod weights;

use std::{fmt, path::Path, sync::Arc};

pub use lora::{BlueprintLoraOverlay, BlueprintLoraTarget};
pub use spec::{
    ChannelMixerSpec, DecoderBlueprint, DecoderFamily, LayerBlueprint, MoeRouterSpec, NormSpec,
    PosEncodingSpec, TokenMixerSpec,
};
use tensa_core::{Backend, DeviceKind};
use tensa_ops::{DecodeStepGraph, DecodeStepGraphStats, LoadTimeQuantBits};

use self::{
    cpu_exec::forward_cpu, exec::forward_gpu, gpu_ops::BlueprintGpuOps, scratch::BlueprintScratch,
    weights::BlueprintWeights,
};
use crate::{
    error::{ModelKitError, Result},
    kv_cache::UnifiedKvCache,
    sampler::{SamplerConfig, SamplingRng, sample_next_token},
    weight_loader::ModelWeightLoader,
};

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
        })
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
        BlueprintSession::new(Arc::clone(self), max_seq_len, sampler_config)
    }
}

/// Stateful autoregressive prefill & decode session for [`BlueprintDecoderModel<B>`].
///
/// Combines [`UnifiedKvCache<B>`], [`DecodeStepGraph<B>`], pre-allocated [`BlueprintScratch<B>`],
/// and deterministic [`SamplerConfig`] / [`SamplingRng`] with zero hot-path allocations.
pub struct BlueprintSession<B: Backend> {
    model: Arc<BlueprintDecoderModel<B>>,
    kv_cache: UnifiedKvCache<B>,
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
        sampler_config.validate()?;
        let kv_cfg = model.blueprint.kv_cache_config(max_seq_len);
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
            step_graph,
            scratch,
            lora_overlay: None,
            sampler_config,
            sampler_rng,
            history: Vec::new(),
            generated: Vec::new(),
        })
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
        self.step_graph.invalidate();
        self.sampler_rng = SamplingRng::new(self.sampler_config.seed);
        self.history.clear();
        self.generated.clear();
        Ok(())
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

    fn forward_tokens(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        let active_lora = self.lora_overlay.as_deref().or(self.model.lora.as_deref());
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
                    tokens,
                    start_pos,
                )
            }
            BlueprintExecMode::Cpu => forward_cpu(
                self.model.dev.as_ref(),
                &self.model.blueprint,
                &self.model.weights,
                active_lora,
                &mut self.kv_cache,
                tokens,
                start_pos,
            ),
        }
    }
}

/// Backend extension resolving the shared `tensa-ops` kernel library for
/// [`BlueprintDecoderModel::load_from_dir`].
pub trait BlueprintOpsBackend: Backend {
    /// Loads a [`BlueprintDecoderModel<Self>`] from `dir`.
    ///
    /// # Errors
    ///
    /// Propagates library loading, config parsing, or weight loading errors.
    fn load_blueprint_decoder(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BlueprintDecoderModel<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl BlueprintOpsBackend for tensa_metal::MetalContext {
    fn load_blueprint_decoder(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BlueprintDecoderModel<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BlueprintDecoderModel::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            default_quant,
        )
    }
}

#[cfg(feature = "cuda")]
impl BlueprintOpsBackend for tensa_cuda::CudaContext {
    fn load_blueprint_decoder(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BlueprintDecoderModel<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BlueprintDecoderModel::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            default_quant,
        )
    }
}
