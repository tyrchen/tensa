//! Declarative zero-boilerplate CausalLM engine (`DecoderBlueprint`, `BlueprintDecoderModel<B>`,
//! `BlueprintSession<B>`) compiling Hugging Face `config.json` for `llama`, `mistral`, `qwen2`,
//! `qwen3`, `qwen3_moe`, `mixtral`, `glm4`/`chatglm`, and `gemma2`/`gemma3`/`gemma4` onto shared
//! `tensa-ops` kernels + [`UnifiedKvCache<B>`] + [`DecodeStepGraph<B>`] + [`SamplerConfig`] with
//! zero custom shaders.
#![forbid(unsafe_code)]

mod batch;
mod batch_exec;
mod batch_types;
mod cpu_exec;
mod exec;
mod gguf_spec;
mod gpu_ops;
mod kv_exec;
mod lora;
mod scratch;
mod session;
mod spec;
mod weights;

use std::{fmt, path::Path, sync::Arc};

pub use batch::BlueprintContinuousBatchEngine;
pub use batch_types::{
    BlueprintBatchConfig, BlueprintBatchFinishReason, BlueprintBatchFinished, BlueprintBatchPrompt,
    BlueprintBatchRequest, BlueprintBatchStats, MAX_BLUEPRINT_BATCH_SEQS,
};
pub use gpu_ops::BlueprintOpsBackend;
use half::bf16;
pub use lora::{BlueprintLoraOverlay, BlueprintLoraTarget};
pub use session::BlueprintSession;
pub use spec::{
    ChannelMixerSpec, DecoderBlueprint, DecoderFamily, LayerBlueprint, MoeRouterSpec, NormSpec,
    PosEncodingSpec, TokenMixerSpec,
};
use tensa_core::{Backend, DeviceKind};
use tensa_ops::LoadTimeQuantBits;

use self::{gpu_ops::BlueprintGpuOps, weights::BlueprintWeights};
use crate::{
    error::{ModelKitError, Result},
    kv_cache::KvQuantMode,
    sampler::SamplerConfig,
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

pub(crate) type VisualSplice<'a, B> = (&'a <B as Backend>::Buffer, &'a [(usize, usize, usize)]);

pub(crate) enum BlueprintOutput {
    None,
    Floats(Vec<f32>),
    Tokens(Vec<u32>),
}

pub(crate) enum BlueprintExecMode<B: Backend> {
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
    pub(crate) dev: Arc<B>,
    pub(crate) blueprint: DecoderBlueprint,
    pub(crate) weights: BlueprintWeights<B>,
    pub(crate) exec: BlueprintExecMode<B>,
    pub(crate) lora: Option<Arc<BlueprintLoraOverlay<B>>>,
    pub(crate) default_kv_mode: KvQuantMode,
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

    /// Looks up scaled token embeddings `[tokens.len(), hidden_size]` as host `bf16` values
    /// without transferring the full embedding table to the host.
    ///
    /// # Errors
    ///
    /// Propagates device read or dequantization errors.
    pub fn embed_tokens_bf16(&self, tokens: &[u32]) -> Result<Vec<bf16>> {
        let ops = match &self.exec {
            BlueprintExecMode::Gpu(ops) => Some(ops),
            BlueprintExecMode::Cpu => None,
        };
        gpu_ops::embed_tokens_bf16_fast(
            self.dev.as_ref(),
            ops,
            &self.blueprint,
            &self.weights,
            tokens,
        )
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
