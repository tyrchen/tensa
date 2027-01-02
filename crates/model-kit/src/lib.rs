//! Backend-generic model-building toolkit for Tensa (`B: tensa_core::Backend`).
//!
//! `tensa-model-kit` consolidates the high-leverage building blocks shared across autoregressive
//! and multimodal inference engines so new model crates stay concise and zero-boilerplate:
//! - [`sampler`]: deterministic SplitMix64 sampling (`SamplerConfig`, `SamplingRng`,
//!   `sample_next_token`, `apply_repetition_penalty`, greedy / temperature / top-k / top-p / min-p
//!   with NaN-safe guards and exact lowest-ID tie-breaking).
//! - [`weight_loader`]: typed `ModelWeightLoader<B>` wrapping [`tensa_core::SafetensorsRepo`] and
//!   [`tensa_ops::SharedLinearWeight`] with exact shape & byte-size validation and automatic Marlin
//!   Q4/Q8 repacking.
//! - [`kv_cache`]: `UnifiedKvCache<B>` supporting `Full` and `SlidingWindow` layouts, fixed-address
//!   [`tensa_ops::DevicePosTable`] integration, $O(1)$ speculative rollback via `truncate`, and GPU
//!   D2D `snapshot`/`restore` for prefix caching.
//! - [`transformer`]: composable `TransformerBlockConfig` and `AutoregressiveDecodeSession<B>`
//!   unifying `UnifiedKvCache<B>`, [`tensa_ops::DecodeStepGraph`], [`tensa_ops::speculative`], and
//!   [`sampler::SamplerConfig`].
//! - [`hub`]: shared local/cached Hugging Face snapshot and weight-shard resolution helpers on top
//!   of [`tensa_hub`] and [`tensa_core::CheckpointRoot`].
//! - [`runtime`]: shared backend-generic GPU runtime context, tier, residency, scratch-arena, and
//!   `BackendError` classification helpers.
//! - [`diffusion`]: Flow-Matching Euler scheduler (dynamic resolution shifting, CFG + rescale, I2I
//!   noise injection), [`DiTConfig`], [`InProcessConditioner`], and 2D/3D rotary grid builders.
//! - [`encoder`]: Declarative bidirectional transformer encoder ([`BidirectionalEncoder<B>`])
//!   supporting Hugging Face `xlm-roberta` (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`), `roberta`,
//!   `bert`, and `modernbert` / Jina-v3 with zero custom shaders.
//! - [`blueprint`]: Data-driven declarative CausalLM blueprint ([`DecoderBlueprint`],
//!   [`BlueprintDecoderModel<B>`], [`BlueprintSession<B>`]) compiling `llama`, `mistral`, `qwen2`,
//!   `qwen3`, `qwen3_moe`, `mixtral`, `glm4`, and `gemma2`/`gemma3`/`gemma4` onto shared
//!   `tensa-ops` kernels + [`UnifiedKvCache<B>`] + [`tensa_ops::DecodeStepGraph`] with zero custom
//!   shaders.
#![forbid(unsafe_code)]

pub mod blueprint;
pub(crate) mod cpu_ref;
pub mod diffusion;
pub mod encoder;
pub mod error;
pub mod hub;
pub mod hybrid_decoder;
pub mod kv_cache;
pub mod runtime;
pub mod sampler;
pub mod state_cache;
pub mod transformer;
pub mod vision;
pub mod weight_loader;

pub use blueprint::{
    BlueprintBatchConfig, BlueprintBatchFinishReason, BlueprintBatchFinished, BlueprintBatchPrompt,
    BlueprintBatchRequest, BlueprintBatchStats, BlueprintContinuousBatchEngine,
    BlueprintDecoderModel, BlueprintLoraOverlay, BlueprintLoraTarget, BlueprintOpsBackend,
    BlueprintSession, ChannelMixerSpec, DecoderBlueprint, DecoderFamily, LayerBlueprint,
    MAX_BLUEPRINT_BATCH_SEQS, MoeRouterSpec, NormSpec, PosEncodingSpec, TokenMixerSpec,
};
pub use diffusion::{
    ConditioningEmbeddings, DiTConfig, DiffusionGuidanceConfig, FlowMatchConfig,
    FlowMatchEulerScheduler, InProcessConditioner, add_noise, apply_cfg, apply_exp_time_shift,
    apply_time_shift, build_2d_patch_positions, build_3d_video_positions, compute_flux_time_shift,
    try_build_2d_patch_positions, try_build_3d_video_positions,
};
pub use encoder::{
    BidirectionalEncoder, CrossEncoderScore, EncoderArchitecture, EncoderAttentionKind,
    EncoderConfig, EncoderLayerConfig, EncoderMlpSpec, EncoderNormPlacement, EncoderNormSpec,
    EncoderOpsBackend, EncoderPosEncodingSpec, PoolingMode, sigmoid,
};
pub use error::{ModelKitError, Result};
pub use hub::{
    discover_gguf_shards, ensure_exact_files_model, ensure_sharded_model,
    ensure_sharded_model_blocking, find_local_model_dir, is_companion_gguf_filename,
    is_gguf_checkpoint_path, resolve_required_file, resolve_weight_shards,
};
pub use hybrid_decoder::{
    HybridDecodeStep, HybridDecoderConfig, HybridDecoderEngine, HybridDecoderSession,
    HybridGenerateOutcome, HybridLayerKind, HybridModelRunner, HybridPrefixSnapshot, HybridStepFn,
    MoeLayerMetadata,
};
pub use kv_cache::{
    KvCacheConfig, KvCacheSnapshot, KvDType, KvLayerLayout, KvQuantMode, UnifiedKvCache,
};
#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
pub use runtime::{
    ActiveBackendResidencySet, ActiveBatch, ActiveBuffer, ActiveBufferSlice, ActiveDeviceContext,
    ActiveInflightBatch, ActiveKernel, ActiveLibrary, ActiveModelRuntime, ActiveResidencySet,
    ActiveScratchArena, GpuScratchArena, ModelGpuRuntime, ModelGpuRuntimeWithBf16,
    with_autoreleasepool,
};
pub use runtime::{
    BackendErrorClass, BackendRuntime, PodElement, RuntimeTier, classify_backend_error,
    selected_metallib_bytes,
};
pub use sampler::{
    SamplerConfig, SamplingRng, apply_repetition_penalty,
    apply_window_frequency_repetition_penalty, argmax_logits, sample_from_distribution,
    sample_next_token, sample_next_token_lenient, truncated_candidates, truncated_distribution,
    truncated_distribution_lenient,
};
pub use state_cache::{
    KvLayerState, KvLayerStateMut, KvLayerView, MlaLayerState, MlaLayerStateMut, MlaLayerView,
    SparseKvLayerState, SparseKvLayerStateMut, SparseKvLayerView, SsmLayerState, SsmLayerStateMut,
    SsmLayerView, StateCacheConfig, StateCacheSnapshot, StateLayerLayout, UnifiedStateCache,
};
pub use transformer::{
    AutoregressiveDecodeSession, DecodeStepOutcome, MlpActivation, NormPlacement,
    SessionPrefixSnapshot, TransformerBlockConfig,
};
pub use vision::{
    BlueprintVlmModel, DEFAULT_VLM_MAX_IMAGE_BYTES, DEFAULT_VLM_MAX_IMAGES,
    DEFAULT_VLM_MAX_PIXELS_PER_IMAGE, DEFAULT_VLM_MAX_TOTAL_IMAGE_BYTES, ImagePreprocessor,
    ImagePreprocessorConfig, PixtralVitTower, PreparedVlmInputs, PreprocessedImages,
    PreprocessedNchwImage, QwenNaViTTower, RawImage, ResizeFilter, ResizeMode, Siglip2Tower,
    VisionArchitecture, VisionEmbeddings, VisionMlpKind, VisionNormKind, VisionOpsBackend,
    VisionProjector, VisionProjectorActivation, VisionProjectorKind, VisionTower,
    VisionTowerConfig, VlmInputLimits, VlmOpsBackend, smart_resize,
};
pub use weight_loader::{ModelWeightLoader, WeightLoaderRef, WeightSource};
