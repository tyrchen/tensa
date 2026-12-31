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
#![forbid(unsafe_code)]

pub mod diffusion;
pub mod error;
pub mod hub;
pub mod hybrid_decoder;
pub mod kv_cache;
pub mod runtime;
pub mod sampler;
pub mod state_cache;
pub mod transformer;
pub mod weight_loader;

pub use diffusion::{
    ConditioningEmbeddings, DiTConfig, DiffusionGuidanceConfig, FlowMatchConfig,
    FlowMatchEulerScheduler, InProcessConditioner, add_noise, apply_cfg, apply_exp_time_shift,
    apply_time_shift, build_2d_patch_positions, build_3d_video_positions, compute_flux_time_shift,
    try_build_2d_patch_positions, try_build_3d_video_positions,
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
pub use kv_cache::{KvCacheConfig, KvCacheSnapshot, KvDType, KvLayerLayout, UnifiedKvCache};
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
pub use weight_loader::{ModelWeightLoader, WeightLoaderRef, WeightSource};
