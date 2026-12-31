//! Shared Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) causal & multimodal GPU backbone
//! (`clade:DES-479`, `clade:RFC-137`).
//!
//! Provides:
//! - Bounded-scratch $O(N)$ chunked GEMM prefill (`PREFILL_CHUNK_SIZE = 512`) writing directly into
//!   persistent [`KvCache`] (with exact last-token slicing ahead of KV-shared layers for ~2×
//!   prefill speedup on E2B/E4B)
//! - Zero-copy ring-buffered causal decode with fused norms, fused quantized GeGLU, 2-pass Split-KV
//!   FlashDecoding, fused `lm_head_argmax` (greedy), and 65,536-bin GPU BF16 histogram top-k/top-p
//!   sampling
//! - External embedding prefill (`prefill_embeds`) and `KvCache::truncate` compatibility for
//!   `clade:RFC-137` streaming audio duplex

mod decode;
mod layers;
mod prefill;
mod scratch;

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use tensa_core::{Backend, SafetensorsRepo};
use tokenizers::Tokenizer;

pub use self::scratch::RopeCache;
pub(crate) use self::scratch::{BackboneScratch, ChunkScratch, ReadoutScratch};
use crate::{
    config::{Gemma4ModelConfig, LayerAttentionType},
    error::{Gemma4Error, Result},
    kernels::{Gemma4Backend, Gemma4Kernels},
    kv_cache::KvCache,
    vision::VisionTower,
    weights::{BaseQuantMode, Gemma4Weights},
};

/// Chunk size for bounded-scratch $O(N)$ GEMM prefill.
pub const PREFILL_CHUNK_SIZE: usize = 512;

const INITIAL_ROPE_CACHE_POS: usize = 4096;

/// Options controlling how [`Gemma4Backbone`] loads weights onto GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct LoadOptions {
    /// Requested storage precision for BF16 checkpoints (ignored for pre-quantized MLX weights).
    pub quant_mode: BaseQuantMode,
    /// Load `vision_tower` + `embed_vision` when present in `config.json`.
    pub load_vision: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            quant_mode: BaseQuantMode::Bf16,
            load_vision: true,
        }
    }
}

/// GPU sampling configuration for one decode step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Sampling temperature (`<= 0.0` selects fused greedy argmax).
    pub temperature: f32,
    /// Nucleus top-p cutoff in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-k cutoff (`0` disables top-k truncation).
    pub top_k: u32,
    /// Uniform random draw in `[0.0, 1.0)` used when `temperature > 0.0`.
    pub draw: f32,
}

impl SamplingParams {
    /// Deterministic greedy argmax sampling.
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            draw: 0.0,
        }
    }
}

/// Shared GPU-resident Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) backbone powering both
/// `gemma4-rs` chat/multimodal generation and `clade:RFC-137` streaming duplex.
pub struct Gemma4Backbone<B: Backend> {
    pub(crate) dev: Arc<B>,
    pub(crate) config: Gemma4ModelConfig,
    pub(crate) kernels: Gemma4Kernels<B>,
    tokenizer: Tokenizer,
    pub(crate) weights: Gemma4Weights<B>,
    vision: Option<VisionTower<B>>,
    pub(crate) sl_source_layer: Option<usize>,
    pub(crate) fl_source_layer: Option<usize>,
    memory_bytes: usize,
    _residency: B::Residency,
    pub(crate) scratch: Mutex<BackboneScratch<B>>,
}

impl<B: Backend> std::fmt::Debug for Gemma4Backbone<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4Backbone")
            .field("layers", &self.weights.layers.len())
            .field("hidden_size", &self.config.text.hidden_size)
            .field(
                "sliding_window",
                &self.config.text.effective_sliding_window(),
            )
            .field("has_vision", &self.vision.is_some())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Gemma4Backend> Gemma4Backbone<B> {
    /// Loads a Gemma 4 Dense checkpoint directory onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] if config, tokenizer, weights, or GPU kernels fail to load.
    pub fn load(dev: Arc<B>, model_dir: &Path, options: LoadOptions) -> Result<Self> {
        let config = Gemma4ModelConfig::load_from_dir(model_dir)?;
        let kernels = Gemma4Kernels::load(dev.as_ref())?;
        let loader = tensa_model_kit::ModelWeightLoader::open(Arc::clone(&dev), model_dir)?;
        let repo = loader.repo();
        let raw_bytes = repo.total_payload_bytes();
        let estimated_weight_bytes = match options.quant_mode {
            BaseQuantMode::Q4 { .. } => raw_bytes.saturating_mul(35) / 100,
            BaseQuantMode::Q8 { .. } => raw_bytes.saturating_mul(60) / 100,
            BaseQuantMode::Bf16 => raw_bytes,
        };
        let _load_reservation =
            SafetensorsRepo::preflight_bytes(dev.as_ref(), estimated_weight_bytes, "gemma4")?;

        let mut tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?;
        tokenizer.set_encode_special_tokens(true);

        let weights = Gemma4Weights::load(dev.as_ref(), repo, &config, options.quant_mode)?;
        let vision = if options.load_vision {
            if let Some(vcfg) = &config.vision {
                if repo.contains("model.vision_tower.patch_embedder.input_proj.weight")
                    || repo.contains("vision_tower.patch_embedder.input_proj.weight")
                {
                    Some(VisionTower::load(
                        dev.as_ref(),
                        repo,
                        vcfg,
                        config.text.hidden_size,
                    )?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let tc = &config.text;
        let sl_source_layer = tc.kv_source_layer_for(LayerAttentionType::SlidingAttention);
        let fl_source_layer = tc.kv_source_layer_for(LayerAttentionType::FullAttention);

        let mut memory_bytes = weights.memory_bytes();
        if let Some(vis) = &vision {
            memory_bytes += vis.memory_bytes();
        }

        let mut resident: Vec<&B::Buffer> = Vec::with_capacity(weights.layers.len() * 16 + 32);
        weights.collect_buffers(&mut resident);
        if let Some(vis) = &vision {
            vis.collect_weight_buffers(&mut resident);
        }
        let residency = dev.wire_buffers(&resident)?;

        let rope = RopeCache::allocate(dev.as_ref(), tc, INITIAL_ROPE_CACHE_POS)?;
        let chunk = ChunkScratch::allocate(dev.as_ref(), tc, PREFILL_CHUNK_SIZE)?;
        let readout = ReadoutScratch::allocate(dev.as_ref(), tc.hidden_size)?;

        Ok(Self {
            dev,
            config,
            kernels,
            tokenizer,
            weights,
            vision,
            sl_source_layer,
            fl_source_layer,
            memory_bytes,
            _residency: residency,
            scratch: Mutex::new(BackboneScratch {
                rope,
                chunk,
                readout,
                batch_readout: None,
                vision: None,
            }),
        })
    }

    /// Returns the underlying GPU device handle.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Returns the parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &Gemma4ModelConfig {
        &self.config
    }

    /// Returns the compiled Gemma 4 GPU kernels.
    #[must_use]
    pub const fn kernels(&self) -> &Gemma4Kernels<B> {
        &self.kernels
    }

    /// Returns the loaded HuggingFace tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Returns the GPU-resident text decoder weights.
    #[must_use]
    pub const fn weights(&self) -> &Gemma4Weights<B> {
        &self.weights
    }

    /// Returns the loaded vision tower, if any.
    #[must_use]
    pub const fn vision(&self) -> Option<&VisionTower<B>> {
        self.vision.as_ref()
    }

    /// Returns `true` if the vision tower is loaded and ready for image inputs.
    #[must_use]
    pub const fn supports_images(&self) -> bool {
        self.vision.is_some()
    }

    /// Resident GPU weight footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Allocates a new persistent causal [`KvCache`] compatible with this model.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid bounds or GPU allocation failure.
    pub fn allocate_kv_cache(
        &self,
        init_full_cap: usize,
        max_seq_len: usize,
    ) -> Result<KvCache<B>> {
        KvCache::allocate(
            self.dev.as_ref(),
            &self.config.text,
            init_full_cap,
            max_seq_len,
        )
    }
}
