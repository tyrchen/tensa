//! Declarative backend-generic bidirectional transformer encoder (`BidirectionalEncoder<B>`)
//! supporting Hugging Face `xlm-roberta` (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`), `roberta`,
//! `bert` (BGE-v1.5 / E5 / MiniLM), and `modernbert` (ModernBERT / Jina-v3) with zero custom
//! shaders (`tensa-ops` only).
#![forbid(unsafe_code)]

mod config;
mod cpu_exec;
mod exec;
mod weights;

use std::{
    fmt,
    path::Path,
    sync::{Arc, Mutex},
};

pub use config::{
    CrossEncoderScore, EncoderArchitecture, EncoderAttentionKind, EncoderConfig,
    EncoderLayerConfig, EncoderMlpSpec, EncoderNormPlacement, EncoderNormSpec,
    EncoderPosEncodingSpec, PoolingMode, sigmoid,
};
use tensa_core::{Backend, DeviceKind};
use tensa_ops::LoadTimeQuantBits;

use self::{
    cpu_exec::{eval_classifier_head, forward_hidden_cpu, pool_and_normalize},
    exec::{EncoderGpuOps, EncoderScratch, forward_hidden_gpu},
    weights::EncoderWeights,
};
use crate::{
    error::{ModelKitError, Result},
    weight_loader::ModelWeightLoader,
};

enum EncoderExecState<B: Backend> {
    Gpu {
        ops: EncoderGpuOps<B>,
        scratch: Mutex<EncoderScratch<B>>,
    },
    Cpu,
}

impl<B: Backend> fmt::Debug for EncoderExecState<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gpu { .. } => f.write_str("EncoderExecState::Gpu"),
            Self::Cpu => f.write_str("EncoderExecState::Cpu"),
        }
    }
}

/// Declarative bidirectional transformer encoder (`BERT` / `RoBERTa` / `XLM-RoBERTa` / `BGE-M3` /
/// `BGE-Reranker-v2-m3` / `ModernBERT` / `Jina-v3`) running natively on Apple Metal, NVIDIA CUDA,
/// or CPU via `tensa-ops` with zero custom shaders.
pub struct BidirectionalEncoder<B: Backend> {
    dev: Arc<B>,
    config: EncoderConfig,
    weights: EncoderWeights<B>,
    exec: EncoderExecState<B>,
}

impl<B: Backend> fmt::Debug for BidirectionalEncoder<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BidirectionalEncoder")
            .field("device", &self.dev.device_name())
            .field("architecture", &self.config.architecture)
            .field("layers", &self.config.num_hidden_layers)
            .field("hidden_size", &self.config.hidden_size)
            .field("has_classifier_head", &self.has_classifier_head())
            .field("exec", &self.exec)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BidirectionalEncoder<B> {
    /// Loads a bidirectional encoder from `dir` using an optional pre-loaded `tensa-ops` kernel
    /// library (`None` selects the safe CPU reference execution path for `DeviceKind::Cpu`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if `config.json` or weights fail validation, or if GPU kernel
    /// resolution / allocation fails.
    pub fn load_from_dir_with_library(
        dev: Arc<B>,
        lib: Option<&B::Library>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        let config = EncoderConfig::from_dir(dir)?;
        let loader =
            ModelWeightLoader::open_auto(Arc::clone(&dev), dir)?.with_default_quant(default_quant);
        let weights = EncoderWeights::load(&loader, &config, default_quant)?;
        let exec = match lib {
            Some(library) => {
                let ops = EncoderGpuOps::from_library(dev.as_ref(), library)?;
                let scratch = EncoderScratch::allocate(dev.as_ref(), &config, 128)?;
                EncoderExecState::Gpu {
                    ops,
                    scratch: Mutex::new(scratch),
                }
            }
            None => {
                if dev.caps().kind != DeviceKind::Cpu {
                    return Err(ModelKitError::InvalidConfig(
                        "GPU backend requires a loaded tensa-ops kernel library; call \
                         BidirectionalEncoder::load_from_dir or pass Some(lib)"
                            .to_owned(),
                    ));
                }
                EncoderExecState::Cpu
            }
        };
        Ok(Self {
            dev,
            config,
            weights,
            exec,
        })
    }

    /// Loads a bidirectional encoder from `dir` onto any backend implementing
    /// [`crate::encoder::EncoderOpsBackend`] (`MetalContext`, `CudaContext`, or CPU via
    /// [`Self::load_from_dir_with_library`]).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on config, weight, library, or allocation failures.
    pub fn load_from_dir(dev: Arc<B>, dir: &Path, default_quant: LoadTimeQuantBits) -> Result<Self>
    where
        B: EncoderOpsBackend,
    {
        B::load_encoder(dev, dir, default_quant)
    }

    /// Borrows the parsed [`EncoderConfig`].
    #[must_use]
    pub const fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// Borrows the compute backend device.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Total device/host weight memory footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.weights.memory_bytes
    }

    /// Returns `true` when the loaded checkpoint includes a cross-encoder classification head
    /// (e.g. `BAAI/bge-reranker-v2-m3`).
    #[must_use]
    pub const fn has_classifier_head(&self) -> bool {
        self.weights.classifier_head.is_some()
    }

    /// Runs the full bidirectional encoder and returns flattened `[token_ids.len(), hidden_size]`
    /// FP32 contextual token hidden states.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on empty input or sequence lengths exceeding
    /// `max_position_embeddings`, or propagates compute errors.
    pub fn encode_hidden_states(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(ModelKitError::InvalidInput(
                "token_ids must not be empty".to_owned(),
            ));
        }
        if token_ids.len() > self.config.max_position_embeddings {
            return Err(ModelKitError::InvalidInput(format!(
                "token_ids length ({}) exceeds max_position_embeddings ({})",
                token_ids.len(),
                self.config.max_position_embeddings
            )));
        }
        match &self.exec {
            EncoderExecState::Gpu { ops, scratch } => {
                let mut guard = scratch.lock().map_err(|_| {
                    ModelKitError::InvalidInput("encoder scratch mutex poisoned".to_owned())
                })?;
                forward_hidden_gpu(
                    self.dev.as_ref(),
                    ops,
                    &self.config,
                    &self.weights,
                    &mut guard,
                    token_ids,
                )
            }
            EncoderExecState::Cpu => {
                forward_hidden_cpu(self.dev.as_ref(), &self.config, &self.weights, token_ids)
            }
        }
    }

    /// Encodes `token_ids` into a dense `[hidden_size]` FP32 embedding vector using `pooling`
    /// (`Cls`, `Mean`, or `LastToken`) and optional L2 normalization.
    ///
    /// # Errors
    ///
    /// Propagates input validation or forward-pass errors.
    pub fn encode_embeddings(
        &self,
        token_ids: &[u32],
        pooling: PoolingMode,
        l2_normalize: bool,
    ) -> Result<Vec<f32>> {
        let hidden = self.encode_hidden_states(token_ids)?;
        pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.config.hidden_size,
            pooling,
            l2_normalize,
        )
    }

    /// Scores a cross-encoder `(query, document)` token sequence (e.g. `BAAI/bge-reranker-v2-m3`)
    /// returning both the raw unnormalized classification logit and its logistic sigmoid score.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if the checkpoint has no classification head, or
    /// propagates forward-pass errors.
    pub fn score_cross_encoder_detailed(&self, token_ids: &[u32]) -> Result<CrossEncoderScore> {
        let head = self.weights.classifier_head.as_ref().ok_or_else(|| {
            ModelKitError::InvalidConfig(
                "checkpoint does not contain a cross-encoder classification head".to_owned(),
            )
        })?;
        let hidden = self.encode_hidden_states(token_ids)?;
        let pooled = pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.config.hidden_size,
            self.config.default_pooling,
            false,
        )?;
        eval_classifier_head(head, &pooled)
    }

    /// Scores a cross-encoder token sequence and returns its raw classification logit (apply
    /// [`sigmoid`] or call [`Self::score_cross_encoder_detailed`] for the `[0, 1]` probability).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if the checkpoint has no classification head, or
    /// propagates forward-pass errors.
    pub fn score_cross_encoder(&self, token_ids: &[u32]) -> Result<f32> {
        self.score_cross_encoder_detailed(token_ids)
            .map(|s| s.raw_logit)
    }
}

/// Backend extension resolving the shared `tensa-ops` kernel library for
/// [`BidirectionalEncoder::load_from_dir`].
pub trait EncoderOpsBackend: Backend {
    /// Loads a [`BidirectionalEncoder<Self>`] from `dir`.
    ///
    /// # Errors
    ///
    /// Propagates library loading, config parsing, or weight loading errors.
    fn load_encoder(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BidirectionalEncoder<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl EncoderOpsBackend for tensa_metal::MetalContext {
    fn load_encoder(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BidirectionalEncoder<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BidirectionalEncoder::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            default_quant,
        )
    }
}

#[cfg(feature = "cuda")]
impl EncoderOpsBackend for tensa_cuda::CudaContext {
    fn load_encoder(
        dev: Arc<Self>,
        dir: &Path,
        default_quant: LoadTimeQuantBits,
    ) -> Result<BidirectionalEncoder<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev))?;
        BidirectionalEncoder::load_from_dir_with_library(
            dev,
            Some(lib.library()),
            dir,
            default_quant,
        )
    }
}
