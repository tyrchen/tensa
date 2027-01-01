//! Declarative bidirectional encoder embeddings backend (`BiEncoderEmbedBackend`,
//! `BiEncoderEmbedLoader`, `BiEncoderEmbedPlugin`) powered by
//! [`tensa_model_kit::BidirectionalEncoder`] for `BAAI/bge-m3`, `xlm-roberta`, `roberta`,
//! `bert`, and `modernbert` checkpoints.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use tensa::ops::LoadTimeQuantBits;
use tensa_embedding_gemma2::{EmbedInput, EmbedOptions};
use tensa_model_kit::{BidirectionalEncoder, PoolingMode};
use tensa_runtime::{
    LoadedModel, ModelDescriptor, ModelLoader, Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    host::{HostError, RegistrationMode},
    plugin::{CapabilityPlugin, PluginContext, PluginRegistration},
};

use super::{
    EMBED_CAPABILITIES, Qwen3EmbedModel, TextEmbedBackend, TextEmbedBatch, build_embed_v1_router,
};

/// Resolves the Hugging Face hub cache root using the same precedence as `tensa pull`:
/// `HF_HUB_CACHE` > `$HF_HOME/hub` > `$HOME/.cache/huggingface/hub`.
pub(crate) fn resolve_hf_hub_cache_dir(
    hf_hub_cache: Option<std::ffi::OsString>,
    hf_home: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    hf_hub_cache
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            hf_home
                .filter(|v| !v.is_empty())
                .map(|p| PathBuf::from(p).join("hub"))
        })
        .or_else(|| {
            home.filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })
}

/// Resolves the newest cached Hugging Face snapshot for `repo_id`.
#[allow(clippy::disallowed_methods)]
pub(crate) fn find_cached_embed_snapshot(repo_id: &str) -> Option<PathBuf> {
    let hub = resolve_hf_hub_cache_dir(
        std::env::var_os("HF_HUB_CACHE"),
        std::env::var_os("HF_HOME"),
        std::env::var_os("HOME"),
    )?;
    let snapshots = hub
        .join(format!("models--{}", repo_id.replace('/', "--")))
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_complete_embed_dir(p))
        .collect();
    dirs.sort();
    dirs.pop()
}

/// Returns `true` when `dir` holds a complete Hugging Face embedding checkpoint.
pub(crate) fn is_complete_embed_dir(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join("config.json").is_file()
        && dir.join("tokenizer.json").is_file()
        && (dir.join("model.safetensors").is_file()
            || dir.join("model.safetensors.index.json").is_file())
}

const MIB: u64 = 1024 * 1024;

/// Default model ID advertised for declarative bi-encoder checkpoints (e.g. `BAAI/bge-m3`).
pub const DEFAULT_BI_ENCODER_MODEL_ID: &str = "bge-m3";
/// Official Hugging Face repository for `BAAI/bge-m3`.
pub const BGE_M3_HF_REPO: &str = "BAAI/bge-m3";

/// Truncates `vec` to optional Matryoshka `dimensions` and optionally applies L2 normalization.
pub(crate) fn postprocess_bi_encoder_vector(
    mut vec: Vec<f32>,
    dimensions: Option<usize>,
    normalize: bool,
) -> Result<Vec<f32>, String> {
    if let Some(dim) = dimensions {
        if dim == 0 || dim > vec.len() {
            return Err(format!(
                "`dimensions` ({dim}) must be in 1..={} for this bi-encoder",
                vec.len()
            ));
        }
        vec.truncate(dim);
    }
    if normalize {
        let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            #[allow(clippy::cast_possible_truncation)]
            let inv = (1.0 / norm) as f32;
            for v in &mut vec {
                *v *= inv;
            }
        }
    }
    Ok(vec)
}

/// GPU-resident bidirectional encoder embedding backend (`XLM-RoBERTa` / `BGE-M3` / `BERT` /
/// `ModernBERT`) implementing [`TextEmbedBackend`] for `POST /v1/embeddings`.
#[derive(Debug)]
pub struct BiEncoderEmbedBackend {
    tokenizer: tokenizers::Tokenizer,
    encoder: Arc<BidirectionalEncoder<tensa::DefaultBackend>>,
    pooling: PoolingMode,
    memory_bytes: u64,
}

impl BiEncoderEmbedBackend {
    /// Wraps an already-loaded [`BidirectionalEncoder`] and Hugging Face [`tokenizers::Tokenizer`].
    #[must_use]
    pub fn new(
        tokenizer: tokenizers::Tokenizer,
        encoder: Arc<BidirectionalEncoder<tensa::DefaultBackend>>,
        pooling: Option<PoolingMode>,
    ) -> Self {
        let pooling = pooling.unwrap_or(encoder.config().default_pooling);
        let memory_bytes = u64::try_from(encoder.memory_bytes()).unwrap_or(u64::MAX);
        Self {
            tokenizer,
            encoder,
            pooling,
            memory_bytes,
        }
    }

    fn format_text(text: &str, opts: &EmbedOptions) -> String {
        let with_title = match opts
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(title) => format!("title: {title} | text: {text}"),
            None => text.to_owned(),
        };
        match opts
            .task
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(task) => format!("{task}: {with_title}"),
            None => with_title,
        }
    }
}

impl TextEmbedBackend for BiEncoderEmbedBackend {
    fn embed_batch(
        &self,
        inputs: &[EmbedInput],
        opts: &EmbedOptions,
    ) -> Result<TextEmbedBatch, String> {
        let max_len = self.encoder.config().max_position_embeddings;
        let mut embeddings = Vec::with_capacity(inputs.len());
        let mut prompt_tokens = 0_usize;

        for item in inputs {
            let ids: Vec<u32> = match item {
                EmbedInput::Text(text) => {
                    let formatted = Self::format_text(text, opts);
                    let enc = self
                        .tokenizer
                        .encode(formatted, true)
                        .map_err(|e| format!("bi-encoder tokenization failed: {e}"))?;
                    let raw = enc.get_ids();
                    if raw.is_empty() {
                        return Err("tokenized input produced 0 tokens".to_owned());
                    }
                    raw[..raw.len().min(max_len)].to_vec()
                }
                EmbedInput::Tokens(raw) => {
                    if raw.is_empty() {
                        return Err("token input must not be empty".to_owned());
                    }
                    raw[..raw.len().min(max_len)].to_vec()
                }
                EmbedInput::Multimodal(_) => {
                    return Err(
                        "bi-encoder embedding backend supports text and token inputs only"
                            .to_owned(),
                    );
                }
            };
            prompt_tokens = prompt_tokens.saturating_add(ids.len());
            let raw_vec = self
                .encoder
                .encode_embeddings(&ids, self.pooling, false)
                .map_err(|e| format!("bi-encoder forward failed: {e}"))?;
            embeddings.push(postprocess_bi_encoder_vector(
                raw_vec,
                opts.dimensions,
                opts.normalize,
            )?);
        }

        Ok(TextEmbedBatch {
            embeddings,
            prompt_tokens,
        })
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        let cfg = self.encoder.config();
        BTreeMap::from([
            ("engine".to_owned(), "tensa-model-kit-encoder".to_owned()),
            ("model_type".to_owned(), cfg.model_type.clone()),
            ("hidden_size".to_owned(), cfg.hidden_size.to_string()),
            ("pooling".to_owned(), format!("{:?}", self.pooling)),
        ])
    }
}

/// On-demand [`ModelLoader`] for bidirectional encoder checkpoints (`BAAI/bge-m3`, `xlm-roberta`,
/// `roberta`, `bert`, `modernbert`) sharing the host GPU backend.
#[derive(Debug)]
pub struct BiEncoderEmbedLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    pooling: Option<PoolingMode>,
    default_quant: LoadTimeQuantBits,
}

impl BiEncoderEmbedLoader {
    /// Creates a new on-demand bidirectional encoder loader.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        pooling: Option<PoolingMode>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            pooling,
            default_quant: LoadTimeQuantBits::None,
        }
    }

    /// Overrides load-time quantization policy for dense linear projections.
    #[must_use]
    pub const fn with_default_quant(mut self, quant: LoadTimeQuantBits) -> Self {
        self.default_quant = quant;
        self
    }
}

impl ModelLoader for BiEncoderEmbedLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let load_err = |reason: String| RuntimeError::LoadFailed {
            id: desc.id.clone(),
            reason,
        };
        let tok_path = self.model_dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| load_err(format!("failed to load {}: {e}", tok_path.display())))?;
        let encoder = BidirectionalEncoder::load_from_dir(
            Arc::clone(&self.backend),
            &self.model_dir,
            self.default_quant,
        )
        .map_err(|e| load_err(e.to_string()))?;
        let engine: Arc<dyn TextEmbedBackend> = Arc::new(BiEncoderEmbedBackend::new(
            tokenizer,
            Arc::new(encoder),
            self.pooling,
        ));
        Ok(Box::new(Qwen3EmbedModel::with_gpu_backend(
            desc.id.clone(),
            engine,
            Arc::clone(&self.backend),
        )))
    }
}

/// Open-Closed [`CapabilityPlugin`] registering a declarative bi-encoder checkpoint (e.g.
/// `BAAI/bge-m3`, `ModernBERT`) and mounting `POST /v1/embeddings`.
#[derive(Debug)]
pub struct BiEncoderEmbedPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
    pooling: Option<PoolingMode>,
}

impl BiEncoderEmbedPlugin {
    /// Creates a new declarative bi-encoder embeddings plugin.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: Option<PathBuf>,
        model_id: String,
        pooling: Option<PoolingMode>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            model_id,
            pooling,
        }
    }

    pub(crate) fn register_with(
        &self,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        let resolved_dir = self
            .model_dir
            .clone()
            .or_else(|| find_cached_embed_snapshot(BGE_M3_HF_REPO));

        let default_model_id = if let Some(dir) = resolved_dir {
            let loader = Arc::new(BiEncoderEmbedLoader::new(
                Arc::clone(&self.backend),
                dir.clone(),
                self.pooling,
            ));
            crate::adapters::insert_model(
                ctx.models,
                ModelDescriptor {
                    id: self.model_id.clone(),
                    family: "bi-encoder".to_owned(),
                    capabilities: EMBED_CAPABILITIES.to_vec(),
                    estimated_bytes: 1200 * MIB,
                    source_path: Some(dir),
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                loader,
            )?;
            Some(self.model_id.clone())
        } else {
            None
        };

        Ok(PluginRegistration {
            registered_models: default_model_id.iter().cloned().collect(),
            advertised_capabilities: if default_model_id.is_some() {
                vec!["embed".to_owned()]
            } else {
                Vec::new()
            },
            v1_router: (mode != RegistrationMode::Additional).then(|| {
                build_embed_v1_router(
                    ctx.models.clone(),
                    default_model_id,
                    ctx.default_keep_alive_s,
                )
            }),
            ..PluginRegistration::default()
        })
    }
}

impl CapabilityPlugin for BiEncoderEmbedPlugin {
    fn name(&self) -> &'static str {
        "bi-encoder-embed"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        self.register_with(ctx, RegistrationMode::Serve)
            .map(Some)
            .map_err(|err| err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::postprocess_bi_encoder_vector;

    #[test]
    fn test_postprocess_bi_encoder_vector_truncates_and_normalizes() {
        let out = postprocess_bi_encoder_vector(vec![3.0, 4.0, 12.0], Some(2), true).expect("ok");
        assert_eq!(out.len(), 2);
        assert!((out[0] - 0.6).abs() < 1e-5);
        assert!((out[1] - 0.8).abs() < 1e-5);

        let raw = postprocess_bi_encoder_vector(vec![3.0, 4.0], None, false).expect("raw");
        assert_eq!(raw, vec![3.0, 4.0]);

        assert!(postprocess_bi_encoder_vector(vec![1.0, 2.0], Some(0), true).is_err());
        assert!(postprocess_bi_encoder_vector(vec![1.0, 2.0], Some(3), true).is_err());
    }
}
