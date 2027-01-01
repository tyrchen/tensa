//! Offline classification and adapters for specialized `Qwen3-Embedding-*` and
//! `Qwen3-Reranker-*` checkpoints (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

use std::path::Path;
#[cfg(feature = "rerank")]
use std::path::PathBuf;
#[cfg(all(feature = "embed", feature = "rerank"))]
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use tensa_server::host::{has_complete_safetensors, is_populated_file, read_small_file};
#[cfg(feature = "rerank")]
use tensa_server::{
    PluginContext,
    host::{
        AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, ModelAdapter,
        RegistrationMode,
    },
};

use super::MinimalCheckpointConfig;

/// Offline classification for specialized `Qwen3` encoder and cross-encoder checkpoints
/// (`clade:RFC-176`, `clade:DES-604`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Qwen3SpecializedKind {
    /// Dense text embedding checkpoint (`Qwen3-Embedding-0.6B` / `4B` / `8B`).
    Embedding,
    /// Pairwise document reranker checkpoint (`Qwen3-Reranker-0.6B` / `4B` / `8B`).
    Reranker,
}

fn normalize_repo_name(canonical_id: &str) -> String {
    canonical_id
        .rsplit("--")
        .next()
        .unwrap_or(canonical_id)
        .to_ascii_lowercase()
        .replace(['-', '_', '.'], "")
}

pub(crate) fn classify_qwen3_specialized_from_config(
    canonical_id: &str,
    dir: &Path,
    cfg: &MinimalCheckpointConfig,
) -> Option<Qwen3SpecializedKind> {
    let is_qwen3 = cfg.model_type.as_deref() == Some("qwen3")
        || cfg.architectures.iter().any(|a| a.starts_with("Qwen3"));
    if !is_qwen3 {
        return None;
    }
    let name = normalize_repo_name(canonical_id);
    if name.contains("qwen3reranker") {
        return Some(Qwen3SpecializedKind::Reranker);
    }
    if name.contains("qwen3embedding") {
        return Some(Qwen3SpecializedKind::Embedding);
    }
    if cfg
        .architectures
        .iter()
        .any(|a| a == "Qwen3ForSequenceClassification")
    {
        return Some(Qwen3SpecializedKind::Reranker);
    }
    if cfg.is_causal == Some(false) || is_populated_file(&dir.join("modules.json")) {
        return Some(Qwen3SpecializedKind::Embedding);
    }
    None
}

/// Offline detector classifying complete `Qwen3-Embedding-*` and `Qwen3-Reranker-*` checkpoints
/// without loading any weight payloads (`clade:RFC-176`, `clade:DES-604`).
#[must_use]
pub fn detect_qwen3_specialized(canonical_id: &str, dir: &Path) -> Option<Qwen3SpecializedKind> {
    if !is_populated_file(&dir.join("config.json"))
        || !is_populated_file(&dir.join("tokenizer.json"))
        || !has_complete_safetensors(dir)
    {
        return None;
    }
    let cfg_bytes = read_small_file(&dir.join("config.json"), 1 << 20)?;
    let cfg: MinimalCheckpointConfig = serde_json::from_slice(&cfg_bytes).ok()?;
    classify_qwen3_specialized_from_config(canonical_id, dir, &cfg)
}

/// Default KV cache capacity per `Qwen3-Embedding` sequence.
#[cfg(all(feature = "embed", feature = "rerank"))]
pub const DEFAULT_QWEN3_EMBED_MAX_KV_SLOTS: usize = 8192;

/// GPU-resident `Qwen3-Embedding` backend built on [`tensa_qwen3::Qwen3Embedder`]
/// (`clade:DES-604`).
#[cfg(all(feature = "embed", feature = "rerank"))]
#[derive(Debug)]
pub struct Qwen3EmbedderBackend {
    tokenizer: tokenizers::Tokenizer,
    embedder: Mutex<tensa_qwen3::Qwen3Embedder<tensa::DefaultBackend>>,
    memory_bytes: u64,
    max_kv_slots: usize,
    eos_token_id: Option<u32>,
}

#[cfg(all(feature = "embed", feature = "rerank"))]
impl crate::embed::TextEmbedBackend for Qwen3EmbedderBackend {
    fn embed_batch(
        &self,
        inputs: &[tensa_embedding_gemma2::EmbedInput],
        opts: &tensa_embedding_gemma2::EmbedOptions,
    ) -> Result<crate::embed::TextEmbedBatch, String> {
        use tensa_embedding_gemma2::EmbedInput;
        use tensa_qwen3::{Qwen3EmbedOptions, Qwen3Pooling, format_qwen3_embed_instruction};

        let mut tokenized = Vec::with_capacity(inputs.len());
        let mut prompt_tokens = 0_usize;
        for item in inputs {
            let mut ids = match item {
                EmbedInput::Text(text) => {
                    let body = match opts
                        .title
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        Some(title) => format!("title: {title} | text: {text}"),
                        None => text.clone(),
                    };
                    let formatted = match opts
                        .task
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        Some(inst) => format_qwen3_embed_instruction(inst, &body),
                        None => body,
                    };
                    self.tokenizer
                        .encode(formatted, false)
                        .map(|enc| enc.get_ids().to_vec())
                        .map_err(|e| format!("qwen3-embedding tokenization failed: {e}"))?
                }
                EmbedInput::Tokens(raw_ids) => {
                    if raw_ids.len() > self.max_kv_slots {
                        return Err(format!(
                            "token input length {} exceeds max_kv_slots {}",
                            raw_ids.len(),
                            self.max_kv_slots
                        ));
                    }
                    raw_ids.clone()
                }
                EmbedInput::Multimodal(_) => {
                    return Err(
                        "Qwen3-Embedding models only support text or token-ID inputs".to_owned(),
                    );
                }
            };
            if let Some(eos) = self.eos_token_id
                && ids.last().copied() != Some(eos)
            {
                let max_prefix = self.max_kv_slots.saturating_sub(1);
                if ids.len() > max_prefix {
                    ids.truncate(max_prefix);
                }
                ids.push(eos);
            } else if ids.len() > self.max_kv_slots {
                ids.truncate(self.max_kv_slots);
            }
            if ids.is_empty() {
                return Err("tokenized embedding input must not be empty".to_owned());
            }
            prompt_tokens = prompt_tokens.saturating_add(ids.len());
            tokenized.push(ids);
        }

        let q3_opts = Qwen3EmbedOptions {
            pooling: Qwen3Pooling::LastToken,
            dimensions: opts.dimensions,
            normalize: opts.normalize,
            instruction: opts.task.clone(),
        };
        let mut guard = self
            .embedder
            .lock()
            .map_err(|_| "qwen3 embedder mutex poisoned".to_owned())?;
        let mut embeddings = Vec::with_capacity(tokenized.len());
        for ids in &tokenized {
            let vec = guard
                .embed_tokens(ids, &q3_opts)
                .map_err(|e| format!("qwen3 embedder forward failed: {e}"))?;
            embeddings.push(vec);
        }
        Ok(crate::embed::TextEmbedBatch {
            embeddings,
            prompt_tokens,
        })
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("engine".to_owned(), "tensa-qwen3".to_owned()),
            ("max_kv_slots".to_owned(), self.max_kv_slots.to_string()),
        ])
    }
}

/// On-demand [`tensa_runtime::ModelLoader`] for `Qwen3-Embedding-*` checkpoints sharing the host
/// GPU (`clade:DES-604`).
#[cfg(all(feature = "embed", feature = "rerank"))]
#[derive(Debug)]
pub struct Qwen3EmbedLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_kv_slots: usize,
}

#[cfg(all(feature = "embed", feature = "rerank"))]
impl Qwen3EmbedLoader {
    /// Creates a new on-demand `Qwen3-Embedding` loader.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_kv_slots: usize,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_kv_slots,
        }
    }
}

#[cfg(all(feature = "embed", feature = "rerank"))]
impl tensa_runtime::ModelLoader for Qwen3EmbedLoader {
    fn load(
        &self,
        desc: &tensa_runtime::ModelDescriptor,
    ) -> tensa_runtime::Result<Box<dyn tensa_runtime::LoadedModel>> {
        let load_err = |reason: String| tensa_runtime::RuntimeError::LoadFailed {
            id: desc.id.clone(),
            reason,
        };
        let tok_path = self.model_dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| load_err(format!("failed to load {}: {e}", tok_path.display())))?;
        let eos_token_id = tokenizer
            .token_to_id("<|endoftext|>")
            .or_else(|| tokenizer.token_to_id("<|im_end|>"));

        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let causal = tensa_qwen3::CausalQwen3::load_with_metal_context(
            Arc::clone(&self.backend),
            &self.model_dir,
            self.max_kv_slots,
        )
        .map_err(|e| load_err(e.to_string()))?;

        #[cfg(feature = "cuda")]
        let causal = tensa_qwen3::CausalQwen3::load_with_cuda_context(
            Arc::clone(&self.backend),
            &self.model_dir,
            self.max_kv_slots,
        )
        .map_err(|e| load_err(e.to_string()))?;

        let memory_bytes = u64::try_from(causal.weight_bytes()).unwrap_or(u64::MAX);
        let max_kv_slots = causal.max_kv_slots();
        let embedder = tensa_qwen3::Qwen3Embedder::from_causal(causal);
        let engine = Arc::new(Qwen3EmbedderBackend {
            tokenizer,
            embedder: Mutex::new(embedder),
            memory_bytes,
            max_kv_slots,
            eos_token_id,
        });
        Ok(Box::new(crate::embed::Qwen3EmbedModel::with_gpu_backend(
            desc.id.clone(),
            engine,
            Arc::clone(&self.backend),
        )))
    }
}

#[cfg(feature = "rerank")]
#[derive(Debug)]
pub(crate) struct Qwen3SpecializedAdapter {
    id: String,
    dir: PathBuf,
    kind: Qwen3SpecializedKind,
}

#[cfg(feature = "rerank")]
impl Qwen3SpecializedAdapter {
    pub(crate) fn new(id: &str, dir: &Path, kind: Qwen3SpecializedKind) -> Self {
        Self {
            id: id.to_owned(),
            dir: dir.to_path_buf(),
            kind,
        }
    }
}

#[cfg(feature = "rerank")]
impl ModelAdapter for Qwen3SpecializedAdapter {
    fn id(&self) -> Option<&str> {
        Some(&self.id)
    }
    fn family(&self) -> Option<&str> {
        Some(match self.kind {
            Qwen3SpecializedKind::Embedding => "qwen3-embedding",
            Qwen3SpecializedKind::Reranker => "qwen3-reranker",
        })
    }
    fn path(&self) -> Option<&Path> {
        Some(&self.dir)
    }
    fn capability_group(&self) -> Option<CapabilityGroup> {
        let slug = match self.kind {
            Qwen3SpecializedKind::Embedding => CapabilityGroup::EMBED,
            Qwen3SpecializedKind::Reranker => "rerank",
        };
        CapabilityGroup::new(slug).ok()
    }
    fn mounts_shared_extension_router(&self) -> bool {
        true
    }
    fn validate(&self) -> Result<(), HostError> {
        if is_populated_file(&self.dir.join("config.json"))
            && is_populated_file(&self.dir.join("tokenizer.json"))
            && has_complete_safetensors(&self.dir)
        {
            Ok(())
        } else {
            Err(HostError::InvalidConfiguration(format!(
                "incomplete {:?} checkpoint in {}",
                self.kind,
                self.dir.display()
            )))
        }
    }
    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let ttl_s = ctx.default_keep_alive.as_secs().max(1);
        match self.kind {
            Qwen3SpecializedKind::Embedding => {
                #[cfg(feature = "embed")]
                {
                    let loader = Arc::new(Qwen3EmbedLoader::new(
                        ctx.backend.device(),
                        self.dir.clone(),
                        DEFAULT_QWEN3_EMBED_MAX_KV_SLOTS,
                    ));
                    tensa_server::kit::insert_model(
                        ctx.models,
                        tensa_runtime::ModelDescriptor {
                            id: self.id.clone(),
                            family: "qwen3-embedding".to_owned(),
                            capabilities: vec![tensa_runtime::ModelCapability::Embed],
                            estimated_bytes: 700 * 1024 * 1024,
                            source_path: Some(self.dir.clone()),
                            default_keep_alive_s: Some(ttl_s),
                        },
                        loader,
                    )?;
                    let mut out = AdapterRegistration::default();
                    out.registered_models = vec![self.id.clone()];
                    out.advertised_capabilities = vec!["embed".to_owned()];
                    if ctx.mode != RegistrationMode::Additional {
                        out.v1_router = Some(crate::embed::build_embed_v1_router(
                            ctx.models.clone(),
                            Some(self.id.clone()),
                            ttl_s,
                        ));
                    }
                    Ok(out)
                }
                #[cfg(not(feature = "embed"))]
                {
                    let _ = ttl_s;
                    Err(HostError::InvalidConfiguration(
                        "qwen3-embedding requires the `embed` feature".to_owned(),
                    ))
                }
            }
            Qwen3SpecializedKind::Reranker => {
                let mut state_clone = ctx.server_state.clone();
                let mut pctx = PluginContext {
                    models: ctx.models,
                    server_state: &mut state_clone,
                    data_dir: ctx.data_dir,
                    default_keep_alive_s: ttl_s,
                };
                let reg = crate::rerank::RerankPlugin::new(
                    ctx.backend.device(),
                    Some(self.dir.clone()),
                    self.id.clone(),
                )
                .register_with(&mut pctx, ctx.mode)?;
                let mut out = AdapterRegistration::default();
                out.registered_models = reg.registered_models;
                out.advertised_capabilities = reg.advertised_capabilities;
                out.preload_models = reg.preload_models;
                out.v1_router = reg.v1_router;
                out.root_router = reg.root_router;
                out.studio_panels = reg.studio_panels;
                out.max_body_bytes = reg.max_body_bytes;
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]
mod tests {
    use tensa_server::host::Family;

    use super::*;
    use crate::detectors::detect_family;
    #[cfg(feature = "rerank")]
    use crate::detectors::hf_cache;

    fn write_qwen3_fixture(dir: &Path, cfg_json: &str, with_modules_json: bool) {
        std::fs::write(dir.join("config.json"), cfg_json).expect("config.json");
        std::fs::write(dir.join("tokenizer.json"), "{}").expect("tokenizer.json");
        std::fs::write(dir.join("model.safetensors"), b"weights").expect("weights");
        if with_modules_json {
            std::fs::write(dir.join("modules.json"), "[]").expect("modules.json");
        }
    }

    #[test]
    fn test_should_detect_qwen3_embedding_and_reranker_without_misclassifying_causal_lm() {
        for (id, cfg_json, with_mod, expected_spec, expected_fam) in [
            (
                "Qwen--Qwen3-Embedding-0.6B",
                r#"{"model_type":"qwen3"}"#,
                false,
                Some(Qwen3SpecializedKind::Embedding),
                None,
            ),
            (
                "custom--my-encoder",
                r#"{"model_type":"qwen3"}"#,
                true,
                Some(Qwen3SpecializedKind::Embedding),
                None,
            ),
            (
                "Qwen--Qwen3-Reranker-0.6B",
                r#"{"model_type":"qwen3"}"#,
                false,
                Some(Qwen3SpecializedKind::Reranker),
                None,
            ),
            (
                "custom--scorer",
                r#"{"model_type":"qwen3","architectures":["Qwen3ForSequenceClassification"]}"#,
                false,
                Some(Qwen3SpecializedKind::Reranker),
                None,
            ),
            (
                "Qwen--Qwen3-0.6B",
                r#"{"model_type":"qwen3"}"#,
                false,
                None,
                Some(Family::CausalLm),
            ),
        ] {
            let dir = tempfile::tempdir().expect("dir");
            write_qwen3_fixture(dir.path(), cfg_json, with_mod);
            assert_eq!(
                detect_qwen3_specialized(id, dir.path()),
                expected_spec,
                "id={id}"
            );
            assert_eq!(detect_family(id, dir.path()), expected_fam, "id={id}");
        }

        let inc_dir = tempfile::tempdir().expect("inc dir");
        std::fs::write(
            inc_dir.path().join("config.json"),
            r#"{"model_type":"qwen3"}"#,
        )
        .expect("cfg");
        assert_eq!(
            detect_qwen3_specialized("Qwen--Qwen3-Reranker-0.6B", inc_dir.path()),
            None
        );
    }

    #[cfg(feature = "rerank")]
    #[test]
    fn test_should_discover_qwen3_reranker_and_embedding_via_hf_cache() {
        use tensa_server::host::ModelDiscovery;

        let root = tempfile::tempdir().expect("hub root");
        let rr_snap = root
            .path()
            .join("models--Qwen--Qwen3-Reranker-0.6B/snapshots/rev1");
        std::fs::create_dir_all(&rr_snap).expect("mkdir rr");
        write_qwen3_fixture(&rr_snap, r#"{"model_type":"qwen3"}"#, false);

        let emb_snap = root
            .path()
            .join("models--Qwen--Qwen3-Embedding-0.6B/snapshots/rev1");
        std::fs::create_dir_all(&emb_snap).expect("mkdir emb");
        write_qwen3_fixture(&emb_snap, r#"{"model_type":"qwen3"}"#, true);

        let found = hf_cache(root.path()).discover().expect("discover");
        assert!(
            found
                .iter()
                .any(|s| s.id() == Some("Qwen--Qwen3-Reranker-0.6B")
                    && s.family() == Some("qwen3-reranker")),
            "expected Qwen3-Reranker in {found:?}"
        );
        #[cfg(feature = "embed")]
        assert!(
            found
                .iter()
                .any(|s| s.id() == Some("Qwen--Qwen3-Embedding-0.6B")
                    && s.family() == Some("qwen3-embedding")),
            "expected Qwen3-Embedding in {found:?}"
        );
    }
}
