//! Built-in offline Hugging Face Hub [`CheckpointDetector`] implementations for all model
//! families including `Qwen3-Embedding-*` and `Qwen3-Reranker-*` (`clade:RFC-157`,
//! `clade:DES-522`, `clade:DES-604`).

#[cfg(all(feature = "embed", feature = "rerank"))]
use std::{collections::BTreeMap, sync::Mutex};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use serde::Deserialize;
use tensa_core::{CheckpointRoot, FileName, GgufRepo};
use tensa_server::host::{
    CheckpointDetector, Family, HfCache, ModelSpec, has_complete_safetensors, is_populated_file,
    read_small_file, valid_tree_depth,
};
#[cfg(feature = "rerank")]
use tensa_server::{
    PluginContext,
    host::{
        AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, ModelAdapter,
        RegistrationMode,
    },
};

/// Offline classification for specialized `Qwen3` encoder and cross-encoder checkpoints
/// (`clade:RFC-176`, `clade:DES-604`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Qwen3SpecializedKind {
    /// Dense text embedding checkpoint (`Qwen3-Embedding-0.6B` / `4B` / `8B`).
    Embedding,
    /// Pairwise document reranker checkpoint (`Qwen3-Reranker-0.6B` / `4B` / `8B`).
    Reranker,
}

#[derive(Deserialize)]
struct MinimalCheckpointConfig {
    model_type: Option<String>,
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    is_causal: Option<bool>,
}

fn normalize_repo_name(canonical_id: &str) -> String {
    canonical_id
        .rsplit("--")
        .next()
        .unwrap_or(canonical_id)
        .to_ascii_lowercase()
        .replace(['-', '_', '.'], "")
}

fn classify_qwen3_specialized_from_config(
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

/// Core files required by `tensa_ace_music::core::ModelManifest::load` regardless of LM precision.
pub(crate) const ACE_MUSIC_BASE_FILES: &[&str] = &[
    "config.json",
    "decoder/config.json",
    "decoder/weights.safetensors",
    "dit/config.json",
    "dit/tokenizer/tokenizer.json",
    "dit/weights.safetensors",
];

/// Files required by `tensa_ace_music::core::ModelManifest::load` and pipeline tokenizer loading.
pub const ACE_MUSIC_REQUIRED_FILES: &[&str] = &[
    "config.json",
    "decoder/config.json",
    "decoder/weights.safetensors",
    "dit/config.json",
    "dit/tokenizer/tokenizer.json",
    "dit/weights.safetensors",
    "lm/loop/config.json",
    "lm/loop/weights.safetensors",
    "lm/model.safetensors",
    "lm/tokenizer.json",
];

pub(crate) fn has_ace_music_lm(has: impl Fn(&str) -> bool) -> bool {
    ["lm", "lm-mlx-4bit"].into_iter().any(|dir| {
        has(&format!("{dir}/loop/config.json"))
            && has(&format!("{dir}/loop/weights.safetensors"))
            && has(&format!("{dir}/model.safetensors"))
            && has(&format!("{dir}/tokenizer.json"))
    })
}

/// Files required by `tensa_groova::ResolvedCheckpoint::load` (`clade:RFC-174`).
pub const GROOVA_MUSIC_REQUIRED_FILES: &[&str] = &[
    "config.json",
    "groova/config.json",
    "groova/model.safetensors",
    "groova/tokenizer.json",
    "groova/tokenizer_config.json",
    "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
    "msvae/model.safetensors",
];

/// Creates an [`HfCache`] pre-wired with all compiled built-in family detectors.
#[must_use]
pub fn hf_cache(root: impl Into<std::path::PathBuf>) -> HfCache {
    HfCache::new(root).with_detectors(all_detectors())
}

/// Returns the ordered list of all built-in [`CheckpointDetector`]s.
#[must_use]
pub fn all_detectors() -> Vec<Arc<dyn CheckpointDetector>> {
    let mut detectors: Vec<Arc<dyn CheckpointDetector>> = [
        Family::Gemma4,
        Family::Inkling2,
        Family::Nemotron,
        Family::Qwen4,
        Family::CohereAsr,
        Family::VoxCpm,
        Family::IndexTts,
        Family::CosyVoice3,
        Family::F5Tts,
        Family::AceMusic,
        Family::GroovaMusic,
        Family::Ltx,
        Family::Wan,
        Family::MovieRoll,
        Family::FluxSchnell,
        Family::UnlimitedSvg,
        Family::FishAtd,
        Family::FishThinker,
        Family::Llada3Live,
        Family::StrandsDecider,
        Family::EmbeddingGemma2,
    ]
    .into_iter()
    .map(|family| Arc::new(BuiltinFamilyDetector { family }) as Arc<dyn CheckpointDetector>)
    .collect();
    // Match specialized Qwen3 Embedding / Reranker checkpoints before generic CausalLm.
    detectors.push(Arc::new(Qwen3SpecializedDetector {
        kind: Qwen3SpecializedKind::Embedding,
    }));
    detectors.push(Arc::new(Qwen3SpecializedDetector {
        kind: Qwen3SpecializedKind::Reranker,
    }));
    detectors.push(Arc::new(BuiltinFamilyDetector {
        family: Family::CausalLm,
    }));
    detectors
}

#[derive(Debug)]
struct Qwen3SpecializedDetector {
    kind: Qwen3SpecializedKind,
}

impl CheckpointDetector for Qwen3SpecializedDetector {
    fn family_slug(&self) -> &'static str {
        match self.kind {
            Qwen3SpecializedKind::Embedding => "qwen3-embedding",
            Qwen3SpecializedKind::Reranker => "qwen3-reranker",
        }
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        if detect_qwen3_specialized(canonical_id, dir) != Some(self.kind) {
            return None;
        }
        let _ = (canonical_id, dir);
        match self.kind {
            Qwen3SpecializedKind::Embedding => {
                #[cfg(all(feature = "embed", feature = "rerank"))]
                {
                    Some(Qwen3SpecializedAdapter::new(canonical_id, dir, self.kind).into())
                }
                #[cfg(not(all(feature = "embed", feature = "rerank")))]
                {
                    None
                }
            }
            Qwen3SpecializedKind::Reranker => {
                #[cfg(feature = "rerank")]
                {
                    Some(Qwen3SpecializedAdapter::new(canonical_id, dir, self.kind).into())
                }
                #[cfg(not(feature = "rerank"))]
                {
                    None
                }
            }
        }
    }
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
struct Qwen3SpecializedAdapter {
    id: String,
    dir: PathBuf,
    kind: Qwen3SpecializedKind,
}

#[cfg(feature = "rerank")]
impl Qwen3SpecializedAdapter {
    fn new(id: &str, dir: &Path, kind: Qwen3SpecializedKind) -> Self {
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

#[derive(Debug)]
struct BuiltinFamilyDetector {
    family: Family,
}

impl CheckpointDetector for BuiltinFamilyDetector {
    fn family_slug(&self) -> &'static str {
        self.family.slug()
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        let detected = detect_family(canonical_id, dir)?;
        if detected != self.family {
            return None;
        }
        let spec = family_spec(self.family, canonical_id, dir)?;
        if !family_complete(self.family, dir) {
            return None;
        }
        Some(spec)
    }
}

fn detect_family(id: &str, dir: &Path) -> Option<Family> {
    #[derive(Deserialize)]
    struct Config {
        model_type: Option<String>,
    }
    let name = id
        .rsplit("--")
        .next()?
        .to_ascii_lowercase()
        .replace(['-', '_', '.'], "");
    for (prefix, family) in [
        ("strandsdecider", Family::StrandsDecider),
        ("embeddinggemma2", Family::EmbeddingGemma2),
        ("realtime1miniatd", Family::FishAtd),
        ("realtime1minithinker", Family::FishThinker),
        ("llada30live", Family::Llada3Live),
        ("llada3live", Family::Llada3Live),
        ("coheretranscribe", Family::CohereAsr),
        ("voxcpm", Family::VoxCpm),
        ("indextts", Family::IndexTts),
        ("funcosyvoice3", Family::CosyVoice3),
        ("cosyvoice3", Family::CosyVoice3),
        ("f5tts", Family::F5Tts),
        ("acemusic", Family::AceMusic),
        ("groovamusic", Family::GroovaMusic),
        ("ltx", Family::Ltx),
        ("wan22", Family::Wan),
        ("movieroll", Family::MovieRoll),
        ("flux1schnell", Family::FluxSchnell),
        ("unlimitedsvg", Family::UnlimitedSvg),
    ] {
        if name.starts_with(prefix) {
            return Some(family);
        }
    }
    if let Some(thinker_cfg_bytes) = read_small_file(&dir.join("thinker/config.json"), 1 << 20)
        && let Ok(tcfg) = serde_json::from_slice::<Config>(&thinker_cfg_bytes)
        && tcfg.model_type.as_deref() == Some("llada3_live")
    {
        return Some(Family::Llada3Live);
    }
    if let Some(cfg_bytes) = read_small_file(&dir.join("config.json"), 1 << 20)
        && let Ok(config) = serde_json::from_slice::<MinimalCheckpointConfig>(&cfg_bytes)
    {
        if classify_qwen3_specialized_from_config(id, dir, &config).is_some() {
            return None;
        }
        let from_cfg = match config.model_type.as_deref() {
            Some("gemma4" | "gemma4_text") => Some(Family::Gemma4),
            Some("inkling2_loop" | "inkling2_loop_text") => Some(Family::Inkling2),
            Some("nemotron_h") => Some(Family::Nemotron),
            Some("qwen4" | "qwen4_moe" | "qwen4_text") => Some(Family::Qwen4),
            Some("qwen2" | "qwen3" | "llama") => Some(Family::CausalLm),
            Some("cosyvoice3") => Some(Family::CosyVoice3),
            Some("MovieRoll-16164-MMDiT") => Some(Family::MovieRoll),
            Some("groovamusic") => Some(Family::GroovaMusic),
            None if name.starts_with("nemotron") || name.starts_with("cascade3") => {
                Some(Family::Nemotron)
            }
            _ if name.starts_with("gemma4") => Some(Family::Gemma4),
            _ if name.starts_with("inkling2") => Some(Family::Inkling2),
            _ if name.starts_with("qwen4") => Some(Family::Qwen4),
            _ => None,
        };
        if from_cfg.is_some() {
            return from_cfg;
        }
    }
    if is_qwen4_gguf_dir(dir, false) {
        return Some(Family::Qwen4);
    }
    None
}

fn is_companion_gguf(filename: &str) -> bool {
    let low = filename.to_ascii_lowercase();
    low.ends_with(".gguf")
        && (low.starts_with("mmproj") || low.starts_with("dflash") || low.starts_with("mtp"))
}

/// Splits `Foo-00001-of-00002.gguf` into `Some(("Foo", 1, 2))`.
fn split_gguf_shard_stem(filename: &str) -> Option<(&str, u32, u32)> {
    let stem = filename
        .strip_suffix(".gguf")
        .or_else(|| filename.strip_suffix(".GGUF"))?;
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, idx_str) = before_of.rsplit_once('-')?;
    if idx_str.len() != 5 || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: u32 = idx_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if idx == 0 || total == 0 || idx > total {
        return None;
    }
    Some((prefix, idx, total))
}

#[allow(clippy::disallowed_methods)]
fn collect_main_gguf_shards(dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(root) = CheckpointRoot::open(dir) else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(root.root()) else {
        return Vec::new();
    };
    let mut names: Vec<FileName> = Vec::new();
    for entry in entries.flatten() {
        let os_name = entry.file_name();
        let Some(name_str) = os_name.to_str() else {
            continue;
        };
        if !name_str.to_ascii_lowercase().ends_with(".gguf") || is_companion_gguf(name_str) {
            continue;
        }
        if let Ok(fname) = FileName::parse(name_str) {
            names.push(fname);
        }
    }
    names.sort();
    let mut shards = Vec::with_capacity(names.len());
    for fname in names {
        if let Ok(Some(resolved)) = root.resolve_optional_file(&fname)
            && is_populated_file(&resolved)
        {
            shards.push((fname.as_str().to_owned(), resolved));
        }
    }
    shards
}

/// Lightweight header-only Qwen4 GGUF detector (`clade:RFC-176`, `clade:DES-603`): inspects only
/// the first main `.gguf` shard's metadata header (`general.architecture == "qwen4exp" | "qwen4"`)
/// with zero tensor payload reads.
fn is_qwen4_gguf_dir(dir: &Path, require_all_shards: bool) -> bool {
    let shards = collect_main_gguf_shards(dir);
    let Some((first_name, first_path)) = shards.first() else {
        return false;
    };
    if require_all_shards && let Some((prefix, _, total)) = split_gguf_shard_stem(first_name) {
        let present = shards
            .iter()
            .filter(|(name, _)| {
                split_gguf_shard_stem(name)
                    .is_some_and(|(pfx, idx, tot)| pfx == prefix && tot == total && idx <= total)
            })
            .count();
        if present != total as usize {
            return false;
        }
    }
    GgufRepo::open_file(first_path)
        .ok()
        .is_some_and(|repo| matches!(repo.architecture(), Some("qwen4exp" | "qwen4")))
}

fn family_spec(family: Family, id: &str, dir: &Path) -> Option<ModelSpec> {
    macro_rules! adapter {
        ($feature:literal, $ty:ident) => {{
            #[cfg(feature = $feature)]
            {
                Some(crate::$ty::new(id, dir).into())
            }
            #[cfg(not(feature = $feature))]
            {
                None
            }
        }};
    }
    let _ = (id, dir);
    match family {
        Family::Gemma4 => adapter!("gemma4", Gemma4),
        Family::Inkling2 => adapter!("inkling2", Inkling2),
        Family::Nemotron => adapter!("nemotron", Nemotron),
        Family::Qwen4 => adapter!("qwen4", Qwen4),
        Family::CohereAsr => adapter!("asr", CohereAsr),
        Family::VoxCpm => adapter!("tts", VoxCpm),
        Family::IndexTts => adapter!("indextts", IndexTts),
        Family::CosyVoice3 => adapter!("cosyvoice3", CosyVoice3),
        Family::F5Tts => adapter!("f5tts", F5Tts),
        Family::AceMusic => adapter!("music", AceMusic),
        Family::GroovaMusic => adapter!("music", GroovaMusic),
        Family::Ltx => adapter!("video", Ltx),
        Family::Wan => adapter!("video", Wan),
        Family::MovieRoll => adapter!("video", MovieRoll),
        Family::FluxSchnell => adapter!("image", FluxSchnell),
        Family::UnlimitedSvg => adapter!("svg", UnlimitedSvg),
        Family::FishAtd => adapter!("realtime", FishAtd),
        Family::FishThinker => adapter!("realtime", FishThinker),
        Family::Llada3Live => adapter!("llada3-live", Llada3Live),
        Family::StrandsDecider => adapter!("decide", StrandsDecider),
        Family::EmbeddingGemma2 => adapter!("embed", EmbeddingGemma2),
        Family::CausalLm => adapter!("train", CausalLm),
        _ => None,
    }
}

fn family_complete(family: Family, dir: &Path) -> bool {
    let has = |name: &str| is_populated_file(&dir.join(name));
    match family {
        Family::FishAtd => has("config.json") && has_complete_safetensors(dir),
        Family::StrandsDecider => {
            has("config.json")
                && has("decision_config.json")
                && has("readout.safetensors")
                && has_complete_safetensors(dir)
        }
        Family::Qwen4 => {
            (has("config.json") && has("tokenizer.json") && has_complete_safetensors(dir))
                || is_qwen4_gguf_dir(dir, true)
        }
        Family::Gemma4
        | Family::Inkling2
        | Family::Nemotron
        | Family::CohereAsr
        | Family::VoxCpm
        | Family::EmbeddingGemma2
        | Family::FishThinker
        | Family::CausalLm => {
            has("config.json") && has("tokenizer.json") && has_complete_safetensors(dir)
        }
        Family::AceMusic => ACE_MUSIC_BASE_FILES.iter().copied().all(&has) && has_ace_music_lm(has),
        Family::GroovaMusic => GROOVA_MUSIC_REQUIRED_FILES.iter().copied().all(&has),
        Family::FluxSchnell => has("flux1-schnell.safetensors") && has("ae.safetensors"),
        Family::UnlimitedSvg => {
            has("config.json") && has("tokenizer.json") && has("model-00001-of-000001.safetensors")
        }
        #[cfg(feature = "indextts")]
        Family::IndexTts => tensa_index_tts::core::models::REQUIRED_MODEL_FILES
            .into_iter()
            .chain([
                "raw/bigvgan.safetensors",
                "raw/campplus.safetensors",
                "raw/emo.safetensors",
                "raw/length_regulator.safetensors",
                "raw/semantic_codec.safetensors",
                "raw/semantic_model.safetensors",
            ])
            .all(has),
        #[cfg(not(feature = "indextts"))]
        Family::IndexTts => false,
        Family::CosyVoice3 => {
            has("config.json")
                && has("tokenizer.json")
                && (has("model.safetensors")
                    || (has("llm.safetensors")
                        && has("flow.safetensors")
                        && has("hift.safetensors")
                        && has("campplus.safetensors")
                        && has("speech_tokenizer_v3.safetensors")))
        }
        #[cfg(feature = "f5tts")]
        Family::F5Tts => {
            crate::f5tts::resolve_f5_checkpoint_files(dir).is_some()
                && crate::f5tts::resolve_vocos_file(None).is_some()
        }
        #[cfg(not(feature = "f5tts"))]
        Family::F5Tts => false,
        #[cfg(feature = "video")]
        Family::Ltx => {
            use tensa_ltx::pipeline::models::{DIT_DISTILLED_REL, GEMMA_REL, VIDEO_VAE_CONV_REL};
            [DIT_DISTILLED_REL, GEMMA_REL, VIDEO_VAE_CONV_REL]
                .into_iter()
                .all(has)
        }
        #[cfg(not(feature = "video"))]
        Family::Ltx => false,
        Family::Wan => valid_tree_depth(dir, 8).unwrap_or(false),
        Family::MovieRoll => {
            (has("config.json") && has("model.safetensors"))
                || [
                    "distilled/t2v-int8",
                    "distilled/i2v-int8",
                    "distilled/t2v",
                    "distilled/i2v",
                    "base",
                ]
                .into_iter()
                .any(|sub| {
                    has(&format!("{sub}/config.json")) && has(&format!("{sub}/model.safetensors"))
                })
        }
        Family::Llada3Live => {
            has("thinker/config.json")
                && has("talker/config.json")
                && has_complete_safetensors(&dir.join("thinker"))
                && has_complete_safetensors(&dir.join("talker"))
        }
        _ => false,
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
mod tests {
    use super::*;

    fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_minimal_gguf(arch: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes()); // v3
        out.extend_from_slice(&0_u64.to_le_bytes()); // 0 tensors (header-only)
        out.extend_from_slice(&1_u64.to_le_bytes()); // 1 KV
        push_gguf_str(&mut out, "general.architecture");
        out.extend_from_slice(&8_u32.to_le_bytes()); // string type
        push_gguf_str(&mut out, arch);
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out
    }

    #[test]
    fn test_should_detect_qwen4exp_and_qwen4_gguf_dirs_without_config_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("custom-model.gguf"),
            build_minimal_gguf("qwen4exp"),
        )
        .expect("write qwen4exp gguf");

        assert_eq!(
            detect_family("org--custom-gguf", dir.path()),
            Some(Family::Qwen4)
        );
        assert!(family_complete(Family::Qwen4, dir.path()));

        // Multi-shard qwen4 with companion mmproj sorting alphabetically before the main shard.
        let multi = tempfile::tempdir().expect("multi tempdir");
        std::fs::write(
            multi.path().join("mmproj-bf16.gguf"),
            build_minimal_gguf("clip"),
        )
        .expect("write mmproj");
        std::fs::write(
            multi.path().join("qwen4-ud-00001-of-00002.gguf"),
            build_minimal_gguf("qwen4"),
        )
        .expect("write shard 1");
        // Missing shard 2 -> detected as Qwen4, but not yet complete.
        assert_eq!(
            detect_family("unsloth--Qwen4-35B-A3B-GGUF", multi.path()),
            Some(Family::Qwen4)
        );
        assert!(!family_complete(Family::Qwen4, multi.path()));

        // Adding shard 2 completes the checkpoint.
        std::fs::write(
            multi.path().join("qwen4-ud-00002-of-00002.gguf"),
            build_minimal_gguf("qwen4"),
        )
        .expect("write shard 2");
        assert!(family_complete(Family::Qwen4, multi.path()));
    }

    #[test]
    fn test_should_reject_unrelated_gguf_arch_and_companion_only_dirs() {
        // Unrelated architecture ("llama") must NOT detect as Family::Qwen4, even if repo id hints
        // qwen4.
        let llama_dir = tempfile::tempdir().expect("llama tempdir");
        std::fs::write(
            llama_dir.path().join("model.gguf"),
            build_minimal_gguf("llama"),
        )
        .expect("write llama gguf");
        assert_eq!(
            detect_family("unsloth--Qwen4-fake-GGUF", llama_dir.path()),
            None
        );
        assert!(!family_complete(Family::Qwen4, llama_dir.path()));

        // Companion-only directory (only mmproj / dflash / mtp) must NOT detect as Family::Qwen4.
        let comp_dir = tempfile::tempdir().expect("comp tempdir");
        std::fs::write(
            comp_dir.path().join("mmproj-bf16.gguf"),
            build_minimal_gguf("qwen4exp"),
        )
        .expect("write mmproj");
        std::fs::write(
            comp_dir.path().join("dflash-q8.gguf"),
            build_minimal_gguf("qwen4exp"),
        )
        .expect("write dflash");
        assert_eq!(detect_family("org--comp-only", comp_dir.path()), None);
        assert!(!family_complete(Family::Qwen4, comp_dir.path()));

        // Corrupt GGUF header must fail cleanly without panicking.
        let corrupt_dir = tempfile::tempdir().expect("corrupt tempdir");
        std::fs::write(corrupt_dir.path().join("broken.gguf"), b"NOTGGUF12345")
            .expect("write corrupt");
        assert_eq!(detect_family("org--broken", corrupt_dir.path()), None);
        assert!(!family_complete(Family::Qwen4, corrupt_dir.path()));
    }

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

        // Incomplete checkpoint rejected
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
