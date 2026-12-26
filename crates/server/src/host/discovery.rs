//! Explicit, offline inspection of local Hugging Face Hub snapshots.

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{self, Read},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

use serde::Deserialize;

use super::{CheckpointDetector, HostError, ModelSpec};

/// Files required by `ace_music_rs_core::ModelManifest::load` and pipeline tokenizer loading.
pub(super) const ACE_MUSIC_REQUIRED_FILES: &[&str] = &[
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

/// A caller-selected source of local checkpoint specifications.
pub trait ModelDiscovery: Send + Sync {
    /// Inspects local storage synchronously, without loading weights.
    /// Use a blocking worker when calling from an async application.
    ///
    /// # Errors
    /// Returns an error if the source cannot be inspected.
    fn discover(&self) -> Result<Vec<ModelSpec>, HostError>;
}

/// Checkpoint families recognized by [`HfCache`]. Disabled families yield no results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Family {
    /// Gemma 4 chat.
    Gemma4,
    /// Qwen 4 chat.
    Qwen4,
    /// Cohere Transcribe.
    CohereAsr,
    /// VoxCPM speech synthesis.
    VoxCpm,
    /// IndexTTS speech synthesis.
    IndexTts,
    /// ACE Music.
    AceMusic,
    /// LTX video.
    Ltx,
    /// Wan video.
    Wan,
    /// FLUX.1 Schnell.
    FluxSchnell,
    /// Unlimited SVG.
    UnlimitedSvg,
    /// Fish turn detection component.
    FishAtd,
    /// Fish thinker component.
    FishThinker,
    /// Strands Decider base.
    StrandsDecider,
    /// EmbeddingGemma 2.
    EmbeddingGemma2,
    /// Standalone dense Causal LM service (loads eagerly at build time).
    CausalLm,
}

/// Scans a selected Hub cache without downloading, migrating or writing files.
///
/// Returns one complete snapshot per repository in lexical order. The canonical ID
/// is the cache directory name without `models--` (e.g. `google--gemma-4-E2B-it`).
/// Prefers `refs/main`, then tries other revisions in lexical order. Checks the
/// adapter layout and safetensors shard inventory, not the contents of tensors.
/// Realtime compositions, adapters and training sessions require explicit setup.
///
/// ```no_run
/// use tensa_server::host::{Family, HfCache, HostError, ModelDiscovery, TensaHost};
/// # fn main() -> Result<(), HostError> {
/// let models = HfCache::new("/data/hub").families([Family::Gemma4]).discover()?;
/// let mut builder = TensaHost::builder();
/// if let Some(id) = models.first().and_then(|m| m.id()) {
///     builder = builder.default_chat_model(id);
/// }
/// let builder = builder.register_all(models);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct HfCache {
    root: PathBuf,
    families: Option<Vec<Family>>,
    detectors: Vec<Arc<dyn CheckpointDetector>>,
}

impl HfCache {
    /// Selects a directory containing `models--*` repositories. Performs no I/O.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            families: None,
            detectors: Vec::new(),
        }
    }

    /// Registers a pluggable [`CheckpointDetector`] checked before built-in family detection.
    #[must_use]
    pub fn with_detector(mut self, detector: Arc<dyn CheckpointDetector>) -> Self {
        self.detectors.push(detector);
        self
    }

    /// Registers multiple pluggable [`CheckpointDetector`]s in evaluation order.
    #[must_use]
    pub fn with_detectors(
        mut self,
        detectors: impl IntoIterator<Item = Arc<dyn CheckpointDetector>>,
    ) -> Self {
        self.detectors.extend(detectors);
        self
    }

    /// Explicitly resolves the local Hub directory from HF_HUB_CACHE, HF_HOME,
    /// XDG_CACHE_HOME or the user's home directory. Does not scan it.
    #[must_use]
    pub fn default_path() -> Option<PathBuf> {
        let var = |name: &str| {
            env::var_os(name)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        };
        var("HF_HUB_CACHE")
            .or_else(|| var("HF_HOME").map(|p| p.join("hub")))
            .or_else(|| var("XDG_CACHE_HOME").map(|p| p.join("huggingface/hub")))
            .or_else(|| env::home_dir().map(|p| p.join(".cache/huggingface/hub")))
    }

    /// Restricts discovery to the given families. An empty list selects none.
    #[must_use]
    pub fn families(mut self, families: impl IntoIterator<Item = Family>) -> Self {
        self.families = Some(families.into_iter().collect());
        self
    }

    fn checkpoint(&self, id: &str, dir: &Path) -> Option<ModelSpec> {
        for detector in &self.detectors {
            if let Some(spec) = detector.detect(id, dir)
                && spec.validate().is_ok()
            {
                return Some(spec);
            }
        }
        let family = Family::detect(id, dir)?;
        if self
            .families
            .as_ref()
            .is_some_and(|selected| !selected.contains(&family))
        {
            return None;
        }
        let spec = family.spec(id, dir)?;
        if !family.complete(dir) {
            return None;
        }
        spec.validate().ok()?;
        Some(spec)
    }
}

impl ModelDiscovery for HfCache {
    fn discover(&self) -> Result<Vec<ModelSpec>, HostError> {
        let mut found = Vec::new();
        for repo in directories(&self.root)? {
            let Some(id) = repo
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.strip_prefix("models--"))
                .filter(|s| {
                    !s.is_empty()
                        && s.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                })
            else {
                continue;
            };
            let snapshots = repo.join("snapshots");
            if !snapshots.is_dir() || snapshots.is_symlink() {
                continue;
            }
            let mut revisions = directories(&snapshots)?;
            if let Some(reference) = read_small(&repo.join("refs/main"), 256)
                .and_then(|bytes| String::from_utf8(bytes).ok())
            {
                // Compare against actual entries. Never join an untrusted ref to a path.
                revisions.sort_by_key(|p| {
                    p.file_name().and_then(|s| s.to_str()) != Some(reference.trim())
                });
            }
            if let Some(spec) = revisions.iter().find_map(|dir| self.checkpoint(id, dir)) {
                found.push(spec);
            }
        }
        Ok(found)
    }
}

// This API is synchronous by contract. Limit inspection to repository and revision directories.
#[allow(clippy::disallowed_methods)]
fn directories(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            paths.push(entry.path());
        }
    }
    paths.sort();
    Ok(paths)
}

#[allow(clippy::disallowed_types)] // Bounded synchronous metadata reads only.
fn read_small(path: &Path, limit: u64) -> Option<Vec<u8>> {
    if !path.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() as u64 <= limit).then_some(bytes)
}

/// Returns `true` when `path` is a non-empty regular file.
#[must_use]
pub fn is_populated_file(path: &Path) -> bool {
    populated(path)
}

/// Returns `true` when `dir` contains a non-empty `model.safetensors` or a complete, CWE-22-safe
/// sharded `model.safetensors.index.json` weight inventory.
#[must_use]
pub fn has_complete_safetensors(dir: &Path) -> bool {
    complete_weights(dir)
}

fn populated(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn complete_weights(dir: &Path) -> bool {
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let path = dir.join("model.safetensors.index.json");
    if !path.is_file() {
        return populated(&dir.join("model.safetensors"));
    }
    let Some(index) =
        read_small(&path, 16 << 20).and_then(|bytes| serde_json::from_slice::<Index>(&bytes).ok())
    else {
        return false;
    };
    let shards: BTreeSet<_> = index.weight_map.into_values().collect();
    !shards.is_empty()
        && shards.iter().all(|name| {
            name.ends_with(".safetensors")
                && name.len() <= 1024
                && Path::new(name)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
                && populated(&dir.join(name))
        })
}

impl Family {
    fn detect(id: &str, dir: &Path) -> Option<Self> {
        #[derive(Deserialize)]
        struct Config {
            model_type: Option<String>,
        }
        let name = id
            .rsplit("--")
            .next()?
            .to_ascii_lowercase()
            .replace(['-', '_', '.'], "");
        // Specialized repositories can share the model_type of a general chat backbone.
        for (prefix, family) in [
            ("strandsdecider", Self::StrandsDecider),
            ("embeddinggemma2", Self::EmbeddingGemma2),
            ("realtime1miniatd", Self::FishAtd),
            ("realtime1minithinker", Self::FishThinker),
            ("coheretranscribe", Self::CohereAsr),
            ("voxcpm", Self::VoxCpm),
            ("indextts", Self::IndexTts),
            ("acemusic", Self::AceMusic),
            ("ltx", Self::Ltx),
            ("wan22", Self::Wan),
            ("flux1schnell", Self::FluxSchnell),
            ("unlimitedsvg", Self::UnlimitedSvg),
        ] {
            if name.starts_with(prefix) {
                return Some(family);
            }
        }
        let config: Config =
            serde_json::from_slice(&read_small(&dir.join("config.json"), 1 << 20)?).ok()?;
        match config.model_type.as_deref() {
            Some("gemma4" | "gemma4_text") => Some(Self::Gemma4),
            Some("qwen4" | "qwen4_moe" | "qwen4_text") => Some(Self::Qwen4),
            Some("qwen2" | "qwen3" | "llama") => Some(Self::CausalLm),
            _ if name.starts_with("gemma4") => Some(Self::Gemma4),
            _ if name.starts_with("qwen4") => Some(Self::Qwen4),
            _ => None,
        }
    }

    fn spec(self, id: &str, dir: &Path) -> Option<ModelSpec> {
        // Keep Family usable in applications with different compiled adapter sets.
        macro_rules! adapter {
            ($feature:literal, $ty:ident) => {{
                #[cfg(feature = $feature)]
                {
                    Some(super::$ty::new(id, dir).into())
                }
                #[cfg(not(feature = $feature))]
                {
                    None
                }
            }};
        }
        let _ = (id, dir);
        match self {
            Self::Gemma4 => adapter!("gemma4", Gemma4),
            Self::Qwen4 => adapter!("qwen4", Qwen4),
            Self::CohereAsr => adapter!("asr", CohereAsr),
            Self::VoxCpm => adapter!("tts", VoxCpm),
            Self::IndexTts => adapter!("indextts", IndexTts),
            Self::AceMusic => adapter!("music", AceMusic),
            Self::Ltx => adapter!("video", Ltx),
            Self::Wan => adapter!("video", Wan),
            Self::FluxSchnell => adapter!("image", FluxSchnell),
            Self::UnlimitedSvg => adapter!("svg", UnlimitedSvg),
            Self::FishAtd => adapter!("realtime", FishAtd),
            Self::FishThinker => adapter!("realtime", FishThinker),
            Self::StrandsDecider => adapter!("decide", StrandsDecider),
            Self::EmbeddingGemma2 => adapter!("embed", EmbeddingGemma2),
            Self::CausalLm => adapter!("train", CausalLm),
        }
    }

    fn complete(self, dir: &Path) -> bool {
        let has = |name: &str| populated(&dir.join(name));
        match self {
            Self::FishAtd => has("config.json") && complete_weights(dir),
            Self::StrandsDecider => {
                has("config.json")
                    && has("decision_config.json")
                    && has("readout.safetensors")
                    && complete_weights(dir)
            }
            Self::Gemma4
            | Self::Qwen4
            | Self::CohereAsr
            | Self::VoxCpm
            | Self::EmbeddingGemma2
            | Self::FishThinker
            | Self::CausalLm => {
                has("config.json") && has("tokenizer.json") && complete_weights(dir)
            }
            Self::AceMusic => ACE_MUSIC_REQUIRED_FILES.iter().copied().all(has),
            Self::FluxSchnell => has("flux1-schnell.safetensors") && has("ae.safetensors"),
            Self::UnlimitedSvg => {
                has("config.json")
                    && has("tokenizer.json")
                    && has("model-00001-of-000001.safetensors")
            }
            #[cfg(feature = "indextts")]
            Self::IndexTts => index_tts_rs_core::models::REQUIRED_MODEL_FILES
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
            Self::IndexTts => false,
            #[cfg(feature = "video")]
            Self::Ltx => {
                use ltx_pipeline::models::{DIT_DISTILLED_REL, GEMMA_REL, VIDEO_VAE_CONV_REL};
                [DIT_DISTILLED_REL, GEMMA_REL, VIDEO_VAE_CONV_REL]
                    .into_iter()
                    .all(has)
            }
            #[cfg(not(feature = "video"))]
            Self::Ltx => false,
            // Wan's adapter selects the variant and validates its file set recursively.
            Self::Wan => valid_wan_tree(dir, 8).unwrap_or(false),
        }
    }
}

// The Wan resolver follows directory links. Reject cycles and unbounded trees before
// calling it, while still allowing the ordinary HF file links to the blobs directory.
#[allow(clippy::disallowed_methods)]
fn valid_wan_tree(dir: &Path, remaining: usize) -> io::Result<bool> {
    if remaining == 0 {
        return Ok(false);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if entry.file_type()?.is_symlink() || !valid_wan_tree(&path, remaining - 1)? {
                return Ok(false);
            }
        } else if path
            .extension()
            .is_some_and(|ext| ext == "safetensors" || ext == "json")
            && !populated(&path)
        {
            return Ok(false);
        }
    }
    Ok(true)
}
