//! Explicit, offline inspection of local Hugging Face Hub snapshots.
//!
//! [`HfCache`] is pure host infrastructure with zero model-crate dependencies. Register
//! [`CheckpointDetector`]s via [`HfCache::with_detector`] / [`HfCache::with_detectors`] to
//! recognize concrete checkpoint families.

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{self, Read},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

use serde::Deserialize;

use super::{CheckpointDetector, HostError, ModelSpec};

/// A caller-selected source of local checkpoint specifications.
pub trait ModelDiscovery: Send + Sync {
    /// Inspects local storage synchronously, without loading weights.
    /// Use a blocking worker when calling from an async application.
    ///
    /// # Errors
    /// Returns an error if the source cannot be inspected.
    fn discover(&self) -> Result<Vec<ModelSpec>, HostError>;
}

/// Well-known checkpoint family identifiers used to filter pluggable [`CheckpointDetector`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Family {
    /// Gemma 4 chat.
    Gemma4,
    /// Qwen 4 chat.
    Qwen4,
    /// Inkling 2 looped MoE chat.
    Inkling2,
    /// Cohere Transcribe.
    CohereAsr,
    /// VoxCPM speech synthesis.
    VoxCpm,
    /// IndexTTS speech synthesis.
    IndexTts,
    /// Fun-CosyVoice 3.0 speech synthesis and bi-streaming (`clade:DES-526`).
    CosyVoice3,
    /// F5-TTS v1 speech synthesis and LoRA voice cloning.
    F5Tts,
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

impl Family {
    /// Canonical family slug matching [`CheckpointDetector::family_slug`].
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Gemma4 => "gemma4",
            Self::Qwen4 => "qwen4",
            Self::Inkling2 => "inkling2",
            Self::CohereAsr => "cohere-asr",
            Self::VoxCpm => "voxcpm",
            Self::IndexTts => "index-tts",
            Self::CosyVoice3 => "cosyvoice3",
            Self::F5Tts => "f5-tts",
            Self::AceMusic => "ace-music",
            Self::Ltx => "ltx",
            Self::Wan => "wan",
            Self::FluxSchnell => "flux-schnell",
            Self::UnlimitedSvg => "unlimited-svg",
            Self::FishAtd => "fish-atd",
            Self::FishThinker => "fish-thinker",
            Self::StrandsDecider => "strands-decider",
            Self::EmbeddingGemma2 => "embedding-gemma2",
            Self::CausalLm => "causal-lm",
        }
    }
}

/// Scans a selected Hub cache without downloading, migrating or writing files.
///
/// Returns one complete snapshot per repository in lexical order. The canonical ID
/// is the cache directory name without `models--` (e.g. `google--gemma-4-E2B-it`).
/// Prefers `refs/main`, then tries other revisions in lexical order.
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

    /// Registers a pluggable [`CheckpointDetector`] evaluated during discovery.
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

    /// Explicitly resolves the local Hub directory from `HF_HUB_CACHE`, `HF_HOME`,
    /// `XDG_CACHE_HOME`, or the user's home directory. Does not scan it.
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
            if let Some(selected) = &self.families
                && !selected.iter().any(|f| f.slug() == detector.family_slug())
            {
                continue;
            }
            if let Some(spec) = detector.detect(id, dir)
                && spec.validate().is_ok()
            {
                return Some(spec);
            }
        }
        None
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
            if let Some(reference) = read_small_file(&repo.join("refs/main"), 256)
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

/// Reads at most `limit` bytes from a regular file; returns `None` if missing, unreadable, or
/// larger than `limit`.
#[allow(clippy::disallowed_types)] // Bounded synchronous metadata reads only.
#[must_use]
pub fn read_small_file(path: &Path, limit: u64) -> Option<Vec<u8>> {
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
    path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
}

/// Returns `true` when `dir` contains a non-empty `model.safetensors` or a complete, CWE-22-safe
/// sharded `model.safetensors.index.json` weight inventory.
#[must_use]
pub fn has_complete_safetensors(dir: &Path) -> bool {
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let path = dir.join("model.safetensors.index.json");
    if !path.is_file() {
        return is_populated_file(&dir.join("model.safetensors"));
    }
    let Some(index) = read_small_file(&path, 16 << 20)
        .and_then(|bytes| serde_json::from_slice::<Index>(&bytes).ok())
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
                && is_populated_file(&dir.join(name))
        })
}

/// Recursively verifies that `dir` has no directory symlinks, does not exceed `remaining` depth,
/// and that every `.safetensors` / `.json` file is non-empty.
#[allow(clippy::disallowed_methods)]
pub fn valid_tree_depth(dir: &Path, remaining: usize) -> io::Result<bool> {
    if remaining == 0 {
        return Ok(false);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if entry.file_type()?.is_symlink() || !valid_tree_depth(&path, remaining - 1)? {
                return Ok(false);
            }
        } else if path
            .extension()
            .is_some_and(|ext| ext == "safetensors" || ext == "json")
            && !is_populated_file(&path)
        {
            return Ok(false);
        }
    }
    Ok(true)
}
