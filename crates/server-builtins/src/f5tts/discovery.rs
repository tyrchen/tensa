//! Checkpoint discovery and LoRA cache-key helpers for F5-TTS v1 Base + Vocos24k.

use std::{
    collections::hash_map::DefaultHasher,
    fs,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::Arc,
    time::UNIX_EPOCH,
};

/// Default F5-TTS Hugging Face Hub repository (`F5TTS_v1_Base`).
pub const F5_TTS_HF_REPO: &str = "SWivid/F5-TTS";

/// Companion Vocos 24 kHz neural vocoder repository.
pub const VOCOS_24K_HF_REPO: &str = "charactr/vocos-mel-24khz";

/// Resolves `(model_1250000.safetensors, vocab.txt)` inside either a flat F5-TTS directory
/// (`~/.cache/tensa/models/f5-tts-v1-base`) or an official `SWivid/F5-TTS` HF snapshot directory
/// (`<snapshot>/F5TTS_v1_Base/`).
#[must_use]
pub fn resolve_f5_checkpoint_files(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    for base in [dir.to_path_buf(), dir.join("F5TTS_v1_Base")] {
        let model = base.join("model_1250000.safetensors");
        let vocab = base.join("vocab.txt");
        if model.is_file() && vocab.is_file() {
            return Some((model, vocab));
        }
    }
    None
}

fn find_hf_snapshot_file(repo: &str, rel_paths: &[&str]) -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        let p = PathBuf::from(hf_home);
        roots.push(p.join("hub"));
        roots.push(p);
    }
    if let Some(home) = dirs::home_dir() {
        roots.push(home.join(".cache").join("huggingface").join("hub"));
    }
    let repo_dir_name = format!("models--{}", repo.replace('/', "--"));
    for root in roots {
        let repo_dir = root.join(&repo_dir_name);
        let snaps = repo_dir.join("snapshots");
        if !snaps.is_dir() {
            continue;
        }
        let mut candidates = Vec::new();
        if let Ok(main_ref) = fs::read_to_string(repo_dir.join("refs").join("main"))
            && let Ok(rev) = tensa_core::FileName::parse(main_ref.trim())
        {
            candidates.push(rev.join_to(&snaps));
        }
        if let Ok(rd) = fs::read_dir(&snaps) {
            let mut others: Vec<PathBuf> = rd
                .filter_map(std::result::Result::ok)
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            others.sort();
            candidates.extend(others);
        }
        for snap in candidates {
            for rel in rel_paths {
                let candidate = snap.join(rel);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Resolves the default F5-TTS v1 Base checkpoint directory from local Tensa or HF caches.
#[must_use]
pub fn default_f5_model_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(home) = dirs::home_dir() {
        candidates.push(
            home.join(".cache")
                .join("tensa")
                .join("models")
                .join("f5-tts-v1-base"),
        );
    }
    if let Some(cache) = dirs::cache_dir() {
        candidates.push(cache.join("tensa").join("models").join("f5-tts-v1-base"));
    }
    for dir in candidates {
        if resolve_f5_checkpoint_files(&dir).is_some() {
            return Some(dir);
        }
    }
    find_hf_snapshot_file(
        F5_TTS_HF_REPO,
        &[
            "F5TTS_v1_Base/model_1250000.safetensors",
            "model_1250000.safetensors",
        ],
    )
    .and_then(|p| p.parent().map(Path::to_path_buf))
    .filter(|dir| resolve_f5_checkpoint_files(dir).is_some())
}

/// Resolves the companion `Vocos-mel-24khz` checkpoint file from an explicit path, local Tensa
/// model cache, or local Hugging Face Hub cache.
#[must_use]
pub fn resolve_vocos_file(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        let nested = p.join("model.safetensors");
        if nested.is_file() {
            return Some(nested);
        }
    }
    if let Some(home) = dirs::home_dir() {
        let p = home
            .join(".cache")
            .join("tensa")
            .join("models")
            .join("vocos-mel-24khz")
            .join("model.safetensors");
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(cache) = dirs::cache_dir() {
        let p = cache
            .join("tensa")
            .join("models")
            .join("vocos-mel-24khz")
            .join("model.safetensors");
        if p.is_file() {
            return Some(p);
        }
    }
    find_hf_snapshot_file(VOCOS_24K_HF_REPO, &["model.safetensors"])
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum LoraCacheKey {
    File {
        path: PathBuf,
        mtime_ns: u128,
        rank: usize,
        alpha_bits: u32,
    },
    Bytes {
        hash: u64,
        len: usize,
        rank: usize,
        alpha_bits: u32,
    },
}

#[derive(Debug, Clone)]
pub(super) enum LoraSource {
    File {
        path: PathBuf,
        rank: usize,
        alpha: f32,
    },
    Bytes {
        hash: u64,
        bytes: Arc<Vec<u8>>,
        rank: usize,
        alpha: f32,
    },
}

impl LoraSource {
    pub(super) fn rank(&self) -> usize {
        match self {
            Self::File { rank, .. } | Self::Bytes { rank, .. } => *rank,
        }
    }

    pub(super) fn alpha(&self) -> f32 {
        match self {
            Self::File { alpha, .. } | Self::Bytes { alpha, .. } => *alpha,
        }
    }

    pub(super) fn cache_key(&self) -> LoraCacheKey {
        match self {
            Self::File { path, rank, alpha } => {
                let mtime_ns = fs::metadata(path)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                LoraCacheKey::File {
                    path: path.clone(),
                    mtime_ns,
                    rank: *rank,
                    alpha_bits: alpha.to_bits(),
                }
            }
            Self::Bytes {
                hash,
                bytes,
                rank,
                alpha,
            } => LoraCacheKey::Bytes {
                hash: *hash,
                len: bytes.len(),
                rank: *rank,
                alpha_bits: alpha.to_bits(),
            },
        }
    }
}

pub(super) fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.len().hash(&mut h);
    bytes.hash(&mut h);
    h.finish()
}
