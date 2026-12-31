//! Safe checkpoint layout discovery for MovieRoll (`clade:RFC-159`, `clade:DES-578` §5).
//!
//! Supports both the upstream `ckpts/` directory layout:
//! ```text
//! root/
//! ├── config.json
//! ├── model.safetensors
//! ├── vae/
//! └── text_encoder/
//!     ├── llm/
//!     ├── byt5-small/          (optional, lazy)
//!     └── Glyph-SDXL-v2/       (optional, lazy)
//! ```
//! and separate sibling shared directories (`../vae`, `../text_encoder`, `../../vae`, etc.).

use std::path::{Component, Path, PathBuf};

use crate::core::{
    config::MovieRollConfig,
    error::{MovieRollError, Result},
    quant::{CheckpointMetadata, parse_safetensors_metadata},
};

/// Validates a relative sub-path coming from external input (`clade:RFC-159`).
///
/// Rejects empty strings, NUL bytes, backslashes, absolute paths, drive prefixes, and `..`
/// traversal segments BEFORE any `Path::join`.
///
/// # Errors
/// Returns [`MovieRollError::UnsafePath`] if the sub-path violates any safety rule.
pub fn validate_safe_subpath(raw: &str) -> Result<PathBuf> {
    if raw.is_empty() || raw.len() > 256 {
        return Err(MovieRollError::UnsafePath {
            path: raw.to_owned(),
            reason: "sub-path must be 1..=256 bytes".to_owned(),
        });
    }
    if raw.contains('\0') || raw.contains('\\') {
        return Err(MovieRollError::UnsafePath {
            path: raw.to_owned(),
            reason: "sub-path must not contain NUL bytes or backslashes".to_owned(),
        });
    }
    let candidate = Path::new(raw);
    if candidate.is_absolute() {
        return Err(MovieRollError::UnsafePath {
            path: raw.to_owned(),
            reason: "absolute paths are forbidden".to_owned(),
        });
    }
    let mut clean = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(MovieRollError::UnsafePath {
                    path: raw.to_owned(),
                    reason: "path traversal or root prefix is forbidden".to_owned(),
                });
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(MovieRollError::UnsafePath {
            path: raw.to_owned(),
            reason: "sub-path resolves to empty path".to_owned(),
        });
    }
    Ok(clean)
}

/// Resolved on-disk artifact paths for a complete MovieRoll model installation.
#[derive(Debug, Clone)]
pub struct MovieRollModelPaths {
    /// Directory containing `config.json` and `model.safetensors`.
    pub model_dir: PathBuf,
    /// Path to `config.json`.
    pub config_path: PathBuf,
    /// Path to DiT `model.safetensors`.
    pub dit_weights_path: PathBuf,
    /// Directory containing HunyuanVideo-1.5 3D Causal VAE (`config.json` + safetensors).
    pub vae_dir: PathBuf,
    /// Directory containing `Qwen2.5-VL-7B-Instruct` text encoder.
    pub text_encoder_dir: PathBuf,
    /// Optional `google/byt5-small` directory (only loaded when prompts contain quoted glyphs).
    pub byt5_dir: Option<PathBuf>,
    /// Optional `Glyph-SDXL-v2` directory (optional glyph weights & font/color lookup tables).
    pub glyph_dir: Option<PathBuf>,
    /// Parsed and validated sampling & geometry configuration.
    pub config: MovieRollConfig,
    /// Parsed safetensors quantization / AdaLN metadata.
    pub metadata: CheckpointMetadata,
}

/// Preferred variant subdirectories inside a `yunyangge/MovieRoll` HF snapshot root.
pub const VARIANT_SUBDIRS: &[&str] = &[
    "distilled/t2v-int8",
    "distilled/i2v-int8",
    "distilled/t2v",
    "distilled/i2v",
    "base",
];

/// Discovers and validates a local MovieRoll checkpoint directory and its shared components.
#[derive(Debug, Clone)]
pub struct MovieRollModelRegistry {
    model_dir: PathBuf,
    shared_root: Option<PathBuf>,
}

impl MovieRollModelRegistry {
    /// Creates a registry rooted at `model_dir` (the folder holding `config.json` and
    /// `model.safetensors`).
    #[must_use]
    pub const fn new(model_dir: PathBuf) -> Self {
        Self {
            model_dir,
            shared_root: None,
        }
    }

    /// Supplies an explicit root directory for shared `vae/` and `text_encoder/` artifacts.
    #[must_use]
    pub fn with_shared_root(mut self, shared_root: PathBuf) -> Self {
        self.shared_root = Some(shared_root);
        self
    }

    /// Resolves the concrete directory holding `config.json` and `model.safetensors`, checking
    /// `self.model_dir` directly first and then standard `yunyangge/MovieRoll` variant subdirs.
    fn resolve_checkpoint_dir(&self) -> Option<PathBuf> {
        if self.model_dir.join("config.json").is_file()
            && self.model_dir.join("model.safetensors").is_file()
        {
            return Some(self.model_dir.clone());
        }
        for rel in VARIANT_SUBDIRS {
            if let Ok(safe) = validate_safe_subpath(rel) {
                let candidate = self.model_dir.join(safe);
                if candidate.join("config.json").is_file()
                    && candidate.join("model.safetensors").is_file()
                {
                    return Some(candidate);
                }
            }
        }
        None
    }

    /// Discovers and validates all required artifacts on disk.
    ///
    /// # Errors
    /// Returns [`MovieRollError::MissingArtifact`], [`MovieRollError::InvalidConfig`], or
    /// [`MovieRollError::Weight`] if any required file is missing or invalid.
    pub fn discover(&self) -> Result<MovieRollModelPaths> {
        let resolved_dir =
            self.resolve_checkpoint_dir()
                .ok_or_else(|| MovieRollError::MissingArtifact {
                    artifact: "config.json / model.safetensors",
                    root: self.model_dir.clone(),
                    hint: "expected a MovieRoll model directory (or HF snapshot containing \
                           `distilled/t2v-int8/`, `distilled/i2v-int8/`, `distilled/t2v/`, \
                           `distilled/i2v/`, or `base/`) with `config.json` and \
                           `model.safetensors`"
                        .to_owned(),
                })?;
        let config_path = resolved_dir.join("config.json");
        let dit_weights_path = resolved_dir.join("model.safetensors");

        let config = MovieRollConfig::from_file(&config_path)?;
        let metadata = parse_safetensors_metadata(&dit_weights_path)?;

        let search_roots = self.candidate_shared_roots(&resolved_dir);
        let vae_dir =
            find_subdir(&search_roots, "vae").ok_or_else(|| MovieRollError::MissingArtifact {
                artifact: "vae",
                root: self.model_dir.clone(),
                hint: "download `tencent/HunyuanVideo-1.5` subfolder `vae/` next to the model or \
                       under shared `ckpts/vae`"
                    .to_owned(),
            })?;
        let text_encoder_dir = find_subdir(&search_roots, "text_encoder/llm")
            .or_else(|| find_subdir(&search_roots, "text_encoder"))
            .ok_or_else(|| MovieRollError::MissingArtifact {
                artifact: "text_encoder/llm",
                root: self.model_dir.clone(),
                hint: "download `Qwen/Qwen2.5-VL-7B-Instruct` into `text_encoder/llm`".to_owned(),
            })?;

        let byt5_dir = find_subdir(&search_roots, "text_encoder/byt5-small");
        let glyph_dir = find_subdir(&search_roots, "text_encoder/Glyph-SDXL-v2");

        Ok(MovieRollModelPaths {
            model_dir: resolved_dir,
            config_path,
            dit_weights_path,
            vae_dir,
            text_encoder_dir,
            byt5_dir,
            glyph_dir,
            config,
            metadata,
        })
    }

    fn candidate_shared_roots(&self, resolved_dir: &Path) -> Vec<PathBuf> {
        let mut roots = Vec::with_capacity(6);
        if let Some(ref shared) = self.shared_root {
            roots.push(shared.clone());
        }
        roots.push(resolved_dir.to_path_buf());
        if resolved_dir != self.model_dir {
            roots.push(self.model_dir.clone());
        }
        let mut cur = resolved_dir;
        for _ in 0..3 {
            if let Some(parent) = cur.parent() {
                roots.push(parent.to_path_buf());
                cur = parent;
            } else {
                break;
            }
        }
        roots
    }
}

fn find_subdir(roots: &[PathBuf], rel: &str) -> Option<PathBuf> {
    let safe_rel = validate_safe_subpath(rel).ok()?;
    for root in roots {
        let candidate = root.join(&safe_rel);
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
#[allow(clippy::disallowed_types, clippy::disallowed_methods)]
mod tests {
    use std::{fs::File, io::Write};

    use tempfile::tempdir;

    use super::*;
    use crate::core::quant::{INT8_QUANTIZATION_TAG, QuantFormat};

    #[test]
    fn test_validate_safe_subpath_blocks_traversal() {
        assert!(validate_safe_subpath("distilled/t2v-int8").is_ok());
        assert!(validate_safe_subpath("../etc/passwd").is_err());
        assert!(validate_safe_subpath("/etc/passwd").is_err());
        assert!(validate_safe_subpath("a\\b").is_err());
        assert!(validate_safe_subpath("a\0b").is_err());
        assert!(validate_safe_subpath("").is_err());
    }

    #[test]
    fn test_registry_discovers_int8_checkpoint_and_shared_components() {
        let root = tempdir();
        assert!(root.is_ok());
        let root = root.unwrap_or_else(|_| unreachable!());
        let model_dir = root.path().join("movieroll/distilled/t2v-int8");
        assert!(std::fs::create_dir_all(&model_dir).is_ok());
        assert!(std::fs::create_dir_all(root.path().join("vae")).is_ok());
        assert!(std::fs::create_dir_all(root.path().join("text_encoder/llm")).is_ok());

        let cfg = MovieRollConfig::distilled_default(crate::core::TaskMode::T2v);
        let cfg_json = serde_json::to_string_pretty(&cfg).unwrap_or_default();
        assert!(std::fs::write(model_dir.join("config.json"), cfg_json).is_ok());

        // Write a minimal valid safetensors header with INT8 + AdaLN-128 metadata.
        let header = serde_json::json!({
            "__metadata__": {
                "quantization": INT8_QUANTIZATION_TAG,
                "adaln_rank": "128"
            },
            "adaln_basis": {
                "dtype": "F32",
                "shape": [128, 2048],
                "data_offsets": [0, 0]
            }
        })
        .to_string();
        let header_bytes = header.as_bytes();
        let mut f =
            File::create(model_dir.join("model.safetensors")).unwrap_or_else(|_| unreachable!());
        assert!(
            f.write_all(&(header_bytes.len() as u64).to_le_bytes())
                .is_ok()
        );
        assert!(f.write_all(header_bytes).is_ok());

        let reg = MovieRollModelRegistry::new(model_dir);
        let found = reg.discover();
        assert!(found.is_ok(), "discover failed: {found:?}");
        if let Ok(paths) = found {
            assert_eq!(paths.metadata.quant_format, QuantFormat::Int8RowwiseW8A8);
            assert_eq!(paths.metadata.adaln_rank, Some(128));
            assert!(paths.byt5_dir.is_none());
        }
    }
}
