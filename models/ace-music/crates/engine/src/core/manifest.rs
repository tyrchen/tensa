//! Model directory manifest parsing and path-traversal-safe asset resolution (`clade:DES-438`).
// Manifest discovery runs synchronously at startup or inside `spawn_blocking`.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs::{self, File},
    io::{ErrorKind, Read as _},
    path::{Component, Path, PathBuf},
};

use serde::Deserialize;

use crate::core::{
    error::{CoreError, CoreResult},
    types::{LoopDepth, WeightPrecision},
};

/// Maximum JSON config file size read during manifest discovery (1 MiB).
const MAX_CONFIG_JSON_BYTES: u64 = 1024 * 1024;

/// Top-level `config.json` from `ACE-Music/ACE-Music-V1-Flash`.
#[derive(Debug, Clone, Deserialize)]
pub struct RootModelConfig {
    /// Expected model identifier (`"ace-music-v1-flash"`).
    pub model: String,
}

/// Loop boundary configuration from `lm/loop/config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct LoopBoundaryConfig {
    /// Injection mode (`"orthoinj"` or additive).
    #[serde(default)]
    pub injection: String,
    /// Positive epsilon used by orthogonal projection in float32.
    #[serde(default)]
    pub ortho_eps: Option<f32>,
}

/// Audio decoder configuration from `decoder/config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    /// Base width field in upstream JSON (`128`).
    pub width: usize,
    /// Input latent channels (`128`).
    pub latent_channels: usize,
    /// FFT size for centered iSTFT (`4096`).
    pub fft_size: usize,
    /// STFT hop size (`480`).
    pub hop_size: usize,
    /// Output audio samples per latent frame (`1920`).
    pub samples_per_latent: usize,
    /// Decoder chunk size in latent frames (`128`).
    pub chunk_frames: usize,
    /// Decoder chunk overlap in latent frames (`32`).
    pub chunk_overlap: usize,
}

/// `DiT` sampler defaults from `dit/config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct DitSamplerConfig {
    /// Default integration steps (config lists 50; Flash runtime AB3 uses 15).
    pub num_steps: usize,
    /// CFG scale (`1.0` disables CFG).
    pub cfg_scale: f32,
    /// Time schedule shift parameter (`1.0`).
    pub shift: f32,
}

/// `DiT` top-level configuration from `dit/config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct DitConfig {
    /// Audio patch size (`1`).
    pub patch_size: usize,
    /// Sampler configuration.
    pub sampler: DitSamplerConfig,
}

/// Verified, canonicalized file paths for an `ACE-Music-V1-Flash` model directory.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ModelManifest {
    /// Canonicalized root directory.
    pub root: PathBuf,
    /// Language model safetensors file path.
    pub lm_weights: PathBuf,
    /// Language model directory (`tokenizer.json`, `config.json`).
    pub lm_dir: PathBuf,
    /// Loop boundary weights (`lm/loop/weights.safetensors`).
    pub loop_weights: PathBuf,
    /// Optional loop `initial_state.safetensors`.
    pub loop_initial_state: Option<PathBuf>,
    /// Parsed loop boundary configuration.
    pub loop_config: LoopBoundaryConfig,
    /// Optional `DSpark` drafter weights (`drafter/model.safetensors`).
    pub drafter_weights: Option<PathBuf>,
    /// Optional `DSpark` drafter configuration (`drafter/config.json`).
    pub drafter_config: Option<PathBuf>,
    /// `DiT` weights (`dit/weights.safetensors`).
    pub dit_weights: PathBuf,
    /// `DiT` tokenizer directory (`dit/tokenizer`).
    pub dit_tokenizer_dir: PathBuf,
    /// Parsed `DiT` configuration.
    pub dit_config: DitConfig,
    /// Audio decoder weights (`decoder/weights.safetensors`).
    pub decoder_weights: PathBuf,
    /// Parsed audio decoder configuration.
    pub decoder_config: DecoderConfig,
    /// Resolved LM precision directory actually selected on disk.
    pub resolved_precision: WeightPrecision,
    /// Active loop depth.
    pub loop_depth: LoopDepth,
}

/// Safely joins relative path `rel` under `allowed_root` and canonicalizes the result, rejecting
/// absolute paths, NUL bytes, `..` traversal components, and symlinks resolving outside
/// [`tensa_core::allowed_checkpoint_roots`] (`allowed_root` itself plus the repository-local
/// `<repo>/blobs` and shared `<hub>/blobs` directories for Hugging Face Hub snapshots).
///
/// # Errors
/// Returns [`CoreError::InvalidPath`] or [`CoreError::Io`].
pub fn safe_join_canonical(allowed_root: &Path, rel: &Path) -> CoreResult<PathBuf> {
    if rel.is_absolute() {
        return Err(CoreError::InvalidPath {
            path: rel.to_path_buf(),
            reason: "relative path expected".to_owned(),
        });
    }
    if rel.as_os_str().as_encoded_bytes().contains(&0) {
        return Err(CoreError::InvalidPath {
            path: rel.to_path_buf(),
            reason: "path contains NUL byte".to_owned(),
        });
    }
    for comp in rel.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(CoreError::InvalidPath {
                path: rel.to_path_buf(),
                reason: "path traversal component rejected".to_owned(),
            });
        }
    }

    let allowed_roots =
        tensa_core::allowed_checkpoint_roots(allowed_root).map_err(|source| CoreError::Io {
            path: allowed_root.to_path_buf(),
            source,
        })?;
    let root_canon = allowed_roots.first().map_or(allowed_root, PathBuf::as_path);
    let candidate = root_canon.join(rel);
    let canon = fs::canonicalize(&candidate).map_err(|source| CoreError::Io {
        path: candidate,
        source,
    })?;
    if !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return Err(CoreError::InvalidPath {
            path: rel.to_path_buf(),
            reason: "resolved symlink escapes allowed checkpoint roots".to_owned(),
        });
    }
    Ok(canon)
}

fn optional_safe_join_canonical(allowed_root: &Path, rel: &Path) -> CoreResult<Option<PathBuf>> {
    match safe_join_canonical(allowed_root, rel) {
        Ok(p) => Ok(Some(p)),
        Err(CoreError::Io { ref source, .. }) if source.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> CoreResult<T> {
    let file = File::open(path).map_err(|source| CoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut bytes = Vec::new();
    file.take(MAX_CONFIG_JSON_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_CONFIG_JSON_BYTES {
        return Err(CoreError::Manifest(format!(
            "config JSON '{}' exceeds {MAX_CONFIG_JSON_BYTES} bytes",
            path.display()
        )));
    }
    serde_json::from_slice(&bytes).map_err(|source| CoreError::Json {
        path: path.to_path_buf(),
        source,
    })
}

impl ModelManifest {
    /// Discovers, validates, and canonicalizes an `ACE-Music-V1-Flash` model directory.
    ///
    /// Preference for LM folder falls back cleanly to `lm/` (BF16) when the requested quantized
    /// folder (`lm-int4/` or `lm-int8/`) is not present on disk, because the native Metal runtime
    /// can quantize BF16 weights on load.
    ///
    /// # Errors
    /// Returns [`CoreError`] if required config/weight files are missing, malformed, or escape
    /// allowed checkpoint roots.
    pub fn load(
        root: &Path,
        preferred_precision: WeightPrecision,
        loop_depth: LoopDepth,
    ) -> CoreResult<Self> {
        let root_canon = fs::canonicalize(root).map_err(|source| CoreError::Io {
            path: root.to_path_buf(),
            source,
        })?;
        let root_cfg_path = safe_join_canonical(&root_canon, Path::new("config.json"))?;
        let root_cfg: RootModelConfig = read_json(&root_cfg_path)?;
        if root_cfg.model != "ace-music-v1-flash" {
            return Err(CoreError::Manifest(format!(
                "expected model 'ace-music-v1-flash', got '{}'",
                root_cfg.model
            )));
        }

        let (lm_folder, resolved_precision) = resolve_lm_dir(&root_canon, preferred_precision)?;
        let lm_dir = safe_join_canonical(&root_canon, Path::new(lm_folder))?;
        let lm_weights =
            safe_join_canonical(&root_canon, &Path::new(lm_folder).join("model.safetensors"))?;
        let loop_weights = safe_join_canonical(
            &root_canon,
            &Path::new(lm_folder).join("loop/weights.safetensors"),
        )?;
        let loop_cfg_path =
            safe_join_canonical(&root_canon, &Path::new(lm_folder).join("loop/config.json"))?;
        let loop_config: LoopBoundaryConfig = read_json(&loop_cfg_path)?;
        if loop_config.injection == "orthoinj" {
            match loop_config.ortho_eps {
                Some(e) if e.is_finite() && e > 0.0 => {}
                other => {
                    return Err(CoreError::Manifest(format!(
                        "orthoinj requires finite positive ortho_eps, got {other:?}"
                    )));
                }
            }
        }
        let loop_initial_state = optional_safe_join_canonical(
            &root_canon,
            &Path::new(lm_folder).join("loop/initial_state.safetensors"),
        )?;

        let drafter_weights =
            optional_safe_join_canonical(&root_canon, Path::new("drafter/model.safetensors"))?;
        let drafter_config =
            optional_safe_join_canonical(&root_canon, Path::new("drafter/config.json"))?;

        let dit_weights = safe_join_canonical(&root_canon, Path::new("dit/weights.safetensors"))?;
        let dit_tokenizer_dir = safe_join_canonical(&root_canon, Path::new("dit/tokenizer"))?;
        if !dit_tokenizer_dir.is_dir() {
            return Err(CoreError::Manifest(format!(
                "dit/tokenizer '{}' is not a directory",
                dit_tokenizer_dir.display()
            )));
        }
        let dit_cfg_path = safe_join_canonical(&root_canon, Path::new("dit/config.json"))?;
        let dit_config: DitConfig = read_json(&dit_cfg_path)?;
        if dit_config.patch_size != 1 {
            return Err(CoreError::Manifest(format!(
                "unsupported DiT patch_size {}, expected 1",
                dit_config.patch_size
            )));
        }

        let decoder_weights =
            safe_join_canonical(&root_canon, Path::new("decoder/weights.safetensors"))?;
        let decoder_cfg_path = safe_join_canonical(&root_canon, Path::new("decoder/config.json"))?;
        let decoder_config: DecoderConfig = read_json(&decoder_cfg_path)?;
        if decoder_config.latent_channels != 128
            || decoder_config.fft_size != 4096
            || decoder_config.hop_size == 0
            || decoder_config.chunk_frames == 0
            || decoder_config.chunk_overlap >= decoder_config.chunk_frames
        {
            return Err(CoreError::Manifest(format!(
                "unexpected decoder config: latent_channels={} fft_size={} hop={} chunk={}/{}",
                decoder_config.latent_channels,
                decoder_config.fft_size,
                decoder_config.hop_size,
                decoder_config.chunk_frames,
                decoder_config.chunk_overlap
            )));
        }

        Ok(Self {
            root: root_canon,
            lm_weights,
            lm_dir,
            loop_weights,
            loop_initial_state,
            loop_config,
            drafter_weights,
            drafter_config,
            dit_weights,
            dit_tokenizer_dir,
            dit_config,
            decoder_weights,
            decoder_config,
            resolved_precision,
            loop_depth,
        })
    }
}

fn resolve_lm_dir(
    root: &Path,
    preferred: WeightPrecision,
) -> CoreResult<(&'static str, WeightPrecision)> {
    // Prefer pre-quantized MLX 4-bit (`lm-mlx-4bit/`, 1.05 GB) when Int4 is requested so load
    // `pread`s packed nibbles directly with zero quantization overhead; fall back cleanly to the
    // canonical BF16 `lm/` checkpoint (which the runtime quantizes in parallel and caches on disk).
    if preferred == WeightPrecision::Int4
        && root.join("lm-mlx-4bit").join("model.safetensors").is_file()
    {
        return Ok(("lm-mlx-4bit", WeightPrecision::Int4));
    }
    if root.join("lm").join("model.safetensors").is_file() {
        return Ok(("lm", preferred));
    }
    if root.join("lm-mlx-4bit").join("model.safetensors").is_file() {
        return Ok(("lm-mlx-4bit", WeightPrecision::Int4));
    }
    Err(CoreError::Manifest(
        "required language model directory (lm/model.safetensors or \
         lm-mlx-4bit/model.safetensors) not found"
            .to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    fn create_mock_model_tree(root: &Path) -> Result<(), std::io::Error> {
        fs::create_dir_all(root.join("lm/loop"))?;
        fs::create_dir_all(root.join("dit/tokenizer"))?;
        fs::create_dir_all(root.join("decoder"))?;

        fs::write(
            root.join("config.json"),
            r#"{"model":"ace-music-v1-flash"}"#,
        )?;
        fs::write(root.join("lm/model.safetensors"), b"stub")?;
        fs::write(root.join("lm/loop/weights.safetensors"), b"stub")?;
        fs::write(
            root.join("lm/loop/config.json"),
            r#"{"injection":"orthoinj","ortho_eps":1e-6}"#,
        )?;
        fs::write(root.join("dit/weights.safetensors"), b"stub")?;
        fs::write(
            root.join("dit/config.json"),
            r#"{"patch_size":1,"sampler":{"num_steps":50,"cfg_scale":1.0,"shift":1.0}}"#,
        )?;
        fs::write(root.join("decoder/weights.safetensors"), b"stub")?;
        fs::write(
            root.join("decoder/config.json"),
            r#"{"width":128,"latent_channels":128,"fft_size":4096,"hop_size":480,"samples_per_latent":1920,"chunk_frames":128,"chunk_overlap":32}"#,
        )?;
        Ok(())
    }

    #[test]
    fn test_should_load_valid_manifest_with_precision_fallback() {
        let dir = tempdir();
        assert!(dir.is_ok());
        if let Ok(dir) = dir {
            assert!(create_mock_model_tree(dir.path()).is_ok());
            let manifest = ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two);
            assert!(manifest.is_ok());
            if let Ok(m) = manifest {
                assert_eq!(m.resolved_precision, WeightPrecision::Int4);
                assert_eq!(m.loop_config.injection, "orthoinj");
                assert_eq!(m.decoder_config.fft_size, 4096);
                assert!(m.drafter_weights.is_none());
            }
        }
    }

    #[test]
    fn test_should_reject_path_traversal_components() {
        let dir = tempdir();
        assert!(dir.is_ok());
        if let Ok(dir) = dir {
            let err = safe_join_canonical(dir.path(), Path::new("../etc/passwd"));
            assert!(matches!(err, Err(CoreError::InvalidPath { .. })));
            let err_abs = safe_join_canonical(dir.path(), Path::new("/etc/passwd"));
            assert!(matches!(err_abs, Err(CoreError::InvalidPath { .. })));
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_should_reject_symlink_escaping_model_root() {
        let root = tempdir();
        let outside = tempdir();
        assert!(root.is_ok() && outside.is_ok());
        if let (Ok(root), Ok(outside)) = (root, outside) {
            assert!(create_mock_model_tree(root.path()).is_ok());
            let secret = outside.path().join("outside.safetensors");
            assert!(fs::write(&secret, b"outside").is_ok());
            assert!(fs::create_dir_all(root.path().join("drafter")).is_ok());
            assert!(
                std::os::unix::fs::symlink(&secret, root.path().join("drafter/model.safetensors"))
                    .is_ok()
            );
            let err = ModelManifest::load(root.path(), WeightPrecision::Int4, LoopDepth::Two);
            assert!(matches!(err, Err(CoreError::InvalidPath { .. })));
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_should_allow_huggingface_hub_blobs_symlinks() {
        let hub = tempdir();
        assert!(hub.is_ok());
        if let Ok(hub) = hub {
            let repo_dir = hub.path().join("models--ACE-Music--ACE-Music-V1-Flash");
            let blobs_dir = repo_dir.join("blobs");
            let snap_dir = repo_dir.join("snapshots/0123456789abcdef");
            assert!(fs::create_dir_all(&blobs_dir).is_ok());
            assert!(create_mock_model_tree(&snap_dir).is_ok());

            let blob_file = blobs_dir.join("deadbeef0123456789");
            assert!(fs::write(&blob_file, b"safetensors-blob").is_ok());
            let lm_weights = snap_dir.join("lm/model.safetensors");
            assert!(fs::remove_file(&lm_weights).is_ok());
            assert!(
                std::os::unix::fs::symlink("../../../blobs/deadbeef0123456789", &lm_weights)
                    .is_ok()
            );

            let manifest = ModelManifest::load(&snap_dir, WeightPrecision::Int4, LoopDepth::Two);
            assert!(manifest.is_ok());

            // Shared blob store: the repository's blob is itself a link into `<hub>/blobs`.
            let shared_dir = hub.path().join("blobs/de");
            assert!(fs::create_dir_all(&shared_dir).is_ok());
            assert!(fs::rename(&blob_file, shared_dir.join("adbeef")).is_ok());
            assert!(std::os::unix::fs::symlink("../../blobs/de/adbeef", &blob_file).is_ok());
            let manifest = ModelManifest::load(&snap_dir, WeightPrecision::Int4, LoopDepth::Two);
            assert!(manifest.is_ok());
        }
    }

    #[test]
    fn test_should_prefer_lm_mlx_4bit_for_int4_and_fallback_for_bf16() {
        let Ok(dir) = tempdir() else {
            return;
        };
        assert!(create_mock_model_tree(dir.path()).is_ok());
        let mlx_dir = dir.path().join("lm-mlx-4bit");
        assert!(fs::create_dir_all(mlx_dir.join("loop")).is_ok());
        assert!(fs::write(mlx_dir.join("model.safetensors"), b"mlx4").is_ok());
        assert!(fs::write(mlx_dir.join("tokenizer.json"), b"{}").is_ok());
        assert!(fs::write(mlx_dir.join("config.json"), b"{}").is_ok());
        assert!(fs::write(mlx_dir.join("loop/weights.safetensors"), b"loop").is_ok());
        assert!(
            fs::write(
                mlx_dir.join("loop/config.json"),
                br#"{"injection":"orthoinj","ortho_eps":1e-6}"#,
            )
            .is_ok()
        );

        let m_q4 = ModelManifest::load(dir.path(), WeightPrecision::Int4, LoopDepth::Two);
        assert!(m_q4.is_ok());
        if let Ok(m) = m_q4 {
            assert_eq!(m.resolved_precision, WeightPrecision::Int4);
            assert!(m.lm_weights.ends_with("lm-mlx-4bit/model.safetensors"));
        }

        let m_bf16 = ModelManifest::load(dir.path(), WeightPrecision::Bf16, LoopDepth::Two);
        assert!(m_bf16.is_ok());
        if let Ok(m) = m_bf16 {
            assert_eq!(m.resolved_precision, WeightPrecision::Bf16);
            assert!(m.lm_weights.ends_with("lm/model.safetensors"));
        }
    }
}
