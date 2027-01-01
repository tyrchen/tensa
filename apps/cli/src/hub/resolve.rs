//! Local cache lookup, legacy directory migration, and resumable Hugging Face downloads.
#![forbid(unsafe_code)]

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use tensa_hub::{
    DownloadFilter, HubOptions, download_repo_files as hub_download_repo_files,
    find_cached_snapshot, find_cached_tokenizer as hub_find_cached_tokenizer,
    is_complete_exact_files, is_complete_model_snapshot, repo_cache_dirname,
    validate_repo_id as hub_validate_repo_id, validate_revision as hub_validate_revision,
};

use super::catalog::{DEFAULT_TOKENIZER_REPO, find_preset};

/// Offline lookup for a previously cached Hugging Face snapshot of `repo_id` in
/// `~/.cache/huggingface/hub` containing `config.json`.
#[cfg(any(
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr",
    feature = "tts",
    feature = "cosyvoice3",
    feature = "svg"
))]
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn find_cached_hf_snapshot(repo_id: &str) -> Option<PathBuf> {
    find_cached_hf_snapshot_with_files(repo_id, &["config.json"])
}

/// Offline lookup for a previously cached Hugging Face snapshot of `repo_id` in
/// `~/.cache/huggingface/hub` containing every relative path in `required_files`.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn find_cached_hf_snapshot_with_files(
    repo_id: &str,
    required_files: &[&str],
) -> Option<PathBuf> {
    let opts = HubOptions::from_env(None, true);
    let cache_dir = opts.resolved_cache_dir();
    find_cached_snapshot(&cache_dir, repo_id, "main", |candidate| {
        is_complete_exact_files(candidate, required_files)
    })
}

/// Silently migrates a legacy standalone model directory (e.g.
/// `~/.acemusic/models/ACE-Music-V1-Flash` or `~/.cache/ltx/models/LTX-2.5`) into the unified
/// Hugging Face Hub cache (`~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/local`)
/// using an atomic filesystem rename (zero extra disk space on APFS/same-volume filesystems) and
/// leaves a backward-compatible symlink at `legacy_dir`.
///
/// Idempotent: if a complete HF cache snapshot already exists, or `legacy_dir` is already a
/// symlink or incomplete, this returns the existing HF snapshot (or `None`) without modifying
/// disk state.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn migrate_legacy_model_dir_to_hf_cache(
    legacy_dir: &Path,
    repo_id: &str,
    required_files: &[&str],
) -> Option<PathBuf> {
    if let Some(existing) = find_cached_hf_snapshot_with_files(repo_id, required_files) {
        return Some(existing);
    }
    let meta = fs::symlink_metadata(legacy_dir).ok()?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return None;
    }
    let complete = required_files
        .iter()
        .all(|rel| fs::metadata(legacy_dir.join(rel)).is_ok_and(|m| m.is_file() && m.len() > 0));
    if !complete {
        return None;
    }

    let opts = HubOptions::from_env(None, true);
    let repo_dir = opts.resolved_cache_dir().join(repo_cache_dirname(repo_id));
    let snapshots_dir = repo_dir.join("snapshots");
    let refs_dir = repo_dir.join("refs");
    let blobs_dir = repo_dir.join("blobs");
    let dest = snapshots_dir.join("local");
    if dest.exists() {
        return None;
    }
    if fs::create_dir_all(&snapshots_dir).is_err()
        || fs::create_dir_all(&refs_dir).is_err()
        || fs::create_dir_all(&blobs_dir).is_err()
    {
        return None;
    }

    match fs::rename(legacy_dir, &dest) {
        Ok(()) => {
            let _ = fs::write(refs_dir.join("main"), "local");
            #[cfg(unix)]
            {
                let _ = std::os::unix::fs::symlink(&dest, legacy_dir);
            }
            tracing::info!(
                repo = %repo_id,
                from = %legacy_dir.display(),
                to = %dest.display(),
                "migrated legacy model directory into unified Hugging Face cache"
            );
            Some(dest)
        }
        Err(err) => {
            tracing::warn!(
                repo = %repo_id,
                from = %legacy_dir.display(),
                to = %dest.display(),
                error = %err,
                "could not rename legacy model directory into Hugging Face cache; keeping original path"
            );
            None
        }
    }
}

/// Resolved local paths ready to pass into `ServerConfig`.
#[derive(Debug, Clone)]
pub struct ResolvedModelPaths {
    /// Local directory containing `config.json` and `.safetensors` weights.
    pub model_dir: PathBuf,
    /// Resolved `tokenizer.json` path (present for LLM / tokenizer-bearing models).
    pub tokenizer_path: Option<PathBuf>,
    /// Optional `chat_template.jinja` path (sibling of `tokenizer_path` if present).
    pub chat_template_path: Option<PathBuf>,
    /// Canonical source label (preset repo ID or local path).
    pub source_label: String,
    /// Whether this resolution satisfied entirely from local disk/cache without downloading.
    pub from_cache: bool,
}

#[allow(clippy::disallowed_methods)]
fn find_cached_snapshot_for_filter(
    cache_dir: &Path,
    repo_id: &str,
    revision: &str,
    filter: DownloadFilter<'_>,
) -> Option<(PathBuf, u64)> {
    let found = find_cached_snapshot(cache_dir, repo_id, revision, |dir| match filter {
        DownloadFilter::FullModel | DownloadFilter::CausalLm => is_complete_model_snapshot(dir),
        DownloadFilter::TokenizerOnly => dir.join("tokenizer.json").is_file(),
        DownloadFilter::ExactFiles(files) => is_complete_exact_files(dir, files),
    })?;
    let bytes = tensa_hub::dir_size_bytes(&found);
    Some((found, bytes))
}

/// Checks whether a local snapshot already holds `tokenizer.json` (used for lightweight companion
/// tokenizer cache hits without requiring full model weights in that repo).
#[must_use]
pub fn find_cached_tokenizer(cache_dir: &Path, repo_id: &str, revision: &str) -> Option<PathBuf> {
    hub_find_cached_tokenizer(cache_dir, repo_id, revision)
}

/// Resolves a user-supplied model spec (preset name, local path, or HF `org/repo`) together with
/// its tokenizer (`explicit_tokenizer` or auto-resolved companion tokenizer), automatically
/// downloading any missing files from Hugging Face Hub unless `opts.offline` is `true`.
///
/// # Errors
///
/// Returns an error if validation fails, the model is missing in `--offline` mode, or download
/// fails.
pub async fn resolve_or_download_model(
    model_spec: &str,
    explicit_tokenizer: Option<&Path>,
    explicit_chat_template: Option<&Path>,
    opts: &HubOptions,
) -> Result<ResolvedModelPaths> {
    let trimmed = model_spec.trim();
    if trimmed.is_empty() {
        bail!("model specification must be non-empty");
    }
    hub_validate_revision(&opts.revision).map_err(|e| anyhow::anyhow!("{e}"))?;
    let cache_dir = opts.resolved_cache_dir();

    // Case 1: Explicit existing local directory.
    let as_path = Path::new(trimmed);
    let (model_dir, companion_repo, requires_root_tokenizer, source_label, mut from_cache) =
        if as_path.is_dir() {
            (
                as_path.to_path_buf(),
                Some(DEFAULT_TOKENIZER_REPO),
                true,
                as_path.display().to_string(),
                true,
            )
        } else {
            if looks_like_local_path(trimmed) {
                bail!(
                    "local model directory `{trimmed}` does not exist (pass a valid directory, a \
                     preset like `oq4e-mtp` / `ace-music` / `ltx`, or a Hugging Face repo ID like \
                     `org/model`)"
                );
            }
            let (repo_id, companion, filter, requires_tok) =
                if let Some(preset) = find_preset(trimmed) {
                    let filter = match preset.required_files {
                        Some(files) => DownloadFilter::ExactFiles(files),
                        None => DownloadFilter::FullModel,
                    };
                    (
                        preset.repo_id.to_owned(),
                        preset.companion_tokenizer_repo,
                        filter,
                        preset.requires_root_tokenizer,
                    )
                } else {
                    hub_validate_repo_id(trimmed).map_err(|e| anyhow::anyhow!("{e}"))?;
                    (
                        trimmed.to_owned(),
                        Some(DEFAULT_TOKENIZER_REPO),
                        DownloadFilter::FullModel,
                        true,
                    )
                };

            if opts.check_updates && opts.offline {
                bail!("cannot combine `--update` with `--offline`");
            }

            let (resolved_dir, companion, requires_tok, resolved_repo, was_latest) = if !opts
                .check_updates
                && let Some((cached_dir, _)) =
                    find_cached_snapshot_for_filter(&cache_dir, &repo_id, &opts.revision, filter)
            {
                tracing::info!(
                    repo = %repo_id,
                    dir = %cached_dir.display(),
                    "using cached Hugging Face model snapshot"
                );
                (cached_dir, companion, requires_tok, repo_id, true)
            } else {
                if opts.offline {
                    bail!(
                        "model `{repo_id}` is not present in local cache ({}) and `--offline` is \
                         set; run `tensa pull {trimmed}` while online first",
                        cache_dir.display()
                    );
                }
                let (downloaded, was_already_latest) =
                    download_repo_files(&repo_id, &cache_dir, opts, filter)
                        .await
                        .with_context(|| {
                            format!("failed to download model `{repo_id}` from Hugging Face")
                        })?;
                (
                    downloaded,
                    companion,
                    requires_tok,
                    repo_id,
                    was_already_latest,
                )
            };

            // Community MLX CosyVoice3 packs omit S3TokenizerV3; pull the companion
            // `mlx-community/S3TokenizerV3` repo automatically so Flow DiT always gets acoustic
            // prompt_mel conditioning and ZeroShot mode works out of the box.
            if resolved_repo.starts_with("mlx-community/Fun-CosyVoice3-")
                && !opts.offline
                && find_cached_snapshot_for_filter(
                    &cache_dir,
                    "mlx-community/S3TokenizerV3",
                    "main",
                    DownloadFilter::FullModel,
                )
                .is_none()
            {
                let mut s3_opts = opts.clone();
                s3_opts.revision = "main".to_owned();
                if let Err(err) = download_repo_files(
                    "mlx-community/S3TokenizerV3",
                    &cache_dir,
                    &s3_opts,
                    DownloadFilter::FullModel,
                )
                .await
                {
                    tracing::warn!(
                        error = %err,
                        "optional companion mlx-community/S3TokenizerV3 download failed; \
                         CosyVoice3 will run in cross-lingual fallback mode"
                    );
                }
            }
            (
                resolved_dir,
                companion,
                requires_tok,
                resolved_repo,
                was_latest,
            )
        };

    // Resolve tokenizer.json (explicit -> inside model_dir -> companion HF repo when required).
    let tokenizer_path = if let Some(explicit) = explicit_tokenizer {
        if !explicit.is_file() {
            bail!("explicit tokenizer file not found: {}", explicit.display());
        }
        Some(explicit.to_path_buf())
    } else if model_dir.join("tokenizer.json").is_file() {
        Some(model_dir.join("tokenizer.json"))
    } else if !requires_root_tokenizer {
        let nested_lm_tok = model_dir.join("lm").join("tokenizer.json");
        nested_lm_tok.is_file().then_some(nested_lm_tok)
    } else {
        let tok_repo = companion_repo.unwrap_or(DEFAULT_TOKENIZER_REPO);
        if !opts.check_updates
            && let Some(cached_tok) = find_cached_tokenizer(&cache_dir, tok_repo, "main")
        {
            tracing::info!(
                repo = %tok_repo,
                path = %cached_tok.display(),
                "using cached companion tokenizer"
            );
            Some(cached_tok)
        } else {
            if opts.offline {
                bail!(
                    "tokenizer.json not found in {} or companion cache `{tok_repo}` (`--offline` \
                     is set)",
                    model_dir.display()
                );
            }
            let mut tok_opts = opts.clone();
            tok_opts.revision = "main".to_owned();
            let (tok_dir, tok_was_cached) = download_repo_files(
                tok_repo,
                &cache_dir,
                &tok_opts,
                DownloadFilter::TokenizerOnly,
            )
            .await
            .with_context(|| format!("failed to download companion tokenizer from `{tok_repo}`"))?;
            if !tok_was_cached {
                from_cache = false;
            }
            let tok_file = tok_dir.join("tokenizer.json");
            if !tok_file.is_file() {
                bail!(
                    "companion repo `{tok_repo}` did not provide tokenizer.json at {}",
                    tok_file.display()
                );
            }
            Some(tok_file)
        }
    };

    let chat_template_path = if let Some(explicit) = explicit_chat_template {
        if !explicit.is_file() {
            bail!(
                "explicit chat template file not found: {}",
                explicit.display()
            );
        }
        Some(explicit.to_path_buf())
    } else {
        let sibling = tokenizer_path
            .as_deref()
            .and_then(Path::parent)
            .map(|p| p.join("chat_template.jinja"))
            .filter(|p| p.is_file());
        sibling.or_else(|| {
            let in_model = model_dir.join("chat_template.jinja");
            in_model.is_file().then_some(in_model)
        })
    };

    Ok(ResolvedModelPaths {
        model_dir,
        tokenizer_path,
        chat_template_path,
        source_label,
        from_cache,
    })
}

async fn download_repo_files(
    repo_id: &str,
    cache_dir: &Path,
    opts: &HubOptions,
    filter: DownloadFilter<'_>,
) -> Result<(PathBuf, bool)> {
    let downloaded = hub_download_repo_files(repo_id, cache_dir, opts, filter)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let label = match filter {
        DownloadFilter::FullModel | DownloadFilter::ExactFiles(_) | DownloadFilter::CausalLm => {
            "model"
        }
        DownloadFilter::TokenizerOnly => "tokenizer",
    };
    if !downloaded.was_already_latest {
        let mut stderr = std::io::stderr().lock();
        if downloaded.reused_files > 0 {
            let _ = writeln!(
                stderr,
                "Updated {label} `{repo_id}` (reused {} unchanged files [{}], downloaded {} \
                 changed files) -> {}",
                downloaded.reused_files,
                format_bytes(downloaded.reused_bytes),
                downloaded.downloaded_files,
                downloaded.snapshot_dir.display()
            );
        } else {
            let _ = writeln!(
                stderr,
                "Downloaded {label} `{repo_id}` ({} files) -> {}",
                downloaded.downloaded_files,
                downloaded.snapshot_dir.display()
            );
        }
    }
    Ok((downloaded.snapshot_dir, downloaded.was_already_latest))
}

fn looks_like_local_path(spec: &str) -> bool {
    spec.starts_with('/')
        || spec.starts_with("./")
        || spec.starts_with("../")
        || spec.starts_with("~/")
        || spec == "."
        || spec == ".."
}

/// Formats a byte count into a human-readable string (e.g. `28.9 GB`).
#[must_use]
pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    #[allow(clippy::cast_precision_loss)]
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else {
        format!("{bytes} B")
    }
}
