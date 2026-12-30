//! Hugging Face Hub identifier validation, safe segment-encoded URL builders, HTTP client
//! construction, and `refs/*` parsing (`clade:RFC-159`).
#![forbid(unsafe_code)]

use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use reqwest::{
    Client,
    header::{HeaderValue, InvalidHeaderValue},
    redirect,
};
use secrecy::{ExposeSecret, SecretString};
use tensa_core::{BackendError, FileName, PathNameError, RepoPath};
use thiserror::Error;
use url::Url;

/// Default Hugging Face Hub base endpoint.
pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

/// Result alias for Hugging Face Hub operations.
pub type Result<T> = std::result::Result<T, HubError>;

/// Errors returned by [`crate`] validation, cache lookup, or HTTP transfer operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HubError {
    /// Repository ID was not a valid `<owner>/<name>` identifier.
    #[error("invalid Hugging Face repo ID {repo_id:?}: {reason}")]
    InvalidRepoId {
        /// Offending repository ID.
        repo_id: String,
        /// Reason validation failed.
        reason: &'static str,
    },

    /// Git revision / branch name failed validation.
    #[error("invalid Hugging Face revision {revision:?}: {reason}")]
    InvalidRevision {
        /// Offending revision string.
        revision: String,
        /// Reason validation failed.
        reason: &'static str,
    },

    /// Snapshot commit SHA failed validation.
    #[error("invalid Hugging Face snapshot commit SHA {sha:?}")]
    InvalidSnapshotSha {
        /// Offending SHA string.
        sha: String,
    },

    /// Content-addressed blob identifier failed validation.
    #[error("invalid Hugging Face blob ID {blob_id:?}")]
    InvalidBlobId {
        /// Offending blob ID string.
        blob_id: String,
    },

    /// Configured endpoint URL was invalid or insecure.
    #[error("invalid Hugging Face endpoint URL {endpoint:?}: {reason}")]
    InvalidEndpoint {
        /// Offending endpoint string.
        endpoint: String,
        /// Reason validation failed.
        reason: String,
    },

    /// External filename or repository path violated [`FileName`] / [`RepoPath`] invariants.
    #[error("{context}: {source}")]
    InvalidPathName {
        /// Where the untrusted path came from (e.g. `"model.safetensors.index.json"`).
        context: &'static str,
        /// Underlying validation error.
        #[source]
        source: PathNameError,
    },

    /// Token contained invalid HTTP header characters.
    #[error("HF_TOKEN contains invalid HTTP header characters")]
    InvalidAuthHeader(#[from] InvalidHeaderValue),

    /// Operation required network access while offline mode was enabled.
    #[error("{0}")]
    Offline(String),

    /// Remote Hub returned a non-success HTTP status code.
    #[error("HTTP {status} for {context}")]
    HttpStatus {
        /// HTTP status code.
        status: u16,
        /// Contextual description (repo/file).
        context: String,
    },

    /// Network transport error.
    #[error("{context}: {source}")]
    Network {
        /// Contextual description.
        context: String,
        /// Underlying reqwest error.
        #[source]
        source: reqwest::Error,
    },

    /// Transfer integrity failure (truncated body, empty file, invalid metadata).
    #[error("{0}")]
    Download(String),

    /// Failed to parse Hub metadata or index JSON.
    #[error("{context}: {source}")]
    Json {
        /// Contextual description.
        context: String,
        /// Underlying serde JSON error.
        #[source]
        source: serde_json::Error,
    },

    /// Local checkpoint validation error (symlink escape, dangling symlink, invalid index).
    #[error(transparent)]
    Checkpoint(#[from] BackendError),

    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Validates a Hugging Face repository ID (`<owner>/<name>`, strict ASCII allowlist).
///
/// # Errors
/// Returns [`HubError::InvalidRepoId`] if the format is invalid or contains traversal characters.
pub fn validate_repo_id(repo_id: &str) -> Result<(&str, &str)> {
    let Some((owner, name)) = repo_id.split_once('/') else {
        return Err(HubError::InvalidRepoId {
            repo_id: repo_id.to_owned(),
            reason: "expected `<org>/<model>`",
        });
    };
    if name.contains('/') {
        return Err(HubError::InvalidRepoId {
            repo_id: repo_id.to_owned(),
            reason: "too many `/` segments",
        });
    }
    for seg in [owner, name] {
        if seg.is_empty()
            || seg.len() > 128
            || seg == "."
            || seg == ".."
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(HubError::InvalidRepoId {
                repo_id: repo_id.to_owned(),
                reason: "segment contains disallowed characters or traversal",
            });
        }
    }
    Ok((owner, name))
}

/// Validates a git revision / branch / commit SHA against path-traversal characters.
///
/// # Errors
/// Returns [`HubError::InvalidRevision`] on empty, overly long, or unsafe revision strings.
pub fn validate_revision(rev: &str) -> Result<()> {
    if rev.is_empty() || rev.len() > 128 {
        return Err(HubError::InvalidRevision {
            revision: rev.to_owned(),
            reason: "length must be 1..=128 bytes",
        });
    }
    for seg in rev.split('/') {
        if seg.is_empty()
            || seg == "."
            || seg == ".."
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(HubError::InvalidRevision {
                revision: rev.to_owned(),
                reason: "segment contains disallowed characters or traversal",
            });
        }
    }
    Ok(())
}

/// Validates a single-segment snapshot directory name / commit SHA (`[A-Za-z0-9_-]{1,128}`).
///
/// # Errors
/// Returns [`HubError::InvalidSnapshotSha`] if `sha` contains slashes, dots, or unsafe characters.
pub fn validate_snapshot_sha(sha: &str) -> Result<()> {
    if sha.is_empty()
        || sha.len() > 128
        || !sha
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(HubError::InvalidSnapshotSha {
            sha: sha.to_owned(),
        });
    }
    Ok(())
}

/// Validates a content-addressed Hugging Face blob ID (40-hex git SHA1 or 64-hex LFS SHA256).
///
/// # Errors
/// Returns [`HubError::InvalidBlobId`] if `blob_id` is not a strict hex digest.
pub fn validate_blob_id(blob_id: &str) -> Result<()> {
    if !(40..=64).contains(&blob_id.len()) || !blob_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(HubError::InvalidBlobId {
            blob_id: blob_id.to_owned(),
        });
    }
    Ok(())
}

/// Validates the Hugging Face endpoint URL (`https://` required; loopback `http://` allowed for
/// local tests only).
///
/// # Errors
/// Returns [`HubError::InvalidEndpoint`] on malformed URLs, credentials, query/fragment, or
/// insecure non-loopback schemes.
pub fn validate_endpoint(raw: &str) -> Result<Url> {
    let trimmed = raw.trim();
    let url = Url::parse(trimmed).map_err(|e| HubError::InvalidEndpoint {
        endpoint: trimmed.to_owned(),
        reason: e.to_string(),
    })?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(HubError::InvalidEndpoint {
            endpoint: trimmed.to_owned(),
            reason: "must not contain credentials, query, or fragment".to_owned(),
        });
    }
    match url.scheme() {
        "https" => {}
        "http"
            if matches!(
                url.host_str(),
                Some("127.0.0.1" | "localhost" | "[::1]" | "::1")
            ) => {}
        other => {
            return Err(HubError::InvalidEndpoint {
                endpoint: trimmed.to_owned(),
                reason: format!(
                    "scheme `{other}` is not allowed (use https://, or http://localhost for local \
                     tests)"
                ),
            });
        }
    }
    if url.cannot_be_a_base() {
        return Err(HubError::InvalidEndpoint {
            endpoint: trimmed.to_owned(),
            reason: "URL cannot be a base".to_owned(),
        });
    }
    Ok(url)
}

/// Computes the canonical Hugging Face cache directory name (`models--<org>--<name>`).
#[must_use]
pub fn repo_cache_dirname(repo_id: &str) -> String {
    format!("models--{}", repo_id.replace('/', "--"))
}

/// Builds a validated Hugging Face model metadata API URL
/// (`<base>/api/models/<owner>/<name>/revision/<revision>?blobs=true`).
///
/// # Errors
/// Returns [`HubError`] if `repo_id` or `revision` is invalid or `base` cannot hold path segments.
pub fn build_hf_api_url(base: &Url, repo_id: &str, revision: &str) -> Result<Url> {
    let (owner, name) = validate_repo_id(repo_id)?;
    validate_revision(revision)?;
    let mut url = base.clone();
    {
        let mut segs = url
            .path_segments_mut()
            .map_err(|()| HubError::InvalidEndpoint {
                endpoint: base.to_string(),
                reason: "URL cannot be a base".to_owned(),
            })?;
        segs.pop_if_empty();
        segs.push("api")
            .push("models")
            .push(owner)
            .push(name)
            .push("revision");
        for part in revision.split('/') {
            segs.push(part);
        }
    }
    url.set_query(Some("blobs=true"));
    Ok(url)
}

/// Builds a validated Hugging Face file download URL by percent-encoding each segment of `path`
/// via [`Url::path_segments_mut`]. Never concatenates untrusted strings with `format!`.
///
/// # Errors
/// Returns [`HubError`] if `repo_id` or `rev_or_sha` is invalid or `base` cannot hold path
/// segments.
pub fn build_hf_resolve_url(
    base: &Url,
    repo_id: &str,
    rev_or_sha: &str,
    path: &RepoPath,
) -> Result<Url> {
    let (owner, name) = validate_repo_id(repo_id)?;
    validate_revision(rev_or_sha)?;
    let mut url = base.clone();
    {
        let mut segs = url
            .path_segments_mut()
            .map_err(|()| HubError::InvalidEndpoint {
                endpoint: base.to_string(),
                reason: "URL cannot be a base".to_owned(),
            })?;
        segs.pop_if_empty();
        segs.push(owner).push(name).push("resolve");
        for part in rev_or_sha.split('/') {
            segs.push(part);
        }
        for part in path.segments() {
            segs.push(part);
        }
    }
    Ok(url)
}

/// Builds a validated Hugging Face dataset file download URL by percent-encoding each segment of
/// `path` via [`Url::path_segments_mut`].
///
/// # Errors
/// Returns [`HubError`] if `repo_id` or `revision` is invalid or `base` cannot hold path segments.
pub fn build_hf_dataset_resolve_url(
    base: &Url,
    repo_id: &str,
    revision: &str,
    path: &RepoPath,
) -> Result<Url> {
    let (owner, name) = validate_repo_id(repo_id)?;
    validate_revision(revision)?;
    let mut url = base.clone();
    {
        let mut segs = url
            .path_segments_mut()
            .map_err(|()| HubError::InvalidEndpoint {
                endpoint: base.to_string(),
                reason: "URL cannot be a base".to_owned(),
            })?;
        segs.pop_if_empty();
        segs.push("datasets").push(owner).push(name).push("resolve");
        for part in revision.split('/') {
            segs.push(part);
        }
        for part in path.segments() {
            segs.push(part);
        }
    }
    Ok(url)
}

/// Resolves the default Hugging Face Hub cache root directory (`HF_HUB_CACHE` /
/// `HUGGINGFACE_HUB_CACHE` / `HF_HOME/hub` / `~/.cache/huggingface/hub`).
#[must_use]
pub fn default_hf_cache_dir() -> PathBuf {
    for var in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"] {
        if let Ok(dir) = std::env::var(var)
            && !dir.trim().is_empty()
        {
            return PathBuf::from(dir.trim());
        }
    }
    if let Ok(hf_home) = std::env::var("HF_HOME")
        && !hf_home.trim().is_empty()
    {
        return PathBuf::from(hf_home.trim()).join("hub");
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("huggingface").join("hub")
}

/// Reads a cached Hugging Face token from `$HF_HOME/token` or `~/.cache/huggingface/token`.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn read_hf_token_file() -> Option<String> {
    let token_path = if let Ok(hf_home) = std::env::var("HF_HOME")
        && !hf_home.trim().is_empty()
    {
        PathBuf::from(hf_home.trim()).join("token")
    } else {
        let home = std::env::var_os("HOME")?;
        PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("token")
    };
    let text = fs::read_to_string(token_path).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Resolves a Hugging Face bearer token from `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or the local
/// Hugging Face token file.
#[must_use]
pub fn resolve_hf_token() -> Option<SecretString> {
    std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or_else(read_hf_token_file)
        .map(SecretString::from)
}

/// Validates a `refs/<revision>` target string (commit SHA or `"local"`) as a plain [`FileName`].
#[must_use]
pub fn parse_ref_target(raw: &str) -> Option<FileName> {
    let trimmed = raw.trim();
    FileName::parse(trimmed).ok()
}

/// Reads and validates `<repo_dir>/refs/<revision>` as a single-segment [`FileName`].
///
/// Rejects traversal payloads such as `../../evil`, absolute paths, slashes, and control
/// characters while preserving compatibility with both commit SHAs and `"local"`.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn read_validated_ref(repo_dir: &Path, revision: &str) -> Option<FileName> {
    validate_revision(revision).ok()?;
    let ref_path = repo_dir.join("refs").join(revision);
    let raw = fs::read_to_string(ref_path).ok()?;
    parse_ref_target(&raw)
}

/// Redirect policy refusing HTTPS -> HTTP downgrades and capping redirect hops at 10.
#[must_use]
pub fn no_downgrade_redirect_policy() -> redirect::Policy {
    redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 10 {
            return attempt.error("too many redirects");
        }
        let was_https = attempt.previous().iter().any(|u| u.scheme() == "https");
        if was_https && attempt.url().scheme() != "https" {
            return attempt.error("refusing insecure redirect downgrade from https to http");
        }
        attempt.follow()
    })
}

/// Builds a hardened `reqwest::Client` with timeouts and [`no_downgrade_redirect_policy`].
///
/// # Errors
/// Returns [`HubError::Network`] if the TLS/HTTP client cannot be initialized.
pub fn build_http_client(
    user_agent: &str,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> Result<Client> {
    Client::builder()
        .connect_timeout(connect_timeout)
        .read_timeout(read_timeout)
        .redirect(no_downgrade_redirect_policy())
        .user_agent(user_agent)
        .build()
        .map_err(|source| HubError::Network {
            context: "failed to initialize HTTPS client".to_owned(),
            source,
        })
}

/// Builds a redacted `Authorization: Bearer <token>` header value.
///
/// # Errors
/// Returns [`HubError::InvalidAuthHeader`] if the token contains non-header characters.
pub fn bearer_header(token: &SecretString) -> Result<HeaderValue> {
    let mut val = HeaderValue::from_str(&format!("Bearer {}", token.expose_secret()))?;
    val.set_sensitive(true);
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_percent_encode_special_chars_in_resolve_url() {
        let base = validate_endpoint("https://huggingface.co").unwrap();
        let path = RepoPath::parse("dir name/model#1?v=2.safetensors").unwrap();
        let url = build_hf_resolve_url(&base, "org/model", "main", &path).unwrap();
        assert_eq!(url.query(), None);
        assert_eq!(url.fragment(), None);
        assert_eq!(
            url.as_str(),
            "https://huggingface.co/org/model/resolve/main/dir%20name/model%231%3Fv=2.safetensors"
        );
    }

    #[test]
    fn test_should_validate_ref_targets_and_reject_traversal() {
        assert_eq!(
            parse_ref_target("local\n").map(FileName::into_string),
            Some("local".to_owned())
        );
        assert_eq!(
            parse_ref_target("0123456789abcdef0123456789abcdef01234567\n")
                .map(FileName::into_string),
            Some("0123456789abcdef0123456789abcdef01234567".to_owned())
        );
        assert!(parse_ref_target("").is_none());
        assert!(parse_ref_target("../escape").is_none());
        assert!(parse_ref_target("..").is_none());
        assert!(parse_ref_target("/etc/passwd").is_none());
        assert!(parse_ref_target("a/b").is_none());
    }
}
