//! Hugging Face Hub one-click push (`tensa push` & `--push-to-hub`) over pure Rust `reqwest`:
//! creates the target repo if missing, classifies files via `/preupload/main`, uploads binary/large
//! files through Git-LFS batch + presigned PUT, and commits atomically via `/commit/main` NDJSON.

use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use reqwest::{
    StatusCode,
    header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue},
};
use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    bearer_header, build_http_client, client_version, parse_endpoint_url, validate_hf_repo_id,
};

const MAX_UPLOAD_FILES: usize = 256;
const MAX_UPLOAD_DEPTH: usize = 4;
const MAX_REGULAR_INLINE_BYTES: u64 = 10 * 1024 * 1024;

/// Options for pushing a local model/adapter directory or dataset file/directory to HuggingFace
/// Hub.
#[derive(Debug, Clone)]
pub struct PushHubOptions {
    /// Local file or directory to upload.
    pub source_path: PathBuf,
    /// Target Hugging Face repository ID (`owner/name`).
    pub repo_id: String,
    /// `true` to push as a dataset repo (`datasets/<repo_id>`), `false` for a model repo.
    pub is_dataset: bool,
    /// Create repository as private if it does not yet exist.
    pub private: bool,
    /// Commit summary message.
    pub commit_message: String,
    /// Hugging Face Hub endpoint (`HF_ENDPOINT` or `https://huggingface.co`).
    pub endpoint: String,
    /// Required Hugging Face write token (`HF_TOKEN`).
    pub token: SecretString,
}

/// Summary of a completed Hugging Face Hub push.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PushHubReport {
    /// Target repository ID (`owner/name`).
    pub repo_id: String,
    /// Public/private repository web URL.
    pub repo_url: String,
    /// Commit URL returned by the Hub API (if provided).
    pub commit_url: Option<String>,
    /// Number of regular inline files committed.
    pub regular_files: usize,
    /// Number of LFS files uploaded and committed.
    pub lfs_files: usize,
    /// Total bytes uploaded across all files.
    pub total_bytes: u64,
}

#[derive(Debug)]
struct LocalUploadFile {
    rel_path: String,
    abs_path: PathBuf,
    size: u64,
}

#[derive(Debug, Deserialize)]
struct PreuploadResponse {
    files: Vec<PreuploadFileDecision>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PreuploadFileDecision {
    path: String,
    upload_mode: String,
    #[serde(default)]
    should_ignore: bool,
}

#[derive(Debug, Deserialize)]
struct LfsBatchResponse {
    objects: Vec<LfsBatchObject>,
}

#[derive(Debug, Deserialize)]
struct LfsBatchObject {
    oid: String,
    #[serde(default)]
    actions: Option<LfsBatchActions>,
    #[serde(default)]
    error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct LfsBatchActions {
    #[serde(default)]
    upload: Option<LfsActionTarget>,
    #[serde(default)]
    verify: Option<LfsActionTarget>,
}

#[derive(Debug, Deserialize)]
struct LfsActionTarget {
    href: String,
    #[serde(default)]
    header: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CommitResponse {
    #[serde(default)]
    commit_url: Option<String>,
}

/// Synchronous wrapper around [`push_to_hf_hub`] for CLI commands (`tensa push`, `--push-to-hub`).
pub fn push_to_hf_hub_blocking(opts: &PushHubOptions) -> Result<PushHubReport> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("failed to initialize async runtime for HuggingFace push")?;
    rt.block_on(push_to_hf_hub(opts))
}

/// Resolves the Hugging Face write token from the given environment variable (default `HF_TOKEN`).
pub fn require_hf_token(env_name: &str) -> Result<SecretString> {
    let val = std::env::var(env_name).unwrap_or_default();
    if val.trim().is_empty() {
        bail!(
            "missing HuggingFace write token: set `{env_name}` (create a write token at \
             https://huggingface.co/settings/tokens)"
        );
    }
    Ok(SecretString::from(val.trim().to_owned()))
}

/// Uploads a local adapter/model directory or dataset file/directory to Hugging Face Hub using
/// pure Rust (`POST /api/repos/create` -> `/preupload/main` -> Git-LFS batch PUT -> `/commit/main`
/// NDJSON).
#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
pub async fn push_to_hf_hub(opts: &PushHubOptions) -> Result<PushHubReport> {
    let (owner, name) = validate_hf_repo_id(&opts.repo_id)?;
    let base_url = parse_endpoint_url(&opts.endpoint)?;
    let base_str = base_url.as_str().trim_end_matches('/');

    let files = collect_upload_files(&opts.source_path)?;
    if files.is_empty() {
        bail!("nothing to push at `{}`", opts.source_path.display());
    }

    let client = build_http_client()?;
    let auth = bearer_header(&opts.token)?;
    let repo_type = if opts.is_dataset { "dataset" } else { "model" };
    let type_plural = if opts.is_dataset {
        "datasets"
    } else {
        "models"
    };

    // 1. Ensure repository exists (409 Conflict = already exists -> OK).
    let create_url = format!("{base_str}/api/repos/create");
    let create_body = serde_json::json!({
        "type": repo_type,
        "name": name,
        "organization": owner,
        "private": opts.private,
    });
    let create_resp = client
        .post(&create_url)
        .header(AUTHORIZATION, auth.clone())
        .json(&create_body)
        .send()
        .await
        .with_context(|| format!("failed to create HuggingFace repo `{}`", opts.repo_id))?;
    if !create_resp.status().is_success() && create_resp.status() != StatusCode::CONFLICT {
        let status = create_resp.status();
        let body = create_resp.text().await.unwrap_or_default();
        bail!(
            "failed to create HuggingFace {repo_type} repo `{}` (HTTP {status}): {body}",
            opts.repo_id
        );
    }

    // 2. Preupload classification (regular inline vs LFS).
    let mut preupload_files = Vec::with_capacity(files.len());
    for f in &files {
        let sample = read_file_sample_b64(&f.abs_path)?;
        preupload_files.push(serde_json::json!({
            "path": f.rel_path,
            "size": f.size,
            "sample": sample,
        }));
    }
    let preupload_url = format!(
        "{base_str}/api/{type_plural}/{}/preupload/main",
        opts.repo_id
    );
    let pre_resp = client
        .post(&preupload_url)
        .header(AUTHORIZATION, auth.clone())
        .json(&serde_json::json!({ "files": preupload_files }))
        .send()
        .await
        .with_context(|| format!("preupload request failed for `{}`", opts.repo_id))?;
    if !pre_resp.status().is_success() {
        let status = pre_resp.status();
        let body = pre_resp.text().await.unwrap_or_default();
        bail!("HuggingFace preupload failed (HTTP {status}): {body}");
    }
    let pre_parsed: PreuploadResponse = pre_resp
        .json()
        .await
        .context("failed to parse HuggingFace preupload JSON")?;

    let mut decisions: BTreeMap<String, PreuploadFileDecision> = BTreeMap::new();
    for d in pre_parsed.files {
        decisions.insert(d.path.clone(), d);
    }

    // Partition into LFS vs regular files.
    let mut lfs_entries: Vec<(&LocalUploadFile, String)> = Vec::new();
    let mut regular_entries: Vec<&LocalUploadFile> = Vec::new();

    for f in &files {
        let decision = decisions.get(&f.rel_path);
        if decision.is_some_and(|d| d.should_ignore) {
            continue;
        }
        let is_lfs = decision.is_some_and(|d| d.upload_mode.eq_ignore_ascii_case("lfs"))
            || f.size > MAX_REGULAR_INLINE_BYTES;
        if is_lfs {
            let oid = sha256_file_hex(&f.abs_path)?;
            lfs_entries.push((f, oid));
        } else {
            regular_entries.push(f);
        }
    }

    // 3. Upload LFS objects via Git-LFS batch API.
    if !lfs_entries.is_empty() {
        let lfs_prefix = if opts.is_dataset { "datasets/" } else { "" };
        let batch_url = format!(
            "{base_str}/{lfs_prefix}{}.git/info/lfs/objects/batch",
            opts.repo_id
        );
        let batch_objs: Vec<serde_json::Value> = lfs_entries
            .iter()
            .map(|(f, oid)| serde_json::json!({ "oid": oid, "size": f.size }))
            .collect();
        let batch_resp = client
            .post(&batch_url)
            .header(AUTHORIZATION, auth.clone())
            .header(ACCEPT, "application/vnd.git-lfs+json")
            .header(CONTENT_TYPE, "application/vnd.git-lfs+json")
            .json(&serde_json::json!({
                "operation": "upload",
                "transfers": ["basic"],
                "hash_algo": "sha256",
                "objects": batch_objs,
            }))
            .send()
            .await
            .with_context(|| format!("LFS batch request failed at `{batch_url}`"))?;
        if !batch_resp.status().is_success() {
            let status = batch_resp.status();
            let body = batch_resp.text().await.unwrap_or_default();
            bail!("HuggingFace LFS batch API failed (HTTP {status}): {body}");
        }
        let batch: LfsBatchResponse = batch_resp
            .json()
            .await
            .context("failed to parse LFS batch JSON")?;

        let mut by_oid: BTreeMap<&str, &LocalUploadFile> = BTreeMap::new();
        for (f, oid) in &lfs_entries {
            by_oid.insert(oid.as_str(), *f);
        }

        for obj in batch.objects {
            if let Some(err) = obj.error {
                bail!("LFS batch rejected object `{}`: {err}", obj.oid);
            }
            let Some(file) = by_oid.get(obj.oid.as_str()).copied() else {
                continue;
            };
            if let Some(actions) = obj.actions {
                if let Some(upload) = actions.upload {
                    let bytes = tokio::fs::read(&file.abs_path).await?;
                    let mut headers = HeaderMap::new();
                    for (k, v) in &upload.header {
                        if let (Ok(hn), Ok(hv)) = (
                            HeaderName::from_bytes(k.as_bytes()),
                            HeaderValue::from_str(v),
                        ) {
                            headers.insert(hn, hv);
                        }
                    }
                    let put_resp = client
                        .put(&upload.href)
                        .headers(headers)
                        .body(bytes)
                        .send()
                        .await
                        .with_context(|| {
                            format!("LFS upload PUT failed for `{}`", file.rel_path)
                        })?;
                    if !put_resp.status().is_success() {
                        let status = put_resp.status();
                        let body = put_resp.text().await.unwrap_or_default();
                        bail!(
                            "LFS upload PUT failed for `{}` (HTTP {status}): {body}",
                            file.rel_path
                        );
                    }
                }
                if let Some(verify) = actions.verify {
                    let mut headers = HeaderMap::new();
                    for (k, v) in &verify.header {
                        if let (Ok(hn), Ok(hv)) = (
                            HeaderName::from_bytes(k.as_bytes()),
                            HeaderValue::from_str(v),
                        ) {
                            headers.insert(hn, hv);
                        }
                    }
                    let ver_resp = client
                        .post(&verify.href)
                        .headers(headers)
                        .json(&serde_json::json!({ "oid": obj.oid, "size": file.size }))
                        .send()
                        .await
                        .with_context(|| format!("LFS verify failed for `{}`", file.rel_path))?;
                    if !ver_resp.status().is_success() {
                        let status = ver_resp.status();
                        let body = ver_resp.text().await.unwrap_or_default();
                        bail!(
                            "LFS verify failed for `{}` (HTTP {status}): {body}",
                            file.rel_path
                        );
                    }
                }
            }
        }
    }

    // 4. Commit all files atomically via NDJSON.
    let mut ndjson = String::new();
    let header_line = serde_json::json!({
        "key": "header",
        "value": {
            "summary": opts.commit_message,
            "description": format!("Uploaded by tensa {}", client_version()),
        }
    });
    ndjson.push_str(&serde_json::to_string(&header_line)?);
    ndjson.push('\n');

    let mut total_bytes = 0_u64;
    for f in &regular_entries {
        let bytes = tokio::fs::read(&f.abs_path).await?;
        total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        let content_b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let line = serde_json::json!({
            "key": "file",
            "value": {
                "content": content_b64,
                "path": f.rel_path,
                "encoding": "base64",
            }
        });
        ndjson.push_str(&serde_json::to_string(&line)?);
        ndjson.push('\n');
    }
    for (f, oid) in &lfs_entries {
        total_bytes = total_bytes.saturating_add(f.size);
        let line = serde_json::json!({
            "key": "lfsFile",
            "value": {
                "path": f.rel_path,
                "algo": "sha256",
                "oid": oid,
                "size": f.size,
            }
        });
        ndjson.push_str(&serde_json::to_string(&line)?);
        ndjson.push('\n');
    }

    let commit_url = format!("{base_str}/api/{type_plural}/{}/commit/main", opts.repo_id);
    let commit_resp = client
        .post(&commit_url)
        .header(AUTHORIZATION, auth)
        .header(CONTENT_TYPE, "application/x-ndjson")
        .body(ndjson)
        .send()
        .await
        .with_context(|| format!("HuggingFace commit request failed for `{}`", opts.repo_id))?;
    if !commit_resp.status().is_success() {
        let status = commit_resp.status();
        let body = commit_resp.text().await.unwrap_or_default();
        bail!("HuggingFace commit failed (HTTP {status}): {body}");
    }
    let commit_parsed: CommitResponse = commit_resp
        .json()
        .await
        .unwrap_or(CommitResponse { commit_url: None });

    let repo_url = if opts.is_dataset {
        format!("{base_str}/datasets/{}", opts.repo_id)
    } else {
        format!("{base_str}/{}", opts.repo_id)
    };

    Ok(PushHubReport {
        repo_id: opts.repo_id.clone(),
        repo_url,
        commit_url: commit_parsed.commit_url,
        regular_files: regular_entries.len(),
        lfs_files: lfs_entries.len(),
        total_bytes,
    })
}

#[allow(clippy::disallowed_methods)]
fn collect_upload_files(source: &Path) -> Result<Vec<LocalUploadFile>> {
    let meta = fs::metadata(source)
        .with_context(|| format!("push source `{}` does not exist", source.display()))?;
    if meta.is_file() {
        let name = source
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| anyhow::anyhow!("invalid source filename `{}`", source.display()))?;
        return Ok(vec![LocalUploadFile {
            rel_path: name.to_owned(),
            abs_path: source.to_path_buf(),
            size: meta.len(),
        }]);
    }
    if !meta.is_dir() {
        bail!(
            "push source `{}` is neither a regular file nor directory",
            source.display()
        );
    }

    let mut out = Vec::new();
    walk_upload_dir(source, source, 0, &mut out)?;
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

#[allow(clippy::disallowed_methods)]
fn walk_upload_dir(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<LocalUploadFile>,
) -> Result<()> {
    if depth > MAX_UPLOAD_DEPTH {
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let sm = fs::symlink_metadata(&p)?;
        if sm.file_type().is_symlink() {
            continue;
        }
        if sm.is_dir() {
            walk_upload_dir(root, &p, depth + 1, out)?;
        } else if sm.is_file() {
            if out.len() >= MAX_UPLOAD_FILES {
                bail!("push directory exceeds maximum file limit ({MAX_UPLOAD_FILES})");
            }
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            out.push(LocalUploadFile {
                rel_path: rel,
                abs_path: p,
                size: sm.len(),
            });
        }
    }
    Ok(())
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn read_file_sample_b64(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut buf = [0_u8; 512];
    let n = file.read(&mut buf)?;
    let sample = buf.get(..n).unwrap_or(&[]);
    Ok(base64::engine::general_purpose::STANDARD.encode(sample))
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if let Some(chunk) = buf.get(..n) {
            hasher.update(chunk);
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}
