//! Immutable safe artifact contract (`tensa.artifact/1`, `clade:DES-553` §1).
//!
//! Every trained model, PEFT LoRA adapter, quantized QAT export, distilled student, merged
//! checkpoint, Context Cartridge, or Router bundle can be sealed with a cryptographic
//! `tensa_artifact.json` manifest that records:
//! - Per-file SHA-256 checksums and exact byte lengths (rejecting symlinks, path traversal, and
//!   unsafe pickle/executable extensions).
//! - Base model identifier, revision, and architecture family.
//! - Chat template source hash (`chat_template_source_sha256`), prompt fingerprint
//!   (`prompt_sha256`), tokenizer fingerprint (`tokenizer_sha256`), and a canonical rendered probe
//!   (`probe.render_sha256`).
//!
//! On inference load (`CausalLmInferenceEngine` / `tensa serve`), [`verify_artifact_dir`] checks
//! file integrity AND re-renders the canonical probe with the serving model's live chat template,
//! catching silent newline/template drift before a single token is served.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Component, Path},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use crate::{
    data::ChatMessage,
    error::{LmTrainError, Result},
    template::ChatTemplate,
};

/// Canonical schema version identifier for Tensa immutable safe artifacts.
pub const ARTIFACT_SCHEMA_V1: &str = "tensa.artifact/1";

/// Manifest filename written inside every sealed artifact directory.
pub const ARTIFACT_MANIFEST_FILE: &str = "tensa_artifact.json";

const MAX_ARTIFACT_FILES: usize = 512;
const MAX_WALK_DEPTH: usize = 3;
const MAX_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;

/// File extensions explicitly forbidden inside safe Tensa artifact directories (pickle / native
/// code / executable payloads).
const FORBIDDEN_EXTENSIONS: &[&str] = &[
    "pkl", "pickle", "pt", "pth", "bin", "ckpt", "dill", "joblib", "so", "dylib", "dll", "exe",
    "sh", "bat", "ps1", "py",
];

/// Artifact payload category recorded in `tensa_artifact.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    /// HuggingFace PEFT LoRA / DoRA adapter bundle.
    PeftLora,
    /// Full-parameter fine-tuned BF16/F16/F32 checkpoint.
    FullWeights,
    /// Quantization-Aware Trained (Group-STE Q4/Q8) exported checkpoint.
    QuantizedQat,
    /// Knowledge-distilled student checkpoint.
    DistilledStudent,
    /// Offline-merged or ensemble-merged standalone checkpoint.
    MergedModel,
    /// Context Cartridge soft-prefix bundle.
    Cartridge,
    /// Truncated-depth Model Router bundle.
    Router,
    /// Calibrated classifier / Strands Decider head bundle.
    DeciderHead,
}

/// Deterministic chat-rendering probe embedded in `tensa_artifact.json` to prevent train/serve
/// template drift.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactProbe {
    /// Canonical multi-turn probe conversation.
    pub messages: Vec<ChatMessage>,
    /// Whether `add_generation_prompt` was enabled when rendering the probe.
    pub add_generation_prompt: bool,
    /// Exact rendered string produced during training/export.
    pub rendered_text: String,
    /// Lowercase hex SHA-256 digest of `rendered_text` UTF-8 bytes.
    pub render_sha256: String,
    /// Optional token IDs produced by the training tokenizer on `rendered_text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<u32>>,
}

/// Per-file integrity entry inside [`ArtifactManifestV1`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactFileEntry {
    /// Lowercase hex SHA-256 digest of the file bytes.
    pub sha256: String,
    /// Exact file size in bytes.
    pub bytes: u64,
}

/// Optional validation / benchmark scorecard attached to an artifact at export time.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactEvalSummary {
    /// Final held-out validation negative log-likelihood (NLL), if measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_nll: Option<f64>,
    /// Pre-training baseline validation NLL, if measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_val_nll: Option<f64>,
    /// Pairwise LLM-as-a-Judge win rate in `[0.0, 1.0]`, if evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_win_rate: Option<f64>,
    /// Additional scalar evaluation metrics.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metrics: BTreeMap<String, f64>,
}

/// Immutable safe artifact manifest (`tensa_artifact.json`, schema `tensa.artifact/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactManifestV1 {
    /// Must equal [`ARTIFACT_SCHEMA_V1`].
    pub schema: String,
    /// Artifact payload category.
    pub kind: ArtifactKind,
    /// Canonical HuggingFace `model_type` (e.g. `qwen3`, `gemma4`, `nemotron_h`, `qwen4`).
    pub model_type: String,
    /// Base model repository ID or local directory identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_id: Option<String>,
    /// Optional immutable base model revision / commit SHA.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_revision: Option<String>,
    /// Lowercase hex SHA-256 of the Jinja chat template source string.
    pub chat_template_source_sha256: String,
    /// Lowercase hex SHA-256 binding template source, BOS/EOS tokens, and default system prompt.
    pub prompt_sha256: String,
    /// Lowercase hex SHA-256 of the rendered canonical probe string.
    pub render_sha256: String,
    /// Optional lowercase hex SHA-256 of `tokenizer.json` bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    /// Optional default system prompt baked into training.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Canonical probe used for load-time train/serve template verification.
    pub probe: ArtifactProbe,
    /// Relative path -> SHA-256 + byte length for every file sealed in this artifact directory.
    pub files: BTreeMap<String, ArtifactFileEntry>,
    /// Completed optimizer steps at export time.
    pub step: u64,
    /// Optional count of trainable parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainable_params: Option<u64>,
    /// Optional evaluation scorecard recorded at export time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_summary: Option<ArtifactEvalSummary>,
    /// UTC creation timestamp in whole seconds since Unix epoch.
    pub created_unix_secs: u64,
}

/// Inputs required to seal an artifact directory with [`seal_artifact_dir`].
#[derive(Debug, Clone)]
pub struct SealArtifactParams<'a> {
    /// Artifact payload category.
    pub kind: ArtifactKind,
    /// Canonical HuggingFace `model_type`.
    pub model_type: &'a str,
    /// Base model identifier or path string.
    pub base_model_id: Option<&'a str>,
    /// Optional immutable base model revision.
    pub base_model_revision: Option<&'a str>,
    /// Chat template used during training.
    pub chat_template: &'a ChatTemplate,
    /// Optional tokenizer for recording `tokenizer_sha256` and probe token IDs.
    pub tokenizer: Option<&'a Tokenizer>,
    /// Optional raw `tokenizer.json` path for hashing `tokenizer_sha256`.
    pub tokenizer_json_path: Option<&'a Path>,
    /// Completed optimizer steps.
    pub step: u64,
    /// Optional trainable parameter count.
    pub trainable_params: Option<u64>,
    /// Optional evaluation scorecard.
    pub eval_summary: Option<ArtifactEvalSummary>,
}

/// Verification policy passed to [`verify_artifact_dir`].
#[derive(Debug, Clone, Default)]
pub struct ArtifactVerifyOptions {
    /// When `true`, reject legacy directories that lack `tensa_artifact.json`.
    /// When `false` (default), allow legacy directories after safety checks and emit a warning.
    pub strict: bool,
    /// Optional serving-side chat template used to verify probe rendering bit-for-bit.
    pub expected_template: Option<ChatTemplate>,
    /// Optional serving-side `tokenizer.json` SHA-256 digest.
    pub expected_tokenizer_sha256: Option<String>,
    /// Optional serving-side `model_type` to match against the manifest.
    pub expected_model_type: Option<String>,
}

/// Outcome returned by [`verify_artifact_dir`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactVerifyReport {
    /// `true` when all applicable security, checksum, and probe checks succeeded.
    pub verified: bool,
    /// `true` when the directory had no `tensa_artifact.json` and passed in non-strict legacy
    /// compatibility mode.
    pub legacy_compat: bool,
    /// Verified schema string if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// Verified artifact kind if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<ArtifactKind>,
    /// Number of files hashed and verified.
    pub files_checked: usize,
    /// Whether the canonical chat-template probe was verified against `expected_template`.
    pub probe_verified: bool,
    /// Whether `tokenizer_sha256` was verified against `expected_tokenizer_sha256`.
    pub tokenizer_verified: bool,
    /// Human-readable non-fatal warnings (e.g. legacy compat mode).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Loads a HuggingFace `tokenizer.json` file and encodes `text` into token IDs (no extra special
/// tokens added, matching rendered chat templates).
///
/// # Errors
/// Propagates tokenizer load or encoding errors.
pub fn encode_text_with_tokenizer_file(tok_path: &Path, text: &str) -> Result<Vec<u32>> {
    let tok = Tokenizer::from_file(tok_path)
        .map_err(|e| LmTrainError::Config(format!("load tokenizer {}: {e}", tok_path.display())))?;
    let enc = tok
        .encode(text, false)
        .map_err(|e| LmTrainError::Config(format!("encode text: {e}")))?;
    Ok(enc.get_ids().to_vec())
}

/// Computes lowercase hex SHA-256 of an in-memory byte slice.
#[must_use]
pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    bytes_to_lower_hex(digest.as_slice())
}

/// Streams a file from disk and returns `(sha256_hex, byte_len)`.
///
/// # Errors
/// Propagates I/O errors.
#[allow(clippy::disallowed_types)]
pub fn sha256_hex_file(path: &Path) -> Result<(String, u64)> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    let digest = hasher.finalize();
    Ok((bytes_to_lower_hex(digest.as_slice()), total))
}

/// Returns the deterministic canonical probe messages used across all `tensa.artifact/1` bundles.
#[must_use]
pub fn canonical_probe_messages() -> Vec<ChatMessage> {
    vec![
        ChatMessage {
            role: "user".to_owned(),
            content: "Tensa artifact probe: reply OK.".to_owned(),
        },
        ChatMessage {
            role: "assistant".to_owned(),
            content: "OK".to_owned(),
        },
        ChatMessage {
            role: "user".to_owned(),
            content: "Confirm template checksum.".to_owned(),
        },
    ]
}

/// Computes `(chat_template_source_sha256, prompt_sha256)` for a [`ChatTemplate`].
#[must_use]
pub fn compute_template_digests(template: &ChatTemplate) -> (String, String) {
    let source_sha = sha256_hex_bytes(template.source().as_bytes());
    let mut h = Sha256::new();
    h.update(b"tensa.prompt.v1\0");
    h.update(template.source().as_bytes());
    h.update(b"\0bos=");
    h.update(template.bos_token().as_bytes());
    h.update(b"\0eos=");
    h.update(template.eos_token().as_bytes());
    h.update(b"\0sys=");
    if let Some(sys) = template.system_prompt() {
        h.update(sys.as_bytes());
    }
    let digest = h.finalize();
    let prompt_sha = bytes_to_lower_hex(digest.as_slice());
    (source_sha, prompt_sha)
}

/// Builds a canonical [`ArtifactProbe`] by rendering [`canonical_probe_messages`] with `template`.
///
/// # Errors
/// Propagates template rendering errors.
pub fn build_artifact_probe(
    template: &ChatTemplate,
    tokenizer: Option<&Tokenizer>,
) -> Result<ArtifactProbe> {
    let messages = canonical_probe_messages();
    let rendered_text = template.render(&messages, true)?;
    let render_sha256 = sha256_hex_bytes(rendered_text.as_bytes());
    let token_ids = tokenizer
        .and_then(|tok| tok.encode(rendered_text.as_str(), false).ok())
        .map(|enc| enc.get_ids().to_vec());
    Ok(ArtifactProbe {
        messages,
        add_generation_prompt: true,
        rendered_text,
        render_sha256,
        token_ids,
    })
}

/// Validates a relative path key inside an artifact directory (no `..`, root, prefix, NUL, or
/// forbidden extension).
fn validate_artifact_rel_path(rel: &str) -> Result<()> {
    if rel.is_empty() || rel.len() > 512 || rel.contains('\0') {
        return Err(LmTrainError::InvalidInput(format!(
            "invalid artifact relative path `{rel}`"
        )));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(LmTrainError::InvalidInput(format!(
            "artifact path must be relative, got `{rel}`"
        )));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(LmTrainError::InvalidInput(format!(
                    "unsafe path component in artifact entry `{rel}`"
                )));
            }
        }
    }
    if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if FORBIDDEN_EXTENSIONS.contains(&lower.as_str()) {
            return Err(LmTrainError::InvalidInput(format!(
                "forbidden unsafe file extension `.{lower}` in artifact entry `{rel}`"
            )));
        }
    }
    Ok(())
}

/// Walks an artifact directory safely (rejecting symlinks and forbidden extensions) and returns
/// relative paths of all regular files.
#[allow(clippy::disallowed_methods)]
fn collect_safe_artifact_files(root: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut stack = vec![(root.to_path_buf(), String::new(), 0usize)];
    while let Some((dir, prefix, depth)) = stack.pop() {
        if depth > MAX_WALK_DEPTH {
            return Err(LmTrainError::InvalidInput(format!(
                "artifact directory exceeds maximum nesting depth ({MAX_WALK_DEPTH}): {}",
                dir.display()
            )));
        }
        let rd = fs::read_dir(&dir)?;
        for entry in rd {
            let entry = entry?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path)?;
            if meta.file_type().is_symlink() {
                return Err(LmTrainError::InvalidInput(format!(
                    "symlinks are forbidden inside safe Tensa artifacts: {}",
                    path.display()
                )));
            }
            let name = entry.file_name().to_string_lossy().to_string();
            // Skip internal atomic-seal temp file so a crashed prior seal never corrupts the list.
            if depth == 0 && name == ".tensa_artifact.json.tmp" {
                continue;
            }
            let rel = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            if meta.is_dir() {
                stack.push((path, rel, depth + 1));
            } else if meta.is_file() {
                validate_artifact_rel_path(&rel)?;
                if out.len() >= MAX_ARTIFACT_FILES {
                    return Err(LmTrainError::InvalidInput(format!(
                        "artifact exceeds maximum file count ({MAX_ARTIFACT_FILES})"
                    )));
                }
                out.push(rel);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Seals an artifact directory by hashing all safe files and atomically writing
/// `tensa_artifact.json` (`schema = "tensa.artifact/1"`).
///
/// # Errors
/// Returns an error if the directory contains symlinks, forbidden extensions, unreadable files,
/// or template rendering fails.
#[allow(clippy::disallowed_methods)]
pub fn seal_artifact_dir(
    dir: &Path,
    params: &SealArtifactParams<'_>,
) -> Result<ArtifactManifestV1> {
    if !dir.is_dir() {
        return Err(LmTrainError::InvalidInput(format!(
            "artifact directory does not exist: {}",
            dir.display()
        )));
    }
    let rel_files = collect_safe_artifact_files(dir)?;
    let mut files = BTreeMap::new();
    for rel in rel_files {
        if rel == ARTIFACT_MANIFEST_FILE {
            continue;
        }
        let (sha256, bytes) = sha256_hex_file(&dir.join(&rel))?;
        files.insert(rel, ArtifactFileEntry { sha256, bytes });
    }

    let (chat_template_source_sha256, prompt_sha256) =
        compute_template_digests(params.chat_template);
    let probe = build_artifact_probe(params.chat_template, params.tokenizer)?;
    let tokenizer_sha256 = match params.tokenizer_json_path {
        Some(p) if p.is_file() => Some(sha256_hex_file(p)?.0),
        _ => {
            let candidate = dir.join("tokenizer.json");
            if candidate.is_file() {
                Some(sha256_hex_file(&candidate)?.0)
            } else {
                None
            }
        }
    };
    let created_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let manifest = ArtifactManifestV1 {
        schema: ARTIFACT_SCHEMA_V1.to_owned(),
        kind: params.kind,
        model_type: params.model_type.to_owned(),
        base_model_id: params.base_model_id.map(str::to_owned),
        base_model_revision: params.base_model_revision.map(str::to_owned),
        chat_template_source_sha256,
        prompt_sha256,
        render_sha256: probe.render_sha256.clone(),
        tokenizer_sha256,
        system_prompt: params.chat_template.system_prompt().map(str::to_owned),
        probe,
        files,
        step: params.step,
        trainable_params: params.trainable_params,
        eval_summary: params.eval_summary.clone(),
        created_unix_secs,
    };

    let json_bytes = serde_json::to_vec_pretty(&manifest)?;
    let tmp_path = dir.join(".tensa_artifact.json.tmp");
    let dst_path = dir.join(ARTIFACT_MANIFEST_FILE);
    fs::write(&tmp_path, json_bytes)?;
    fs::rename(&tmp_path, &dst_path)?;
    Ok(manifest)
}

/// Re-hashes all safe files inside an already-sealed artifact directory and atomically updates
/// `tensa_artifact.json`, preserving all original cryptographic metadata (schema, kind, base
/// model, template probe, tokenizer digest, step, and eval summary).
///
/// Returns `Ok(None)` if `dir` does not contain a `tensa_artifact.json` manifest yet.
///
/// # Errors
/// Returns an error if the existing manifest is invalid or if any file in `dir` violates artifact
/// safety rules (symlinks, forbidden extensions, unreadable files).
#[allow(clippy::disallowed_methods)]
pub fn reseal_artifact_files(dir: &Path) -> Result<Option<ArtifactManifestV1>> {
    let Some(mut manifest) = read_artifact_manifest(dir)? else {
        return Ok(None);
    };
    let rel_files = collect_safe_artifact_files(dir)?;
    let mut files = BTreeMap::new();
    for rel in rel_files {
        if rel == ARTIFACT_MANIFEST_FILE {
            continue;
        }
        let (sha256, bytes) = sha256_hex_file(&dir.join(&rel))?;
        files.insert(rel, ArtifactFileEntry { sha256, bytes });
    }
    manifest.files = files;

    let json_bytes = serde_json::to_vec_pretty(&manifest)?;
    let tmp_path = dir.join(".tensa_artifact.json.tmp");
    let dst_path = dir.join(ARTIFACT_MANIFEST_FILE);
    fs::write(&tmp_path, json_bytes)?;
    fs::rename(&tmp_path, &dst_path)?;
    Ok(Some(manifest))
}

/// Reads `tensa_artifact.json` from `dir`, returning `Ok(None)` when absent.
///
/// # Errors
/// Returns an error if the manifest exists but is malformed, oversized, or a symlink.
#[allow(clippy::disallowed_methods)]
pub fn read_artifact_manifest(dir: &Path) -> Result<Option<ArtifactManifestV1>> {
    let manifest_path = dir.join(ARTIFACT_MANIFEST_FILE);
    match fs::symlink_metadata(&manifest_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(LmTrainError::InvalidInput(format!(
                    "manifest symlink forbidden: {}",
                    manifest_path.display()
                )));
            }
            if !meta.is_file() || meta.len() > MAX_MANIFEST_BYTES {
                return Err(LmTrainError::InvalidInput(format!(
                    "invalid or oversized manifest: {}",
                    manifest_path.display()
                )));
            }
            let text = fs::read_to_string(&manifest_path)?;
            let manifest: ArtifactManifestV1 = serde_json::from_str(&text)?;
            Ok(Some(manifest))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(LmTrainError::Io(e)),
    }
}

/// Verifies an artifact directory's security hygiene, per-file SHA-256 digests, and (when
/// provided) serving-side chat template probe and tokenizer fingerprint.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] or [`LmTrainError::Weight`] on any security violation,
/// checksum mismatch, missing file, or template/tokenizer drift.
#[allow(clippy::disallowed_methods)]
pub fn verify_artifact_dir(
    dir: &Path,
    options: &ArtifactVerifyOptions,
) -> Result<ArtifactVerifyReport> {
    if !dir.is_dir() {
        return Err(LmTrainError::InvalidInput(format!(
            "artifact directory does not exist: {}",
            dir.display()
        )));
    }

    // Always enforce baseline safety hygiene (no symlinks, no pickle/native payloads).
    let actual_files = collect_safe_artifact_files(dir)?;

    let Some(manifest) = read_artifact_manifest(dir)? else {
        if options.strict {
            return Err(LmTrainError::InvalidInput(format!(
                "missing required `{ARTIFACT_MANIFEST_FILE}` in `{}` (strict verification enabled)",
                dir.display()
            )));
        }
        return Ok(ArtifactVerifyReport {
            verified: true,
            legacy_compat: true,
            schema: None,
            kind: None,
            files_checked: actual_files.len(),
            probe_verified: false,
            tokenizer_verified: false,
            warnings: vec![format!(
                "legacy artifact `{}` has no `{ARTIFACT_MANIFEST_FILE}`; loaded in compatibility \
                 mode",
                dir.display()
            )],
        });
    };

    if manifest.schema != ARTIFACT_SCHEMA_V1 {
        return Err(LmTrainError::InvalidInput(format!(
            "unsupported artifact schema `{}` (expected `{ARTIFACT_SCHEMA_V1}`)",
            manifest.schema
        )));
    }

    if let Some(expected_mt) = options.expected_model_type.as_deref()
        && !manifest.model_type.eq_ignore_ascii_case(expected_mt)
    {
        return Err(LmTrainError::Config(format!(
            "artifact model_type mismatch: artifact was trained on `{}` but serving model is \
             `{expected_mt}`",
            manifest.model_type
        )));
    }

    // Self-consistency check on embedded probe digest.
    let recomputed_probe_sha = sha256_hex_bytes(manifest.probe.rendered_text.as_bytes());
    if recomputed_probe_sha != manifest.probe.render_sha256
        || manifest.render_sha256 != manifest.probe.render_sha256
    {
        return Err(LmTrainError::Weight {
            name: ARTIFACT_MANIFEST_FILE.to_owned(),
            reason: "corrupted probe render_sha256 inside artifact manifest".to_owned(),
        });
    }

    if manifest.files.len() > MAX_ARTIFACT_FILES {
        return Err(LmTrainError::InvalidInput(format!(
            "artifact manifest lists {} files, exceeding safety cap ({MAX_ARTIFACT_FILES})",
            manifest.files.len()
        )));
    }

    // Reject unmanifested extra files added after sealing (prevents silent template/weight
    // injection).
    for rel in &actual_files {
        if rel == ARTIFACT_MANIFEST_FILE {
            continue;
        }
        if !manifest.files.contains_key(rel) {
            return Err(LmTrainError::Weight {
                name: rel.clone(),
                reason: "unmanifested file present inside sealed artifact directory".to_owned(),
            });
        }
    }

    // Verify every file listed in the manifest exists and matches exact SHA-256 + length.
    let mut files_checked = 0usize;
    for (rel, expected) in &manifest.files {
        validate_artifact_rel_path(rel)?;
        let full = dir.join(rel);
        let meta = fs::symlink_metadata(&full).map_err(|_| LmTrainError::Weight {
            name: rel.clone(),
            reason: "sealed artifact file is missing".to_owned(),
        })?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(LmTrainError::Weight {
                name: rel.clone(),
                reason: "sealed artifact entry is not a regular file".to_owned(),
            });
        }
        let (actual_sha, actual_bytes) = sha256_hex_file(&full)?;
        if actual_bytes != expected.bytes || actual_sha != expected.sha256 {
            return Err(LmTrainError::Weight {
                name: rel.clone(),
                reason: format!(
                    "SHA-256 checksum mismatch (expected {} / {} B, got {} / {} B)",
                    expected.sha256, expected.bytes, actual_sha, actual_bytes
                ),
            });
        }
        files_checked += 1;
    }

    // Verify serving-side chat template renders the exact same probe text bit-for-bit.
    let mut probe_verified = false;
    if let Some(serving_template) = options.expected_template.as_ref() {
        let live_rendered = serving_template.render(
            &manifest.probe.messages,
            manifest.probe.add_generation_prompt,
        )?;
        let live_sha = sha256_hex_bytes(live_rendered.as_bytes());
        if live_sha != manifest.probe.render_sha256 {
            return Err(LmTrainError::Config(format!(
                "chat template drift detected for `{}`: training probe render_sha256={} != \
                 serving render_sha256={} (verify chat_template.jinja, BOS/EOS tokens, and system \
                 prompt match training)",
                dir.display(),
                manifest.probe.render_sha256,
                live_sha
            )));
        }
        probe_verified = true;
    }

    // Verify tokenizer SHA-256 when both manifest and serving model supply one.
    let mut tokenizer_verified = false;
    if let (Some(art_tok), Some(srv_tok)) = (
        manifest.tokenizer_sha256.as_deref(),
        options.expected_tokenizer_sha256.as_deref(),
    ) {
        if art_tok != srv_tok {
            return Err(LmTrainError::Config(format!(
                "tokenizer mismatch for `{}`: artifact tokenizer_sha256={art_tok} != serving \
                 tokenizer_sha256={srv_tok}",
                dir.display()
            )));
        }
        tokenizer_verified = true;
    }

    Ok(ArtifactVerifyReport {
        verified: true,
        legacy_compat: false,
        schema: Some(manifest.schema),
        kind: Some(manifest.kind),
        files_checked,
        probe_verified,
        tokenizer_verified,
        warnings: Vec::new(),
    })
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
mod tests {
    use super::*;

    #[test]
    fn test_should_seal_and_verify_artifact_with_probe_and_reject_tamper() {
        let tmp = tempfile::tempdir().expect("tempdir");
        fs::write(tmp.path().join("adapter_model.safetensors"), b"fake-st-v1")
            .expect("write weights");
        fs::write(tmp.path().join("adapter_config.json"), b"{\"r\": 16}").expect("write cfg");

        let tmpl = ChatTemplate::fallback_chatml().with_system_prompt(Some("You are precise."));
        let manifest = seal_artifact_dir(
            tmp.path(),
            &SealArtifactParams {
                kind: ArtifactKind::PeftLora,
                model_type: "qwen3",
                base_model_id: Some("Qwen/Qwen3-0.6B"),
                base_model_revision: Some("rev-abc123"),
                chat_template: &tmpl,
                tokenizer: None,
                tokenizer_json_path: None,
                step: 42,
                trainable_params: Some(1024),
                eval_summary: Some(ArtifactEvalSummary {
                    val_nll: Some(0.42),
                    before_val_nll: Some(1.15),
                    judge_win_rate: Some(0.85),
                    metrics: BTreeMap::new(),
                }),
            },
        )
        .expect("seal artifact");
        assert_eq!(manifest.schema, ARTIFACT_SCHEMA_V1);
        assert_eq!(manifest.files.len(), 2);

        // Exact template + model_type verification passes.
        let ok = verify_artifact_dir(
            tmp.path(),
            &ArtifactVerifyOptions {
                strict: true,
                expected_template: Some(tmpl.clone()),
                expected_tokenizer_sha256: None,
                expected_model_type: Some("qwen3".to_owned()),
            },
        )
        .expect("verify ok");
        assert!(ok.verified);
        assert!(!ok.legacy_compat);
        assert!(ok.probe_verified);
        assert_eq!(ok.files_checked, 2);

        // Post-export metadata files (`README.md`, `metrics.jsonl`, `train_config.json`) written
        // after initial sealing must verify cleanly once `reseal_artifact_files` runs, while
        // subsequent tampering is still caught.
        fs::write(tmp.path().join("README.md"), b"# Model Card\n").expect("write readme");
        fs::write(tmp.path().join("metrics.jsonl"), b"{\"step\":1}\n").expect("write metrics");
        let resealed = reseal_artifact_files(tmp.path())
            .expect("reseal ok")
            .expect("manifest present");
        assert_eq!(resealed.files.len(), 4);
        assert_eq!(resealed.step, 42);
        let ok_after = verify_artifact_dir(
            tmp.path(),
            &ArtifactVerifyOptions {
                strict: true,
                expected_template: Some(tmpl.clone()),
                expected_tokenizer_sha256: None,
                expected_model_type: Some("qwen3".to_owned()),
            },
        )
        .expect("verify after reseal");
        assert_eq!(ok_after.files_checked, 4);
        fs::write(tmp.path().join("README.md"), b"# Tampered\n").expect("tamper readme");
        assert!(
            verify_artifact_dir(
                tmp.path(),
                &ArtifactVerifyOptions {
                    strict: true,
                    expected_template: Some(tmpl.clone()),
                    expected_tokenizer_sha256: None,
                    expected_model_type: Some("qwen3".to_owned()),
                },
            )
            .is_err()
        );
        // Restore original README before subsequent template-drift check.
        fs::write(tmp.path().join("README.md"), b"# Model Card\n").expect("restore readme");

        // Template drift (single newline difference!) must be rejected.
        let drifted = ChatTemplate::from_source(
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n\n{% endfor %}",
            "",
            "",
        )
        .expect("drifted template");
        let err = verify_artifact_dir(
            tmp.path(),
            &ArtifactVerifyOptions {
                strict: true,
                expected_template: Some(drifted),
                expected_tokenizer_sha256: None,
                expected_model_type: Some("qwen3".to_owned()),
            },
        )
        .expect_err("must reject template drift");
        assert!(err.to_string().contains("chat template drift"));

        // Weight tampering must be rejected.
        fs::write(tmp.path().join("adapter_model.safetensors"), b"tampered!!")
            .expect("tamper weights");
        let err = verify_artifact_dir(
            tmp.path(),
            &ArtifactVerifyOptions {
                strict: true,
                expected_template: Some(tmpl),
                expected_tokenizer_sha256: None,
                expected_model_type: Some("qwen3".to_owned()),
            },
        )
        .expect_err("must reject tamper");
        assert!(err.to_string().contains("SHA-256 checksum mismatch"));
    }

    #[test]
    fn test_should_reject_pickle_and_symlinks_and_allow_legacy_non_strict() {
        let tmp = tempfile::tempdir().expect("tempdir");
        fs::write(tmp.path().join("adapter_model.safetensors"), b"legacy-ok")
            .expect("write legacy");

        // Legacy dir passes in non-strict mode with a warning, fails in strict mode.
        let compat = verify_artifact_dir(tmp.path(), &ArtifactVerifyOptions::default())
            .expect("legacy compat");
        assert!(compat.verified);
        assert!(compat.legacy_compat);
        assert_eq!(compat.warnings.len(), 1);

        let strict_err = verify_artifact_dir(
            tmp.path(),
            &ArtifactVerifyOptions {
                strict: true,
                ..ArtifactVerifyOptions::default()
            },
        )
        .expect_err("strict must reject missing manifest");
        assert!(strict_err.to_string().contains("missing required"));

        // Pickle payload must be rejected even in non-strict mode!
        fs::write(tmp.path().join("evil.pkl"), b"pickle").expect("write pkl");
        let pkl_err = verify_artifact_dir(tmp.path(), &ArtifactVerifyOptions::default())
            .expect_err("must reject pickle");
        assert!(
            pkl_err
                .to_string()
                .contains("forbidden unsafe file extension")
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_should_reject_symlink_inside_artifact() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let outside = tmp.path().join("outside.txt");
        let art = tmp.path().join("art");
        fs::create_dir_all(&art).expect("mkdir");
        fs::write(&outside, b"secret").expect("write");
        std::os::unix::fs::symlink(&outside, art.join("leak.json")).expect("symlink");
        let err = verify_artifact_dir(&art, &ArtifactVerifyOptions::default())
            .expect_err("must reject symlink");
        assert!(err.to_string().contains("symlinks are forbidden"));
    }
}
