//! Manifest inspection, SHA-256 integrity verification, eval gate summarization, and bounded
//! filesystem scanning for `tensa.artifact/1` directories.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path as FsPath, PathBuf},
};

use axum::http::StatusCode;
use tensa_lm_train::{
    ARTIFACT_MANIFEST_FILE, ArtifactKind, ArtifactManifestV1, ArtifactVerifyOptions,
    read_artifact_manifest, sha256_hex_bytes, sha256_hex_file, verify_artifact_dir,
};

use super::{
    ArtifactEvalGateSummary, ArtifactFileDigest, ArtifactIntegrityStatus, ArtifactRegistryEntry,
    EvalGateStatus, PromotionRecord,
};

const MAX_SCAN_DEPTH: usize = 4;
const MAX_SCAN_DIRS: usize = 256;

fn classify_artifact(manifest: &ArtifactManifestV1) -> (&'static str, &'static str) {
    let mt = manifest.model_type.to_ascii_lowercase();
    if mt.contains("asr") {
        return ("asr", "ASR");
    }
    if mt.contains("reranker") {
        return ("reranker", "Reranker");
    }
    if manifest.files.keys().any(|k| {
        k.rsplit('.')
            .next()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    }) {
        return ("gguf", "GGUF");
    }
    match manifest.kind {
        ArtifactKind::PeftLora => ("peft_lora", "LLM LoRA"),
        ArtifactKind::FullWeights => ("full_weights", "Full Weights"),
        ArtifactKind::QuantizedQat => ("quantized_qat", "QAT"),
        ArtifactKind::DistilledStudent => ("distilled_student", "Distilled"),
        ArtifactKind::MergedModel => ("merged_model", "Merged"),
        ArtifactKind::Cartridge => ("cartridge", "Cartridge"),
        ArtifactKind::Router => ("router", "Router"),
        ArtifactKind::DeciderHead => ("decider_head", "Decider Head"),
    }
}

pub(super) fn infer_promotion_target(
    requested: Option<&str>,
    kind: &str,
) -> Result<String, (StatusCode, &'static str, String)> {
    match requested.map(str::trim).filter(|s| !s.is_empty()) {
        None | Some("auto") => Ok(match kind {
            "cartridge" => "cartridge".to_owned(),
            "router" => "router".to_owned(),
            "peft_lora" => "lora".to_owned(),
            _ => "model".to_owned(),
        }),
        Some(t @ ("lora" | "cartridge" | "router" | "model")) => Ok(t.to_owned()),
        Some(other) => Err((
            StatusCode::BAD_REQUEST,
            "invalid_target",
            format!(
                "invalid promote target `{other}` (expected auto, lora, cartridge, router, or \
                 model)"
            ),
        )),
    }
}

#[allow(clippy::disallowed_methods)]
fn extract_eval_gate_summary(
    dir: &FsPath,
    manifest: &ArtifactManifestV1,
) -> ArtifactEvalGateSummary {
    let mut summary = ArtifactEvalGateSummary::default();
    if let Some(ref es) = manifest.eval_summary {
        summary.val_nll = es.val_nll;
        summary.before_val_nll = es.before_val_nll;
        summary.judge_win_rate = es.judge_win_rate;
        summary.metrics = es.metrics.clone();
    }

    // 1. Explicit eval_gate.json (TaskEvalGateReport schema) takes highest precedence.
    let gate_file = dir.join("eval_gate.json");
    if gate_file.is_file()
        && let Ok(raw) = std::fs::read_to_string(&gate_file)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(passed) = val.get("gatePassed").and_then(serde_json::Value::as_bool)
    {
        summary.status = if passed {
            EvalGateStatus::Passed
        } else {
            EvalGateStatus::Failed
        };
        summary.pass_rate = val.get("passRate").and_then(serde_json::Value::as_f64);
        summary.regressions = val
            .get("regressions")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        summary.reason = val
            .get("reason")
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned)
            .or_else(|| {
                if !passed {
                    Some(
                        "deterministic eval gate did not meet pass-rate or regression threshold"
                            .to_owned(),
                    )
                } else {
                    None
                }
            });
        return summary;
    }

    // 2. Check manifest eval_summary scalar gate signals.
    if let Some(&gp) = summary.metrics.get("gate_passed") {
        let regs = summary.metrics.get("regressions").copied().unwrap_or(0.0);
        summary.pass_rate = summary.metrics.get("pass_rate").copied();
        if regs >= 0.0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let r_usize = regs.round() as usize;
            if summary.metrics.contains_key("regressions") {
                summary.regressions = Some(r_usize);
            }
        }
        if gp < 0.5 || regs > 0.0 {
            summary.status = EvalGateStatus::Failed;
            summary.reason = Some(if regs > 0.0 {
                format!("eval gate recorded {regs:.0} regression(s)")
            } else {
                "manifest eval_summary recorded gate_passed=0".to_owned()
            });
        } else {
            summary.status = EvalGateStatus::Passed;
        }
        return summary;
    }

    // 3. Fallback to before vs after validation NLL comparison (manifest or sibling
    //    eval_report.json).
    if summary.val_nll.is_none() || summary.before_val_nll.is_none() {
        let report_file = dir.join("eval_report.json");
        if report_file.is_file()
            && let Ok(raw) = std::fs::read_to_string(&report_file)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            if summary.val_nll.is_none() {
                summary.val_nll = val
                    .get("bestValNll")
                    .or_else(|| val.get("finalTrainNll"))
                    .and_then(serde_json::Value::as_f64);
            }
            if summary.before_val_nll.is_none() {
                summary.before_val_nll = val
                    .get("initialValNll")
                    .or_else(|| val.get("initialTrainNll"))
                    .and_then(serde_json::Value::as_f64);
            }
        }
    }

    if let (Some(after), Some(before)) = (summary.val_nll, summary.before_val_nll) {
        if after <= before {
            summary.status = EvalGateStatus::Passed;
        } else {
            summary.status = EvalGateStatus::Failed;
            summary.reason = Some(format!(
                "validation NLL regressed ({before:.4} -> {after:.4})"
            ));
        }
    }

    summary
}

#[allow(clippy::disallowed_methods)]
pub(in crate::train) fn inspect_artifact_dir(
    dir: &FsPath,
    active_by_slot: &BTreeMap<String, PromotionRecord>,
) -> Result<ArtifactRegistryEntry, String> {
    let canonical = std::fs::canonicalize(dir)
        .map_err(|e| format!("cannot canonicalize artifact directory: {e}"))?;
    let manifest = read_artifact_manifest(&canonical)
        .map_err(|e| format!("invalid tensa_artifact.json: {e}"))?
        .ok_or_else(|| format!("missing {ARTIFACT_MANIFEST_FILE}"))?;

    let mut missing_any = false;
    let mut files = Vec::with_capacity(manifest.files.len());
    for (rel, entry) in &manifest.files {
        let p = canonical.join(rel);
        let status = match std::fs::symlink_metadata(&p) {
            Err(_) => {
                missing_any = true;
                "missing".to_owned()
            }
            Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => "tampered".to_owned(),
            Ok(_) => match sha256_hex_file(&p) {
                Ok((sha, len)) if sha == entry.sha256 && len == entry.bytes => {
                    "verified".to_owned()
                }
                _ => "tampered".to_owned(),
            },
        };
        files.push(ArtifactFileDigest {
            path: rel.clone(),
            sha256: entry.sha256.clone(),
            bytes: entry.bytes,
            status,
        });
    }

    let strict_opts = ArtifactVerifyOptions {
        strict: true,
        ..ArtifactVerifyOptions::default()
    };
    let (integrity_status, integrity_error, files_checked) =
        match verify_artifact_dir(&canonical, &strict_opts) {
            Ok(report) if report.verified => (
                ArtifactIntegrityStatus::Verified,
                None,
                report.files_checked,
            ),
            Ok(_) => (
                ArtifactIntegrityStatus::Tampered,
                Some("artifact verification returned unverified".to_owned()),
                files.len(),
            ),
            Err(err) => {
                let status = if missing_any {
                    ArtifactIntegrityStatus::MissingFiles
                } else {
                    ArtifactIntegrityStatus::Tampered
                };
                (status, Some(err.to_string()), files.len())
            }
        };

    let (kind, display_category) = classify_artifact(&manifest);
    let eval_gate = extract_eval_gate_summary(&canonical, &manifest);
    let artifact_dir_str = canonical.display().to_string();
    let name = canonical
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact")
        .to_owned();
    let id = sha256_hex_bytes(artifact_dir_str.as_bytes())[..16].to_owned();

    let active_match = active_by_slot
        .values()
        .find(|rec| rec.artifact_dir == artifact_dir_str);

    Ok(ArtifactRegistryEntry {
        id,
        name,
        artifact_dir: artifact_dir_str,
        schema: manifest.schema,
        kind: kind.to_owned(),
        display_category: display_category.to_owned(),
        model_type: manifest.model_type,
        base_model_id: manifest.base_model_id,
        step: manifest.step,
        trainable_params: manifest.trainable_params,
        created_unix_secs: manifest.created_unix_secs,
        integrity_status,
        integrity_error,
        files_checked,
        files,
        chat_template_source_sha256: manifest.chat_template_source_sha256,
        prompt_sha256: manifest.prompt_sha256,
        render_sha256: manifest.render_sha256,
        tokenizer_sha256: manifest.tokenizer_sha256,
        eval_gate,
        promoted: active_match.is_some(),
        active_revision: active_match.map(|r| r.revision),
        mounted_model_id: active_match.map(|r| r.mounted_model_id.clone()),
    })
}

#[allow(clippy::disallowed_methods)]
pub(super) fn scan_root_for_manifests(
    root: &FsPath,
    depth: usize,
    visited: &mut usize,
    out: &mut BTreeSet<PathBuf>,
) {
    if depth > MAX_SCAN_DEPTH || *visited >= MAX_SCAN_DIRS {
        return;
    }
    let Ok(meta) = std::fs::symlink_metadata(root) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return;
    }
    *visited += 1;

    let manifest_path = root.join(ARTIFACT_MANIFEST_FILE);
    if manifest_path.is_file()
        && let Ok(canon) = std::fs::canonicalize(root)
    {
        out.insert(canon);
        return;
    }

    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.')
            || matches!(
                name_str.as_ref(),
                "target" | "node_modules" | "vendors" | "dist" | "build"
            )
        {
            continue;
        }
        let path = entry.path();
        if let Ok(m) = std::fs::symlink_metadata(&path)
            && !m.file_type().is_symlink()
            && m.is_dir()
        {
            subdirs.push(path);
        }
    }
    subdirs.sort();
    for sub in subdirs {
        if *visited >= MAX_SCAN_DIRS {
            break;
        }
        scan_root_for_manifests(&sub, depth + 1, visited, out);
    }
}

pub(super) fn sanitize_slot_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '-'
            }
        })
        .take(64)
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        "artifact".to_owned()
    } else {
        trimmed.to_owned()
    }
}
