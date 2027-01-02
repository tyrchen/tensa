//! Seamless local-to-cloud single-GPU compute target abstraction and remote dispatch spec
//! builder (`clade:DES-553` §4, `clade:PLAN-126` Phase 4).
//!
//! Keeps `tensa` 100% open-source and self-contained via pluggable compute targets:
//! - `Auto`: runs locally when the estimated peak VRAM fits within local hardware, otherwise
//!   dispatches transparently to the configured remote single-GPU runner (`colt`, SSH, generic
//!   command hook, or a `tensa-server` pull-based worker queue).
//! - `Local`: always run on the local GPU/CPU.
//! - `Ssh { host, remote_dir }`: dispatch a self-contained recipe over SSH.
//! - `ColtQueue { gpu, priority, group }`: optional external `colt queue` CLI adapter (emits CTTP
//!   v1 `@@colt-metric` progress JSON on stdout).
//! - `WorkerServer { url }`: enqueue onto a `tensa-server` pull-based worker queue.
//! - `Command { template }`: generic external runner command template.
#![forbid(unsafe_code)]

use std::{path::Path, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{
    decision::{ComputeAdvice, SmartTrainRecommendation},
    error::{LmTrainError, Result},
    fp8_delayed::Fp8StepTelemetry,
};

/// Single-GPU execution target for `tensa train --compute <TARGET>`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ComputeTarget {
    /// Automatically run locally if VRAM fits; otherwise offload to the best available remote
    /// single-GPU target (`colt` on PATH, `TENSA_REMOTE_WORKER_URL`, or explicit SSH target).
    #[default]
    Auto,
    /// Force local execution on this machine.
    Local,
    /// Dispatch via SSH to a remote single-GPU machine.
    Ssh {
        /// SSH destination (`user@host` or SSH config alias).
        host: String,
        /// Remote working directory.
        remote_dir: String,
    },
    /// Dispatch via the external `colt queue` GPU scheduler CLI when installed.
    ColtQueue {
        /// Optional GPU preference (e.g. `G4`, `A100`, `L4`, `T4x2`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gpu: Option<String>,
        /// Queue priority (`1..=100`).
        #[serde(default = "default_colt_priority")]
        priority: u8,
        /// Queue group name.
        #[serde(default = "default_colt_group")]
        group: String,
    },
    /// Dispatch to a `tensa-server` pull-based worker queue (`POST /v1/train/worker/enqueue`).
    WorkerServer {
        /// Base HTTP URL of the control-plane `tensa-server` (e.g. `http://127.0.0.1:8420`).
        url: String,
    },
    /// Generic external runner shell command template (`{recipe}` and `{out}` placeholders).
    Command {
        /// Executable name (no `sh -c` concatenation; parsed safely).
        program: String,
        /// Argument templates.
        args: Vec<String>,
    },
}

const fn default_colt_priority() -> u8 {
    70
}

fn default_colt_group() -> String {
    "tensa-train".to_owned()
}

impl FromStr for ComputeTarget {
    type Err = LmTrainError;

    fn from_str(raw: &str) -> Result<Self> {
        let s = raw.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if s.eq_ignore_ascii_case("local") {
            return Ok(Self::Local);
        }
        if s.eq_ignore_ascii_case("colt") {
            return Ok(Self::ColtQueue {
                gpu: None,
                priority: default_colt_priority(),
                group: default_colt_group(),
            });
        }
        if let Some(gpu) = s.strip_prefix("colt:") {
            return Ok(Self::ColtQueue {
                gpu: (!gpu.trim().is_empty()).then(|| gpu.trim().to_owned()),
                priority: default_colt_priority(),
                group: default_colt_group(),
            });
        }
        if let Some(rest) = s.strip_prefix("ssh:") {
            let mut parts = rest.splitn(2, ':');
            let host = parts.next().unwrap_or("").trim();
            if host.is_empty()
                || host.len() > 256
                || host.starts_with('-')
                || !host
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'@'))
            {
                return Err(LmTrainError::InvalidInput(format!(
                    "invalid ssh host in compute target `{s}` (must match [a-zA-Z0-9._@-] and not \
                     start with `-`)"
                )));
            }
            let remote_dir = parts
                .next()
                .map(str::trim)
                .filter(|d| !d.is_empty())
                .unwrap_or("/tmp/tensa-train")
                .to_owned();
            if remote_dir.len() > 512
                || remote_dir.contains("..")
                || !remote_dir
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'-' | b'_'))
            {
                return Err(LmTrainError::InvalidInput(format!(
                    "invalid ssh remote_dir `{remote_dir}` (must match [a-zA-Z0-9/._-] without \
                     `..`)"
                )));
            }
            return Ok(Self::Ssh {
                host: host.to_owned(),
                remote_dir,
            });
        }
        if let Some(url) = s.strip_prefix("worker:") {
            let trimmed = url.trim();
            if trimmed.len() > 512
                || !(trimmed.starts_with("http://") || trimmed.starts_with("https://"))
                || trimmed
                    .bytes()
                    .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
                || trimmed.contains('@')
            {
                return Err(LmTrainError::InvalidInput(format!(
                    "invalid worker compute URL `{trimmed}`"
                )));
            }
            return Ok(Self::WorkerServer {
                url: trimmed.to_owned(),
            });
        }
        Err(LmTrainError::InvalidInput(format!(
            "unknown --compute target `{raw}` (expected `auto`, `local`, `colt[:GPU]`, \
             `ssh:<host>[:<dir>]`, or `worker:<http-url>`)"
        )))
    }
}

/// Resolved execution decision produced by [`resolve_compute_target`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedComputePlan {
    /// Selected concrete target (never `Auto`).
    pub target: ComputeTarget,
    /// Plain-language explanation of why this execution target was chosen.
    pub rationale: String,
    /// Minimum required GPU VRAM in GiB for remote schedulers.
    pub min_vram_gib: u64,
}

/// Resolves a user-requested [`ComputeTarget`] against a [`SmartTrainRecommendation`] and host
/// capabilities (`colt_available`, `worker_server_url`).
#[must_use]
pub fn resolve_compute_target(
    requested: &ComputeTarget,
    rec: &SmartTrainRecommendation,
    colt_available: bool,
    worker_server_url: Option<&str>,
) -> ResolvedComputePlan {
    const GIB: u64 = 1024 * 1024 * 1024;
    let min_vram_gib = rec.estimated_peak_vram_bytes.div_ceil(GIB).max(8);

    match requested {
        ComputeTarget::Auto => match rec.compute_advice {
            ComputeAdvice::RunLocal => ResolvedComputePlan {
                target: ComputeTarget::Local,
                rationale: format!(
                    "Local GPU fits estimated ~{min_vram_gib} GiB VRAM; running locally."
                ),
                min_vram_gib,
            },
            ComputeAdvice::OffloadCloud => {
                if let Some(url) = worker_server_url.filter(|u| !u.trim().is_empty()) {
                    ResolvedComputePlan {
                        target: ComputeTarget::WorkerServer {
                            url: url.trim().to_owned(),
                        },
                        rationale: format!(
                            "Estimated ~{min_vram_gib} GiB exceeds local VRAM -> auto-routing to \
                             remote worker server `{url}`."
                        ),
                        min_vram_gib,
                    }
                } else if colt_available {
                    ResolvedComputePlan {
                        target: ComputeTarget::ColtQueue {
                            gpu: None,
                            priority: default_colt_priority(),
                            group: default_colt_group(),
                        },
                        rationale: format!(
                            "Estimated ~{min_vram_gib} GiB exceeds local VRAM -> auto-routing to \
                             `colt queue` single-GPU worker."
                        ),
                        min_vram_gib,
                    }
                } else {
                    ResolvedComputePlan {
                        target: ComputeTarget::Local,
                        rationale: format!(
                            "Estimated ~{min_vram_gib} GiB exceeds local VRAM, but no remote \
                             runner (`colt` or `TENSA_REMOTE_WORKER_URL`) is configured; falling \
                             back to local execution with OOM backoff."
                        ),
                        min_vram_gib,
                    }
                }
            }
        },
        other => ResolvedComputePlan {
            target: other.clone(),
            rationale: format!("Using explicitly requested compute target `{other:?}`."),
            min_vram_gib,
        },
    }
}

/// Formats a single-line CTTP v1 `@@colt-metric` JSON progress event for stdout reporting.
#[must_use]
pub fn format_colt_metric_line(
    phase: &str,
    step: usize,
    total_steps: usize,
    loss: Option<f32>,
    lr: Option<f32>,
    eval_nll: Option<f64>,
) -> String {
    format_colt_metric_line_with_fp8(phase, step, total_steps, loss, lr, eval_nll, None)
}

/// Formats a single-line CTTP v1 `@@colt-metric` JSON progress event with optional live FP8
/// telemetry (`fp8_gemms`, `fp8_emulated_gemms`, `fp8_overflow_count`, `fp8_amax_max`).
#[must_use]
pub fn format_colt_metric_line_with_fp8(
    phase: &str,
    step: usize,
    total_steps: usize,
    loss: Option<f32>,
    lr: Option<f32>,
    eval_nll: Option<f64>,
    fp8: Option<Fp8StepTelemetry>,
) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("phase".to_owned(), serde_json::json!(phase));
    obj.insert("step".to_owned(), serde_json::json!(step));
    obj.insert("total_steps".to_owned(), serde_json::json!(total_steps));
    if let Some(l) = loss
        && l.is_finite()
    {
        obj.insert("loss".to_owned(), serde_json::json!(l));
    }
    if let Some(r) = lr
        && r.is_finite()
    {
        obj.insert("lr".to_owned(), serde_json::json!(r));
    }
    if let Some(ev) = eval_nll
        && ev.is_finite()
    {
        obj.insert("eval_nll".to_owned(), serde_json::json!(ev));
    }
    if let Some(fp8_tel) = fp8 {
        obj.insert(
            "fp8_path".to_owned(),
            serde_json::json!(fp8_tel.active_path),
        );
        obj.insert("fp8_gemms".to_owned(), serde_json::json!(fp8_tel.fp8_gemms));
        obj.insert(
            "fp8_emulated_gemms".to_owned(),
            serde_json::json!(fp8_tel.fp8_emulated_gemms),
        );
        obj.insert(
            "fp8_overflow_count".to_owned(),
            serde_json::json!(fp8_tel.fp8_overflow_count),
        );
        if let Some(amax) = fp8_tel.fp8_amax_max
            && amax.is_finite()
        {
            obj.insert("fp8_amax_max".to_owned(), serde_json::json!(amax));
        }
    }
    let json = serde_json::Value::Object(obj).to_string();
    format!("@@colt-metric {json}")
}

/// Generates a minimal `colt queue` task TOML spec string for dispatching a `TrainRecipeV2`
/// file to a remote single-GPU worker and pulling the sealed `tensa.artifact/1` directory back.
/// Uses JSON/TOML double-quoted escaping to prevent TOML injection via paths or identifiers.
#[must_use]
pub fn render_colt_queue_spec(
    task_id: &str,
    group: &str,
    priority: u8,
    min_vram_gib: u64,
    recipe_path: &Path,
    local_out_dir: &Path,
) -> String {
    let q = |s: &str| serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned());
    let recipe_s = recipe_path.display().to_string();
    let out_s = local_out_dir.display().to_string();
    format!(
        "id = {}\nname = {}\ngroup = {}\npriority = {priority}\n\n[resources]\ngpu_mode = \
         \"exclusive\"\nmin_vram_gib = {min_vram_gib}.0\nbf16 = true\nmax_minutes = \
         120\nresumable = true\n\n[outputs]\nlocal_dir = {}\n\n[runner]\nkind = \"tensa\"\nrecipe \
         = {}\n",
        q(task_id),
        q(task_id),
        q(group),
        q(&out_s),
        q(&recipe_s),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::DetectedDatasetKind,
        decision::{DeploymentTarget, SmartTrainAdvisor, SmartTrainRequest},
    };

    #[test]
    fn test_should_parse_and_resolve_compute_targets() {
        assert_eq!(
            "auto".parse::<ComputeTarget>().expect("auto"),
            ComputeTarget::Auto
        );
        assert_eq!(
            "local".parse::<ComputeTarget>().expect("local"),
            ComputeTarget::Local
        );
        assert!(matches!(
            "colt:G4".parse::<ComputeTarget>().expect("colt"),
            ComputeTarget::ColtQueue { gpu: Some(ref g), .. } if g == "G4"
        ));
        assert!(matches!(
            "ssh:gpu@box:/work".parse::<ComputeTarget>().expect("ssh"),
            ComputeTarget::Ssh { ref host, ref remote_dir } if host == "gpu@box" && remote_dir == "/work"
        ));
        assert!(matches!(
            "worker:http://127.0.0.1:8420".parse::<ComputeTarget>().expect("worker"),
            ComputeTarget::WorkerServer { ref url } if url == "http://127.0.0.1:8420"
        ));

        const GIB: u64 = 1024 * 1024 * 1024;
        let rec = SmartTrainAdvisor::recommend(&SmartTrainRequest {
            dataset_kind: DetectedDatasetKind::Sft,
            num_examples: 500,
            p95_seq_len: 1024,
            model_params: 7_000_000_000,
            local_vram_bytes: 16 * GIB,
            deployment: DeploymentTarget::EdgeQ4,
            has_online_teacher: false,
            has_offline_teacher_cache: false,
            supports_fp8: false,
        });
        let plan = resolve_compute_target(&ComputeTarget::Auto, &rec, true, None);
        assert!(matches!(plan.target, ComputeTarget::ColtQueue { .. }));
        let line = format_colt_metric_line("train", 10, 100, Some(0.42), Some(1e-4), Some(0.51));
        assert!(line.starts_with("@@colt-metric "));
        assert!(line.contains("\"step\":10"));
    }
}
