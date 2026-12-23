//! SQLite training run history and built-in `colt` remote GPU orchestration (`--target
//! auto|local|kaggle|colab`, `tensa train runs`, `clade:RES-241`, Stage C).
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use tensa_lm_train::{RecommendedTarget, TrainingPlan};
use uuid::Uuid;

/// Execution target selected on the CLI (`--target`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainTarget {
    /// Run directly on the local GPU / Apple Silicon device.
    Local,
    /// Inspect static `--plan` VRAM vs local GPU budget and route automatically.
    Auto,
    /// Dispatch via `colt job launch --backend kaggle --gpu T4x2` (0 Colab CU).
    Kaggle,
    /// Route to Colab via `colt route` / `colt acquire` + `colt job launch`.
    Colab,
}

impl TrainTarget {
    /// Parses `--target` CLI argument.
    ///
    /// # Errors
    ///
    /// Returns an error for unknown target names.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "local" => Ok(Self::Local),
            "auto" => Ok(Self::Auto),
            "kaggle" | "kaggle:t4x2" => Ok(Self::Kaggle),
            "colab" => Ok(Self::Colab),
            other => {
                bail!("invalid --target `{other}`: expected `local`, `auto`, `kaggle`, or `colab`")
            }
        }
    }

    /// Canonical lowercase label stored in SQLite.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Auto => "auto",
            Self::Kaggle => "kaggle",
            Self::Colab => "colab",
        }
    }
}

/// One persisted training run entry stored in SQLite.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainRunRecord {
    /// Unique run identifier (`run_<hex>`).
    pub run_id: String,
    /// Training mode (`sft`, `dpo`, `grpo`, `router`, `cartridge`, `lora`, `head`, `rl`).
    pub mode: String,
    /// Resolved target (`local`, `kaggle`, `colab`).
    pub target: String,
    /// Model specification or directory path.
    pub model: String,
    /// Quantization mode (`bf16`, `q8`, `q4`).
    pub quant: String,
    /// LoRA rank or cartridge slots / router layers.
    pub rank: usize,
    /// Lifecycle status (`planned`, `running`, `submitted`, `succeeded`, `failed`).
    pub status: String,
    /// Remote `colt` job ID when dispatched to Kaggle/Colab.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub colt_job_id: Option<String>,
    /// Output artifact directory.
    pub out_dir: String,
    /// Final JSON metrics summary.
    pub metrics_json: String,
    /// Start Unix timestamp in seconds.
    pub started_at: i64,
    /// Completion Unix timestamp in seconds (if finished).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<i64>,
}

/// SQLite-backed run history store (`~/.local/share/tensa/train_runs.db`).
#[derive(Debug)]
pub struct TrainRunStore {
    conn: Connection,
}

impl TrainRunStore {
    /// Opens (and auto-migrates) the default SQLite training history database, honoring
    /// `TENSA_TRAIN_DB` when set.
    ///
    /// # Errors
    ///
    /// Propagates filesystem or SQLite errors.
    #[allow(clippy::disallowed_methods)]
    pub fn open_default() -> Result<Self> {
        let path = if let Some(custom) = std::env::var_os("TENSA_TRAIN_DB") {
            PathBuf::from(custom)
        } else {
            let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
            base.join("tensa").join("train_runs.db")
        };
        Self::open(&path)
    }

    /// Opens (and auto-migrates) a SQLite training history database at `path`.
    ///
    /// # Errors
    ///
    /// Propagates filesystem or SQLite errors.
    #[allow(clippy::disallowed_methods)]
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create train history directory `{}`",
                    parent.display()
                )
            })?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open train SQLite DB `{}`", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS train_runs (
                 run_id TEXT PRIMARY KEY,
                 mode TEXT NOT NULL,
                 target TEXT NOT NULL,
                 model TEXT NOT NULL,
                 quant TEXT NOT NULL,
                 rank INTEGER NOT NULL,
                 status TEXT NOT NULL,
                 colt_job_id TEXT,
                 out_dir TEXT NOT NULL,
                 metrics_json TEXT NOT NULL,
                 started_at INTEGER NOT NULL,
                 finished_at INTEGER
             );
             CREATE INDEX IF NOT EXISTS idx_train_runs_started ON train_runs(started_at DESC);",
        )?;
        Ok(Self { conn })
    }

    /// Inserts a newly started or submitted run record and returns its generated `run_id`.
    ///
    /// # Errors
    ///
    /// Propagates SQLite write errors.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_run(
        &self,
        mode: &str,
        target: &str,
        model: &str,
        quant: &str,
        rank: usize,
        status: &str,
        colt_job_id: Option<&str>,
        out_dir: &Path,
        metrics: &serde_json::Value,
    ) -> Result<String> {
        let run_id = format!("run_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let now = now_unix_i64();
        let rank_i64 = i64::try_from(rank).unwrap_or(0);
        let metrics_json = serde_json::to_string(metrics)?;
        self.conn.execute(
            "INSERT INTO train_runs
             (run_id, mode, target, model, quant, rank, status, colt_job_id, out_dir, \
             metrics_json, started_at, finished_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, NULL)",
            params![
                run_id,
                mode,
                target,
                model,
                quant,
                rank_i64,
                status,
                colt_job_id,
                out_dir.display().to_string(),
                metrics_json,
                now,
            ],
        )?;
        Ok(run_id)
    }

    /// Updates a run's completion status, optional `colt_job_id`, and final metrics JSON.
    ///
    /// # Errors
    ///
    /// Propagates SQLite write errors.
    pub fn finish_run(
        &self,
        run_id: &str,
        status: &str,
        colt_job_id: Option<&str>,
        metrics: &serde_json::Value,
    ) -> Result<()> {
        let now = now_unix_i64();
        let metrics_json = serde_json::to_string(metrics)?;
        self.conn.execute(
            "UPDATE train_runs
             SET status = ?1,
                 colt_job_id = COALESCE(?2, colt_job_id),
                 metrics_json = ?3,
                 finished_at = ?4
             WHERE run_id = ?5",
            params![status, colt_job_id, metrics_json, now, run_id],
        )?;
        Ok(())
    }

    /// Starts a tracked local run guarded by [`TrainRunGuard`]: if the guard is dropped before
    /// [`TrainRunGuard::succeed`] is called (e.g., on an early `?` error return), the run is
    /// automatically finalized as `failed` so no zombie `running` rows remain in SQLite.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn start_guarded(
        self,
        mode: &str,
        target: &str,
        model: &str,
        quant: &str,
        rank: usize,
        out_dir: &Path,
        init_metrics: &serde_json::Value,
    ) -> TrainRunGuard {
        let run_id = self
            .insert_run(
                mode,
                target,
                model,
                quant,
                rank,
                "running",
                None,
                out_dir,
                init_metrics,
            )
            .ok();
        TrainRunGuard {
            store: Some(self),
            run_id,
            finished: false,
        }
    }

    /// Returns the `limit` most recent training runs ordered newest-first.
    ///
    /// # Errors
    ///
    /// Propagates SQLite query errors.
    pub fn list_recent(&self, limit: usize) -> Result<Vec<TrainRunRecord>> {
        let cap = i64::try_from(limit.clamp(1, 500)).unwrap_or(50);
        let mut stmt = self.conn.prepare(
            "SELECT run_id, mode, target, model, quant, rank, status, colt_job_id, out_dir,
                    metrics_json, started_at, finished_at
             FROM train_runs
             ORDER BY started_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![cap], |row| {
            let rank_raw: i64 = row.get(5)?;
            Ok(TrainRunRecord {
                run_id: row.get(0)?,
                mode: row.get(1)?,
                target: row.get(2)?,
                model: row.get(3)?,
                quant: row.get(4)?,
                rank: usize::try_from(rank_raw).unwrap_or(0),
                status: row.get(6)?,
                colt_job_id: row.get(7)?,
                out_dir: row.get(8)?,
                metrics_json: row.get(9)?,
                started_at: row.get(10)?,
                finished_at: row.get(11)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }
}

/// RAII guard finalizing a SQLite training run as `failed` on early error unwind unless
/// [`Self::succeed`] is explicitly called.
#[derive(Debug)]
pub struct TrainRunGuard {
    store: Option<TrainRunStore>,
    run_id: Option<String>,
    finished: bool,
}

impl TrainRunGuard {
    /// No-op guard used when the SQLite history database is unavailable.
    #[must_use]
    pub const fn noop() -> Self {
        Self {
            store: None,
            run_id: None,
            finished: true,
        }
    }

    /// Marks the run as `succeeded` with final summary metrics.
    pub fn succeed(mut self, metrics: &serde_json::Value) {
        if let (Some(store), Some(rid)) = (self.store.as_ref(), self.run_id.as_deref()) {
            let _ = store.finish_run(rid, "succeeded", None, metrics);
        }
        self.finished = true;
    }
}

impl Drop for TrainRunGuard {
    fn drop(&mut self) {
        if !self.finished
            && let (Some(store), Some(rid)) = (self.store.as_ref(), self.run_id.as_deref())
        {
            let _ = store.finish_run(
                rid,
                "failed",
                None,
                &serde_json::json!({ "error": "aborted before completion" }),
            );
        }
    }
}

/// Estimates usable local GPU memory budget in bytes without initializing a GPU context
/// (`0` when unknown, letting [`tensa_lm_train::estimate_training_plan`] apply its conservative
/// default).
#[must_use]
#[allow(clippy::disallowed_types)]
pub fn probe_local_vram_budget_bytes() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "hw.memsize"]).output()
            && out.status.success()
            && let Ok(txt) = std::str::from_utf8(&out.stdout)
            && let Ok(total) = txt.trim().parse::<u64>()
        {
            // Apple Silicon wired GPU working set is ~75% of unified system memory.
            return usize::try_from((total / 4) * 3).unwrap_or(0);
        }
    }
    0
}

fn now_unix_i64() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// Resolves `--target auto` against a computed [`TrainingPlan`].
#[must_use]
pub const fn resolve_effective_target(requested: TrainTarget, plan: &TrainingPlan) -> TrainTarget {
    match requested {
        TrainTarget::Auto => match plan.recommended_target {
            RecommendedTarget::Local => TrainTarget::Local,
            RecommendedTarget::KaggleT4 => TrainTarget::Kaggle,
            RecommendedTarget::ColabL4
            | RecommendedTarget::ColabA100
            | RecommendedTarget::Oversized => TrainTarget::Colab,
        },
        explicit => explicit,
    }
}

/// Outcome of remote orchestration via `colt`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteDispatchResult {
    /// Target backend (`kaggle` or `colab`).
    pub target: String,
    /// Generated launcher script path.
    pub script_path: PathBuf,
    /// Remote `colt` job ID when actually submitted (`None` on `--dry-run` or Colab acquire plan).
    pub colt_job_id: Option<String>,
    /// Human-readable status summary.
    pub message: String,
}

/// Dispatches a `tensa train <mode>` invocation to Kaggle (`T4x2`) or Colab via the `colt` CLI
/// using strict argv invocation (never shell string concatenation).
///
/// # Errors
///
/// Returns an error if `deadline` is invalid, script generation fails, or `colt` returns a
/// non-zero exit status.
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss
)]
pub fn dispatch_remote_via_colt(
    target: TrainTarget,
    mode: &str,
    model: &str,
    cli_args: &[String],
    plan: &TrainingPlan,
    deadline: &str,
    dry_run: bool,
) -> Result<RemoteDispatchResult> {
    if deadline.trim().is_empty()
        || !deadline
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'm' | b'h' | b's'))
    {
        bail!("invalid --deadline `{deadline}`: expected e.g. `30m` or `2h`");
    }

    let script_dir = dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("tensa")
        .join("remote_jobs");
    std::fs::create_dir_all(&script_dir)?;
    let job_tag = &Uuid::new_v4().simple().to_string()[..10];
    let script_path = script_dir.join(format!("tensa_train_{mode}_{job_tag}.py"));

    let args_json = serde_json::to_string(cli_args)?;
    let args_py_literal = serde_json::to_string(&args_json)?;
    let model_py_literal = serde_json::to_string(model)?;
    let mode_py_literal = serde_json::to_string(mode)?;
    let script_body = format!(
        r#"#!/usr/bin/env python3
"""Auto-generated by `tensa train {mode} --target {target_str}`."""
import json, shutil, subprocess

TENSA_ARGS = json.loads({args_py_literal})
MODEL_SPEC = {model_py_literal}

def run(cmd, env=None):
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)

def main():
    run(["nvidia-smi"])
    tensa_bin = shutil.which("tensa")
    if tensa_bin is None:
        raise RuntimeError(
            "tensa binary not found in remote environment; install tensa CUDA binary or mount it into PATH"
        )
    cmd = [tensa_bin, "train", {mode_py_literal}, *TENSA_ARGS]
    run(cmd)

if __name__ == "__main__":
    main()
"#,
        target_str = target.as_str(),
    );
    std::fs::write(&script_path, script_body)?;

    let peak_gib = (plan.peak_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    if dry_run {
        let preview = match target {
            TrainTarget::Kaggle => format!(
                "colt job launch --backend kaggle --gpu T4x2 --deadline {deadline} --script {}",
                script_path.display()
            ),
            TrainTarget::Colab => format!(
                "colt route --min-vram {:.0} --json && colt job launch --min-vram {:.0} \
                 --deadline {deadline} --script {}",
                peak_gib.ceil().max(12.0),
                peak_gib.ceil().max(12.0),
                script_path.display()
            ),
            _ => unreachable!("remote dispatch only called for Kaggle/Colab"),
        };
        return Ok(RemoteDispatchResult {
            target: target.as_str().to_owned(),
            script_path,
            colt_job_id: None,
            message: format!("[dry-run] {preview}"),
        });
    }

    match target {
        TrainTarget::Kaggle => {
            let output = Command::new("colt")
                .arg("job")
                .arg("launch")
                .arg("--backend")
                .arg("kaggle")
                .arg("--gpu")
                .arg("T4x2")
                .arg("--deadline")
                .arg(deadline)
                .arg("--script")
                .arg(&script_path)
                .output()
                .context("failed to execute `colt` CLI; ensure `colt` is installed on PATH")?;
            let combined = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            if !output.status.success() {
                bail!("`colt job launch` failed: {combined}");
            }
            let job_id = extract_colt_job_id(&combined);
            Ok(RemoteDispatchResult {
                target: "kaggle".to_owned(),
                script_path,
                colt_job_id: job_id,
                message: combined.trim().to_owned(),
            })
        }
        TrainTarget::Colab => {
            let min_vram = format!("{:.0}", peak_gib.ceil().max(12.0));
            let route_out = Command::new("colt")
                .arg("route")
                .arg("--min-vram")
                .arg(&min_vram)
                .arg("--json")
                .output()
                .context("failed to execute `colt route`; ensure `colt` is installed on PATH")?;
            let route_txt = String::from_utf8_lossy(&route_out.stdout).trim().to_owned();
            Ok(RemoteDispatchResult {
                target: "colab".to_owned(),
                script_path: script_path.clone(),
                colt_job_id: None,
                message: format!(
                    "Colab route recommendation ({min_vram} GiB VRAM): {route_txt}\nAcquire a \
                     dedicated session and launch:\n  colt acquire --gpus L4,A100 -s \
                     tensa-train-{job_tag} --min-vram {min_vram} --json\n  colt job launch -s \
                     tensa-train-{job_tag} --deadline {deadline} --script {}",
                    script_path.display()
                ),
            })
        }
        _ => bail!("remote dispatch only supports `kaggle` or `colab`"),
    }
}

fn extract_colt_job_id(output: &str) -> Option<String> {
    // Matches `[colt] Job <hex> queued on Kaggle ...`
    for word in output.split_whitespace() {
        if word.len() == 8 && word.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some(word.to_owned());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_persist_and_list_train_runs_in_sqlite() {
        let tmp = tempfile::tempdir().expect("tmp");
        let db = tmp.path().join("runs.db");
        let store = TrainRunStore::open(&db).expect("open");

        let id1 = store
            .insert_run(
                "sft",
                "local",
                "deepseek-r1-1.5b",
                "q4",
                16,
                "running",
                None,
                Path::new("/tmp/out1"),
                &serde_json::json!({"steps": 0}),
            )
            .expect("insert1");
        store
            .finish_run(
                &id1,
                "succeeded",
                None,
                &serde_json::json!({"finalNll": 0.035, "tokPerSec": 523.0}),
            )
            .expect("finish1");

        let id2 = store
            .insert_run(
                "grpo",
                "kaggle",
                "deepseek-r1-1.5b",
                "q4",
                16,
                "submitted",
                Some("07ca9294"),
                Path::new("/tmp/out2"),
                &serde_json::json!({}),
            )
            .expect("insert2");

        let runs = store.list_recent(10).expect("list");
        assert_eq!(runs.len(), 2);
        assert!(
            runs.iter()
                .any(|r| r.run_id == id1 && r.status == "succeeded")
        );
        assert!(
            runs.iter()
                .any(|r| r.run_id == id2 && r.colt_job_id.as_deref() == Some("07ca9294"))
        );
    }

    #[test]
    fn test_should_extract_colt_job_id_and_parse_targets() {
        assert_eq!(
            extract_colt_job_id("[colt] Job 07ca9294 queued on Kaggle (kaggle:T4x2)"),
            Some("07ca9294".to_owned())
        );
        assert_eq!(TrainTarget::parse("auto").expect("auto"), TrainTarget::Auto);
        assert_eq!(
            TrainTarget::parse("kaggle").expect("kaggle"),
            TrainTarget::Kaggle
        );
        assert!(TrainTarget::parse("invalid").is_err());
    }

    #[test]
    fn test_should_mark_guarded_run_failed_on_early_drop() {
        let tmp = tempfile::tempdir().expect("tmp");
        let db = tmp.path().join("guard.db");
        {
            let store = TrainRunStore::open(&db).expect("open");
            let _guard = store.start_guarded(
                "sft",
                "local",
                "qwen3",
                "q4",
                16,
                Path::new("/tmp/out"),
                &serde_json::json!({}),
            );
            // Dropped without calling succeed() -> must auto-finalize as "failed"
        }
        let store = TrainRunStore::open(&db).expect("reopen");
        let runs = store.list_recent(5).expect("list");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, "failed");
        assert!(runs[0].finished_at.is_some());
    }
}
