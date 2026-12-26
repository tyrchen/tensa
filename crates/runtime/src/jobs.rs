//! Unified async job state machine (`queued -> loading_model -> running -> completed | failed |
//! cancelled`) with per-job SSE progress channels and cooperative cancellation (`clade:RFC-109`).

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use uuid::Uuid;

use crate::{
    error::{Result, RuntimeError},
    model::ModelCapability,
};

const JOB_EVENT_CAPACITY: usize = 64;

/// Lifecycle state of an asynchronous multimodal generation or download job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// Accepted and waiting to start.
    Queued,
    /// Waiting for [`crate::ModelManager`] to load the required model.
    LoadingModel,
    /// Actively executing on GPU / worker pool.
    Running,
    /// Finished successfully; `artifact_id` points to the output when applicable.
    Completed,
    /// Terminated with an error.
    Failed,
    /// Cancelled by the caller.
    Cancelled,
}

impl JobState {
    /// Returns `true` for terminal states (`Completed`, `Failed`, `Cancelled`).
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// Snapshot of a single async job returned by `/v1/jobs` and `/v1/jobs/{id}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobRecord {
    /// Unique job identifier (UUID v4).
    pub id: String,
    /// Capability domain (`music`, `video`, `asr`, `svg`, `tts`, `chat`).
    pub capability: ModelCapability,
    /// Target model identifier.
    pub model_id: String,
    /// Current lifecycle state.
    pub state: JobState,
    /// Normalized progress in `0.0..=1.0`.
    pub progress: f32,
    /// Human-readable current stage (e.g. `"sampling 12/40"`).
    pub stage: String,
    /// Output artifact ID once completed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_id: Option<String>,
    /// Failure description when `state == JobState::Failed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Capability-specific structured progress/result telemetry (plan, ABC, GPU MiB, stats, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    /// Unix timestamp (seconds) when created.
    pub created_at_unix_s: u64,
    /// Unix timestamp (seconds) when last updated.
    pub updated_at_unix_s: u64,
}

/// Event emitted over `/v1/jobs/{id}/events` (SSE).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobEvent {
    /// Updated job snapshot.
    pub job: JobRecord,
}

#[derive(Debug)]
struct JobEntry {
    record: JobRecord,
    cancel_flag: Arc<AtomicBool>,
    tx: broadcast::Sender<JobEvent>,
}

/// Cooperative cancellation token passed into running job workers.
#[derive(Debug, Clone)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl CancelToken {
    /// Returns `true` once cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    /// Clones the underlying atomic flag for direct polling inside blocking GPU loops.
    #[must_use]
    pub fn as_atomic(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }
}

/// Thread-safe registry of in-flight and recent async jobs.
#[derive(Debug, Clone, Default)]
pub struct JobManager {
    jobs: Arc<Mutex<HashMap<String, JobEntry>>>,
}

impl JobManager {
    /// Creates an empty job manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a new job in [`JobState::Queued`] and returns its record and [`CancelToken`].
    #[must_use]
    pub fn create(
        &self,
        capability: ModelCapability,
        model_id: impl Into<String>,
    ) -> (JobRecord, CancelToken) {
        let now = unix_now_s();
        let id = Uuid::new_v4().to_string();
        let record = JobRecord {
            id: id.clone(),
            capability,
            model_id: model_id.into(),
            state: JobState::Queued,
            progress: 0.0,
            stage: "queued".to_owned(),
            artifact_id: None,
            error: None,
            metadata: None,
            created_at_unix_s: now,
            updated_at_unix_s: now,
        };
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, _) = broadcast::channel(JOB_EVENT_CAPACITY);
        let entry = JobEntry {
            record: record.clone(),
            cancel_flag: Arc::clone(&cancel_flag),
            tx,
        };
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(id, entry);
        (record, CancelToken { flag: cancel_flag })
    }

    /// Updates a job's state, normalized progress, and stage label.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::JobNotFound`] if `job_id` does not exist.
    pub fn update_progress(
        &self,
        job_id: &str,
        state: JobState,
        progress: f32,
        stage: impl Into<String>,
    ) -> Result<JobRecord> {
        self.update_progress_with_meta(job_id, state, progress, stage, None)
    }

    /// Updates a job's state, normalized progress, stage label, and merges optional JSON `patch`
    /// fields into [`JobRecord::metadata`].
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::JobNotFound`] if `job_id` does not exist.
    pub fn update_progress_with_meta(
        &self,
        job_id: &str,
        state: JobState,
        progress: f32,
        stage: impl Into<String>,
        patch: Option<serde_json::Value>,
    ) -> Result<JobRecord> {
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard
            .get_mut(job_id)
            .ok_or_else(|| RuntimeError::JobNotFound(job_id.to_owned()))?;
        if !entry.record.state.is_terminal() {
            entry.record.state = state;
            entry.record.progress = progress.clamp(0.0, 1.0);
            entry.record.stage = stage.into();
            if let Some(patch_val) = patch {
                merge_json_metadata(&mut entry.record.metadata, patch_val);
            }
            entry.record.updated_at_unix_s = unix_now_s();
            let _ = entry.tx.send(JobEvent {
                job: entry.record.clone(),
            });
        }
        Ok(entry.record.clone())
    }

    /// Merges structured metadata into a running job without changing its progress percentage.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::JobNotFound`] if `job_id` does not exist.
    pub fn patch_metadata(&self, job_id: &str, patch: serde_json::Value) -> Result<JobRecord> {
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard
            .get_mut(job_id)
            .ok_or_else(|| RuntimeError::JobNotFound(job_id.to_owned()))?;
        if !entry.record.state.is_terminal() {
            merge_json_metadata(&mut entry.record.metadata, patch);
            entry.record.updated_at_unix_s = unix_now_s();
            let _ = entry.tx.send(JobEvent {
                job: entry.record.clone(),
            });
        }
        Ok(entry.record.clone())
    }

    /// Marks `job_id` as completed with an optional output `artifact_id`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::JobNotFound`] if `job_id` does not exist.
    pub fn complete(&self, job_id: &str, artifact_id: Option<String>) -> Result<JobRecord> {
        self.complete_with_meta(job_id, artifact_id, None)
    }

    /// Marks `job_id` as completed with an optional output `artifact_id` and merged JSON metadata.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::JobNotFound`] if `job_id` does not exist.
    pub fn complete_with_meta(
        &self,
        job_id: &str,
        artifact_id: Option<String>,
        patch: Option<serde_json::Value>,
    ) -> Result<JobRecord> {
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard
            .get_mut(job_id)
            .ok_or_else(|| RuntimeError::JobNotFound(job_id.to_owned()))?;
        if !entry.record.state.is_terminal() {
            entry.record.state = JobState::Completed;
            entry.record.progress = 1.0;
            entry.record.stage = "completed".to_owned();
            entry.record.artifact_id = artifact_id;
            if let Some(patch_val) = patch {
                merge_json_metadata(&mut entry.record.metadata, patch_val);
            }
            entry.record.updated_at_unix_s = unix_now_s();
            let _ = entry.tx.send(JobEvent {
                job: entry.record.clone(),
            });
        }
        Ok(entry.record.clone())
    }

    /// Marks `job_id` as failed with an error message.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::JobNotFound`] if `job_id` does not exist.
    pub fn fail(&self, job_id: &str, reason: impl Into<String>) -> Result<JobRecord> {
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard
            .get_mut(job_id)
            .ok_or_else(|| RuntimeError::JobNotFound(job_id.to_owned()))?;
        if !entry.record.state.is_terminal() {
            entry.record.state = JobState::Failed;
            entry.record.stage = "failed".to_owned();
            entry.record.error = Some(reason.into());
            entry.record.updated_at_unix_s = unix_now_s();
            let _ = entry.tx.send(JobEvent {
                job: entry.record.clone(),
            });
        }
        Ok(entry.record.clone())
    }

    /// Requests cooperative cancellation of `job_id`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::JobNotFound`] if `job_id` does not exist.
    pub fn cancel(&self, job_id: &str) -> Result<JobRecord> {
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard
            .get_mut(job_id)
            .ok_or_else(|| RuntimeError::JobNotFound(job_id.to_owned()))?;
        entry.cancel_flag.store(true, Ordering::Relaxed);
        if !entry.record.state.is_terminal() {
            entry.record.state = JobState::Cancelled;
            entry.record.stage = "cancelled".to_owned();
            entry.record.updated_at_unix_s = unix_now_s();
            let _ = entry.tx.send(JobEvent {
                job: entry.record.clone(),
            });
        }
        Ok(entry.record.clone())
    }

    /// Requests cooperative cancellation of all non-terminal jobs, returning how many were
    /// transitioned to [`JobState::Cancelled`].
    #[must_use]
    pub fn cancel_all_active(&self) -> usize {
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let now = unix_now_s();
        let mut cancelled = 0;
        for entry in guard.values_mut() {
            entry.cancel_flag.store(true, Ordering::Release);
            if !entry.record.state.is_terminal() {
                entry.record.state = JobState::Cancelled;
                entry.record.stage = "cancelled".to_owned();
                entry.record.updated_at_unix_s = now;
                let _ = entry.tx.send(JobEvent {
                    job: entry.record.clone(),
                });
                cancelled += 1;
            }
        }
        cancelled
    }

    /// Returns the latest snapshot of `job_id`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::JobNotFound`] if `job_id` does not exist.
    pub fn get(&self, job_id: &str) -> Result<JobRecord> {
        let guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get(job_id)
            .map(|e| e.record.clone())
            .ok_or_else(|| RuntimeError::JobNotFound(job_id.to_owned()))
    }

    /// Lists all tracked jobs sorted newest-first.
    #[must_use]
    pub fn list(&self) -> Vec<JobRecord> {
        let guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out: Vec<JobRecord> = guard.values().map(|e| e.record.clone()).collect();
        out.sort_by(|a, b| {
            b.created_at_unix_s
                .cmp(&a.created_at_unix_s)
                .then_with(|| a.id.cmp(&b.id))
        });
        out
    }

    /// Subscribes to live [`JobEvent`] updates for `job_id`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::JobNotFound`] if `job_id` does not exist.
    pub fn subscribe(&self, job_id: &str) -> Result<(JobRecord, broadcast::Receiver<JobEvent>)> {
        let guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard
            .get(job_id)
            .ok_or_else(|| RuntimeError::JobNotFound(job_id.to_owned()))?;
        Ok((entry.record.clone(), entry.tx.subscribe()))
    }
}

fn merge_json_metadata(slot: &mut Option<serde_json::Value>, patch: serde_json::Value) {
    match (slot.as_mut(), patch) {
        (Some(serde_json::Value::Object(existing)), serde_json::Value::Object(incoming)) => {
            for (k, v) in incoming {
                existing.insert(k, v);
            }
        }
        (_, incoming) => {
            *slot = Some(incoming);
        }
    }
}

fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::{JobManager, JobState};
    use crate::model::ModelCapability;

    #[test]
    fn test_should_track_job_lifecycle_and_cancel_cooperatively() -> anyhow::Result<()> {
        let mgr = JobManager::new();
        let (rec, token) = mgr.create(ModelCapability::Music, "ace-music-v1");
        assert_eq!(rec.state, JobState::Queued);
        assert!(!token.is_cancelled());

        let (_, mut rx) = mgr.subscribe(&rec.id)?;
        mgr.update_progress(&rec.id, JobState::Running, 0.5, "step 20/40")?;
        let ev = rx.try_recv()?;
        assert_eq!(ev.job.state, JobState::Running);
        assert!((ev.job.progress - 0.5).abs() < 1e-6);

        let cancelled = mgr.cancel(&rec.id)?;
        assert_eq!(cancelled.state, JobState::Cancelled);
        assert!(token.is_cancelled());

        // Subsequent progress updates after cancellation are ignored (terminal state).
        let after = mgr.complete(&rec.id, Some("art-1".to_owned()))?;
        assert_eq!(after.state, JobState::Cancelled);
        Ok(())
    }

    #[test]
    fn test_should_cancel_all_active_jobs_without_touching_completed() -> anyhow::Result<()> {
        let mgr = JobManager::new();
        let (done_rec, done_tok) = mgr.create(ModelCapability::Image, "flux");
        mgr.complete(&done_rec.id, Some("art-done".to_owned()))?;
        let (run_rec, run_tok) = mgr.create(ModelCapability::Music, "ace-music");
        mgr.update_progress(&run_rec.id, JobState::Running, 0.3, "sampling")?;
        let (queued_rec, queued_tok) = mgr.create(ModelCapability::Video, "ltx");

        let count = mgr.cancel_all_active();
        assert_eq!(count, 2);
        assert!(run_tok.is_cancelled());
        assert!(queued_tok.is_cancelled());
        assert!(done_tok.is_cancelled());
        assert_eq!(mgr.get(&done_rec.id)?.state, JobState::Completed);
        assert_eq!(mgr.get(&run_rec.id)?.state, JobState::Cancelled);
        assert_eq!(mgr.get(&queued_rec.id)?.state, JobState::Cancelled);
        assert_eq!(mgr.cancel_all_active(), 0);
        Ok(())
    }
}
