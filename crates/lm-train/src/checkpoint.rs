//! Atomic full training-state checkpoints (`save_state` / `load_state`) and GPU OOM automatic
//! `micro_batch` backoff (`clade:RES-233`, Stage A).
#![forbid(unsafe_code)]

use std::{
    collections::HashSet,
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, SyncSender},
    },
    thread::{self, JoinHandle},
};

static ATOMIC_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

use serde::{Deserialize, Serialize};

use crate::error::{LmTrainError, Result};

/// Persisted training resume metadata stored atomically alongside `trainer_state.safetensors`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainingResumeMeta {
    /// Checkpoint schema identifier (`"tensa.train_state/1"`).
    pub schema: String,
    /// Completed optimizer steps.
    pub step: u64,
    /// Current 0-indexed epoch.
    pub epoch: usize,
    /// Next example index within the shuffled epoch order.
    pub data_cursor: usize,
    /// Deterministic PRNG seed / state.
    pub rng_state: u64,
    /// Whether optimizer state buffers are 8-bit block-quantized (`true`) or FP32 (`false`).
    pub optimizer_8bit: bool,
    /// LoRA rank `r`.
    pub rank: usize,
    /// LoRA alpha.
    pub alpha: f32,
    /// BLAKE3 hex digest of `trainer_state.safetensors`.
    pub state_blake3: String,
}

/// Atomically stages and commits a directory using `populate(stage_dir)` via a sibling temporary
/// directory and atomic rename so interruption / Spot preemption never leaves a half-written
/// checkpoint.
///
/// # Errors
///
/// Propagates closure or filesystem I/O errors.
#[allow(clippy::disallowed_methods)]
pub fn write_atomic_dir_with<F>(out_dir: &Path, populate: F) -> Result<()>
where
    F: FnOnce(&Path) -> Result<()>,
{
    let parent = out_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;

    let leaf = out_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("checkpoint");
    let seq = ATOMIC_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = parent.join(format!(".{leaf}.tmp.{}.{seq}", std::process::id()));
    if tmp_dir.exists() {
        std::fs::remove_dir_all(&tmp_dir)?;
    }
    std::fs::create_dir_all(&tmp_dir)?;
    if let Err(err) = populate(&tmp_dir) {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(err);
    }

    if out_dir.exists() {
        let bak_dir = parent.join(format!(".{leaf}.old.{}.{seq}", std::process::id()));
        if bak_dir.exists() {
            std::fs::remove_dir_all(&bak_dir)?;
        }
        std::fs::rename(out_dir, &bak_dir)?;
        if let Err(err) = std::fs::rename(&tmp_dir, out_dir) {
            let _ = std::fs::rename(&bak_dir, out_dir);
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(LmTrainError::Io(err));
        }
        let _ = std::fs::remove_dir_all(&bak_dir);
    } else {
        std::fs::rename(&tmp_dir, out_dir)?;
    }
    Ok(())
}

/// Atomically writes `files` `(relative_filename, bytes)` into `out_dir` via a sibling temporary
/// directory and atomic rename so interruption / Spot preemption never leaves a half-written
/// checkpoint.
///
/// # Errors
///
/// Propagates filesystem I/O errors.
#[allow(clippy::disallowed_methods)]
pub fn write_atomic_dir(out_dir: &Path, files: &[(&str, &[u8])]) -> Result<()> {
    write_atomic_dir_with(out_dir, |tmp_dir| {
        for (name, bytes) in files {
            std::fs::write(tmp_dir.join(name), bytes)?;
        }
        Ok(())
    })
}

/// Runs a training micro-batch closure with automatic `micro_batch` halving on GPU out-of-memory
/// errors (down to `micro_batch = 1`), matching `grad`'s `direct.py` OOM recovery behavior.
///
/// Returns `(output, effective_micro_batch)`.
///
/// # Errors
///
/// Returns the underlying error immediately if it is not an OOM error, or if OOM still occurs at
/// `micro_batch == 1`.
pub fn run_with_oom_backoff<T, F>(initial_micro_batch: usize, mut f: F) -> Result<(T, usize)>
where
    F: FnMut(usize) -> Result<T>,
{
    let mut mb = initial_micro_batch.max(1);
    loop {
        match f(mb) {
            Ok(val) => return Ok((val, mb)),
            Err(err) if err.is_oom() && mb > 1 => {
                let next_mb = (mb / 2).max(1);
                tracing::warn!(
                    prev_micro_batch = mb,
                    next_micro_batch = next_mb,
                    error = %err,
                    "GPU out-of-memory detected; halving micro_batch and retrying"
                );
                mb = next_mb;
            }
            Err(err) => return Err(err),
        }
    }
}

/// Telemetry reported by [`AsyncCheckpointWriter`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AsyncCheckpointStats {
    /// Number of checkpoint write jobs submitted to the background writer.
    pub submitted: u64,
    /// Number of checkpoint write jobs atomically committed to disk.
    pub completed: u64,
    /// Cumulative payload bytes atomically written to disk.
    pub bytes_written: u64,
    /// Currently queued or in-flight checkpoint jobs.
    pub in_flight: usize,
}

struct AsyncCheckpointTask {
    out_dir: PathBuf,
    files: Vec<(String, Vec<u8>)>,
}

struct DrainState {
    in_flight: usize,
    worker_dead: bool,
}

struct AsyncCheckpointShared {
    submitted: AtomicU64,
    completed: AtomicU64,
    bytes_written: AtomicU64,
    in_flight_mirror: AtomicUsize,
    drain: Mutex<DrainState>,
    drain_cv: Condvar,
    last_error: Mutex<Option<String>>,
}

struct WorkerExitGuard {
    shared: Arc<AsyncCheckpointShared>,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        if let Ok(mut st) = self.shared.drain.lock() {
            st.worker_dead = true;
            self.shared.drain_cv.notify_all();
        }
    }
}

/// Non-blocking bounded asynchronous checkpoint writer (`clade:DES-559` §3, `clade:PLAN-130`
/// Phase 2.3).
///
/// The GPU training thread snapshots weights/metadata in host RAM and calls [`Self::submit`],
/// returning in milliseconds so training resumes immediately while a single dedicated background
/// I/O thread commits files atomically via [`write_atomic_dir`]. Bounded channel capacity
/// (`max_in_flight`, default `2`) applies natural backpressure on slow disks so host RAM never
/// grows unboundedly. [`Self::flush`] and [`Drop`] guarantee zero lost checkpoints on shutdown.
pub struct AsyncCheckpointWriter {
    tx: Option<SyncSender<AsyncCheckpointTask>>,
    worker: Option<JoinHandle<()>>,
    shared: Arc<AsyncCheckpointShared>,
}

impl std::fmt::Debug for AsyncCheckpointWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncCheckpointWriter")
            .field("stats", &self.stats())
            .finish()
    }
}

impl AsyncCheckpointWriter {
    /// Spawns a bounded background checkpoint writer with at most `max_in_flight` queued snapshots
    /// (`max_in_flight` is clamped to `1..=16`).
    ///
    /// # Errors
    /// Returns [`LmTrainError::Io`] if the OS refuses to spawn the background writer thread.
    pub fn spawn(max_in_flight: usize) -> Result<Self> {
        let cap = max_in_flight.clamp(1, 16);
        let (tx, rx) = mpsc::sync_channel::<AsyncCheckpointTask>(cap);
        let shared = Arc::new(AsyncCheckpointShared {
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            in_flight_mirror: AtomicUsize::new(0),
            drain: Mutex::new(DrainState {
                in_flight: 0,
                worker_dead: false,
            }),
            drain_cv: Condvar::new(),
            last_error: Mutex::new(None),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("tensa-async-checkpoint".to_owned())
            .spawn(move || {
                let _exit_guard = WorkerExitGuard {
                    shared: Arc::clone(&worker_shared),
                };
                while let Ok(task) = rx.recv() {
                    let total_bytes: u64 = task.files.iter().map(|(_, b)| b.len() as u64).sum();
                    let refs: Vec<(&str, &[u8])> = task
                        .files
                        .iter()
                        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
                        .collect();
                    match write_atomic_dir(&task.out_dir, &refs) {
                        Ok(()) => {
                            worker_shared.completed.fetch_add(1, Ordering::Release);
                            worker_shared
                                .bytes_written
                                .fetch_add(total_bytes, Ordering::Relaxed);
                        }
                        Err(err) => {
                            if let Ok(mut guard) = worker_shared.last_error.lock()
                                && guard.is_none()
                            {
                                *guard = Some(format!(
                                    "async checkpoint write to `{}` failed: {err}",
                                    task.out_dir.display()
                                ));
                            }
                        }
                    }
                    if let Ok(mut st) = worker_shared.drain.lock() {
                        st.in_flight = st.in_flight.saturating_sub(1);
                        worker_shared
                            .in_flight_mirror
                            .store(st.in_flight, Ordering::Release);
                        if st.in_flight == 0 {
                            worker_shared.drain_cv.notify_all();
                        }
                    }
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            worker: Some(worker),
            shared,
        })
    }

    /// Surfaces any prior background write error and clears it.
    fn take_last_error(&self) -> Result<()> {
        let mut guard = self.shared.last_error.lock().map_err(|_| {
            LmTrainError::Io(std::io::Error::other(
                "async checkpoint last_error lock poisoned",
            ))
        })?;
        if let Some(msg) = guard.take() {
            return Err(LmTrainError::Io(std::io::Error::other(msg)));
        }
        Ok(())
    }

    /// Enqueues an atomic checkpoint snapshot `(relative_name, bytes)` for background commit.
    ///
    /// Blocks only if `max_in_flight` checkpoints are already queued (RAM backpressure).
    ///
    /// # Errors
    /// Propagates any prior background I/O error or returns an error if `out_dir` or any filename
    /// is invalid, duplicated, or attempts path traversal, or if the writer thread has exited.
    pub fn submit(&self, out_dir: PathBuf, files: Vec<(String, Vec<u8>)>) -> Result<()> {
        self.take_last_error()?;
        if out_dir.as_os_str().is_empty()
            || out_dir.to_string_lossy().contains('\0')
            || out_dir
                .components()
                .any(|c| matches!(c, Component::ParentDir))
        {
            return Err(LmTrainError::InvalidInput(format!(
                "invalid checkpoint output directory `{}`",
                out_dir.display()
            )));
        }
        let mut seen = HashSet::with_capacity(files.len());
        for (name, _) in &files {
            if name.is_empty()
                || name.len() > 255
                || name.contains('/')
                || name.contains('\\')
                || name.contains('\0')
            {
                return Err(LmTrainError::InvalidInput(format!(
                    "checkpoint file name `{name}` must be a plain relative file name (1..=255 \
                     bytes)"
                )));
            }
            let comps: Vec<Component<'_>> = Path::new(name).components().collect();
            if !matches!(comps.as_slice(), [Component::Normal(_)]) {
                return Err(LmTrainError::InvalidInput(format!(
                    "checkpoint file name `{name}` must be a single normal path component"
                )));
            }
            if !seen.insert(name.as_str()) {
                return Err(LmTrainError::InvalidInput(format!(
                    "duplicate checkpoint file name `{name}`"
                )));
            }
        }
        let tx = self.tx.as_ref().ok_or_else(|| {
            LmTrainError::Io(std::io::Error::other(
                "async checkpoint writer has been closed",
            ))
        })?;
        {
            let mut st = self.shared.drain.lock().map_err(|_| {
                LmTrainError::Io(std::io::Error::other(
                    "async checkpoint drain lock poisoned",
                ))
            })?;
            if st.worker_dead {
                return Err(LmTrainError::Io(std::io::Error::other(
                    "async checkpoint worker exited unexpectedly",
                )));
            }
            st.in_flight = st.in_flight.saturating_add(1);
            self.shared
                .in_flight_mirror
                .store(st.in_flight, Ordering::Release);
        }
        self.shared.submitted.fetch_add(1, Ordering::Relaxed);
        if let Err(err) = tx.send(AsyncCheckpointTask { out_dir, files }) {
            if let Ok(mut st) = self.shared.drain.lock() {
                st.in_flight = st.in_flight.saturating_sub(1);
                self.shared
                    .in_flight_mirror
                    .store(st.in_flight, Ordering::Release);
                if st.in_flight == 0 {
                    self.shared.drain_cv.notify_all();
                }
            }
            return Err(LmTrainError::Io(std::io::Error::other(format!(
                "async checkpoint worker disconnected: {err}"
            ))));
        }
        Ok(())
    }

    /// Blocks until every previously submitted checkpoint has been atomically committed to disk.
    ///
    /// # Errors
    /// Returns the first background I/O error encountered since the previous check, or an I/O
    /// error if the background writer thread died unexpectedly.
    pub fn flush(&self) -> Result<()> {
        let mut st = self.shared.drain.lock().map_err(|_| {
            LmTrainError::Io(std::io::Error::other(
                "async checkpoint drain lock poisoned",
            ))
        })?;
        while st.in_flight > 0 && !st.worker_dead {
            st = self.shared.drain_cv.wait(st).map_err(|_| {
                LmTrainError::Io(std::io::Error::other(
                    "async checkpoint drain wait poisoned",
                ))
            })?;
        }
        let crashed = st.worker_dead && st.in_flight > 0;
        drop(st);
        self.take_last_error()?;
        if crashed {
            return Err(LmTrainError::Io(std::io::Error::other(
                "async checkpoint worker terminated while writes were still in flight",
            )));
        }
        Ok(())
    }

    /// Returns point-in-time submission, completion, byte, and in-flight counts.
    #[must_use]
    pub fn stats(&self) -> AsyncCheckpointStats {
        AsyncCheckpointStats {
            submitted: self.shared.submitted.load(Ordering::Relaxed),
            completed: self.shared.completed.load(Ordering::Acquire),
            bytes_written: self.shared.bytes_written.load(Ordering::Relaxed),
            in_flight: self.shared.in_flight_mirror.load(Ordering::Acquire),
        }
    }
}

impl Drop for AsyncCheckpointWriter {
    fn drop(&mut self) {
        // Drop sender first so the worker drains all remaining queued checkpoints and exits
        // cleanly.
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if let Ok(guard) = self.shared.last_error.lock()
            && let Some(ref msg) = *guard
        {
            tracing::error!(error = %msg, "unconsumed async checkpoint writer error on drop");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_halve_micro_batch_on_oom_and_fail_fast_on_non_oom() {
        let mut attempts = Vec::new();
        let (val, used_mb) = run_with_oom_backoff(8, |mb| {
            attempts.push(mb);
            if mb > 2 {
                Err(LmTrainError::OutOfMemory(format!("oom at mb={mb}")))
            } else {
                Ok(mb * 10)
            }
        })
        .expect("recover at mb=2");
        assert_eq!(attempts, vec![8, 4, 2]);
        assert_eq!(used_mb, 2);
        assert_eq!(val, 20);

        // Non-OOM error must not retry
        let mut non_oom_attempts = 0;
        let res: Result<((), usize)> = run_with_oom_backoff(8, |_| {
            non_oom_attempts += 1;
            Err(LmTrainError::InvalidInput("bad batch".to_owned()))
        });
        assert!(res.is_err());
        assert_eq!(non_oom_attempts, 1);
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_should_atomically_replace_checkpoint_directory() {
        let root = tempfile::tempdir().expect("tempdir");
        let ckpt = root.path().join("ckpt");
        write_atomic_dir(&ckpt, &[("a.txt", b"v1")]).expect("write v1");
        assert_eq!(std::fs::read(ckpt.join("a.txt")).expect("read"), b"v1");

        write_atomic_dir(&ckpt, &[("a.txt", b"v2"), ("b.txt", b"extra")]).expect("write v2");
        assert_eq!(std::fs::read(ckpt.join("a.txt")).expect("read"), b"v2");
        assert_eq!(std::fs::read(ckpt.join("b.txt")).expect("read"), b"extra");
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_async_checkpoint_writer_commits_atomically_and_flushes_on_drop() {
        let root = tempfile::tempdir().expect("tempdir");
        let ckpt1 = root.path().join("step_10");
        let ckpt2 = root.path().join("step_20");

        {
            let writer = AsyncCheckpointWriter::spawn(2).expect("spawn writer");
            // Traversal filename rejected synchronously.
            assert!(
                writer
                    .submit(ckpt1.clone(), vec![("../escape.bin".to_owned(), vec![1])])
                    .is_err()
            );

            writer
                .submit(
                    ckpt1.clone(),
                    vec![
                        ("meta.json".to_owned(), b"{\"step\":10}".to_vec()),
                        ("weights.bin".to_owned(), vec![42_u8; 256]),
                    ],
                )
                .expect("submit 1");
            writer.flush().expect("flush 1");
            let st = writer.stats();
            assert_eq!(st.submitted, 1);
            assert_eq!(st.completed, 1);
            assert_eq!(st.in_flight, 0);
            assert_eq!(st.bytes_written, 256 + 11);

            // Second submission relies on Drop to flush cleanly before exiting scope.
            writer
                .submit(
                    ckpt2.clone(),
                    vec![("meta.json".to_owned(), b"{\"step\":20}".to_vec())],
                )
                .expect("submit 2");
        }

        assert_eq!(
            std::fs::read(ckpt1.join("meta.json")).expect("read 1"),
            b"{\"step\":10}"
        );
        assert_eq!(
            std::fs::read(ckpt1.join("weights.bin")).expect("read weights"),
            vec![42_u8; 256]
        );
        assert_eq!(
            std::fs::read(ckpt2.join("meta.json")).expect("read 2"),
            b"{\"step\":20}"
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_async_checkpoint_writer_propagates_errors_and_rejects_bad_names() {
        let root = tempfile::tempdir().expect("tempdir");
        let writer = AsyncCheckpointWriter::spawn(2).expect("spawn writer");

        // Reject "." and duplicate filenames synchronously.
        assert!(
            writer
                .submit(root.path().join("a"), vec![(".".to_owned(), vec![1])])
                .is_err()
        );
        assert!(
            writer
                .submit(
                    root.path().join("a"),
                    vec![
                        ("dup.bin".to_owned(), vec![1]),
                        ("dup.bin".to_owned(), vec![2])
                    ]
                )
                .is_err()
        );

        // Create a regular file as the parent path so background `create_dir_all` fails.
        let blocking_file = root.path().join("not_a_dir");
        std::fs::write(&blocking_file, b"file").expect("write file");
        let bad_ckpt = blocking_file.join("child_ckpt");
        writer
            .submit(bad_ckpt, vec![("meta.json".to_owned(), b"{}".to_vec())])
            .expect("submit bad path");
        assert!(
            writer.flush().is_err(),
            "background I/O error must propagate on flush()"
        );
    }
}
