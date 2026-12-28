//! Atomic full training-state checkpoints (`save_state` / `load_state`) and GPU OOM automatic
//! `micro_batch` backoff (`clade:RES-233`, Stage A).
#![forbid(unsafe_code)]

use std::path::Path;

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
    let tmp_dir = parent.join(format!(".{leaf}.tmp.{}", std::process::id()));
    if tmp_dir.exists() {
        std::fs::remove_dir_all(&tmp_dir)?;
    }
    std::fs::create_dir_all(&tmp_dir)?;
    if let Err(err) = populate(&tmp_dir) {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(err);
    }

    if out_dir.exists() {
        let bak_dir = parent.join(format!(".{leaf}.old.{}", std::process::id()));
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
}
