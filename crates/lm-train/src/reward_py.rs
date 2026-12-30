//! Sandboxed PocketPy v2 reward verifier for generative GRPO / RLOO (`clade:DES-575`).
//!
//! Runs a dedicated OS-thread Actor owning a single PocketPy VM slot (`PK_ENABLE_OS=0`,
//! `PK_ENABLE_DLL=0`, 16 MiB heap cap, per-call watchdog timeout) so reward evaluation is:
//! - `Send + Sync + Clone` across multi-threaded eval / rollout loops;
//! - microsecond-latency per rollout (compiles the script once on startup);
//! - strictly sandboxed (no ambient filesystem, network, or shell access);
//! - cleanly torn down on [`Drop`] (worker exits and releases its VM slot).
#![forbid(unsafe_code)]

use std::{
    fmt,
    io::Read as _,
    path::Path,
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::Duration,
};

use tensa_pocketpy_sys::{PyVal, PyVm, VmConfig};

use crate::error::{LmTrainError, Result};

const MAX_REWARD_SCRIPT_BYTES: u64 = 1024 * 1024;
const MAX_REWARD_EXPR_BYTES: usize = 4096;
const REWARD_VM_HEAP_BYTES: usize = 16 * 1024 * 1024;
const MAX_REWARD_TIMEOUT_MS: u64 = 600_000;

struct ScoreRequest {
    prompt: String,
    completion: String,
    answer: String,
    reply: flume::Sender<Result<f64>>,
}

struct PyRewardWorker {
    tx: Option<flume::Sender<ScoreRequest>>,
    handle: Mutex<Option<JoinHandle<()>>>,
    label: String,
    timeout_ms: u64,
}

impl Drop for PyRewardWorker {
    fn drop(&mut self) {
        // Close channel first so the worker loop exits cleanly, then join to guarantee the VM
        // slot is returned before `PyRewardWorker` finishes dropping.
        drop(self.tx.take());
        if let Some(handle) = self
            .handle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            let _ = handle.join();
        }
    }
}

/// Sandboxed in-process Python reward verifier (`py:<path.py>` or `py-expr:<expr>`).
#[derive(Clone)]
pub struct PyScriptReward {
    worker: Arc<PyRewardWorker>,
}

impl fmt::Debug for PyScriptReward {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PyScriptReward")
            .field("label", &self.worker.label)
            .field("timeout_ms", &self.worker.timeout_ms)
            .finish()
    }
}

impl PyScriptReward {
    /// Loads and compiles a Python reward script file that defines
    /// `def score(prompt, completion, answer) -> float`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if the file is unreadable, exceeds 1 MiB, fails to
    /// compile, or does not define a `score` function.
    #[allow(clippy::disallowed_types)] // Synchronous bounded script reader without Tokio.
    pub fn from_file(path: &Path, timeout_ms: u64) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        let mut source = String::new();
        file.take(MAX_REWARD_SCRIPT_BYTES + 1)
            .read_to_string(&mut source)?;
        if source.len() as u64 > MAX_REWARD_SCRIPT_BYTES {
            return Err(LmTrainError::InvalidInput(format!(
                "py reward script `{}` exceeds {MAX_REWARD_SCRIPT_BYTES}-byte limit",
                path.display()
            )));
        }
        Self::from_source(&source, &path.display().to_string(), timeout_ms)
    }

    /// Compiles an inline Python reward expression (`py-expr:<expr>`) with variables
    /// `prompt`, `completion`, and `answer`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if the expression is empty, exceeds 4 KiB, or has a
    /// syntax error.
    pub fn from_expr(expr: &str, timeout_ms: u64) -> Result<Self> {
        let trimmed = expr.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_REWARD_EXPR_BYTES {
            return Err(LmTrainError::InvalidInput(format!(
                "py-expr length must be in 1..={MAX_REWARD_EXPR_BYTES}"
            )));
        }
        if trimmed.contains('\n') || trimmed.contains('\r') {
            return Err(LmTrainError::InvalidInput(
                "py-expr must be a single-line Python expression; use `py:<path.py>` for scripts"
                    .to_owned(),
            ));
        }
        let wrapped = format!("def score(prompt, completion, answer):\n    return ({trimmed})\n");
        Self::from_source(&wrapped, "<py-expr>", timeout_ms)
    }

    /// Compiles a Python reward source string that defines `def score(prompt, completion, answer)`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if compilation fails or `score` is missing.
    pub fn from_source(source: &str, label: &str, timeout_ms: u64) -> Result<Self> {
        if timeout_ms == 0 || timeout_ms > MAX_REWARD_TIMEOUT_MS {
            return Err(LmTrainError::InvalidInput(format!(
                "py reward timeout_ms must be in 1..={MAX_REWARD_TIMEOUT_MS}, got {timeout_ms}"
            )));
        }
        let effective_timeout = timeout_ms;
        let (tx, rx) = flume::bounded::<ScoreRequest>(64);
        let (init_tx, init_rx) = flume::bounded::<Result<()>>(1);

        let src_owned = source.to_owned();
        let label_owned = label.to_owned();
        let handle = std::thread::Builder::new()
            .name("tensa-py-reward".to_owned())
            .spawn(move || {
                let vm = match PyVm::new(VmConfig {
                    max_heap_bytes: REWARD_VM_HEAP_BYTES,
                    timeout_ms: effective_timeout,
                }) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = init_tx.send(Err(LmTrainError::InvalidInput(format!(
                            "failed to initialize PocketPy reward VM: {e}"
                        ))));
                        return;
                    }
                };

                if let Err(e) = vm.exec(&src_owned, &label_owned) {
                    let _ = init_tx.send(Err(LmTrainError::InvalidInput(format!(
                        "failed to load Python reward `{label_owned}`: {e}"
                    ))));
                    return;
                }

                // Verify `callable(score)` at load time so misconfigured scripts fail fast.
                match vm.eval("'score' in globals() and callable(score)") {
                    Ok(PyVal::Bool(true)) => {}
                    Ok(_) => {
                        let _ = init_tx.send(Err(LmTrainError::InvalidInput(format!(
                            "Python reward `{label_owned}` must define `def score(prompt, \
                             completion, answer)`"
                        ))));
                        return;
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(LmTrainError::InvalidInput(format!(
                            "failed to verify `score` in `{label_owned}`: {e}"
                        ))));
                        return;
                    }
                }

                let _ = init_tx.send(Ok(()));

                while let Ok(req) = rx.recv() {
                    let outcome = eval_score(&vm, &req.prompt, &req.completion, &req.answer);
                    vm.clear_captured_stdout();
                    let _ = req.reply.send(outcome);
                }
            })
            .map_err(|e| {
                LmTrainError::InvalidInput(format!("failed to spawn py reward worker thread: {e}"))
            })?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                worker: Arc::new(PyRewardWorker {
                    tx: Some(tx),
                    handle: Mutex::new(Some(handle)),
                    label: label.to_owned(),
                    timeout_ms: effective_timeout,
                }),
            }),
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(LmTrainError::InvalidInput(
                    "Python reward worker exited unexpectedly during initialization".to_owned(),
                ))
            }
        }
    }

    /// Evaluates `score(prompt, completion, answer)` inside the isolated PocketPy sandbox.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on Python exception, timeout, or non-finite return.
    pub fn score(&self, prompt: &str, completion: &str, answer: &str) -> Result<f64> {
        let Some(ref tx) = self.worker.tx else {
            return Err(LmTrainError::InvalidInput(
                "Python reward worker has already shut down".to_owned(),
            ));
        };
        let (reply_tx, reply_rx) = flume::bounded(1);
        tx.send(ScoreRequest {
            prompt: prompt.to_owned(),
            completion: completion.to_owned(),
            answer: answer.to_owned(),
            reply: reply_tx,
        })
        .map_err(|_| {
            LmTrainError::InvalidInput("Python reward worker channel closed".to_owned())
        })?;
        let wait = Duration::from_millis(self.worker.timeout_ms.saturating_add(5_000));
        reply_rx.recv_timeout(wait).map_err(|_| {
            LmTrainError::InvalidInput("Python reward worker timed out or terminated".to_owned())
        })?
    }
}

fn eval_score(vm: &PyVm, prompt: &str, completion: &str, answer: &str) -> Result<f64> {
    let ret = vm
        .call_global(
            "score",
            &[
                PyVal::Str(prompt.to_owned()),
                PyVal::Str(completion.to_owned()),
                PyVal::Str(answer.to_owned()),
            ],
        )
        .map_err(|e| LmTrainError::InvalidInput(format!("Python reward failed: {e}")))?;

    let val = match ret {
        PyVal::Bool(b) => {
            if b {
                1.0
            } else {
                0.0
            }
        }
        other => other.as_f64().ok_or_else(|| {
            LmTrainError::InvalidInput(format!(
                "Python reward `score()` must return float, int, or bool; got {other:?}"
            ))
        })?,
    };
    if !val.is_finite() {
        return Err(LmTrainError::InvalidInput(format!(
            "Python reward `score()` returned non-finite value {val}"
        )));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_expr_and_script_score_correctly() {
        let expr_v = PyScriptReward::from_expr("1.0 if answer in completion else -0.5", 1000)
            .expect("compile expr");
        assert_eq!(
            expr_v.score("q", "the answer is 42", "42").expect("hit"),
            1.0
        );
        assert_eq!(expr_v.score("q", "nope", "42").expect("miss"), -0.5);

        let script = r#"
import json

def score(prompt, completion, answer):
    try:
        obj = json.loads(completion)
    except Exception:
        return 0.0
    return 1.0 if str(obj.get("ans")) == answer else 0.25
"#;
        let script_v = PyScriptReward::from_source(script, "json_check.py", 1000).expect("load");
        assert_eq!(
            script_v.score("p", r#"{"ans": 42}"#, "42").expect("exact"),
            1.0
        );
        assert_eq!(
            script_v.score("p", r#"{"ans": 7}"#, "42").expect("partial"),
            0.25
        );
        assert_eq!(
            script_v.score("p", "not json", "42").expect("bad json"),
            0.0
        );
    }

    #[test]
    fn py_reward_enforces_sandbox_timeout_and_finite_output() {
        // Zero ambient OS access (`PK_ENABLE_OS=0`): `import os` must fail cleanly.
        let os_attempt = PyScriptReward::from_source(
            "import os\ndef score(p, c, a): return 1.0\n",
            "bad_os.py",
            500,
        );
        assert!(os_attempt.is_err(), "import os must be blocked in sandbox");

        // Infinite loop must hit watchdog TimeoutError.
        let loop_v = PyScriptReward::from_source(
            "def score(p, c, a):\n    while True:\n        pass\n",
            "loop.py",
            50,
        )
        .expect("compile loop");
        let err = loop_v.score("p", "c", "a").expect_err("expected timeout");
        assert!(err.to_string().contains("TimeoutError"), "err={err}");

        // Non-finite NaN return must be rejected.
        let nan_v = PyScriptReward::from_expr("float('nan')", 500).expect("compile nan");
        let err = nan_v
            .score("p", "c", "a")
            .expect_err("expected nan rejection");
        assert!(err.to_string().contains("non-finite"), "err={err}");
    }
}
