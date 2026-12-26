//! Sandboxed local script execution endpoint (`POST /v1/sandbox/run`) for the embedded Web UI.
//!
//! Security model (defense in depth):
//! - Mounted inside `/v1` (inherits `auth_middleware`, `rate_limit_middleware`, `host_guard`, and
//!   `DefaultBodyLimit`).
//! - Refuses execution when bound to a non-loopback address without an API key.
//! - Runs every script inside a fresh temporary working directory removed immediately after exit.
//! - Clears all inherited process environment variables (`env_clear()`), preventing leakage of
//!   `HF_TOKEN`, `QWEN4_API_KEY`, cloud credentials, etc.
//! - Uses argv-only `tokio::process::Command` execution (never `sh -c` string interpolation).
//! - On macOS, wraps execution in `/usr/bin/sandbox-exec` denying all network access, denying
//!   writes outside the ephemeral working directory, and blocking sensitive home credential paths.
//! - Enforces hard concurrency cap (2), timeout (`500..=30_000 ms`, `kill_on_drop`), and bounded
//!   `stdout`/`stderr` capture (64 KiB each).

use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use axum::{Json, extract::State};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    process::Command,
    sync::Semaphore,
    time,
};
use uuid::Uuid;

use crate::qwen4::{AppState, middleware::ApiError};

/// Maximum accepted script source length in bytes (128 KiB).
const MAX_CODE_BYTES: usize = 128 * 1024;
/// Maximum bytes retained per output stream (`stdout` and `stderr` independently).
const MAX_OUTPUT_BYTES: usize = 64 * 1024;
/// Default script timeout in milliseconds.
const DEFAULT_TIMEOUT_MS: u64 = 15_000;
/// Minimum allowed timeout in milliseconds.
const MIN_TIMEOUT_MS: u64 = 500;
/// Maximum allowed timeout in milliseconds.
const MAX_TIMEOUT_MS: u64 = 30_000;
/// Maximum concurrent sandboxed executions.
const MAX_CONCURRENT_RUNS: usize = 2;

static SANDBOX_SEMAPHORE: OnceLock<Arc<Semaphore>> = OnceLock::new();

fn sandbox_semaphore() -> &'static Arc<Semaphore> {
    SANDBOX_SEMAPHORE.get_or_init(|| Arc::new(Semaphore::new(MAX_CONCURRENT_RUNS)))
}

/// Request payload for `POST /v1/sandbox/run`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SandboxRunRequest {
    /// Script language identifier (`python`, `bash`, `sh`, `javascript`, `node`, `rust`).
    pub language: String,
    /// Source code to execute.
    pub code: String,
    /// Optional execution timeout in milliseconds (`500..=30000`, default `15000`).
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

/// Response payload for `POST /v1/sandbox/run`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SandboxRunResponse {
    /// Normalized language name.
    pub language: String,
    /// Human-readable runtime & sandbox description.
    pub runtime: String,
    /// Whether OS kernel sandboxing (`sandbox-exec`) was active.
    pub sandboxed: bool,
    /// Process exit code (`None` when terminated by signal or timeout).
    pub exit_code: Option<i32>,
    /// `true` when execution hit the configured timeout and was killed.
    pub timed_out: bool,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Captured standard output (UTF-8 lossy, capped at 64 KiB).
    pub stdout: String,
    /// Captured standard error (UTF-8 lossy, capped at 64 KiB).
    pub stderr: String,
    /// `true` if `stdout` or `stderr` exceeded the 64 KiB capture cap.
    pub truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SandboxLanguage {
    Python,
    Bash,
    Node,
    Rust,
}

impl SandboxLanguage {
    fn parse(raw: &str) -> Result<Self, ApiError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "python" | "py" | "python3" => Ok(Self::Python),
            "bash" | "sh" | "shell" | "zsh" => Ok(Self::Bash),
            "javascript" | "js" | "mjs" | "node" => Ok(Self::Node),
            "rust" | "rs" => Ok(Self::Rust),
            other => Err(ApiError::bad_request(format!(
                "unsupported sandbox language `{other}` (supported: python, bash, \
                 javascript/node, rust)"
            ))),
        }
    }

    const fn canonical_name(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Bash => "bash",
            Self::Node => "node",
            Self::Rust => "rust",
        }
    }

    const fn filename(self) -> &'static str {
        match self {
            Self::Python => "script.py",
            Self::Bash => "script.sh",
            Self::Node => "script.mjs",
            Self::Rust => "main.rs",
        }
    }
}

/// `POST /v1/sandbox/run` — executes a short script inside an isolated, time-bounded sandbox.
pub async fn run_sandbox(
    State(state): State<AppState>,
    Json(req): Json<SandboxRunRequest>,
) -> Result<Json<SandboxRunResponse>, ApiError> {
    // Refuse unauthenticated remote sandbox execution as defense in depth.
    let cfg = state.config.load();
    if !cfg.listen_addr.ip().is_loopback() && cfg.api_key.is_none() {
        return Err(ApiError::forbidden(
            "sandbox execution is disabled on unauthenticated non-loopback listeners",
        ));
    }
    drop(cfg);

    let lang = SandboxLanguage::parse(&req.language)?;
    if req.code.trim().is_empty() {
        return Err(ApiError::bad_request("code must be non-empty"));
    }
    if req.code.len() > MAX_CODE_BYTES {
        return Err(ApiError::bad_request(format!(
            "code exceeds maximum size of {MAX_CODE_BYTES} bytes"
        )));
    }
    if req.code.as_bytes().contains(&0) {
        return Err(ApiError::bad_request("code must not contain NUL bytes"));
    }

    let timeout_ms = req.timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS);
    if !(MIN_TIMEOUT_MS..=MAX_TIMEOUT_MS).contains(&timeout_ms) {
        return Err(ApiError::bad_request(format!(
            "timeoutMs must be within {MIN_TIMEOUT_MS}..={MAX_TIMEOUT_MS}"
        )));
    }

    let Ok(_permit) = Arc::clone(sandbox_semaphore()).try_acquire_owned() else {
        return Err(ApiError::overloaded(
            "too many concurrent sandbox runs; please wait for the active script to finish",
        ));
    };

    let response = execute_in_sandbox(lang, &req.code, Duration::from_millis(timeout_ms)).await?;
    Ok(Json(response))
}

async fn execute_in_sandbox(
    lang: SandboxLanguage,
    code: &str,
    timeout: Duration,
) -> Result<SandboxRunResponse, ApiError> {
    let raw_dir = std::env::temp_dir().join(format!("qwen4-sandbox-{}", Uuid::new_v4().simple()));
    tokio::fs::create_dir_all(&raw_dir).await.map_err(|err| {
        ApiError::internal(format!("failed creating sandbox work directory: {err}"))
    })?;
    let work_dir = tokio::fs::canonicalize(&raw_dir)
        .await
        .unwrap_or_else(|_| raw_dir.clone());

    let result = run_inside_work_dir(lang, code, &work_dir, timeout).await;
    let _ = tokio::fs::remove_dir_all(&work_dir).await;
    result
}

async fn run_inside_work_dir(
    lang: SandboxLanguage,
    code: &str,
    work_dir: &Path,
    timeout: Duration,
) -> Result<SandboxRunResponse, ApiError> {
    let script_path = work_dir.join(lang.filename());
    tokio::fs::write(&script_path, code.as_bytes())
        .await
        .map_err(|err| ApiError::internal(format!("failed writing sandbox script: {err}")))?;

    let t0 = Instant::now();
    let safe_path = build_safe_path_env();
    let host_home = std::env::var("HOME").ok();

    if lang == SandboxLanguage::Rust {
        let rustc = find_executable("rustc", &safe_path).ok_or_else(|| {
            ApiError::bad_request(
                "`rustc` was not found in PATH on this host; install Rust to run Rust snippets",
            )
        })?;
        let bin_path = work_dir.join("main");
        let compile_args = vec![
            "--edition=2024".to_owned(),
            script_path.display().to_string(),
            "-o".to_owned(),
            bin_path.display().to_string(),
        ];
        // Compile inside work_dir with network denied (allow read of rustup/cargo toolchains).
        let compile_out = spawn_sandboxed_process(
            &rustc,
            &compile_args,
            work_dir,
            &safe_path,
            host_home.as_deref(),
            true,
            timeout,
        )
        .await?;

        if compile_out.timed_out || compile_out.exit_code != Some(0) {
            return Ok(SandboxRunResponse {
                language: lang.canonical_name().to_owned(),
                runtime: runtime_label("Rust 2024 (rustc)", compile_out.sandboxed),
                sandboxed: compile_out.sandboxed,
                exit_code: compile_out.exit_code,
                timed_out: compile_out.timed_out,
                duration_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
                stdout: compile_out.stdout,
                stderr: compile_out.stderr,
                truncated: compile_out.truncated,
            });
        }

        let remaining = timeout.saturating_sub(t0.elapsed());
        if remaining.is_zero() {
            return Ok(SandboxRunResponse {
                language: lang.canonical_name().to_owned(),
                runtime: runtime_label("Rust 2024", compile_out.sandboxed),
                sandboxed: compile_out.sandboxed,
                exit_code: None,
                timed_out: true,
                duration_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
                stdout: String::new(),
                stderr: "timed out before executing compiled binary".to_owned(),
                truncated: false,
            });
        }

        let run_out = spawn_sandboxed_process(
            &bin_path,
            &[],
            work_dir,
            &safe_path,
            host_home.as_deref(),
            false,
            remaining,
        )
        .await?;
        let combined_stderr = if compile_out.stderr.trim().is_empty() {
            run_out.stderr
        } else if run_out.stderr.trim().is_empty() {
            compile_out.stderr
        } else {
            format!("{}\n{}", compile_out.stderr.trim_end(), run_out.stderr)
        };
        return Ok(SandboxRunResponse {
            language: lang.canonical_name().to_owned(),
            runtime: runtime_label("Rust 2024", run_out.sandboxed),
            sandboxed: run_out.sandboxed,
            exit_code: run_out.exit_code,
            timed_out: run_out.timed_out,
            duration_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            stdout: run_out.stdout,
            stderr: combined_stderr,
            truncated: compile_out.truncated || run_out.truncated,
        });
    }

    let (bin, args, label) = match lang {
        SandboxLanguage::Python => {
            let py = find_executable("python3", &safe_path).ok_or_else(|| {
                ApiError::bad_request("`python3` was not found in PATH on this host")
            })?;
            (
                py,
                vec!["-I".to_owned(), script_path.display().to_string()],
                "Python 3",
            )
        }
        SandboxLanguage::Bash => {
            let bash =
                find_executable("bash", &safe_path).unwrap_or_else(|| PathBuf::from("/bin/bash"));
            (
                bash,
                vec![
                    "--noprofile".to_owned(),
                    "--norc".to_owned(),
                    script_path.display().to_string(),
                ],
                "Bash",
            )
        }
        SandboxLanguage::Node => {
            let node = find_executable("node", &safe_path).ok_or_else(|| {
                ApiError::bad_request("`node` was not found in PATH on this host")
            })?;
            (node, vec![script_path.display().to_string()], "Node.js")
        }
        SandboxLanguage::Rust => {
            return Err(ApiError::internal("unexpected Rust dispatch"));
        }
    };

    let run_out = spawn_sandboxed_process(
        &bin,
        &args,
        work_dir,
        &safe_path,
        host_home.as_deref(),
        false,
        timeout,
    )
    .await?;

    Ok(SandboxRunResponse {
        language: lang.canonical_name().to_owned(),
        runtime: runtime_label(label, run_out.sandboxed),
        sandboxed: run_out.sandboxed,
        exit_code: run_out.exit_code,
        timed_out: run_out.timed_out,
        duration_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        stdout: run_out.stdout,
        stderr: run_out.stderr,
        truncated: run_out.truncated,
    })
}

struct ProcessOutcome {
    sandboxed: bool,
    exit_code: Option<i32>,
    timed_out: bool,
    stdout: String,
    stderr: String,
    truncated: bool,
}

async fn spawn_sandboxed_process(
    program: &Path,
    args: &[String],
    work_dir: &Path,
    safe_path: &str,
    host_home: Option<&str>,
    is_rustc_compile: bool,
    timeout: Duration,
) -> Result<ProcessOutcome, ApiError> {
    #[cfg(target_os = "macos")]
    let (mut cmd, sandboxed) = {
        let sandbox_exec = Path::new("/usr/bin/sandbox-exec");
        if sandbox_exec.is_file() {
            let profile = build_macos_sandbox_profile(work_dir, host_home);
            let mut c = Command::new(sandbox_exec);
            c.arg("-p").arg(profile).arg(program).args(args);
            (c, true)
        } else {
            let mut c = Command::new(program);
            c.args(args);
            (c, false)
        }
    };

    #[cfg(not(target_os = "macos"))]
    let (mut cmd, sandboxed) = {
        let _ = host_home;
        let mut c = Command::new(program);
        c.args(args);
        (c, false)
    };

    cmd.current_dir(work_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear()
        .env("PATH", safe_path)
        .env("HOME", work_dir)
        .env("TMPDIR", work_dir)
        .env("LANG", "en_US.UTF-8")
        .env("NO_COLOR", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1");

    // Allow rustc shim to locate its installed toolchain when compiling.
    if is_rustc_compile && let Ok(rustup_home) = std::env::var("RUSTUP_HOME") {
        cmd.env("RUSTUP_HOME", rustup_home);
    } else if is_rustc_compile && let Some(home) = host_home {
        let default_rustup = Path::new(home).join(".rustup");
        if default_rustup.is_dir() {
            cmd.env("RUSTUP_HOME", default_rustup);
        }
    }

    let mut child = cmd
        .spawn()
        .map_err(|err| ApiError::internal(format!("failed to spawn sandbox process: {err}")))?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let stdout_task = tokio::spawn(async move {
        match stdout_pipe {
            Some(pipe) => read_capped(pipe, MAX_OUTPUT_BYTES).await,
            None => (String::new(), false),
        }
    });
    let stderr_task = tokio::spawn(async move {
        match stderr_pipe {
            Some(pipe) => read_capped(pipe, MAX_OUTPUT_BYTES).await,
            None => (String::new(), false),
        }
    });

    let (exit_code, timed_out) = match time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => (status.code(), false),
        Ok(Err(err)) => {
            let _ = child.kill().await;
            return Err(ApiError::internal(format!(
                "failed waiting for sandbox process: {err}"
            )));
        }
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            (None, true)
        }
    };

    let (stdout, out_trunc) = stdout_task.await.unwrap_or_default();
    let (stderr, err_trunc) = stderr_task.await.unwrap_or_default();

    Ok(ProcessOutcome {
        sandboxed,
        exit_code,
        timed_out,
        stdout,
        stderr,
        truncated: out_trunc || err_trunc,
    })
}

async fn read_capped<R: AsyncRead + Unpin>(mut reader: R, max_bytes: usize) -> (String, bool) {
    let mut captured = Vec::new();
    let mut truncated = false;
    let mut chunk = [0_u8; 4096];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let slice = chunk.get(..n).unwrap_or_default();
                if captured.len() < max_bytes {
                    let remaining = max_bytes.saturating_sub(captured.len());
                    let take = slice.len().min(remaining);
                    captured.extend_from_slice(slice.get(..take).unwrap_or_default());
                    if take < slice.len() {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
        }
    }
    (String::from_utf8_lossy(&captured).into_owned(), truncated)
}

#[cfg(target_os = "macos")]
fn build_macos_sandbox_profile(work_dir: &Path, host_home: Option<&str>) -> String {
    let work_escaped = escape_sbpl_str(&work_dir.display().to_string());
    let mut deny_reads = String::new();
    if let Some(home) = host_home
        && !home.is_empty()
        && !home.contains('\0')
        && !home.contains('\n')
    {
        let sensitive_dirs = [
            ".ssh",
            ".aws",
            ".gnupg",
            ".kube",
            ".docker",
            ".config/gh",
            ".config/gcloud",
        ];
        for dir in sensitive_dirs {
            let p = escape_sbpl_str(&format!("{home}/{dir}"));
            deny_reads.push_str(&format!("  (subpath \"{p}\")\n"));
        }
        let sensitive_files = [".netrc", ".cargo/credentials", ".cargo/credentials.toml"];
        for file in sensitive_files {
            let p = escape_sbpl_str(&format!("{home}/{file}"));
            deny_reads.push_str(&format!("  (literal \"{p}\")\n"));
        }
    }

    let deny_read_clause = if deny_reads.is_empty() {
        String::new()
    } else {
        format!("(deny file-read*\n{deny_reads})\n")
    };

    format!(
        "(version 1)\n(allow default)\n(deny network*)\n(deny file-write*)\n(allow file-write* \
         (subpath \"{work_escaped}\") (literal \"/dev/null\"))\n{deny_read_clause}"
    )
}

#[cfg(target_os = "macos")]
fn escape_sbpl_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' | '\r' | '\0' => {}
            other => out.push(other),
        }
    }
    out
}

fn runtime_label(base: &str, sandboxed: bool) -> String {
    if sandboxed {
        format!("{base} · macOS Sandbox (no network)")
    } else {
        format!("{base} · Isolated tmpdir")
    }
}

fn build_safe_path_env() -> String {
    std::env::var("PATH")
        .unwrap_or_else(|_| "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin".to_owned())
}

fn find_executable(name: &str, path_env: &str) -> Option<PathBuf> {
    for dir in std::env::split_paths(path_env) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{SandboxLanguage, execute_in_sandbox};

    #[tokio::test]
    async fn test_should_run_python_script_in_sandbox_and_capture_output() {
        let res = execute_in_sandbox(
            SandboxLanguage::Python,
            "import sys\nprint('hello sandbox')\nprint('warn msg', file=sys.stderr)\n",
            Duration::from_secs(5),
        )
        .await;
        assert!(res.is_ok(), "sandbox python failed: {res:?}");
        if let Ok(out) = res {
            assert_eq!(out.exit_code, Some(0));
            assert!(!out.timed_out);
            assert_eq!(out.stdout.trim(), "hello sandbox");
            assert_eq!(out.stderr.trim(), "warn msg");
        }
    }

    #[tokio::test]
    async fn test_should_enforce_timeout_on_slow_script() {
        let res = execute_in_sandbox(
            SandboxLanguage::Python,
            "import time\ntime.sleep(10)\n",
            Duration::from_millis(600),
        )
        .await;
        assert!(res.is_ok(), "timeout run returned err: {res:?}");
        if let Ok(out) = res {
            assert!(out.timed_out);
            assert_eq!(out.exit_code, None);
        }
    }

    #[tokio::test]
    async fn test_should_run_rust_snippet_in_sandbox() {
        let res = execute_in_sandbox(
            SandboxLanguage::Rust,
            "fn main() { println!(\"rust-2024-ok:{}\", (1..=10).sum::<i32>()); }\n",
            Duration::from_secs(15),
        )
        .await;
        assert!(res.is_ok(), "sandbox rust failed: {res:?}");
        if let Ok(out) = res {
            assert_eq!(out.exit_code, Some(0), "stderr={}", out.stderr);
            assert!(!out.timed_out);
            assert_eq!(out.stdout.trim(), "rust-2024-ok:55");
        }
    }

    #[tokio::test]
    async fn test_should_strip_env_and_block_network_and_outside_writes_on_macos() {
        let probe_file = std::env::temp_dir().join("qwen4_sandbox_escape_probe.txt");
        let _ = tokio::fs::remove_file(&probe_file).await;

        let script = format!(
            "import os, socket\nprint('API_KEY_PRESENT=' + str('QWEN4_API_KEY' in \
             os.environ))\ntry:\n\x20\x20\x20\x20with open({:?}, 'w') as \
             f:\n\x20\x20\x20\x20\x20\x20\x20\x20f.write('escaped')\n\x20\x20\x20\x20print('\
             WRITE_BLOCKED=False')\nexcept \
             Exception:\n\x20\x20\x20\x20print('WRITE_BLOCKED=True')\ntry:\n\x20\x20\x20\x20s = \
             socket.socket()\n\x20\x20\x20\x20s.settimeout(1)\n\x20\x20\x20\x20s.connect(('1.1.1.\
             1', 443))\n\x20\x20\x20\x20print('NET_BLOCKED=False')\nexcept \
             Exception:\n\x20\x20\x20\x20print('NET_BLOCKED=True')\n",
            probe_file.display().to_string()
        );

        let res =
            execute_in_sandbox(SandboxLanguage::Python, &script, Duration::from_secs(5)).await;
        assert!(res.is_ok(), "isolation test failed: {res:?}");
        if let Ok(out) = res {
            assert!(out.stdout.contains("API_KEY_PRESENT=False"), "{out:?}");
            #[cfg(target_os = "macos")]
            if out.sandboxed {
                assert!(out.stdout.contains("WRITE_BLOCKED=True"), "{out:?}");
                assert!(out.stdout.contains("NET_BLOCKED=True"), "{out:?}");
                assert!(!probe_file.exists());
            }
        }
        let _ = tokio::fs::remove_file(&probe_file).await;
    }
}
