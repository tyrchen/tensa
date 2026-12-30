//! Embedded PocketPy (`tensa-script`) Sandboxed Scripting Workbench endpoints:
//! - `GET  /v1/train/script/examples` — returns curated ready-to-run `tensa` PocketPy templates.
//! - `POST /v1/train/script/run` — executes a submitted Python script in a strict PocketPy VM
//!   sandbox (enforced script byte cap, execution watchdog timeout, isolated RAII scratch dir,
//!   path-traversal rejection, optional `maxVramMb` allocator cap, bounded stdout/stderr, and
//!   structured metric extraction).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path as FsPath, PathBuf},
    str::FromStr,
    time::Instant,
};

use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use tensa_script::{ScriptConfig, ScriptDevice, ScriptError, clear_interrupt, run_script};
use tensa_server::{TensaServerState, routes::api_error};
use uuid::Uuid;

use crate::train_extras::validate_scoped_path;

/// Maximum PocketPy script source bytes accepted over HTTP (`256 KiB`).
pub(crate) const MAX_SCRIPT_SOURCE_BYTES: usize = 256 * 1024;
const MIN_TIMEOUT_MS: u64 = 100;
const DEFAULT_TIMEOUT_MS: u64 = 15_000;
const MAX_TIMEOUT_MS: u64 = 120_000;
const MAX_VRAM_MB_CAP: u64 = 65_536;
const DEFAULT_HEAP_MB: usize = 64;
const MAX_HEAP_MB_CAP: usize = 256;
const MAX_OUTPUT_BYTES: usize = 256 * 1024;
const MAX_READ_ONLY_DIRS: usize = 8;
const MAX_ARGV_ITEMS: usize = 32;

/// Curated PocketPy template metadata returned by `GET /v1/train/script/examples`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptExampleTemplate {
    /// Unique template slug.
    pub id: &'static str,
    /// Display title.
    pub title: &'static str,
    /// Category badge (`"training"`, `"jit"`, `"flywheel"`, `"eval"`, `"lora"`).
    pub category: &'static str,
    /// Short description of what the script demonstrates.
    pub description: &'static str,
    /// Recommended compute device (`"cpu"` or `"auto"`).
    pub recommended_device: &'static str,
    /// Ready-to-run PocketPy source code.
    pub source: &'static str,
}

/// Request payload for `POST /v1/train/script/run`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RunScriptRequest {
    /// Python 3 source code to run inside the PocketPy VM.
    pub source: String,
    /// Optional virtual filename for tracebacks (defaults to `"studio_script.py"`).
    #[serde(default)]
    pub filename: Option<String>,
    /// Compute device (`"auto"`, `"cpu"`, `"metal"`, `"cuda"`, defaults to `"cpu"` for safe fast
    /// sandbox runs unless caller opts into GPU).
    #[serde(default = "default_device")]
    pub device: String,
    /// Watchdog execution timeout in milliseconds (`100..=120_000`, defaults to `15_000`).
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Optional compute device VRAM limit in MiB (`0` = unlimited, capped at `65_536`).
    #[serde(default)]
    pub max_vram_mb: Option<u64>,
    /// Optional PocketPy VM heap limit in MiB (`8..=256`, defaults to `64`).
    #[serde(default)]
    pub max_heap_mb: Option<usize>,
    /// Optional read-only directories authorized for `tensa.load_*` (strictly validated against
    /// server allowed roots and path traversal).
    #[serde(default)]
    pub read_only_dirs: Vec<String>,
    /// Optional command-line arguments exposed as `sys.argv[1..]`.
    #[serde(default)]
    pub argv: Vec<String>,
}

fn default_device() -> String {
    "cpu".to_owned()
}
const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

/// Structured execution response returned by `POST /v1/train/script/run`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RunScriptResponse {
    /// Execution verdict (`"ok"`, `"timeout"`, or `"error"`).
    pub status: &'static str,
    /// Process-style exit code (`0` = ok, `1` = runtime/syntax error, `124` = timeout).
    pub exit_code: i32,
    /// Resolved compute backend (`"cpu"`, `"metal"`, or `"cuda"`).
    pub device: String,
    /// Wall-clock execution duration in milliseconds.
    pub duration_ms: u64,
    /// Bounded captured stdout from `print(...)`.
    pub stdout: String,
    /// Bounded error / traceback output when `status != "ok"`.
    pub stderr: String,
    /// `true` if stdout was truncated to stay within the safety cap.
    pub stdout_truncated: bool,
    /// Structured scalar metrics parsed from `@@metric {...}` JSON lines or `key=value` tokens.
    pub metrics: BTreeMap<String, f64>,
    /// Remaining live device bytes after VM GC & reclaim (0 = zero leak).
    pub allocator_live_bytes: u64,
    /// Peak device bytes allocated during the script run.
    pub allocator_peak_bytes: u64,
}

/// RAII temporary scratch directory without requiring the optional `tempfile` crate under
/// `--features train`.
struct ScratchDirGuard {
    path: PathBuf,
}

impl ScratchDirGuard {
    #[allow(clippy::disallowed_methods)]
    fn create() -> Result<Self, String> {
        let dir = std::env::temp_dir().join(format!("tensa-script-wb-{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create script scratch directory: {e}"))?;
        let canon = std::fs::canonicalize(&dir).unwrap_or(dir);
        Ok(Self { path: canon })
    }

    fn path(&self) -> &FsPath {
        &self.path
    }
}

impl Drop for ScratchDirGuard {
    #[allow(clippy::disallowed_methods)]
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

const SCRIPT_EXAMPLES: &[ScriptExampleTemplate] = &[
    ScriptExampleTemplate {
        id: "nn-autograd-convergence",
        title: "Autograd MLP + Cosine LR Training Loop",
        category: "training",
        description: "Trains an Embedding + RmsNorm + 2-layer MLP with AdamW and \
                      CosineAnnealingLr inside deterministic tensa.scope() frames.",
        recommended_device: "cpu",
        source: r#"import tensa as t

t.manual_seed(42)
emb = t.Embedding(16, 8)
norm = t.RmsNorm(8)
fc1 = t.Linear(8, 16)
fc2 = t.Linear(16, 4)

params = [emb, norm, fc1, fc2]
opt = t.AdamW(params, lr=0.05, weight_decay=1e-4, quantized_8bit=False)
sched = t.CosineAnnealingLr(0.05, 30, warmup_steps=4, min_lr=0.005)

tokens = [[0, 1], [2, 3], [4, 5], [6, 7]]
targets = [0, 1, 2, 3]

first_loss = 0.0
final_loss = 0.0
for step in range(30):
    lr = sched.lr_at(step)
    opt.set_lr(lr)
    with t.scope():
        x = emb(tokens).mean(dim=1)
        h = fc1(norm(x)).silu()
        logits = fc2(h)
        loss = t.cross_entropy(logits, targets)
        loss.backward()
        grad_norm = t.clip_grad_norm(params, 5.0)
        opt.step()
        opt.zero_grad()
        v = loss.item()
        if step == 0:
            first_loss = v
        final_loss = v
        if step % 10 == 0 or step == 29:
            print(f"step={step} loss={v:.4f} lr={lr:.4f} grad_norm={grad_norm:.3f}")

print(f'@@metric {{"initial_loss": {first_loss:.4f}, "final_loss": {final_loss:.4f}, "reduction_pct": {(1.0 - final_loss / max(first_loss, 1e-6)) * 100.0:.2f}}}')
"#,
    },
    ScriptExampleTemplate {
        id: "jit-kernel-fusion",
        title: "Fused Graph JIT Compilation (@tensa.compile)",
        category: "jit",
        description: "Compiles an elementwise SiLU reduction graph via @tensa.compile and \
                      verifies numerical parity against eager execution.",
        recommended_device: "cpu",
        source: r#"import tensa as t

@t.compile
def fused_silu_reduce(a, b):
    return ((a + b) * 0.5).silu().sum(dim=-1)

t.manual_seed(7)
a = t.randn([16, 32])
b = t.randn([16, 32])

eager = ((a + b) * 0.5).silu().sum(dim=-1)
jit_first = fused_silu_reduce(a, b)
jit_replay = fused_silu_reduce(a, b)

max_diff = (eager - jit_first).abs().sum().item()
replay_diff = (jit_first - jit_replay).abs().sum().item()
print(f"device={t.device()} max_diff={max_diff:.6f} replay_diff={replay_diff:.6f}")
print(f'@@metric {{"max_diff": {max_diff:.6f}, "replay_diff": {replay_diff:.6f}}}')
"#,
    },
    ScriptExampleTemplate {
        id: "synthetic-data-flywheel",
        title: "Sandboxed Synthetic JSONL Data Prep & Filter",
        category: "flywheel",
        description: "Generates, deduplicates, and round-trips a synthetic JSONL dataset strictly \
                      inside the isolated sandbox scratch directory.",
        recommended_device: "cpu",
        source: r#"import tensa as t

raw_rows = [
    {"prompt": "Convert 100 C to F", "completion": "212 F"},
    {"prompt": "Convert 0 C to F", "completion": "32 F"},
    {"prompt": "Convert 100 C to F", "completion": "212 F"},
    {"prompt": "Explain TCP handshake", "completion": "SYN, SYN-ACK, ACK establish a reliable session."},
]

seen = {}
clean = []
for r in raw_rows:
    key = r["prompt"].strip().lower()
    if key not in seen and len(r["completion"]) >= 4:
        seen[key] = True
        clean.append(r)

t.save_jsonl("clean_dataset.jsonl", clean)
reloaded = t.load_jsonl("clean_dataset.jsonl")
print(f"raw={len(raw_rows)} clean={len(reloaded)} duplicates_removed={len(raw_rows) - len(reloaded)}")
print(f'@@metric {{"raw_rows": {len(raw_rows)}, "clean_rows": {len(reloaded)}, "dedup_ratio": {len(reloaded) / len(raw_rows):.4f}}}')
"#,
    },
    ScriptExampleTemplate {
        id: "eval-metric-scorer",
        title: "Deterministic Eval Gate & Regression Scorer",
        category: "eval",
        description: "Scores base vs tuned outputs on deterministic exact/contains rules and \
                      computes pass rate and regression count.",
        recommended_device: "cpu",
        source: r#"cases = [
    {"expected": "Paris", "base": "Lyon", "tuned": "The capital is Paris."},
    {"expected": "42", "base": "42", "tuned": "The answer is 42."},
    {"expected": "Rust", "base": "C++", "tuned": "Rust ensures memory safety."},
    {"expected": "200", "base": "200", "tuned": "HTTP 200 OK"},
]

base_pass = 0
tuned_pass = 0
regressions = 0
for c in cases:
    b_ok = c["expected"] in c["base"]
    t_ok = c["expected"] in c["tuned"]
    if b_ok:
        base_pass += 1
    if t_ok:
        tuned_pass += 1
    if b_ok and not t_ok:
        regressions += 1

pass_rate = tuned_pass / len(cases)
print(f"base_pass={base_pass}/{len(cases)} tuned_pass={tuned_pass}/{len(cases)} regressions={regressions}")
print(f'@@metric {{"base_pass_rate": {base_pass / len(cases):.4f}, "pass_rate": {pass_rate:.4f}, "regressions": {regressions}}}')
"#,
    },
    ScriptExampleTemplate {
        id: "lora-session-recipe",
        title: "7-Primitive LLM LoRA Recipe Pattern",
        category: "lora",
        description: "Demonstrates tensor math, gradient clipping, and how to orchestrate \
                      tensa.Session when pointing at an authorized local checkpoint.",
        recommended_device: "cpu",
        source: r#"import tensa as t

# Demonstrate deterministic LoRA low-rank adapter math (B @ A) with zero memory leaks:
t.manual_seed(123)
d_in, d_out, rank = 16, 16, 4
lora_a = t.param(t.randn([d_in, rank]) * 0.1)
lora_b = t.param(t.zeros([rank, d_out]))
opt = t.AdamW([lora_a, lora_b], lr=0.05)

x = t.randn([8, d_in])
target = t.randn([8, d_out])

loss0 = 0.0
loss_end = 0.0
for step in range(25):
    with t.scope():
        pred = x.matmul(lora_a).matmul(lora_b)
        diff = pred - target
        loss = (diff * diff).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
        val = loss.item()
        if step == 0:
            loss0 = val
        loss_end = val

print(f"lora_rank={rank} loss_start={loss0:.4f} loss_end={loss_end:.4f}")
print(f'@@metric {{"rank": {rank}, "loss_start": {loss0:.4f}, "loss_end": {loss_end:.4f}}}')
"#,
    },
];

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> (String, bool) {
    if s.len() <= max_bytes {
        return (s.to_owned(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s[..end].to_owned(), true)
}

/// Parses structured metrics emitted by scripts:
/// 1. Explicit `@@metric { ... }` or `METRIC: { ... }` JSON object lines.
/// 2. Simple `key=number` tokens on stdout lines (keys matching `[a-zA-Z_][a-zA-Z0-9_]*`).
pub(crate) fn parse_script_metrics(stdout: &str) -> BTreeMap<String, f64> {
    let mut metrics = BTreeMap::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        let json_payload = trimmed
            .strip_prefix("@@metric")
            .or_else(|| trimmed.strip_prefix("METRIC:"))
            .map(str::trim);
        if let Some(payload) = json_payload
            && let Ok(serde_json::Value::Object(map)) = serde_json::from_str(payload)
        {
            for (k, v) in map {
                if let Some(num) = v.as_f64()
                    && num.is_finite()
                    && metrics.len() < 128
                {
                    metrics.insert(k, num);
                }
            }
            continue;
        }

        for token in trimmed.split_whitespace() {
            if let Some((raw_k, raw_v)) = token.split_once('=')
                && !raw_k.is_empty()
                && raw_k.len() <= 48
                && raw_k
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && raw_k
                    .bytes()
                    .next()
                    .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
            {
                let clean_v = raw_v.trim_end_matches([',', ';', ')']);
                if let Ok(num) = clean_v.parse::<f64>()
                    && num.is_finite()
                    && metrics.len() < 128
                {
                    metrics.insert(raw_k.to_owned(), num);
                }
            }
        }
    }
    metrics
}

fn is_timeout_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("timeouterror")
        || lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("deadline exceeded")
}

/// `GET /v1/train/script/examples` — returns curated ready-to-run PocketPy script templates.
pub(super) async fn list_script_examples() -> Response {
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "examples": SCRIPT_EXAMPLES,
            "limits": {
                "maxScriptBytes": MAX_SCRIPT_SOURCE_BYTES,
                "minTimeoutMs": MIN_TIMEOUT_MS,
                "defaultTimeoutMs": DEFAULT_TIMEOUT_MS,
                "maxTimeoutMs": MAX_TIMEOUT_MS,
                "maxVramMb": MAX_VRAM_MB_CAP,
                "maxHeapMb": MAX_HEAP_MB_CAP,
            }
        })),
    )
        .into_response()
}

/// `POST /v1/train/script/run` — runs a PocketPy script inside a strict sandboxed VM.
pub(super) async fn run_sandboxed_script(
    State(state): State<TensaServerState>,
    Json(req): Json<RunScriptRequest>,
) -> Response {
    if req.source.trim().is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "empty_script",
            "script source must not be empty",
        );
    }
    if req.source.len() > MAX_SCRIPT_SOURCE_BYTES {
        return api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "script_too_large",
            format!(
                "script exceeds maximum size of {MAX_SCRIPT_SOURCE_BYTES} bytes (got {} bytes)",
                req.source.len()
            ),
        );
    }
    if req.source.bytes().any(|b| b == 0) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_script",
            "script source must not contain NUL bytes",
        );
    }
    if !(MIN_TIMEOUT_MS..=MAX_TIMEOUT_MS).contains(&req.timeout_ms) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_timeout",
            format!("timeoutMs must be in {MIN_TIMEOUT_MS}..={MAX_TIMEOUT_MS}"),
        );
    }
    let device = match ScriptDevice::from_str(&req.device) {
        Ok(d) => d,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_device", msg),
    };
    let max_vram_mb = req.max_vram_mb.unwrap_or(0);
    if max_vram_mb > MAX_VRAM_MB_CAP {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_max_vram_mb",
            format!("maxVramMb must be <= {MAX_VRAM_MB_CAP}"),
        );
    }
    let max_heap_mb = req.max_heap_mb.unwrap_or(DEFAULT_HEAP_MB);
    if !(8..=MAX_HEAP_MB_CAP).contains(&max_heap_mb) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_max_heap_mb",
            format!("maxHeapMb must be in 8..={MAX_HEAP_MB_CAP}"),
        );
    }
    if req.read_only_dirs.len() > MAX_READ_ONLY_DIRS {
        return api_error(
            StatusCode::BAD_REQUEST,
            "too_many_read_only_dirs",
            format!("readOnlyDirs may contain at most {MAX_READ_ONLY_DIRS} entries"),
        );
    }
    if req.argv.len() > MAX_ARGV_ITEMS || req.argv.iter().any(|a| a.len() > 256 || a.contains('\0'))
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_argv",
            format!("argv supports at most {MAX_ARGV_ITEMS} entries (<= 256 bytes each, no NUL)"),
        );
    }

    let filename = req
        .filename
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("studio_script.py")
        .to_owned();
    if filename.len() > 128
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains("..")
        || filename.contains('\0')
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_filename",
            "filename must be a simple basename <= 128 bytes without path separators or `..`",
        );
    }

    let mgr = crate::train_manager(&state);
    let mut allowed_ro_roots = mgr.config().allowed_model_roots.clone();
    if let Some(ref out_root) = mgr.config().allowed_output_root {
        allowed_ro_roots.push(out_root.clone());
    }
    let mut validated_ro_dirs = Vec::with_capacity(req.read_only_dirs.len());
    for raw_dir in &req.read_only_dirs {
        match validate_scoped_path(
            FsPath::new(raw_dir.trim()),
            "readOnlyDirs",
            &allowed_ro_roots,
            true,
        ) {
            Ok(p) if p.is_dir() => validated_ro_dirs.push(p),
            Ok(_) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_read_only_dir",
                    "each readOnlyDirs entry must be an existing directory",
                );
            }
            Err((st, code, msg)) => return api_error(st, code, msg),
        }
    }

    let _permit = match mgr.script_slots.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "script_runner_closed",
                "script runner concurrency limiter is closed",
            );
        }
    };

    let source = req.source;
    let timeout_ms = req.timeout_ms;
    let mut argv = Vec::with_capacity(req.argv.len() + 1);
    argv.push(filename.clone());
    argv.extend(req.argv);
    let requested_device = req.device;

    let joined = tokio::task::spawn_blocking(move || {
        let scratch = ScratchDirGuard::create()
            .map_err(|msg| (StatusCode::INTERNAL_SERVER_ERROR, "scratch_dir_failed", msg))?;
        clear_interrupt();
        let cfg = ScriptConfig {
            device,
            max_heap_bytes: max_heap_mb.saturating_mul(1024 * 1024),
            max_vram_bytes: usize::try_from(max_vram_mb.saturating_mul(1024 * 1024))
                .unwrap_or(usize::MAX),
            timeout_ms,
            stream_stdout: false,
            audit_sync: false,
            allowed_dirs: vec![scratch.path().to_path_buf()],
            read_only_dirs: validated_ro_dirs,
            import_only_dirs: Vec::new(),
            argv,
        };
        let started = Instant::now();
        let exec_res = run_script(&source, &filename, cfg);
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        // Keep scratch guard alive strictly until `run_script` returns, then drop cleanly.
        drop(scratch);

        match exec_res {
            Ok(report) => {
                let (stdout, stdout_truncated) =
                    truncate_utf8_bytes(&report.stdout, MAX_OUTPUT_BYTES);
                let metrics = parse_script_metrics(&stdout);
                Ok(RunScriptResponse {
                    status: "ok",
                    exit_code: 0,
                    device: report.device.to_owned(),
                    duration_ms,
                    stdout,
                    stderr: String::new(),
                    stdout_truncated,
                    metrics,
                    allocator_live_bytes: report.allocator_stats.live_bytes as u64,
                    allocator_peak_bytes: report.allocator_stats.peak_live_bytes as u64,
                })
            }
            Err(ScriptError::Vm(err)) => {
                let err_str = err.to_string();
                let (stderr, _) = truncate_utf8_bytes(&err_str, MAX_OUTPUT_BYTES);
                let timed_out = is_timeout_error(&stderr);
                Ok(RunScriptResponse {
                    status: if timed_out { "timeout" } else { "error" },
                    exit_code: if timed_out { 124 } else { 1 },
                    device: requested_device,
                    duration_ms,
                    stdout: String::new(),
                    stderr,
                    stdout_truncated: false,
                    metrics: BTreeMap::new(),
                    allocator_live_bytes: 0,
                    allocator_peak_bytes: 0,
                })
            }
            Err(other) => {
                let (stderr, _) = truncate_utf8_bytes(&other.to_string(), MAX_OUTPUT_BYTES);
                Ok(RunScriptResponse {
                    status: "error",
                    exit_code: 1,
                    device: requested_device,
                    duration_ms,
                    stdout: String::new(),
                    stderr,
                    stdout_truncated: false,
                    metrics: BTreeMap::new(),
                    allocator_live_bytes: 0,
                    allocator_peak_bytes: 0,
                })
            }
        }
    })
    .await;

    match joined {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "script_worker_panicked",
            format!("script worker failed: {e}"),
        ),
    }
}
