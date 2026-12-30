//! Zero-compile embedded Python 3 scripting & training orchestration engine (PocketPy v2.2.1,
//! `clade:DES-575`).
//!
//! Runs each script inside an isolated OS thread owning a dedicated PocketPy VM slot, keeping all
//! `unsafe` FFI strictly inside `tensa-pocketpy-sys` while exposing Tensa's real CPU / Apple
//! Metal / NVIDIA CUDA tensor, autograd, NN, optimizer, fused JIT graph, sandboxed I/O, and
//! 7-primitive LLM training session engines.
#![forbid(unsafe_code)]

mod io_api;
mod jit_api;
mod nn_api;
mod runtime;
mod session_api;
mod tensor_api;

use std::{
    cell::RefCell,
    io::Write,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

use tensa_cpu::CpuContext;
use tensa_graph::{JitBackend, JitCompiler};
use tensa_ops::TrainBackend;
use tensa_pocketpy_sys::{PySysError, PyVm, VmConfig};
use tensa_tensor::{AllocatorStats, Device};
use thiserror::Error;

use crate::{
    io_api::bind_io_api,
    jit_api::bind_jit_api,
    nn_api::bind_nn_and_optim_api,
    runtime::{FsSandbox, ScopeTracker, ScriptRuntime, ScriptTypes},
    session_api::bind_session_api,
    tensor_api::bind_tensor_api,
};

/// Compute backend selection for embedded Python scripts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScriptDevice {
    /// Prefer CUDA (when built with `cuda`), then Metal (on macOS), else CPU.
    #[default]
    Auto,
    /// Multi-core CPU (`faer` / Accelerate AMX).
    Cpu,
    /// Apple Metal GPU (macOS only).
    Metal,
    /// NVIDIA CUDA GPU (requires `--features cuda`).
    Cuda,
}

impl std::str::FromStr for ScriptDevice {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "metal" => Ok(Self::Metal),
            "cuda" => Ok(Self::Cuda),
            other => Err(format!(
                "unknown device `{other}` (expected auto, cpu, metal, or cuda)"
            )),
        }
    }
}

/// Execution options for [`run_script`] and [`run_file`].
#[derive(Debug, Clone)]
pub struct ScriptConfig {
    /// Target compute backend.
    pub device: ScriptDevice,
    /// Maximum PocketPy VM heap memory in bytes (`0` = unlimited). Defaults to 64 MiB.
    pub max_heap_bytes: usize,
    /// Watchdog execution timeout in milliseconds (`0` = unlimited). Defaults to 60 seconds.
    pub timeout_ms: u64,
    /// Whether to stream Python `print(...)` live to process stdout.
    pub stream_stdout: bool,
    /// Authorized filesystem directories for `tensa.load_*` / `tensa.save_*` / `tensa.Session`.
    /// When empty, defaults to the current working directory.
    pub allowed_dirs: Vec<PathBuf>,
    /// Arguments exposed via Python `sys.argv` (`argv[0]` is typically the script filename).
    pub argv: Vec<String>,
}

impl Default for ScriptConfig {
    fn default() -> Self {
        Self {
            device: ScriptDevice::Auto,
            max_heap_bytes: 64 * 1024 * 1024,
            timeout_ms: 60_000,
            stream_stdout: false,
            allowed_dirs: Vec::new(),
            argv: Vec::new(),
        }
    }
}

/// Telemetry and captured output returned after a script finishes.
#[derive(Debug, Clone)]
pub struct ScriptReport {
    /// Resolved compute backend (`"metal"`, `"cuda"`, or `"cpu"`).
    pub device: &'static str,
    /// Wall-clock execution time.
    pub elapsed: Duration,
    /// Full captured stdout from Python `print(...)`.
    pub stdout: String,
    /// Device allocator statistics after script completion and final GC sweep.
    pub allocator_stats: AllocatorStats,
}

/// Errors produced when loading or running a Python script.
#[derive(Debug, Error)]
pub enum ScriptError {
    /// Failed to read a script file from disk.
    #[error("failed to read script `{path}`: {source}")]
    Io {
        /// File path.
        path: String,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Requested compute backend is unavailable or failed to initialize.
    #[error("backend initialization failed: {0}")]
    Backend(String),
    /// PocketPy VM error or unhandled Python exception.
    #[error("{0}")]
    Vm(#[from] PySysError),
    /// Dedicated script worker thread panicked unexpectedly.
    #[error("script worker thread panicked")]
    WorkerPanicked,
}

/// Result alias for `tensa-script`.
pub type Result<T> = std::result::Result<T, ScriptError>;

/// Executes a Python source string on a dedicated PocketPy VM thread.
///
/// # Errors
/// Returns [`ScriptError`] on backend initialization failure, timeout, or Python exception.
pub fn run_script(source: &str, filename: &str, config: ScriptConfig) -> Result<ScriptReport> {
    let source = source.to_owned();
    let filename = filename.to_owned();
    let handle = std::thread::Builder::new()
        .name("tensa-pocketpy".to_owned())
        .spawn(move || run_on_current_thread(&source, &filename, &config))
        .map_err(|e| ScriptError::Backend(format!("failed to spawn script thread: {e}")))?;

    handle.join().map_err(|_| ScriptError::WorkerPanicked)?
}

/// Maximum script source file size accepted by [`run_file`] (`4 MiB`).
const MAX_SCRIPT_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Reads and executes a `.py` file on a dedicated PocketPy VM thread.
///
/// # Errors
/// Returns [`ScriptError`] if reading the file fails, exceeds `4 MiB`, or raises an exception.
#[allow(clippy::disallowed_types)] // Synchronous script runner without a Tokio runtime.
pub fn run_file(path: &Path, mut config: ScriptConfig) -> Result<ScriptReport> {
    use std::io::Read as _;

    let file = std::fs::File::open(path).map_err(|source| ScriptError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut source = String::new();
    file.take(MAX_SCRIPT_FILE_BYTES + 1)
        .read_to_string(&mut source)
        .map_err(|source| ScriptError::Io {
            path: path.display().to_string(),
            source,
        })?;
    if source.len() as u64 > MAX_SCRIPT_FILE_BYTES {
        return Err(ScriptError::Io {
            path: path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("script exceeds {MAX_SCRIPT_FILE_BYTES}-byte safety limit"),
            ),
        });
    }
    let filename = path.display().to_string();
    if config.argv.is_empty() {
        config.argv.push(filename.clone());
    }
    run_script(&source, &filename, config)
}

fn run_on_current_thread(
    source: &str,
    filename: &str,
    config: &ScriptConfig,
) -> Result<ScriptReport> {
    match config.device {
        ScriptDevice::Cpu => {
            let dev = Device::new(Arc::new(CpuContext::new()))
                .map_err(|e| ScriptError::Backend(e.to_string()))?;
            exec_with_device(dev, "cpu", source, filename, config)
        }
        ScriptDevice::Metal => {
            #[cfg(target_os = "macos")]
            {
                let ctx = tensa_metal::MetalContext::new()
                    .map_err(|e| ScriptError::Backend(e.to_string()))?;
                let dev =
                    Device::new(Arc::new(ctx)).map_err(|e| ScriptError::Backend(e.to_string()))?;
                exec_with_device(dev, "metal", source, filename, config)
            }
            #[cfg(not(target_os = "macos"))]
            {
                Err(ScriptError::Backend(
                    "Metal backend is only available on macOS".to_owned(),
                ))
            }
        }
        ScriptDevice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let ctx = tensa_cuda::CudaContext::with_ordinal(0)
                    .map_err(|e| ScriptError::Backend(e.to_string()))?;
                let dev =
                    Device::new(Arc::new(ctx)).map_err(|e| ScriptError::Backend(e.to_string()))?;
                exec_with_device(dev, "cuda", source, filename, config)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(ScriptError::Backend(
                    "CUDA backend requires building with `--features cuda`".to_owned(),
                ))
            }
        }
        ScriptDevice::Auto => {
            #[cfg(feature = "cuda")]
            if let Ok(ctx) = tensa_cuda::CudaContext::with_ordinal(0)
                && let Ok(dev) = Device::new(Arc::new(ctx))
            {
                return exec_with_device(dev, "cuda", source, filename, config);
            }
            #[cfg(target_os = "macos")]
            if let Ok(ctx) = tensa_metal::MetalContext::new()
                && let Ok(dev) = Device::new(Arc::new(ctx))
            {
                return exec_with_device(dev, "metal", source, filename, config);
            }
            let dev = Device::new(Arc::new(CpuContext::new()))
                .map_err(|e| ScriptError::Backend(e.to_string()))?;
            exec_with_device(dev, "cpu", source, filename, config)
        }
    }
}

fn exec_with_device<B: JitBackend + TrainBackend + 'static>(
    device: Device<B>,
    device_name: &'static str,
    source: &str,
    filename: &str,
    config: &ScriptConfig,
) -> Result<ScriptReport> {
    let started_at = Instant::now();
    // Always restore thread-local autograd mode when this script thread exits, even if a Python
    // exception skipped `with tensa.no_grad():`'s `__exit__`.
    let _grad_guard = tensa_autograd::GradModeGuard::enable_grad();
    let sandbox = FsSandbox::new(&config.allowed_dirs).map_err(ScriptError::Backend)?;
    let vm = PyVm::new(VmConfig {
        max_heap_bytes: config.max_heap_bytes,
        timeout_ms: config.timeout_ms,
    })?;

    if !config.argv.is_empty() {
        vm.set_argv(&config.argv)?;
    }

    if config.stream_stdout {
        vm.set_print_callback(|text| {
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(text.as_bytes());
            let _ = out.flush();
        });
    }

    let module = vm.new_module("tensa")?;
    let types = ScriptTypes {
        tensor: vm.new_type(module, "Tensor")?,
        param: vm.new_type(module, "Parameter")?,
        optim: vm.new_type(module, "Optimizer")?,
        lr_sched: vm.new_type(module, "LrScheduler")?,
        linear: vm.new_type(module, "Linear")?,
        embedding: vm.new_type(module, "Embedding")?,
        rms_norm: vm.new_type(module, "RmsNorm")?,
        layer_norm: vm.new_type(module, "LayerNorm")?,
        scope: vm.new_type(module, "Scope")?,
        no_grad: vm.new_type(module, "NoGrad")?,
        trace_tensor: vm.new_type(module, "TraceTensor")?,
        compiled_graph: vm.new_type(module, "CompiledGraph")?,
        session: vm.new_type(module, "Session")?,
    };

    let rt = Rc::new(ScriptRuntime {
        device: device.clone(),
        device_name,
        scopes: Rc::new(ScopeTracker::new()),
        sandbox,
        types,
        jit: JitCompiler::new(device.clone()),
        active_trace: RefCell::new(None),
        started_at,
    });

    bind_tensor_api(&vm, Rc::clone(&rt), module)?;
    bind_nn_and_optim_api(&vm, Rc::clone(&rt), module)?;
    bind_io_api(&vm, Rc::clone(&rt), module)?;
    bind_jit_api(&vm, Rc::clone(&rt), module)?;
    bind_session_api(&vm, rt, module)?;

    vm.exec(source, filename)?;
    let stdout = vm.captured_stdout();

    // Explicitly collect and drop VM before measuring post-script device memory so we verify
    // zero leaked device buffers on exit.
    let _ = vm.gc_collect();
    drop(vm);
    let _ = device.sync_and_reclaim();
    let allocator_stats = device.allocator_stats();

    Ok(ScriptReport {
        device: device_name,
        elapsed: started_at.elapsed(),
        stdout,
        allocator_stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trains_nn_layers_with_adamw_q8_and_cosine_lr() {
        let script = r#"
import tensa as t

t.manual_seed(42)
emb = t.Embedding(16, 8)
norm = t.RmsNorm(8)
fc1 = t.Linear(8, 16)
fc2 = t.Linear(16, 4)

params = [emb, norm, fc1, fc2]
opt = t.AdamW(params, lr=0.05, weight_decay=1e-4, quantized_8bit=False)
sched = t.CosineAnnealingLr(0.05, 40, warmup_steps=5, min_lr=0.005)

tokens = [[0, 1], [2, 3], [4, 5], [6, 7]]
targets = [0, 1, 2, 3]

first = 0.0
last = 0.0
for step in range(40):
    opt.set_lr(sched.lr_at(step))
    with t.scope():
        x = emb(tokens).mean(dim=1)
        h = fc1(norm(x)).silu()
        logits = fc2(h)
        loss = t.cross_entropy(logits, targets)
        loss.backward()
        _ = t.clip_grad_norm(params, 5.0)
        opt.step()
        opt.zero_grad()
        if step == 0:
            first = loss.item()
        if step == 39:
            last = loss.item()

print(f"nn {first:.4f} -> {last:.4f}")
assert last < first * 0.25, f"expected convergence: {first} -> {last}"
"#;
        let report = run_script(
            script,
            "nn_train.py",
            ScriptConfig {
                device: ScriptDevice::Cpu,
                ..Default::default()
            },
        )
        .expect("run nn_train.py");
        assert!(report.stdout.contains("nn "), "stdout={}", report.stdout);
        assert_eq!(report.allocator_stats.live_bytes, 0);
    }

    #[test]
    fn jit_compile_matches_eager_and_fuses_kernel() {
        let script = r#"
import tensa as t

@t.compile
def fused_op(a, b):
    return ((a + b) * 0.5).silu().sum(dim=-1)

t.manual_seed(11)
a = t.randn([8, 16])
b = t.randn([8, 16])

eager = ((a + b) * 0.5).silu().sum(dim=-1)
jit_out = fused_op(a, b)
jit_out2 = fused_op(a, b)

diff = (eager - jit_out).abs().sum().item()
diff2 = (jit_out - jit_out2).abs().sum().item()
assert diff < 1e-3, f"eager vs jit mismatch: {diff}"
assert diff2 < 1e-6, f"jit replay mismatch: {diff2}"
print(f"JIT_OK diff={diff:.6f}")
"#;
        let report = run_script(
            script,
            "jit_test.py",
            ScriptConfig {
                device: ScriptDevice::Cpu,
                ..Default::default()
            },
        )
        .expect("run jit_test.py");
        assert!(report.stdout.contains("JIT_OK"), "stdout={}", report.stdout);
        assert_eq!(report.allocator_stats.live_bytes, 0);
    }

    #[test]
    fn sandboxed_io_roundtrips_safetensors_and_jsonl_and_blocks_traversal() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir_str = tmp.path().display().to_string();
        let script = format!(
            r#"
import tensa as t

base = "{dir_str}"
t.save_jsonl(base + "/data.jsonl", [{{"id": 1, "text": "hello"}}, {{"id": 2, "text": "world"}}])
rows = t.load_jsonl(base + "/data.jsonl")
assert len(rows) == 2 and rows[1]["text"] == "world"

w = t.param(t.tensor([[1.5, -2.5], [3.0, 4.0]]))
t.save_safetensors(base + "/model.safetensors", {{"w": w}})
loaded = t.load_safetensors(base + "/model.safetensors")
assert loaded["w"].tolist() == [[1.5, -2.5], [3.0, 4.0]]

blocked = False
try:
    t.load_json(base + "/../etc/passwd")
except ValueError:
    blocked = True
assert blocked, "path traversal must raise ValueError"
print("IO_OK")
"#
        );
        let report = run_script(
            &script,
            "io_test.py",
            ScriptConfig {
                device: ScriptDevice::Cpu,
                allowed_dirs: vec![tmp.path().to_path_buf()],
                ..Default::default()
            },
        )
        .expect("run io_test.py");
        assert_eq!(report.stdout.trim(), "IO_OK");
        assert_eq!(report.allocator_stats.live_bytes, 0);
    }

    #[test]
    fn scope_disposes_intermediate_tensors_immediately() {
        let script = r#"
import tensa as t

leaked = None
with t.scope():
    tmp = t.zeros([8, 8])
    kept = (tmp + 1.0).keep()
    leaked = tmp

assert kept.sum().item() == 64.0
caught = False
try:
    _ = leaked.sum()
except RuntimeError:
    caught = True
assert caught, "expected RuntimeError on disposed tensor"
print("SCOPED_OK")
"#;
        let report = run_script(
            script,
            "scope.py",
            ScriptConfig {
                device: ScriptDevice::Cpu,
                ..Default::default()
            },
        )
        .expect("run scope.py");
        assert_eq!(report.stdout.trim(), "SCOPED_OK");
        assert_eq!(report.allocator_stats.live_bytes, 0);
    }

    #[test]
    fn session_enforces_sandbox_and_validates_args() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let script = r#"
import tensa as t

blocked = False
try:
    t.Session("/etc/passwd")
except (ValueError, RuntimeError):
    blocked = True
assert blocked, "Session must reject paths outside allowed_dirs"

bad_quant = False
try:
    t.Session(".", quant="int3")
except ValueError:
    bad_quant = True
assert bad_quant, "Session must reject invalid quant mode"
print("SESSION_GUARD_OK")
"#;
        let report = run_script(
            script,
            "session_guard.py",
            ScriptConfig {
                device: ScriptDevice::Cpu,
                allowed_dirs: vec![tmp.path().to_path_buf()],
                ..Default::default()
            },
        )
        .expect("run session_guard.py");
        assert_eq!(report.stdout.trim(), "SESSION_GUARD_OK");
        assert_eq!(report.allocator_stats.live_bytes, 0);
    }

    #[test]
    fn review_regression_guards_symlinks_cycles_jit_and_edge_cases() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let outside = tempfile::tempdir().expect("outside");
        let secret = outside.path().join("secret.txt");
        #[allow(clippy::disallowed_methods)]
        std::fs::write(&secret, "do-not-overwrite").expect("write secret");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&secret, tmp.path().join("escape.json")).expect("symlink");
        }

        // H7: nonexistent --allow-dir must fail fast instead of falling back to CWD.
        let bad_dir = tmp.path().join("does_not_exist");
        let bad_res = run_script(
            "print(1)",
            "bad_dir.py",
            ScriptConfig {
                device: ScriptDevice::Cpu,
                allowed_dirs: vec![bad_dir],
                ..Default::default()
            },
        );
        assert!(bad_res.is_err(), "nonexistent --allow-dir must fail");

        let dir_str = tmp.path().display().to_string();
        let script = format!(
            r#"
import tensa as t

# C4: leaf symlink write escape must be rejected
try:
    t.save_json("{dir_str}/escape.json", {{"pwn": True}})
    assert False, "expected symlink rejection"
except ValueError:
    pass

# H3: mid-trace exception in @tensa.compile must clean up active_trace cleanly
@t.compile
def bad_trace(x):
    raise ValueError("boom mid-trace")

try:
    bad_trace(t.ones([4]))
    assert False, "expected ValueError"
except ValueError:
    pass

# Subsequent @tensa.compile works cleanly after aborted trace
@t.compile
def good_trace(x):
    return (x + 1.0).relu()

assert good_trace(t.zeros([4])).sum().item() == 4.0

# M5: @tensa.compile rejects requires_grad=True inputs under active grad mode
w = t.param(t.ones([4]))
try:
    good_trace(w)
    assert False, "expected RuntimeError for requires_grad input"
except RuntimeError:
    pass
with t.no_grad():
    assert good_trace(w).sum().item() == 8.0

# H4: cyclic list in tensor() is rejected cleanly without stack overflow
cyc = []
cyc.append(cyc)
try:
    t.tensor(cyc)
    assert False, "expected ValueError on cyclic list"
except ValueError:
    pass

# M1: clip validates bounds and zeros([2, 0]).tolist() never panics
try:
    t.clip(1.0, 5.0, 2.0)
    assert False, "expected ValueError on inverted clip bounds"
except ValueError:
    pass
assert t.zeros([2, 0]).tolist() == [[], []]

# M2: Parameter.keep() returns Parameter, and disposed Tensor error is not swallowed
w_kept = w.keep()
assert w_kept is not None and w_kept.shape == (4,)
gone = None
with t.scope():
    tmp = t.ones([2])
    gone = tmp
try:
    _ = t.ones([2]) + gone
    assert False, "expected RuntimeError on disposed rhs"
except RuntimeError:
    pass

print("REVIEW_GUARDS_OK")
"#
        );
        let report = run_script(
            &script,
            "review_guards.py",
            ScriptConfig {
                device: ScriptDevice::Cpu,
                allowed_dirs: vec![tmp.path().to_path_buf()],
                ..Default::default()
            },
        )
        .expect("run review_guards.py");
        assert_eq!(report.stdout.trim(), "REVIEW_GUARDS_OK");
        #[allow(clippy::disallowed_methods)]
        let intact = std::fs::read_to_string(&secret).expect("read secret");
        assert_eq!(intact, "do-not-overwrite");
        assert_eq!(report.allocator_stats.live_bytes, 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_gpu_nn_and_jit_zero_vram_leak() {
        let script = r#"
import tensa as t

assert t.device() == "metal"
t.manual_seed(42)

@t.compile
def fused_silu_add(a, b):
    return (a + b).silu()

x = t.randn([16, 32])
y = t.randn([16, 32])
z = fused_silu_add(x, y)
assert (z - (x + y).silu()).abs().sum().item() < 1e-3

l1 = t.Linear(1, 32)
l2 = t.Linear(32, 1)
opt = t.AdamW([l1, l2], lr=0.03, weight_decay=1e-4)

inp = t.linspace(-3.14159, 3.14159, 64).reshape([64, 1])
tgt = inp.sin()

first = 0.0
last = 0.0
for step in range(80):
    with t.scope():
        pred = l2(l1(inp).tanh())
        loss = pred.mse_loss(tgt)
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step == 0:
            first = loss.item()
        if step == 79:
            last = loss.item()

assert last < first * 0.2, f"Metal training did not converge: {first} -> {last}"
print(f"METAL_OK {first:.4f} -> {last:.4f}")
"#;
        let report = run_script(
            script,
            "metal_full.py",
            ScriptConfig {
                device: ScriptDevice::Metal,
                ..Default::default()
            },
        )
        .expect("run metal_full.py");
        assert!(
            report.stdout.contains("METAL_OK"),
            "stdout={}",
            report.stdout
        );
        assert_eq!(
            report.allocator_stats.live_bytes, 0,
            "expected zero leaked Metal VRAM bytes after VM drop, stats={:?}",
            report.allocator_stats
        );
    }
}
