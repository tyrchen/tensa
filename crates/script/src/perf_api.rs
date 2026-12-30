//! Hardware-near performance primitives for `tensa-script` (`clade:DES-575` P0):
//! - `with tensa.autocast("bf16" | "fp16" | "fp8" | "fp32" | "off"):` (`AutocastGuard`)
//! - `with tensa.audit_sync("error" | "warn" | "count") as audit:` (`SyncAuditGuard`)
//! - `tensa.GradScaler(...)` (`tensa_graph::GradScaler`)
//! - `tensa.StepRunner(...)` (`tensa_graph::StepRunner` + `DeviceGradScaler` whole-step capture)
//! - `tensa.checkpoint(fn, *args)` (`tensa_graph::checkpoint` with 16-byte Philox RNG restoration)
#![forbid(unsafe_code)]

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::{Arc, Mutex},
};

use tensa_autograd::{AutogradError, Variable};
use tensa_core::{
    CommandList, DeviceBuffer, PendingWork, SyncAuditGuard, SyncAuditMode,
    amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch, current_autocast},
};
use tensa_graph::{
    CudaGraphMode, DeviceGradScaler, GradScaler, GraphError, JitBackend, StepBucketKey, StepRunner,
    StepTelemetry, checkpoint as graph_checkpoint,
};
use tensa_ops::TrainBackend;
use tensa_pocketpy_sys::{
    PyArg, PyCallbackError, PyModuleHandle, PyReturn, PyVm, call_active_module_fn,
};
use tensa_tensor::Tensor;

use crate::{
    nn_api::{PyOptim, extract_param_list},
    runtime::{ScriptRuntime, TrackedTensor, map_err},
};

/// Context manager returned by `tensa.autocast(...)` with [`Drop`] recovery for PocketPy early
/// exits or unhandled exceptions.
struct PyAutocastCtx {
    policy: AutocastPolicy,
    guard: RefCell<Option<AutocastGuard>>,
}

impl Drop for PyAutocastCtx {
    fn drop(&mut self) {
        if let Ok(mut g) = self.guard.try_borrow_mut() {
            let _ = g.take();
        }
    }
}

/// Shared metrics state for `with tensa.audit_sync(...) as audit:`.
///
/// The [`SyncAuditGuard`] itself is owned exclusively by [`PySyncAuditCtx`] (never by the `as`
/// view object) so keeping `audit` alive after exiting the `with` block can never keep
/// `SyncAuditMode::Error` armed on the thread.
struct SyncAuditMetrics {
    final_calls: Cell<u64>,
    final_bytes: Cell<u64>,
    finished: Cell<bool>,
}

/// Read-only view bound to `as audit` inside `with tensa.audit_sync(...) as audit:`.
struct PySyncAuditView {
    ctx_guard_reader: std::rc::Weak<RefCell<Option<SyncAuditGuard>>>,
    metrics: Rc<SyncAuditMetrics>,
}

impl PySyncAuditView {
    fn snapshot(&self) -> (u64, u64) {
        if !self.metrics.finished.get()
            && let Some(guard_rc) = self.ctx_guard_reader.upgrade()
            && let Ok(g) = guard_rc.try_borrow()
            && let Some(active) = g.as_ref()
        {
            let d = active.delta();
            return (d.d2h_calls, d.d2h_bytes);
        }
        (
            self.metrics.final_calls.get(),
            self.metrics.final_bytes.get(),
        )
    }
}

/// Context manager holding a uniquely owned `Rc<RefCell<Option<SyncAuditGuard>>>` whose weak ref is
/// shared with [`PySyncAuditView`] for live reads inside the `with` block.
struct PySyncAuditOwner {
    mode: SyncAuditMode,
    guard: Rc<RefCell<Option<SyncAuditGuard>>>,
    metrics: Rc<SyncAuditMetrics>,
}

impl PySyncAuditOwner {
    fn finish(&self) {
        if let Ok(mut g) = self.guard.try_borrow_mut()
            && let Some(active) = g.take()
        {
            let d = active.delta();
            self.metrics.final_calls.set(d.d2h_calls);
            self.metrics.final_bytes.set(d.d2h_bytes);
            self.metrics.finished.set(true);
        }
    }
}

impl Drop for PySyncAuditOwner {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Python wrapper over [`tensa_graph::GradScaler`].
struct PyGradScaler {
    inner: RefCell<GradScaler>,
}

/// Python wrapper over [`tensa_graph::StepRunner`] and lazy [`DeviceGradScaler`].
struct PyStepRunner<B: JitBackend + TrainBackend + 'static> {
    runner: RefCell<StepRunner<B>>,
    dev_scaler: RefCell<Option<DeviceGradScaler<B>>>,
    policy: AutocastPolicy,
    max_grad_norm: Option<f32>,
}

const CHECKPOINT_HELPER_PY: &str = r#"
_CKPT_NEXT_ID = 1
_CKPT_FNS = {}

def _register_ckpt(fn, n_args):
    global _CKPT_NEXT_ID
    cid = _CKPT_NEXT_ID
    _CKPT_NEXT_ID += 1
    _CKPT_FNS[cid] = (fn, n_args)
    return cid

def _invoke_ckpt(cid, inputs):
    fn, n_args = _CKPT_FNS[cid]
    with scope():
        out = fn(*inputs[:n_args])
        return out.keep()

def _drop_ckpt_ids(ids):
    for cid in ids:
        _CKPT_FNS.pop(cid, None)

def checkpoint(fn, *args):
    if len(args) == 0:
        raise ValueError("tensa.checkpoint(fn, *args) requires at least one tensor argument")
    dead = _take_dead_ckpt_ids()
    if dead:
        _drop_ckpt_ids(dead)
    extra = []
    if hasattr(fn, "parameters"):
        p_attr = getattr(fn, "parameters")
        if callable(p_attr):
            extra = list(p_attr())
    cid = _register_ckpt(fn, len(args))
    try:
        return _run_checkpoint(cid, args, extra)
    except BaseException:
        _CKPT_FNS.pop(cid, None)
        raise
"#;

fn parse_autocast_policy(spec: &str) -> Result<AutocastPolicy, PyCallbackError> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "off" | "fp32" | "f32" | "float32" | "none" => Ok(AutocastPolicy::Off),
        "bf16" | "bfloat16" => Ok(AutocastPolicy::Bf16),
        "fp16" | "f16" | "float16" => Ok(AutocastPolicy::Fp16),
        "fp8" | "fp8_e4m3" | "f8e4m3" => Ok(AutocastPolicy::Fp8E4M3),
        other => Err(PyCallbackError::value_error(format!(
            "unknown autocast dtype `{other}` (expected 'bf16', 'fp16', 'fp8', 'fp32', or 'off')"
        ))),
    }
}

fn autocast_policy_name(policy: AutocastPolicy) -> &'static str {
    match policy {
        AutocastPolicy::Off => "off",
        AutocastPolicy::Bf16 => "bf16",
        AutocastPolicy::Fp16 => "fp16",
        AutocastPolicy::Fp8E4M3 => "fp8",
    }
}

fn parse_sync_audit_mode(spec: &str) -> Result<SyncAuditMode, PyCallbackError> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(SyncAuditMode::Off),
        "count" | "count_only" => Ok(SyncAuditMode::CountOnly),
        "warn" => Ok(SyncAuditMode::Warn),
        "error" | "strict" => Ok(SyncAuditMode::Error),
        other => Err(PyCallbackError::value_error(format!(
            "unknown audit_sync mode `{other}` (expected 'error', 'warn', 'count', or 'off')"
        ))),
    }
}

fn parse_cuda_graph_mode(spec: &str) -> Result<CudaGraphMode, PyCallbackError> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(CudaGraphMode::Auto),
        "force" | "force_on" | "on" => Ok(CudaGraphMode::ForceOn),
        "off" | "disabled" => Ok(CudaGraphMode::Off),
        other => Err(PyCallbackError::value_error(format!(
            "unknown cuda_graph mode `{other}` (expected 'auto', 'force', or 'off')"
        ))),
    }
}

fn parse_positive_usize(name: &str, raw: i64) -> Result<usize, PyCallbackError> {
    if raw < 1 {
        return Err(PyCallbackError::value_error(format!(
            "{name} must be >= 1, got {raw}"
        )));
    }
    usize::try_from(raw).map_err(|_| PyCallbackError::value_error(format!("{name} out of range")))
}

fn telemetry_to_py(t: StepTelemetry) -> PyReturn {
    PyReturn::Dict(vec![
        ("loss".to_owned(), PyReturn::Float(f64::from(t.loss))),
        (
            "grad_norm".to_owned(),
            PyReturn::Float(f64::from(t.grad_norm)),
        ),
        (
            "skipped_overflow".to_owned(),
            PyReturn::Bool(t.skipped_overflow),
        ),
        (
            "peak_live_bytes".to_owned(),
            PyReturn::Int(t.peak_live_bytes as i64),
        ),
        (
            "loss_scale".to_owned(),
            PyReturn::Float(f64::from(t.loss_scale)),
        ),
        (
            "graph_replayed".to_owned(),
            PyReturn::Bool(t.graph_replayed),
        ),
    ])
}

/// Registers `autocast`, `current_autocast`, `audit_sync`, `GradScaler`, `StepRunner`, and
/// `checkpoint` onto `module`.
pub(crate) fn bind_perf_api<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    bind_autocast_and_audit(vm, Rc::clone(&rt), m)?;
    bind_grad_scaler(vm, Rc::clone(&rt), m)?;
    bind_step_runner(vm, Rc::clone(&rt), m)?;
    bind_checkpoint(vm, rt, m)?;
    Ok(())
}

fn bind_autocast_and_audit<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    // --- autocast ---
    let amp_ty = rt.types.autocast;
    vm.bind_func(m, "autocast(dtype='bf16')", move |args| {
        let policy = parse_autocast_policy(args[0].as_str()?)?;
        Ok(PyReturn::userdata(
            amp_ty,
            PyAutocastCtx {
                policy,
                guard: RefCell::new(None),
            },
        ))
    })?;
    vm.bind_func(m, "current_autocast()", move |_| {
        Ok(PyReturn::Str(
            autocast_policy_name(current_autocast()).to_owned(),
        ))
    })?;
    vm.bind_method(amp_ty, "__enter__(self)", move |args| {
        let ctx = args[0]
            .downcast_ref::<PyAutocastCtx>(amp_ty)
            .ok_or_else(|| PyCallbackError::type_error("expected autocast context"))?;
        let mut g = ctx
            .guard
            .try_borrow_mut()
            .map_err(|_| PyCallbackError::runtime_error("autocast context is already borrowed"))?;
        if g.is_some() {
            return Err(PyCallbackError::runtime_error(
                "autocast context cannot be entered twice",
            ));
        }
        *g = Some(AutocastGuard::enter(ctx.policy));
        Ok(PyReturn::Str(autocast_policy_name(ctx.policy).to_owned()))
    })?;
    vm.bind_method(
        amp_ty,
        "__exit__(self, exc_type=None, exc_val=None, exc_tb=None)",
        move |args| {
            let ctx = args[0]
                .downcast_ref::<PyAutocastCtx>(amp_ty)
                .ok_or_else(|| PyCallbackError::type_error("expected autocast context"))?;
            if let Ok(mut g) = ctx.guard.try_borrow_mut() {
                let _ = g.take();
            }
            Ok(PyReturn::Bool(false))
        },
    )?;

    // --- audit_sync (owner context + separate read-only view bound to `as audit`) ---
    let audit_ty = rt.types.audit_sync;
    let view_ty = rt.types.audit_sync_view;
    vm.bind_func(m, "audit_sync(mode='error')", move |args| {
        let mode = parse_sync_audit_mode(args[0].as_str()?)?;
        Ok(PyReturn::userdata(
            audit_ty,
            PySyncAuditOwner {
                mode,
                guard: Rc::new(RefCell::new(None)),
                metrics: Rc::new(SyncAuditMetrics {
                    final_calls: Cell::new(0),
                    final_bytes: Cell::new(0),
                    finished: Cell::new(false),
                }),
            },
        ))
    })?;
    vm.bind_method(audit_ty, "__enter__(self)", move |args| {
        let ctx = args[0]
            .downcast_ref::<PySyncAuditOwner>(audit_ty)
            .ok_or_else(|| PyCallbackError::type_error("expected audit_sync context"))?;
        let mut g = ctx
            .guard
            .try_borrow_mut()
            .map_err(|_| PyCallbackError::runtime_error("audit_sync context already borrowed"))?;
        if g.is_some() {
            return Err(PyCallbackError::runtime_error(
                "audit_sync context cannot be entered twice",
            ));
        }
        *g = Some(SyncAuditGuard::enter(ctx.mode));
        Ok(PyReturn::userdata(
            view_ty,
            PySyncAuditView {
                ctx_guard_reader: Rc::downgrade(&ctx.guard),
                metrics: Rc::clone(&ctx.metrics),
            },
        ))
    })?;
    vm.bind_method(
        audit_ty,
        "__exit__(self, exc_type=None, exc_val=None, exc_tb=None)",
        move |args| {
            let ctx = args[0]
                .downcast_ref::<PySyncAuditOwner>(audit_ty)
                .ok_or_else(|| PyCallbackError::type_error("expected audit_sync context"))?;
            ctx.finish();
            Ok(PyReturn::Bool(false))
        },
    )?;
    vm.bind_property(view_ty, "calls", move |args| {
        let view = args[0]
            .downcast_ref::<PySyncAuditView>(view_ty)
            .ok_or_else(|| PyCallbackError::type_error("expected SyncAuditView"))?;
        Ok(PyReturn::Int(view.snapshot().0 as i64))
    })?;
    vm.bind_property(view_ty, "bytes", move |args| {
        let view = args[0]
            .downcast_ref::<PySyncAuditView>(view_ty)
            .ok_or_else(|| PyCallbackError::type_error("expected SyncAuditView"))?;
        Ok(PyReturn::Int(view.snapshot().1 as i64))
    })?;
    vm.bind_method(view_ty, "assert_zero(self)", move |args| {
        let view = args[0]
            .downcast_ref::<PySyncAuditView>(view_ty)
            .ok_or_else(|| PyCallbackError::type_error("expected SyncAuditView"))?;
        let (calls, bytes) = view.snapshot();
        if calls > 0 {
            return Err(PyCallbackError::runtime_error(format!(
                "unexpected device-to-host syncs inside audit_sync: calls={calls}, bytes={bytes}"
            )));
        }
        Ok(PyReturn::None)
    })?;
    Ok(())
}

fn bind_grad_scaler<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    let ty = rt.types.grad_scaler;
    vm.bind_func(
        m,
        "GradScaler(init_scale=65536.0, enabled=True, growth_interval=2000)",
        move |args| {
            let init_scale = args[0].as_float()? as f32;
            if !(init_scale.is_finite() && init_scale > 0.0) {
                return Err(PyCallbackError::value_error(
                    "init_scale must be finite and > 0",
                ));
            }
            let enabled = args[1].as_bool()?;
            let growth_raw = args[2].as_int()?;
            if growth_raw < 1 {
                return Err(PyCallbackError::value_error(format!(
                    "growth_interval must be >= 1, got {growth_raw}"
                )));
            }
            let growth_interval = growth_raw as u64;
            let scaler = if enabled {
                GradScaler::new(init_scale).with_growth_interval(growth_interval)
            } else {
                GradScaler::disabled()
            };
            Ok(PyReturn::userdata(
                ty,
                PyGradScaler {
                    inner: RefCell::new(scaler),
                },
            ))
        },
    )?;
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "scale_loss(self, loss)", move |args| {
            let gs = args[0]
                .downcast_ref::<PyGradScaler>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected GradScaler"))?;
            let loss = rt.extract_var(&args[1])?;
            let scaled = gs
                .inner
                .try_borrow()
                .map_err(|_| PyCallbackError::runtime_error("GradScaler is already borrowed"))?
                .scale_loss(&loss)
                .map_err(map_err)?;
            Ok(rt.wrap_var(scaled))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "step(self, optimizer, params)", move |args| {
            let gs = args[0]
                .downcast_ref::<PyGradScaler>(ty)
                .ok_or_else(|| PyCallbackError::type_error("expected GradScaler"))?;
            let opt = args[1]
                .downcast_ref::<PyOptim<B>>(rt.types.optim)
                .ok_or_else(|| PyCallbackError::type_error("expected Optimizer"))?;
            let params = extract_param_list(&rt, &args[2])?;
            let mut grads: Vec<Option<Tensor<B>>> = params.iter().map(|p| p.grad()).collect();
            let mut scaler = gs
                .inner
                .try_borrow_mut()
                .map_err(|_| PyCallbackError::runtime_error("GradScaler is already borrowed"))?;
            let all_finite = scaler.unscale_and_check(&mut grads).map_err(map_err)?;
            if !all_finite {
                scaler.update(true);
                return Ok(PyReturn::Bool(false));
            }
            for (p, g) in params.iter().zip(grads) {
                if let Some(unscaled) = g {
                    p.var().set_grad(Some(unscaled));
                }
            }
            opt.step()?;
            scaler.update(false);
            Ok(PyReturn::Bool(true))
        })?;
    }
    vm.bind_property(ty, "scale", move |args| {
        let gs = args[0]
            .downcast_ref::<PyGradScaler>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected GradScaler"))?;
        let s = gs
            .inner
            .try_borrow()
            .map_err(|_| PyCallbackError::runtime_error("GradScaler is already borrowed"))?
            .scale();
        Ok(PyReturn::Float(f64::from(s)))
    })?;
    vm.bind_property(ty, "skipped_steps", move |args| {
        let gs = args[0]
            .downcast_ref::<PyGradScaler>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected GradScaler"))?;
        let s = gs
            .inner
            .try_borrow()
            .map_err(|_| PyCallbackError::runtime_error("GradScaler is already borrowed"))?
            .skipped_steps();
        Ok(PyReturn::Int(s as i64))
    })?;
    Ok(())
}

fn bind_step_runner<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    let ty = rt.types.step_runner;
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(
            m,
            "StepRunner(amp='bf16', max_grad_norm=None, cuda_graph='auto', warmup_steps=1, \
             max_cached_buckets=8)",
            move |args| {
                let policy = parse_autocast_policy(args[0].as_str()?)?;
                let max_grad_norm = if args[1].is_none() {
                    None
                } else {
                    let v = args[1].as_float()? as f32;
                    if !(v.is_finite() && v > 0.0) {
                        return Err(PyCallbackError::value_error(
                            "max_grad_norm must be None or finite > 0",
                        ));
                    }
                    Some(v)
                };
                let graph_mode = parse_cuda_graph_mode(args[2].as_str()?)?;
                let warmup_steps = usize::try_from(args[3].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("warmup_steps must be >= 0"))?;
                let max_cached_buckets =
                    parse_positive_usize("max_cached_buckets", args[4].as_int()?)?;

                let runner = StepRunner::new(rt.device.clone(), policy, max_grad_norm)
                    .with_cuda_graph_mode(graph_mode)
                    .with_warmup_steps(warmup_steps)
                    .with_max_cached_buckets(max_cached_buckets);
                Ok(PyReturn::userdata(
                    ty,
                    PyStepRunner {
                        runner: RefCell::new(runner),
                        dev_scaler: RefCell::new(None),
                        policy,
                        max_grad_norm,
                    },
                ))
            },
        )?;
    }

    // --- run_step(params, forward_fn, optimizer) ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(
            ty,
            "run_step(self, params, forward_fn, optimizer)",
            move |args| {
                let sr = args[0]
                    .downcast_ref::<PyStepRunner<B>>(ty)
                    .ok_or_else(|| PyCallbackError::type_error("expected StepRunner"))?;
                let params = extract_param_list(&rt, &args[1])?;
                let forward_fn = &args[2];
                let opt = args[3]
                    .downcast_ref::<PyOptim<B>>(rt.types.optim)
                    .ok_or_else(|| PyCallbackError::type_error("expected Optimizer"))?;
                let vars: Vec<Variable<B>> = params.iter().map(|p| p.var()).collect();
                let var_refs: Vec<&Variable<B>> = vars.iter().collect();

                let mut runner = sr.runner.try_borrow_mut().map_err(|_| {
                    PyCallbackError::runtime_error("StepRunner is already running a step")
                })?;
                let telemetry = runner
                    .run_step(
                        &var_refs,
                        || {
                            forward_fn
                                .call_with(Vec::new(), |ret| rt.extract_var(ret))
                                .map_err(|e| AutogradError::InvalidGrad(e.message))
                        },
                        |grads| {
                            for (p, g) in params.iter().zip(grads.iter()) {
                                if let Some(grad_t) = g {
                                    p.var().set_grad(Some(grad_t.clone()));
                                }
                            }
                            opt.step().map_err(|e| GraphError::InvalidGraph(e.message))
                        },
                    )
                    .map_err(map_err)?;
                Ok(telemetry_to_py(telemetry))
            },
        )?;
    }

    // --- run_step_zero_sync(params, forward_fn, optimizer, ...) ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(
            ty,
            "run_step_zero_sync(self, params, forward_fn, optimizer, micro_batch=1, seq_tokens=1, \
             read_host_metrics=False)",
            move |args| {
                let sr = args[0]
                    .downcast_ref::<PyStepRunner<B>>(ty)
                    .ok_or_else(|| PyCallbackError::type_error("expected StepRunner"))?;
                let params = extract_param_list(&rt, &args[1])?;
                let forward_fn = &args[2];
                let opt = args[3]
                    .downcast_ref::<PyOptim<B>>(rt.types.optim)
                    .ok_or_else(|| PyCallbackError::type_error("expected Optimizer"))?;
                let micro_batch = parse_positive_usize("micro_batch", args[4].as_int()?)?;
                let seq_tokens = parse_positive_usize("seq_tokens", args[5].as_int()?)?;
                let read_host_metrics = args[6].as_bool()?;

                if matches!(sr.policy, AutocastPolicy::Fp16) && !opt.is_adamw() {
                    return Err(PyCallbackError::value_error(
                        "run_step_zero_sync with amp='fp16' requires AdamW (guarded overflow skip \
                         and unscale); use AdamW or StepRunner.run_step()",
                    ));
                }

                let vars: Vec<Variable<B>> = params.iter().map(|p| p.var()).collect();
                let var_refs: Vec<&Variable<B>> = vars.iter().collect();
                let bucket = StepBucketKey {
                    micro_batch,
                    seq_tokens,
                    precision: sr.policy,
                };

                let mut dev_scaler_slot = sr.dev_scaler.try_borrow_mut().map_err(|_| {
                    PyCallbackError::runtime_error("StepRunner scaler is already borrowed")
                })?;
                if dev_scaler_slot.is_none() {
                    let enabled = matches!(sr.policy, AutocastPolicy::Fp16);
                    let ds =
                        DeviceGradScaler::new(Arc::clone(rt.device.backend()), 65_536.0, enabled)
                            .map_err(map_err)?;
                    *dev_scaler_slot = Some(ds);
                }
                let dev_scaler = dev_scaler_slot
                    .as_mut()
                    .ok_or_else(|| PyCallbackError::runtime_error("missing DeviceGradScaler"))?;
                let scale_before = dev_scaler.scale();

                let mut runner = sr.runner.try_borrow_mut().map_err(|_| {
                    PyCallbackError::runtime_error("StepRunner is already running a step")
                })?;
                let telemetry = runner
                    .run_step_zero_sync(
                        bucket,
                        &var_refs,
                        dev_scaler,
                        read_host_metrics,
                        || {
                            forward_fn
                                .call_with(Vec::new(), |ret| rt.extract_var(ret))
                                .map_err(|e| AutogradError::InvalidGrad(e.message))
                        },
                        |_grads, ctrl_buf| {
                            if opt.is_adamw() {
                                // Consume `dev_scaler`'s already-computed device `ctrl_buf`
                                // directly: zero extra HBM sweep, zero `commit_and_wait()`,
                                // 100% CUDA Graph stream-capture compatible.
                                opt.step_with_guard_buffer(ctrl_buf)
                                    .map_err(|e| GraphError::InvalidGraph(e.message))
                            } else {
                                if sr.max_grad_norm.is_some() {
                                    // Apply device-side guarded clip using `ctrl_buf` without
                                    // extra HBM norm pass.
                                    let ops = rt
                                        .device
                                        .backend()
                                        .load_optim_fused_ops()
                                        .map_err(GraphError::from)?;
                                    let mut batch = rt.device.backend().begin_batch()?;
                                    let ctrl_view = ctrl_buf.slice(0, 8)?;
                                    for p in &params {
                                        if let Some(g) = p.grad() {
                                            let g_f32 = if g.dtype() == tensa_core::DType::F32
                                                && g.is_contiguous()
                                            {
                                                g
                                            } else {
                                                g.to_dtype(tensa_core::DType::F32)?.contiguous()?
                                            };
                                            ops.scale_grad_guarded_f32(
                                                &mut batch,
                                                g_f32.storage().view()?,
                                                ctrl_view,
                                                g_f32.numel(),
                                            )?;
                                            p.var().set_grad(Some(g_f32));
                                        }
                                    }
                                    let pending = batch.commit_async();
                                    if !rt.device.backend().supports_whole_step_graph() {
                                        pending.wait()?;
                                    }
                                }
                                opt.step().map_err(|e| GraphError::InvalidGraph(e.message))
                            }
                        },
                    )
                    .map_err(map_err)?;
                bump_autocast_epoch();
                if (dev_scaler.scale() - scale_before).abs() > f32::EPSILON {
                    // Dynamic FP16 loss scale changed: invalidate captured graphs so the new
                    // scale is baked cleanly on the next capture.
                    runner.clear_captured_graphs();
                }
                Ok(telemetry_to_py(telemetry))
            },
        )?;
    }

    vm.bind_method(ty, "graph_stats(self)", move |args| {
        let sr = args[0]
            .downcast_ref::<PyStepRunner<B>>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected StepRunner"))?;
        let st = sr
            .runner
            .try_borrow()
            .map_err(|_| PyCallbackError::runtime_error("StepRunner is already borrowed"))?
            .graph_stats();
        Ok(PyReturn::Dict(vec![
            (
                "total_steps".to_owned(),
                PyReturn::Int(st.total_steps as i64),
            ),
            (
                "warmup_steps".to_owned(),
                PyReturn::Int(st.warmup_steps as i64),
            ),
            ("captures".to_owned(), PyReturn::Int(st.captures as i64)),
            ("replays".to_owned(), PyReturn::Int(st.replays as i64)),
            (
                "eager_steps".to_owned(),
                PyReturn::Int(st.eager_steps as i64),
            ),
            (
                "capture_failures".to_owned(),
                PyReturn::Int(st.capture_failures as i64),
            ),
            ("evictions".to_owned(), PyReturn::Int(st.evictions as i64)),
            (
                "cached_buckets".to_owned(),
                PyReturn::Int(st.cached_buckets as i64),
            ),
            ("hit_rate".to_owned(), PyReturn::Float(st.hit_rate())),
            ("replay_rate".to_owned(), PyReturn::Float(st.replay_rate())),
        ]))
    })?;
    vm.bind_method(ty, "clear_graphs(self)", move |args| {
        let sr = args[0]
            .downcast_ref::<PyStepRunner<B>>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected StepRunner"))?;
        sr.runner
            .try_borrow_mut()
            .map_err(|_| PyCallbackError::runtime_error("StepRunner is already borrowed"))?
            .clear_captured_graphs();
        Ok(PyReturn::None)
    })?;
    Ok(())
}

/// Pure-Rust RAII cleanup guard pushing dropped checkpoint IDs into a lock-protected queue
/// drained at normal Python boundary calls — NEVER re-entering PocketPy from `Drop` / GC sweep.
struct CkptDropGuard {
    cid: i64,
    dead_ids: Arc<Mutex<Vec<i64>>>,
}

impl Drop for CkptDropGuard {
    fn drop(&mut self) {
        if let Ok(mut q) = self.dead_ids.lock() {
            q.push(self.cid);
        }
    }
}

fn bind_checkpoint<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    let tensor_ty = rt.types.tensor;
    let param_ty = rt.types.param;
    let dead_ids: Arc<Mutex<Vec<i64>>> = Arc::new(Mutex::new(Vec::new()));

    {
        let dead_ids = Arc::clone(&dead_ids);
        vm.bind_func(m, "_take_dead_ckpt_ids()", move |_| {
            let drained = if let Ok(mut q) = dead_ids.lock() {
                std::mem::take(&mut *q)
            } else {
                Vec::new()
            };
            Ok(PyReturn::List(
                drained.into_iter().map(PyReturn::Int).collect(),
            ))
        })?;
    }

    {
        let rt = Rc::clone(&rt);
        let dead_ids = Arc::clone(&dead_ids);
        vm.bind_func(
            m,
            "_run_checkpoint(cid, inputs, extra_params)",
            move |args| {
                let cid = args[0].as_int()?;
                let seq = args[1].as_seq()?;
                let extra_seq = args[2].as_seq()?;
                if seq.is_empty() {
                    return Err(PyCallbackError::value_error(
                        "tensa.checkpoint requires at least one tensor input",
                    ));
                }
                let mut vars: Vec<Variable<B>> = seq
                    .iter()
                    .map(|a| rt.extract_var(a))
                    .collect::<Result<_, _>>()?;
                for ep in &extra_seq {
                    if let Ok(v) = rt.extract_var(ep) {
                        vars.push(v);
                    }
                }
                let var_refs: Vec<&Variable<B>> = vars.iter().collect();
                let owner_thread = std::thread::current().id();
                let drop_guard = CkptDropGuard {
                    cid,
                    dead_ids: Arc::clone(&dead_ids),
                };

                let out = graph_checkpoint(&var_refs, move |leaf_vars| {
                    let _keep_alive = &drop_guard;
                    if std::thread::current().id() != owner_thread {
                        return Err(AutogradError::InvalidGrad(
                            "tensa.checkpoint backward must execute on the owning script thread"
                                .to_owned(),
                        ));
                    }
                    let py_inputs: Vec<PyReturn> = leaf_vars
                        .iter()
                        .cloned()
                        .map(|v| PyReturn::userdata(tensor_ty, TrackedTensor::untracked(v)))
                        .collect();
                    call_active_module_fn(
                        "tensa",
                        "_invoke_ckpt",
                        vec![PyReturn::Int(cid), PyReturn::Tuple(py_inputs)],
                        |ret: &PyArg<'_>| {
                            if let Some(t) = ret.downcast_ref::<TrackedTensor<B>>(tensor_ty) {
                                return t.var();
                            }
                            if let Some(p) =
                                ret.downcast_ref::<crate::runtime::PyParam<B>>(param_ty)
                            {
                                return Ok(p.param.var());
                            }
                            Err(PyCallbackError::type_error(
                                "tensa.checkpoint function must return a Tensor",
                            ))
                        },
                    )
                    .map_err(|e| AutogradError::InvalidGrad(e.message))
                })
                .map_err(map_err)?;

                Ok(rt.wrap_var(out))
            },
        )?;
    }

    vm.exec_in_module(m, CHECKPOINT_HELPER_PY, "<tensa.checkpoint>")?;
    Ok(())
}
