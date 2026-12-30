//! `Tensor`, `Parameter`, autograd, views, activations, reductions, and loss bindings
//! (`clade:DES-575`).
#![forbid(unsafe_code)]

use std::{cell::Cell, rc::Rc};

use tensa_autograd::{
    Variable, is_grad_enabled, layer_norm, rms_norm, sdpa_general, set_grad_enabled,
};
use tensa_core::{DType, amp::bump_autocast_epoch};
use tensa_graph::JitBackend;
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_optim::{bce_with_logits, kl_div_loss};
use tensa_pocketpy_sys::{PyArg, PyCallbackError, PyModuleHandle, PyReturn, PyTypeHandle, PyVm};
use tensa_tensor::Tensor;

use crate::runtime::{
    PyNoGradCtx, PyParam, PyScopeCtx, ScriptRuntime, TrackedTensor, apply_getitem, dtype_name,
    flat_to_py_list, map_err, parse_dtype_str, parse_nested_f32, parse_reshape, parse_shape,
};

/// Registers core `tensa` module functions, `Tensor`/`Parameter` methods, and context managers.
pub(crate) fn bind_tensor_api<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    module: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    bind_module_functions(vm, Rc::clone(&rt), module)?;
    bind_tensor_like_methods(vm, Rc::clone(&rt), rt.types.tensor, true)?;
    bind_tensor_like_methods(vm, Rc::clone(&rt), rt.types.param, false)?;
    bind_context_managers(vm, rt)?;
    Ok(())
}

fn bind_module_functions<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    // --- Runtime & telemetry ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "device()", move |_| {
            Ok(PyReturn::Str(rt.device_name.to_owned()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "manual_seed(seed)", move |args| {
            let seed = args[0].as_int()?;
            rt.device.manual_seed(seed as u64);
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "time_ms()", move |_| {
            Ok(PyReturn::Float(
                rt.started_at.elapsed().as_secs_f64() * 1000.0,
            ))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "sync()", move |_| {
            rt.device.sync_and_reclaim().map_err(map_err)?;
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "allocator_stats()", move |_| {
            let s = rt.device.allocator_stats();
            let jit = rt.jit.stats();
            Ok(PyReturn::Dict(vec![
                ("live_bytes".to_owned(), PyReturn::Int(s.live_bytes as i64)),
                (
                    "peak_live_bytes".to_owned(),
                    PyReturn::Int(s.peak_live_bytes as i64),
                ),
                (
                    "cached_bytes".to_owned(),
                    PyReturn::Int(s.cached_bytes as i64),
                ),
                (
                    "deferred_bytes".to_owned(),
                    PyReturn::Int(s.deferred_bytes as i64),
                ),
                ("cache_hits".to_owned(), PyReturn::Int(s.cache_hits as i64)),
                (
                    "cache_misses".to_owned(),
                    PyReturn::Int(s.cache_misses as i64),
                ),
                (
                    "deferred_reclaims".to_owned(),
                    PyReturn::Int(s.deferred_reclaims as i64),
                ),
                (
                    "script_heap_bytes".to_owned(),
                    PyReturn::Int(PyVm::heap_used_bytes() as i64),
                ),
                ("jit_hits".to_owned(), PyReturn::Int(jit.cache_hits as i64)),
                (
                    "jit_misses".to_owned(),
                    PyReturn::Int(jit.cache_misses as i64),
                ),
            ]))
        })?;
    }

    // --- Context managers ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "scope()", move |_| {
            Ok(PyReturn::userdata(
                rt.types.scope,
                PyScopeCtx {
                    frame_id: Cell::new(None),
                    tracker: Rc::clone(&rt.scopes),
                    device: rt.device.clone(),
                },
            ))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "no_grad()", move |_| {
            Ok(PyReturn::userdata(
                rt.types.no_grad,
                PyNoGradCtx {
                    prev_enabled: Cell::new(true),
                    active: Cell::new(false),
                },
            ))
        })?;
    }

    // --- Tensor & Parameter constructors ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "tensor(data, requires_grad=False)", move |args| {
            let (flat, shape) = parse_nested_f32(&args[0])?;
            let req = args[1].as_bool()?;
            rt.check_vram_budget(flat.len().saturating_mul(4))?;
            let t = Tensor::from_slice_f32(&rt.device, &flat, shape).map_err(map_err)?;
            Ok(rt.wrap_var(Variable::new(t, req)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "zeros(shape, requires_grad=False)", move |args| {
            let shape = parse_shape(&args[0])?;
            let req = args[1].as_bool()?;
            rt.check_shape_vram(&shape, 4)?;
            let t = Tensor::zeros(&rt.device, shape, DType::F32).map_err(map_err)?;
            Ok(rt.wrap_var(Variable::new(t, req)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "ones(shape, requires_grad=False)", move |args| {
            let shape = parse_shape(&args[0])?;
            let req = args[1].as_bool()?;
            rt.check_shape_vram(&shape, 4)?;
            let t = Tensor::ones(&rt.device, shape, DType::F32).map_err(map_err)?;
            Ok(rt.wrap_var(Variable::new(t, req)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "full(shape, value, requires_grad=False)", move |args| {
            let shape = parse_shape(&args[0])?;
            let val = args[1].as_float()? as f32;
            let req = args[2].as_bool()?;
            rt.check_shape_vram(&shape, 4)?;
            let t = Tensor::full(&rt.device, shape, val).map_err(map_err)?;
            Ok(rt.wrap_var(Variable::new(t, req)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "randn(shape, requires_grad=False)", move |args| {
            let shape = parse_shape(&args[0])?;
            let req = args[1].as_bool()?;
            rt.check_shape_vram(&shape, 4)?;
            let t = Tensor::randn(&rt.device, shape).map_err(map_err)?;
            Ok(rt.wrap_var(Variable::new(t, req)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "rand(shape, requires_grad=False)", move |args| {
            let shape = parse_shape(&args[0])?;
            let req = args[1].as_bool()?;
            rt.check_shape_vram(&shape, 4)?;
            let t = Tensor::rand(&rt.device, shape).map_err(map_err)?;
            Ok(rt.wrap_var(Variable::new(t, req)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "arange(start, end, step=1.0)", move |args| {
            let start = args[0].as_float()? as f32;
            let end = args[1].as_float()? as f32;
            let step = args[2].as_float()? as f32;
            if step.is_finite() && step != 0.0 && ((end - start) / step) > 0.0 {
                let n = (((end - start) / step).ceil() as usize).saturating_mul(4);
                rt.check_vram_budget(n)?;
            }
            let t = Tensor::arange(&rt.device, start, end, step).map_err(map_err)?;
            Ok(rt.wrap_var(Variable::constant(t)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "linspace(start, end, steps)", move |args| {
            let start = args[0].as_float()? as f32;
            let end = args[1].as_float()? as f32;
            let steps = usize::try_from(args[2].as_int()?)
                .map_err(|_| PyCallbackError::value_error("steps must be >= 0"))?;
            rt.check_vram_budget(steps.saturating_mul(4))?;
            let t = Tensor::linspace(&rt.device, start, end, steps).map_err(map_err)?;
            Ok(rt.wrap_var(Variable::constant(t)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "eye(n)", move |args| {
            let n = usize::try_from(args[0].as_int()?)
                .map_err(|_| PyCallbackError::value_error("n must be >= 0"))?;
            rt.check_shape_vram(&[n, n], 4)?;
            let t = Tensor::eye(&rt.device, n).map_err(map_err)?;
            Ok(rt.wrap_var(Variable::constant(t)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "param(data, requires_grad=True)", move |args| {
            let req = args[1].as_bool()?;
            let tensor = if rt.is_tensor_like(&args[0]) {
                rt.extract_var(&args[0])?.data().clone()
            } else {
                let (flat, shape) = parse_nested_f32(&args[0])?;
                rt.check_vram_budget(flat.len().saturating_mul(4))?;
                Tensor::from_slice_f32(&rt.device, &flat, shape).map_err(map_err)?
            };
            Ok(rt.wrap_param(Parameter::with_requires_grad(tensor, req)))
        })?;
    }

    // --- Tensor combinators ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "cat(tensors, dim=0)", move |args| {
            let seq = args[0].as_seq()?;
            let dim = i32::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?;
            let vars: Vec<Variable<B>> = seq
                .iter()
                .map(|a| rt.extract_var(a))
                .collect::<Result<_, _>>()?;
            let refs: Vec<&Variable<B>> = vars.iter().collect();
            Ok(rt.wrap_var(Variable::cat(&refs, dim).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "stack(tensors, dim=0)", move |args| {
            let seq = args[0].as_seq()?;
            let dim = i32::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?;
            let vars: Vec<Variable<B>> = seq
                .iter()
                .map(|a| rt.extract_var(a))
                .collect::<Result<_, _>>()?;
            let refs: Vec<&Variable<B>> = vars.iter().collect();
            Ok(rt.wrap_var(Variable::stack(&refs, dim).map_err(map_err)?))
        })?;
    }

    // --- Functional norms, attention, and losses ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "rms_norm(x, weight=None, eps=1e-5)", move |args| {
            let x = rt.extract_var(&args[0])?;
            let w = if args[1].is_none() {
                None
            } else {
                Some(rt.extract_var(&args[1])?)
            };
            let eps = args[2].as_float()? as f32;
            Ok(rt.wrap_var(rms_norm(&x, w.as_ref(), eps).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(
            m,
            "layer_norm(x, weight=None, bias=None, eps=1e-5)",
            move |args| {
                let x = rt.extract_var(&args[0])?;
                let w = if args[1].is_none() {
                    None
                } else {
                    Some(rt.extract_var(&args[1])?)
                };
                let b = if args[2].is_none() {
                    None
                } else {
                    Some(rt.extract_var(&args[2])?)
                };
                let eps = args[3].as_float()? as f32;
                Ok(rt.wrap_var(layer_norm(&x, w.as_ref(), b.as_ref(), eps).map_err(map_err)?))
            },
        )?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(
            m,
            "sdpa(q, k, v, attn_bias=None, is_causal=False, scale=None)",
            move |args| {
                let q = rt.extract_var(&args[0])?;
                let k = rt.extract_var(&args[1])?;
                let v = rt.extract_var(&args[2])?;
                let bias = if args[3].is_none() {
                    None
                } else {
                    Some(rt.extract_var(&args[3])?)
                };
                let is_causal = args[4].as_bool()?;
                let scale = if args[5].is_none() {
                    None
                } else {
                    Some(args[5].as_float()? as f32)
                };
                Ok(rt.wrap_var(
                    sdpa_general(&q, &k, &v, bias.as_ref(), is_causal, scale).map_err(map_err)?,
                ))
            },
        )?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "cross_entropy(logits, targets)", move |args| {
            let logits = rt.extract_var(&args[0])?;
            let seq = args[1].as_seq()?;
            let mut ids = Vec::with_capacity(seq.len());
            for item in &seq {
                let idx = i32::try_from(item.as_int()?)
                    .map_err(|_| PyCallbackError::value_error("target index out of i32 range"))?;
                ids.push(idx);
            }
            let target_t =
                Tensor::from_slice_i32(&rt.device, &ids, [ids.len()]).map_err(map_err)?;
            Ok(rt.wrap_var(logits.cross_entropy_logits(&target_t).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "bce_with_logits(logits, targets)", move |args| {
            let logits = rt.extract_var(&args[0])?;
            let targets = rt.extract_var(&args[1])?;
            Ok(rt.wrap_var(bce_with_logits(&logits, &targets).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(
            m,
            "kl_div_loss(student_log_probs, teacher_probs, eps=1e-7)",
            move |args| {
                let log_p = rt.extract_var(&args[0])?;
                let q = rt.extract_var(&args[1])?;
                let eps = args[2].as_float()? as f32;
                Ok(rt.wrap_var(kl_div_loss(&log_p, &q, eps).map_err(map_err)?))
            },
        )?;
    }

    // --- Lightweight scalar/list helpers (replaces simple numpy stats in RL/logging) ---
    vm.bind_func(m, "mean(values)", |args| {
        let items = args[0].as_seq()?;
        if items.is_empty() {
            return Err(PyCallbackError::value_error(
                "mean() requires non-empty sequence",
            ));
        }
        let mut sum = 0.0;
        for it in &items {
            sum += it.as_float()?;
        }
        Ok(PyReturn::Float(sum / items.len() as f64))
    })?;
    vm.bind_func(m, "std(values)", |args| {
        let items = args[0].as_seq()?;
        if items.is_empty() {
            return Err(PyCallbackError::value_error(
                "std() requires non-empty sequence",
            ));
        }
        let vals: Vec<f64> = items
            .iter()
            .map(PyArg::as_float)
            .collect::<Result<_, _>>()?;
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
        Ok(PyReturn::Float(var.sqrt()))
    })?;
    vm.bind_func(m, "clip(val, lo, hi)", |args| {
        let v = args[0].as_float()?;
        let lo = args[1].as_float()?;
        let hi = args[2].as_float()?;
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(PyCallbackError::value_error(format!(
                "clip() requires finite bounds with lo <= hi, got lo={lo}, hi={hi}"
            )));
        }
        Ok(PyReturn::Float(v.clamp(lo, hi)))
    })?;

    Ok(())
}

/// Binds arithmetic, matmul, slicing, activations, reductions, losses, autograd, and inspection
/// methods onto both `Tensor` and `Parameter` so both behave identically in Python expressions.
fn bind_tensor_like_methods<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    ty: PyTypeHandle,
    is_tensor: bool,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    // --- Arithmetic magic methods ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__add__(self, other)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let out = if rt.is_tensor_like(&args[1]) {
                let b = rt.extract_var(&args[1])?;
                a.add(&b)
            } else if let Ok(s) = args[1].as_float() {
                a.add_scalar(s as f32)
            } else {
                return Ok(PyReturn::NotImplemented);
            }
            .map_err(map_err)?;
            Ok(rt.wrap_var(out))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__radd__(self, other)", move |args| {
            let a = rt.extract_var(&args[0])?;
            if let Ok(s) = args[1].as_float() {
                Ok(rt.wrap_var(a.add_scalar(s as f32).map_err(map_err)?))
            } else {
                Ok(PyReturn::NotImplemented)
            }
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__sub__(self, other)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let out = if rt.is_tensor_like(&args[1]) {
                let b = rt.extract_var(&args[1])?;
                a.sub(&b)
            } else if let Ok(s) = args[1].as_float() {
                a.sub_scalar(s as f32)
            } else {
                return Ok(PyReturn::NotImplemented);
            }
            .map_err(map_err)?;
            Ok(rt.wrap_var(out))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__rsub__(self, other)", move |args| {
            let a = rt.extract_var(&args[0])?;
            if let Ok(s) = args[1].as_float() {
                Ok(rt.wrap_var(a.affine(-1.0, s as f32).map_err(map_err)?))
            } else {
                Ok(PyReturn::NotImplemented)
            }
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__mul__(self, other)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let out = if rt.is_tensor_like(&args[1]) {
                let b = rt.extract_var(&args[1])?;
                a.mul(&b)
            } else if let Ok(s) = args[1].as_float() {
                a.mul_scalar(s as f32)
            } else {
                return Ok(PyReturn::NotImplemented);
            }
            .map_err(map_err)?;
            Ok(rt.wrap_var(out))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__rmul__(self, other)", move |args| {
            let a = rt.extract_var(&args[0])?;
            if let Ok(s) = args[1].as_float() {
                Ok(rt.wrap_var(a.mul_scalar(s as f32).map_err(map_err)?))
            } else {
                Ok(PyReturn::NotImplemented)
            }
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__truediv__(self, other)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let out = if rt.is_tensor_like(&args[1]) {
                let b = rt.extract_var(&args[1])?;
                a.div(&b)
            } else if let Ok(s) = args[1].as_float() {
                a.div_scalar(s as f32)
            } else {
                return Ok(PyReturn::NotImplemented);
            }
            .map_err(map_err)?;
            Ok(rt.wrap_var(out))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__rtruediv__(self, other)", move |args| {
            let a = rt.extract_var(&args[0])?;
            if let Ok(s) = args[1].as_float() {
                let out = a
                    .recip()
                    .map_err(map_err)?
                    .mul_scalar(s as f32)
                    .map_err(map_err)?;
                Ok(rt.wrap_var(out))
            } else {
                Ok(PyReturn::NotImplemented)
            }
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__neg__(self)", move |args| {
            let a = rt.extract_var(&args[0])?;
            Ok(rt.wrap_var(a.neg().map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__pow__(self, exponent)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let out = if rt.is_tensor_like(&args[1]) {
                let b = rt.extract_var(&args[1])?;
                a.pow(&b)
            } else if let Ok(p) = args[1].as_float() {
                a.pow_scalar(p as f32)
            } else {
                return Ok(PyReturn::NotImplemented);
            }
            .map_err(map_err)?;
            Ok(rt.wrap_var(out))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__matmul__(self, other)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let b = rt.extract_var(&args[1])?;
            Ok(rt.wrap_var(a.matmul(&b).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__getitem__(self, key)", move |args| {
            let a = rt.extract_var(&args[0])?;
            Ok(rt.wrap_var(apply_getitem(&a, &args[1])?))
        })?;
    }

    // --- Unary activations & math ---
    macro_rules! bind_unary {
        ($py_name:literal, $method:ident) => {{
            let rt = Rc::clone(&rt);
            vm.bind_method(ty, concat!($py_name, "(self)"), move |args| {
                let a = rt.extract_var(&args[0])?;
                Ok(rt.wrap_var(a.$method().map_err(map_err)?))
            })?;
        }};
    }
    bind_unary!("relu", relu);
    bind_unary!("silu", silu);
    bind_unary!("gelu", gelu);
    bind_unary!("tanh", tanh);
    bind_unary!("sigmoid", sigmoid);
    bind_unary!("exp", exp);
    bind_unary!("log", log);
    bind_unary!("sqrt", sqrt);
    bind_unary!("sin", sin);
    bind_unary!("cos", cos);
    bind_unary!("abs", abs);
    bind_unary!("square", square);

    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "clamp(self, min_val, max_val)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let lo = args[1].as_float()? as f32;
            let hi = args[2].as_float()? as f32;
            Ok(rt.wrap_var(a.clamp(lo, hi).map_err(map_err)?))
        })?;
    }

    // --- Reductions, softmax, losses ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "sum(self, dim=None, keepdim=False)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let out = if args[1].is_none() {
                a.sum_all()
            } else {
                let d = i32::try_from(args[1].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?;
                let kd = args[2].as_bool()?;
                a.sum_dim(d, kd)
            }
            .map_err(map_err)?;
            Ok(rt.wrap_var(out))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "mean(self, dim=None, keepdim=False)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let out = if args[1].is_none() {
                a.mean_all()
            } else {
                let d = i32::try_from(args[1].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?;
                let kd = args[2].as_bool()?;
                a.mean_dim(d, kd)
            }
            .map_err(map_err)?;
            Ok(rt.wrap_var(out))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "softmax(self, dim=-1)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let d = i32::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?;
            Ok(rt.wrap_var(a.softmax(d).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "log_softmax(self, dim=-1)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let d = i32::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?;
            Ok(rt.wrap_var(a.log_softmax(d).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "mse_loss(self, target)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let b = rt.extract_var(&args[1])?;
            Ok(rt.wrap_var(a.mse_loss(&b).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "l1_loss(self, target)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let b = rt.extract_var(&args[1])?;
            Ok(rt.wrap_var(a.l1_loss(&b).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "huber_loss(self, target, delta=1.0)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let b = rt.extract_var(&args[1])?;
            let delta = args[2].as_float()? as f32;
            Ok(rt.wrap_var(a.huber_loss(&b, delta).map_err(map_err)?))
        })?;
    }

    // --- Shape & view ops ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "reshape(self, shape)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let dims = parse_reshape(&args[1], a.numel())?;
            Ok(rt.wrap_var(a.reshape(dims).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "transpose(self, dim0, dim1)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let d0 = i32::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim0 out of i32 range"))?;
            let d1 = i32::try_from(args[2].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim1 out of i32 range"))?;
            Ok(rt.wrap_var(a.transpose(d0, d1).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "permute(self, order)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let order = parse_shape(&args[1])?;
            Ok(rt.wrap_var(a.permute(&order).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(ty, "T", move |args| {
            let a = rt.extract_var(&args[0])?;
            Ok(rt.wrap_var(a.t().map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "unsqueeze(self, dim)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let d = i32::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?;
            Ok(rt.wrap_var(a.unsqueeze(d).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "squeeze(self, dim=None)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let d = if args[1].is_none() {
                None
            } else {
                Some(
                    i32::try_from(args[1].as_int()?)
                        .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?,
                )
            };
            Ok(rt.wrap_var(a.squeeze(d).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "split(self, chunk_size, dim=0)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let cs = usize::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("chunk_size must be >= 1"))?;
            let dim = i32::try_from(args[2].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?;
            let parts = a.split(cs, dim).map_err(map_err)?;
            Ok(PyReturn::List(
                parts.into_iter().map(|p| rt.wrap_var(p)).collect(),
            ))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "chunk(self, chunks, dim=0)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let chunks = usize::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("chunks must be >= 1"))?;
            let dim = i32::try_from(args[2].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim out of i32 range"))?;
            let parts = a.chunk(chunks, dim).map_err(map_err)?;
            Ok(PyReturn::List(
                parts.into_iter().map(|p| rt.wrap_var(p)).collect(),
            ))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "tril(self, diagonal=0)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let diag = i32::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("diagonal out of i32 range"))?;
            Ok(rt.wrap_var(a.tril(diag).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "triu(self, diagonal=0)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let diag = i32::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("diagonal out of i32 range"))?;
            Ok(rt.wrap_var(a.triu(diag).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "pad(self, pads, value=0.0)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let seq = args[1].as_seq()?;
            let mut pairs = Vec::with_capacity(seq.len());
            for item in &seq {
                let pair = item.as_seq()?;
                if pair.len() != 2 {
                    return Err(PyCallbackError::value_error(
                        "pad() expects a list of (before, after) pairs per axis",
                    ));
                }
                let before = usize::try_from(pair[0].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("pad widths must be >= 0"))?;
                let after = usize::try_from(pair[1].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("pad widths must be >= 0"))?;
                pairs.push((before, after));
            }
            let val = args[2].as_float()? as f32;
            Ok(rt.wrap_var(a.pad(&pairs, val).map_err(map_err)?))
        })?;
    }

    // --- Autograd, scope retention & host extraction ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "backward(self)", move |args| {
            let a = rt.extract_var(&args[0])?;
            a.backward().map_err(map_err)?;
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "detach(self)", move |args| {
            let a = rt.extract_var(&args[0])?;
            Ok(rt.wrap_var(a.detach()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "zero_grad(self)", move |args| {
            if let Some(p) = args[0].downcast_ref::<PyParam<B>>(rt.types.param) {
                p.param.zero_grad();
            } else {
                let a = rt.extract_var(&args[0])?;
                a.zero_grad();
            }
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(ty, "grad", move |args| {
            let grad_opt = if let Some(p) = args[0].downcast_ref::<PyParam<B>>(rt.types.param) {
                p.param.grad()
            } else {
                rt.extract_var(&args[0])?.grad()
            };
            match grad_opt {
                Some(g) => Ok(rt.wrap_var(Variable::constant(g))),
                None => Ok(PyReturn::None),
            }
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "keep(self)", move |args| {
            if is_tensor && let Some(t) = args[0].downcast_ref::<TrackedTensor<B>>(rt.types.tensor)
            {
                t.keep();
                let var = t.var()?;
                return Ok(PyReturn::userdata(
                    rt.types.tensor,
                    TrackedTensor::untracked(var),
                ));
            }
            if let Some(p) = args[0].downcast_ref::<PyParam<B>>(rt.types.param) {
                return Ok(rt.wrap_param(p.param.clone()));
            }
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "item(self)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let v = a.data().item_f32().map_err(map_err)?;
            Ok(PyReturn::Float(f64::from(v)))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "tolist(self)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let vals = a.data().to_vec_f32().map_err(map_err)?;
            Ok(flat_to_py_list(&vals, a.dims()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(ty, "shape", move |args| {
            let a = rt.extract_var(&args[0])?;
            Ok(PyReturn::Tuple(
                a.dims().iter().map(|&d| PyReturn::Int(d as i64)).collect(),
            ))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(ty, "numel", move |args| {
            let a = rt.extract_var(&args[0])?;
            Ok(PyReturn::Int(a.numel() as i64))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(ty, "requires_grad", move |args| {
            let a = rt.extract_var(&args[0])?;
            Ok(PyReturn::Bool(a.requires_grad()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(ty, "dtype", move |args| {
            let a = rt.extract_var(&args[0])?;
            Ok(PyReturn::Str(dtype_name(a.dtype()).to_owned()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(ty, "_var_id", move |args| {
            let a = rt.extract_var(&args[0])?;
            Ok(PyReturn::Int(a.id().as_u64() as i64))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "to(self, dtype)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let dt = parse_dtype_str(args[1].as_str()?)?;
            let out = a.to_dtype(dt).map_err(map_err)?;
            Ok(rt.wrap_var(out))
        })?;
    }
    if !is_tensor {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "copy_from_(self, src)", move |args| {
            let p = args[0]
                .downcast_ref::<PyParam<B>>(rt.types.param)
                .ok_or_else(|| PyCallbackError::type_error("expected Parameter"))?;
            let src = rt.extract_var(&args[1])?;
            let dst_var = p.param.var();
            if dst_var.dims() != src.dims() {
                return Err(PyCallbackError::value_error(format!(
                    "shape mismatch in copy_from_: parameter {:?} vs source {:?}",
                    dst_var.dims(),
                    src.dims()
                )));
            }
            let new_data = if src.dtype() == dst_var.dtype() {
                src.data().clone()
            } else {
                src.data().to_dtype(dst_var.dtype()).map_err(map_err)?
            };
            p.param.set_data(new_data);
            bump_autocast_epoch();
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "__repr__(self)", move |args| {
            let a = rt.extract_var(&args[0])?;
            let kind = if is_tensor { "Tensor" } else { "Parameter" };
            Ok(PyReturn::Str(format!(
                "{kind}(shape={:?}, dtype={:?}, device={}, requires_grad={})",
                a.dims(),
                a.dtype(),
                rt.device_name,
                a.requires_grad()
            )))
        })?;
    }
    Ok(())
}

fn bind_context_managers<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.scope, "__enter__(self)", move |args| {
            let ctx = args[0]
                .downcast_ref::<PyScopeCtx<B>>(rt.types.scope)
                .ok_or_else(|| PyCallbackError::type_error("expected scope context"))?;
            let id = rt.scopes.push();
            ctx.frame_id.set(Some(id));
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(
            rt.types.scope,
            "__exit__(self, exc_type=None, exc_val=None, exc_tb=None)",
            move |args| {
                let ctx = args[0]
                    .downcast_ref::<PyScopeCtx<B>>(rt.types.scope)
                    .ok_or_else(|| PyCallbackError::type_error("expected scope context"))?;
                if let Some(id) = ctx.frame_id.take() {
                    rt.scopes.release_frame(id, &rt.device);
                }
                Ok(PyReturn::Bool(false))
            },
        )?;
    }

    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.no_grad, "__enter__(self)", move |args| {
            let ctx = args[0]
                .downcast_ref::<PyNoGradCtx>(rt.types.no_grad)
                .ok_or_else(|| PyCallbackError::type_error("expected no_grad context"))?;
            ctx.prev_enabled.set(is_grad_enabled());
            ctx.active.set(true);
            set_grad_enabled(false);
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(
            rt.types.no_grad,
            "__exit__(self, exc_type=None, exc_val=None, exc_tb=None)",
            move |args| {
                let ctx = args[0]
                    .downcast_ref::<PyNoGradCtx>(rt.types.no_grad)
                    .ok_or_else(|| PyCallbackError::type_error("expected no_grad context"))?;
                if ctx.active.replace(false) {
                    set_grad_enabled(ctx.prev_enabled.get());
                }
                Ok(PyReturn::Bool(false))
            },
        )?;
    }
    Ok(())
}
