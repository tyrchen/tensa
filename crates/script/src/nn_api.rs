//! Neural network layers (`Linear`, `Embedding`, `RmsNorm`, `LayerNorm`), optimizers
//! (`AdamW`, `SGD`, `Lion`, `Muon`), gradient clipping, and LR schedulers (`clade:DES-575`).
#![forbid(unsafe_code)]

use std::{cell::RefCell, rc::Rc};

use tensa_graph::JitBackend;
use tensa_nn::{Embedding, LayerNorm, Linear, Parameter, RmsNorm};
use tensa_ops::TrainBackend;
use tensa_optim::{
    AdamW, CosineAnnealingLr, Lion, LrScheduler, Muon, Optimizer, ParamGroup, Sgd, WsdLr,
    clip_grad_norm,
};
use tensa_pocketpy_sys::{PyArg, PyCallbackError, PyModuleHandle, PyReturn, PyVm};
use tensa_tensor::{PrimBackend, Tensor};

use crate::runtime::{PyParam, ScriptRuntime, map_err, parse_nested_i32};

enum PyOptimKind<B: PrimBackend> {
    AdamW(AdamW<B>),
    Sgd(Sgd<B>),
    Lion(Lion<B>),
    Muon(Muon<B>),
}

struct PyOptim<B: PrimBackend> {
    inner: RefCell<PyOptimKind<B>>,
}

impl<B: PrimBackend> PyOptim<B> {
    fn step(&self) -> Result<(), PyCallbackError> {
        let mut g = self
            .inner
            .try_borrow_mut()
            .map_err(|_| PyCallbackError::runtime_error("optimizer is already borrowed"))?;
        match &mut *g {
            PyOptimKind::AdamW(o) => o.step(),
            PyOptimKind::Sgd(o) => o.step(),
            PyOptimKind::Lion(o) => o.step(),
            PyOptimKind::Muon(o) => o.step(),
        }
        .map_err(map_err)
    }

    fn zero_grad(&self) -> Result<(), PyCallbackError> {
        let g = self
            .inner
            .try_borrow()
            .map_err(|_| PyCallbackError::runtime_error("optimizer is already borrowed"))?;
        match &*g {
            PyOptimKind::AdamW(o) => o.zero_grad(),
            PyOptimKind::Sgd(o) => o.zero_grad(),
            PyOptimKind::Lion(o) => o.zero_grad(),
            PyOptimKind::Muon(o) => o.zero_grad(),
        }
        Ok(())
    }

    fn set_lr(&self, lr: f32) -> Result<(), PyCallbackError> {
        if !(lr.is_finite() && lr >= 0.0) {
            return Err(PyCallbackError::value_error(format!(
                "lr must be finite and >= 0, got {lr}"
            )));
        }
        let mut g = self
            .inner
            .try_borrow_mut()
            .map_err(|_| PyCallbackError::runtime_error("optimizer is already borrowed"))?;
        match &mut *g {
            PyOptimKind::AdamW(o) => o.set_lr(lr),
            PyOptimKind::Sgd(o) => o.set_lr(lr),
            PyOptimKind::Lion(o) => o.set_lr(lr),
            PyOptimKind::Muon(o) => o.set_lr(lr),
        }
        Ok(())
    }

    fn lr(&self) -> Result<f32, PyCallbackError> {
        let g = self
            .inner
            .try_borrow()
            .map_err(|_| PyCallbackError::runtime_error("optimizer is already borrowed"))?;
        Ok(match &*g {
            PyOptimKind::AdamW(o) => o.lr(),
            PyOptimKind::Sgd(o) => o.lr(),
            PyOptimKind::Lion(o) => o.lr(),
            PyOptimKind::Muon(o) => o.lr(),
        })
    }
}

enum PySchedKind {
    Cosine(CosineAnnealingLr),
    Wsd(WsdLr),
}

struct PySched {
    inner: PySchedKind,
}

impl PySched {
    fn lr_at(&self, step: u64) -> f32 {
        match self.inner {
            PySchedKind::Cosine(s) => s.lr_at(step),
            PySchedKind::Wsd(s) => s.lr_at(step),
        }
    }
}

fn extract_param_list<B: JitBackend + TrainBackend + 'static>(
    rt: &ScriptRuntime<B>,
    arg: &PyArg<'_>,
) -> Result<Vec<Parameter<B>>, PyCallbackError> {
    let seq = arg.as_seq()?;
    let mut params = Vec::with_capacity(seq.len());
    for item in &seq {
        if let Some(p) = item.downcast_ref::<PyParam<B>>(rt.types.param) {
            params.push(p.param.clone());
        } else if let Some(l) = item.downcast_ref::<Linear<B>>(rt.types.linear) {
            params.push(l.weight.clone());
            if let Some(ref b) = l.bias {
                params.push(b.clone());
            }
        } else if let Some(e) = item.downcast_ref::<Embedding<B>>(rt.types.embedding) {
            params.push(e.weight.clone());
        } else if let Some(r) = item.downcast_ref::<RmsNorm<B>>(rt.types.rms_norm) {
            params.push(r.weight.clone());
        } else if let Some(ln) = item.downcast_ref::<LayerNorm<B>>(rt.types.layer_norm) {
            params.push(ln.weight.clone());
            params.push(ln.bias.clone());
        } else {
            return Err(PyCallbackError::type_error(
                "params must be a list of tensa.param(...) or NN layers",
            ));
        }
    }
    Ok(params)
}

/// Registers NN layers, optimizers, gradient clipping, and LR schedulers onto `module`.
pub(crate) fn bind_nn_and_optim_api<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    bind_layers(vm, Rc::clone(&rt), m)?;
    bind_optimizers(vm, Rc::clone(&rt), m)?;
    bind_schedulers(vm, rt, m)?;
    Ok(())
}

fn bind_layers<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    // --- Linear ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(
            m,
            "Linear(in_features, out_features, bias=True)",
            move |args| {
                let in_f = usize::try_from(args[0].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("in_features must be >= 1"))?;
                let out_f = usize::try_from(args[1].as_int()?)
                    .map_err(|_| PyCallbackError::value_error("out_features must be >= 1"))?;
                let use_bias = args[2].as_bool()?;
                let layer = Linear::new(&rt.device, in_f, out_f, use_bias).map_err(map_err)?;
                Ok(PyReturn::userdata(rt.types.linear, layer))
            },
        )?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.linear, "__call__(self, x)", move |args| {
            let layer = args[0]
                .downcast_ref::<Linear<B>>(rt.types.linear)
                .ok_or_else(|| PyCallbackError::type_error("expected Linear"))?;
            let x = rt.extract_var(&args[1])?;
            Ok(rt.wrap_var(layer.forward(&x).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(rt.types.linear, "weight", move |args| {
            let layer = args[0]
                .downcast_ref::<Linear<B>>(rt.types.linear)
                .ok_or_else(|| PyCallbackError::type_error("expected Linear"))?;
            Ok(rt.wrap_param(layer.weight.clone()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(rt.types.linear, "bias", move |args| {
            let layer = args[0]
                .downcast_ref::<Linear<B>>(rt.types.linear)
                .ok_or_else(|| PyCallbackError::type_error("expected Linear"))?;
            match &layer.bias {
                Some(b) => Ok(rt.wrap_param(b.clone())),
                None => Ok(PyReturn::None),
            }
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.linear, "parameters(self)", move |args| {
            let layer = args[0]
                .downcast_ref::<Linear<B>>(rt.types.linear)
                .ok_or_else(|| PyCallbackError::type_error("expected Linear"))?;
            let mut ps = vec![rt.wrap_param(layer.weight.clone())];
            if let Some(ref b) = layer.bias {
                ps.push(rt.wrap_param(b.clone()));
            }
            Ok(PyReturn::List(ps))
        })?;
    }

    // --- Embedding ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "Embedding(num_embeddings, embedding_dim)", move |args| {
            let vocab = usize::try_from(args[0].as_int()?)
                .map_err(|_| PyCallbackError::value_error("num_embeddings must be >= 1"))?;
            let dim = usize::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("embedding_dim must be >= 1"))?;
            let emb = Embedding::new(&rt.device, vocab, dim).map_err(map_err)?;
            Ok(PyReturn::userdata(rt.types.embedding, emb))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.embedding, "__call__(self, indices)", move |args| {
            let emb = args[0]
                .downcast_ref::<Embedding<B>>(rt.types.embedding)
                .ok_or_else(|| PyCallbackError::type_error("expected Embedding"))?;
            let (flat, shape) = parse_nested_i32(&args[1])?;
            let idx_t = Tensor::from_slice_i32(&rt.device, &flat, shape).map_err(map_err)?;
            Ok(rt.wrap_var(emb.forward(&idx_t).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(rt.types.embedding, "weight", move |args| {
            let emb = args[0]
                .downcast_ref::<Embedding<B>>(rt.types.embedding)
                .ok_or_else(|| PyCallbackError::type_error("expected Embedding"))?;
            Ok(rt.wrap_param(emb.weight.clone()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.embedding, "parameters(self)", move |args| {
            let emb = args[0]
                .downcast_ref::<Embedding<B>>(rt.types.embedding)
                .ok_or_else(|| PyCallbackError::type_error("expected Embedding"))?;
            Ok(PyReturn::List(vec![rt.wrap_param(emb.weight.clone())]))
        })?;
    }

    // --- RmsNorm ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "RmsNorm(dim, eps=1e-5)", move |args| {
            let dim = usize::try_from(args[0].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim must be >= 1"))?;
            let eps = args[1].as_float()? as f32;
            let norm = RmsNorm::new(&rt.device, dim, eps).map_err(map_err)?;
            Ok(PyReturn::userdata(rt.types.rms_norm, norm))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.rms_norm, "__call__(self, x)", move |args| {
            let norm = args[0]
                .downcast_ref::<RmsNorm<B>>(rt.types.rms_norm)
                .ok_or_else(|| PyCallbackError::type_error("expected RmsNorm"))?;
            let x = rt.extract_var(&args[1])?;
            Ok(rt.wrap_var(norm.forward(&x).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(rt.types.rms_norm, "weight", move |args| {
            let norm = args[0]
                .downcast_ref::<RmsNorm<B>>(rt.types.rms_norm)
                .ok_or_else(|| PyCallbackError::type_error("expected RmsNorm"))?;
            Ok(rt.wrap_param(norm.weight.clone()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.rms_norm, "parameters(self)", move |args| {
            let norm = args[0]
                .downcast_ref::<RmsNorm<B>>(rt.types.rms_norm)
                .ok_or_else(|| PyCallbackError::type_error("expected RmsNorm"))?;
            Ok(PyReturn::List(vec![rt.wrap_param(norm.weight.clone())]))
        })?;
    }

    // --- LayerNorm ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "LayerNorm(dim, eps=1e-5)", move |args| {
            let dim = usize::try_from(args[0].as_int()?)
                .map_err(|_| PyCallbackError::value_error("dim must be >= 1"))?;
            let eps = args[1].as_float()? as f32;
            let norm = LayerNorm::new(&rt.device, dim, eps).map_err(map_err)?;
            Ok(PyReturn::userdata(rt.types.layer_norm, norm))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.layer_norm, "__call__(self, x)", move |args| {
            let norm = args[0]
                .downcast_ref::<LayerNorm<B>>(rt.types.layer_norm)
                .ok_or_else(|| PyCallbackError::type_error("expected LayerNorm"))?;
            let x = rt.extract_var(&args[1])?;
            Ok(rt.wrap_var(norm.forward(&x).map_err(map_err)?))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(rt.types.layer_norm, "weight", move |args| {
            let norm = args[0]
                .downcast_ref::<LayerNorm<B>>(rt.types.layer_norm)
                .ok_or_else(|| PyCallbackError::type_error("expected LayerNorm"))?;
            Ok(rt.wrap_param(norm.weight.clone()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(rt.types.layer_norm, "bias", move |args| {
            let norm = args[0]
                .downcast_ref::<LayerNorm<B>>(rt.types.layer_norm)
                .ok_or_else(|| PyCallbackError::type_error("expected LayerNorm"))?;
            Ok(rt.wrap_param(norm.bias.clone()))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(rt.types.layer_norm, "parameters(self)", move |args| {
            let norm = args[0]
                .downcast_ref::<LayerNorm<B>>(rt.types.layer_norm)
                .ok_or_else(|| PyCallbackError::type_error("expected LayerNorm"))?;
            Ok(PyReturn::List(vec![
                rt.wrap_param(norm.weight.clone()),
                rt.wrap_param(norm.bias.clone()),
            ]))
        })?;
    }

    Ok(())
}

fn validate_non_neg(name: &str, v: f32) -> Result<f32, PyCallbackError> {
    if !(v.is_finite() && v >= 0.0) {
        return Err(PyCallbackError::value_error(format!(
            "{name} must be finite and >= 0, got {v}"
        )));
    }
    Ok(v)
}

fn validate_beta(name: &str, v: f32) -> Result<f32, PyCallbackError> {
    if !(v.is_finite() && (0.0..1.0).contains(&v)) {
        return Err(PyCallbackError::value_error(format!(
            "{name} must be in [0, 1), got {v}"
        )));
    }
    Ok(v)
}

fn bind_optimizers<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(
            m,
            "AdamW(params, lr=0.001, weight_decay=0.01, beta1=0.9, beta2=0.999, eps=1e-8, \
             quantized_8bit=False)",
            move |args| {
                let params = extract_param_list(&rt, &args[0])?;
                let lr = validate_non_neg("lr", args[1].as_float()? as f32)?;
                let wd = validate_non_neg("weight_decay", args[2].as_float()? as f32)?;
                let beta1 = validate_beta("beta1", args[3].as_float()? as f32)?;
                let beta2 = validate_beta("beta2", args[4].as_float()? as f32)?;
                let eps = args[5].as_float()? as f32;
                if !(eps.is_finite() && eps > 0.0) {
                    return Err(PyCallbackError::value_error(format!(
                        "eps must be finite and > 0, got {eps}"
                    )));
                }
                let q8 = args[6].as_bool()?;
                let opt = AdamW::new(vec![ParamGroup::new(params, lr, wd)])
                    .with_betas(beta1, beta2)
                    .with_eps(eps)
                    .with_8bit_state(q8);
                Ok(PyReturn::userdata(
                    rt.types.optim,
                    PyOptim {
                        inner: RefCell::new(PyOptimKind::AdamW(opt)),
                    },
                ))
            },
        )?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(
            m,
            "SGD(params, lr=0.01, momentum=0.0, weight_decay=0.0, nesterov=False)",
            move |args| {
                let params = extract_param_list(&rt, &args[0])?;
                let lr = validate_non_neg("lr", args[1].as_float()? as f32)?;
                let momentum = validate_non_neg("momentum", args[2].as_float()? as f32)?;
                let wd = validate_non_neg("weight_decay", args[3].as_float()? as f32)?;
                let nesterov = args[4].as_bool()?;
                let opt = Sgd::new(vec![ParamGroup::new(params, lr, wd)], momentum, nesterov);
                Ok(PyReturn::userdata(
                    rt.types.optim,
                    PyOptim {
                        inner: RefCell::new(PyOptimKind::Sgd(opt)),
                    },
                ))
            },
        )?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(
            m,
            "Lion(params, lr=0.0001, weight_decay=0.01)",
            move |args| {
                let params = extract_param_list(&rt, &args[0])?;
                let lr = validate_non_neg("lr", args[1].as_float()? as f32)?;
                let wd = validate_non_neg("weight_decay", args[2].as_float()? as f32)?;
                let opt = Lion::new(vec![ParamGroup::new(params, lr, wd)]);
                Ok(PyReturn::userdata(
                    rt.types.optim,
                    PyOptim {
                        inner: RefCell::new(PyOptimKind::Lion(opt)),
                    },
                ))
            },
        )?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "Muon(params, lr=0.02, weight_decay=0.0)", move |args| {
            let params = extract_param_list(&rt, &args[0])?;
            let lr = validate_non_neg("lr", args[1].as_float()? as f32)?;
            let wd = validate_non_neg("weight_decay", args[2].as_float()? as f32)?;
            let opt = Muon::new(vec![ParamGroup::new(params, lr, wd)]);
            Ok(PyReturn::userdata(
                rt.types.optim,
                PyOptim {
                    inner: RefCell::new(PyOptimKind::Muon(opt)),
                },
            ))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "clip_grad_norm(params, max_norm)", move |args| {
            let params = extract_param_list(&rt, &args[0])?;
            let max_norm = args[1].as_float()? as f32;
            let norm = clip_grad_norm(&params, max_norm).map_err(map_err)?;
            Ok(PyReturn::Float(f64::from(norm)))
        })?;
    }

    let ty = rt.types.optim;
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "step(self)", move |args| {
            let opt = args[0]
                .downcast_ref::<PyOptim<B>>(rt.types.optim)
                .ok_or_else(|| PyCallbackError::type_error("expected Optimizer"))?;
            opt.step()?;
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "zero_grad(self)", move |args| {
            let opt = args[0]
                .downcast_ref::<PyOptim<B>>(rt.types.optim)
                .ok_or_else(|| PyCallbackError::type_error("expected Optimizer"))?;
            opt.zero_grad()?;
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(ty, "set_lr(self, lr)", move |args| {
            let opt = args[0]
                .downcast_ref::<PyOptim<B>>(rt.types.optim)
                .ok_or_else(|| PyCallbackError::type_error("expected Optimizer"))?;
            opt.set_lr(args[1].as_float()? as f32)?;
            Ok(PyReturn::None)
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_property(ty, "lr", move |args| {
            let opt = args[0]
                .downcast_ref::<PyOptim<B>>(rt.types.optim)
                .ok_or_else(|| PyCallbackError::type_error("expected Optimizer"))?;
            Ok(PyReturn::Float(f64::from(opt.lr()?)))
        })?;
    }
    Ok(())
}

fn bind_schedulers<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    let ty = rt.types.lr_sched;
    vm.bind_func(
        m,
        "CosineAnnealingLr(base_lr, total_steps, warmup_steps=0, min_lr=0.0)",
        move |args| {
            let base_lr = args[0].as_float()? as f32;
            let total_steps = u64::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("total_steps must be >= 0"))?;
            let warmup_steps = u64::try_from(args[2].as_int()?)
                .map_err(|_| PyCallbackError::value_error("warmup_steps must be >= 0"))?;
            let min_lr = args[3].as_float()? as f32;
            Ok(PyReturn::userdata(
                ty,
                PySched {
                    inner: PySchedKind::Cosine(CosineAnnealingLr {
                        base_lr,
                        min_lr,
                        warmup_steps,
                        total_steps,
                    }),
                },
            ))
        },
    )?;
    vm.bind_func(
        m,
        "WsdLr(base_lr, warmup_steps, stable_steps, decay_steps, min_lr=0.0)",
        move |args| {
            let base_lr = args[0].as_float()? as f32;
            let warmup_steps = u64::try_from(args[1].as_int()?)
                .map_err(|_| PyCallbackError::value_error("warmup_steps must be >= 0"))?;
            let stable_steps = u64::try_from(args[2].as_int()?)
                .map_err(|_| PyCallbackError::value_error("stable_steps must be >= 0"))?;
            let decay_steps = u64::try_from(args[3].as_int()?)
                .map_err(|_| PyCallbackError::value_error("decay_steps must be >= 0"))?;
            let min_lr = args[4].as_float()? as f32;
            Ok(PyReturn::userdata(
                ty,
                PySched {
                    inner: PySchedKind::Wsd(WsdLr {
                        base_lr,
                        min_lr,
                        warmup_steps,
                        stable_steps,
                        decay_steps,
                    }),
                },
            ))
        },
    )?;
    vm.bind_method(ty, "lr_at(self, step)", move |args| {
        let sched = args[0]
            .downcast_ref::<PySched>(ty)
            .ok_or_else(|| PyCallbackError::type_error("expected LrScheduler"))?;
        let step = u64::try_from(args[1].as_int()?)
            .map_err(|_| PyCallbackError::value_error("step must be >= 0"))?;
        Ok(PyReturn::Float(f64::from(sched.lr_at(step))))
    })?;
    Ok(())
}
