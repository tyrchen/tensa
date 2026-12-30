//! `@tensa.compile` symbolic graph tracing and fused kernel JIT execution over `tensa-graph`
//! (`clade:DES-575`).
//!
//! Traces Python elementwise + last-axis reduction chains on the first call, compiles them into
//! a fused Metal MSL / CUDA NVRTC / CPU SIMD kernel via [`JitCompiler`], and replays the fused
//! kernel on subsequent calls with zero intermediate allocations and zero per-op script overhead.
#![forbid(unsafe_code)]

use std::{cell::RefCell, rc::Rc};

use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_graph::{
    CompiledGraph, GraphBinaryOp, GraphBuilder, GraphReduceOp, GraphUnaryOp, JitBackend, NodeId,
    build_fusion_plan,
};
use tensa_ops::TrainBackend;
use tensa_pocketpy_sys::{PyArg, PyCallbackError, PyModuleHandle, PyReturn, PyVm};

use crate::runtime::{ScriptRuntime, map_err};

/// Symbolic tensor node recorded during `@tensa.compile` tracing.
struct PyTraceTensor {
    builder: Rc<RefCell<GraphBuilder>>,
    id: NodeId,
}

impl PyTraceTensor {
    fn unary(&self, op: GraphUnaryOp) -> Self {
        let id = self.builder.borrow_mut().unary(op, self.id);
        Self {
            builder: Rc::clone(&self.builder),
            id,
        }
    }

    fn binary(&self, op: GraphBinaryOp, other: &Self) -> Result<Self, PyCallbackError> {
        if !Rc::ptr_eq(&self.builder, &other.builder) {
            return Err(PyCallbackError::value_error(
                "cannot combine TraceTensors from different @tensa.compile traces",
            ));
        }
        let id = self.builder.borrow_mut().binary(op, self.id, other.id);
        Ok(Self {
            builder: Rc::clone(&self.builder),
            id,
        })
    }

    fn scalar_node(&self, v: f32) -> NodeId {
        self.builder.borrow_mut().constant(v)
    }
}

/// Compiled fused kernel callable backed by [`CompiledGraph`].
struct PyCompiledGraph<B: JitBackend> {
    graph: CompiledGraph<B>,
    structural_hash: String,
    num_inputs: usize,
    num_stages: usize,
}

const COMPILE_DECORATOR_PY: &str = r#"
class _CompiledFn:
    def __init__(self, fn):
        self._fn = fn
        self._compiled = None

    def __call__(self, *args):
        if self._compiled is None:
            traces = _begin_trace(len(args))
            out = self._fn(*traces)
            self._compiled = _end_trace_and_compile(out)
        return self._compiled.run(args)

    def stats(self):
        if self._compiled is None:
            return None
        return self._compiled.stats()

def compile(fn):
    return _CompiledFn(fn)
"#;

fn extract_trace<'a>(
    arg: &PyArg<'a>,
    trace_ty: tensa_pocketpy_sys::PyTypeHandle,
) -> Result<&'a PyTraceTensor, PyCallbackError> {
    arg.downcast_ref::<PyTraceTensor>(trace_ty)
        .ok_or_else(|| PyCallbackError::type_error("expected TraceTensor"))
}

/// Registers `_begin_trace`, `_end_trace_and_compile`, `TraceTensor`, `CompiledGraph`, and the
/// `@tensa.compile` decorator onto `module`.
pub(crate) fn bind_jit_api<B: JitBackend + TrainBackend + 'static>(
    vm: &PyVm,
    rt: Rc<ScriptRuntime<B>>,
    m: PyModuleHandle,
) -> Result<(), tensa_pocketpy_sys::PySysError> {
    let trace_ty = rt.types.trace_tensor;
    let compiled_ty = rt.types.compiled_graph;

    // --- Trace lifecycle functions ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "_begin_trace(num_inputs)", move |args| {
            let n = usize::try_from(args[0].as_int()?)
                .map_err(|_| PyCallbackError::value_error("num_inputs must be >= 0"))?;
            if n == 0 || n > 16 {
                return Err(PyCallbackError::value_error(
                    "@tensa.compile requires between 1 and 16 tensor inputs",
                ));
            }
            let builder = Rc::new(RefCell::new(GraphBuilder::new()));
            let mut traces = Vec::with_capacity(n);
            for _ in 0..n {
                let id = builder.borrow_mut().input(DType::F32);
                traces.push(PyReturn::userdata(
                    trace_ty,
                    PyTraceTensor {
                        builder: Rc::clone(&builder),
                        id,
                    },
                ));
            }
            *rt.active_trace.borrow_mut() = Some(builder);
            Ok(PyReturn::List(traces))
        })?;
    }
    {
        let rt = Rc::clone(&rt);
        vm.bind_func(m, "_end_trace_and_compile(out)", move |args| {
            let builder_rc =
                rt.active_trace.borrow_mut().take().ok_or_else(|| {
                    PyCallbackError::runtime_error("no active @tensa.compile trace")
                })?;
            let out_node = args[0]
                .downcast_ref::<PyTraceTensor>(trace_ty)
                .ok_or_else(|| {
                    PyCallbackError::type_error(
                        "@tensa.compile function must return a traced tensor",
                    )
                })?;
            let out_id = out_node.id;
            // Replace the builder inside the RefCell so we can take ownership cleanly even while
            // Python still holds TraceTensor references until GC.
            let builder = std::mem::take(&mut *builder_rc.borrow_mut());
            let graph = builder.finish(vec![out_id]);
            let structural_hash = graph.structural_hash();
            let n_stages = build_fusion_plan(&graph).stages.len();
            let compiled = rt.jit.compile(&graph).map_err(map_err)?;
            let n_in = graph.num_inputs();
            Ok(PyReturn::userdata(
                compiled_ty,
                PyCompiledGraph {
                    graph: compiled,
                    structural_hash,
                    num_inputs: n_in,
                    num_stages: n_stages,
                },
            ))
        })?;
    }

    // --- CompiledGraph methods ---
    {
        let rt = Rc::clone(&rt);
        vm.bind_method(compiled_ty, "run(self, inputs)", move |args| {
            let cg = args[0]
                .downcast_ref::<PyCompiledGraph<B>>(compiled_ty)
                .ok_or_else(|| PyCallbackError::type_error("expected CompiledGraph"))?;
            let seq = args[1].as_seq()?;
            if seq.len() != cg.num_inputs {
                return Err(PyCallbackError::value_error(format!(
                    "compiled function expects {} inputs, got {}",
                    cg.num_inputs,
                    seq.len()
                )));
            }
            let vars: Vec<Variable<B>> = seq
                .iter()
                .map(|a| rt.extract_var(a))
                .collect::<Result<_, _>>()?;
            let tensor_refs: Vec<_> = vars.iter().map(Variable::data).collect();
            let mut outputs = cg.graph.run(&tensor_refs).map_err(map_err)?;
            let first = outputs.pop().ok_or_else(|| {
                PyCallbackError::runtime_error("compiled graph produced no output")
            })?;
            Ok(rt.wrap_var(Variable::constant(first)))
        })?;
    }
    vm.bind_method(compiled_ty, "stats(self)", move |args| {
        let cg = args[0]
            .downcast_ref::<PyCompiledGraph<B>>(compiled_ty)
            .ok_or_else(|| PyCallbackError::type_error("expected CompiledGraph"))?;
        Ok(PyReturn::Dict(vec![
            (
                "structural_hash".to_owned(),
                PyReturn::Str(cg.structural_hash.clone()),
            ),
            ("num_inputs".to_owned(), PyReturn::Int(cg.num_inputs as i64)),
            ("num_stages".to_owned(), PyReturn::Int(cg.num_stages as i64)),
        ]))
    })?;

    // --- TraceTensor arithmetic, activations, reductions ---
    macro_rules! bind_trace_binop {
        ($sig:literal, $op:expr, $scalar_fn:expr) => {{
            vm.bind_method(trace_ty, $sig, move |args| {
                let a = extract_trace(&args[0], trace_ty)?;
                if let Ok(b) = extract_trace(&args[1], trace_ty) {
                    Ok(PyReturn::userdata(trace_ty, a.binary($op, b)?))
                } else if let Ok(s) = args[1].as_float() {
                    let f: fn(&PyTraceTensor, f32) -> PyTraceTensor = $scalar_fn;
                    Ok(PyReturn::userdata(trace_ty, f(a, s as f32)))
                } else {
                    Ok(PyReturn::NotImplemented)
                }
            })?;
        }};
    }

    bind_trace_binop!("__add__(self, other)", GraphBinaryOp::Add, |a, s| {
        a.unary(GraphUnaryOp::Affine {
            scale: 1.0,
            bias: s,
        })
    });
    bind_trace_binop!("__sub__(self, other)", GraphBinaryOp::Sub, |a, s| {
        a.unary(GraphUnaryOp::Affine {
            scale: 1.0,
            bias: -s,
        })
    });
    bind_trace_binop!("__mul__(self, other)", GraphBinaryOp::Mul, |a, s| {
        a.unary(GraphUnaryOp::Affine {
            scale: s,
            bias: 0.0,
        })
    });
    bind_trace_binop!("__truediv__(self, other)", GraphBinaryOp::Div, |a, s| {
        let c = a.scalar_node(s);
        let id = a.builder.borrow_mut().div(a.id, c);
        PyTraceTensor {
            builder: Rc::clone(&a.builder),
            id,
        }
    });

    vm.bind_method(trace_ty, "__radd__(self, other)", move |args| {
        let a = extract_trace(&args[0], trace_ty)?;
        if let Ok(s) = args[1].as_float() {
            Ok(PyReturn::userdata(
                trace_ty,
                a.unary(GraphUnaryOp::Affine {
                    scale: 1.0,
                    bias: s as f32,
                }),
            ))
        } else {
            Ok(PyReturn::NotImplemented)
        }
    })?;
    vm.bind_method(trace_ty, "__rmul__(self, other)", move |args| {
        let a = extract_trace(&args[0], trace_ty)?;
        if let Ok(s) = args[1].as_float() {
            Ok(PyReturn::userdata(
                trace_ty,
                a.unary(GraphUnaryOp::Affine {
                    scale: s as f32,
                    bias: 0.0,
                }),
            ))
        } else {
            Ok(PyReturn::NotImplemented)
        }
    })?;
    vm.bind_method(trace_ty, "__rsub__(self, other)", move |args| {
        let a = extract_trace(&args[0], trace_ty)?;
        if let Ok(s) = args[1].as_float() {
            Ok(PyReturn::userdata(
                trace_ty,
                a.unary(GraphUnaryOp::Affine {
                    scale: -1.0,
                    bias: s as f32,
                }),
            ))
        } else {
            Ok(PyReturn::NotImplemented)
        }
    })?;
    vm.bind_method(trace_ty, "__neg__(self)", move |args| {
        let a = extract_trace(&args[0], trace_ty)?;
        Ok(PyReturn::userdata(trace_ty, a.unary(GraphUnaryOp::Neg)))
    })?;

    macro_rules! bind_trace_unary {
        ($py_name:literal, $op:expr) => {{
            vm.bind_method(trace_ty, concat!($py_name, "(self)"), move |args| {
                let a = extract_trace(&args[0], trace_ty)?;
                Ok(PyReturn::userdata(trace_ty, a.unary($op)))
            })?;
        }};
    }
    bind_trace_unary!("abs", GraphUnaryOp::Abs);
    bind_trace_unary!("exp", GraphUnaryOp::Exp);
    bind_trace_unary!("log", GraphUnaryOp::Log);
    bind_trace_unary!("sqrt", GraphUnaryOp::Sqrt);
    bind_trace_unary!("sin", GraphUnaryOp::Sin);
    bind_trace_unary!("cos", GraphUnaryOp::Cos);
    bind_trace_unary!("tanh", GraphUnaryOp::Tanh);
    bind_trace_unary!("sigmoid", GraphUnaryOp::Sigmoid);
    bind_trace_unary!("silu", GraphUnaryOp::Silu);
    bind_trace_unary!("gelu", GraphUnaryOp::Gelu);
    bind_trace_unary!("relu", GraphUnaryOp::Relu);
    bind_trace_unary!("square", GraphUnaryOp::Square);

    vm.bind_method(trace_ty, "clamp(self, min_val, max_val)", move |args| {
        let a = extract_trace(&args[0], trace_ty)?;
        let min = args[1].as_float()? as f32;
        let max = args[2].as_float()? as f32;
        Ok(PyReturn::userdata(
            trace_ty,
            a.unary(GraphUnaryOp::Clamp { min, max }),
        ))
    })?;
    vm.bind_method(trace_ty, "sum(self, dim=-1, keepdim=False)", move |args| {
        let a = extract_trace(&args[0], trace_ty)?;
        let dim = args[1].as_int()?;
        if dim != -1 {
            return Err(PyCallbackError::value_error(
                "@tensa.compile currently fuses last-axis reductions (dim=-1)",
            ));
        }
        let kd = args[2].as_bool()?;
        let id = a
            .builder
            .borrow_mut()
            .reduce_last(GraphReduceOp::Sum, a.id, kd);
        Ok(PyReturn::userdata(
            trace_ty,
            PyTraceTensor {
                builder: Rc::clone(&a.builder),
                id,
            },
        ))
    })?;
    vm.bind_method(trace_ty, "mean(self, dim=-1, keepdim=False)", move |args| {
        let a = extract_trace(&args[0], trace_ty)?;
        let dim = args[1].as_int()?;
        if dim != -1 {
            return Err(PyCallbackError::value_error(
                "@tensa.compile currently fuses last-axis reductions (dim=-1)",
            ));
        }
        let kd = args[2].as_bool()?;
        let id = a
            .builder
            .borrow_mut()
            .reduce_last(GraphReduceOp::Mean, a.id, kd);
        Ok(PyReturn::userdata(
            trace_ty,
            PyTraceTensor {
                builder: Rc::clone(&a.builder),
                id,
            },
        ))
    })?;
    vm.bind_method(trace_ty, "softmax(self, dim=-1)", move |args| {
        let a = extract_trace(&args[0], trace_ty)?;
        if args[1].as_int()? != -1 {
            return Err(PyCallbackError::value_error(
                "@tensa.compile softmax supports dim=-1",
            ));
        }
        let id = a.builder.borrow_mut().softmax_last(a.id, false);
        Ok(PyReturn::userdata(
            trace_ty,
            PyTraceTensor {
                builder: Rc::clone(&a.builder),
                id,
            },
        ))
    })?;
    vm.bind_method(trace_ty, "log_softmax(self, dim=-1)", move |args| {
        let a = extract_trace(&args[0], trace_ty)?;
        if args[1].as_int()? != -1 {
            return Err(PyCallbackError::value_error(
                "@tensa.compile log_softmax supports dim=-1",
            ));
        }
        let id = a.builder.borrow_mut().softmax_last(a.id, true);
        Ok(PyReturn::userdata(
            trace_ty,
            PyTraceTensor {
                builder: Rc::clone(&a.builder),
                id,
            },
        ))
    })?;

    // Attach the `@tensa.compile` decorator directly onto the `tensa` module.
    vm.exec_in_module(m, COMPILE_DECORATOR_PY, "<tensa.compile>")?;

    Ok(())
}
