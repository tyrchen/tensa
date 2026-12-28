//! PyTorch FX (`ExportedProgram`) → `tensa-graph` (`Graph`) Lowering Pass
//! (`clade:PLAN-125` PR-7.2).
//!
//! Translates compatible ATen Core IR graphs into shape-polymorphic `tensa_graph::Graph` DAGs
//! so imported forward paths benefit from `tensa-graph`'s elementwise/reduction fusion,
//! single-arena static memory planning, and NVRTC/MSL `JitCompiler` caching.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};

use tensa_core::DType;
use tensa_graph::{
    CompiledGraph, Graph, GraphBinaryOp, GraphBuilder, GraphReduceOp, GraphUnaryOp, JitBackend,
    JitCompiler, NodeId,
};
use tensa_tensor::Tensor;

use crate::{
    error::{ImportError, Result},
    module::ImportedModule,
    schema::{AttrValue, ExportedNode, ExportedProgram, NodeArg, normalize_aten_op},
};

/// Result of lowering a PyTorch [`ExportedProgram`] into a fusible [`tensa_graph::Graph`].
#[derive(Debug, Clone)]
pub struct LoweredFxProgram {
    /// Lowered shape-polymorphic `tensa-graph` IR DAG.
    pub graph: Graph,
    /// Ordered list of symbol names (runtime inputs, parameters, or buffers) corresponding to
    /// `graph` input slots `0..graph.num_inputs()`.
    pub input_bindings: Vec<String>,
    /// Output symbol names corresponding to `graph.outputs()`.
    pub output_names: Vec<String>,
    /// Total number of FX nodes successfully lowered.
    pub lowered_node_count: usize,
}

impl LoweredFxProgram {
    /// Compiles this lowered graph for `dtype` using `compiler`.
    ///
    /// # Errors
    /// Propagates JIT compilation errors.
    pub fn compile<B: JitBackend>(
        &self,
        compiler: &JitCompiler<B>,
        dtype: DType,
    ) -> Result<CompiledGraph<B>> {
        Ok(compiler.compile_for_dtype(&self.graph, dtype)?)
    }

    /// Executes a compiled lowered graph against an [`ImportedModule`] and runtime float inputs.
    ///
    /// # Errors
    /// Returns [`ImportError::MissingTensor`] if a bound symbol is absent, or propagates runtime
    /// execution errors.
    pub fn execute_compiled<B: JitBackend>(
        &self,
        compiled: &CompiledGraph<B>,
        module: &ImportedModule<B>,
        inputs: &BTreeMap<String, Tensor<B>>,
    ) -> Result<Vec<Tensor<B>>> {
        let buffers = module.buffers_map();
        let mut owned: Vec<Tensor<B>> = Vec::with_capacity(self.input_bindings.len());
        for sym in &self.input_bindings {
            if let Some(t) = inputs.get(sym) {
                owned.push(t.clone());
            } else if let Some(p) = module.params_map().get(sym) {
                owned.push(p.data());
            } else if let Some(b) = buffers.get(sym) {
                owned.push(b.clone());
            } else {
                return Err(ImportError::MissingTensor(sym.clone()));
            }
        }
        let refs: Vec<&Tensor<B>> = owned.iter().collect();
        Ok(compiled.run(&refs)?)
    }
}

/// Summary of how much of an [`ExportedProgram`] is directly lowerable to `tensa-graph`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FxLoweringReport {
    /// Total FX nodes in the program.
    pub total_nodes: usize,
    /// Number of nodes directly supported by `tensa-graph` fusion/JIT.
    pub lowerable_nodes: usize,
    /// Distinct ATen ops that prevent full-graph lowering (requiring eager autograd fallback).
    pub unsupported_ops: Vec<String>,
}

/// Inspects `program` and reports which nodes can be lowered to `tensa-graph` without failing.
#[must_use]
pub fn analyze_fx_lowering(program: &ExportedProgram) -> FxLoweringReport {
    let mut lowerable = 0usize;
    let mut unsupported = Vec::new();
    for node in &program.nodes {
        if is_lowerable_node(node) {
            lowerable += 1;
        } else {
            let op = normalize_aten_op(&node.op);
            if !unsupported.contains(&op) {
                unsupported.push(op);
            }
        }
    }
    FxLoweringReport {
        total_nodes: program.nodes.len(),
        lowerable_nodes: lowerable,
        unsupported_ops: unsupported,
    }
}

fn parse_dtype(raw: &str) -> DType {
    match raw.to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => DType::BF16,
        "f16" | "fp16" | "float16" => DType::F16,
        _ => DType::F32,
    }
}

fn arg_float(node: &ExportedNode, idx: usize, attr: &str) -> Option<f32> {
    match node.args.get(idx) {
        Some(NodeArg::Float(v)) => Some(*v as f32),
        Some(NodeArg::Int(v)) => Some(*v as f32),
        _ => match node.attrs.get(attr) {
            Some(AttrValue::Float(v)) => Some(*v as f32),
            Some(AttrValue::Int(v)) => Some(*v as f32),
            _ => None,
        },
    }
}

fn arg_int(node: &ExportedNode, idx: usize, attr: &str, default: i64) -> i64 {
    if let Some(NodeArg::Int(v)) = node.args.get(idx) {
        return *v;
    }
    if let Some(AttrValue::Int(v)) = node.attrs.get(attr) {
        return *v;
    }
    default
}

fn arg_bool(node: &ExportedNode, idx: usize, attr: &str, default: bool) -> bool {
    if let Some(NodeArg::Bool(v)) = node.args.get(idx) {
        return *v;
    }
    if let Some(AttrValue::Bool(v)) = node.attrs.get(attr) {
        return *v;
    }
    default
}

fn is_explicit_last_dim(node: &ExportedNode, idx: usize) -> bool {
    match node.args.get(idx) {
        Some(NodeArg::Int(-1)) => true,
        Some(NodeArg::IntList(ds)) if ds.as_slice() == [-1] => true,
        Some(NodeArg::Int(_)) | Some(NodeArg::IntList(_)) => false,
        _ => match node.attrs.get("dim") {
            Some(AttrValue::Int(-1)) => true,
            Some(AttrValue::IntList(ds)) if ds.as_slice() == [-1] => true,
            _ => false,
        },
    }
}

fn is_lowerable_node(node: &ExportedNode) -> bool {
    let op = normalize_aten_op(&node.op);
    match op.as_str() {
        "aten.add" | "aten.sub" | "aten.mul" | "aten.div" | "aten.maximum" | "aten.minimum"
        | "aten.neg" | "aten.abs" | "aten.exp" | "aten.log" | "aten.sqrt" | "aten.rsqrt"
        | "aten.sin" | "aten.cos" | "aten.tanh" | "aten.sigmoid" | "aten.silu" | "aten.relu"
        | "aten.softplus" | "aten.reciprocal" | "aten.square" | "aten.clamp" | "aten.where"
        | "aten.mm" | "aten.bmm" | "aten.matmul" | "aten.clone" | "aten.contiguous"
        | "aten.detach" => true,
        "aten.gelu" => {
            // `tensa-graph`'s `GraphUnaryOp::Gelu` uses the tanh approximation, whereas PyTorch
            // `aten.gelu` defaults to `approximate = "none"` (exact erf). Only lower when `"tanh"`
            // is explicitly requested so lowered JIT matches eager semantics bit-for-bit.
            matches!(
                node.attrs.get("approximate"),
                Some(AttrValue::Str(s)) if s.eq_ignore_ascii_case("tanh")
            )
        }
        "aten.linear" => {
            matches!(node.args.get(2), None | Some(NodeArg::None))
        }
        "aten.softmax" | "aten.log_softmax" => arg_int(node, 1, "dim", -1) == -1,
        "aten.sum" | "aten.mean" | "aten.amax" => is_explicit_last_dim(node, 1),
        _ => false,
    }
}

/// Lowers an [`ExportedProgram`] into a [`LoweredFxProgram`] backed by [`tensa_graph::Graph`].
///
/// # Errors
/// Returns [`ImportError::UnsupportedOp`] if any node cannot be represented in `tensa-graph`,
/// or [`ImportError::InvalidSchema`] / [`ImportError::MissingTensor`] on malformed IR.
pub fn lower_fx_to_graph(program: &ExportedProgram) -> Result<LoweredFxProgram> {
    program.validate()?;
    let mut b = GraphBuilder::new();
    let mut env: HashMap<String, NodeId> = HashMap::new();
    let mut input_bindings: Vec<String> = Vec::new();

    for inp in &program.inputs {
        let id = b.input(parse_dtype(&inp.dtype));
        env.insert(inp.name.clone(), id);
        input_bindings.push(inp.name.clone());
    }
    for p in &program.params {
        let id = b.input(DType::F32);
        env.insert(p.name.clone(), id);
        input_bindings.push(p.name.clone());
    }
    for buf in &program.buffers {
        let id = b.input(DType::F32);
        env.insert(buf.name.clone(), id);
        input_bindings.push(buf.name.clone());
    }

    let lookup =
        |node: &ExportedNode, idx: usize, env: &HashMap<String, NodeId>| -> Result<NodeId> {
            match node.args.get(idx) {
                Some(NodeArg::Node(name)) => env
                    .get(name)
                    .copied()
                    .ok_or_else(|| ImportError::MissingTensor(name.clone())),
                _ => Err(ImportError::InvalidSchema(format!(
                    "lower_fx_to_graph: node '{}' ({}) missing node arg[{idx}]",
                    node.name, node.op
                ))),
            }
        };

    for node in &program.nodes {
        if !is_lowerable_node(node) {
            return Err(ImportError::UnsupportedOp(format!(
                "{} (not lowerable to tensa-graph)",
                node.op
            )));
        }
        let op = normalize_aten_op(&node.op);
        let id = match op.as_str() {
            "aten.add" => {
                let lhs = lookup(node, 0, &env)?;
                let alpha = arg_float(node, 2, "alpha").unwrap_or(1.0);
                if let Some(s) = arg_float(node, 1, "other") {
                    b.affine(lhs, 1.0, s * alpha)
                } else {
                    let mut rhs = lookup(node, 1, &env)?;
                    if (alpha - 1.0).abs() > f32::EPSILON {
                        rhs = b.affine(rhs, alpha, 0.0);
                    }
                    b.binary(GraphBinaryOp::Add, lhs, rhs)
                }
            }
            "aten.sub" => {
                let lhs = lookup(node, 0, &env)?;
                let alpha = arg_float(node, 2, "alpha").unwrap_or(1.0);
                if let Some(s) = arg_float(node, 1, "other") {
                    b.affine(lhs, 1.0, -(s * alpha))
                } else {
                    let mut rhs = lookup(node, 1, &env)?;
                    if (alpha - 1.0).abs() > f32::EPSILON {
                        rhs = b.affine(rhs, alpha, 0.0);
                    }
                    b.binary(GraphBinaryOp::Sub, lhs, rhs)
                }
            }
            "aten.mul" => {
                let lhs = lookup(node, 0, &env)?;
                if let Some(s) = arg_float(node, 1, "other") {
                    b.affine(lhs, s, 0.0)
                } else {
                    let rhs = lookup(node, 1, &env)?;
                    b.binary(GraphBinaryOp::Mul, lhs, rhs)
                }
            }
            "aten.div" => {
                let lhs = lookup(node, 0, &env)?;
                if let Some(s) = arg_float(node, 1, "other") {
                    if s == 0.0 {
                        return Err(ImportError::InvalidSchema(format!(
                            "division by zero scalar in node '{}'",
                            node.name
                        )));
                    }
                    b.affine(lhs, 1.0 / s, 0.0)
                } else {
                    let rhs = lookup(node, 1, &env)?;
                    b.binary(GraphBinaryOp::Div, lhs, rhs)
                }
            }
            "aten.maximum" => {
                let lhs = lookup(node, 0, &env)?;
                let rhs = lookup(node, 1, &env)?;
                b.binary(GraphBinaryOp::Max, lhs, rhs)
            }
            "aten.minimum" => {
                let lhs = lookup(node, 0, &env)?;
                let rhs = lookup(node, 1, &env)?;
                b.binary(GraphBinaryOp::Min, lhs, rhs)
            }
            "aten.neg" => b.unary(GraphUnaryOp::Neg, lookup(node, 0, &env)?),
            "aten.abs" => b.unary(GraphUnaryOp::Abs, lookup(node, 0, &env)?),
            "aten.exp" => b.unary(GraphUnaryOp::Exp, lookup(node, 0, &env)?),
            "aten.log" => b.unary(GraphUnaryOp::Log, lookup(node, 0, &env)?),
            "aten.sqrt" => b.unary(GraphUnaryOp::Sqrt, lookup(node, 0, &env)?),
            "aten.rsqrt" => b.unary(GraphUnaryOp::Rsqrt, lookup(node, 0, &env)?),
            "aten.sin" => b.unary(GraphUnaryOp::Sin, lookup(node, 0, &env)?),
            "aten.cos" => b.unary(GraphUnaryOp::Cos, lookup(node, 0, &env)?),
            "aten.tanh" => b.unary(GraphUnaryOp::Tanh, lookup(node, 0, &env)?),
            "aten.sigmoid" => b.unary(GraphUnaryOp::Sigmoid, lookup(node, 0, &env)?),
            "aten.silu" => b.unary(GraphUnaryOp::Silu, lookup(node, 0, &env)?),
            "aten.gelu" => b.unary(GraphUnaryOp::Gelu, lookup(node, 0, &env)?),
            "aten.relu" => b.unary(GraphUnaryOp::Relu, lookup(node, 0, &env)?),
            "aten.softplus" => b.unary(GraphUnaryOp::Softplus, lookup(node, 0, &env)?),
            "aten.reciprocal" => b.unary(GraphUnaryOp::Recip, lookup(node, 0, &env)?),
            "aten.square" => b.unary(GraphUnaryOp::Square, lookup(node, 0, &env)?),
            "aten.clamp" => {
                let x = lookup(node, 0, &env)?;
                let min = arg_float(node, 1, "min").unwrap_or(f32::NEG_INFINITY);
                let max = arg_float(node, 2, "max").unwrap_or(f32::INFINITY);
                b.unary(GraphUnaryOp::Clamp { min, max }, x)
            }
            "aten.where" => {
                let cond = lookup(node, 0, &env)?;
                let a = lookup(node, 1, &env)?;
                let c = lookup(node, 2, &env)?;
                b.where_cond(cond, a, c)
            }
            "aten.mm" | "aten.bmm" | "aten.matmul" => {
                let lhs = lookup(node, 0, &env)?;
                let rhs = lookup(node, 1, &env)?;
                b.matmul(lhs, rhs, false, false)
            }
            "aten.linear" => {
                let x = lookup(node, 0, &env)?;
                let w = lookup(node, 1, &env)?;
                b.matmul(x, w, false, true)
            }
            "aten.softmax" => b.softmax_last(lookup(node, 0, &env)?, false),
            "aten.log_softmax" => b.softmax_last(lookup(node, 0, &env)?, true),
            "aten.sum" => {
                let x = lookup(node, 0, &env)?;
                let keepdim = arg_bool(node, 2, "keepdim", false);
                b.reduce_last(GraphReduceOp::Sum, x, keepdim)
            }
            "aten.mean" => {
                let x = lookup(node, 0, &env)?;
                let keepdim = arg_bool(node, 2, "keepdim", false);
                b.reduce_last(GraphReduceOp::Mean, x, keepdim)
            }
            "aten.amax" => {
                let x = lookup(node, 0, &env)?;
                let keepdim = arg_bool(node, 2, "keepdim", false);
                b.reduce_last(GraphReduceOp::Max, x, keepdim)
            }
            "aten.clone" | "aten.contiguous" | "aten.detach" => lookup(node, 0, &env)?,
            _ => return Err(ImportError::UnsupportedOp(node.op.clone())),
        };
        env.insert(node.name.clone(), id);
    }

    let mut out_ids = Vec::with_capacity(program.outputs.len());
    for out_name in &program.outputs {
        let id = env
            .get(out_name)
            .copied()
            .ok_or_else(|| ImportError::MissingTensor(out_name.clone()))?;
        out_ids.push(id);
    }

    Ok(LoweredFxProgram {
        graph: b.finish(out_ids),
        input_bindings,
        output_names: program.outputs.clone(),
        lowered_node_count: program.nodes.len(),
    })
}
