//! Native trainable [`ImportedModule`] executing PyTorch `torch.export` ATen Core IR graphs
//! directly through `tensa-autograd`, `tensa-tensor`, and `tensa-nn` (`clade:DES-497`, M5-PR1).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, Variable, adaptive_avg_pool2d, avg_pool2d, conv1d, conv2d,
    layer_norm, max_pool2d, rms_norm, sdpa_general,
};
use tensa_nn::{Module, Parameter, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::{ImportError, Result},
    schema::{AttrValue, ExportedNode, ExportedProgram, NodeArg, normalize_aten_op},
};

/// Native Rust trainable module loaded from a PyTorch `torch.export` ATen Core IR JSON graph and
/// Safetensors weights.
///
/// Implements [`tensa_nn::Module`] so all imported trainable parameters plug directly into
/// `tensa_optim` optimizers (`AdamW`, `Muon`, `Sgd`, `Ema`, `Lbfgs`), gradient clipping, and
/// Safetensors checkpoint export.
#[derive(Debug)]
pub struct ImportedModule<B: PrimBackend> {
    program: ExportedProgram,
    params: BTreeMap<String, Parameter<B>>,
    buffers: BTreeMap<String, Tensor<B>>,
    training: Arc<AtomicBool>,
}

impl<B: PrimBackend> Clone for ImportedModule<B> {
    fn clone(&self) -> Self {
        Self {
            program: self.program.clone(),
            params: self.params.clone(),
            buffers: self.buffers.clone(),
            training: Arc::clone(&self.training),
        }
    }
}

impl<B: PrimBackend> ImportedModule<B> {
    /// Builds an [`ImportedModule`] from a validated [`ExportedProgram`] and an in-memory weight
    /// map (keyed by each parameter/buffer's Safetensors key).
    ///
    /// # Errors
    /// Returns [`ImportError::MissingTensor`] if any declared parameter or buffer is absent.
    pub fn from_program_and_weights(
        program: ExportedProgram,
        weights: &BTreeMap<String, Tensor<B>>,
    ) -> Result<Self> {
        program.validate()?;
        let mut params = BTreeMap::new();
        for p in &program.params {
            let t = weights
                .get(p.key())
                .ok_or_else(|| ImportError::MissingTensor(p.key().to_owned()))?;
            if t.dims() != p.shape.as_slice() {
                return Err(ImportError::InvalidSchema(format!(
                    "parameter '{}' shape {:?} != declared {:?}",
                    p.name,
                    t.dims(),
                    p.shape
                )));
            }
            params.insert(
                p.name.clone(),
                Parameter::with_requires_grad(t.clone(), p.requires_grad),
            );
        }
        let mut buffers = BTreeMap::new();
        for b in &program.buffers {
            let t = weights
                .get(b.key())
                .ok_or_else(|| ImportError::MissingTensor(b.key().to_owned()))?;
            if t.dims() != b.shape.as_slice() {
                return Err(ImportError::InvalidSchema(format!(
                    "buffer '{}' shape {:?} != declared {:?}",
                    b.name,
                    t.dims(),
                    b.shape
                )));
            }
            buffers.insert(b.name.clone(), t.clone());
        }
        Ok(Self {
            program,
            params,
            buffers,
            training: Arc::new(AtomicBool::new(true)),
        })
    }

    /// Loads an [`ImportedModule`] directly from a `.tensa_ir.json` graph file and a
    /// `.safetensors` weights file onto `dev`.
    ///
    /// # Errors
    /// Propagates file I/O, JSON validation, Safetensors decoding, or shape errors.
    pub fn load_from_files(
        dev: &Device<B>,
        ir_json_path: &Path,
        safetensors_path: &Path,
    ) -> Result<Self> {
        let program = ExportedProgram::from_json_file(ir_json_path)?;
        let loaded = Tensor::load_safetensors(dev, safetensors_path)?;
        Self::from_program_and_weights(program, &loaded)
    }

    /// Initializes all declared parameters randomly (`N(0, 0.02^2)`) and buffers to zeros when
    /// running synthetic benchmarks or architecture prototyping without a pre-existing checkpoint.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn from_program_random_init(dev: &Device<B>, program: ExportedProgram) -> Result<Self> {
        program.validate()?;
        let mut weights = BTreeMap::new();
        for p in &program.params {
            let t = if p.shape.len() == 1 && (p.name.contains("weight") || p.name.contains("gamma"))
            {
                Tensor::ones(dev, p.shape.clone(), tensa_core::DType::F32)?
            } else if p.shape.len() == 1 && (p.name.contains("bias") || p.name.contains("beta")) {
                Tensor::zeros(dev, p.shape.clone(), tensa_core::DType::F32)?
            } else {
                Tensor::randn_scaled(dev, p.shape.clone(), 0.0, 0.05)?
            };
            weights.insert(p.key().to_owned(), t);
        }
        for b in &program.buffers {
            weights.insert(
                b.key().to_owned(),
                Tensor::zeros(dev, b.shape.clone(), tensa_core::DType::F32)?,
            );
        }
        Self::from_program_and_weights(program, &weights)
    }

    /// Returns the underlying [`ExportedProgram`] IR.
    #[must_use]
    pub const fn program(&self) -> &ExportedProgram {
        &self.program
    }

    /// Toggles training vs eval mode (governs `aten.dropout`).
    pub fn set_training(&self, training: bool) {
        self.training.store(training, Ordering::Relaxed);
    }

    /// Saves all live parameters and buffers back to a standard `.safetensors` checkpoint using
    /// their original PyTorch Safetensors keys.
    ///
    /// # Errors
    /// Propagates Safetensors export errors.
    pub fn save_weights(&self, path: &Path) -> Result<()> {
        let mut map: BTreeMap<String, Tensor<B>> = BTreeMap::new();
        for p in &self.program.params {
            if let Some(param) = self.params.get(&p.name) {
                map.insert(p.key().to_owned(), param.data());
            }
        }
        for b in &self.program.buffers {
            if let Some(buf) = self.buffers.get(&b.name) {
                map.insert(b.key().to_owned(), buf.clone());
            }
        }
        let pairs: Vec<(&str, &Tensor<B>)> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_safetensors(path, &pairs)?;
        Ok(())
    }

    /// Executes the imported ATen Core IR graph forward with full autograd tape recording,
    /// returning the declared output [`Variable`]s in order.
    ///
    /// - `inputs`: floating-point differentiable [`Variable`] inputs keyed by declared input name.
    /// - `int_inputs`: integer `I32` index inputs (e.g. token IDs for `aten.embedding`).
    ///
    /// # Errors
    /// Propagates missing-input, shape, or autograd execution errors.
    pub fn forward(
        &self,
        inputs: &BTreeMap<String, Variable<B>>,
        int_inputs: &BTreeMap<String, Tensor<B>>,
    ) -> Result<Vec<Variable<B>>> {
        let mut env: HashMap<String, Variable<B>> = HashMap::new();
        for inp in &self.program.inputs {
            if inp.dtype == "i32" || inp.dtype == "i64" || inp.dtype == "int64" {
                if !int_inputs.contains_key(&inp.name) && !inputs.contains_key(&inp.name) {
                    return Err(ImportError::MissingTensor(inp.name.clone()));
                }
                if let Some(v) = inputs.get(&inp.name) {
                    env.insert(inp.name.clone(), v.clone());
                }
            } else {
                let v = inputs
                    .get(&inp.name)
                    .ok_or_else(|| ImportError::MissingTensor(inp.name.clone()))?;
                env.insert(inp.name.clone(), v.clone());
            }
        }
        for (name, p) in &self.params {
            env.insert(name.clone(), p.var());
        }
        for (name, buf) in &self.buffers {
            env.insert(name.clone(), Variable::constant(buf.clone()));
        }

        let is_train = self.training.load(Ordering::Relaxed);
        for node in &self.program.nodes {
            let out = eval_aten_node(node, &env, int_inputs, is_train)?;
            env.insert(node.name.clone(), out);
        }

        let mut outs = Vec::with_capacity(self.program.outputs.len());
        for out_name in &self.program.outputs {
            let v = env
                .get(out_name)
                .ok_or_else(|| ImportError::MissingTensor(out_name.clone()))?;
            outs.push(v.clone());
        }
        Ok(outs)
    }

    /// Convenience helper when the imported graph has a single float input and single output.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward_single(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let inp = self
            .program
            .inputs
            .first()
            .ok_or_else(|| ImportError::InvalidSchema("program has no inputs".to_owned()))?;
        let mut inputs = BTreeMap::new();
        inputs.insert(inp.name.clone(), x.clone());
        let outs = self.forward(&inputs, &BTreeMap::new())?;
        outs.into_iter()
            .next()
            .ok_or_else(|| ImportError::InvalidSchema("program has no outputs".to_owned()))
    }
}

impl<B: PrimBackend> Module<B> for ImportedModule<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        for (k, p) in &self.params {
            out.insert(join_prefix(prefix, k), p.clone());
        }
    }

    fn named_buffers(&self, prefix: &str, out: &mut BTreeMap<String, Tensor<B>>) {
        for (k, b) in &self.buffers {
            out.insert(join_prefix(prefix, k), b.clone());
        }
    }
}

// ================================================================================================
// ATen Core IR Node Evaluator
// ================================================================================================

fn get_var<'a, B: PrimBackend>(
    node: &ExportedNode,
    idx: usize,
    env: &'a HashMap<String, Variable<B>>,
) -> Result<&'a Variable<B>> {
    match node.args.get(idx) {
        Some(NodeArg::Node(name)) => env
            .get(name)
            .ok_or_else(|| ImportError::MissingTensor(name.clone())),
        _ => Err(ImportError::InvalidSchema(format!(
            "node '{}' ({}) expects node arg at index {idx}",
            node.name, node.op
        ))),
    }
}

fn get_opt_var<'a, B: PrimBackend>(
    node: &ExportedNode,
    idx: usize,
    env: &'a HashMap<String, Variable<B>>,
) -> Result<Option<&'a Variable<B>>> {
    match node.args.get(idx) {
        None | Some(NodeArg::None) => Ok(None),
        Some(NodeArg::Node(name)) => Ok(Some(
            env.get(name)
                .ok_or_else(|| ImportError::MissingTensor(name.clone()))?,
        )),
        _ => Err(ImportError::InvalidSchema(format!(
            "node '{}' ({}) expects optional node arg at index {idx}",
            node.name, node.op
        ))),
    }
}

fn get_int_arg_or_attr(node: &ExportedNode, idx: usize, attr: &str, default: i64) -> i64 {
    if let Some(NodeArg::Int(v)) = node.args.get(idx) {
        return *v;
    }
    if let Some(AttrValue::Int(v)) = node.attrs.get(attr) {
        return *v;
    }
    default
}

fn get_float_arg_or_attr(node: &ExportedNode, idx: usize, attr: &str, default: f32) -> f32 {
    if let Some(NodeArg::Float(v)) = node.args.get(idx) {
        return *v as f32;
    }
    if let Some(NodeArg::Int(v)) = node.args.get(idx) {
        return *v as f32;
    }
    match node.attrs.get(attr) {
        Some(AttrValue::Float(v)) => *v as f32,
        Some(AttrValue::Int(v)) => *v as f32,
        _ => default,
    }
}

fn get_bool_arg_or_attr(node: &ExportedNode, idx: usize, attr: &str, default: bool) -> bool {
    if let Some(NodeArg::Bool(v)) = node.args.get(idx) {
        return *v;
    }
    if let Some(AttrValue::Bool(v)) = node.attrs.get(attr) {
        return *v;
    }
    default
}

fn get_int_list_arg_or_attr(node: &ExportedNode, idx: usize, attr: &str) -> Option<Vec<i64>> {
    if let Some(NodeArg::IntList(v)) = node.args.get(idx) {
        return Some(v.clone());
    }
    if let Some(AttrValue::IntList(v)) = node.attrs.get(attr) {
        return Some(v.clone());
    }
    None
}

fn pair_usize(list: Option<Vec<i64>>, default: (usize, usize)) -> (usize, usize) {
    match list {
        Some(v) if v.len() >= 2 => (v[0].max(0) as usize, v[1].max(0) as usize),
        Some(v) if v.len() == 1 => {
            let x = v[0].max(0) as usize;
            (x, x)
        }
        _ => default,
    }
}

fn single_usize(list: Option<Vec<i64>>, attr_int: Option<i64>, default: usize) -> usize {
    if let Some(v) = list
        && let Some(&x) = v.first()
    {
        return x.max(0) as usize;
    }
    if let Some(x) = attr_int {
        return x.max(0) as usize;
    }
    default
}

fn resolve_reshape(total_numel: usize, spec: &[i64]) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(spec.len());
    let mut neg_pos: Option<usize> = None;
    let mut known_prod: usize = 1;
    for (i, &d) in spec.iter().enumerate() {
        if d == -1 {
            if neg_pos.is_some() {
                return Err(ImportError::InvalidSchema(
                    "reshape allows at most one -1 dimension".to_owned(),
                ));
            }
            neg_pos = Some(i);
            out.push(1);
        } else if d < 0 {
            return Err(ImportError::InvalidSchema(format!(
                "invalid negative reshape dim {d}"
            )));
        } else {
            let u = d as usize;
            known_prod = known_prod.saturating_mul(u);
            out.push(u);
        }
    }
    if let Some(pos) = neg_pos {
        if known_prod == 0 || !total_numel.is_multiple_of(known_prod) {
            return Err(ImportError::InvalidSchema(format!(
                "cannot infer -1 dim for numel={total_numel} with spec={spec:?}"
            )));
        }
        out[pos] = total_numel / known_prod;
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
fn eval_aten_node<B: PrimBackend>(
    node: &ExportedNode,
    env: &HashMap<String, Variable<B>>,
    int_inputs: &BTreeMap<String, Tensor<B>>,
    is_train: bool,
) -> Result<Variable<B>> {
    let op = normalize_aten_op(&node.op);
    let out = match op.as_str() {
        // ---- Elementwise binary / scalar ops ----
        "aten.add" => {
            let a = get_var(node, 0, env)?;
            match node.args.get(1) {
                Some(NodeArg::Float(s)) => a.add_scalar(*s as f32)?,
                Some(NodeArg::Int(s)) => a.add_scalar(*s as f32)?,
                _ => a.add(get_var(node, 1, env)?)?,
            }
        }
        "aten.sub" => {
            let a = get_var(node, 0, env)?;
            match node.args.get(1) {
                Some(NodeArg::Float(s)) => a.sub_scalar(*s as f32)?,
                Some(NodeArg::Int(s)) => a.sub_scalar(*s as f32)?,
                _ => a.sub(get_var(node, 1, env)?)?,
            }
        }
        "aten.mul" => {
            let a = get_var(node, 0, env)?;
            match node.args.get(1) {
                Some(NodeArg::Float(s)) => a.mul_scalar(*s as f32)?,
                Some(NodeArg::Int(s)) => a.mul_scalar(*s as f32)?,
                _ => a.mul(get_var(node, 1, env)?)?,
            }
        }
        "aten.div" => {
            let a = get_var(node, 0, env)?;
            match node.args.get(1) {
                Some(NodeArg::Float(s)) => a.div_scalar(*s as f32)?,
                Some(NodeArg::Int(s)) => a.div_scalar(*s as f32)?,
                _ => a.div(get_var(node, 1, env)?)?,
            }
        }
        // ---- Elementwise unary / activations ----
        "aten.neg" => get_var(node, 0, env)?.neg()?,
        "aten.abs" => get_var(node, 0, env)?.abs()?,
        "aten.exp" => get_var(node, 0, env)?.exp()?,
        "aten.log" => get_var(node, 0, env)?.log()?,
        "aten.sqrt" => get_var(node, 0, env)?.sqrt()?,
        "aten.rsqrt" => get_var(node, 0, env)?.rsqrt()?,
        "aten.pow" => {
            let a = get_var(node, 0, env)?;
            let exp = get_float_arg_or_attr(node, 1, "exponent", 2.0);
            a.pow_scalar(exp)?
        }
        "aten.relu" => get_var(node, 0, env)?.relu()?,
        "aten.leaky_relu" => {
            let slope = get_float_arg_or_attr(node, 1, "negativeSlope", 0.01);
            get_var(node, 0, env)?.leaky_relu(slope)?
        }
        "aten.gelu" => get_var(node, 0, env)?.gelu()?,
        "aten.silu" => get_var(node, 0, env)?.silu()?,
        "aten.tanh" => get_var(node, 0, env)?.tanh()?,
        "aten.sigmoid" => get_var(node, 0, env)?.sigmoid()?,
        "aten.softplus" => get_var(node, 0, env)?.softplus()?,
        // ---- Linear algebra ----
        "aten.mm" | "aten.bmm" => get_var(node, 0, env)?.matmul(get_var(node, 1, env)?)?,
        "aten.addmm" => {
            let bias = get_var(node, 0, env)?;
            let a = get_var(node, 1, env)?;
            let b = get_var(node, 2, env)?;
            a.matmul(b)?.add(bias)?
        }
        "aten.linear" => {
            let x = get_var(node, 0, env)?;
            let w = get_var(node, 1, env)?;
            let bias = get_opt_var(node, 2, env)?;
            x.linear(w, bias)?
        }
        // ---- Softmax / Norms / Dropout / Attention ----
        "aten.softmax" => {
            let dim = get_int_arg_or_attr(node, 1, "dim", -1) as i32;
            get_var(node, 0, env)?.softmax(dim)?
        }
        "aten.log_softmax" => {
            let dim = get_int_arg_or_attr(node, 1, "dim", -1) as i32;
            get_var(node, 0, env)?.log_softmax(dim)?
        }
        "aten.layer_norm" => {
            let x = get_var(node, 0, env)?;
            let w = get_opt_var(node, 1, env)?;
            let b = get_opt_var(node, 2, env)?;
            let eps = get_float_arg_or_attr(node, 3, "eps", 1e-5);
            layer_norm(x, w, b, eps)?
        }
        "aten.rms_norm" => {
            let x = get_var(node, 0, env)?;
            let w = get_opt_var(node, 1, env)?;
            let eps = get_float_arg_or_attr(node, 2, "eps", 1e-5);
            rms_norm(x, w, eps)?
        }
        "aten.dropout" => {
            let x = get_var(node, 0, env)?;
            let p = get_float_arg_or_attr(node, 1, "p", 0.0);
            x.dropout(p, is_train)?
        }
        "aten.scaled_dot_product_attention" => {
            let q = get_var(node, 0, env)?;
            let k = get_var(node, 1, env)?;
            let v = get_var(node, 2, env)?;
            let bias = get_opt_var(node, 3, env)?;
            let is_causal = get_bool_arg_or_attr(node, 4, "isCausal", false);
            sdpa_general(q, k, v, bias, is_causal, None)?
        }
        // ---- Convolutions & Pooling ----
        "aten.conv1d" => {
            let x = get_var(node, 0, env)?;
            let w = get_var(node, 1, env)?;
            let b = get_opt_var(node, 2, env)?;
            let stride = single_usize(
                get_int_list_arg_or_attr(node, 3, "stride"),
                match node.attrs.get("stride") {
                    Some(AttrValue::Int(v)) => Some(*v),
                    _ => None,
                },
                1,
            );
            let padding = single_usize(
                get_int_list_arg_or_attr(node, 4, "padding"),
                match node.attrs.get("padding") {
                    Some(AttrValue::Int(v)) => Some(*v),
                    _ => None,
                },
                0,
            );
            let dilation = single_usize(
                get_int_list_arg_or_attr(node, 5, "dilation"),
                match node.attrs.get("dilation") {
                    Some(AttrValue::Int(v)) => Some(*v),
                    _ => None,
                },
                1,
            );
            let groups = get_int_arg_or_attr(node, 6, "groups", 1).max(1) as usize;
            conv1d(
                x,
                w,
                b,
                Conv1dConfig {
                    stride,
                    padding,
                    dilation,
                    groups,
                },
            )?
        }
        "aten.conv2d" => {
            let x = get_var(node, 0, env)?;
            let w = get_var(node, 1, env)?;
            let b = get_opt_var(node, 2, env)?;
            let stride = pair_usize(get_int_list_arg_or_attr(node, 3, "stride"), (1, 1));
            let padding = pair_usize(get_int_list_arg_or_attr(node, 4, "padding"), (0, 0));
            let dilation = pair_usize(get_int_list_arg_or_attr(node, 5, "dilation"), (1, 1));
            let groups = get_int_arg_or_attr(node, 6, "groups", 1).max(1) as usize;
            conv2d(
                x,
                w,
                b,
                Conv2dConfig {
                    stride,
                    padding,
                    dilation,
                    groups,
                },
            )?
        }
        "aten.max_pool2d" => {
            let x = get_var(node, 0, env)?;
            let kernel = pair_usize(get_int_list_arg_or_attr(node, 1, "kernelSize"), (2, 2));
            let stride = pair_usize(get_int_list_arg_or_attr(node, 2, "stride"), kernel);
            let padding = pair_usize(get_int_list_arg_or_attr(node, 3, "padding"), (0, 0));
            max_pool2d(x, kernel, stride, padding)?
        }
        "aten.avg_pool2d" => {
            let x = get_var(node, 0, env)?;
            let kernel = pair_usize(get_int_list_arg_or_attr(node, 1, "kernelSize"), (2, 2));
            let stride = pair_usize(get_int_list_arg_or_attr(node, 2, "stride"), kernel);
            let padding = pair_usize(get_int_list_arg_or_attr(node, 3, "padding"), (0, 0));
            avg_pool2d(x, kernel, stride, padding)?
        }
        "aten.adaptive_avg_pool2d" => {
            let x = get_var(node, 0, env)?;
            let out_hw = pair_usize(get_int_list_arg_or_attr(node, 1, "outputSize"), (1, 1));
            adaptive_avg_pool2d(x, out_hw)?
        }
        // ---- Shape & Structural ops ----
        "aten.reshape" | "aten.view" => {
            let x = get_var(node, 0, env)?;
            let spec = get_int_list_arg_or_attr(node, 1, "shape").ok_or_else(|| {
                ImportError::InvalidSchema(format!("node '{}' missing target shape", node.name))
            })?;
            let target = resolve_reshape(x.numel(), &spec)?;
            x.reshape(target)?
        }
        "aten.transpose" => {
            let x = get_var(node, 0, env)?;
            let d0 = get_int_arg_or_attr(node, 1, "dim0", -2) as i32;
            let d1 = get_int_arg_or_attr(node, 2, "dim1", -1) as i32;
            x.transpose(d0, d1)?
        }
        "aten.permute" => {
            let x = get_var(node, 0, env)?;
            let order: Vec<usize> = get_int_list_arg_or_attr(node, 1, "dims")
                .ok_or_else(|| {
                    ImportError::InvalidSchema(format!("node '{}' missing permute dims", node.name))
                })?
                .into_iter()
                .map(|d| d.max(0) as usize)
                .collect();
            x.permute(&order)?
        }
        "aten.unsqueeze" => {
            let x = get_var(node, 0, env)?;
            let dim = get_int_arg_or_attr(node, 1, "dim", 0) as i32;
            x.unsqueeze(dim)?
        }
        "aten.squeeze" => {
            let x = get_var(node, 0, env)?;
            let dim = match node.args.get(1) {
                Some(NodeArg::Int(d)) => Some(*d as i32),
                _ => match node.attrs.get("dim") {
                    Some(AttrValue::Int(d)) => Some(*d as i32),
                    _ => None,
                },
            };
            x.squeeze(dim)?
        }
        "aten.narrow" => {
            let x = get_var(node, 0, env)?;
            let dim = get_int_arg_or_attr(node, 1, "dim", 0) as i32;
            let start = get_int_arg_or_attr(node, 2, "start", 0).max(0) as usize;
            let len = get_int_arg_or_attr(node, 3, "length", 1).max(0) as usize;
            x.narrow(dim, start, len)?
        }
        "aten.cat" => {
            let names = match node.args.first() {
                Some(NodeArg::NodeList(l)) => l,
                _ => {
                    return Err(ImportError::InvalidSchema(format!(
                        "aten.cat '{}' requires NodeList arg[0]",
                        node.name
                    )));
                }
            };
            let dim = get_int_arg_or_attr(node, 1, "dim", 0) as i32;
            let mut vars = Vec::with_capacity(names.len());
            for n in names {
                vars.push(
                    env.get(n)
                        .ok_or_else(|| ImportError::MissingTensor(n.clone()))?,
                );
            }
            Variable::cat(&vars, dim)?
        }
        // ---- Reductions & Embedding ----
        "aten.sum" => {
            let x = get_var(node, 0, env)?;
            let keepdim = get_bool_arg_or_attr(node, 2, "keepdim", false);
            match node.args.get(1) {
                Some(NodeArg::Int(d)) => x.sum_dim(*d as i32, keepdim)?,
                Some(NodeArg::IntList(ds)) if !ds.is_empty() => {
                    let mut cur = x.clone();
                    for &d in ds {
                        cur = cur.sum_dim(d as i32, keepdim)?;
                    }
                    cur
                }
                _ => match node.attrs.get("dim") {
                    Some(AttrValue::Int(d)) => x.sum_dim(*d as i32, keepdim)?,
                    _ => x.sum_all()?,
                },
            }
        }
        "aten.mean" => {
            let x = get_var(node, 0, env)?;
            let keepdim = get_bool_arg_or_attr(node, 2, "keepdim", false);
            match node.args.get(1) {
                Some(NodeArg::Int(d)) => x.mean_dim(*d as i32, keepdim)?,
                Some(NodeArg::IntList(ds)) if !ds.is_empty() => {
                    let mut cur = x.clone();
                    for &d in ds {
                        cur = cur.mean_dim(d as i32, keepdim)?;
                    }
                    cur
                }
                _ => match node.attrs.get("dim") {
                    Some(AttrValue::Int(d)) => x.mean_dim(*d as i32, keepdim)?,
                    _ => x.mean_all()?,
                },
            }
        }
        "aten.embedding" => {
            let weight = get_var(node, 0, env)?;
            if weight.dims().len() != 2 {
                return Err(ImportError::InvalidSchema(format!(
                    "aten.embedding '{}' expects 2D weight [V, D], got {:?}",
                    node.name,
                    weight.dims()
                )));
            }
            let idx_name = match node.args.get(1) {
                Some(NodeArg::Node(n)) => n,
                _ => {
                    return Err(ImportError::InvalidSchema(format!(
                        "aten.embedding '{}' expects index input node at arg[1]",
                        node.name
                    )));
                }
            };
            let idx_t = int_inputs
                .get(idx_name)
                .ok_or_else(|| ImportError::MissingTensor(idx_name.clone()))?;
            let flat = idx_t.reshape([idx_t.numel()])?;
            let looked = weight.index_select(0, &flat)?;
            let mut out_dims = idx_t.dims().to_vec();
            out_dims.push(weight.dims()[1]);
            looked.reshape(out_dims)?
        }
        _ => return Err(ImportError::UnsupportedOp(node.op.clone())),
    };
    Ok(out)
}
