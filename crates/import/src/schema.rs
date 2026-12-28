//! PyTorch `torch.export` (FX / ATen Core IR) JSON interchange schema (`clade:DES-497`, M5-PR1).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
};

use serde::{Deserialize, Serialize};

use crate::error::{ImportError, Result};

/// Complete list of PyTorch ATen Core IR operators natively executable and differentiable in
/// [`crate::ImportedModule`] (`135` operators covering arithmetic, activations, norms, conv/pool,
/// attention with scale & GQA, views/indexing, reductions, and losses; `clade:PLAN-125` PR-7.2).
pub const SUPPORTED_ATEN_OPS: &[&str] = &[
    // Arithmetic & elementary math (27)
    "aten.add",
    "aten.sub",
    "aten.rsub",
    "aten.mul",
    "aten.div",
    "aten.true_divide",
    "aten.floor_divide",
    "aten.remainder",
    "aten.neg",
    "aten.abs",
    "aten.sign",
    "aten.exp",
    "aten.exp2",
    "aten.expm1",
    "aten.log",
    "aten.log2",
    "aten.log10",
    "aten.log1p",
    "aten.sqrt",
    "aten.rsqrt",
    "aten.pow",
    "aten.reciprocal",
    "aten.square",
    "aten.sin",
    "aten.cos",
    "aten.tan",
    "aten.erf",
    // Hyperbolic, rounding, clamping & comparisons (22)
    "aten.sinh",
    "aten.cosh",
    "aten.tanh",
    "aten.atan",
    "aten.floor",
    "aten.ceil",
    "aten.round",
    "aten.trunc",
    "aten.frac",
    "aten.clamp",
    "aten.clamp_min",
    "aten.clamp_max",
    "aten.maximum",
    "aten.minimum",
    "aten.where",
    "aten.masked_fill",
    "aten.eq",
    "aten.ne",
    "aten.gt",
    "aten.ge",
    "aten.lt",
    "aten.le",
    // Activations (16)
    "aten.relu",
    "aten.relu6",
    "aten.leaky_relu",
    "aten.elu",
    "aten.celu",
    "aten.selu",
    "aten.gelu",
    "aten.silu",
    "aten.sigmoid",
    "aten.hardsigmoid",
    "aten.hardswish",
    "aten.hardtanh",
    "aten.softplus",
    "aten.mish",
    "aten.glu",
    "aten.prelu",
    // Linear algebra (8)
    "aten.mm",
    "aten.bmm",
    "aten.matmul",
    "aten.addmm",
    "aten.baddbmm",
    "aten.linear",
    "aten.mv",
    "aten.outer",
    // Normalization, softmax, dropout & attention (9)
    "aten.softmax",
    "aten.log_softmax",
    "aten.layer_norm",
    "aten.rms_norm",
    "aten.batch_norm",
    "aten.group_norm",
    "aten.instance_norm",
    "aten.dropout",
    "aten.scaled_dot_product_attention",
    // Convolutions, pooling & spatial (10)
    "aten.conv1d",
    "aten.conv2d",
    "aten.conv3d",
    "aten.conv_transpose1d",
    "aten.conv_transpose2d",
    "aten.max_pool2d",
    "aten.avg_pool2d",
    "aten.adaptive_avg_pool2d",
    "aten.grid_sampler_2d",
    "aten.pad",
    // Views, structural & indexing (22)
    "aten.reshape",
    "aten.view",
    "aten.t",
    "aten.transpose",
    "aten.permute",
    "aten.unsqueeze",
    "aten.squeeze",
    "aten.narrow",
    "aten.slice",
    "aten.select",
    "aten.split",
    "aten.chunk",
    "aten.cat",
    "aten.stack",
    "aten.expand",
    "aten.repeat",
    "aten.flatten",
    "aten.contiguous",
    "aten.clone",
    "aten.detach",
    "aten.to",
    "aten.alias",
    "aten.index_select",
    "aten.gather",
    "aten.embedding",
    "aten.tril",
    "aten.triu",
    // Reductions, statistics & losses (16)
    "aten.sum",
    "aten.mean",
    "aten.prod",
    "aten.amax",
    "aten.amin",
    "aten.max",
    "aten.min",
    "aten.var",
    "aten.std",
    "aten.logsumexp",
    "aten.cumsum",
    "aten.cross_entropy_loss",
    "aten.mse_loss",
    "aten.l1_loss",
    "aten.huber_loss",
    "aten.binary_cross_entropy_with_logits",
];

/// Input tensor declaration for an [`ExportedProgram`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportedInput {
    /// Graph node name bound at forward call time.
    pub name: String,
    /// Example or static shape (used for validation / synthetic benchmarking).
    pub shape: Vec<usize>,
    /// Data type string (`"f32"`, `"bf16"`, `"f16"`, `"i32"`).
    #[serde(default = "default_f32")]
    pub dtype: String,
}

fn default_f32() -> String {
    "f32".to_owned()
}

/// Parameter or non-trainable buffer declaration referencing a key inside a Safetensors file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportedParam {
    /// Graph node name used by downstream [`ExportedNode`] arguments.
    pub name: String,
    /// Tensor key inside the accompanying `.safetensors` file (defaults to `name` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safetensors_key: Option<String>,
    /// Expected tensor shape.
    pub shape: Vec<usize>,
    /// Whether gradients are enabled by default (`true` for parameters, `false` for buffers).
    #[serde(default = "default_true")]
    pub requires_grad: bool,
}

const fn default_true() -> bool {
    true
}

impl ExportedParam {
    /// Resolves the Safetensors tensor key for this parameter/buffer.
    #[must_use]
    pub fn key(&self) -> &str {
        self.safetensors_key.as_deref().unwrap_or(&self.name)
    }
}

/// Positional argument to an [`ExportedNode`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", tag = "kind", content = "value")]
pub enum NodeArg {
    /// Reference to a previously defined input, parameter, buffer, or node output name.
    Node(String),
    /// List of node references (e.g. `aten.cat`).
    NodeList(Vec<String>),
    /// Scalar integer argument.
    Int(i64),
    /// Scalar floating-point argument.
    Float(f64),
    /// Scalar boolean argument.
    Bool(bool),
    /// Integer list (e.g. shapes, strides, padding, permutation).
    IntList(Vec<i64>),
    /// Explicit `None` / omitted optional argument.
    None,
}

/// Named keyword attribute value on an [`ExportedNode`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", untagged)]
pub enum AttrValue {
    /// Boolean attribute.
    Bool(bool),
    /// Integer attribute.
    Int(i64),
    /// Floating-point attribute.
    Float(f64),
    /// Integer list attribute.
    IntList(Vec<i64>),
    /// String attribute.
    Str(String),
}

/// One SSA operator node in an exported PyTorch ATen Core IR graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportedNode {
    /// Unique SSA output identifier produced by this node.
    pub name: String,
    /// Canonical ATen Core IR operator name (e.g. `"aten.linear"`, `"aten.conv2d"`).
    pub op: String,
    /// Positional arguments.
    #[serde(default)]
    pub args: Vec<NodeArg>,
    /// Optional keyword attributes (e.g. `eps`, `dim`, `stride`, `padding`, `isCausal`).
    #[serde(default)]
    pub attrs: BTreeMap<String, AttrValue>,
}

/// Portable JSON representation of a PyTorch `torch.export` ATen Core IR graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportedProgram {
    /// Schema format version (currently `1`).
    #[serde(default = "default_version")]
    pub format_version: u32,
    /// Human-readable model name.
    pub model_name: String,
    /// Runtime input declarations.
    #[serde(default)]
    pub inputs: Vec<ExportedInput>,
    /// Trainable parameter declarations.
    #[serde(default)]
    pub params: Vec<ExportedParam>,
    /// Non-trainable buffer declarations.
    #[serde(default)]
    pub buffers: Vec<ExportedParam>,
    /// Topologically sorted ATen Core IR operator nodes.
    #[serde(default)]
    pub nodes: Vec<ExportedNode>,
    /// Ordered list of output node names returned by `forward()`.
    pub outputs: Vec<String>,
}

const fn default_version() -> u32 {
    1
}

impl ExportedProgram {
    /// Parses and validates an [`ExportedProgram`] from a JSON string.
    ///
    /// # Errors
    /// Returns [`ImportError::Json`] or [`ImportError::InvalidSchema`].
    pub fn from_json_str(json: &str) -> Result<Self> {
        let prog: Self = serde_json::from_str(json)?;
        prog.validate()?;
        Ok(prog)
    }

    /// Loads and validates an [`ExportedProgram`] from a `.json` file on disk.
    ///
    /// # Errors
    /// Propagates I/O, JSON, or schema validation errors.
    #[allow(clippy::disallowed_methods)]
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_json_str(&content)
    }

    /// Serializes this program to pretty-printed JSON.
    ///
    /// # Errors
    /// Propagates JSON serialization errors.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Validates SSA uniqueness, topological reference order, operator support, and output names.
    ///
    /// # Errors
    /// Returns [`ImportError::InvalidSchema`] or [`ImportError::UnsupportedOp`].
    pub fn validate(&self) -> Result<()> {
        if self.format_version != 1 {
            return Err(ImportError::InvalidSchema(format!(
                "unsupported format_version={}, expected 1",
                self.format_version
            )));
        }
        if self.outputs.is_empty() {
            return Err(ImportError::InvalidSchema(
                "exported program must declare at least one output".to_owned(),
            ));
        }

        let supported: HashSet<&str> = SUPPORTED_ATEN_OPS.iter().copied().collect();
        let mut defined: HashSet<&str> = HashSet::new();

        for inp in &self.inputs {
            if !defined.insert(inp.name.as_str()) {
                return Err(ImportError::InvalidSchema(format!(
                    "duplicate input name '{}'",
                    inp.name
                )));
            }
        }
        for p in self.params.iter().chain(self.buffers.iter()) {
            if !defined.insert(p.name.as_str()) {
                return Err(ImportError::InvalidSchema(format!(
                    "duplicate param/buffer name '{}'",
                    p.name
                )));
            }
        }

        for node in &self.nodes {
            let op_norm = normalize_aten_op(&node.op);
            if !supported.contains(op_norm.as_str()) {
                return Err(ImportError::UnsupportedOp(node.op.clone()));
            }
            for arg in &node.args {
                match arg {
                    NodeArg::Node(r) => {
                        if !defined.contains(r.as_str()) {
                            return Err(ImportError::InvalidSchema(format!(
                                "node '{}' references undefined value '{r}'",
                                node.name
                            )));
                        }
                    }
                    NodeArg::NodeList(list) => {
                        for r in list {
                            if !defined.contains(r.as_str()) {
                                return Err(ImportError::InvalidSchema(format!(
                                    "node '{}' references undefined value '{r}'",
                                    node.name
                                )));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !defined.insert(node.name.as_str()) {
                return Err(ImportError::InvalidSchema(format!(
                    "duplicate node output name '{}'",
                    node.name
                )));
            }
        }

        for out in &self.outputs {
            if !defined.contains(out.as_str()) {
                return Err(ImportError::InvalidSchema(format!(
                    "output '{out}' is not defined in the graph"
                )));
            }
        }
        Ok(())
    }
}

/// Strips PyTorch overload suffixes such as `.Tensor`, `.default`, `.Scalar`, `.int`, `.out` so
/// `aten.add.Tensor` and `aten.linear.default` both canonicalize cleanly to `aten.add` /
/// `aten.linear`.
#[must_use]
pub(crate) fn normalize_aten_op(op: &str) -> String {
    let trimmed = op.trim();
    if let Some(rest) = trimmed.strip_prefix("aten.") {
        let mut parts = rest.split('.');
        let base = parts.next().unwrap_or(rest);
        let _overload = parts.next();
        if parts.next().is_some() || base.is_empty() {
            return trimmed.to_owned();
        }
        format!("aten.{base}")
    } else {
        trimmed.to_owned()
    }
}
