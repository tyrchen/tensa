//! PyTorch `torch.export` (FX / ATen Core IR) JSON interchange schema (`clade:DES-497`, M5-PR1).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
};

use serde::{Deserialize, Serialize};

use crate::error::{ImportError, Result};

/// Complete list of PyTorch ATen Core IR operators natively executable and differentiable in
/// [`crate::ImportedModule`].
pub const SUPPORTED_ATEN_OPS: &[&str] = &[
    "aten.add",
    "aten.sub",
    "aten.mul",
    "aten.div",
    "aten.neg",
    "aten.abs",
    "aten.exp",
    "aten.log",
    "aten.sqrt",
    "aten.rsqrt",
    "aten.pow",
    "aten.mm",
    "aten.bmm",
    "aten.addmm",
    "aten.linear",
    "aten.relu",
    "aten.leaky_relu",
    "aten.gelu",
    "aten.silu",
    "aten.tanh",
    "aten.sigmoid",
    "aten.softplus",
    "aten.softmax",
    "aten.log_softmax",
    "aten.layer_norm",
    "aten.rms_norm",
    "aten.conv1d",
    "aten.conv2d",
    "aten.max_pool2d",
    "aten.avg_pool2d",
    "aten.adaptive_avg_pool2d",
    "aten.reshape",
    "aten.view",
    "aten.transpose",
    "aten.permute",
    "aten.unsqueeze",
    "aten.squeeze",
    "aten.narrow",
    "aten.cat",
    "aten.sum",
    "aten.mean",
    "aten.embedding",
    "aten.dropout",
    "aten.scaled_dot_product_attention",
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
