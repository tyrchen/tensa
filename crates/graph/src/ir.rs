//! Shape-polymorphic Lazy IR DAG for `tensa-graph` (`clade:DES-497`, M2-PR1).
//!
//! Nodes encode operation topology and dtypes WITHOUT baking concrete tensor dimensions into the
//! structural cache key, so dynamic batch/sequence lengths reuse compiled GPU kernels with zero
//! recompilation latency.
#![forbid(unsafe_code)]

use tensa_core::DType;

/// Dense index identifying a node inside a [`Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

/// Elementwise unary op supported inside fused JIT kernels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GraphUnaryOp {
    /// `-x`
    Neg,
    /// `|x|`
    Abs,
    /// `exp(x)`
    Exp,
    /// `ln(x)`
    Log,
    /// `sqrt(x)`
    Sqrt,
    /// `1 / sqrt(x)`
    Rsqrt,
    /// `sin(x)`
    Sin,
    /// `cos(x)`
    Cos,
    /// `tanh(x)`
    Tanh,
    /// `sigmoid(x)`
    Sigmoid,
    /// `x * sigmoid(x)`
    Silu,
    /// Tanh-approximation GeLU
    Gelu,
    /// `max(x, 0)`
    Relu,
    /// `ln(1 + exp(x))`
    Softplus,
    /// `1 / x`
    Recip,
    /// `x * x`
    Square,
    /// `clamp(x, min, max)`
    Clamp {
        /// Lower bound.
        min: f32,
        /// Upper bound.
        max: f32,
    },
    /// `x * scale + bias`
    Affine {
        /// Multiplicative scale.
        scale: f32,
        /// Additive bias.
        bias: f32,
    },
}

/// Elementwise binary op supported inside fused JIT kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphBinaryOp {
    /// `a + b`
    Add,
    /// `a - b`
    Sub,
    /// `a * b`
    Mul,
    /// `a / b`
    Div,
    /// `max(a, b)`
    Max,
    /// `min(a, b)`
    Min,
}

/// Last-axis reduction op fusable with any preceding elementwise producer chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphReduceOp {
    /// Sum across the last axis.
    Sum,
    /// Mean across the last axis.
    Mean,
    /// Maximum across the last axis.
    Max,
    /// Numerically stable `log(sum(exp(x)))` across the last axis.
    LogSumExp,
}

/// Operation kind for an IR [`Node`].
#[derive(Debug, Clone, PartialEq)]
pub enum OpKind {
    /// External graph input tensor slot `index`.
    Input {
        /// Position in the runtime `inputs: &[&Tensor<B>]` slice.
        index: usize,
    },
    /// Broadcast scalar constant.
    Constant {
        /// Constant float value.
        value: f32,
    },
    /// Elementwise unary op.
    Unary {
        /// Unary opcode.
        op: GraphUnaryOp,
        /// Input node.
        input: NodeId,
    },
    /// Elementwise binary op (same-shape inputs inside fused kernels).
    Binary {
        /// Binary opcode.
        op: GraphBinaryOp,
        /// Left-hand input.
        lhs: NodeId,
        /// Right-hand input.
        rhs: NodeId,
    },
    /// Elementwise ternary `where(cond != 0, a, b)`.
    Where {
        /// Condition input.
        cond: NodeId,
        /// Value when `cond != 0`.
        a: NodeId,
        /// Value when `cond == 0`.
        b: NodeId,
    },
    /// Last-axis reduction (`[..., cols] -> [...]` or `[..., 1]` if `keepdim`).
    ReduceLast {
        /// Reduction kind.
        op: GraphReduceOp,
        /// Input node.
        input: NodeId,
        /// Preserve trailing size-1 axis.
        keepdim: bool,
    },
    /// Last-axis `softmax` or `log_softmax`.
    SoftmaxLast {
        /// Input node.
        input: NodeId,
        /// `true` for `log_softmax`, `false` for `softmax`.
        log_mode: bool,
    },
    /// Matrix multiplication (`op(lhs) @ op(rhs)`), executed via AMX / `cuBLASLt` / tiled BMM.
    Matmul {
        /// Left matrix.
        lhs: NodeId,
        /// Right matrix.
        rhs: NodeId,
        /// Transpose last two axes of `lhs`.
        trans_a: bool,
        /// Transpose last two axes of `rhs`.
        trans_b: bool,
    },
}

impl OpKind {
    /// Returns `true` if this op is purely elementwise (fusable into a single thread-per-element
    /// kernel or into the prologue of a row reduction).
    #[must_use]
    pub const fn is_elementwise(&self) -> bool {
        matches!(
            self,
            Self::Constant { .. } | Self::Unary { .. } | Self::Binary { .. } | Self::Where { .. }
        )
    }

    /// Returns all direct [`NodeId`] dependencies of this op.
    #[must_use]
    pub fn inputs(&self) -> Vec<NodeId> {
        match *self {
            Self::Input { .. } | Self::Constant { .. } => Vec::new(),
            Self::Unary { input, .. }
            | Self::ReduceLast { input, .. }
            | Self::SoftmaxLast { input, .. } => vec![input],
            Self::Binary { lhs, rhs, .. } | Self::Matmul { lhs, rhs, .. } => vec![lhs, rhs],
            Self::Where { cond, a, b } => vec![cond, a, b],
        }
    }
}

/// Single SSA node inside a [`Graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// Dense node ID.
    pub id: NodeId,
    /// Operation semantics.
    pub op: OpKind,
    /// Logical element dtype.
    pub dtype: DType,
}

/// Immutable, topologically sorted lazy IR DAG.
#[derive(Debug, Clone)]
pub struct Graph {
    nodes: Vec<Node>,
    num_inputs: usize,
    outputs: Vec<NodeId>,
}

impl Graph {
    /// Returns all IR nodes in topological order.
    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Number of external input tensor slots.
    #[must_use]
    pub const fn num_inputs(&self) -> usize {
        self.num_inputs
    }

    /// Output [`NodeId`]s produced by this graph.
    #[must_use]
    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }

    /// Looks up a node by [`NodeId`].
    #[must_use]
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id.0)
    }

    /// Computes a shape-independent 256-bit `blake3` structural hash of this graph.
    #[must_use]
    pub fn structural_hash(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(&(self.num_inputs as u64).to_le_bytes());
        for node in &self.nodes {
            hash_node(&mut h, node);
        }
        for out in &self.outputs {
            h.update(&(out.0 as u64).to_le_bytes());
        }
        h.finalize().to_hex().to_string()
    }
}

pub(crate) fn hash_node(h: &mut blake3::Hasher, node: &Node) {
    h.update(&(node.id.0 as u64).to_le_bytes());
    h.update(&[dtype_tag(node.dtype)]);
    match node.op {
        OpKind::Input { index } => {
            h.update(&[1]);
            h.update(&(index as u64).to_le_bytes());
        }
        OpKind::Constant { value } => {
            h.update(&[2]);
            h.update(&value.to_bits().to_le_bytes());
        }
        OpKind::Unary { op, input } => {
            h.update(&[3]);
            hash_unary(h, op);
            h.update(&(input.0 as u64).to_le_bytes());
        }
        OpKind::Binary { op, lhs, rhs } => {
            h.update(&[4, op as u8]);
            h.update(&(lhs.0 as u64).to_le_bytes());
            h.update(&(rhs.0 as u64).to_le_bytes());
        }
        OpKind::Where { cond, a, b } => {
            h.update(&[5]);
            h.update(&(cond.0 as u64).to_le_bytes());
            h.update(&(a.0 as u64).to_le_bytes());
            h.update(&(b.0 as u64).to_le_bytes());
        }
        OpKind::ReduceLast { op, input, keepdim } => {
            h.update(&[6, op as u8, u8::from(keepdim)]);
            h.update(&(input.0 as u64).to_le_bytes());
        }
        OpKind::SoftmaxLast { input, log_mode } => {
            h.update(&[7, u8::from(log_mode)]);
            h.update(&(input.0 as u64).to_le_bytes());
        }
        OpKind::Matmul {
            lhs,
            rhs,
            trans_a,
            trans_b,
        } => {
            h.update(&[8, u8::from(trans_a), u8::from(trans_b)]);
            h.update(&(lhs.0 as u64).to_le_bytes());
            h.update(&(rhs.0 as u64).to_le_bytes());
        }
    }
}

fn hash_unary(h: &mut blake3::Hasher, op: GraphUnaryOp) {
    match op {
        GraphUnaryOp::Neg => h.update(&[0]),
        GraphUnaryOp::Abs => h.update(&[1]),
        GraphUnaryOp::Exp => h.update(&[2]),
        GraphUnaryOp::Log => h.update(&[3]),
        GraphUnaryOp::Sqrt => h.update(&[4]),
        GraphUnaryOp::Rsqrt => h.update(&[5]),
        GraphUnaryOp::Sin => h.update(&[6]),
        GraphUnaryOp::Cos => h.update(&[7]),
        GraphUnaryOp::Tanh => h.update(&[8]),
        GraphUnaryOp::Sigmoid => h.update(&[9]),
        GraphUnaryOp::Silu => h.update(&[10]),
        GraphUnaryOp::Gelu => h.update(&[11]),
        GraphUnaryOp::Relu => h.update(&[12]),
        GraphUnaryOp::Softplus => h.update(&[13]),
        GraphUnaryOp::Recip => h.update(&[14]),
        GraphUnaryOp::Square => h.update(&[15]),
        GraphUnaryOp::Clamp { min, max } => {
            h.update(&[16]);
            h.update(&min.to_bits().to_le_bytes());
            h.update(&max.to_bits().to_le_bytes())
        }
        GraphUnaryOp::Affine { scale, bias } => {
            h.update(&[17]);
            h.update(&scale.to_bits().to_le_bytes());
            h.update(&bias.to_bits().to_le_bytes())
        }
    };
}

const fn dtype_tag(dt: DType) -> u8 {
    match dt {
        DType::F32 => 0,
        DType::BF16 => 1,
        DType::F16 => 2,
        DType::F64 => 3,
        _ => 255,
    }
}

/// Ergonomic builder for constructing SSA [`Graph`] DAGs.
#[derive(Debug, Default)]
pub struct GraphBuilder {
    nodes: Vec<Node>,
    num_inputs: usize,
}

impl GraphBuilder {
    /// Creates an empty [`GraphBuilder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn push(&mut self, op: OpKind, dtype: DType) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node { id, op, dtype });
        id
    }

    /// Declares a graph input tensor slot.
    pub fn input(&mut self, dtype: DType) -> NodeId {
        let index = self.num_inputs;
        self.num_inputs += 1;
        self.push(OpKind::Input { index }, dtype)
    }

    /// Emits a scalar constant node.
    pub fn constant(&mut self, value: f32) -> NodeId {
        self.push(OpKind::Constant { value }, DType::F32)
    }

    /// Emits a unary elementwise node.
    pub fn unary(&mut self, op: GraphUnaryOp, input: NodeId) -> NodeId {
        let dt = self.nodes[input.0].dtype;
        self.push(OpKind::Unary { op, input }, dt)
    }

    /// Emits a binary elementwise node.
    pub fn binary(&mut self, op: GraphBinaryOp, lhs: NodeId, rhs: NodeId) -> NodeId {
        let dt = self.nodes[lhs.0].dtype;
        self.push(OpKind::Binary { op, lhs, rhs }, dt)
    }

    /// Emits a ternary `where` node.
    pub fn where_cond(&mut self, cond: NodeId, a: NodeId, b: NodeId) -> NodeId {
        let dt = self.nodes[a.0].dtype;
        self.push(OpKind::Where { cond, a, b }, dt)
    }

    /// Emits a last-axis reduction node.
    pub fn reduce_last(&mut self, op: GraphReduceOp, input: NodeId, keepdim: bool) -> NodeId {
        let dt = self.nodes[input.0].dtype;
        self.push(OpKind::ReduceLast { op, input, keepdim }, dt)
    }

    /// Emits a last-axis `softmax` or `log_softmax` node.
    pub fn softmax_last(&mut self, input: NodeId, log_mode: bool) -> NodeId {
        let dt = self.nodes[input.0].dtype;
        self.push(OpKind::SoftmaxLast { input, log_mode }, dt)
    }

    /// Emits a matrix multiplication node.
    pub fn matmul(&mut self, lhs: NodeId, rhs: NodeId, trans_a: bool, trans_b: bool) -> NodeId {
        let dt = self.nodes[lhs.0].dtype;
        self.push(
            OpKind::Matmul {
                lhs,
                rhs,
                trans_a,
                trans_b,
            },
            dt,
        )
    }

    // Convenience shorthand builders

    /// `a + b`
    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.binary(GraphBinaryOp::Add, a, b)
    }
    /// `a - b`
    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.binary(GraphBinaryOp::Sub, a, b)
    }
    /// `a * b`
    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.binary(GraphBinaryOp::Mul, a, b)
    }
    /// `a / b`
    pub fn div(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.binary(GraphBinaryOp::Div, a, b)
    }
    /// `silu(x)`
    pub fn silu(&mut self, x: NodeId) -> NodeId {
        self.unary(GraphUnaryOp::Silu, x)
    }
    /// `gelu(x)`
    pub fn gelu(&mut self, x: NodeId) -> NodeId {
        self.unary(GraphUnaryOp::Gelu, x)
    }
    /// `relu(x)`
    pub fn relu(&mut self, x: NodeId) -> NodeId {
        self.unary(GraphUnaryOp::Relu, x)
    }
    /// `tanh(x)`
    pub fn tanh(&mut self, x: NodeId) -> NodeId {
        self.unary(GraphUnaryOp::Tanh, x)
    }
    /// `sigmoid(x)`
    pub fn sigmoid(&mut self, x: NodeId) -> NodeId {
        self.unary(GraphUnaryOp::Sigmoid, x)
    }
    /// `x * scale + bias`
    pub fn affine(&mut self, x: NodeId, scale: f32, bias: f32) -> NodeId {
        self.unary(GraphUnaryOp::Affine { scale, bias }, x)
    }
    /// `x * x`
    pub fn square(&mut self, x: NodeId) -> NodeId {
        self.unary(GraphUnaryOp::Square, x)
    }

    /// Finalizes the [`Graph`] with the requested output [`NodeId`]s.
    #[must_use]
    pub fn finish(self, outputs: Vec<NodeId>) -> Graph {
        Graph {
            nodes: self.nodes,
            num_inputs: self.num_inputs,
            outputs,
        }
    }
}
