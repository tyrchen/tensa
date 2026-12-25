//! Dead-Code Elimination (DCE) and Maximal Elementwise + Reduction Fusion Partitioner
//! (`clade:DES-497`, M2-PR1).
//!
//! Partitions an arbitrary [`Graph`] into:
//! 1. **Fused Elementwise kernels** (arbitrary depth DAG of unary/binary/where/constant ops
//!    collapsed into 1 GPU/CPU pass with zero intermediate HBM writes).
//! 2. **Fused Elementwise + Row-Reduction kernels** (an entire elementwise producer subgraph fused
//!    directly into a single SIMD/warp row reduction pass — e.g. `sum((x - y)^2)`, `mean(silu(a) *
//!    b)`, `logsumexp(x * scale + bias)`).
//! 3. **Dense Matrix / Softmax stages** (`Matmul`, `SoftmaxLast`) dispatched via hardware AMX /
//!    `cuBLASLt` / tiled GPU kernels.
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use crate::ir::{Graph, GraphReduceOp, Node, NodeId, OpKind, hash_node};

/// Maximum external buffer bindings allowed in a single fused GPU kernel (Metal supports >= 31
/// buffer slots; capping at 14 inputs leaves room for output + uniform slots on all GPUs).
pub const MAX_FUSED_INPUTS: usize = 14;

/// Execution flavor of a compiled fused kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FusedKernelKind {
    /// Pure 1-to-1 elementwise DAG over `count` elements.
    Elementwise,
    /// Producer elementwise DAG fused directly into a last-axis row reduction `[rows, cols] ->
    /// [rows]` (or `[rows, 1]` if `keepdim`).
    ElementwiseReduceLast {
        /// Reduction operator applied across `cols`.
        op: GraphReduceOp,
        /// Preserve trailing size-1 axis on output shape.
        keepdim: bool,
    },
}

/// Complete specification of one fused kernel ready for Metal MSL / CUDA NVRTC / CPU codegen.
#[derive(Debug, Clone)]
pub struct FusedKernelSpec {
    /// Deterministic shape-independent 256-bit `blake3` cache key (hex).
    pub cache_key: String,
    /// Kernel flavor (`Elementwise` or `ElementwiseReduceLast`).
    pub kind: FusedKernelKind,
    /// External [`NodeId`]s bound as kernel input buffers `in0..inK`.
    pub external_inputs: Vec<NodeId>,
    /// Internal elementwise SSA nodes in topological order (ending at the elementwise root whose
    /// value is either written out or fed into the row reduction).
    pub body_nodes: Vec<Node>,
    /// Graph [`NodeId`] produced by this fused kernel.
    pub output_node: NodeId,
    /// Local SSA node ID inside `body_nodes` feeding the final output or reduction.
    pub root_expr: NodeId,
}

impl FusedKernelSpec {
    /// Number of logical ops collapsed into this single fused launch.
    #[must_use]
    pub fn fused_op_count(&self) -> usize {
        self.body_nodes.len()
            + usize::from(matches!(
                self.kind,
                FusedKernelKind::ElementwiseReduceLast { .. }
            ))
    }
}

/// One executable stage in a [`FusionPlan`].
#[derive(Debug, Clone)]
pub enum FusedStage {
    /// A JIT-compiled fused elementwise or fused elementwise+reduction kernel.
    Fused(FusedKernelSpec),
    /// Matrix multiplication executed via hardware AMX / `cuBLASLt` / GPU tiled BMM.
    Matmul {
        /// Output node ID.
        output: NodeId,
        /// Left input node ID.
        lhs: NodeId,
        /// Right input node ID.
        rhs: NodeId,
        /// Transpose last two axes of `lhs`.
        trans_a: bool,
        /// Transpose last two axes of `rhs`.
        trans_b: bool,
    },
    /// Last-axis `softmax` or `log_softmax`.
    SoftmaxLast {
        /// Output node ID.
        output: NodeId,
        /// Input node ID.
        input: NodeId,
        /// `true` for `log_softmax`.
        log_mode: bool,
    },
}

/// Optimized, DCE-pruned, fused execution schedule for a [`Graph`].
#[derive(Debug, Clone)]
pub struct FusionPlan {
    /// Ordered stages producing all graph outputs.
    pub stages: Vec<FusedStage>,
    /// Original live non-input op count before fusion.
    pub original_op_count: usize,
    /// Graph output [`NodeId`]s.
    pub outputs: Vec<NodeId>,
}

impl FusionPlan {
    /// Ratio `original_op_count / stages.len()` (higher = more aggressive fusion).
    #[must_use]
    pub fn fusion_ratio(&self) -> f64 {
        if self.stages.is_empty() {
            1.0
        } else {
            (self.original_op_count as f64) / (self.stages.len() as f64)
        }
    }
}

/// Runs Dead-Code Elimination and partitions `graph` into a maximal [`FusionPlan`].
#[must_use]
pub fn build_fusion_plan(graph: &Graph) -> FusionPlan {
    // 1. Dead-code elimination: mark all nodes reachable from outputs.
    let mut live: HashSet<NodeId> = HashSet::new();
    let mut stack: Vec<NodeId> = graph.outputs().to_vec();
    while let Some(nid) = stack.pop() {
        if !live.insert(nid) {
            continue;
        }
        if let Some(node) = graph.node(nid) {
            for dep in node.op.inputs() {
                stack.push(dep);
            }
        }
    }

    // Count live consumers for each node (a node with >1 consumer or marked as graph output
    // becomes a materialization boundary unless tiny/inlined).
    let output_set: HashSet<NodeId> = graph.outputs().iter().copied().collect();
    let mut use_count: HashMap<NodeId, usize> = HashMap::new();
    let mut original_op_count = 0_usize;
    for node in graph.nodes() {
        if !live.contains(&node.id) {
            continue;
        }
        if !matches!(node.op, OpKind::Input { .. }) {
            original_op_count += 1;
        }
        for dep in node.op.inputs() {
            *use_count.entry(dep).or_insert(0) += 1;
        }
    }

    // Identify roots that must be materialized as stage outputs:
    // - Every graph output (non-input)
    // - Every Matmul / SoftmaxLast / ReduceLast
    // - Every elementwise node that feeds a Matmul / SoftmaxLast / another multi-consumer boundary
    let mut materialized: HashSet<NodeId> = HashSet::new();
    for node in graph.nodes() {
        if !live.contains(&node.id) {
            continue;
        }
        if matches!(node.op, OpKind::Input { .. }) {
            materialized.insert(node.id);
            continue;
        }
        if output_set.contains(&node.id) {
            materialized.insert(node.id);
        }
        match node.op {
            OpKind::Matmul { lhs, rhs, .. } => {
                materialized.insert(node.id);
                materialized.insert(lhs);
                materialized.insert(rhs);
            }
            OpKind::SoftmaxLast { input, .. } => {
                materialized.insert(node.id);
                materialized.insert(input);
            }
            OpKind::ReduceLast { .. } => {
                materialized.insert(node.id);
            }
            _ => {}
        }
    }

    // Also materialize any elementwise node consumed by >= 2 distinct materialized roots so we
    // never duplicate expensive subgraphs across separate kernels.
    let mut root_uses: HashMap<NodeId, usize> = HashMap::new();
    for node in graph.nodes() {
        if !live.contains(&node.id) || !materialized.contains(&node.id) {
            continue;
        }
        if matches!(
            node.op,
            OpKind::Input { .. } | OpKind::Matmul { .. } | OpKind::SoftmaxLast { .. }
        ) {
            continue;
        }
        let mut seen = HashSet::new();
        let mut q = node.op.inputs();
        while let Some(cur) = q.pop() {
            if !seen.insert(cur) || materialized.contains(&cur) {
                continue;
            }
            *root_uses.entry(cur).or_insert(0) += 1;
            if let Some(cn) = graph.node(cur)
                && cn.op.is_elementwise()
            {
                q.extend(cn.op.inputs());
            }
        }
    }
    for (nid, cnt) in root_uses {
        if cnt > 1 {
            materialized.insert(nid);
        }
    }

    // 2. Emit stages in topological order for every materialized non-input node.
    let mut stages = Vec::new();
    for node in graph.nodes() {
        if !live.contains(&node.id) || !materialized.contains(&node.id) {
            continue;
        }
        match node.op {
            OpKind::Input { .. } => {}
            OpKind::Matmul {
                lhs,
                rhs,
                trans_a,
                trans_b,
            } => {
                stages.push(FusedStage::Matmul {
                    output: node.id,
                    lhs,
                    rhs,
                    trans_a,
                    trans_b,
                });
            }
            OpKind::SoftmaxLast { input, log_mode } => {
                stages.push(FusedStage::SoftmaxLast {
                    output: node.id,
                    input,
                    log_mode,
                });
            }
            OpKind::ReduceLast { op, input, keepdim } => {
                let spec = build_fused_spec(
                    graph,
                    &materialized,
                    node.id,
                    input,
                    FusedKernelKind::ElementwiseReduceLast { op, keepdim },
                );
                stages.push(FusedStage::Fused(spec));
            }
            _ => {
                let spec = build_fused_spec(
                    graph,
                    &materialized,
                    node.id,
                    node.id,
                    FusedKernelKind::Elementwise,
                );
                stages.push(FusedStage::Fused(spec));
            }
        }
    }

    FusionPlan {
        stages,
        original_op_count,
        outputs: graph.outputs().to_vec(),
    }
}

fn build_fused_spec(
    graph: &Graph,
    materialized: &HashSet<NodeId>,
    output_node: NodeId,
    root_expr: NodeId,
    kind: FusedKernelKind,
) -> FusedKernelSpec {
    // Collect all non-materialized elementwise ancestors of `root_expr` (plus `root_expr` itself
    // if it is elementwise and either equals `output_node` or is not already materialized).
    let mut visited: HashSet<NodeId> = HashSet::new();
    let mut body_ids: Vec<NodeId> = Vec::new();
    let mut ext_inputs: Vec<NodeId> = Vec::new();
    let mut ext_seen: HashSet<NodeId> = HashSet::new();

    #[allow(clippy::too_many_arguments)]
    fn collect(
        graph: &Graph,
        materialized: &HashSet<NodeId>,
        output_node: NodeId,
        nid: NodeId,
        is_root: bool,
        visited: &mut HashSet<NodeId>,
        body_ids: &mut Vec<NodeId>,
        ext_inputs: &mut Vec<NodeId>,
        ext_seen: &mut HashSet<NodeId>,
    ) {
        let Some(node) = graph.node(nid) else {
            return;
        };
        let stop_as_external = !node.op.is_elementwise()
            || (materialized.contains(&nid)
                && nid != output_node
                && !(is_root && nid == output_node));
        // For ReduceLast where `root_expr` is already materialized, stop at `root_expr` as
        // external.
        if stop_as_external {
            if ext_seen.insert(nid) {
                ext_inputs.push(nid);
            }
            return;
        }
        if !visited.insert(nid) {
            return;
        }
        for dep in node.op.inputs() {
            collect(
                graph,
                materialized,
                output_node,
                dep,
                false,
                visited,
                body_ids,
                ext_inputs,
                ext_seen,
            );
        }
        body_ids.push(nid);
    }

    collect(
        graph,
        materialized,
        output_node,
        root_expr,
        true,
        &mut visited,
        &mut body_ids,
        &mut ext_inputs,
        &mut ext_seen,
    );

    let body_nodes: Vec<Node> = body_ids
        .iter()
        .filter_map(|&id| graph.node(id).cloned())
        .collect();

    // Compute canonical shape-independent cache key for this fused kernel.
    let mut h = blake3::Hasher::new();
    match kind {
        FusedKernelKind::Elementwise => h.update(&[0]),
        FusedKernelKind::ElementwiseReduceLast { op, keepdim } => {
            h.update(&[1, op as u8, u8::from(keepdim)])
        }
    };
    h.update(&(ext_inputs.len() as u64).to_le_bytes());
    // Canonicalize NodeIds relative to this fused kernel so structurally identical subgraphs in
    // different graphs share the EXACT same compiled GPU pipeline!
    let mut canon_id: HashMap<NodeId, usize> = HashMap::new();
    for (idx, &eid) in ext_inputs.iter().enumerate() {
        canon_id.insert(eid, idx);
    }
    for (next_id, n) in (ext_inputs.len()..).zip(body_nodes.iter()) {
        canon_id.insert(n.id, next_id);
    }
    for n in &body_nodes {
        let remapped = remap_node(n, &canon_id);
        hash_node(&mut h, &remapped);
    }
    if let Some(&r_canon) = canon_id.get(&root_expr) {
        h.update(&(r_canon as u64).to_le_bytes());
    }

    FusedKernelSpec {
        cache_key: h.finalize().to_hex().to_string(),
        kind,
        external_inputs: ext_inputs,
        body_nodes,
        output_node,
        root_expr,
    }
}

fn remap_node(n: &Node, map: &HashMap<NodeId, usize>) -> Node {
    let r = |id: NodeId| NodeId(*map.get(&id).unwrap_or(&id.0));
    let op = match n.op {
        OpKind::Input { index } => OpKind::Input { index },
        OpKind::Constant { value } => OpKind::Constant { value },
        OpKind::Unary { op, input } => OpKind::Unary {
            op,
            input: r(input),
        },
        OpKind::Binary { op, lhs, rhs } => OpKind::Binary {
            op,
            lhs: r(lhs),
            rhs: r(rhs),
        },
        OpKind::Where { cond, a, b } => OpKind::Where {
            cond: r(cond),
            a: r(a),
            b: r(b),
        },
        OpKind::ReduceLast { op, input, keepdim } => OpKind::ReduceLast {
            op,
            input: r(input),
            keepdim,
        },
        OpKind::SoftmaxLast { input, log_mode } => OpKind::SoftmaxLast {
            input: r(input),
            log_mode,
        },
        OpKind::Matmul {
            lhs,
            rhs,
            trans_a,
            trans_b,
        } => OpKind::Matmul {
            lhs: r(lhs),
            rhs: r(rhs),
            trans_a,
            trans_b,
        },
    };
    Node {
        id: r(n.id),
        op,
        dtype: n.dtype,
    }
}
