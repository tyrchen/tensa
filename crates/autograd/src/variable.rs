//! Dynamic reverse-mode automatic differentiation with arbitrary-order gradients
//! (`create_graph = true`), gradient hooks, and `retain_grad` (`clade:DES-497`, M1-PR2).
#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use tensa_core::{Backend, DType};
use tensa_tensor::{Device, PhiloxState, PrimBackend, Shape, Tensor};

use crate::{
    context::{enable_grad, is_grad_enabled, no_grad},
    error::{AutogradError, Result},
};

static NEXT_VAR_ID: AtomicU64 = AtomicU64::new(1);

/// Unique runtime identifier for a [`Variable`] node in the dynamic autograd graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VarId(u64);

impl VarId {
    fn next() -> Self {
        Self(NEXT_VAR_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// Raw numeric identifier.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Callback invoked whenever a gradient is computed for a [`Variable`], allowing gradient
/// inspection, clipping, or custom transformation in place.
pub type GradHook<B> = Arc<dyn Fn(&Tensor<B>) -> Result<Tensor<B>> + Send + Sync>;

type BackwardFn<B> = Box<dyn Fn(&Variable<B>) -> Result<Vec<Option<Variable<B>>>> + Send + Sync>;

/// Reverse-mode differentiation node stored on non-leaf [`Variable`]s.
pub struct GradNode<B: Backend> {
    op_name: &'static str,
    inputs: Vec<Variable<B>>,
    backward_fn: BackwardFn<B>,
}

impl<B: Backend> fmt::Debug for GradNode<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GradNode")
            .field("op_name", &self.op_name)
            .field("num_inputs", &self.inputs.len())
            .finish()
    }
}

impl<B: Backend> GradNode<B> {
    /// Creates a new custom [`GradNode`] linking `inputs` to a backward closure.
    #[must_use]
    pub fn new(
        op_name: &'static str,
        inputs: Vec<Variable<B>>,
        backward_fn: impl Fn(&Variable<B>) -> Result<Vec<Option<Variable<B>>>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            op_name,
            inputs,
            backward_fn: Box::new(backward_fn),
        }
    }

    /// Human-readable operation name.
    #[must_use]
    pub const fn op_name(&self) -> &'static str {
        self.op_name
    }
}

struct VarInner<B: Backend> {
    id: VarId,
    data: Tensor<B>,
    requires_grad: bool,
    is_leaf: bool,
    retain_grad: AtomicBool,
    grad: Mutex<Option<Tensor<B>>>,
    hook: Mutex<Option<GradHook<B>>>,
    grad_fn: Option<Arc<GradNode<B>>>,
}

/// Differentiable tensor node in Tensa's dynamic autograd graph.
///
/// Cloning a `Variable` is O(1) (reference-counted handle sharing the same identity, gradient slot,
/// and tape lineage).
pub struct Variable<B: Backend> {
    inner: Arc<VarInner<B>>,
}

impl<B: Backend> Clone for Variable<B> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<B: Backend> fmt::Debug for Variable<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Variable")
            .field("id", &self.inner.id)
            .field("shape", self.inner.data.shape())
            .field("dtype", &self.inner.data.dtype())
            .field("requires_grad", &self.inner.requires_grad)
            .field("is_leaf", &self.inner.is_leaf)
            .field("grad_fn", &self.inner.grad_fn.as_ref().map(|g| g.op_name))
            .finish()
    }
}

impl<B: Backend> Variable<B> {
    /// Wraps a [`Tensor`] as a leaf [`Variable`].
    #[must_use]
    pub fn new(data: Tensor<B>, requires_grad: bool) -> Self {
        Self {
            inner: Arc::new(VarInner {
                id: VarId::next(),
                data,
                requires_grad,
                is_leaf: true,
                retain_grad: AtomicBool::new(false),
                grad: Mutex::new(None),
                hook: Mutex::new(None),
                grad_fn: None,
            }),
        }
    }

    /// Wraps a [`Tensor`] as a constant leaf (`requires_grad = false`).
    #[must_use]
    pub fn constant(data: Tensor<B>) -> Self {
        Self::new(data, false)
    }

    /// Wraps a [`Tensor`] as a trainable leaf parameter (`requires_grad = true`).
    #[must_use]
    pub fn param(data: Tensor<B>) -> Self {
        Self::new(data, true)
    }

    /// Creates a non-leaf [`Variable`] attached to `grad_fn` (used by ops &
    /// [`crate::CustomFunction`]).
    #[must_use]
    pub fn from_op(data: Tensor<B>, grad_fn: Option<Arc<GradNode<B>>>) -> Self {
        let requires_grad = grad_fn.is_some();
        Self {
            inner: Arc::new(VarInner {
                id: VarId::next(),
                data,
                requires_grad,
                is_leaf: !requires_grad,
                retain_grad: AtomicBool::new(false),
                grad: Mutex::new(None),
                hook: Mutex::new(None),
                grad_fn,
            }),
        }
    }

    /// Unique runtime variable ID.
    #[must_use]
    pub fn id(&self) -> VarId {
        self.inner.id
    }

    /// Underlying [`Tensor`] value.
    #[must_use]
    pub fn data(&self) -> &Tensor<B> {
        &self.inner.data
    }

    /// Owning compute [`Device`].
    #[must_use]
    pub fn device(&self) -> &Device<B> {
        self.inner.data.device()
    }

    /// Shape of the underlying tensor.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        self.inner.data.shape()
    }

    /// Dimension slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        self.inner.data.dims()
    }

    /// Tensor rank.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.inner.data.rank()
    }

    /// Total element count.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.inner.data.numel()
    }

    /// Element [`DType`].
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.inner.data.dtype()
    }

    /// Whether this variable tracks gradients.
    #[must_use]
    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad
    }

    /// Whether this variable is a leaf node (created directly by the user).
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.inner.is_leaf
    }

    /// Name of the producing op, if non-leaf.
    #[must_use]
    pub fn grad_fn_name(&self) -> Option<&'static str> {
        self.inner.grad_fn.as_ref().map(|g| g.op_name)
    }

    /// Returns a detached leaf sharing storage with `self` (`requires_grad = false`).
    #[must_use]
    pub fn detach(&self) -> Self {
        Self::constant(self.inner.data.clone())
    }

    /// Enables retaining the gradient on a non-leaf intermediate variable during
    /// [`Self::backward`].
    pub fn retain_grad(&self) {
        self.inner.retain_grad.store(true, Ordering::Relaxed);
    }

    /// Registers a gradient hook invoked on this variable's gradient during [`Self::backward`].
    pub fn register_hook(&self, hook: GradHook<B>) {
        let mut guard = self
            .inner
            .hook
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(hook);
    }

    /// Returns the accumulated gradient [`Tensor`] if populated by [`Self::backward`].
    #[must_use]
    pub fn grad(&self) -> Option<Tensor<B>> {
        self.inner
            .grad
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Clears the accumulated gradient slot on this variable.
    pub fn zero_grad(&self) {
        let mut guard = self
            .inner
            .grad
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
    }

    /// Manually sets the gradient slot (primarily for optimizer / custom backward glue).
    pub fn set_grad(&self, g: Option<Tensor<B>>) {
        let mut guard = self
            .inner
            .grad
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = g;
    }
}

/// Computes the topological reverse ordering of all ancestor nodes reachable from `roots`.
fn build_topo<B: Backend>(roots: &[&Variable<B>]) -> Vec<Variable<B>> {
    fn dfs<B: Backend>(
        v: &Variable<B>,
        visited: &mut HashSet<VarId>,
        order: &mut Vec<Variable<B>>,
    ) {
        if !visited.insert(v.id()) {
            return;
        }
        if let Some(ref node) = v.inner.grad_fn {
            for inp in &node.inputs {
                dfs(inp, visited, order);
            }
        }
        order.push(v.clone());
    }

    let mut visited = HashSet::new();
    let mut order = Vec::new();
    for root in roots {
        dfs(root, &mut visited, &mut order);
    }
    order.reverse();
    order
}

fn accumulate_var<B: PrimBackend>(
    map: &mut HashMap<VarId, Variable<B>>,
    id: VarId,
    g: Variable<B>,
) -> Result<()> {
    if let Some(existing) = map.get(&id).cloned() {
        let summed = existing.add(&g)?;
        map.insert(id, summed);
    } else {
        map.insert(id, g);
    }
    Ok(())
}

/// Functional reverse-mode differentiation matching `torch.autograd.grad`.
///
/// Computes and returns the sum of gradients of `outputs` with respect to each variable in
/// `inputs`. When `create_graph == true`, the backward pass itself runs with gradient recording
/// enabled so the returned gradient [`Variable`]s can be differentiated again (2nd, 3rd, ..., Nth
/// order derivatives for WGAN-GP, PINNs, MAML, Hessian-vector products).
///
/// # Errors
///
/// Returns [`AutogradError::InvalidGrad`] on missing `grad_outputs` for non-scalar outputs or
/// unreachable inputs when `allow_unused == false`.
pub fn grad<B: PrimBackend>(
    outputs: &[&Variable<B>],
    inputs: &[&Variable<B>],
    grad_outputs: Option<&[Variable<B>]>,
    create_graph: bool,
    allow_unused: bool,
) -> Result<Vec<Option<Variable<B>>>> {
    if outputs.is_empty() {
        return Err(AutogradError::InvalidGrad(
            "grad() requires at least one output".to_owned(),
        ));
    }

    let run_body = || -> Result<Vec<Option<Variable<B>>>> {
        let mut grad_map: HashMap<VarId, Variable<B>> = HashMap::new();

        match grad_outputs {
            Some(gos) => {
                if gos.len() != outputs.len() {
                    return Err(AutogradError::InvalidGrad(format!(
                        "grad_outputs len {} != outputs len {}",
                        gos.len(),
                        outputs.len()
                    )));
                }
                for (out, go) in outputs.iter().zip(gos) {
                    if out.dims() != go.dims() {
                        return Err(AutogradError::InvalidGrad(format!(
                            "grad_output shape {:?} != output shape {:?}",
                            go.dims(),
                            out.dims()
                        )));
                    }
                    accumulate_var(&mut grad_map, out.id(), go.clone())?;
                }
            }
            None => {
                for out in outputs {
                    if out.numel() != 1 {
                        return Err(AutogradError::InvalidGrad(format!(
                            "grad can only be implicitly created for scalar outputs, got shape \
                             {:?}",
                            out.dims()
                        )));
                    }
                    let ones = Tensor::ones(out.device(), out.shape().clone(), out.dtype())?;
                    accumulate_var(&mut grad_map, out.id(), Variable::constant(ones))?;
                }
            }
        }

        let topo = build_topo(outputs);
        for node_var in &topo {
            let Some(mut g_out) = grad_map.get(&node_var.id()).cloned() else {
                continue;
            };
            // Apply registered gradient hook if any.
            let hook_opt = node_var
                .inner
                .hook
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Some(hook) = hook_opt {
                let hooked_t = hook(g_out.data())?;
                g_out = Variable::new(hooked_t, g_out.requires_grad());
                grad_map.insert(node_var.id(), g_out.clone());
            }

            if let Some(ref gnode) = node_var.inner.grad_fn {
                let in_grads = (gnode.backward_fn)(&g_out)?;
                if in_grads.len() != gnode.inputs.len() {
                    return Err(AutogradError::InvalidGrad(format!(
                        "op `{}` backward returned {} grads for {} inputs",
                        gnode.op_name,
                        in_grads.len(),
                        gnode.inputs.len()
                    )));
                }
                for (inp, ig_opt) in gnode.inputs.iter().zip(in_grads) {
                    if inp.requires_grad()
                        && let Some(ig) = ig_opt
                    {
                        accumulate_var(&mut grad_map, inp.id(), ig)?;
                    }
                }
            }
        }

        let mut results = Vec::with_capacity(inputs.len());
        for inp in inputs {
            match grad_map.get(&inp.id()).cloned() {
                Some(g) => results.push(Some(g)),
                None if allow_unused => results.push(None),
                None => {
                    return Err(AutogradError::InvalidGrad(format!(
                        "input Variable {:?} (shape {:?}) was not used in computing outputs",
                        inp.id(),
                        inp.dims()
                    )));
                }
            }
        }
        Ok(results)
    };

    if create_graph {
        enable_grad(run_body)
    } else {
        no_grad(run_body)
    }
}

/// Reduces a broadcasted gradient `g` back to `target_dims` using differentiable [`Variable`]
/// reductions (`sum_dim` + `reshape`), preserving higher-order differentiability.
pub fn unbroadcast_var<B: PrimBackend>(
    g: &Variable<B>,
    target_dims: &[usize],
) -> Result<Variable<B>> {
    if g.dims() == target_dims {
        return Ok(g.clone());
    }
    let mut cur = g.clone();
    // 1. Sum away leading extra dimensions
    while cur.rank() > target_dims.len() {
        cur = cur.sum_dim(0, false)?;
    }
    // 2. Sum away dimensions that were broadcast from size 1
    for (ax, &td) in target_dims.iter().enumerate() {
        if td == 1 && cur.dims()[ax] != 1 {
            cur = cur.sum_dim(ax as i32, true)?;
        }
    }
    if cur.dims() != target_dims {
        cur = cur.reshape(target_dims.to_vec())?;
    }
    Ok(cur)
}

fn should_record<B: Backend>(inputs: &[&Variable<B>]) -> bool {
    is_grad_enabled() && inputs.iter().any(|v| v.requires_grad())
}

impl<B: PrimBackend> Variable<B> {
    /// Runs reverse-mode backpropagation from this scalar [`Variable`], accumulating gradients
    /// into every reachable leaf (and any intermediate with [`Self::retain_grad`]).
    ///
    /// # Errors
    ///
    /// Returns [`AutogradError::InvalidGrad`] if `self.numel() != 1`.
    pub fn backward(&self) -> Result<()> {
        if self.numel() != 1 {
            return Err(AutogradError::InvalidGrad(format!(
                "backward() requires a scalar output, got shape {:?} (use backward_with_grad)",
                self.dims()
            )));
        }
        let ones = Tensor::ones(self.device(), self.shape().clone(), self.dtype())?;
        self.backward_with_grad(ones)
    }

    /// Runs reverse-mode backpropagation seeded with an explicit upstream gradient tensor.
    ///
    /// # Errors
    ///
    /// Returns [`AutogradError::InvalidGrad`] if `grad_output` shape disagrees with `self`.
    pub fn backward_with_grad(&self, grad_output: Tensor<B>) -> Result<()> {
        if grad_output.dims() != self.dims() {
            return Err(AutogradError::InvalidGrad(format!(
                "grad_output shape {:?} != variable shape {:?}",
                grad_output.dims(),
                self.dims()
            )));
        }
        no_grad(|| -> Result<()> {
            let mut grad_map: HashMap<VarId, Variable<B>> = HashMap::new();
            grad_map.insert(self.id(), Variable::constant(grad_output));
            let topo = build_topo(&[self]);

            for node_var in &topo {
                let Some(mut g_out) = grad_map.get(&node_var.id()).cloned() else {
                    continue;
                };
                let hook_opt = node_var
                    .inner
                    .hook
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                if let Some(hook) = hook_opt {
                    let hooked = hook(g_out.data())?;
                    g_out = Variable::constant(hooked);
                    grad_map.insert(node_var.id(), g_out.clone());
                }

                let store_here = (node_var.is_leaf() && node_var.requires_grad())
                    || node_var.inner.retain_grad.load(Ordering::Relaxed);
                if store_here {
                    let mut slot = node_var
                        .inner
                        .grad
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *slot = match slot.take() {
                        Some(prev) => Some(prev.add(g_out.data())?),
                        None => Some(g_out.data().clone()),
                    };
                }

                if let Some(ref gnode) = node_var.inner.grad_fn {
                    let in_grads = (gnode.backward_fn)(&g_out)?;
                    for (inp, ig_opt) in gnode.inputs.iter().zip(in_grads) {
                        if inp.requires_grad()
                            && let Some(ig) = ig_opt
                        {
                            accumulate_var(&mut grad_map, inp.id(), ig)?;
                        }
                    }
                }
            }
            Ok(())
        })
    }

    // ---- Differentiable view & structural ops ----

    /// Differentiable `view` (zero-copy when contiguous).
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn view(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let out = self.data().view(new_shape)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("view", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `reshape`.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let out = self.data().reshape(new_shape)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("reshape", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `flatten(start_dim, end_dim)`.
    ///
    /// # Errors
    /// Propagates dimension errors.
    pub fn flatten(&self, start_dim: i32, end_dim: i32) -> Result<Self> {
        let out = self.data().flatten(start_dim, end_dim)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("flatten", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `contiguous`.
    ///
    /// # Errors
    /// Propagates backend errors.
    pub fn contiguous(&self) -> Result<Self> {
        let out = self.data().contiguous()?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("contiguous", vec![self.clone()], |g| {
                Ok(vec![Some(g.clone())])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable dtype cast (`F32` <-> `BF16` / `F16`).
    ///
    /// # Errors
    /// Propagates dtype/backend errors.
    pub fn to_dtype(&self, target: DType) -> Result<Self> {
        let out = self.data().to_dtype(target)?;
        let orig_dtype = self.dtype();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("to_dtype", vec![self.clone()], move |g| {
                Ok(vec![Some(g.to_dtype(orig_dtype)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `transpose(dim0, dim1)`.
    ///
    /// # Errors
    /// Propagates dimension errors.
    pub fn transpose(&self, dim0: i32, dim1: i32) -> Result<Self> {
        let out = self.data().transpose(dim0, dim1)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("transpose", vec![self.clone()], move |g| {
                Ok(vec![Some(g.transpose(dim0, dim1)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable 2D transpose.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn t(&self) -> Result<Self> {
        let out = self.data().t()?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("t", vec![self.clone()], |g| {
                Ok(vec![Some(g.t()?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable arbitrary axis permutation.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        let out = self.data().permute(order)?;
        let gnode = should_record(&[self]).then(|| {
            let mut inv = vec![0_usize; order.len()];
            for (new_i, &old_i) in order.iter().enumerate() {
                inv[old_i] = new_i;
            }
            Arc::new(GradNode::new("permute", vec![self.clone()], move |g| {
                Ok(vec![Some(g.permute(&inv)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `unsqueeze(dim)`.
    ///
    /// # Errors
    /// Propagates dimension errors.
    pub fn unsqueeze(&self, dim: i32) -> Result<Self> {
        let out = self.data().unsqueeze(dim)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("unsqueeze", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `squeeze(dim)`.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn squeeze(&self, dim: Option<i32>) -> Result<Self> {
        let out = self.data().squeeze(dim)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("squeeze", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `narrow(dim, start, len)`.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn narrow(&self, dim: i32, start: usize, len: usize) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let orig_ax = self.dims()[ax];
        let rank = self.rank();
        let out = self.data().narrow(dim, start, len)?;
        let gnode = should_record(&[self]).then(|| {
            let after = orig_ax - start - len;
            Arc::new(GradNode::new("narrow", vec![self.clone()], move |g| {
                let mut pads = vec![(0_usize, 0_usize); rank];
                pads[ax] = (start, after);
                Ok(vec![Some(g.pad(&pads, 0.0)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast onto `target`.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn broadcast_to(&self, target: &[usize]) -> Result<Self> {
        let out = self.data().broadcast_to(target)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new(
                "broadcast_to",
                vec![self.clone()],
                move |g| Ok(vec![Some(unbroadcast_var(g, &orig)?)]),
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable concatenation along `dim`.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn cat(vars: &[&Self], dim: i32) -> Result<Self> {
        let tensors: Vec<&Tensor<B>> = vars.iter().map(|v| v.data()).collect();
        let out = Tensor::cat(&tensors, dim)?;
        let gnode = should_record(vars).then(|| {
            let ax = vars[0].shape().normalize_dim(dim).unwrap_or(0);
            let lens: Vec<usize> = vars.iter().map(|v| v.dims()[ax]).collect();
            let inputs: Vec<Self> = vars.iter().map(|&v| v.clone()).collect();
            Arc::new(GradNode::new("cat", inputs, move |g| {
                let mut out_grads = Vec::with_capacity(lens.len());
                let mut cursor = 0_usize;
                for &len in &lens {
                    out_grads.push(Some(g.narrow(dim, cursor, len)?));
                    cursor += len;
                }
                Ok(out_grads)
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable stacking along a new axis `dim`.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn stack(vars: &[&Self], dim: i32) -> Result<Self> {
        let mut unsqueezed = Vec::with_capacity(vars.len());
        for v in vars {
            unsqueezed.push(v.unsqueeze(dim)?);
        }
        let refs: Vec<&Self> = unsqueezed.iter().collect();
        Self::cat(&refs, dim)
    }

    /// Differentiable `split(chunk_size, dim)`.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn split(&self, chunk_size: usize, dim: i32) -> Result<Vec<Self>> {
        if chunk_size == 0 {
            return Err(AutogradError::InvalidGrad(
                "split chunk_size must be > 0".to_owned(),
            ));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let size = self.dims()[ax];
        let mut out = Vec::new();
        let mut start = 0;
        while start < size {
            let len = chunk_size.min(size - start);
            out.push(self.narrow(dim, start, len)?);
            start += len;
        }
        Ok(out)
    }

    /// Differentiable `chunk(chunks, dim)`.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn chunk(&self, chunks: usize, dim: i32) -> Result<Vec<Self>> {
        if chunks == 0 {
            return Err(AutogradError::InvalidGrad("chunks must be > 0".to_owned()));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let size = self.dims()[ax];
        let chunk_size = size.div_ceil(chunks).max(1);
        self.split(chunk_size, dim)
    }

    /// Differentiable constant N-D padding.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn pad(&self, pads: &[(usize, usize)], value: f32) -> Result<Self> {
        let out = self.data().pad(pads, value)?;
        let gnode = should_record(&[self]).then(|| {
            let pads_owned = pads.to_vec();
            let orig_dims = self.dims().to_vec();
            Arc::new(GradNode::new("pad", vec![self.clone()], move |g| {
                let mut cur = g.clone();
                for (ax, &(before, after)) in pads_owned.iter().enumerate() {
                    if before > 0 || after > 0 {
                        cur = cur.narrow(ax as i32, before, orig_dims[ax])?;
                    }
                }
                Ok(vec![Some(cur)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable lower-triangular mask.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn tril(&self, diagonal: i32) -> Result<Self> {
        let out = self.data().tril(diagonal)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("tril", vec![self.clone()], move |g| {
                Ok(vec![Some(g.tril(diagonal)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable upper-triangular mask.
    ///
    /// # Errors
    /// Propagates shape errors.
    pub fn triu(&self, diagonal: i32) -> Result<Self> {
        let out = self.data().triu(diagonal)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("triu", vec![self.clone()], move |g| {
                Ok(vec![Some(g.triu(diagonal)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable unary & scalar ops (all higher-order safe!) ----

    /// Differentiable negation `-x`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn neg(&self) -> Result<Self> {
        let out = self.data().neg()?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("neg", vec![self.clone()], |g| {
                Ok(vec![Some(g.neg()?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable absolute value `|x|`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn abs(&self) -> Result<Self> {
        let out = self.data().abs()?;
        let gnode = should_record(&[self]).then(|| {
            let sign = Self::constant(self.data().sign().unwrap_or_else(|_| self.data().clone()));
            Arc::new(GradNode::new("abs", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&sign)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `exp(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn exp(&self) -> Result<Self> {
        let out = self.data().exp()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("exp", vec![self.clone()], move |g| {
                let y = x.exp()?;
                Ok(vec![Some(g.mul(&y)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `ln(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn log(&self) -> Result<Self> {
        let out = self.data().log()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("log", vec![self.clone()], move |g| {
                Ok(vec![Some(g.div(&x)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `sqrt(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn sqrt(&self) -> Result<Self> {
        let out = self.data().sqrt()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("sqrt", vec![self.clone()], move |g| {
                let y = x.sqrt()?;
                let denom = y.mul_scalar(2.0)?;
                Ok(vec![Some(g.div(&denom)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `rsqrt(x) = x^(-1/2)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn rsqrt(&self) -> Result<Self> {
        let out = self.data().rsqrt()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("rsqrt", vec![self.clone()], move |g| {
                let r = x.rsqrt()?;
                let r3 = r.mul(&r)?.mul(&r)?;
                Ok(vec![Some(g.mul(&r3)?.mul_scalar(-0.5)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `sin(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn sin(&self) -> Result<Self> {
        let out = self.data().sin()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("sin", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&x.cos()?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `cos(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn cos(&self) -> Result<Self> {
        let out = self.data().cos()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("cos", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&x.sin()?)?.neg()?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `tanh(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn tanh(&self) -> Result<Self> {
        let out = self.data().tanh()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("tanh", vec![self.clone()], move |g| {
                let y = x.tanh()?;
                let sech2 = y.square()?.affine(-1.0, 1.0)?;
                Ok(vec![Some(g.mul(&sech2)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `sigmoid(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn sigmoid(&self) -> Result<Self> {
        let out = self.data().sigmoid()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("sigmoid", vec![self.clone()], move |g| {
                let s = x.sigmoid()?;
                let one_minus_s = s.affine(-1.0, 1.0)?;
                Ok(vec![Some(g.mul(&s)?.mul(&one_minus_s)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `silu(x) = x * sigmoid(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn silu(&self) -> Result<Self> {
        let out = self.data().silu()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("silu", vec![self.clone()], move |g| {
                let s = x.sigmoid()?;
                let one_minus_s = s.affine(-1.0, 1.0)?;
                let factor = s.mul(&x.mul(&one_minus_s)?.add_scalar(1.0)?)?;
                Ok(vec![Some(g.mul(&factor)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable tanh-approximation `gelu(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn gelu(&self) -> Result<Self> {
        let out = self.data().gelu()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("gelu", vec![self.clone()], move |g| {
                const C: f32 = 0.797_884_6;
                const K: f32 = 0.044_715;
                let x2 = x.square()?;
                let x3 = x2.mul(&x)?;
                let inner = x.add(&x3.mul_scalar(K)?)?.mul_scalar(C)?;
                let t = inner.tanh()?;
                let sech2 = t.square()?.affine(-1.0, 1.0)?;
                let d_inner = x2.affine(3.0 * K * C, C)?;
                let term1 = t.affine(0.5, 0.5)?;
                let term2 = x.mul(&sech2)?.mul(&d_inner)?.mul_scalar(0.5)?;
                let deriv = term1.add(&term2)?;
                Ok(vec![Some(g.mul(&deriv)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `relu(x)`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn relu(&self) -> Result<Self> {
        let out = self.data().relu()?;
        let gnode = should_record(&[self]).then(|| {
            let x_data = self.data().clone();
            Arc::new(GradNode::new("relu", vec![self.clone()], move |g| {
                let zero = Tensor::zeros(x_data.device(), [1], x_data.dtype())?;
                let mask = Self::constant(x_data.gt(&zero)?);
                Ok(vec![Some(g.mul(&mask)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `leaky_relu(x, negative_slope)` (`max(x, 0) + negative_slope * min(x, 0)`).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn leaky_relu(&self, negative_slope: f32) -> Result<Self> {
        let pos = self.relu()?;
        let neg = self.neg()?.relu()?.mul_scalar(negative_slope)?;
        pos.sub(&neg)
    }

    /// Differentiable `softplus(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn softplus(&self) -> Result<Self> {
        let out = self.data().softplus()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("softplus", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&x.sigmoid()?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `recip(x) = 1 / x` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn recip(&self) -> Result<Self> {
        let out = self.data().recip()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("recip", vec![self.clone()], move |g| {
                Ok(vec![Some(g.neg()?.div(&x.square()?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `square(x) = x^2` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn square(&self) -> Result<Self> {
        let out = self.data().square()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("square", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&x)?.mul_scalar(2.0)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `clamp(min_val, max_val)`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn clamp(&self, min_val: f32, max_val: f32) -> Result<Self> {
        let out = self.data().clamp(min_val, max_val)?;
        let gnode = should_record(&[self]).then(|| {
            let x_data = self.data().clone();
            Arc::new(GradNode::new("clamp", vec![self.clone()], move |g| {
                let lo = Tensor::from_slice_f32(x_data.device(), &[min_val], [1])?;
                let hi = Tensor::from_slice_f32(x_data.device(), &[max_val], [1])?;
                let mask = Self::constant(x_data.ge(&lo)?.mul(&x_data.le(&hi)?)?);
                Ok(vec![Some(g.mul(&mask)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable fused affine `x * scale + bias`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn affine(&self, scale: f32, bias: f32) -> Result<Self> {
        let out = self.data().affine(scale, bias)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("affine", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul_scalar(scale)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable scalar addition `x + s`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn add_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0, s)
    }
    /// Differentiable scalar subtraction `x - s`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn sub_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0, -s)
    }
    /// Differentiable scalar multiplication `x * s`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn mul_scalar(&self, s: f32) -> Result<Self> {
        self.affine(s, 0.0)
    }
    /// Differentiable scalar division `x / s`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn div_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0 / s, 0.0)
    }

    /// Differentiable scalar exponent `x^p` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn pow_scalar(&self, p: f32) -> Result<Self> {
        if (p - 2.0).abs() < f32::EPSILON {
            return self.square();
        }
        let p_t = Tensor::from_slice_f32(self.device(), &[p], [1])?;
        let out = self.data().pow(&p_t)?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("pow_scalar", vec![self.clone()], move |g| {
                let deriv = if (p - 1.0).abs() < f32::EPSILON {
                    g.clone()
                } else if p == 0.0 {
                    Self::constant(x.data().zeros_like()?)
                } else {
                    g.mul(&x.pow_scalar(p - 1.0)?)?.mul_scalar(p)?
                };
                Ok(vec![Some(deriv)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable broadcasted binary ops (all higher-order safe!) ----

    /// Differentiable broadcast addition `self + rhs`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().add(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a_dims = self.dims().to_vec();
            let b_dims = rhs.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "add",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a_req {
                        Some(unbroadcast_var(g, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(g, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast subtraction `self - rhs`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().sub(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a_dims = self.dims().to_vec();
            let b_dims = rhs.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "sub",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a_req {
                        Some(unbroadcast_var(g, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(&g.neg()?, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast multiplication `self * rhs`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().mul(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let b = rhs.clone();
            Arc::new(GradNode::new(
                "mul",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a.requires_grad() {
                        Some(unbroadcast_var(&g.mul(&b)?, a.dims())?)
                    } else {
                        None
                    };
                    let gb = if b.requires_grad() {
                        Some(unbroadcast_var(&g.mul(&a)?, b.dims())?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast division `self / rhs`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().div(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let b = rhs.clone();
            Arc::new(GradNode::new(
                "div",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a.requires_grad() {
                        Some(unbroadcast_var(&g.div(&b)?, a.dims())?)
                    } else {
                        None
                    };
                    let gb = if b.requires_grad() {
                        let num = g.mul(&a)?.neg()?;
                        let den = b.square()?;
                        Some(unbroadcast_var(&num.div(&den)?, b.dims())?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast power `self.pow(rhs)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn pow(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().pow(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let b = rhs.clone();
            Arc::new(GradNode::new(
                "pow",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a.requires_grad() {
                        let bm1 = b.sub_scalar(1.0)?;
                        let da = g.mul(&b)?.mul(&a.pow(&bm1)?)?;
                        Some(unbroadcast_var(&da, a.dims())?)
                    } else {
                        None
                    };
                    let gb = if b.requires_grad() {
                        let y = a.pow(&b)?;
                        let db = g.mul(&y)?.mul(&a.log()?)?;
                        Some(unbroadcast_var(&db, b.dims())?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable elementwise `maximum(self, rhs)` with 0.5 tie-splitting.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn maximum(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().maximum(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a_d = self.data().clone();
            let b_d = rhs.data().clone();
            let a_dims = self.dims().to_vec();
            let b_dims = rhs.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "maximum",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let gt = a_d.gt(&b_d)?;
                    let eq = a_d.eq_tensor(&b_d)?.mul_scalar(0.5)?;
                    let ma = Self::constant(gt.add(&eq)?);
                    let mb = Self::constant(ma.data().affine(-1.0, 1.0)?);
                    let ga = if a_req {
                        Some(unbroadcast_var(&g.mul(&ma)?, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(&g.mul(&mb)?, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable elementwise `minimum(self, rhs)` with 0.5 tie-splitting.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn minimum(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().minimum(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a_d = self.data().clone();
            let b_d = rhs.data().clone();
            let a_dims = self.dims().to_vec();
            let b_dims = rhs.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "minimum",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let lt = a_d.lt(&b_d)?;
                    let eq = a_d.eq_tensor(&b_d)?.mul_scalar(0.5)?;
                    let ma = Self::constant(lt.add(&eq)?);
                    let mb = Self::constant(ma.data().affine(-1.0, 1.0)?);
                    let ga = if a_req {
                        Some(unbroadcast_var(&g.mul(&ma)?, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(&g.mul(&mb)?, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable conditional selection `where(cond != 0, self, other)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn where_cond(&self, cond: &Tensor<B>, other: &Self) -> Result<Self> {
        let out = self.data().where_cond(cond, other.data())?;
        let gnode = should_record(&[self, other]).then(|| {
            let cond_c = cond.clone();
            let a_dims = self.dims().to_vec();
            let b_dims = other.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = other.requires_grad();
            Arc::new(GradNode::new(
                "where_cond",
                vec![self.clone(), other.clone()],
                move |g| {
                    let zero = Tensor::zeros(cond_c.device(), [1], DType::F32)?;
                    let m_true = Self::constant(cond_c.ne_tensor(&zero)?);
                    let m_false = Self::constant(m_true.data().affine(-1.0, 1.0)?);
                    let ga = if a_req {
                        Some(unbroadcast_var(&g.mul(&m_true)?, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(&g.mul(&m_false)?, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `masked_fill(mask, value)`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn masked_fill(&self, mask: &Tensor<B>, value: f32) -> Result<Self> {
        let val_v = Self::constant(Tensor::from_slice_f32(self.device(), &[value], [1])?);
        val_v.where_cond(mask, self)
    }

    // ---- Differentiable indexing ----

    /// Differentiable `index_select(dim, indices)` using zero-atomic deterministic `index_add` in
    /// the backward pass.
    ///
    /// # Errors
    /// Propagates shape/dtype/execution errors.
    pub fn index_select(&self, dim: i32, indices: &Tensor<B>) -> Result<Self> {
        let out = self.data().index_select(dim, indices)?;
        let gnode = should_record(&[self]).then(|| {
            let idx = indices.clone();
            let orig_shape = self.shape().clone();
            let orig_dtype = self.dtype();
            Arc::new(GradNode::new(
                "index_select",
                vec![self.clone()],
                move |g| {
                    let zeros = Tensor::zeros(g.device(), orig_shape.clone(), orig_dtype)?;
                    let grad_in = zeros.index_add(dim, &idx, g.data())?;
                    Ok(vec![Some(Self::constant(grad_in))])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `gather(dim, indices)`.
    ///
    /// # Errors
    /// Propagates shape/dtype/execution errors.
    pub fn gather(&self, dim: i32, indices: &Tensor<B>) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().gather(dim, indices)?;
        let gnode = should_record(&[self]).then(|| {
            let idx = indices.clone();
            let orig_dims = self.dims().to_vec();
            let orig_dtype = self.dtype();
            Arc::new(GradNode::new("gather", vec![self.clone()], move |g| {
                let outer: usize = orig_dims[..ax].iter().product();
                let src_dim = orig_dims[ax];
                let idx_dim = idx.dims()[ax];
                let inner: usize = orig_dims[ax + 1..].iter().product();
                let idx_v = idx.to_vec_i32()?;
                let g_v = g.data().to_vec_f32()?;
                let mut dst = vec![0.0_f32; outer * src_dim * inner];
                for o in 0..outer {
                    for k in 0..idx_dim {
                        for i in 0..inner {
                            let pos = (o * idx_dim + k) * inner + i;
                            let d_idx = idx_v[pos];
                            if d_idx >= 0 && (d_idx as usize) < src_dim {
                                dst[(o * src_dim + d_idx as usize) * inner + i] += g_v[pos];
                            }
                        }
                    }
                }
                let t = Tensor::from_slice_f32(g.device(), &dst, orig_dims.clone())?;
                let t = if orig_dtype == DType::F32 {
                    t
                } else {
                    t.to_dtype(orig_dtype)?
                };
                Ok(vec![Some(Self::constant(t))])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable reductions, softmax, cumsum (all higher-order safe!) ----

    /// Differentiable `sum_dim(dim, keepdim)`.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn sum_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().sum_dim(dim, keepdim)?;
        let gnode = should_record(&[self]).then(|| {
            let orig_dims = self.dims().to_vec();
            Arc::new(GradNode::new("sum_dim", vec![self.clone()], move |g| {
                let g_exp = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(ax as i32)?
                };
                Ok(vec![Some(g_exp.broadcast_to(&orig_dims)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable global sum returning a 0D scalar.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn sum_all(&self) -> Result<Self> {
        let out = self.data().sum_all()?;
        let gnode = should_record(&[self]).then(|| {
            let orig_dims = self.dims().to_vec();
            Arc::new(GradNode::new("sum_all", vec![self.clone()], move |g| {
                Ok(vec![Some(g.broadcast_to(&orig_dims)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `mean_dim(dim, keepdim)`.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn mean_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let n = self.dims()[ax].max(1) as f32;
        self.sum_dim(dim, keepdim)?.div_scalar(n)
    }

    /// Differentiable global mean returning a 0D scalar.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn mean_all(&self) -> Result<Self> {
        let n = self.numel().max(1) as f32;
        self.sum_all()?.div_scalar(n)
    }

    /// Differentiable `max_dim(dim, keepdim)` with equal-split tie handling.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn max_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().max_dim(dim, keepdim)?;
        let gnode = should_record(&[self]).then(|| {
            let x_d = self.data().clone();
            let y_kd = if keepdim {
                out.clone()
            } else {
                out.unsqueeze(ax as i32).unwrap_or_else(|_| out.clone())
            };
            Arc::new(GradNode::new("max_dim", vec![self.clone()], move |g| {
                let g_exp = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(ax as i32)?
                };
                let mask = x_d.eq_tensor(&y_kd)?;
                let count = mask.sum_dim(ax as i32, true)?;
                let norm_mask = Self::constant(mask.div(&count)?);
                Ok(vec![Some(g_exp.mul(&norm_mask)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `min_dim(dim, keepdim)` with equal-split tie handling.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn min_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().min_dim(dim, keepdim)?;
        let gnode = should_record(&[self]).then(|| {
            let x_d = self.data().clone();
            let y_kd = if keepdim {
                out.clone()
            } else {
                out.unsqueeze(ax as i32).unwrap_or_else(|_| out.clone())
            };
            Arc::new(GradNode::new("min_dim", vec![self.clone()], move |g| {
                let g_exp = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(ax as i32)?
                };
                let mask = x_d.eq_tensor(&y_kd)?;
                let count = mask.sum_dim(ax as i32, true)?;
                let norm_mask = Self::constant(mask.div(&count)?);
                Ok(vec![Some(g_exp.mul(&norm_mask)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `logsumexp(dim, keepdim)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn logsumexp(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().logsumexp(dim, keepdim)?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("logsumexp", vec![self.clone()], move |g| {
                let g_exp = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(ax as i32)?
                };
                let sm = x.softmax(ax as i32)?;
                Ok(vec![Some(g_exp.mul(&sm)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable variance along `dim`.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn var_dim(&self, dim: i32, unbiased: bool, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let n = self.dims()[ax];
        let mean = self.mean_dim(dim, true)?;
        let centered = self.sub(&mean)?;
        let denom = if unbiased {
            n.saturating_sub(1).max(1) as f32
        } else {
            n.max(1) as f32
        };
        centered.square()?.sum_dim(dim, keepdim)?.div_scalar(denom)
    }

    /// Differentiable standard deviation along `dim`.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn std_dim(&self, dim: i32, unbiased: bool, keepdim: bool) -> Result<Self> {
        self.var_dim(dim, unbiased, keepdim)?.sqrt()
    }

    /// Differentiable `softmax(dim)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn softmax(&self, dim: i32) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().softmax(dim)?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("softmax", vec![self.clone()], move |g| {
                let y = x.softmax(ax as i32)?;
                let dot = g.mul(&y)?.sum_dim(ax as i32, true)?;
                Ok(vec![Some(y.mul(&g.sub(&dot)?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `log_softmax(dim)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn log_softmax(&self, dim: i32) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().log_softmax(dim)?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("log_softmax", vec![self.clone()], move |g| {
                let sm = x.softmax(ax as i32)?;
                let g_sum = g.sum_dim(ax as i32, true)?;
                Ok(vec![Some(g.sub(&sm.mul(&g_sum)?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable inclusive prefix sum `cumsum(dim)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    pub fn cumsum(&self, dim: i32) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().cumsum(dim)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("cumsum", vec![self.clone()], move |g| {
                // Reverse inclusive prefix sum: rev_cumsum(g)[i] = sum(g) - cumsum(g)[i] + g[i]
                let total = g.sum_dim(ax as i32, true)?;
                let fwd = g.cumsum(ax as i32)?;
                Ok(vec![Some(total.sub(&fwd)?.add(g)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable linear algebra (arbitrary-order safe!) ----

    /// Differentiable batched matrix multiply with transpose flags (`op(self) @ op(rhs)`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn matmul_transposed(&self, rhs: &Self, trans_a: bool, trans_b: bool) -> Result<Self> {
        let out = self
            .data()
            .matmul_transposed(rhs.data(), trans_a, trans_b)?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let b = rhs.clone();
            Arc::new(GradNode::new(
                "matmul_transposed",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a.requires_grad() {
                        let raw = match (trans_a, trans_b) {
                            (false, false) => g.matmul_transposed(&b, false, true)?,
                            (false, true) => g.matmul_transposed(&b, false, false)?,
                            (true, false) => b.matmul_transposed(g, false, true)?,
                            (true, true) => b.matmul_transposed(g, true, true)?,
                        };
                        Some(unbroadcast_var(&raw, a.dims())?)
                    } else {
                        None
                    };
                    let gb = if b.requires_grad() {
                        let raw = match (trans_a, trans_b) {
                            (false, false) => a.matmul_transposed(g, true, false)?,
                            (false, true) => g.matmul_transposed(&a, true, false)?,
                            (true, false) => a.matmul_transposed(g, false, false)?,
                            (true, true) => g.matmul_transposed(&a, true, true)?,
                        };
                        Some(unbroadcast_var(&raw, b.dims())?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable PyTorch-compatible `matmul` (1D dot, 2D GEMM, matrix-vector, N-D broadcast
    /// BMM).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        match (self.rank(), rhs.rank()) {
            (1, 1) => self.mul(rhs)?.sum_all(),
            (1, _) => {
                let out = self.unsqueeze(0)?.matmul_transposed(rhs, false, false)?;
                out.squeeze(Some((out.rank() - 2) as i32))
            }
            (_, 1) => {
                let out = self.matmul_transposed(&rhs.unsqueeze(1)?, false, false)?;
                out.squeeze(Some((out.rank() - 1) as i32))
            }
            _ => self.matmul_transposed(rhs, false, false),
        }
    }

    /// Differentiable 3D batched matrix multiply.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn bmm(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 3 || rhs.rank() != 3 {
            return Err(AutogradError::InvalidGrad(format!(
                "bmm expects two 3D variables, got {:?} and {:?}",
                self.dims(),
                rhs.dims()
            )));
        }
        self.matmul_transposed(rhs, false, false)
    }

    /// Differentiable affine linear layer `self @ weight^T + bias` (`weight`: `[out_features,
    /// in_features]`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> Result<Self> {
        let y = self.matmul_transposed(weight, false, true)?;
        match bias {
            Some(b) => y.add(b),
            None => Ok(y),
        }
    }

    /// Differentiable linear system solve `self @ X = rhs` via implicit differentiation:
    /// `d_rhs = A^{-T} @ G`, `d_A = -d_rhs @ X^T`.
    ///
    /// # Errors
    /// Propagates shape/singularity errors.
    pub fn solve(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().solve(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let x_val = Self::constant(out.clone());
            let rhs_is_vec = rhs.rank() == a.rank() - 1;
            let a_req = a.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "solve",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let a_t = a.transpose(-2, -1)?;
                    let g_mat = if rhs_is_vec {
                        g.unsqueeze(-1)?
                    } else {
                        g.clone()
                    };
                    let x_mat = if rhs_is_vec {
                        x_val.unsqueeze(-1)?
                    } else {
                        x_val.clone()
                    };
                    let d_rhs_mat = a_t.solve(&g_mat)?;
                    let ga = if a_req {
                        Some(d_rhs_mat.matmul_transposed(&x_mat, false, true)?.neg()?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        let res = if rhs_is_vec {
                            d_rhs_mat.squeeze(Some(-1))?
                        } else {
                            d_rhs_mat
                        };
                        Some(res)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable spectral ops (exact linear adjoints) ----

    /// Differentiable 1D real-to-complex FFT along the last axis (`[..., N] -> [..., N/2+1, 2]`).
    ///
    /// # Errors
    /// Propagates shape/FFT errors.
    pub fn rfft(&self) -> Result<Self> {
        let n = *self
            .dims()
            .last()
            .ok_or_else(|| AutogradError::InvalidGrad("rfft requires rank >= 1".to_owned()))?;
        let out = self.data().rfft()?;
        let gnode = should_record(&[self]).then(|| {
            let freq_bins = n / 2 + 1;
            let mut weights = vec![0.5_f32; freq_bins * 2];
            weights[0] = 1.0;
            weights[1] = 1.0;
            if n.is_multiple_of(2) {
                weights[(freq_bins - 1) * 2] = 1.0;
                weights[(freq_bins - 1) * 2 + 1] = 1.0;
            }
            Arc::new(GradNode::new("rfft", vec![self.clone()], move |g| {
                let w_t = Tensor::from_slice_f32(g.device(), &weights, [freq_bins, 2])?;
                let scaled = g.mul(&Self::constant(w_t))?;
                let adj = scaled.irfft(Some(n))?.mul_scalar(n as f32)?;
                Ok(vec![Some(adj)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable 1D complex-to-real inverse FFT (`[..., N/2+1, 2] -> [..., n]`).
    ///
    /// # Errors
    /// Propagates shape/FFT errors.
    pub fn irfft(&self, n: Option<usize>) -> Result<Self> {
        let out = self.data().irfft(n)?;
        let out_n = *out.dims().last().unwrap_or(&0);
        let gnode = should_record(&[self]).then(|| {
            let freq_bins = out_n / 2 + 1;
            let inv_n = 1.0_f32 / (out_n.max(1) as f32);
            let mut weights = vec![2.0_f32 * inv_n; freq_bins * 2];
            weights[0] = inv_n;
            weights[1] = inv_n;
            if out_n.is_multiple_of(2) {
                weights[(freq_bins - 1) * 2] = inv_n;
                weights[(freq_bins - 1) * 2 + 1] = inv_n;
            }
            Arc::new(GradNode::new("irfft", vec![self.clone()], move |g| {
                let w_t = Tensor::from_slice_f32(g.device(), &weights, [freq_bins, 2])?;
                let adj = g.rfft()?.mul(&Self::constant(w_t))?;
                Ok(vec![Some(adj)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable stochastic dropout (16-byte Philox checkpoint) ----

    /// Differentiable inverted dropout storing only a 16-byte [`PhiloxState`] checkpoint (zero
    /// mask VRAM retained until backward replay).
    ///
    /// # Errors
    /// Propagates invalid probability or execution errors.
    pub fn dropout(&self, drop_prob: f32, training: bool) -> Result<Self> {
        if !training || drop_prob == 0.0 {
            return Ok(self.clone());
        }
        let (mask, state) = Tensor::dropout_mask(self.device(), self.shape().clone(), drop_prob)?;
        let out = self.data().mul(&mask)?;
        let gnode = should_record(&[self]).then(|| {
            let shape = self.shape().clone();
            Arc::new(GradNode::new("dropout", vec![self.clone()], move |g| {
                let replayed =
                    Tensor::dropout_mask_with_state(g.device(), shape.clone(), drop_prob, state)?;
                Ok(vec![Some(g.mul(&Self::constant(replayed))?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable inverted dropout from an explicit [`PhiloxState`].
    ///
    /// # Errors
    /// Propagates invalid probability or execution errors.
    pub fn dropout_with_state(&self, drop_prob: f32, state: PhiloxState) -> Result<Self> {
        let mask =
            Tensor::dropout_mask_with_state(self.device(), self.shape().clone(), drop_prob, state)?;
        self.mul(&Self::constant(mask))
    }

    // ---- Differentiable loss helpers ----

    /// Mean cross-entropy loss over `[N, C]` logits and `[N]` `I32` class targets.
    ///
    /// # Errors
    /// Propagates shape/dtype/execution errors.
    pub fn cross_entropy_logits(&self, targets: &Tensor<B>) -> Result<Self> {
        if self.rank() != 2 || targets.rank() != 1 || self.dims()[0] != targets.dims()[0] {
            return Err(AutogradError::InvalidGrad(format!(
                "cross_entropy_logits expects logits [N, C] and targets [N], got {:?} and {:?}",
                self.dims(),
                targets.dims()
            )));
        }
        let lsm = self.log_softmax(-1)?;
        let idx = targets.unsqueeze(1)?;
        let nll = lsm.gather(1, &idx)?.neg()?;
        nll.mean_all()
    }

    /// Mean squared error `mean((self - target)^2)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn mse_loss(&self, target: &Self) -> Result<Self> {
        self.sub(target)?.square()?.mean_all()
    }

    /// Mean absolute error `mean(|self - target|)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn l1_loss(&self, target: &Self) -> Result<Self> {
        self.sub(target)?.abs()?.mean_all()
    }

    /// Smooth L1 / Huber loss with transition threshold `delta`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn huber_loss(&self, target: &Self, delta: f32) -> Result<Self> {
        let diff = self.sub(target)?.abs()?;
        let delta_t = Tensor::from_slice_f32(self.device(), &[delta], [1])?;
        let is_quad = diff.data().le(&delta_t)?;
        let quad = diff.square()?.mul_scalar(0.5)?;
        let lin = diff.mul_scalar(delta)?.sub_scalar(0.5 * delta * delta)?;
        quad.where_cond(&is_quad, &lin)?.mean_all()
    }
}
