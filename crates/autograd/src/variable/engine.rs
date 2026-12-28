//! Reverse-mode topological execution engine (`grad`, `backward`, gradient accumulation, and
//! unbroadcasting) (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    sync::atomic::Ordering,
};

use tensa_core::Backend;
use tensa_tensor::{PrimBackend, Tensor};

use super::{VarId, Variable};
use crate::{
    context::{enable_grad, is_grad_enabled, no_grad},
    error::{AutogradError, Result},
};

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
        let gnode = v
            .inner
            .grad_fn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(ref node) = gnode {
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

/// Checks forward activations (including leaf inputs/parameters) in topological forward order
/// when `--detect-anomaly` is enabled.
fn check_topo_forward_anomalies<B: PrimBackend>(topo: &[Variable<B>]) -> Result<()> {
    for node_var in topo.iter().rev() {
        let gnode = node_var
            .inner
            .grad_fn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let (op_name, stage) = match gnode {
            Some(ref gn) => (gn.op_name, "forward"),
            None if node_var.requires_grad() => ("leaf_param", "forward_input"),
            None => ("leaf_input", "forward_input"),
        };
        crate::anomaly::check_tensor_finite(
            node_var.data(),
            op_name,
            node_var.id().as_u64(),
            stage,
            node_var.inner.forward_location,
        )?;
    }
    Ok(())
}

/// RAII guard ensuring `retain_graph == false` releases all `grad_fn` graph nodes on scope exit
/// even when backward aborts early with an error (e.g. `AnomalyDetected`).
struct TopoCleanupGuard<'a, B: Backend> {
    topo: &'a [Variable<B>],
    clear_on_drop: bool,
}

impl<B: Backend> Drop for TopoCleanupGuard<'_, B> {
    fn drop(&mut self) {
        if !self.clear_on_drop {
            return;
        }
        for v in self.topo {
            let mut slot = v
                .inner
                .grad_fn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = slot.take();
        }
    }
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

        let anomaly_on = crate::anomaly::is_anomaly_detection_enabled();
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
                    if anomaly_on {
                        crate::anomaly::check_tensor_finite(
                            go.data(),
                            "grad_output",
                            out.id().as_u64(),
                            "backward",
                            out.inner.forward_location,
                        )?;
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
        if anomaly_on {
            check_topo_forward_anomalies(&topo)?;
        }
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
                if anomaly_on {
                    crate::anomaly::check_tensor_finite(
                        &hooked_t,
                        "grad_hook",
                        node_var.id().as_u64(),
                        "backward",
                        node_var.inner.forward_location,
                    )?;
                }
                g_out = Variable::new(hooked_t, g_out.requires_grad());
                grad_map.insert(node_var.id(), g_out.clone());
            }

            let gnode = node_var
                .inner
                .grad_fn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Some(ref gnode) = gnode {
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
                        if anomaly_on {
                            crate::anomaly::check_tensor_finite(
                                ig.data(),
                                gnode.op_name,
                                node_var.id().as_u64(),
                                "backward",
                                node_var.inner.forward_location,
                            )?;
                        }
                        accumulate_var(&mut grad_map, inp.id(), ig)?;
                        if anomaly_on
                            && let Some(acc) = grad_map.get(&inp.id())
                        {
                            crate::anomaly::check_tensor_finite(
                                acc.data(),
                                gnode.op_name,
                                inp.id().as_u64(),
                                "backward_accumulate",
                                node_var.inner.forward_location,
                            )?;
                        }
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

pub(crate) fn should_record<B: Backend>(inputs: &[&Variable<B>]) -> bool {
    is_grad_enabled() && inputs.iter().any(|v| v.requires_grad())
}

impl<B: PrimBackend> Variable<B> {
    /// Runs reverse-mode backpropagation from this scalar [`Variable`], accumulating gradients
    /// into every reachable leaf (and any intermediate with [`Self::retain_grad`]) and releasing
    /// consumed graph nodes (`retain_graph = false`, matching PyTorch default so parameter
    /// storage is not kept aliased during `optimizer.step()`, `clade:DES-539` §2A).
    ///
    /// # Errors
    ///
    /// Returns [`AutogradError::InvalidGrad`] if `self.numel() != 1`.
    pub fn backward(&self) -> Result<()> {
        self.backward_opt(false)
    }

    /// Runs reverse-mode backpropagation while retaining intermediate `grad_fn` nodes so
    /// subsequent backward passes can traverse the same computation graph.
    ///
    /// # Errors
    ///
    /// Returns [`AutogradError::InvalidGrad`] if `self.numel() != 1`.
    pub fn backward_retain_graph(&self) -> Result<()> {
        self.backward_opt(true)
    }

    fn backward_opt(&self, retain_graph: bool) -> Result<()> {
        if self.numel() != 1 {
            return Err(AutogradError::InvalidGrad(format!(
                "backward() requires a scalar output, got shape {:?} (use backward_with_grad)",
                self.dims()
            )));
        }
        let ones = Tensor::ones(self.device(), self.shape().clone(), self.dtype())?;
        self.backward_with_grad_opt(ones, retain_graph)
    }

    /// Runs reverse-mode backpropagation seeded with an explicit upstream gradient tensor,
    /// releasing consumed graph nodes (`retain_graph = false`).
    ///
    /// # Errors
    ///
    /// Returns [`AutogradError::InvalidGrad`] if `grad_output` shape disagrees with `self`.
    pub fn backward_with_grad(&self, grad_output: Tensor<B>) -> Result<()> {
        self.backward_with_grad_opt(grad_output, false)
    }

    /// Runs reverse-mode backpropagation seeded with an explicit upstream gradient tensor,
    /// optionally retaining intermediate `grad_fn` nodes when `retain_graph` is `true`.
    ///
    /// # Errors
    ///
    /// Returns [`AutogradError::InvalidGrad`] if `grad_output` shape disagrees with `self`.
    pub fn backward_with_grad_opt(&self, grad_output: Tensor<B>, retain_graph: bool) -> Result<()> {
        if grad_output.dims() != self.dims() {
            return Err(AutogradError::InvalidGrad(format!(
                "grad_output shape {:?} != variable shape {:?}",
                grad_output.dims(),
                self.dims()
            )));
        }
        no_grad(|| -> Result<()> {
            let anomaly_on = crate::anomaly::is_anomaly_detection_enabled();
            let topo = build_topo(&[self]);
            let _cleanup = TopoCleanupGuard {
                topo: &topo,
                clear_on_drop: !retain_graph,
            };
            if anomaly_on {
                crate::anomaly::check_tensor_finite(
                    &grad_output,
                    "grad_output",
                    self.id().as_u64(),
                    "backward",
                    self.inner.forward_location,
                )?;
                check_topo_forward_anomalies(&topo)?;
            }
            let mut grad_map: HashMap<VarId, Variable<B>> = HashMap::new();
            grad_map.insert(self.id(), Variable::constant(grad_output));

            for node_var in &topo {
                let Some(mut g_out) = grad_map.remove(&node_var.id()) else {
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
                    if anomaly_on {
                        crate::anomaly::check_tensor_finite(
                            &hooked,
                            "grad_hook",
                            node_var.id().as_u64(),
                            "backward",
                            node_var.inner.forward_location,
                        )?;
                    }
                    g_out = Variable::constant(hooked);
                }

                let store_here = (node_var.is_leaf() && node_var.requires_grad())
                    || node_var.inner.retain_grad.load(Ordering::Relaxed);
                if store_here {
                    let mut slot = node_var
                        .inner
                        .grad
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let updated = match slot.take() {
                        Some(prev) => prev.add(g_out.data())?,
                        None => g_out.data().clone(),
                    };
                    if anomaly_on {
                        crate::anomaly::check_tensor_finite(
                            &updated,
                            "grad_accumulate",
                            node_var.id().as_u64(),
                            "backward_accumulate",
                            node_var.inner.forward_location,
                        )?;
                    }
                    *slot = Some(updated);
                }

                let gnode = {
                    let mut slot = node_var
                        .inner
                        .grad_fn
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if retain_graph {
                        slot.clone()
                    } else {
                        slot.take()
                    }
                };
                if let Some(ref gnode) = gnode {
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
                            if anomaly_on {
                                crate::anomaly::check_tensor_finite(
                                    ig.data(),
                                    gnode.op_name,
                                    node_var.id().as_u64(),
                                    "backward",
                                    node_var.inner.forward_location,
                                )?;
                            }
                            accumulate_var(&mut grad_map, inp.id(), ig)?;
                            if anomaly_on
                                && let Some(acc) = grad_map.get(&inp.id())
                            {
                                crate::anomaly::check_tensor_finite(
                                    acc.data(),
                                    gnode.op_name,
                                    inp.id().as_u64(),
                                    "backward_accumulate",
                                    node_var.inner.forward_location,
                                )?;
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }
}
