//! Activation Checkpointing (with 16-byte Philox RNG state preservation) and VRAM-Budget-Driven
//! Automatic Rematerialization Planner (`clade:DES-497`, M2-PR2).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_autograd::{GradNode, Variable, enable_grad, grad, is_grad_enabled, no_grad};
use tensa_tensor::{PrimBackend, Tensor};

use crate::error::{GraphError, Result};

/// Executes `segment` with Activation Checkpointing:
/// - **Forward**: runs inside `no_grad` so intermediate activations are freed immediately,
///   retaining ONLY the segment inputs and the 16-byte `PhiloxState` RNG snapshot.
/// - **Backward**: restores the exact 16-byte `PhiloxState` (guaranteeing bit-exact dropout mask
///   reproduction), re-runs `segment` with `enable_grad`, and propagates exact gradients to all
///   inputs.
///
/// # Errors
/// Propagates forward execution errors from `segment`.
pub fn checkpoint<B, F>(inputs: &[&Variable<B>], segment: F) -> Result<Variable<B>>
where
    B: PrimBackend,
    F: Fn(&[Variable<B>]) -> tensa_autograd::Result<Variable<B>> + Send + Sync + 'static,
{
    let first = inputs
        .first()
        .ok_or_else(|| GraphError::InvalidGraph("checkpoint requires >= 1 input".to_owned()))?;
    let device = first.device().clone();
    let rng_snapshot = device.rng_state();

    // Forward pass under `no_grad` — zero intermediate tape retained!
    let detached_inputs: Vec<Variable<B>> = inputs.iter().map(|v| v.detach()).collect();
    let out_tensor: Tensor<B> = no_grad(|| {
        segment(&detached_inputs)
            .map(|v| v.data().clone())
            .map_err(|e| GraphError::InvalidGraph(format!("checkpoint forward failed: {e}")))
    })?;

    let needs_grad = is_grad_enabled() && inputs.iter().any(|v| v.requires_grad());
    let gnode = needs_grad.then(|| {
        let saved_inputs: Vec<Tensor<B>> = inputs.iter().map(|v| v.data().clone()).collect();
        let req_flags: Vec<bool> = inputs.iter().map(|v| v.requires_grad()).collect();
        let owned_inputs: Vec<Variable<B>> = inputs.iter().map(|&v| v.clone()).collect();
        let seg = Arc::new(segment);
        Arc::new(GradNode::new("checkpoint", owned_inputs, move |grad_out| {
            // Restore exact 16-byte Philox RNG state before rematerializing forward, and guard
            // restoration of the live RNG state with RAII Drop so panic unwinds never leave RNG
            // rewound.
            struct RngRestoreGuard<B: PrimBackend> {
                device: tensa_tensor::Device<B>,
                saved: tensa_tensor::PhiloxState,
            }
            impl<B: PrimBackend> Drop for RngRestoreGuard<B> {
                fn drop(&mut self) {
                    self.device.set_rng_state(self.saved);
                }
            }
            let _rng_guard = RngRestoreGuard {
                device: device.clone(),
                saved: device.rng_state(),
            };
            device.set_rng_state(rng_snapshot);

            enable_grad(|| {
                let leaf_vars: Vec<Variable<B>> = saved_inputs
                    .iter()
                    .zip(&req_flags)
                    .map(|(t, &req)| Variable::new(t.clone(), req))
                    .collect();
                let y = seg(&leaf_vars)?;
                let target_refs: Vec<&Variable<B>> = leaf_vars
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| req_flags[i].then_some(v))
                    .collect();
                if target_refs.is_empty() {
                    return Ok(vec![None; saved_inputs.len()]);
                }
                let grads = grad(
                    &[&y],
                    &target_refs,
                    Some(std::slice::from_ref(grad_out)),
                    false,
                    true,
                )?;
                let mut out_grads = vec![None; saved_inputs.len()];
                let mut cursor = 0;
                for (i, &req) in req_flags.iter().enumerate() {
                    if req {
                        out_grads[i] = grads[cursor].clone();
                        cursor += 1;
                    }
                }
                Ok(out_grads)
            })
        }))
    });

    Ok(Variable::from_op(out_tensor, gnode))
}

/// Cost descriptor for one candidate checkpointable layer/block.
#[derive(Debug, Clone, Copy)]
pub struct LayerCost {
    /// Logical layer index.
    pub layer_id: usize,
    /// Peak activation bytes saved if this layer is checkpointed.
    pub activation_bytes: usize,
    /// Additional forward FLOPs (or relative latency weight) incurred by rematerialization.
    pub recompute_cost: f64,
}

/// Optimal subset of layers selected to meet a target `--vram-budget`.
#[derive(Debug, Clone)]
pub struct RematPlan {
    /// Indices of layers that MUST be wrapped in [`checkpoint`].
    pub checkpointed_layers: Vec<usize>,
    /// Original uncheckpointed activation bytes across all layers.
    pub uncheckpointed_bytes: usize,
    /// Projected activation bytes after checkpointing the selected layers.
    pub projected_bytes: usize,
    /// Total extra recompute cost incurred.
    pub total_recompute_cost: f64,
}

/// Greedy min-cost-per-byte Activation Checkpointing scheduler solving the single-GPU
/// `--vram-budget` constraint.
#[derive(Debug, Default, Clone, Copy)]
pub struct RematBudgetPlanner;

impl RematBudgetPlanner {
    /// Selects the lowest-overhead subset of `layers` to checkpoint so that remaining stored
    /// activation memory fits within `activation_budget_bytes`.
    #[must_use]
    pub fn plan(layers: &[LayerCost], activation_budget_bytes: usize) -> RematPlan {
        let uncheckpointed_bytes: usize = layers.iter().map(|l| l.activation_bytes).sum();
        if uncheckpointed_bytes <= activation_budget_bytes {
            return RematPlan {
                checkpointed_layers: Vec::new(),
                uncheckpointed_bytes,
                projected_bytes: uncheckpointed_bytes,
                total_recompute_cost: 0.0,
            };
        }

        // Sort by `recompute_cost / activation_bytes` ascending (cheapest recompute per byte saved)
        let mut ranked: Vec<LayerCost> = layers.to_vec();
        ranked.sort_by(|a, b| {
            let ra = a.recompute_cost / (a.activation_bytes.max(1) as f64);
            let rb = b.recompute_cost / (b.activation_bytes.max(1) as f64);
            ra.total_cmp(&rb)
        });

        let mut remaining = uncheckpointed_bytes;
        let mut selected = Vec::new();
        let mut total_recompute = 0.0;
        for layer in ranked {
            if remaining <= activation_budget_bytes {
                break;
            }
            if layer.activation_bytes == 0 {
                continue;
            }
            selected.push(layer.layer_id);
            remaining = remaining.saturating_sub(layer.activation_bytes);
            total_recompute += layer.recompute_cost;
        }
        selected.sort_unstable();

        RematPlan {
            checkpointed_layers: selected,
            uncheckpointed_bytes,
            projected_bytes: remaining,
            total_recompute_cost: total_recompute,
        }
    }
}
