//! Zero-Sync GPU Grouped-MoE Autograd Bridge (`clade:DES-545` §2.3 #3, `clade:PLAN-125` PR-5.1).
//!
//! Connects [`tensa_ops::SharedMoeTrainOps`] directly to dynamic reverse-mode autograd with:
//! - Zero host/D2H synchronization during both forward and backward passes
//! - Sparse GPU-constructed homogeneous expert tiles (active tokens only, zero dense `E*N` work)
//! - Exact gradients for `x`, `router_logits`, `w_gate` (SwiGLU), `w_up`, `w_down`, Switch Aux
//!   Load-Balance Loss, and Router Z-Loss
//! - Support for `SwiGLU` (Mixtral/Qwen-MoE/DeepSeek/Qwen4), `ReLU^2` (Nemotron-H), and `SiLU`
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{CommandList, DType};
use tensa_ops::{
    MOE_TRAIN_TILE_M, MoeGroupedGemmParams, MoePermuteParams, MoeRouterTrainParams,
    SharedMoeTrainOps, TrainBackend, moe_max_tiles,
};
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    error::{AutogradError, Result},
    variable::{GradNode, Variable},
};

/// Expert FFN activation mode supported by [`grouped_moe_ffn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeActivation {
    /// Gated SwiGLU (`silu(x @ W_gate^T) * (x @ W_up^T) @ W_down^T`).
    SwiGlu,
    /// Nemotron-H squared ReLU (`relu(x @ W_up^T)^2 @ W_down^T`).
    Relu2,
    /// Two-matrix SiLU (`silu(x @ W_up^T) @ W_down^T`).
    Silu,
}

/// Differentiable output of [`grouped_moe_ffn`].
#[derive(Debug)]
pub struct GroupedMoeOutput<B: tensa_core::Backend> {
    /// Combined routed token output `[N, D]`.
    pub output: Variable<B>,
    /// Switch auxiliary load-balancing loss scalar `E * sum_e (f_e * P_e)` (shape `[1]`).
    pub aux_loss: Variable<B>,
    /// Router Z-loss scalar `mean_t (logsumexp(logits_t)^2)` (shape `[1]`).
    pub z_loss: Variable<B>,
}

fn alloc_zeroed_tensor<B: PrimBackend>(
    device: &Device<B>,
    dims: &[usize],
    dtype: DType,
) -> Result<Tensor<B>> {
    let numel: usize = dims.iter().product();
    let pb = Arc::new(
        device
            .allocator()
            .alloc_zeroed(numel * dtype.byte_size(), device.placement())?,
    );
    Ok(Tensor::from_storage(
        device.clone(),
        pb,
        Layout::contiguous(dims.to_vec()),
        dtype,
    )?)
}

/// Executes a zero-sync sparse GPU Grouped-MoE layer with full reverse-mode autograd.
///
/// Shapes:
/// - `x`: `[N, D]`
/// - `router_logits`: `[N, E]`
/// - `w_gate`: `Some([E, H, D])` for [`MoeActivation::SwiGlu`], `None` for [`MoeActivation::Relu2`]
///   and [`MoeActivation::Silu`]
/// - `w_up`: `[E, H, D]`
/// - `w_down`: `[E, D, H]`
///
/// # Errors
/// Returns [`AutogradError`] on invalid shapes, unsupported activation/weight pairing, or backend
/// execution errors.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]
pub fn grouped_moe_ffn<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedMoeTrainOps<B>>,
    x: &Variable<B>,
    router_logits: &Variable<B>,
    w_gate: Option<&Variable<B>>,
    w_up: &Variable<B>,
    w_down: &Variable<B>,
    top_k: usize,
    norm_topk_prob: bool,
    act: MoeActivation,
) -> Result<GroupedMoeOutput<B>> {
    if x.rank() != 2 || router_logits.rank() != 2 || x.dims()[0] != router_logits.dims()[0] {
        return Err(AutogradError::InvalidGrad(
            "grouped_moe_ffn expects x [N, D] and router_logits [N, E]".to_owned(),
        ));
    }
    let n_tokens = x.dims()[0];
    let hidden_dim = x.dims()[1];
    let n_experts = router_logits.dims()[1];
    if top_k == 0 || top_k > n_experts || n_experts == 0 {
        return Err(AutogradError::InvalidGrad(format!(
            "grouped_moe_ffn invalid n_experts={n_experts}, top_k={top_k}"
        )));
    }
    if w_up.rank() != 3
        || w_down.rank() != 3
        || w_up.dims()[0] != n_experts
        || w_up.dims()[2] != hidden_dim
        || w_down.dims()[0] != n_experts
        || w_down.dims()[1] != hidden_dim
        || w_down.dims()[2] != w_up.dims()[1]
    {
        return Err(AutogradError::InvalidGrad(format!(
            "grouped_moe_ffn weight shape mismatch: w_up={:?}, w_down={:?}, E={n_experts}, \
             D={hidden_dim}",
            w_up.dims(),
            w_down.dims()
        )));
    }
    let inter_dim = w_up.dims()[1];
    match (act, w_gate) {
        (MoeActivation::SwiGlu, Some(wg)) => {
            if wg.dims() != [n_experts, inter_dim, hidden_dim] {
                return Err(AutogradError::InvalidGrad(format!(
                    "grouped_moe_ffn SwiGLU w_gate shape {:?} != [{n_experts}, {inter_dim}, \
                     {hidden_dim}]",
                    wg.dims()
                )));
            }
        }
        (MoeActivation::SwiGlu, None) => {
            return Err(AutogradError::InvalidGrad(
                "grouped_moe_ffn SwiGLU requires w_gate".to_owned(),
            ));
        }
        (MoeActivation::Relu2 | MoeActivation::Silu, Some(_)) => {
            return Err(AutogradError::InvalidGrad(
                "grouped_moe_ffn Relu2/Silu does not accept w_gate".to_owned(),
            ));
        }
        (MoeActivation::Relu2 | MoeActivation::Silu, None) => {}
    }

    let orig_dtype = x.dtype();
    let dev = x.device();
    let x_f32 = x.data().to_dtype(DType::F32)?.contiguous()?;
    let logits_f32 = router_logits.data().to_dtype(DType::F32)?.contiguous()?;
    let w_up_f32 = w_up.data().to_dtype(DType::F32)?.contiguous()?;
    let w_down_f32 = w_down.data().to_dtype(DType::F32)?.contiguous()?;
    let w_gate_f32 = match w_gate {
        Some(wg) => Some(wg.data().to_dtype(DType::F32)?.contiguous()?),
        None => None,
    };

    let total_slots = n_tokens * top_k;
    let max_tiles = moe_max_tiles(n_tokens, top_k, n_experts);

    let router_p = MoeRouterTrainParams {
        num_tokens: n_tokens as u32,
        num_experts: n_experts as u32,
        top_k: top_k as u32,
        norm_topk_prob: u32::from(norm_topk_prob),
        aux_loss_coef: 1.0,
        z_loss_coef: 1.0,
        _pad0: 0,
        _pad1: 0,
    };
    let router_p_main_bwd = MoeRouterTrainParams {
        aux_loss_coef: 0.0,
        z_loss_coef: 0.0,
        ..router_p
    };
    let perm_p = MoePermuteParams {
        num_tokens: n_tokens as u32,
        hidden_dim: hidden_dim as u32,
        top_k: top_k as u32,
        num_experts: n_experts as u32,
        total_slots: total_slots as u32,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let up_gemm_p = MoeGroupedGemmParams {
        total_slots: total_slots as u32,
        in_dim: hidden_dim as u32,
        out_dim: inter_dim as u32,
        num_experts: n_experts as u32,
        tile_m: MOE_TRAIN_TILE_M as u32,
        max_tiles: max_tiles as u32,
        act_mode: 0,
        _pad0: 0,
    };
    let down_gemm_p = MoeGroupedGemmParams {
        total_slots: total_slots as u32,
        in_dim: inter_dim as u32,
        out_dim: hidden_dim as u32,
        num_experts: n_experts as u32,
        tile_m: MOE_TRAIN_TILE_M as u32,
        max_tiles: max_tiles as u32,
        act_mode: 0,
        _pad0: 0,
    };

    // Allocate device scratch & output buffers (all zero-initialized so atomics/prefix sums are
    // clean)
    let softmax_probs = alloc_zeroed_tensor(dev, &[n_tokens, n_experts], DType::F32)?;
    let lse_out = alloc_zeroed_tensor(dev, &[n_tokens], DType::F32)?;
    let topk_ids = alloc_zeroed_tensor(dev, &[n_tokens, top_k], DType::U32)?;
    let topk_weights = alloc_zeroed_tensor(dev, &[n_tokens, top_k], DType::F32)?;
    let expert_counts = alloc_zeroed_tensor(dev, &[n_experts], DType::U32)?;
    let expert_prob_sum = alloc_zeroed_tensor(dev, &[n_experts], DType::F32)?;
    let z_loss_accum = alloc_zeroed_tensor(dev, &[1], DType::F32)?;
    let expert_offsets = alloc_zeroed_tensor(dev, &[n_experts + 1], DType::U32)?;
    let expert_cursor = alloc_zeroed_tensor(dev, &[n_experts], DType::U32)?;
    let tile_expert = alloc_zeroed_tensor(dev, &[max_tiles], DType::U32)?;
    let tile_start = alloc_zeroed_tensor(dev, &[max_tiles], DType::U32)?;
    let tile_rows = alloc_zeroed_tensor(dev, &[max_tiles], DType::U32)?;
    let tile_count = alloc_zeroed_tensor(dev, &[1], DType::U32)?;
    let losses_out = alloc_zeroed_tensor(dev, &[2], DType::F32)?;

    let perm_x = alloc_zeroed_tensor(dev, &[total_slots, hidden_dim], DType::F32)?;
    let tok_k_to_slot = alloc_zeroed_tensor(dev, &[n_tokens, top_k], DType::U32)?;
    let perm_to_tok = alloc_zeroed_tensor(dev, &[total_slots], DType::U32)?;

    let up_pre = alloc_zeroed_tensor(dev, &[total_slots, inter_dim], DType::F32)?;
    let gate_pre = if act == MoeActivation::SwiGlu {
        alloc_zeroed_tensor(dev, &[total_slots, inter_dim], DType::F32)?
    } else {
        alloc_zeroed_tensor(dev, &[1], DType::F32)?
    };
    let act_out = alloc_zeroed_tensor(dev, &[total_slots, inter_dim], DType::F32)?;
    let expert_out = alloc_zeroed_tensor(dev, &[total_slots, hidden_dim], DType::F32)?;
    let y_out = alloc_zeroed_tensor(dev, &[n_tokens, hidden_dim], DType::F32)?;

    let ops_fwd = Arc::clone(&ops);
    let act_count = total_slots * inter_dim;
    if let Some(ref wg_f32) = w_gate_f32 {
        dev.enqueue_custom(
            &[&x_f32, &logits_f32, wg_f32, &w_up_f32, &w_down_f32],
            &[
                &softmax_probs,   // w[0]
                &lse_out,         // w[1]
                &topk_ids,        // w[2]
                &topk_weights,    // w[3]
                &expert_counts,   // w[4]
                &expert_prob_sum, // w[5]
                &z_loss_accum,    // w[6]
                &expert_offsets,  // w[7]
                &expert_cursor,   // w[8]
                &tile_expert,     // w[9]
                &tile_start,      // w[10]
                &tile_rows,       // w[11]
                &tile_count,      // w[12]
                &losses_out,      // w[13]
                &perm_x,          // w[14]
                &tok_k_to_slot,   // w[15]
                &perm_to_tok,     // w[16]
                &gate_pre,        // w[17]
                &up_pre,          // w[18]
                &act_out,         // w[19]
                &expert_out,      // w[20]
                &y_out,           // w[21]
            ],
            move |batch, r, w| {
                ops_fwd.router_topk_softmax_fwd(
                    batch, r[1], w[0], w[1], w[2], w[3], w[4], w[5], w[6], router_p,
                )?;
                batch.barrier()?;
                ops_fwd.expert_prefix_tiles(
                    batch, w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12], w[13], router_p,
                )?;
                batch.barrier()?;
                ops_fwd
                    .permute_tokens(batch, r[0], w[2], w[7], w[8], w[14], w[15], w[16], perm_p)?;
                batch.barrier()?;
                ops_fwd.grouped_gemm_fwd(
                    batch, w[14], r[2], w[9], w[10], w[11], w[12], w[17], up_gemm_p,
                )?;
                ops_fwd.grouped_gemm_fwd(
                    batch, w[14], r[3], w[9], w[10], w[11], w[12], w[18], up_gemm_p,
                )?;
                batch.barrier()?;
                ops_fwd.swiglu_act_fwd(batch, w[17], w[18], w[19], act_count)?;
                batch.barrier()?;
                ops_fwd.grouped_gemm_fwd(
                    batch,
                    w[19],
                    r[4],
                    w[9],
                    w[10],
                    w[11],
                    w[12],
                    w[20],
                    down_gemm_p,
                )?;
                batch.barrier()?;
                ops_fwd.unpermute_combine_fwd(batch, w[20], w[15], w[3], w[21], perm_p)?;
                Ok(())
            },
        )?;
    } else {
        dev.enqueue_custom(
            &[&x_f32, &logits_f32, &w_up_f32, &w_down_f32],
            &[
                &softmax_probs,   // w[0]
                &lse_out,         // w[1]
                &topk_ids,        // w[2]
                &topk_weights,    // w[3]
                &expert_counts,   // w[4]
                &expert_prob_sum, // w[5]
                &z_loss_accum,    // w[6]
                &expert_offsets,  // w[7]
                &expert_cursor,   // w[8]
                &tile_expert,     // w[9]
                &tile_start,      // w[10]
                &tile_rows,       // w[11]
                &tile_count,      // w[12]
                &losses_out,      // w[13]
                &perm_x,          // w[14]
                &tok_k_to_slot,   // w[15]
                &perm_to_tok,     // w[16]
                &up_pre,          // w[17]
                &act_out,         // w[18]
                &expert_out,      // w[19]
                &y_out,           // w[20]
            ],
            move |batch, r, w| {
                ops_fwd.router_topk_softmax_fwd(
                    batch, r[1], w[0], w[1], w[2], w[3], w[4], w[5], w[6], router_p,
                )?;
                batch.barrier()?;
                ops_fwd.expert_prefix_tiles(
                    batch, w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12], w[13], router_p,
                )?;
                batch.barrier()?;
                ops_fwd
                    .permute_tokens(batch, r[0], w[2], w[7], w[8], w[14], w[15], w[16], perm_p)?;
                batch.barrier()?;
                ops_fwd.grouped_gemm_fwd(
                    batch, w[14], r[2], w[9], w[10], w[11], w[12], w[17], up_gemm_p,
                )?;
                batch.barrier()?;
                match act {
                    MoeActivation::Relu2 => {
                        ops_fwd.relu2_act_fwd(batch, w[17], w[18], act_count)?;
                    }
                    MoeActivation::Silu | MoeActivation::SwiGlu => {
                        ops_fwd.silu_act_fwd(batch, w[17], w[18], act_count)?;
                    }
                }
                batch.barrier()?;
                ops_fwd.grouped_gemm_fwd(
                    batch,
                    w[18],
                    r[3],
                    w[9],
                    w[10],
                    w[11],
                    w[12],
                    w[19],
                    down_gemm_p,
                )?;
                batch.barrier()?;
                ops_fwd.unpermute_combine_fwd(batch, w[19], w[15], w[3], w[20], perm_p)?;
                Ok(())
            },
        )?;
    }

    let y_final = if orig_dtype == DType::F32 {
        y_out
    } else {
        y_out.to_dtype(orig_dtype)?
    };
    let aux_scalar_t = losses_out.narrow(0, 0, 1)?;
    let z_scalar_t = losses_out.narrow(0, 1, 1)?;

    let grad_active = is_grad_enabled();

    // Main output GradNode -> [x, router_logits, w_up, w_down, (optional) w_gate]
    let any_main_grad = grad_active
        && (x.requires_grad()
            || router_logits.requires_grad()
            || w_up.requires_grad()
            || w_down.requires_grad()
            || w_gate.is_some_and(Variable::requires_grad));

    let out_node = any_main_grad.then(|| {
        let mut parents = vec![
            x.clone(),
            router_logits.clone(),
            w_up.clone(),
            w_down.clone(),
        ];
        if let Some(wg) = w_gate {
            parents.push(wg.clone());
        }
        let ops_bwd = Arc::clone(&ops);
        let s_probs = softmax_probs.clone();
        let s_lse = lse_out.clone();
        let s_topk_ids = topk_ids.clone();
        let s_topk_w = topk_weights.clone();
        let s_counts = expert_counts.clone();
        let s_tile_e = tile_expert.clone();
        let s_tile_s = tile_start.clone();
        let s_tile_r = tile_rows.clone();
        let s_tile_c = tile_count.clone();
        let s_perm_x = perm_x.clone();
        let s_tok_slot = tok_k_to_slot.clone();
        let s_gate_pre = gate_pre.clone();
        let s_up_pre = up_pre.clone();
        let s_act_out = act_out.clone();
        let s_expert_out = expert_out.clone();
        let s_w_up = w_up_f32.clone();
        let s_w_down = w_down_f32.clone();
        let s_w_gate = w_gate_f32.clone();
        let x_dt = x.dtype();
        let r_dt = router_logits.dtype();
        let wu_dt = w_up.dtype();
        let wd_dt = w_down.dtype();
        let wg_dt = w_gate.map(Variable::dtype);

        Arc::new(GradNode::new(
            "FusedGroupedMoe",
            parents,
            move |grad_out: &Variable<B>| {
                let d = grad_out.device();
                let dy_f32 = grad_out.data().to_dtype(DType::F32)?.contiguous()?;

                let d_expert_out = alloc_zeroed_tensor(d, &[total_slots, hidden_dim], DType::F32)?;
                let d_topk_w = alloc_zeroed_tensor(d, &[n_tokens, top_k], DType::F32)?;
                let d_act_out = alloc_zeroed_tensor(d, &[total_slots, inter_dim], DType::F32)?;
                let d_up_pre = alloc_zeroed_tensor(d, &[total_slots, inter_dim], DType::F32)?;
                let d_gate_pre = if act == MoeActivation::SwiGlu {
                    alloc_zeroed_tensor(d, &[total_slots, inter_dim], DType::F32)?
                } else {
                    alloc_zeroed_tensor(d, &[1], DType::F32)?
                };
                let d_perm_x = alloc_zeroed_tensor(d, &[total_slots, hidden_dim], DType::F32)?;
                let d_x = alloc_zeroed_tensor(d, &[n_tokens, hidden_dim], DType::F32)?;
                let d_w_down =
                    alloc_zeroed_tensor(d, &[n_experts, hidden_dim, inter_dim], DType::F32)?;
                let d_w_up =
                    alloc_zeroed_tensor(d, &[n_experts, inter_dim, hidden_dim], DType::F32)?;
                let d_w_gate = if act == MoeActivation::SwiGlu {
                    alloc_zeroed_tensor(d, &[n_experts, inter_dim, hidden_dim], DType::F32)?
                } else {
                    alloc_zeroed_tensor(d, &[1], DType::F32)?
                };
                let d_router = alloc_zeroed_tensor(d, &[n_tokens, n_experts], DType::F32)?;

                let ops_k = Arc::clone(&ops_bwd);
                if let Some(ref wg_t) = s_w_gate {
                    let up_gemm_accum = MoeGroupedGemmParams {
                        act_mode: 1,
                        ..up_gemm_p
                    };
                    d.enqueue_custom(
                        &[
                            &dy_f32,       // r[0]
                            &s_expert_out, // r[1]
                            &s_tok_slot,   // r[2]
                            &s_topk_w,     // r[3]
                            &s_w_down,     // r[4]
                            &s_act_out,    // r[5]
                            &s_gate_pre,   // r[6]
                            &s_up_pre,     // r[7]
                            wg_t,          // r[8]
                            &s_w_up,       // r[9]
                            &s_perm_x,     // r[10]
                            &s_tile_e,     // r[11]
                            &s_tile_s,     // r[12]
                            &s_tile_r,     // r[13]
                            &s_tile_c,     // r[14]
                            &s_probs,      // r[15]
                            &s_lse,        // r[16]
                            &s_topk_ids,   // r[17]
                            &s_counts,     // r[18]
                        ],
                        &[
                            &d_expert_out, // w[0]
                            &d_topk_w,     // w[1]
                            &d_act_out,    // w[2]
                            &d_w_down,     // w[3]
                            &d_gate_pre,   // w[4]
                            &d_up_pre,     // w[5]
                            &d_perm_x,     // w[6]
                            &d_w_gate,     // w[7]
                            &d_w_up,       // w[8]
                            &d_x,          // w[9]
                            &d_router,     // w[10]
                        ],
                        move |batch, r, w| {
                            ops_k.unpermute_combine_bwd(
                                batch, r[0], r[1], r[2], r[3], w[0], w[1], perm_p,
                            )?;
                            batch.barrier()?;
                            ops_k.grouped_gemm_bwd_dx(
                                batch,
                                w[0],
                                r[4],
                                r[11],
                                r[12],
                                r[13],
                                r[14],
                                w[2],
                                down_gemm_p,
                            )?;
                            ops_k.grouped_gemm_bwd_dw(
                                batch,
                                w[0],
                                r[5],
                                r[11],
                                r[12],
                                r[13],
                                r[14],
                                w[3],
                                down_gemm_p,
                            )?;
                            batch.barrier()?;
                            ops_k.swiglu_act_bwd(batch, r[6], r[7], w[2], w[4], w[5], act_count)?;
                            batch.barrier()?;
                            ops_k.grouped_gemm_bwd_dx(
                                batch, w[4], r[8], r[11], r[12], r[13], r[14], w[6], up_gemm_p,
                            )?;
                            batch.barrier()?;
                            ops_k.grouped_gemm_bwd_dx(
                                batch,
                                w[5],
                                r[9],
                                r[11],
                                r[12],
                                r[13],
                                r[14],
                                w[6],
                                up_gemm_accum,
                            )?;
                            ops_k.grouped_gemm_bwd_dw(
                                batch, w[4], r[10], r[11], r[12], r[13], r[14], w[7], up_gemm_p,
                            )?;
                            ops_k.grouped_gemm_bwd_dw(
                                batch, w[5], r[10], r[11], r[12], r[13], r[14], w[8], up_gemm_p,
                            )?;
                            batch.barrier()?;
                            ops_k.unpermute_dx(batch, w[6], r[2], w[9], perm_p)?;
                            ops_k.router_bwd(
                                batch,
                                r[15],
                                r[16],
                                r[17],
                                r[3],
                                w[1],
                                r[18],
                                w[10],
                                router_p_main_bwd,
                            )?;
                            Ok(())
                        },
                    )?;
                } else {
                    d.enqueue_custom(
                        &[
                            &dy_f32,       // r[0]
                            &s_expert_out, // r[1]
                            &s_tok_slot,   // r[2]
                            &s_topk_w,     // r[3]
                            &s_w_down,     // r[4]
                            &s_act_out,    // r[5]
                            &s_up_pre,     // r[6]
                            &s_w_up,       // r[7]
                            &s_perm_x,     // r[8]
                            &s_tile_e,     // r[9]
                            &s_tile_s,     // r[10]
                            &s_tile_r,     // r[11]
                            &s_tile_c,     // r[12]
                            &s_probs,      // r[13]
                            &s_lse,        // r[14]
                            &s_topk_ids,   // r[15]
                            &s_counts,     // r[16]
                        ],
                        &[
                            &d_expert_out, // w[0]
                            &d_topk_w,     // w[1]
                            &d_act_out,    // w[2]
                            &d_w_down,     // w[3]
                            &d_up_pre,     // w[4]
                            &d_perm_x,     // w[5]
                            &d_w_up,       // w[6]
                            &d_x,          // w[7]
                            &d_router,     // w[8]
                        ],
                        move |batch, r, w| {
                            ops_k.unpermute_combine_bwd(
                                batch, r[0], r[1], r[2], r[3], w[0], w[1], perm_p,
                            )?;
                            batch.barrier()?;
                            ops_k.grouped_gemm_bwd_dx(
                                batch,
                                w[0],
                                r[4],
                                r[9],
                                r[10],
                                r[11],
                                r[12],
                                w[2],
                                down_gemm_p,
                            )?;
                            ops_k.grouped_gemm_bwd_dw(
                                batch,
                                w[0],
                                r[5],
                                r[9],
                                r[10],
                                r[11],
                                r[12],
                                w[3],
                                down_gemm_p,
                            )?;
                            batch.barrier()?;
                            match act {
                                MoeActivation::Relu2 => {
                                    ops_k.relu2_act_bwd(batch, r[6], w[2], w[4], act_count)?;
                                }
                                MoeActivation::Silu | MoeActivation::SwiGlu => {
                                    ops_k.silu_act_bwd(batch, r[6], w[2], w[4], act_count)?;
                                }
                            }
                            batch.barrier()?;
                            ops_k.grouped_gemm_bwd_dx(
                                batch, w[4], r[7], r[9], r[10], r[11], r[12], w[5], up_gemm_p,
                            )?;
                            ops_k.grouped_gemm_bwd_dw(
                                batch, w[4], r[8], r[9], r[10], r[11], r[12], w[6], up_gemm_p,
                            )?;
                            batch.barrier()?;
                            ops_k.unpermute_dx(batch, w[5], r[2], w[7], perm_p)?;
                            ops_k.router_bwd(
                                batch,
                                r[13],
                                r[14],
                                r[15],
                                r[3],
                                w[1],
                                r[16],
                                w[8],
                                router_p_main_bwd,
                            )?;
                            Ok(())
                        },
                    )?;
                }

                let cast = |t: Tensor<B>, dt: DType| -> Result<Variable<B>> {
                    Ok(Variable::constant(if dt == DType::F32 {
                        t
                    } else {
                        t.to_dtype(dt)?
                    }))
                };
                let mut grads = vec![
                    Some(cast(d_x, x_dt)?),
                    Some(cast(d_router, r_dt)?),
                    Some(cast(d_w_up, wu_dt)?),
                    Some(cast(d_w_down, wd_dt)?),
                ];
                if let Some(dt) = wg_dt {
                    grads.push(Some(cast(d_w_gate, dt)?));
                }
                Ok(grads)
            },
        ))
    });

    // Zero-sync GradNode for aux_loss -> [router_logits]
    let router_needs_grad = grad_active && router_logits.requires_grad();
    let aux_node = router_needs_grad.then(|| {
        let ops_aux = Arc::clone(&ops);
        let s_probs = softmax_probs.clone();
        let s_lse = lse_out.clone();
        let s_counts = expert_counts.clone();
        let r_dt = router_logits.dtype();
        Arc::new(GradNode::new(
            "FusedGroupedMoeAuxLoss",
            vec![router_logits.clone()],
            move |g_aux: &Variable<B>| {
                let d = g_aux.device();
                let d_aux = g_aux.data().to_dtype(DType::F32)?.contiguous()?;
                let d_zero = alloc_zeroed_tensor(d, &[1], DType::F32)?;
                let d_router = alloc_zeroed_tensor(d, &[n_tokens, n_experts], DType::F32)?;
                let ops_k = Arc::clone(&ops_aux);
                d.enqueue_custom(
                    &[&s_probs, &s_lse, &s_counts, &d_aux, &d_zero],
                    &[&d_router],
                    move |batch, r, w| {
                        ops_k
                            .router_loss_bwd(batch, r[0], r[1], r[2], r[3], r[4], w[0], router_p)?;
                        Ok(())
                    },
                )?;
                let out = if r_dt == DType::F32 {
                    d_router
                } else {
                    d_router.to_dtype(r_dt)?
                };
                Ok(vec![Some(Variable::constant(out))])
            },
        ))
    });

    // Zero-sync GradNode for z_loss -> [router_logits]
    let z_node = router_needs_grad.then(|| {
        let ops_z = Arc::clone(&ops);
        let s_probs = softmax_probs;
        let s_lse = lse_out;
        let s_counts = expert_counts;
        let r_dt = router_logits.dtype();
        Arc::new(GradNode::new(
            "FusedGroupedMoeZLoss",
            vec![router_logits.clone()],
            move |g_z: &Variable<B>| {
                let d = g_z.device();
                let d_zero = alloc_zeroed_tensor(d, &[1], DType::F32)?;
                let d_z = g_z.data().to_dtype(DType::F32)?.contiguous()?;
                let d_router = alloc_zeroed_tensor(d, &[n_tokens, n_experts], DType::F32)?;
                let ops_k = Arc::clone(&ops_z);
                d.enqueue_custom(
                    &[&s_probs, &s_lse, &s_counts, &d_zero, &d_z],
                    &[&d_router],
                    move |batch, r, w| {
                        ops_k
                            .router_loss_bwd(batch, r[0], r[1], r[2], r[3], r[4], w[0], router_p)?;
                        Ok(())
                    },
                )?;
                let out = if r_dt == DType::F32 {
                    d_router
                } else {
                    d_router.to_dtype(r_dt)?
                };
                Ok(vec![Some(Variable::constant(out))])
            },
        ))
    });

    Ok(GroupedMoeOutput {
        output: Variable::from_op(y_final, out_node),
        aux_loss: Variable::from_op(aux_scalar_t, aux_node),
        z_loss: Variable::from_op(z_scalar_t, z_node),
    })
}
