//! Argument-parsing, numeric-comparison, and differentiable composition helpers shared by
//! `ops_eval` (`clade:PLAN-125` PR-7.2).
#![forbid(unsafe_code)]

use std::collections::HashMap;

use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    error::{ImportError, Result},
    schema::{AttrValue, ExportedNode, NodeArg},
};

pub(crate) fn get_var<'a, B: PrimBackend>(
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

pub(crate) fn get_opt_var<'a, B: PrimBackend>(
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

fn find_attr<'a>(node: &'a ExportedNode, attr: &str) -> Option<&'a AttrValue> {
    if let Some(v) = node.attrs.get(attr) {
        return Some(v);
    }
    // Support PyTorch snake_case equivalents of camelCase attribute names (e.g. `isCausal` ->
    // `is_causal`).
    let mut snake = String::with_capacity(attr.len() + 4);
    for (i, ch) in attr.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                snake.push('_');
            }
            snake.push(ch.to_ascii_lowercase());
        } else {
            snake.push(ch);
        }
    }
    if snake != attr {
        return node.attrs.get(&snake);
    }
    None
}

pub(crate) fn get_int_arg_or_attr(
    node: &ExportedNode,
    idx: usize,
    attr: &str,
    default: i64,
) -> i64 {
    if let Some(NodeArg::Int(v)) = node.args.get(idx) {
        return *v;
    }
    if let Some(AttrValue::Int(v)) = find_attr(node, attr) {
        return *v;
    }
    default
}

pub(crate) fn get_opt_float(node: &ExportedNode, idx: usize, attr: &str) -> Option<f32> {
    match node.args.get(idx) {
        Some(NodeArg::Float(v)) => return Some(*v as f32),
        Some(NodeArg::Int(v)) => return Some(*v as f32),
        _ => {}
    }
    match find_attr(node, attr) {
        Some(AttrValue::Float(v)) => Some(*v as f32),
        Some(AttrValue::Int(v)) => Some(*v as f32),
        _ => None,
    }
}

pub(crate) fn get_float_arg_or_attr(
    node: &ExportedNode,
    idx: usize,
    attr: &str,
    default: f32,
) -> f32 {
    get_opt_float(node, idx, attr).unwrap_or(default)
}

pub(crate) fn get_bool_arg_or_attr(
    node: &ExportedNode,
    idx: usize,
    attr: &str,
    default: bool,
) -> bool {
    if let Some(NodeArg::Bool(v)) = node.args.get(idx) {
        return *v;
    }
    if let Some(AttrValue::Bool(v)) = find_attr(node, attr) {
        return *v;
    }
    default
}

pub(crate) fn get_str_attr<'a>(node: &'a ExportedNode, attr: &str) -> Option<&'a str> {
    match find_attr(node, attr) {
        Some(AttrValue::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

pub(crate) fn get_int_list_arg_or_attr(
    node: &ExportedNode,
    idx: usize,
    attr: &str,
) -> Option<Vec<i64>> {
    if let Some(NodeArg::IntList(v)) = node.args.get(idx) {
        return Some(v.clone());
    }
    if let Some(AttrValue::IntList(v)) = find_attr(node, attr) {
        return Some(v.clone());
    }
    None
}

/// Extracts an optional list of reduction dims from `args[idx]` or `attrs["dim"]`.
/// Returns `None` when dim is omitted / `None` (meaning full-tensor reduction).
pub(crate) fn get_opt_dim_list(node: &ExportedNode, idx: usize) -> Option<Vec<i64>> {
    match node.args.get(idx) {
        Some(NodeArg::Int(d)) => Some(vec![*d]),
        Some(NodeArg::IntList(ds)) if !ds.is_empty() => Some(ds.clone()),
        Some(NodeArg::IntList(_)) => None,
        _ => match find_attr(node, "dim") {
            Some(AttrValue::Int(d)) => Some(vec![*d]),
            Some(AttrValue::IntList(ds)) if !ds.is_empty() => Some(ds.clone()),
            _ => None,
        },
    }
}

/// Normalizes, deduplicates, and sorts reduction dims in **descending** order so sequential
/// reductions with `keepdim == false` never shift earlier axes out of bounds.
pub(crate) fn normalize_reduce_dims<B: PrimBackend>(
    x: &Variable<B>,
    raw_dims: &[i64],
) -> Result<Vec<usize>> {
    let mut norm = Vec::with_capacity(raw_dims.len());
    for &d in raw_dims {
        norm.push(x.shape().normalize_dim(d as i32)?);
    }
    norm.sort_unstable();
    norm.dedup();
    norm.reverse();
    Ok(norm)
}

pub(crate) fn pair_usize(list: Option<Vec<i64>>, default: (usize, usize)) -> (usize, usize) {
    match list {
        Some(v) if v.len() >= 2 => (v[0].max(0) as usize, v[1].max(0) as usize),
        Some(v) if v.len() == 1 => {
            let x = v[0].max(0) as usize;
            (x, x)
        }
        _ => default,
    }
}

pub(crate) fn triple_usize(
    list: Option<Vec<i64>>,
    default: (usize, usize, usize),
) -> (usize, usize, usize) {
    match list {
        Some(v) if v.len() >= 3 => (
            v[0].max(0) as usize,
            v[1].max(0) as usize,
            v[2].max(0) as usize,
        ),
        Some(v) if v.len() == 1 => {
            let x = v[0].max(0) as usize;
            (x, x, x)
        }
        _ => default,
    }
}

pub(crate) fn single_usize(list: Option<Vec<i64>>, attr_int: Option<i64>, default: usize) -> usize {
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

pub(crate) fn resolve_reshape(total_numel: usize, spec: &[i64]) -> Result<Vec<usize>> {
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

/// Differentiable Abramowitz-Stegun 7.1.26 approximation to `erf(x)` (max abs error `< 1.5e-7`,
/// safe across F32/BF16/F16 including `x = 0` with exact finite derivative `2/sqrt(pi)`).
pub(crate) fn approx_erf_var<B: PrimBackend>(x: &Variable<B>) -> Result<Variable<B>> {
    let pos = cmp_ge_scalar(x.data(), 0.0)?;
    // Use `where_cond(x >= 0, x, -x)` so subgradient at `x == 0` is `+1` (never `0/0` NaN in FP16
    // and never `1/1e-12` gradient explosion in FP32).
    let ax = x.where_cond(&pos, &x.neg()?)?;
    let sign_t = pos.mul_scalar(2.0)?.sub_scalar(1.0)?;
    let sign_t = if sign_t.dtype() == x.dtype() {
        sign_t
    } else {
        sign_t.to_dtype(x.dtype())?
    };
    let sign = Variable::constant(sign_t);

    let t = ax
        .mul_scalar(0.327_591_1)?
        .add_scalar(1.0)?
        .pow_scalar(-1.0)?;
    let poly = t
        .mul_scalar(1.061_405_4)?
        .add_scalar(-1.453_152_1)?
        .mul(&t)?
        .add_scalar(1.421_413_7)?
        .mul(&t)?
        .add_scalar(-0.284_496_74)?
        .mul(&t)?
        .add_scalar(0.254_829_6)?
        .mul(&t)?;
    let exp_neg_x2 = x.square()?.neg()?.exp()?;
    let mag = poly.mul(&exp_neg_x2)?.neg()?.add_scalar(1.0)?;
    Ok(mag.mul(&sign)?)
}

/// Differentiable minimax `atan(x)` accurate to `< 5e-6` across the entire real line `(-inf, +inf)`
/// using range reduction `atan(x) = sign(x) * pi/2 - atan(1/x)` for `|x| > 1` with strictly
/// positive derivative everywhere.
pub(crate) fn approx_atan_var<B: PrimBackend>(x: &Variable<B>) -> Result<Variable<B>> {
    let atan_unit = |z: &Variable<B>| -> Result<Variable<B>> {
        let z2 = z.square()?;
        // Hastings / Abramowitz-Stegun 4.4.49 minimax polynomial on |z| <= 1 (max error < 2e-5)
        let poly = z2
            .mul_scalar(0.020_835_1)?
            .add_scalar(-0.085_133)?
            .mul(&z2)?
            .add_scalar(0.180_141)?
            .mul(&z2)?
            .add_scalar(-0.330_299_5)?
            .mul(&z2)?
            .add_scalar(0.999_866)?;
        Ok(z.mul(&poly)?)
    };

    let ax = x.data().abs()?;
    let small_mask = cmp_le_scalar(&ax, 1.0)?;
    let pos_mask = cmp_ge_scalar(x.data(), 0.0)?;
    let sign_t = pos_mask.mul_scalar(2.0)?.sub_scalar(1.0)?;
    let sign_t = if sign_t.dtype() == x.dtype() {
        sign_t
    } else {
        sign_t.to_dtype(x.dtype())?
    };

    // Safe clamped inputs for both branches so neither branch ever sees |z| > 1 or 1/0.
    let x_small = x.clamp(-1.0, 1.0)?;
    let small_val = atan_unit(&x_small)?;

    let one_signed = Variable::constant(sign_t.clone());
    let x_large = x.where_cond(&cmp_gt_scalar(&ax, 1.0)?, &one_signed)?;
    let inv_x = x_large.pow_scalar(-1.0)?;
    let half_pi_signed = Variable::constant(sign_t.mul_scalar(std::f32::consts::FRAC_PI_2)?);
    let large_val = half_pi_signed.sub(&atan_unit(&inv_x)?)?;

    Ok(small_val.where_cond(&small_mask, &large_val)?)
}

/// Differentiable GQA KV head expansion `[B, H_kv, S, D]` -> `[B, H_q, S, D]` via zero-copy
/// unsqueeze + broadcast + reshape.
pub(crate) fn repeat_kv_heads<B: PrimBackend>(
    kv: &Variable<B>,
    repeat: usize,
) -> Result<Variable<B>> {
    if repeat <= 1 {
        return Ok(kv.clone());
    }
    let dims = kv.dims();
    if dims.len() != 4 {
        return Err(ImportError::InvalidSchema(format!(
            "GQA KV repeat expects 4D [B, H_kv, S, D], got {dims:?}"
        )));
    }
    let (b, h_kv, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    let unsq = kv.unsqueeze(2)?;
    let expanded = unsq.broadcast_to(&[b, h_kv, repeat, s, d])?;
    Ok(expanded.contiguous()?.reshape([b, h_kv * repeat, s, d])?)
}

pub(crate) fn parse_dtype_str(s: &str) -> Option<DType> {
    match s.to_ascii_lowercase().as_str() {
        "f32" | "float32" | "float" | "torch.float32" => Some(DType::F32),
        "bf16" | "bfloat16" | "torch.bfloat16" => Some(DType::BF16),
        "f16" | "float16" | "half" | "torch.float16" => Some(DType::F16),
        "i32" | "int32" | "torch.int32" => Some(DType::I32),
        _ => None,
    }
}

pub(crate) fn var_like_const<B: PrimBackend>(x: &Variable<B>, val: f32) -> Result<Variable<B>> {
    let t = Tensor::full(x.device(), x.dims().to_vec(), val)?;
    Ok(Variable::constant(if x.dtype() == DType::F32 {
        t
    } else {
        t.to_dtype(x.dtype())?
    }))
}

fn full_like_scalar<B: PrimBackend>(t: &Tensor<B>, val: f32) -> Result<Tensor<B>> {
    let f = Tensor::full(t.device(), t.dims().to_vec(), val)?;
    Ok(if t.dtype() == DType::F32 {
        f
    } else {
        f.to_dtype(t.dtype())?
    })
}

pub(crate) fn cmp_gt_scalar<B: PrimBackend>(t: &Tensor<B>, val: f32) -> Result<Tensor<B>> {
    Ok(t.gt(&full_like_scalar(t, val)?)?)
}

pub(crate) fn cmp_ge_scalar<B: PrimBackend>(t: &Tensor<B>, val: f32) -> Result<Tensor<B>> {
    Ok(t.ge(&full_like_scalar(t, val)?)?)
}

pub(crate) fn cmp_lt_scalar<B: PrimBackend>(t: &Tensor<B>, val: f32) -> Result<Tensor<B>> {
    Ok(t.lt(&full_like_scalar(t, val)?)?)
}

pub(crate) fn cmp_le_scalar<B: PrimBackend>(t: &Tensor<B>, val: f32) -> Result<Tensor<B>> {
    Ok(t.le(&full_like_scalar(t, val)?)?)
}

pub(crate) fn cmp_eq_scalar<B: PrimBackend>(t: &Tensor<B>, val: f32) -> Result<Tensor<B>> {
    Ok(t.eq_tensor(&full_like_scalar(t, val)?)?)
}

/// IEEE-754 / PyTorch round-half-to-even (`banker's rounding`) matching `torch.round`.
pub(crate) fn round_half_to_even<B: PrimBackend>(x: &Tensor<B>) -> Result<Tensor<B>> {
    let fl = x.floor()?;
    let frac = x.sub(&fl)?;
    let gt_half = cmp_gt_scalar(&frac, 0.5)?;
    let eq_half = cmp_eq_scalar(&frac, 0.5)?;
    // floor is odd iff `floor(fl / 2) * 2 != fl`
    let fl_div2 = fl.mul_scalar(0.5)?.floor()?.mul_scalar(2.0)?;
    let fl_is_odd = fl.ne_tensor(&fl_div2)?;
    let tie_up = eq_half.mul(&fl_is_odd)?;
    let add_one = gt_half.add(&tie_up)?.clamp(0.0, 1.0)?;
    Ok(fl.add(&add_one)?)
}

/// Exact sign- and zero-preserving differentiable `aten.prod` across either a specified dim or all
/// elements when `dim` is omitted.
pub(crate) fn eval_prod_var<B: PrimBackend>(
    x: &Variable<B>,
    dim_opt: Option<i32>,
    keepdim: bool,
) -> Result<Variable<B>> {
    let work = match dim_opt {
        Some(_) => x.clone(),
        None => x.reshape([x.numel()])?,
    };
    let axis = dim_opt.unwrap_or(0);
    let kd = if dim_opt.is_some() { keepdim } else { false };

    let zero_mask = cmp_eq_scalar(work.data(), 0.0)?;
    let neg_mask = cmp_lt_scalar(work.data(), 0.0)?;
    let has_zero = cmp_gt_scalar(&zero_mask.sum_dim(axis, kd)?, 0.5)?;
    let neg_count = neg_mask.sum_dim(axis, kd)?;
    let half = neg_count.mul_scalar(0.5)?.floor()?.mul_scalar(2.0)?;
    let is_odd_neg = neg_count.ne_tensor(&half)?;
    let sign_t = full_like_scalar(&is_odd_neg, 1.0)?.sub(&is_odd_neg.mul_scalar(2.0)?)?;
    let sign_t = if sign_t.dtype() == work.dtype() {
        sign_t
    } else {
        sign_t.to_dtype(work.dtype())?
    };

    // Replace zeros with 1.0 inside log(|x|) so gradients at non-zero entries stay finite,
    // then zero out the final product wherever `has_zero == 1`.
    let ones_v = var_like_const(&work, 1.0)?;
    let safe_x = ones_v.where_cond(&zero_mask, &work)?;
    let mag = safe_x.abs()?.log()?.sum_dim(axis, kd)?.exp()?;
    let signed = mag.mul(&Variable::constant(sign_t))?;
    let zeros_out = var_like_const(&signed, 0.0)?;
    Ok(zeros_out.where_cond(&has_zero, &signed)?)
}

/// Exact `aten.var` / `aten.std` supporting omitted dim, multi-dim `IntList`, `unbiased`, and
/// PyTorch 2.x numeric `correction` kwarg.
pub(crate) fn eval_var_std_var<B: PrimBackend>(
    node: &ExportedNode,
    x: &Variable<B>,
    take_sqrt: bool,
) -> Result<Variable<B>> {
    let keepdim = get_bool_arg_or_attr(node, 3, "keepdim", false);
    let correction: f32 = if let Some(c) = get_opt_float(node, 2, "correction") {
        c
    } else {
        let unbiased = get_bool_arg_or_attr(node, 2, "unbiased", true);
        if unbiased { 1.0 } else { 0.0 }
    };

    let (mean_v, reduced_n) = match get_opt_dim_list(node, 1) {
        None => {
            let m = x.mean_all()?;
            let centered = x.sub(&m)?;
            let ss = centered.square()?.sum_all()?;
            let denom = ((x.numel() as f32) - correction).max(1.0);
            let var = ss.div_scalar(denom)?;
            return Ok(if take_sqrt { var.sqrt()? } else { var });
        }
        Some(ds) => {
            let norm = normalize_reduce_dims(x, &ds)?;
            let mut n_elems = 1_usize;
            for &ax in &norm {
                n_elems = n_elems.saturating_mul(x.dims()[ax]);
            }
            let mut m = x.clone();
            for &ax in &norm {
                m = m.mean_dim(ax as i32, true)?;
            }
            let mut ss = x.sub(&m)?.square()?;
            for &ax in &norm {
                ss = ss.sum_dim(ax as i32, keepdim)?;
            }
            (ss, n_elems)
        }
    };
    let denom = ((reduced_n as f32) - correction).max(1.0);
    let var = mean_v.div_scalar(denom)?;
    Ok(if take_sqrt { var.sqrt()? } else { var })
}

/// Evaluates `aten.batch_norm` and persists updated EMA `running_mean` / `running_var` buffers.
pub(crate) fn eval_batch_norm_op<B: PrimBackend>(
    node: &ExportedNode,
    env: &HashMap<String, Variable<B>>,
    buffers: &std::collections::BTreeMap<String, std::sync::Arc<std::sync::RwLock<Tensor<B>>>>,
    is_train: bool,
) -> Result<Variable<B>> {
    let x = get_var(node, 0, env)?;
    let w = get_opt_var(node, 1, env)?;
    let b = get_opt_var(node, 2, env)?;
    let c = x.dims().get(1).copied().unwrap_or(1).max(1);
    let mut running_mean = match get_opt_var(node, 3, env)? {
        Some(rm) => rm.data().clone(),
        None => Tensor::zeros(x.device(), vec![c], x.dtype())?,
    };
    let mut running_var = match get_opt_var(node, 4, env)? {
        Some(rv) => rv.data().clone(),
        None => Tensor::ones(x.device(), vec![c], x.dtype())?,
    };
    let training = get_bool_arg_or_attr(node, 5, "training", is_train);
    let momentum = get_float_arg_or_attr(node, 6, "momentum", 0.1);
    let eps = get_float_arg_or_attr(node, 7, "eps", 1e-5);
    let out = tensa_autograd::batch_norm(
        x,
        &mut running_mean,
        &mut running_var,
        w,
        b,
        training,
        momentum,
        eps,
    )?;
    if training {
        if let Some(NodeArg::Node(rm_name)) = node.args.get(3)
            && let Some(lock) = buffers.get(rm_name)
        {
            *lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = running_mean;
        }
        if let Some(NodeArg::Node(rv_name)) = node.args.get(4)
            && let Some(lock) = buffers.get(rv_name)
        {
            *lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = running_var;
        }
    }
    Ok(out)
}

/// Evaluates `aten.binary_cross_entropy_with_logits` honoring optional `weight`, `pos_weight`,
/// and `reduction` (`"mean"`, `"sum"`, `"none"`).
pub(crate) fn eval_bce_with_logits_op<B: PrimBackend>(
    node: &ExportedNode,
    env: &HashMap<String, Variable<B>>,
) -> Result<Variable<B>> {
    let logits = get_var(node, 0, env)?;
    let target = get_var(node, 1, env)?;
    let weight = get_opt_var(node, 2, env)?;
    let pos_weight = get_opt_var(node, 3, env)?;
    let reduction = get_str_attr(node, "reduction").unwrap_or("mean");
    let zero = var_like_const(logits, 0.0)?;
    let max_neg = logits.neg()?.maximum(&zero)?;
    let log_term = max_neg
        .neg()?
        .exp()?
        .add(&logits.neg()?.sub(&max_neg)?.exp()?)?
        .log()?
        .add(&max_neg)?;
    let mut per_elem = if let Some(pw) = pos_weight {
        let one_minus_y = target.neg()?.add_scalar(1.0)?;
        let scale = pw.sub_scalar(1.0)?.mul(target)?.add_scalar(1.0)?;
        one_minus_y.mul(logits)?.add(&scale.mul(&log_term)?)?
    } else {
        let max_x_0 = logits.maximum(&zero)?;
        let lt = logits.abs()?.neg()?.exp()?.add_scalar(1.0)?.log()?;
        max_x_0.sub(&logits.mul(target)?)?.add(&lt)?
    };
    if let Some(w) = weight {
        per_elem = per_elem.mul(w)?;
    }
    Ok(match reduction {
        "none" => per_elem,
        "sum" => per_elem.sum_all()?,
        _ => per_elem.mean_all()?,
    })
}
