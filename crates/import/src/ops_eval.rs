//! Full ATen Core IR node evaluator (135 operators) powering [`crate::ImportedModule`]
//! (`clade:DES-545` §5.2, `clade:PLAN-125` PR-7.2).
//!
//! Fixes `aten.gelu(approximate="tanh"|"none")` exact vs tanh semantics,
//! `aten.scaled_dot_product_attention(scale, enable_gqa)` GQA head expansion, and in-place
//! `aten.batch_norm` running-stat persistence.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, RwLock},
};

use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, Conv3dConfig, Variable, adaptive_avg_pool2d, avg_pool2d,
    conv_transpose1d, conv_transpose2d, conv1d, conv2d, conv3d, grid_sample_2d, group_norm,
    layer_norm, max_pool2d, mish, rms_norm, sdpa_general,
};
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    error::{ImportError, Result},
    ops_eval_helpers::{
        approx_atan_var, approx_erf_var, cmp_eq_scalar, cmp_ge_scalar, cmp_gt_scalar,
        cmp_le_scalar, cmp_lt_scalar, eval_batch_norm_op, eval_bce_with_logits_op, eval_prod_var,
        eval_var_std_var, get_bool_arg_or_attr, get_float_arg_or_attr, get_int_arg_or_attr,
        get_int_list_arg_or_attr, get_opt_dim_list, get_opt_float, get_opt_var, get_str_attr,
        get_var, normalize_reduce_dims, pair_usize, parse_dtype_str, repeat_kv_heads,
        resolve_reshape, round_half_to_even, single_usize, triple_usize,
    },
    schema::{AttrValue, ExportedNode, NodeArg, normalize_aten_op},
};

#[allow(clippy::too_many_lines)]
pub(crate) fn eval_aten_node<B: PrimBackend>(
    node: &ExportedNode,
    env: &HashMap<String, Variable<B>>,
    int_inputs: &BTreeMap<String, Tensor<B>>,
    buffers: &BTreeMap<String, Arc<RwLock<Tensor<B>>>>,
    is_train: bool,
) -> Result<Variable<B>> {
    let op = normalize_aten_op(&node.op);
    let out = match op.as_str() {
        // ---- Arithmetic & Elementary Math ----
        "aten.add" => {
            let a = get_var(node, 0, env)?;
            let alpha = get_float_arg_or_attr(node, 2, "alpha", 1.0);
            match node.args.get(1) {
                Some(NodeArg::Float(s)) => a.add_scalar((*s as f32) * alpha)?,
                Some(NodeArg::Int(s)) => a.add_scalar((*s as f32) * alpha)?,
                _ => {
                    let b = get_var(node, 1, env)?;
                    if (alpha - 1.0).abs() > f32::EPSILON {
                        a.add(&b.mul_scalar(alpha)?)?
                    } else {
                        a.add(b)?
                    }
                }
            }
        }
        "aten.sub" => {
            let a = get_var(node, 0, env)?;
            let alpha = get_float_arg_or_attr(node, 2, "alpha", 1.0);
            match node.args.get(1) {
                Some(NodeArg::Float(s)) => a.sub_scalar((*s as f32) * alpha)?,
                Some(NodeArg::Int(s)) => a.sub_scalar((*s as f32) * alpha)?,
                _ => {
                    let b = get_var(node, 1, env)?;
                    if (alpha - 1.0).abs() > f32::EPSILON {
                        a.sub(&b.mul_scalar(alpha)?)?
                    } else {
                        a.sub(b)?
                    }
                }
            }
        }
        "aten.rsub" => {
            let a = get_var(node, 0, env)?;
            let alpha = get_float_arg_or_attr(node, 2, "alpha", 1.0);
            let scaled = if (alpha - 1.0).abs() > f32::EPSILON {
                a.mul_scalar(alpha)?
            } else {
                a.clone()
            };
            match node.args.get(1) {
                Some(NodeArg::Float(s)) => scaled.neg()?.add_scalar(*s as f32)?,
                Some(NodeArg::Int(s)) => scaled.neg()?.add_scalar(*s as f32)?,
                _ => get_var(node, 1, env)?.sub(&scaled)?,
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
        "aten.div" | "aten.true_divide" => {
            let a = get_var(node, 0, env)?;
            match node.args.get(1) {
                Some(NodeArg::Float(s)) => a.div_scalar(*s as f32)?,
                Some(NodeArg::Int(s)) => a.div_scalar(*s as f32)?,
                _ => a.div(get_var(node, 1, env)?)?,
            }
        }
        "aten.floor_divide" => {
            let q = match node.args.get(1) {
                Some(NodeArg::Float(s)) => get_var(node, 0, env)?.div_scalar(*s as f32)?,
                Some(NodeArg::Int(s)) => get_var(node, 0, env)?.div_scalar(*s as f32)?,
                _ => get_var(node, 0, env)?.div(get_var(node, 1, env)?)?,
            };
            Variable::constant(q.data().floor()?)
        }
        "aten.remainder" => {
            let a = get_var(node, 0, env)?;
            match node.args.get(1) {
                Some(NodeArg::Float(s)) => {
                    let s = *s as f32;
                    let q = Variable::constant(a.data().div_scalar(s)?.floor()?);
                    a.sub(&q.mul_scalar(s)?)?
                }
                Some(NodeArg::Int(s)) => {
                    let s = *s as f32;
                    let q = Variable::constant(a.data().div_scalar(s)?.floor()?);
                    a.sub(&q.mul_scalar(s)?)?
                }
                _ => {
                    let b = get_var(node, 1, env)?;
                    let q = Variable::constant(a.data().div(b.data())?.floor()?);
                    a.sub(&q.mul(b)?)?
                }
            }
        }
        "aten.neg" => get_var(node, 0, env)?.neg()?,
        "aten.abs" => get_var(node, 0, env)?.abs()?,
        "aten.sign" => {
            let x = get_var(node, 0, env)?;
            let pos = cmp_gt_scalar(x.data(), 0.0)?;
            let neg = cmp_lt_scalar(x.data(), 0.0)?;
            Variable::constant(pos.sub(&neg)?)
        }
        "aten.exp" => get_var(node, 0, env)?.exp()?,
        "aten.exp2" => get_var(node, 0, env)?
            .mul_scalar(std::f32::consts::LN_2)?
            .exp()?,
        "aten.expm1" => get_var(node, 0, env)?.exp()?.sub_scalar(1.0)?,
        "aten.log" => get_var(node, 0, env)?.log()?,
        "aten.log2" => get_var(node, 0, env)?
            .log()?
            .div_scalar(std::f32::consts::LN_2)?,
        "aten.log10" => get_var(node, 0, env)?
            .log()?
            .div_scalar(std::f32::consts::LN_10)?,
        "aten.log1p" => get_var(node, 0, env)?.add_scalar(1.0)?.log()?,
        "aten.sqrt" => get_var(node, 0, env)?.sqrt()?,
        "aten.rsqrt" => get_var(node, 0, env)?.rsqrt()?,
        "aten.reciprocal" => get_var(node, 0, env)?.pow_scalar(-1.0)?,
        "aten.square" => get_var(node, 0, env)?.square()?,
        "aten.pow" => {
            let a = get_var(node, 0, env)?;
            match node.args.get(1) {
                Some(NodeArg::Node(_)) => a.pow(get_var(node, 1, env)?)?,
                _ => a.pow_scalar(get_float_arg_or_attr(node, 1, "exponent", 2.0))?,
            }
        }
        "aten.sin" => get_var(node, 0, env)?.sin()?,
        "aten.cos" => get_var(node, 0, env)?.cos()?,
        "aten.tan" => {
            let x = get_var(node, 0, env)?;
            x.sin()?.div(&x.cos()?)?
        }
        "aten.erf" => approx_erf_var(get_var(node, 0, env)?)?,
        // ---- Hyperbolic, Rounding, Clamping & Comparisons ----
        "aten.sinh" => {
            let x = get_var(node, 0, env)?;
            x.exp()?.sub(&x.neg()?.exp()?)?.mul_scalar(0.5)?
        }
        "aten.cosh" => {
            let x = get_var(node, 0, env)?;
            x.exp()?.add(&x.neg()?.exp()?)?.mul_scalar(0.5)?
        }
        "aten.tanh" => get_var(node, 0, env)?.tanh()?,
        "aten.atan" => approx_atan_var(get_var(node, 0, env)?)?,
        "aten.floor" => Variable::constant(get_var(node, 0, env)?.data().floor()?),
        "aten.ceil" => Variable::constant(get_var(node, 0, env)?.data().ceil()?),
        "aten.round" => Variable::constant(round_half_to_even(get_var(node, 0, env)?.data())?),
        "aten.trunc" => {
            let x = get_var(node, 0, env)?.data();
            let pos = cmp_ge_scalar(x, 0.0)?;
            let fl = x.floor()?;
            let cl = x.ceil()?;
            Variable::constant(fl.where_cond(&pos, &cl)?)
        }
        "aten.frac" => {
            let x = get_var(node, 0, env)?;
            let xd = x.data();
            let pos = cmp_ge_scalar(xd, 0.0)?;
            let tr = xd.floor()?.where_cond(&pos, &xd.ceil()?)?;
            x.sub(&Variable::constant(tr))?
        }
        "aten.clamp" => {
            let x = get_var(node, 0, env)?;
            let lo = get_opt_float(node, 1, "min").unwrap_or(f32::NEG_INFINITY);
            let hi = get_opt_float(node, 2, "max").unwrap_or(f32::INFINITY);
            x.clamp(lo, hi)?
        }
        "aten.clamp_min" => {
            let x = get_var(node, 0, env)?;
            let lo = get_float_arg_or_attr(node, 1, "min", 0.0);
            x.clamp(lo, f32::INFINITY)?
        }
        "aten.clamp_max" => {
            let x = get_var(node, 0, env)?;
            let hi = get_float_arg_or_attr(node, 1, "max", 1.0);
            x.clamp(f32::NEG_INFINITY, hi)?
        }
        "aten.maximum" => get_var(node, 0, env)?.maximum(get_var(node, 1, env)?)?,
        "aten.minimum" => get_var(node, 0, env)?.minimum(get_var(node, 1, env)?)?,
        "aten.where" => {
            let cond = get_var(node, 0, env)?;
            let a = get_var(node, 1, env)?;
            let b = get_var(node, 2, env)?;
            a.where_cond(cond.data(), b)?
        }
        "aten.masked_fill" => {
            let x = get_var(node, 0, env)?;
            let mask = get_var(node, 1, env)?;
            let val = get_float_arg_or_attr(node, 2, "value", 0.0);
            x.masked_fill(mask.data(), val)?
        }
        "aten.eq" => {
            let a = get_var(node, 0, env)?;
            let t = match node.args.get(1) {
                Some(NodeArg::Float(s)) => cmp_eq_scalar(a.data(), *s as f32)?,
                Some(NodeArg::Int(s)) => cmp_eq_scalar(a.data(), *s as f32)?,
                _ => a.data().eq_tensor(get_var(node, 1, env)?.data())?,
            };
            Variable::constant(t)
        }
        "aten.ne" => {
            let a = get_var(node, 0, env)?;
            let eq = match node.args.get(1) {
                Some(NodeArg::Float(s)) => cmp_eq_scalar(a.data(), *s as f32)?,
                Some(NodeArg::Int(s)) => cmp_eq_scalar(a.data(), *s as f32)?,
                _ => a.data().eq_tensor(get_var(node, 1, env)?.data())?,
            };
            let ones = Tensor::ones(a.device(), eq.dims().to_vec(), eq.dtype())?;
            Variable::constant(ones.sub(&eq)?)
        }
        "aten.gt" => {
            let a = get_var(node, 0, env)?;
            let t = match node.args.get(1) {
                Some(NodeArg::Float(s)) => cmp_gt_scalar(a.data(), *s as f32)?,
                Some(NodeArg::Int(s)) => cmp_gt_scalar(a.data(), *s as f32)?,
                _ => a.data().gt(get_var(node, 1, env)?.data())?,
            };
            Variable::constant(t)
        }
        "aten.ge" => {
            let a = get_var(node, 0, env)?;
            let t = match node.args.get(1) {
                Some(NodeArg::Float(s)) => cmp_ge_scalar(a.data(), *s as f32)?,
                Some(NodeArg::Int(s)) => cmp_ge_scalar(a.data(), *s as f32)?,
                _ => a.data().ge(get_var(node, 1, env)?.data())?,
            };
            Variable::constant(t)
        }
        "aten.lt" => {
            let a = get_var(node, 0, env)?;
            let t = match node.args.get(1) {
                Some(NodeArg::Float(s)) => cmp_lt_scalar(a.data(), *s as f32)?,
                Some(NodeArg::Int(s)) => cmp_lt_scalar(a.data(), *s as f32)?,
                _ => a.data().lt(get_var(node, 1, env)?.data())?,
            };
            Variable::constant(t)
        }
        "aten.le" => {
            let a = get_var(node, 0, env)?;
            let t = match node.args.get(1) {
                Some(NodeArg::Float(s)) => cmp_le_scalar(a.data(), *s as f32)?,
                Some(NodeArg::Int(s)) => cmp_le_scalar(a.data(), *s as f32)?,
                _ => a.data().le(get_var(node, 1, env)?.data())?,
            };
            Variable::constant(t)
        }
        // ---- Activations ----
        "aten.relu" => get_var(node, 0, env)?.relu()?,
        "aten.relu6" => get_var(node, 0, env)?.clamp(0.0, 6.0)?,
        "aten.leaky_relu" => {
            let slope = get_float_arg_or_attr(node, 1, "negativeSlope", 0.01);
            get_var(node, 0, env)?.leaky_relu(slope)?
        }
        "aten.elu" => {
            let x = get_var(node, 0, env)?;
            let alpha = get_float_arg_or_attr(node, 1, "alpha", 1.0);
            let pos = cmp_gt_scalar(x.data(), 0.0)?;
            // Clamp negative branch input <= 0 so `exp(x)` never overflows to +inf for x > 88.7
            // (preventing `0.0 * inf = NaN` in `where_cond` backward).
            let x_neg = x.clamp(f32::NEG_INFINITY, 0.0)?;
            let neg_branch = x_neg.exp()?.sub_scalar(1.0)?.mul_scalar(alpha)?;
            x.where_cond(&pos, &neg_branch)?
        }
        "aten.celu" => {
            let x = get_var(node, 0, env)?;
            let alpha = get_float_arg_or_attr(node, 1, "alpha", 1.0).max(1e-6);
            let pos = cmp_gt_scalar(x.data(), 0.0)?;
            let x_neg = x.clamp(f32::NEG_INFINITY, 0.0)?;
            let neg_branch = x_neg
                .div_scalar(alpha)?
                .exp()?
                .sub_scalar(1.0)?
                .mul_scalar(alpha)?;
            x.where_cond(&pos, &neg_branch)?
        }
        "aten.selu" => {
            const ALPHA: f32 = 1.673_263_2;
            const SCALE: f32 = 1.050_701;
            let x = get_var(node, 0, env)?;
            let pos = cmp_gt_scalar(x.data(), 0.0)?;
            let x_neg = x.clamp(f32::NEG_INFINITY, 0.0)?;
            let neg_branch = x_neg.exp()?.sub_scalar(1.0)?.mul_scalar(ALPHA)?;
            x.where_cond(&pos, &neg_branch)?.mul_scalar(SCALE)?
        }
        "aten.gelu" => {
            // Fixed (`PR-7.2`): honor `approximate = "tanh"` vs PyTorch default exact `erf` GELU!
            let x = get_var(node, 0, env)?;
            match get_str_attr(node, "approximate") {
                Some("tanh") => x.gelu()?,
                _ => {
                    let erf_term = approx_erf_var(&x.mul_scalar(std::f32::consts::FRAC_1_SQRT_2)?)?;
                    x.mul(&erf_term.add_scalar(1.0)?)?.mul_scalar(0.5)?
                }
            }
        }
        "aten.silu" => get_var(node, 0, env)?.silu()?,
        "aten.sigmoid" => get_var(node, 0, env)?.sigmoid()?,
        "aten.hardsigmoid" => {
            let x = get_var(node, 0, env)?;
            x.add_scalar(3.0)?.clamp(0.0, 6.0)?.div_scalar(6.0)?
        }
        "aten.hardswish" => {
            let x = get_var(node, 0, env)?;
            let hs = x.add_scalar(3.0)?.clamp(0.0, 6.0)?.div_scalar(6.0)?;
            x.mul(&hs)?
        }
        "aten.hardtanh" => {
            let x = get_var(node, 0, env)?;
            let lo = get_float_arg_or_attr(node, 1, "minVal", -1.0);
            let hi = get_float_arg_or_attr(node, 2, "maxVal", 1.0);
            x.clamp(lo, hi)?
        }
        "aten.softplus" => {
            let x = get_var(node, 0, env)?;
            let beta = get_float_arg_or_attr(node, 1, "beta", 1.0);
            if (beta - 1.0).abs() > f32::EPSILON {
                x.mul_scalar(beta)?.softplus()?.div_scalar(beta)?
            } else {
                x.softplus()?
            }
        }
        "aten.mish" => mish(get_var(node, 0, env)?)?,
        "aten.glu" => {
            let x = get_var(node, 0, env)?;
            let dim = get_int_arg_or_attr(node, 1, "dim", -1) as i32;
            let halves = x.chunk(2, dim)?;
            if halves.len() != 2 {
                return Err(ImportError::InvalidSchema(format!(
                    "aten.glu '{}' requires even dim size",
                    node.name
                )));
            }
            halves[0].mul(&halves[1].sigmoid()?)?
        }
        "aten.prelu" => {
            let x = get_var(node, 0, env)?;
            let w = get_var(node, 1, env)?;
            let pos = cmp_gt_scalar(x.data(), 0.0)?;
            let neg = x.mul(w)?;
            x.where_cond(&pos, &neg)?
        }
        // ---- Linear Algebra ----
        "aten.mm" | "aten.bmm" | "aten.matmul" => {
            get_var(node, 0, env)?.matmul(get_var(node, 1, env)?)?
        }
        "aten.addmm" => {
            let bias = get_var(node, 0, env)?;
            let a = get_var(node, 1, env)?;
            let b = get_var(node, 2, env)?;
            let beta = get_float_arg_or_attr(node, 3, "beta", 1.0);
            let alpha = get_float_arg_or_attr(node, 4, "alpha", 1.0);
            let prod = a.matmul(b)?;
            let prod = if (alpha - 1.0).abs() > f32::EPSILON {
                prod.mul_scalar(alpha)?
            } else {
                prod
            };
            let bias = if (beta - 1.0).abs() > f32::EPSILON {
                bias.mul_scalar(beta)?
            } else {
                bias.clone()
            };
            prod.add(&bias)?
        }
        "aten.baddbmm" => {
            let input = get_var(node, 0, env)?;
            let b1 = get_var(node, 1, env)?;
            let b2 = get_var(node, 2, env)?;
            let beta = get_float_arg_or_attr(node, 3, "beta", 1.0);
            let alpha = get_float_arg_or_attr(node, 4, "alpha", 1.0);
            let prod = b1.bmm(b2)?.mul_scalar(alpha)?;
            input.mul_scalar(beta)?.add(&prod)?
        }
        "aten.linear" => {
            let x = get_var(node, 0, env)?;
            let w = get_var(node, 1, env)?;
            let bias = get_opt_var(node, 2, env)?;
            x.linear(w, bias)?
        }
        "aten.mv" => {
            let mat = get_var(node, 0, env)?;
            let vec = get_var(node, 1, env)?;
            mat.matmul(&vec.unsqueeze(1)?)?.squeeze(Some(1))?
        }
        "aten.outer" => {
            let a = get_var(node, 0, env)?;
            let b = get_var(node, 1, env)?;
            a.unsqueeze(1)?.matmul(&b.unsqueeze(0)?)?
        }
        // ---- Softmax, Norms, Dropout & Attention ----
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
        "aten.batch_norm" => eval_batch_norm_op(node, env, buffers, is_train)?,
        "aten.group_norm" => {
            let x = get_var(node, 0, env)?;
            let num_groups = get_int_arg_or_attr(node, 1, "numGroups", 1).max(1) as usize;
            let w = get_opt_var(node, 2, env)?;
            let b = get_opt_var(node, 3, env)?;
            let eps = get_float_arg_or_attr(node, 4, "eps", 1e-5);
            group_norm(x, num_groups, w, b, eps)?
        }
        "aten.instance_norm" => {
            let x = get_var(node, 0, env)?;
            let channels = x.dims().get(1).copied().unwrap_or(1).max(1);
            let w = get_opt_var(node, 1, env)?;
            let b = get_opt_var(node, 2, env)?;
            let eps = get_float_arg_or_attr(node, 7, "eps", 1e-5);
            group_norm(x, channels, w, b, eps)?
        }
        "aten.dropout" => {
            let x = get_var(node, 0, env)?;
            let p = get_float_arg_or_attr(node, 1, "p", 0.0);
            x.dropout(p, is_train)?
        }
        "aten.scaled_dot_product_attention" => {
            // Supports both PyTorch positional `(q, k, v, attn_mask, dropout_p, is_causal, scale,
            // enable_gqa)` and tensa shorthand `(q, k, v, attn_mask, is_causal)` +
            // camelCase/snake_case attrs.
            let q = get_var(node, 0, env)?;
            let k = get_var(node, 1, env)?;
            let v = get_var(node, 2, env)?;
            let bias = get_opt_var(node, 3, env)?;
            let is_causal = match (node.args.get(4), node.args.get(5)) {
                (Some(NodeArg::Bool(c)), _) => *c,
                (_, Some(NodeArg::Bool(c))) => *c,
                _ => get_bool_arg_or_attr(node, 5, "isCausal", false),
            };
            let scale = get_opt_float(node, 6, "scale");
            let enable_gqa = get_bool_arg_or_attr(node, 7, "enableGqa", false);
            if q.rank() == 4 && k.rank() == 4 && v.rank() == 4 && q.dims()[1] != k.dims()[1] {
                let h_q = q.dims()[1];
                let h_kv = k.dims()[1];
                if v.dims()[1] != h_kv {
                    return Err(ImportError::InvalidSchema(format!(
                        "SDPA KV head mismatch: K has {h_kv} heads, V has {} heads",
                        v.dims()[1]
                    )));
                }
                if h_kv == 0 || !h_q.is_multiple_of(h_kv) {
                    return Err(ImportError::InvalidSchema(format!(
                        "SDPA GQA head mismatch: H_q={h_q}, H_kv={h_kv} (enable_gqa={enable_gqa})"
                    )));
                }
                let rep = h_q / h_kv;
                let k_exp = repeat_kv_heads(k, rep)?;
                let v_exp = repeat_kv_heads(v, rep)?;
                sdpa_general(q, &k_exp, &v_exp, bias, is_causal, scale)?
            } else {
                sdpa_general(q, k, v, bias, is_causal, scale)?
            }
        }
        // ---- Convolutions, Pooling & Spatial ----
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
        "aten.conv3d" => {
            let x = get_var(node, 0, env)?;
            let w = get_var(node, 1, env)?;
            let b = get_opt_var(node, 2, env)?;
            let stride = triple_usize(get_int_list_arg_or_attr(node, 3, "stride"), (1, 1, 1));
            let padding = triple_usize(get_int_list_arg_or_attr(node, 4, "padding"), (0, 0, 0));
            let dilation = triple_usize(get_int_list_arg_or_attr(node, 5, "dilation"), (1, 1, 1));
            let groups = get_int_arg_or_attr(node, 6, "groups", 1).max(1) as usize;
            conv3d(
                x,
                w,
                b,
                Conv3dConfig {
                    stride,
                    padding,
                    dilation,
                    groups,
                },
            )?
        }
        "aten.conv_transpose1d" => {
            let x = get_var(node, 0, env)?;
            let w = get_var(node, 1, env)?;
            let b = get_opt_var(node, 2, env)?;
            let stride = single_usize(get_int_list_arg_or_attr(node, 3, "stride"), None, 1);
            let padding = single_usize(get_int_list_arg_or_attr(node, 4, "padding"), None, 0);
            let out_pad = single_usize(get_int_list_arg_or_attr(node, 5, "outputPadding"), None, 0);
            let groups = get_int_arg_or_attr(node, 6, "groups", 1).max(1) as usize;
            let dilation = single_usize(get_int_list_arg_or_attr(node, 7, "dilation"), None, 1);
            conv_transpose1d(
                x,
                w,
                b,
                Conv1dConfig {
                    stride,
                    padding,
                    dilation,
                    groups,
                },
                out_pad,
            )?
        }
        "aten.conv_transpose2d" => {
            let x = get_var(node, 0, env)?;
            let w = get_var(node, 1, env)?;
            let b = get_opt_var(node, 2, env)?;
            let stride = pair_usize(get_int_list_arg_or_attr(node, 3, "stride"), (1, 1));
            let padding = pair_usize(get_int_list_arg_or_attr(node, 4, "padding"), (0, 0));
            let out_pad = pair_usize(get_int_list_arg_or_attr(node, 5, "outputPadding"), (0, 0));
            let groups = get_int_arg_or_attr(node, 6, "groups", 1).max(1) as usize;
            let dilation = pair_usize(get_int_list_arg_or_attr(node, 7, "dilation"), (1, 1));
            conv_transpose2d(
                x,
                w,
                b,
                Conv2dConfig {
                    stride,
                    padding,
                    dilation,
                    groups,
                },
                out_pad,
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
        "aten.grid_sampler_2d" => {
            let x = get_var(node, 0, env)?;
            let grid = get_var(node, 1, env)?;
            let align = get_bool_arg_or_attr(node, 4, "alignCorners", false);
            grid_sample_2d(x, grid, align)?
        }
        "aten.pad" => {
            let x = get_var(node, 0, env)?;
            let pad_flat = get_int_list_arg_or_attr(node, 1, "pad").unwrap_or_default();
            let val = get_float_arg_or_attr(node, 2, "value", 0.0);
            // PyTorch pad order: (last_left, last_right, second_last_left, second_last_right, ...)
            let rank = x.rank();
            let mut pads = vec![(0_usize, 0_usize); rank];
            for (pair_idx, ch) in pad_flat.as_chunks::<2>().0.iter().enumerate() {
                if let Some(axis) = rank.checked_sub(1 + pair_idx) {
                    pads[axis] = (ch[0].max(0) as usize, ch[1].max(0) as usize);
                }
            }
            x.pad(&pads, val)?
        }
        // ---- Views, Structural & Indexing ----
        "aten.reshape" | "aten.view" => {
            let x = get_var(node, 0, env)?;
            let spec = get_int_list_arg_or_attr(node, 1, "shape").ok_or_else(|| {
                ImportError::InvalidSchema(format!("node '{}' missing target shape", node.name))
            })?;
            let target = resolve_reshape(x.numel(), &spec)?;
            x.reshape(target)?
        }
        "aten.t" => get_var(node, 0, env)?.t()?,
        "aten.transpose" => {
            let x = get_var(node, 0, env)?;
            let d0 = get_int_arg_or_attr(node, 1, "dim0", -2) as i32;
            let d1 = get_int_arg_or_attr(node, 2, "dim1", -1) as i32;
            x.transpose(d0, d1)?
        }
        "aten.permute" => {
            let x = get_var(node, 0, env)?;
            let raw = get_int_list_arg_or_attr(node, 1, "dims").ok_or_else(|| {
                ImportError::InvalidSchema(format!("node '{}' missing permute dims", node.name))
            })?;
            let mut order = Vec::with_capacity(raw.len());
            for d in raw {
                order.push(x.shape().normalize_dim(d as i32)?);
            }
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
        "aten.slice" => {
            let x = get_var(node, 0, env)?;
            let dim = get_int_arg_or_attr(node, 1, "dim", 0) as i32;
            let norm_dim = x.shape().normalize_dim(dim)?;
            let dim_len = x.dims()[norm_dim] as i64;
            let mut start = get_int_arg_or_attr(node, 2, "start", 0);
            let mut end = get_int_arg_or_attr(node, 3, "end", dim_len);
            if start < 0 {
                start = (dim_len + start).max(0);
            }
            if end < 0 {
                end = (dim_len + end).max(0);
            }
            let s_clamped = start.min(dim_len);
            let e_clamped = end.min(dim_len).max(s_clamped);
            x.narrow(dim, s_clamped as usize, (e_clamped - s_clamped) as usize)?
        }
        "aten.select" => {
            let x = get_var(node, 0, env)?;
            let dim = get_int_arg_or_attr(node, 1, "dim", 0) as i32;
            let norm_dim = x.shape().normalize_dim(dim)?;
            let dim_len = x.dims()[norm_dim] as i64;
            let mut idx = get_int_arg_or_attr(node, 2, "index", 0);
            if idx < 0 {
                idx += dim_len;
            }
            if idx < 0 || idx >= dim_len {
                return Err(ImportError::InvalidSchema(format!(
                    "aten.select '{}' index {idx} out of bounds for dim {norm_dim} (len={dim_len})",
                    node.name
                )));
            }
            x.narrow(dim, idx as usize, 1)?.squeeze(Some(dim))?
        }
        "aten.split" => {
            let x = get_var(node, 0, env)?;
            let split_size = get_int_arg_or_attr(node, 1, "splitSize", 1).max(1) as usize;
            let dim = get_int_arg_or_attr(node, 2, "dim", 0) as i32;
            let idx = get_int_arg_or_attr(node, 3, "index", 0).max(0) as usize;
            let parts = x.split(split_size, dim)?;
            parts
                .into_iter()
                .nth(idx)
                .ok_or_else(|| ImportError::InvalidSchema(format!("split index {idx} OOB")))?
        }
        "aten.chunk" => {
            let x = get_var(node, 0, env)?;
            let chunks = get_int_arg_or_attr(node, 1, "chunks", 2).max(1) as usize;
            let dim = get_int_arg_or_attr(node, 2, "dim", 0) as i32;
            let idx = get_int_arg_or_attr(node, 3, "index", 0).max(0) as usize;
            let parts = x.chunk(chunks, dim)?;
            parts
                .into_iter()
                .nth(idx)
                .ok_or_else(|| ImportError::InvalidSchema(format!("chunk index {idx} OOB")))?
        }
        "aten.cat" | "aten.stack" => {
            let names = match node.args.first() {
                Some(NodeArg::NodeList(l)) => l,
                _ => {
                    return Err(ImportError::InvalidSchema(format!(
                        "{op} '{}' requires NodeList arg[0]",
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
            if op == "aten.cat" {
                Variable::cat(&vars, dim)?
            } else {
                Variable::stack(&vars, dim)?
            }
        }
        "aten.expand" => {
            let x = get_var(node, 0, env)?;
            let spec = get_int_list_arg_or_attr(node, 1, "size").ok_or_else(|| {
                ImportError::InvalidSchema(format!("aten.expand '{}' missing size", node.name))
            })?;
            let mut target = Vec::with_capacity(spec.len());
            let pad = spec.len().saturating_sub(x.rank());
            for (i, &d) in spec.iter().enumerate() {
                if d == -1 {
                    let orig = i
                        .checked_sub(pad)
                        .and_then(|j| x.dims().get(j))
                        .copied()
                        .unwrap_or(1);
                    target.push(orig);
                } else {
                    target.push(d.max(0) as usize);
                }
            }
            x.broadcast_to(&target)?
        }
        "aten.repeat" => {
            let x = get_var(node, 0, env)?;
            let reps = get_int_list_arg_or_attr(node, 1, "repeats").ok_or_else(|| {
                ImportError::InvalidSchema(format!("aten.repeat '{}' missing repeats", node.name))
            })?;
            let mut cur = x.clone();
            while cur.rank() < reps.len() {
                cur = cur.unsqueeze(0)?;
            }
            for (axis, &r) in reps.iter().enumerate() {
                let r = r.max(1) as usize;
                if r > 1 {
                    let refs: Vec<&Variable<B>> = vec![&cur; r];
                    cur = Variable::cat(&refs, axis as i32)?;
                }
            }
            cur
        }
        "aten.flatten" => {
            let x = get_var(node, 0, env)?;
            let start = get_int_arg_or_attr(node, 1, "startDim", 0) as i32;
            let end = get_int_arg_or_attr(node, 2, "endDim", -1) as i32;
            x.flatten(start, end)?
        }
        "aten.contiguous" | "aten.clone" | "aten.alias" => get_var(node, 0, env)?.contiguous()?,
        "aten.detach" => get_var(node, 0, env)?.detach(),
        "aten.to" => {
            let x = get_var(node, 0, env)?;
            if let Some(dt_str) = get_str_attr(node, "dtype")
                && let Some(dt) = parse_dtype_str(dt_str)
            {
                x.to_dtype(dt)?
            } else {
                x.clone()
            }
        }
        "aten.index_select" => {
            let x = get_var(node, 0, env)?;
            let dim = get_int_arg_or_attr(node, 1, "dim", 0) as i32;
            let idx_name = match node.args.get(2) {
                Some(NodeArg::Node(n)) => n,
                _ => {
                    return Err(ImportError::InvalidSchema(format!(
                        "aten.index_select '{}' expects index node at arg[2]",
                        node.name
                    )));
                }
            };
            let idx_t = int_inputs
                .get(idx_name)
                .ok_or_else(|| ImportError::MissingTensor(idx_name.clone()))?;
            x.index_select(dim, idx_t)?
        }
        "aten.gather" => {
            let x = get_var(node, 0, env)?;
            let dim = get_int_arg_or_attr(node, 1, "dim", -1) as i32;
            let idx_name = match node.args.get(2) {
                Some(NodeArg::Node(n)) => n,
                _ => {
                    return Err(ImportError::InvalidSchema(format!(
                        "aten.gather '{}' expects index node at arg[2]",
                        node.name
                    )));
                }
            };
            let idx_t = int_inputs
                .get(idx_name)
                .ok_or_else(|| ImportError::MissingTensor(idx_name.clone()))?;
            x.gather(dim, idx_t)?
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
        "aten.tril" => {
            let diag = get_int_arg_or_attr(node, 1, "diagonal", 0) as i32;
            get_var(node, 0, env)?.tril(diag)?
        }
        "aten.triu" => {
            let diag = get_int_arg_or_attr(node, 1, "diagonal", 0) as i32;
            get_var(node, 0, env)?.triu(diag)?
        }
        // ---- Reductions, Statistics & Losses ----
        "aten.sum" => {
            let x = get_var(node, 0, env)?;
            let keepdim = get_bool_arg_or_attr(node, 2, "keepdim", false);
            match get_opt_dim_list(node, 1) {
                None => x.sum_all()?,
                Some(ds) => {
                    let mut cur = x.clone();
                    for ax in normalize_reduce_dims(x, &ds)? {
                        cur = cur.sum_dim(ax as i32, keepdim)?;
                    }
                    cur
                }
            }
        }
        "aten.mean" => {
            let x = get_var(node, 0, env)?;
            let keepdim = get_bool_arg_or_attr(node, 2, "keepdim", false);
            match get_opt_dim_list(node, 1) {
                None => x.mean_all()?,
                Some(ds) => {
                    let mut cur = x.clone();
                    for ax in normalize_reduce_dims(x, &ds)? {
                        cur = cur.mean_dim(ax as i32, keepdim)?;
                    }
                    cur
                }
            }
        }
        "aten.prod" => {
            let x = get_var(node, 0, env)?;
            let keepdim = get_bool_arg_or_attr(node, 2, "keepdim", false);
            let dim_opt = get_opt_dim_list(node, 1)
                .and_then(|ds| ds.first().copied())
                .map(|d| d as i32);
            eval_prod_var(x, dim_opt, keepdim)?
        }
        "aten.amax" | "aten.max" => {
            let x = get_var(node, 0, env)?;
            let keepdim = get_bool_arg_or_attr(node, 2, "keepdim", false);
            match get_opt_dim_list(node, 1) {
                None => x.reshape([x.numel()])?.max_dim(0, false)?,
                Some(ds) => {
                    let mut cur = x.clone();
                    for ax in normalize_reduce_dims(x, &ds)? {
                        cur = cur.max_dim(ax as i32, keepdim)?;
                    }
                    cur
                }
            }
        }
        "aten.amin" | "aten.min" => {
            let x = get_var(node, 0, env)?;
            let keepdim = get_bool_arg_or_attr(node, 2, "keepdim", false);
            match get_opt_dim_list(node, 1) {
                None => x.reshape([x.numel()])?.min_dim(0, false)?,
                Some(ds) => {
                    let mut cur = x.clone();
                    for ax in normalize_reduce_dims(x, &ds)? {
                        cur = cur.min_dim(ax as i32, keepdim)?;
                    }
                    cur
                }
            }
        }
        "aten.var" => eval_var_std_var(node, get_var(node, 0, env)?, false)?,
        "aten.std" => eval_var_std_var(node, get_var(node, 0, env)?, true)?,
        "aten.logsumexp" => {
            let x = get_var(node, 0, env)?;
            let keepdim = get_bool_arg_or_attr(node, 2, "keepdim", false);
            match get_opt_dim_list(node, 1) {
                None => x.reshape([x.numel()])?.logsumexp(0, false)?,
                Some(ds) => {
                    let mut cur = x.clone();
                    for ax in normalize_reduce_dims(x, &ds)? {
                        cur = cur.logsumexp(ax as i32, keepdim)?;
                    }
                    cur
                }
            }
        }
        "aten.cumsum" => {
            let x = get_var(node, 0, env)?;
            let dim = get_int_arg_or_attr(node, 1, "dim", -1) as i32;
            x.cumsum(dim)?
        }
        "aten.cross_entropy_loss" => {
            let logits = get_var(node, 0, env)?;
            let tgt_name = match node.args.get(1) {
                Some(NodeArg::Node(n)) => n,
                _ => {
                    return Err(ImportError::InvalidSchema(format!(
                        "aten.cross_entropy_loss '{}' expects target node at arg[1]",
                        node.name
                    )));
                }
            };
            let tgt = int_inputs
                .get(tgt_name)
                .ok_or_else(|| ImportError::MissingTensor(tgt_name.clone()))?;
            logits.cross_entropy_logits(tgt)?
        }
        "aten.mse_loss" => get_var(node, 0, env)?.mse_loss(get_var(node, 1, env)?)?,
        "aten.l1_loss" => get_var(node, 0, env)?.l1_loss(get_var(node, 1, env)?)?,
        "aten.huber_loss" => {
            let delta = get_float_arg_or_attr(node, 2, "delta", 1.0);
            get_var(node, 0, env)?.huber_loss(get_var(node, 1, env)?, delta)?
        }
        "aten.binary_cross_entropy_with_logits" => eval_bce_with_logits_op(node, env)?,
        _ => return Err(ImportError::UnsupportedOp(node.op.clone())),
    };
    Ok(out)
}
