//! Layer-by-layer forward & backward parity verifier for imported PyTorch `torch.export` models
//! (`clade:PLAN-125` PR-7.2).
//!
//! Compares every traced FX node output (and parameter gradient when present in the reference
//! `.safetensors`) against PyTorch golden reference tensors, reporting `max_abs_err`,
//! `mean_abs_err`, `cosine_sim`, and structured failure reasons (never emitting invalid `NaN` or
//! `Infinity` JSON values).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensa_autograd::Variable;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    error::{ImportError, Result},
    module::ImportedModule,
};

/// Parity telemetry for a single forward node or parameter gradient.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LayerParityEntry {
    /// FX node name (for forward entries) or parameter name (for backward entries).
    pub name: String,
    /// Kind of check: `"forward"` or `"grad"`.
    pub kind: String,
    /// Actual shape produced by `tensa`.
    pub shape: Vec<usize>,
    /// Expected shape from the golden reference tensor.
    pub expected_shape: Vec<usize>,
    /// Maximum elementwise absolute difference `max(|tensa - ref|)` (`None` on shape mismatch or
    /// non-finite values so JSON serialization never produces `null` for `Infinity`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_err: Option<f64>,
    /// Mean elementwise absolute difference `mean(|tensa - ref|)`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_abs_err: Option<f64>,
    /// Cosine similarity between flattened `tensa` and `ref` vectors (`1.0` for identical).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cosine_sim: Option<f64>,
    /// `true` iff shapes match, all values are finite, and `max_abs_err <= tol`.
    pub passed: bool,
    /// Structured reason when `passed == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
}

/// Complete verification report produced by [`verify_program_against_reference`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportVerifyReport {
    /// Model name from the [`ExportedProgram`].
    pub model_name: String,
    /// Absolute error tolerance used for pass/fail gating.
    pub tolerance: f64,
    /// `true` iff at least one tensor was verified and every checked tensor passed.
    pub all_passed: bool,
    /// Number of forward node outputs compared against reference tensors.
    pub forward_checked: usize,
    /// Number of parameter gradients compared against reference tensors.
    pub grad_checked: usize,
    /// Worst finite `max_abs_err` observed across all checked tensors.
    pub worst_max_abs_err: f64,
    /// Minimum finite cosine similarity observed across all checked tensors.
    pub min_cosine_sim: f64,
    /// High-level failure summary when `all_passed == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_summary: Option<String>,
    /// Detailed per-node / per-parameter parity entries.
    pub entries: Vec<LayerParityEntry>,
}

struct SliceStats {
    max_abs: Option<f64>,
    mean_abs: Option<f64>,
    cosine_sim: Option<f64>,
    all_finite: bool,
}

fn compare_slices(a: &[f32], b: &[f32]) -> SliceStats {
    if a.len() != b.len() {
        return SliceStats {
            max_abs: None,
            mean_abs: None,
            cosine_sim: None,
            all_finite: false,
        };
    }
    if a.is_empty() {
        return SliceStats {
            max_abs: Some(0.0),
            mean_abs: Some(0.0),
            cosine_sim: Some(1.0),
            all_finite: true,
        };
    }
    let mut max_abs = 0.0_f64;
    let mut sum_abs = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return SliceStats {
                max_abs: None,
                mean_abs: None,
                cosine_sim: None,
                all_finite: false,
            };
        }
        let xd = f64::from(x);
        let yd = f64::from(y);
        let diff = (xd - yd).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += diff;
        dot += xd * yd;
        norm_a += xd * xd;
        norm_b += yd * yd;
    }
    let mean_abs = sum_abs / (a.len() as f64);
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cos = if denom == 0.0 {
        if max_abs == 0.0 { 1.0 } else { 0.0 }
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    };
    SliceStats {
        max_abs: Some(max_abs),
        mean_abs: Some(mean_abs),
        cosine_sim: Some(cos),
        all_finite: true,
    }
}

fn evaluate_entry(
    name: String,
    kind: &str,
    actual_shape: &[usize],
    ref_shape: &[usize],
    a_vec: &[f32],
    r_vec: &[f32],
    tol: f64,
) -> LayerParityEntry {
    let shape_ok = actual_shape == ref_shape;
    let st = if shape_ok {
        compare_slices(a_vec, r_vec)
    } else {
        SliceStats {
            max_abs: None,
            mean_abs: None,
            cosine_sim: None,
            all_finite: false,
        }
    };
    let (passed, failure_reason) = if !shape_ok {
        (
            false,
            Some(format!(
                "shape mismatch: actual {actual_shape:?} != expected {ref_shape:?}"
            )),
        )
    } else if !st.all_finite {
        (
            false,
            Some("non-finite (NaN/Inf) value encountered".to_owned()),
        )
    } else if let Some(err) = st.max_abs
        && err > tol
    {
        (
            false,
            Some(format!("max_abs_err {err:.3e} exceeds tol {tol:.3e}")),
        )
    } else {
        (true, None)
    };
    LayerParityEntry {
        name,
        kind: kind.to_owned(),
        shape: actual_shape.to_vec(),
        expected_shape: ref_shape.to_vec(),
        max_abs_err: st.max_abs,
        mean_abs_err: st.mean_abs,
        cosine_sim: st.cosine_sim,
        passed,
        failure_reason,
    }
}

/// Runs forward (and backward if reference gradients are present) on `module` and compares
/// every matched tensor against `ref_tensors`.
///
/// Naming conventions recognized inside `ref_tensors`:
/// - Runtime inputs (auto-loaded when `inputs` / `int_inputs` are empty): `input.<name>` or
///   `<name>`
/// - Forward intermediate/output nodes: `node.<node_name>`, `out.<node_name>`, or `<node_name>`
/// - Optional loss upstream gradient for backward: `grad_output.<out_name>` or `__loss_grad__`
///   (defaults to `sum(output[0])` when absent)
/// - Reference parameter gradients: `grad.<param_name>` or `<param_name>.grad`
///
/// # Errors
/// Returns [`ImportError`] on execution failure or when `tol` is non-finite/negative.
pub fn verify_program_against_reference<B: PrimBackend>(
    module: &ImportedModule<B>,
    inputs: &BTreeMap<String, Variable<B>>,
    int_inputs: &BTreeMap<String, Tensor<B>>,
    ref_tensors: &BTreeMap<String, Tensor<B>>,
    tol: f64,
) -> Result<ImportVerifyReport> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(ImportError::InvalidSchema(format!(
            "verify tolerance must be finite and non-negative, got {tol}"
        )));
    }

    // Auto-populate missing runtime inputs from `ref_tensors` (`input.<name>` or `<name>`)
    // when the caller did not pass them explicitly.
    let mut resolved_float = inputs.clone();
    let mut resolved_int = int_inputs.clone();
    for inp in &module.program().inputs {
        let is_int = inp.dtype == "i32" || inp.dtype == "i64" || inp.dtype == "int64";
        if is_int {
            if !resolved_int.contains_key(&inp.name)
                && let Some(t) = ref_tensors
                    .get(&format!("input.{}", inp.name))
                    .or_else(|| ref_tensors.get(&inp.name))
            {
                resolved_int.insert(inp.name.clone(), t.clone());
            }
        } else if !resolved_float.contains_key(&inp.name)
            && let Some(t) = ref_tensors
                .get(&format!("input.{}", inp.name))
                .or_else(|| ref_tensors.get(&inp.name))
        {
            resolved_float.insert(inp.name.clone(), Variable::constant(t.clone()));
        }
    }

    for p in module.params_map().values() {
        p.zero_grad();
    }

    let (outs, trace) = module.forward_with_trace(&resolved_float, &resolved_int)?;

    let mut entries = Vec::new();
    let mut forward_checked = 0usize;
    let mut grad_checked = 0usize;
    let mut worst_max_abs = 0.0_f64;
    let mut min_cos = 1.0_f64;

    // 1. Check every traced FX node that has a reference tensor.
    for node in &module.program().nodes {
        let ref_t = ref_tensors
            .get(&format!("node.{}", node.name))
            .or_else(|| ref_tensors.get(&format!("out.{}", node.name)))
            .or_else(|| ref_tensors.get(&node.name));
        let Some(ref_t) = ref_t else {
            continue;
        };
        let actual = trace
            .get(&node.name)
            .ok_or_else(|| ImportError::MissingTensor(node.name.clone()))?;
        let a_vec = actual.data().to_vec_f32()?;
        let r_vec = ref_t.to_vec_f32()?;
        let entry = evaluate_entry(
            node.name.clone(),
            "forward",
            actual.dims(),
            ref_t.dims(),
            &a_vec,
            &r_vec,
            tol,
        );
        if let Some(err) = entry.max_abs_err
            && err > worst_max_abs
        {
            worst_max_abs = err;
        }
        if let Some(cos) = entry.cosine_sim
            && cos < min_cos
        {
            min_cos = cos;
        }
        forward_checked += 1;
        entries.push(entry);
    }

    // 2. Check parameter gradients whenever any reference grad exists.
    let grad_refs: Vec<(&String, &Tensor<B>)> = module
        .params_map()
        .keys()
        .filter_map(|pname| {
            ref_tensors
                .get(&format!("grad.{pname}"))
                .or_else(|| ref_tensors.get(&format!("{pname}.grad")))
                .map(|t| (pname, t))
        })
        .collect();

    if !grad_refs.is_empty() && !outs.is_empty() {
        // Combine all outputs with matching `grad_output.<out_name>` weights when provided,
        // otherwise use `__loss_grad__` on `outs[0]` or `sum(outs[0])`.
        let mut combined_loss: Option<Variable<B>> = None;
        for (i, out_v) in outs.iter().enumerate() {
            let out_name = module
                .program()
                .outputs
                .get(i)
                .map(String::as_str)
                .unwrap_or("");
            let weight_opt = ref_tensors
                .get(&format!("grad_output.{out_name}"))
                .or_else(|| {
                    if i == 0 {
                        ref_tensors.get("__loss_grad__")
                    } else {
                        None
                    }
                });
            if let Some(w) = weight_opt {
                let w_cast = if w.dtype() == out_v.dtype() {
                    w.clone()
                } else {
                    w.to_dtype(out_v.dtype())?
                };
                let term = out_v.mul(&Variable::constant(w_cast))?.sum_all()?;
                combined_loss = Some(match combined_loss {
                    Some(prev) => prev.add(&term)?,
                    None => term,
                });
            }
        }
        let loss = match combined_loss {
            Some(l) => l,
            None => outs[0].sum_all()?,
        };
        loss.backward()?;

        for (pname, ref_g) in grad_refs {
            let Some(p) = module.params_map().get(pname) else {
                continue;
            };
            grad_checked += 1;
            let Some(actual_g) = p.grad() else {
                entries.push(LayerParityEntry {
                    name: pname.clone(),
                    kind: "grad".to_owned(),
                    shape: Vec::new(),
                    expected_shape: ref_g.dims().to_vec(),
                    max_abs_err: None,
                    mean_abs_err: None,
                    cosine_sim: None,
                    passed: false,
                    failure_reason: Some(format!(
                        "parameter '{pname}' produced no gradient (unused or requires_grad=false)"
                    )),
                });
                continue;
            };
            let a_vec = actual_g.to_vec_f32()?;
            let r_vec = ref_g.to_vec_f32()?;
            let entry = evaluate_entry(
                pname.clone(),
                "grad",
                actual_g.dims(),
                ref_g.dims(),
                &a_vec,
                &r_vec,
                tol,
            );
            if let Some(err) = entry.max_abs_err
                && err > worst_max_abs
            {
                worst_max_abs = err;
            }
            if let Some(cos) = entry.cosine_sim
                && cos < min_cos
            {
                min_cos = cos;
            }
            entries.push(entry);
        }
    }

    let all_passed = !entries.is_empty() && entries.iter().all(|e| e.passed);
    let failure_summary = if entries.is_empty() {
        Some(
            "no matching forward node or parameter gradient keys found in reference safetensors"
                .to_owned(),
        )
    } else if !all_passed {
        let failed: Vec<String> = entries
            .iter()
            .filter(|e| !e.passed)
            .take(5)
            .map(|e| {
                format!(
                    "{}:{} ({})",
                    e.kind,
                    e.name,
                    e.failure_reason.as_deref().unwrap_or("failed")
                )
            })
            .collect();
        Some(format!("failed entries: {}", failed.join("; ")))
    } else {
        None
    };

    Ok(ImportVerifyReport {
        model_name: module.program().model_name.clone(),
        tolerance: tol,
        all_passed,
        forward_checked,
        grad_checked,
        worst_max_abs_err: worst_max_abs,
        min_cosine_sim: min_cos,
        failure_summary,
        entries,
    })
}
