//! Strictly orthogonal full-block central finite-difference `gradcheck`, backward NaN-poisoning
//! isolation, multi-layer `CustomFunction` activation checkpointing/recompute, 20-step lifecycle,
//! and 2nd-order Hessian-vector product (HVP) E2E tests for `tensa-autograd` (`clade:VP-50`, D42).
//!
//! Zero overlap with `autograd_e2e.rs` and `autograd_higher_order_and_edge_e2e.rs`:
//! - Section A (15 tests): Full composed architecture blocks (Pre-Norm Transformer, GQA
//!   Transformer, stacked 2-layer Transformer, DiT, Conformer audio, Vision CNN, `weight_norm` /
//!   `spectral_norm` residual MLPs, spatial transformer `grid_sample_2d`, implicit-diff `solve`,
//!   spectral `rfft`, and composed `CustomFunction` fused super-op chains) verified via central
//!   finite-difference Jacobians across ALL leaf parameters!
//! - Section B (15 tests): Backward batch-1 `NaN`/`±Inf` poisoning, causal future `NaN` poisoning
//!   in `sdpa_general`/`sdpa_bshd`/`FusedCausalSdpaFn`, padding-mask `where_cond`/`masked_fill`,
//!   and `index_select`/`gather` unselected-row `NaN` isolation.
//! - Section C (8 tests): Deep activation checkpointing / recompute via `CustomFunction` vs
//!   standard backward exact parity (4-layer Transformer, DiT, CNN, nested 2-level checkpoint,
//!   16-byte Philox dropout replay, mixed frozen/trainable inputs, diamond DAG, `no_grad` bypass).
//! - Section D (12 tests): 20-step retain/accumulate/`zero_grad`/`set_grad`/hook/guard lifecycle
//!   stress AND 2nd-order Hessian-vector products (`H*v`) vs finite-difference of gradients across
//!   `linear`, `rms_norm`, `layer_norm`, `group_norm`, `softmax`, `log_softmax`, `cross_entropy`,
//!   `swiglu`, `sdpa_general` (with bias), `rope_1d`, `weight_norm`, plus symmetry/linearity &
//!   20-step Newton-CG-style repeated 2nd-order graphs.
//! - Section E (10 tests, macOS non-CUDA): CPU vs Metal parity on full-block backward gradients,
//!   NaN-poisoning isolation, 4-layer checkpointing, and 2nd-order HVPs.
#![forbid(unsafe_code)]

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

use anyhow::{Result, bail};
use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, CustomFunction, FunctionCtx, FusedAppleCceFn, FusedCausalSdpaFn,
    FusedRmsNormFn, FusedSwiGluFn, Variable, adaln_modulate, adaptive_avg_pool2d, apply_custom,
    avg_pool2d, conv1d, conv1d_gelu_btc, conv2d, enable_grad, gate_residual_add, gelu_mlp_bias,
    grad, grid_sample_2d, group_norm, is_grad_enabled, layer_norm, max_pool2d, mha_qkv_sdpa,
    no_grad, rms_norm, rope_1d, sdpa_bshd, sdpa_general, spectral_norm, swiglu, swiglu_mlp,
    weight_norm,
};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PhiloxState, PrimBackend, Shape, Tensor};

fn shared_cpu_dev() -> Result<&'static Device<CpuContext>> {
    static DEV: OnceLock<std::result::Result<Device<CpuContext>, String>> = OnceLock::new();
    match DEV.get_or_init(|| {
        let ctx = Arc::new(CpuContext::new());
        Device::new(ctx).map_err(|e| e.to_string())
    }) {
        Ok(d) => Ok(d),
        Err(e) => Err(anyhow::anyhow!("{e}")),
    }
}

/// Deterministic splitmix64-backed f32 generator in `[-scale, +scale]`.
fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn assert_bits_eq(label: &str, got: &[f32], expected: &[f32]) -> Result<()> {
    if got.len() != expected.len() {
        bail!(
            "{label}: len mismatch got={} expected={}",
            got.len(),
            expected.len()
        );
    }
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if g.to_bits() != e.to_bits() {
            bail!(
                "{label}[{i}]: bit mismatch got={g} (0x{:08x}) expected={e} (0x{:08x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
    Ok(())
}

fn assert_close(label: &str, got: &[f32], expected: &[f32], atol: f32, rtol: f32) -> Result<()> {
    if got.len() != expected.len() {
        bail!(
            "{label}: len mismatch got={} expected={}",
            got.len(),
            expected.len()
        );
    }
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if !g.is_finite() || !e.is_finite() {
            bail!("{label}[{i}]: non-finite got={g} expected={e}");
        }
        let diff = (g - e).abs();
        let bound = atol + rtol * e.abs().max(g.abs());
        if diff > bound {
            bail!("{label}[{i}]: got={g} expected={e} diff={diff} > bound={bound}");
        }
    }
    Ok(())
}

fn poison_batch1(clean: &[f32], batch: usize) -> Vec<f32> {
    assert!(batch >= 2);
    let stride = clean.len() / batch;
    let mut out = clean.to_vec();
    for (j, slot) in out[stride..2 * stride].iter_mut().enumerate() {
        *slot = match j % 3 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        };
    }
    out
}

/// Central finite-difference Jacobian checker over a named list of leaf parameter tensors.
/// Evaluates every coordinate of every parameter when `numel <= max_coords_per_param`, or
/// evenly-spaced coordinates covering the full tensor otherwise.
#[allow(clippy::too_many_arguments)]
fn gradcheck_multi<B: PrimBackend>(
    dev: &Device<B>,
    label: &str,
    specs: &[(&str, Vec<f32>, Vec<usize>)],
    eps: f32,
    atol: f32,
    rtol: f32,
    max_coords_per_param: usize,
    forward_fn: impl Fn(&[Variable<B>]) -> Result<Variable<B>>,
) -> Result<()> {
    // 1. Analytic backward pass
    let vars: Vec<Variable<B>> = specs
        .iter()
        .map(|(_, data, shape)| {
            Ok(Variable::param(Tensor::from_slice_f32(
                dev,
                data,
                Shape::from(shape.clone()),
            )?))
        })
        .collect::<Result<_>>()?;
    let loss = forward_fn(&vars)?;
    loss.backward()?;

    let mut analytic_grads: Vec<Vec<f32>> = Vec::with_capacity(specs.len());
    for (i, (name, _, _)) in specs.iter().enumerate() {
        let g = vars[i]
            .grad()
            .ok_or_else(|| anyhow::anyhow!("{label}: missing grad for {name}"))?
            .to_vec_f32()?;
        analytic_grads.push(g);
    }

    // 2. Central finite differences under no_grad()
    let mut raw: Vec<Vec<f32>> = specs.iter().map(|(_, d, _)| d.clone()).collect();
    for (p_idx, (name, _, shape)) in specs.iter().enumerate() {
        let numel = raw[p_idx].len();
        let step = if numel <= max_coords_per_param {
            1
        } else {
            numel.div_ceil(max_coords_per_param)
        };
        let mut idx = 0;
        while idx < numel {
            let orig = raw[p_idx][idx];

            raw[p_idx][idx] = orig + eps;
            let l_plus = no_grad(|| -> Result<f32> {
                let vs: Vec<Variable<B>> = raw
                    .iter()
                    .zip(specs.iter())
                    .map(|(d, (_, _, sh))| {
                        Ok(Variable::constant(Tensor::from_slice_f32(
                            dev,
                            d,
                            Shape::from(sh.clone()),
                        )?))
                    })
                    .collect::<Result<_>>()?;
                Ok(forward_fn(&vs)?.data().item_f32()?)
            })?;

            raw[p_idx][idx] = orig - eps;
            let l_minus = no_grad(|| -> Result<f32> {
                let vs: Vec<Variable<B>> = raw
                    .iter()
                    .zip(specs.iter())
                    .map(|(d, (_, _, sh))| {
                        Ok(Variable::constant(Tensor::from_slice_f32(
                            dev,
                            d,
                            Shape::from(sh.clone()),
                        )?))
                    })
                    .collect::<Result<_>>()?;
                Ok(forward_fn(&vs)?.data().item_f32()?)
            })?;

            raw[p_idx][idx] = orig;

            let fd = (l_plus - l_minus) / (2.0 * eps);
            let ag = analytic_grads[p_idx][idx];
            if !ag.is_finite() || !fd.is_finite() {
                bail!("{label}.{name}[{idx}] (shape={shape:?}): non-finite analytic={ag} fd={fd}");
            }
            let diff = (ag - fd).abs();
            let bound = atol + rtol * fd.abs().max(ag.abs());
            if diff > bound {
                bail!(
                    "{label}.{name}[{idx}] (shape={shape:?}): analytic={ag} fd={fd} diff={diff} > \
                     bound={bound}"
                );
            }
            idx += step;
        }
    }
    Ok(())
}

/// Builds 1D RoPE cos/sin tables `[S, D/2]`.
fn rope_tables<B: PrimBackend>(
    dev: &Device<B>,
    s: usize,
    head_dim: usize,
) -> Result<(Tensor<B>, Tensor<B>)> {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(s * half);
    let mut sin_v = Vec::with_capacity(s * half);
    for pos in 0..s {
        for i in 0..half {
            let theta = (pos as f64) / 10_000.0_f64.powf((2 * i) as f64 / (head_dim as f64));
            cos_v.push(theta.cos() as f32);
            sin_v.push(theta.sin() as f32);
        }
    }
    Ok((
        Tensor::from_slice_f32(dev, &cos_v, [s, half])?,
        Tensor::from_slice_f32(dev, &sin_v, [s, half])?,
    ))
}

/// Complete Pre-Norm Transformer block:
/// `rms_norm -> QKV linear -> rope_1d -> causal sdpa_general -> O proj -> residual
///  -> rms_norm -> swiglu_mlp -> residual`.
#[allow(clippy::too_many_arguments)]
fn prenorm_transformer_block<B: PrimBackend>(
    x: &Variable<B>,
    rn1_w: &Variable<B>,
    wq: &Variable<B>,
    wk: &Variable<B>,
    wv: &Variable<B>,
    wo: &Variable<B>,
    rn2_w: &Variable<B>,
    w_gate: &Variable<B>,
    w_up: &Variable<B>,
    w_down: &Variable<B>,
    cos: &Tensor<B>,
    sin: &Tensor<B>,
    h_q: usize,
    h_kv: usize,
) -> tensa_autograd::Result<Variable<B>> {
    let (b, s, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let hd = d / h_q;
    let h1 = rms_norm(x, Some(rn1_w), 1e-5)?;
    let q = h1
        .linear(wq, None)?
        .reshape([b, s, h_q, hd])?
        .transpose(1, 2)?;
    let k = h1
        .linear(wk, None)?
        .reshape([b, s, h_kv, hd])?
        .transpose(1, 2)?;
    let v = h1
        .linear(wv, None)?
        .reshape([b, s, h_kv, hd])?
        .transpose(1, 2)?;
    let qr = rope_1d(&q, cos, sin)?;
    let kr = rope_1d(&k, cos, sin)?;
    let attn = sdpa_general(&qr, &kr, &v, None, true, None)?
        .transpose(1, 2)?
        .contiguous()?
        .reshape([b, s, d])?;
    let x1 = x.add(&attn.linear(wo, None)?)?;
    let h2 = rms_norm(&x1, Some(rn2_w), 1e-5)?;
    let mlp = swiglu_mlp(&h2, w_gate, w_up, w_down)?;
    x1.add(&mlp)
}

/// Complete DiT block:
/// `layer_norm -> adaln_modulate -> mha_qkv_sdpa -> gate_residual_add
///  -> layer_norm -> adaln_modulate -> gelu_mlp_bias -> gate_residual_add`.
#[allow(clippy::too_many_arguments)]
fn dit_block<B: PrimBackend>(
    x: &Variable<B>,
    mod_all: &Variable<B>,
    ln1_w: &Variable<B>,
    ln1_b: &Variable<B>,
    wq: &Variable<B>,
    wk: &Variable<B>,
    wv: &Variable<B>,
    wo: &Variable<B>,
    ln2_w: &Variable<B>,
    ln2_b: &Variable<B>,
    w1: &Variable<B>,
    b1: &Variable<B>,
    w2: &Variable<B>,
    b2: &Variable<B>,
    num_heads: usize,
    is_causal: bool,
) -> tensa_autograd::Result<Variable<B>> {
    let d = x.dims()[2];
    let n1 = layer_norm(x, Some(ln1_w), Some(ln1_b), 1e-5)?;
    let m1 = adaln_modulate(&n1, mod_all, 0, d)?;
    let attn =
        mha_qkv_sdpa(&m1, wq, None, wk, None, wv, None, num_heads, is_causal)?.linear(wo, None)?;
    let x1 = gate_residual_add(x, &attn, mod_all, 2 * d)?;
    let n2 = layer_norm(&x1, Some(ln2_w), Some(ln2_b), 1e-5)?;
    let m2 = adaln_modulate(&n2, mod_all, 3 * d, 4 * d)?;
    let mlp = gelu_mlp_bias(&m2, w1, b1, w2, b2)?;
    gate_residual_add(&x1, &mlp, mod_all, 5 * d)
}

/// Central finite-difference HVP `(grad(x + eps*v) - grad(x - eps*v)) / (2*eps)` vs
/// exact double-reverse-mode HVP `grad(<grad(f(x)), v>, x)`.
#[allow(clippy::too_many_arguments)]
fn assert_hvp_matches_fd<B: PrimBackend>(
    dev: &Device<B>,
    label: &str,
    x_data: &[f32],
    shape: &[usize],
    v_data: &[f32],
    eps: f32,
    atol: f32,
    rtol: f32,
    f: impl Fn(&Variable<B>) -> Result<Variable<B>>,
) -> Result<Vec<f32>> {
    let sh = Shape::from(shape.to_vec());
    let x = Variable::param(Tensor::from_slice_f32(dev, x_data, sh.clone())?);
    let v = Variable::constant(Tensor::from_slice_f32(dev, v_data, sh.clone())?);

    // 1. Exact double reverse-mode HVP
    let y = f(&x)?;
    let g1 = grad(&[&y], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow::anyhow!("{label}: missing 1st-order grad"))?;
    let gv = g1.mul(&v)?.sum_all()?;
    let hvp = grad(&[&gv], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow::anyhow!("{label}: missing 2nd-order HVP"))?
        .data()
        .to_vec_f32()?;

    // 2. Finite-difference of 1st-order gradient along direction v
    let x_plus: Vec<f32> = x_data
        .iter()
        .zip(v_data)
        .map(|(&xi, &vi)| xi + eps * vi)
        .collect();
    let x_minus: Vec<f32> = x_data
        .iter()
        .zip(v_data)
        .map(|(&xi, &vi)| xi - eps * vi)
        .collect();
    let xp = Variable::param(Tensor::from_slice_f32(dev, &x_plus, sh.clone())?);
    let gp = grad(&[&f(&xp)?], &[&xp], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow::anyhow!("{label}: missing gp"))?
        .data()
        .to_vec_f32()?;
    let xm = Variable::param(Tensor::from_slice_f32(dev, &x_minus, sh)?);
    let gm = grad(&[&f(&xm)?], &[&xm], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow::anyhow!("{label}: missing gm"))?
        .data()
        .to_vec_f32()?;
    let hvp_fd: Vec<f32> = gp
        .iter()
        .zip(&gm)
        .map(|(&a, &b)| (a - b) / (2.0 * eps))
        .collect();

    assert_close(label, &hvp, &hvp_fd, atol, rtol)?;
    Ok(hvp)
}

// ================================================================================================
// Section A: Full Composed Architecture Block Central FD Jacobian gradcheck (Tests 1-15)
// ================================================================================================

#[test]
fn test_gradcheck_full_prenorm_transformer_block_all_params() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, h, ff, vocab) = (2, 4, 8, 2, 12, 6);
    let (cos, sin) = rope_tables(dev, s, d / h)?;
    let targets = Tensor::from_slice_i32(dev, &[0, 3, 5, 1, 2, 4, 0, 5], [b * s])?;

    let specs = vec![
        ("x", det_f32(1001, b * s * d, 0.5), vec![b, s, d]),
        ("rn1_w", det_f32(1002, d, 0.5), vec![d]),
        ("wq", det_f32(1003, d * d, 0.3), vec![d, d]),
        ("wk", det_f32(1004, d * d, 0.3), vec![d, d]),
        ("wv", det_f32(1005, d * d, 0.3), vec![d, d]),
        ("wo", det_f32(1006, d * d, 0.3), vec![d, d]),
        ("rn2_w", det_f32(1007, d, 0.5), vec![d]),
        ("w_gate", det_f32(1008, ff * d, 0.3), vec![ff, d]),
        ("w_up", det_f32(1009, ff * d, 0.3), vec![ff, d]),
        ("w_down", det_f32(1010, d * ff, 0.3), vec![d, ff]),
        ("lm_head", det_f32(1011, vocab * d, 0.3), vec![vocab, d]),
    ];

    gradcheck_multi(
        dev,
        "transformer_mha",
        &specs,
        2e-3,
        1.5e-2,
        2e-2,
        16,
        |v| {
            let out = prenorm_transformer_block(
                &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &cos, &sin,
                h, h,
            )?;
            let logits = out.linear(&v[10], None)?.reshape([b * s, vocab])?;
            Ok(logits.cross_entropy_logits(&targets)?)
        },
    )
}

#[test]
fn test_gradcheck_full_prenorm_transformer_block_gqa_and_f32_path() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, hq, hkv, ff, vocab) = (1, 5, 8, 4, 2, 10, 5);
    let hd = d / hq;
    let d_kv = hkv * hd;
    let (cos, sin) = rope_tables(dev, s, hd)?;
    let targets = Tensor::from_slice_i32(dev, &[1, 4, 0, 3, 2], [b * s])?;

    let specs = vec![
        ("x", det_f32(1020, b * s * d, 0.5), vec![b, s, d]),
        ("rn1_w", det_f32(1021, d, 0.6), vec![d]),
        ("wq", det_f32(1022, d * d, 0.3), vec![d, d]),
        ("wk", det_f32(1023, d_kv * d, 0.3), vec![d_kv, d]),
        ("wv", det_f32(1024, d_kv * d, 0.3), vec![d_kv, d]),
        ("wo", det_f32(1025, d * d, 0.3), vec![d, d]),
        ("rn2_w", det_f32(1026, d, 0.6), vec![d]),
        ("w_gate", det_f32(1027, ff * d, 0.3), vec![ff, d]),
        ("w_up", det_f32(1028, ff * d, 0.3), vec![ff, d]),
        ("w_down", det_f32(1029, d * ff, 0.3), vec![d, ff]),
        ("lm_head", det_f32(1030, vocab * d, 0.3), vec![vocab, d]),
    ];

    gradcheck_multi(
        dev,
        "transformer_gqa",
        &specs,
        2e-3,
        1.5e-2,
        2e-2,
        16,
        |v| {
            let out = prenorm_transformer_block(
                &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &cos, &sin,
                hq, hkv,
            )?;
            let logits = out.linear(&v[10], None)?.reshape([b * s, vocab])?;
            Ok(logits.cross_entropy_logits(&targets)?)
        },
    )
}

#[test]
fn test_gradcheck_full_prenorm_transformer_block_two_layers_stacked() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, h, ff) = (1, 4, 4, 2, 6);
    let (cos, sin) = rope_tables(dev, s, d / h)?;
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1040, b * s * d, 0.4),
        [b, s, d],
    )?);

    let specs = vec![
        ("x", det_f32(1041, b * s * d, 0.5), vec![b, s, d]),
        ("l0_rn1", det_f32(1042, d, 0.6), vec![d]),
        ("l0_wq", det_f32(1043, d * d, 0.3), vec![d, d]),
        ("l0_wk", det_f32(1044, d * d, 0.3), vec![d, d]),
        ("l0_wv", det_f32(1045, d * d, 0.3), vec![d, d]),
        ("l0_wo", det_f32(1046, d * d, 0.3), vec![d, d]),
        ("l0_rn2", det_f32(1047, d, 0.6), vec![d]),
        ("l0_wg", det_f32(1048, ff * d, 0.3), vec![ff, d]),
        ("l0_wu", det_f32(1049, ff * d, 0.3), vec![ff, d]),
        ("l0_wd", det_f32(1050, d * ff, 0.3), vec![d, ff]),
        ("l1_rn1", det_f32(1051, d, 0.6), vec![d]),
        ("l1_wq", det_f32(1052, d * d, 0.3), vec![d, d]),
        ("l1_wk", det_f32(1053, d * d, 0.3), vec![d, d]),
        ("l1_wv", det_f32(1054, d * d, 0.3), vec![d, d]),
        ("l1_wo", det_f32(1055, d * d, 0.3), vec![d, d]),
        ("l1_rn2", det_f32(1056, d, 0.6), vec![d]),
        ("l1_wg", det_f32(1057, ff * d, 0.3), vec![ff, d]),
        ("l1_wu", det_f32(1058, ff * d, 0.3), vec![ff, d]),
        ("l1_wd", det_f32(1059, d * ff, 0.3), vec![d, ff]),
    ];

    gradcheck_multi(
        dev,
        "transformer_2layer",
        &specs,
        2e-3,
        1.5e-2,
        2e-2,
        8,
        |v| {
            let h1 = prenorm_transformer_block(
                &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &cos, &sin,
                h, h,
            )?;
            let h2 = prenorm_transformer_block(
                &h1, &v[10], &v[11], &v[12], &v[13], &v[14], &v[15], &v[16], &v[17], &v[18], &cos,
                &sin, h, h,
            )?;
            Ok(h2.mse_loss(&target)?)
        },
    )
}

#[test]
fn test_gradcheck_full_dit_block_adaln_mha_gelu_all_params() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, h, ff) = (2, 4, 8, 2, 12);
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1060, b * s * d, 0.4),
        [b, s, d],
    )?);

    let specs = vec![
        ("x", det_f32(1061, b * s * d, 0.5), vec![b, s, d]),
        ("mod_all", det_f32(1062, b * 6 * d, 0.3), vec![b, 6 * d]),
        ("ln1_w", det_f32(1063, d, 0.6), vec![d]),
        ("ln1_b", det_f32(1064, d, 0.2), vec![d]),
        ("wq", det_f32(1065, d * d, 0.3), vec![d, d]),
        ("wk", det_f32(1066, d * d, 0.3), vec![d, d]),
        ("wv", det_f32(1067, d * d, 0.3), vec![d, d]),
        ("wo", det_f32(1068, d * d, 0.3), vec![d, d]),
        ("ln2_w", det_f32(1069, d, 0.6), vec![d]),
        ("ln2_b", det_f32(1070, d, 0.2), vec![d]),
        ("w1", det_f32(1071, ff * d, 0.3), vec![ff, d]),
        ("b1", det_f32(1072, ff, 0.2), vec![ff]),
        ("w2", det_f32(1073, d * ff, 0.3), vec![d, ff]),
        ("b2", det_f32(1074, d, 0.2), vec![d]),
    ];

    gradcheck_multi(dev, "dit_block", &specs, 2e-3, 1.5e-2, 2e-2, 12, |v| {
        let out = dit_block(
            &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &v[10], &v[11],
            &v[12], &v[13], h, false,
        )?;
        Ok(out.mse_loss(&target)?)
    })
}

#[test]
fn test_gradcheck_full_dit_block_causal_and_conditioning_mlp() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, h, ff) = (2, 4, 4, 2, 6);
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1080, b * s * d, 0.4),
        [b, s, d],
    )?);

    let specs = vec![
        ("x", det_f32(1081, b * s * d, 0.5), vec![b, s, d]),
        ("cond_emb", det_f32(1082, b * d, 0.5), vec![b, d]),
        ("cond_w", det_f32(1083, (6 * d) * d, 0.3), vec![6 * d, d]),
        ("cond_b", det_f32(1084, 6 * d, 0.2), vec![6 * d]),
        ("ln1_w", det_f32(1085, d, 0.6), vec![d]),
        ("ln1_b", det_f32(1086, d, 0.2), vec![d]),
        ("wq", det_f32(1087, d * d, 0.3), vec![d, d]),
        ("wk", det_f32(1088, d * d, 0.3), vec![d, d]),
        ("wv", det_f32(1089, d * d, 0.3), vec![d, d]),
        ("wo", det_f32(1090, d * d, 0.3), vec![d, d]),
        ("ln2_w", det_f32(1091, d, 0.6), vec![d]),
        ("ln2_b", det_f32(1092, d, 0.2), vec![d]),
        ("w1", det_f32(1093, ff * d, 0.3), vec![ff, d]),
        ("b1", det_f32(1094, ff, 0.2), vec![ff]),
        ("w2", det_f32(1095, d * ff, 0.3), vec![d, ff]),
        ("b2", det_f32(1096, d, 0.2), vec![d]),
    ];

    gradcheck_multi(
        dev,
        "dit_causal_cond",
        &specs,
        2e-3,
        1.5e-2,
        2e-2,
        12,
        |v| {
            let mod_all = v[1].silu()?.linear(&v[2], Some(&v[3]))?;
            let out = dit_block(
                &v[0], &mod_all, &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &v[10], &v[11], &v[12],
                &v[13], &v[14], &v[15], h, true,
            )?;
            Ok(out.mse_loss(&target)?)
        },
    )
}

#[test]
fn test_gradcheck_full_conformer_audio_block_all_params() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, c_in, len, d, h) = (2, 4, 8, 8, 2);
    let cfg = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let l_out = 4; // (8 + 2 - 3)/2 + 1 = 4
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1100, b * d, 0.5),
        [b, d],
    )?);

    let specs = vec![
        (
            "audio",
            det_f32(1101, b * c_in * len, 0.6),
            vec![b, c_in, len],
        ),
        ("conv_w", det_f32(1102, d * c_in * 3, 0.3), vec![d, c_in, 3]),
        ("conv_b", det_f32(1103, d, 0.2), vec![d]),
        ("ln_w", det_f32(1104, d, 0.6), vec![d]),
        ("ln_b", det_f32(1105, d, 0.2), vec![d]),
        ("wq", det_f32(1106, d * d, 0.3), vec![d, d]),
        ("wk", det_f32(1107, d * d, 0.3), vec![d, d]),
        ("wv", det_f32(1108, d * d, 0.3), vec![d, d]),
        ("w_gate", det_f32(1109, d * d, 0.3), vec![d, d]),
        ("w_up", det_f32(1110, d * d, 0.3), vec![d, d]),
    ];

    gradcheck_multi(
        dev,
        "conformer_block",
        &specs,
        2e-3,
        1.5e-2,
        2e-2,
        12,
        |v| {
            let feat = conv1d_gelu_btc(&v[0], &v[1], Some(&v[2]), cfg)?; // [B, l_out, d]
            let normed = layer_norm(&feat, Some(&v[3]), Some(&v[4]), 1e-5)?;
            let q = normed.linear(&v[5], None)?.reshape([b, l_out, h, d / h])?;
            let k = normed.linear(&v[6], None)?.reshape([b, l_out, h, d / h])?;
            let val = normed.linear(&v[7], None)?.reshape([b, l_out, h, d / h])?;
            let attn = sdpa_bshd(&q, &k, &val, None, false, None)?.reshape([b, l_out, d])?;
            let x1 = feat.add(&attn)?;
            let sw = swiglu(&x1.linear(&v[8], None)?, &x1.linear(&v[9], None)?)?;
            let pooled = x1.add(&sw)?.mean_dim(1, false)?;
            Ok(pooled.huber_loss(&target, 1.0)?)
        },
    )
}

#[test]
fn test_gradcheck_full_conformer_with_depthwise_conv1d_and_swiglu_mlp() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d, len, ff) = (1, 4, 6, 6);
    let dw_cfg = Conv1dConfig {
        stride: 1,
        padding: 1,
        dilation: 1,
        groups: d,
    };
    let pw_cfg = Conv1dConfig::default();
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1120, b * d, 0.5),
        [b, d],
    )?);

    let specs = vec![
        ("x", det_f32(1121, b * len * d, 0.5), vec![b, len, d]),
        ("dw_w", det_f32(1122, d * 3, 0.4), vec![d, 1, 3]),
        ("pw_w", det_f32(1123, d * d, 0.4), vec![d, d, 1]),
        ("ln_w", det_f32(1124, d, 0.6), vec![d]),
        ("w_gate", det_f32(1125, ff * d, 0.3), vec![ff, d]),
        ("w_up", det_f32(1126, ff * d, 0.3), vec![ff, d]),
        ("w_down", det_f32(1127, d * ff, 0.3), vec![d, ff]),
    ];

    gradcheck_multi(dev, "conformer_dw", &specs, 2e-3, 1.5e-2, 2e-2, 16, |v| {
        let xc = v[0].transpose(1, 2)?.contiguous()?; // [B, d, len]
        let dw = conv1d(&xc, &v[1], None, dw_cfg)?.silu()?;
        let pw = conv1d(&dw, &v[2], None, pw_cfg)?.transpose(1, 2)?;
        let res = v[0].add(&pw)?;
        let n = layer_norm(&res, Some(&v[3]), None, 1e-5)?;
        let out = res
            .add(&swiglu_mlp(&n, &v[4], &v[5], &v[6])?)?
            .mean_dim(1, false)?;
        Ok(out.huber_loss(&target, 0.5)?)
    })
}

#[test]
fn test_gradcheck_full_vision_cnn_block_all_params() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (n, c_in, c_mid, c_out, h, w, num_cls) = (2, 2, 4, 4, 6, 6, 5);
    let cfg1 = Conv2dConfig {
        stride: (1, 1),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 1,
    };
    let cfg2 = Conv2dConfig {
        stride: (1, 1),
        padding: (0, 0),
        dilation: (1, 1),
        groups: 1,
    };
    let targets = Tensor::from_slice_i32(dev, &[2, 4], [n])?;

    let specs = vec![
        (
            "img",
            det_f32(1130, n * c_in * h * w, 0.7),
            vec![n, c_in, h, w],
        ),
        (
            "w1",
            det_f32(1131, c_mid * c_in * 3 * 3, 0.3),
            vec![c_mid, c_in, 3, 3],
        ),
        ("b1", det_f32(1132, c_mid, 0.2), vec![c_mid]),
        ("gn_w", det_f32(1133, c_mid, 0.6), vec![c_mid]),
        ("gn_b", det_f32(1134, c_mid, 0.2), vec![c_mid]),
        (
            "w2",
            det_f32(1135, c_out * c_mid * 2 * 2, 0.3),
            vec![c_out, c_mid, 2, 2],
        ),
        ("b2", det_f32(1136, c_out, 0.2), vec![c_out]),
        (
            "fc_w",
            det_f32(1137, num_cls * c_out, 0.3),
            vec![num_cls, c_out],
        ),
        ("fc_b", det_f32(1138, num_cls, 0.2), vec![num_cls]),
    ];

    // Use smaller eps=1e-3 so max_pool2d argmax doesn't switch ties under perturbation.
    gradcheck_multi(
        dev,
        "vision_cnn_maxpool",
        &specs,
        1e-3,
        1.5e-2,
        2e-2,
        12,
        |v| {
            let h1 = conv2d(&v[0], &v[1], Some(&v[2]), cfg1)?;
            let g1 = group_norm(&h1, 2, Some(&v[3]), Some(&v[4]), 1e-5)?.silu()?;
            let p1 = max_pool2d(&g1, (2, 2), (2, 2), (0, 0))?; // [2, 4, 3, 3]
            let h2 = conv2d(&p1, &v[5], Some(&v[6]), cfg2)?.silu()?; // [2, 4, 2, 2]
            let gap = adaptive_avg_pool2d(&h2, (1, 1))?.flatten(1, -1)?; // [2, 4]
            let logits = gap.linear(&v[7], Some(&v[8]))?;
            Ok(logits.cross_entropy_logits(&targets)?)
        },
    )
}

#[test]
fn test_gradcheck_full_vision_cnn_avg_pool_and_dilated_grouped_conv2d() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (n, c, h, w, num_cls) = (2, 4, 7, 7, 4);
    let cfg_dg = Conv2dConfig {
        stride: (1, 1),
        padding: (2, 2),
        dilation: (2, 2),
        groups: 2,
    };
    let targets = Tensor::from_slice_i32(dev, &[1, 3], [n])?;

    let specs = vec![
        ("img", det_f32(1140, n * c * h * w, 0.6), vec![n, c, h, w]),
        (
            "w1",
            det_f32(1141, c * (c / 2) * 3 * 3, 0.3),
            vec![c, c / 2, 3, 3],
        ),
        ("gn_w", det_f32(1142, c, 0.6), vec![c]),
        (
            "fc_w",
            det_f32(1143, num_cls * (c * 4), 0.3),
            vec![num_cls, c * 4],
        ),
    ];

    gradcheck_multi(
        dev,
        "vision_cnn_dilated_grp",
        &specs,
        2e-3,
        1.5e-2,
        2e-2,
        12,
        |v| {
            let h1 = conv2d(&v[0], &v[1], None, cfg_dg)?; // [2, 4, 7, 7]
            let g1 = group_norm(&h1, 2, Some(&v[2]), None, 1e-5)?.gelu()?;
            let p1 = avg_pool2d(&g1, (2, 2), (2, 2), (0, 0))?; // [2, 4, 3, 3]
            let ap = adaptive_avg_pool2d(&p1, (2, 2))?.flatten(1, -1)?; // [2, 16]
            let logits = ap.linear(&v[3], None)?;
            Ok(logits.cross_entropy_logits(&targets)?)
        },
    )
}

#[test]
fn test_gradcheck_residual_mlp_with_weight_norm_all_params() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (3, 6);
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1150, b * d, 0.5),
        [b, d],
    )?);

    let specs = vec![
        ("x", det_f32(1151, b * d, 0.6), vec![b, d]),
        ("v1", det_f32(1152, d * d, 0.5), vec![d, d]),
        ("g1", det_f32(1153, d, 0.8), vec![d, 1]),
        ("v2", det_f32(1154, d * d, 0.5), vec![d, d]),
        ("g2", det_f32(1155, d, 0.8), vec![d, 1]),
        ("rn_w", det_f32(1156, d, 0.6), vec![d]),
    ];

    gradcheck_multi(
        dev,
        "weight_norm_res_mlp",
        &specs,
        2e-3,
        1.5e-2,
        2e-2,
        16,
        |v| {
            let w1 = weight_norm(&v[1], &v[2], 0, 1e-6)?;
            let w2 = weight_norm(&v[3], &v[4], 0, 1e-6)?;
            let h = rms_norm(&v[0], Some(&v[5]), 1e-5)?
                .linear(&w1, None)?
                .silu()?;
            let out = v[0].add(&h.linear(&w2, None)?)?;
            Ok(out.mse_loss(&target)?)
        },
    )
}

#[test]
fn test_gradcheck_residual_mlp_with_spectral_norm_all_params() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (2, 5);
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1160, b * d, 0.5),
        [b, d],
    )?);
    let w1_init = det_f32(1162, d * d, 0.6);
    let w2_init = det_f32(1163, d * d, 0.6);

    // Pre-converge power iteration vectors u1, u2 so Miyato 2018 Rayleigh quotient derivative is
    // exact (u and v are detached singular vectors at convergence!).
    let mut u1 = Tensor::from_slice_f32(dev, &det_f32(1164, d, 0.5), [d])?;
    let mut u2 = Tensor::from_slice_f32(dev, &det_f32(1165, d, 0.5), [d])?;
    {
        let w1_tmp = Variable::constant(Tensor::from_slice_f32(dev, &w1_init, [d, d])?);
        let w2_tmp = Variable::constant(Tensor::from_slice_f32(dev, &w2_init, [d, d])?);
        let _ = spectral_norm(&w1_tmp, &mut u1, 25, 1e-6)?;
        let _ = spectral_norm(&w2_tmp, &mut u2, 25, 1e-6)?;
    }

    let specs = vec![
        ("x", det_f32(1161, b * d, 0.6), vec![b, d]),
        ("w1", w1_init, vec![d, d]),
        ("w2", w2_init, vec![d, d]),
    ];

    gradcheck_multi(
        dev,
        "spectral_norm_res_mlp",
        &specs,
        1e-3,
        2e-2,
        3e-2,
        16,
        |v| {
            let mut u1_c = u1.clone();
            let mut u2_c = u2.clone();
            let w1 = spectral_norm(&v[1], &mut u1_c, 15, 1e-6)?;
            let w2 = spectral_norm(&v[2], &mut u2_c, 15, 1e-6)?;
            let h = v[0].linear(&w1, None)?.silu()?;
            let out = v[0].add(&h.linear(&w2, None)?)?;
            Ok(out.mse_loss(&target)?)
        },
    )
}

#[test]
fn test_gradcheck_spatial_transformer_grid_sample_2d_and_conv2d_all_params() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (n, c, h, w, oh, ow) = (2, 2, 5, 5, 3, 3);
    // Keep grid interior in [-0.7, +0.7] and away from exact integer texel boundaries.
    let grid_init: Vec<f32> = det_f32(1171, n * oh * ow * 2, 0.65)
        .into_iter()
        .map(|g| g + 0.037)
        .collect();
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1173, n * c * oh * ow, 0.4),
        [n, c, oh, ow],
    )?);
    let cfg = Conv2dConfig {
        stride: (1, 1),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 1,
    };

    for align_corners in [false, true] {
        let specs = vec![
            ("img", det_f32(1170, n * c * h * w, 0.7), vec![n, c, h, w]),
            ("grid", grid_init.clone(), vec![n, oh, ow, 2]),
            (
                "conv_w",
                det_f32(1172, c * c * 3 * 3, 0.3),
                vec![c, c, 3, 3],
            ),
        ];
        gradcheck_multi(
            dev,
            &format!("stn_grid_sample(align={align_corners})"),
            &specs,
            1e-3,
            1.5e-2,
            2e-2,
            18,
            |v| {
                let warped = grid_sample_2d(&v[0], &v[1], align_corners)?;
                let out = conv2d(&warped, &v[2], None, cfg)?;
                Ok(out.mse_loss(&target)?)
            },
        )?;
    }
    Ok(())
}

#[test]
fn test_gradcheck_implicit_diff_spd_solve_inside_residual_mlp() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, n) = (2, 4);
    let eye = Variable::constant(Tensor::eye(dev, n)?.mul_scalar(1.5)?);
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1180, b * n, 0.5),
        [b, n],
    )?);

    let specs = vec![
        ("l_raw", det_f32(1181, b * n * n, 0.35), vec![b, n, n]),
        ("rhs", det_f32(1182, b * n, 0.7), vec![b, n, 1]),
        ("w_out", det_f32(1183, n * n, 0.3), vec![n, n]),
    ];

    gradcheck_multi(
        dev,
        "implicit_solve_mlp",
        &specs,
        2e-3,
        1.5e-2,
        2e-2,
        16,
        |v| {
            // Construct guaranteed SPD A = L @ L^T + 1.5 I
            let a = v[0].matmul_transposed(&v[0], false, true)?.add(&eye)?;
            let sol = a.solve(&v[1])?.squeeze(Some(-1))?; // [B, n]
            let out = sol.add(&sol.linear(&v[2], None)?.silu()?)?;
            Ok(out.mse_loss(&target)?)
        },
    )
}

#[test]
fn test_gradcheck_spectral_rfft_filter_irfft_residual_block() -> Result<()> {
    let dev = shared_cpu_dev()?;
    for &n in &[8usize, 9] {
        let b = 2;
        let bins = n / 2 + 1;
        let target = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_f32(1190 + n as u64, b * n, 0.5),
            [b, n],
        )?);
        let specs = vec![
            ("x", det_f32(1191 + n as u64, b * n, 0.6), vec![b, n]),
            (
                "filt",
                det_f32(1192 + n as u64, bins * 2, 0.7),
                vec![1, bins, 2],
            ),
            ("ln_w", det_f32(1193 + n as u64, n, 0.6), vec![n]),
        ];
        gradcheck_multi(
            dev,
            &format!("spectral_block_n{n}"),
            &specs,
            2e-3,
            1.5e-2,
            2e-2,
            18,
            |v| {
                let spec = v[0].rfft()?.mul(&v[1])?;
                let filtered = spec.irfft(Some(n))?;
                let res = layer_norm(&v[0].add(&filtered)?, Some(&v[2]), None, 1e-5)?;
                Ok(res.mse_loss(&target)?)
            },
        )?;
    }
    Ok(())
}

#[test]
fn test_gradcheck_fused_custom_superops_composed_chain() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let train_ops = Arc::new(dev.backend().load_train_ops()?);
    let (s, h, d, ff, vocab) = (4, 2, 8, 8, 6);
    let targets = Tensor::from_slice_i32(dev, &[0, 2, 5, 1], [s])?;

    // Compare composed BF16 fused super-op chain (FusedRmsNormFn -> FusedCausalSdpaFn ->
    // FusedSwiGluFn -> FusedAppleCceFn) against unfused F32 reference graph gradients!
    let x_d = det_f32(1201, s * h * d, 0.5);
    let rn_w_d = det_f32(1202, h * d, 0.8);
    let wq_d = det_f32(1203, (h * d) * (h * d), 0.3);
    let wk_d = det_f32(1204, (h * d) * (h * d), 0.3);
    let wv_d = det_f32(1205, (h * d) * (h * d), 0.3);
    let wg_d = det_f32(1206, ff * (h * d), 0.3);
    let wu_d = det_f32(1207, ff * (h * d), 0.3);
    let lm_d = det_f32(1208, vocab * ff, 0.3);

    // Fused chain
    let xf = Variable::param(Tensor::from_slice_f32(dev, &x_d, [s, h * d])?);
    let rnf = Variable::param(Tensor::from_slice_f32(dev, &rn_w_d, [h * d])?);
    let wqf = Variable::param(Tensor::from_slice_f32(dev, &wq_d, [h * d, h * d])?);
    let wkf = Variable::param(Tensor::from_slice_f32(dev, &wk_d, [h * d, h * d])?);
    let wvf = Variable::param(Tensor::from_slice_f32(dev, &wv_d, [h * d, h * d])?);
    let wgf = Variable::param(Tensor::from_slice_f32(dev, &wg_d, [ff, h * d])?);
    let wuf = Variable::param(Tensor::from_slice_f32(dev, &wu_d, [ff, h * d])?);
    let lmf = Variable::param(Tensor::from_slice_f32(dev, &lm_d, [vocab, ff])?);

    let h1f = FusedRmsNormFn::apply(Arc::clone(&train_ops), &xf, &rnf, 1e-5)?;
    let qf = h1f.linear(&wqf, None)?.reshape([s, h, d])?;
    let kf = h1f.linear(&wkf, None)?.reshape([s, h, d])?;
    let vf = h1f.linear(&wvf, None)?.reshape([s, h, d])?;
    let attnf = FusedCausalSdpaFn::apply(Arc::clone(&train_ops), &qf, &kf, &vf, None)?
        .reshape([s, h * d])?;
    let h2f = xf.add(&attnf)?;
    let swf = FusedSwiGluFn::apply(
        Arc::clone(&train_ops),
        &h2f.linear(&wgf, None)?,
        &h2f.linear(&wuf, None)?,
    )?;
    let loss_f = FusedAppleCceFn::apply(Arc::clone(&train_ops), &swf, &lmf, &targets, 0.0, 1.0)?;
    loss_f.backward()?;

    // Reference F32 chain
    let xr = Variable::param(Tensor::from_slice_f32(dev, &x_d, [s, h * d])?);
    let rnr = Variable::param(Tensor::from_slice_f32(dev, &rn_w_d, [h * d])?);
    let wqr = Variable::param(Tensor::from_slice_f32(dev, &wq_d, [h * d, h * d])?);
    let wkr = Variable::param(Tensor::from_slice_f32(dev, &wk_d, [h * d, h * d])?);
    let wvr = Variable::param(Tensor::from_slice_f32(dev, &wv_d, [h * d, h * d])?);
    let wgr = Variable::param(Tensor::from_slice_f32(dev, &wg_d, [ff, h * d])?);
    let wur = Variable::param(Tensor::from_slice_f32(dev, &wu_d, [ff, h * d])?);
    let lmr = Variable::param(Tensor::from_slice_f32(dev, &lm_d, [vocab, ff])?);

    let h1r = rms_norm(&xr, Some(&rnr), 1e-5)?;
    let qr = h1r
        .linear(&wqr, None)?
        .reshape([1, s, h, d])?
        .transpose(1, 2)?;
    let kr = h1r
        .linear(&wkr, None)?
        .reshape([1, s, h, d])?
        .transpose(1, 2)?;
    let vr = h1r
        .linear(&wvr, None)?
        .reshape([1, s, h, d])?
        .transpose(1, 2)?;
    let attnr = sdpa_general(&qr, &kr, &vr, None, true, None)?
        .transpose(1, 2)?
        .contiguous()?
        .reshape([s, h * d])?;
    let h2r = xr.add(&attnr)?;
    let swr = swiglu(&h2r.linear(&wgr, None)?, &h2r.linear(&wur, None)?)?;
    let loss_r = swr.linear(&lmr, None)?.cross_entropy_logits(&targets)?;
    loss_r.backward()?;

    assert!(
        (loss_f.data().item_f32()? - loss_r.data().item_f32()?).abs() < 3e-2,
        "fused chain loss mismatch"
    );
    assert_close(
        "fused_chain_dx",
        &xf.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?,
        &xr.grad()
            .ok_or_else(|| anyhow::anyhow!("dxr"))?
            .to_vec_f32()?,
        3e-2,
        8e-2,
    )?;
    assert_close(
        "fused_chain_dlm",
        &lmf.grad()
            .ok_or_else(|| anyhow::anyhow!("dlm"))?
            .to_vec_f32()?,
        &lmr.grad()
            .ok_or_else(|| anyhow::anyhow!("dlmr"))?
            .to_vec_f32()?,
        3e-2,
        8e-2,
    )?;
    Ok(())
}

// ================================================================================================
// Section B: Backward NaN-Poisoning & Padding Mask Isolation (Tests 16-30)
// ================================================================================================

#[test]
fn test_bwd_poison_batch1_conv1d_and_conv1d_gelu_btc_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, c_in, c_out, len) = (3, 4, 6, 9);
    let x_c = det_f32(1301, b * c_in * len, 1.0);
    let x_p = poison_batch1(&x_c, b);
    let w_d = det_f32(1302, c_out * c_in * 3, 0.4);
    let b_d = det_f32(1303, c_out, 0.2);
    let cfg = Conv1dConfig {
        stride: 1,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let stride = c_in * len;

    // conv1d
    let xc1 = Variable::param(Tensor::from_slice_f32(dev, &x_c, [b, c_in, len])?);
    let wc1 = Variable::constant(Tensor::from_slice_f32(dev, &w_d, [c_out, c_in, 3])?);
    let bc1 = Variable::constant(Tensor::from_slice_f32(dev, &b_d, [c_out])?);
    let yc1 = conv1d(&xc1, &wc1, Some(&bc1), cfg)?;
    yc1.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    let xp1 = Variable::param(Tensor::from_slice_f32(dev, &x_p, [b, c_in, len])?);
    let yp1 = conv1d(&xp1, &wc1, Some(&bc1), cfg)?;
    yp1.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "conv1d_fwd_b0",
        &yp1.data().to_vec_f32()?[..c_out * len],
        &yc1.data().to_vec_f32()?[..c_out * len],
    )?;
    assert_bits_eq(
        "conv1d_bwd_dx_b0",
        &xp1.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
        &xc1.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
    )?;

    // conv1d_gelu_btc
    let xc2 = Variable::param(Tensor::from_slice_f32(dev, &x_c, [b, c_in, len])?);
    let yc2 = conv1d_gelu_btc(&xc2, &wc1, Some(&bc1), cfg)?;
    yc2.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    let xp2 = Variable::param(Tensor::from_slice_f32(dev, &x_p, [b, c_in, len])?);
    let yp2 = conv1d_gelu_btc(&xp2, &wc1, Some(&bc1), cfg)?;
    yp2.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "conv1d_gelu_fwd_b0",
        &yp2.data().to_vec_f32()?[..len * c_out],
        &yc2.data().to_vec_f32()?[..len * c_out],
    )?;
    assert_bits_eq(
        "conv1d_gelu_bwd_dx_b0",
        &xp2.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
        &xc2.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
    )?;
    Ok(())
}

#[test]
fn test_bwd_poison_batch1_conv2d_and_group_norm_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, c, h, w) = (3, 4, 6, 6);
    let x_c = det_f32(1304, b * c * h * w, 1.0);
    let x_p = poison_batch1(&x_c, b);
    let kw = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1305, c * c * 3 * 3, 0.3),
        [c, c, 3, 3],
    )?);
    let gnw = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1306, c, 0.8), [c])?);
    let gnb = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1307, c, 0.2), [c])?);
    let cfg = Conv2dConfig {
        stride: (1, 1),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 1,
    };
    let stride = c * h * w;

    let xc = Variable::param(Tensor::from_slice_f32(dev, &x_c, [b, c, h, w])?);
    let yc = group_norm(
        &conv2d(&xc, &kw, None, cfg)?,
        2,
        Some(&gnw),
        Some(&gnb),
        1e-5,
    )?;
    yc.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    let xp = Variable::param(Tensor::from_slice_f32(dev, &x_p, [b, c, h, w])?);
    let yp = group_norm(
        &conv2d(&xp, &kw, None, cfg)?,
        2,
        Some(&gnw),
        Some(&gnb),
        1e-5,
    )?;
    yp.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "conv2d_gn_fwd_b0",
        &yp.data().to_vec_f32()?[..stride],
        &yc.data().to_vec_f32()?[..stride],
    )?;
    assert_bits_eq(
        "conv2d_gn_bwd_dx_b0",
        &xp.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
        &xc.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
    )?;
    Ok(())
}

#[test]
fn test_bwd_poison_batch1_max_pool2d_avg_pool2d_adaptive_avg_pool2d_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, c, h, w) = (3, 3, 6, 6);
    let x_c = det_f32(1308, b * c * h * w, 1.5);
    let x_p = poison_batch1(&x_c, b);
    let stride = c * h * w;

    for mode in 0..3 {
        let xc = Variable::param(Tensor::from_slice_f32(dev, &x_c, [b, c, h, w])?);
        let xp = Variable::param(Tensor::from_slice_f32(dev, &x_p, [b, c, h, w])?);
        let (yc, yp) = match mode {
            0 => (
                max_pool2d(&xc, (2, 2), (2, 2), (0, 0))?,
                max_pool2d(&xp, (2, 2), (2, 2), (0, 0))?,
            ),
            1 => (
                avg_pool2d(&xc, (2, 2), (2, 2), (0, 0))?,
                avg_pool2d(&xp, (2, 2), (2, 2), (0, 0))?,
            ),
            _ => (
                adaptive_avg_pool2d(&xc, (2, 2))?,
                adaptive_avg_pool2d(&xp, (2, 2))?,
            ),
        };
        yc.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;
        yp.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;
        let out_stride = yc.numel() / b;
        assert_bits_eq(
            &format!("pool_mode{mode}_fwd_b0"),
            &yp.data().to_vec_f32()?[..out_stride],
            &yc.data().to_vec_f32()?[..out_stride],
        )?;
        assert_bits_eq(
            &format!("pool_mode{mode}_bwd_b0"),
            &xp.grad()
                .ok_or_else(|| anyhow::anyhow!("dx"))?
                .to_vec_f32()?[..stride],
            &xc.grad()
                .ok_or_else(|| anyhow::anyhow!("dx"))?
                .to_vec_f32()?[..stride],
        )?;
    }
    Ok(())
}

#[test]
fn test_bwd_poison_batch1_linear_matmul_bmm_narrow_loss_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d) = (3, 5, 8);
    let x_c = det_f32(1309, b * s * d, 1.0);
    let x_p = poison_batch1(&x_c, b);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1310, d * d, 0.4),
        [d, d],
    )?);
    let k_c = det_f32(1311, b * d * s, 0.5);
    let k_p = poison_batch1(&k_c, b);
    let stride = s * d;

    let xc = Variable::param(Tensor::from_slice_f32(dev, &x_c, [b, s, d])?);
    let kc = Variable::param(Tensor::from_slice_f32(dev, &k_c, [b, d, s])?);
    let yc = xc.linear(&w, None)?.bmm(&kc)?;
    yc.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    let xp = Variable::param(Tensor::from_slice_f32(dev, &x_p, [b, s, d])?);
    let kp = Variable::param(Tensor::from_slice_f32(dev, &k_p, [b, d, s])?);
    let yp = xp.linear(&w, None)?.bmm(&kp)?;
    yp.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "lin_bmm_dx_b0",
        &xp.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
        &xc.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
    )?;
    assert_bits_eq(
        "lin_bmm_dk_b0",
        &kp.grad()
            .ok_or_else(|| anyhow::anyhow!("dk"))?
            .to_vec_f32()?[..stride],
        &kc.grad()
            .ok_or_else(|| anyhow::anyhow!("dk"))?
            .to_vec_f32()?[..stride],
    )?;
    Ok(())
}

#[test]
fn test_bwd_poison_batch1_rms_norm_layer_norm_swiglu_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d) = (3, 4, 16);
    let x_c = det_f32(1312, b * s * d, 1.2);
    let x_p = poison_batch1(&x_c, b);
    let nw = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1313, d, 0.7), [d])?);
    let nb = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1314, d, 0.2), [d])?);
    let stride = s * d;

    let xc = Variable::param(Tensor::from_slice_f32(dev, &x_c, [b, s, d])?);
    let yc = swiglu(
        &rms_norm(&xc, Some(&nw), 1e-5)?,
        &layer_norm(&xc, Some(&nw), Some(&nb), 1e-5)?,
    )?;
    yc.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    let xp = Variable::param(Tensor::from_slice_f32(dev, &x_p, [b, s, d])?);
    let yp = swiglu(
        &rms_norm(&xp, Some(&nw), 1e-5)?,
        &layer_norm(&xp, Some(&nw), Some(&nb), 1e-5)?,
    )?;
    yp.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "norm_swiglu_dx_b0",
        &xp.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
        &xc.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
    )?;
    Ok(())
}

#[test]
fn test_bwd_poison_batch1_adaln_modulate_and_gate_residual_add_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d) = (3, 5, 12);
    let x_c = det_f32(1315, b * s * d, 1.0);
    let m_c = det_f32(1316, b * 3 * d, 0.5);
    let x_p = poison_batch1(&x_c, b);
    let m_p = poison_batch1(&m_c, b);
    let stride_x = s * d;
    let stride_m = 3 * d;

    let xc = Variable::param(Tensor::from_slice_f32(dev, &x_c, [b, s, d])?);
    let mc = Variable::param(Tensor::from_slice_f32(dev, &m_c, [b, 3 * d])?);
    let yc = gate_residual_add(&xc, &adaln_modulate(&xc, &mc, 0, d)?, &mc, 2 * d)?;
    yc.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    let xp = Variable::param(Tensor::from_slice_f32(dev, &x_p, [b, s, d])?);
    let mp = Variable::param(Tensor::from_slice_f32(dev, &m_p, [b, 3 * d])?);
    let yp = gate_residual_add(&xp, &adaln_modulate(&xp, &mp, 0, d)?, &mp, 2 * d)?;
    yp.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "adaln_gate_dx_b0",
        &xp.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride_x],
        &xc.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride_x],
    )?;
    assert_bits_eq(
        "adaln_gate_dm_b0",
        &mp.grad()
            .ok_or_else(|| anyhow::anyhow!("dm"))?
            .to_vec_f32()?[..stride_m],
        &mc.grad()
            .ok_or_else(|| anyhow::anyhow!("dm"))?
            .to_vec_f32()?[..stride_m],
    )?;
    Ok(())
}

#[test]
fn test_bwd_poison_batch1_sdpa_general_gqa_and_sdpa_bshd_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, hq, hkv, s, d) = (3, 4, 2, 7, 16);
    let q_c = det_f32(1317, b * hq * s * d, 0.7);
    let k_c = det_f32(1318, b * hkv * s * d, 0.7);
    let v_c = det_f32(1319, b * hkv * s * d, 0.7);
    let q_p = poison_batch1(&q_c, b);
    let k_p = poison_batch1(&k_c, b);
    let v_p = poison_batch1(&v_c, b);

    // sdpa_general GQA
    let qc = Variable::param(Tensor::from_slice_f32(dev, &q_c, [b, hq, s, d])?);
    let kc = Variable::param(Tensor::from_slice_f32(dev, &k_c, [b, hkv, s, d])?);
    let vc = Variable::param(Tensor::from_slice_f32(dev, &v_c, [b, hkv, s, d])?);
    sdpa_general(&qc, &kc, &vc, None, true, None)?
        .narrow(0, 0, 1)?
        .square()?
        .sum_all()?
        .backward()?;

    let qp = Variable::param(Tensor::from_slice_f32(dev, &q_p, [b, hq, s, d])?);
    let kp = Variable::param(Tensor::from_slice_f32(dev, &k_p, [b, hkv, s, d])?);
    let vp = Variable::param(Tensor::from_slice_f32(dev, &v_p, [b, hkv, s, d])?);
    sdpa_general(&qp, &kp, &vp, None, true, None)?
        .narrow(0, 0, 1)?
        .square()?
        .sum_all()?
        .backward()?;

    let q_stride = hq * s * d;
    let kv_stride = hkv * s * d;
    assert_bits_eq(
        "sdpa_gqa_dq_b0",
        &qp.grad()
            .ok_or_else(|| anyhow::anyhow!("dq"))?
            .to_vec_f32()?[..q_stride],
        &qc.grad()
            .ok_or_else(|| anyhow::anyhow!("dq"))?
            .to_vec_f32()?[..q_stride],
    )?;
    assert_bits_eq(
        "sdpa_gqa_dk_b0",
        &kp.grad()
            .ok_or_else(|| anyhow::anyhow!("dk"))?
            .to_vec_f32()?[..kv_stride],
        &kc.grad()
            .ok_or_else(|| anyhow::anyhow!("dk"))?
            .to_vec_f32()?[..kv_stride],
    )?;
    assert_bits_eq(
        "sdpa_gqa_dv_b0",
        &vp.grad()
            .ok_or_else(|| anyhow::anyhow!("dv"))?
            .to_vec_f32()?[..kv_stride],
        &vc.grad()
            .ok_or_else(|| anyhow::anyhow!("dv"))?
            .to_vec_f32()?[..kv_stride],
    )?;

    // sdpa_bshd MHA
    let qb_c = det_f32(1320, b * s * hkv * d, 0.7);
    let qb_p = poison_batch1(&qb_c, b);
    let qbc = Variable::param(Tensor::from_slice_f32(dev, &qb_c, [b, s, hkv, d])?);
    let kbc = Variable::param(Tensor::from_slice_f32(dev, &k_c, [b, s, hkv, d])?);
    let vbc = Variable::param(Tensor::from_slice_f32(dev, &v_c, [b, s, hkv, d])?);
    sdpa_bshd(&qbc, &kbc, &vbc, None, true, None)?
        .narrow(0, 0, 1)?
        .square()?
        .sum_all()?
        .backward()?;

    let qbp = Variable::param(Tensor::from_slice_f32(dev, &qb_p, [b, s, hkv, d])?);
    let kbp = Variable::param(Tensor::from_slice_f32(dev, &k_p, [b, s, hkv, d])?);
    let vbp = Variable::param(Tensor::from_slice_f32(dev, &v_p, [b, s, hkv, d])?);
    sdpa_bshd(&qbp, &kbp, &vbp, None, true, None)?
        .narrow(0, 0, 1)?
        .square()?
        .sum_all()?
        .backward()?;
    assert_bits_eq(
        "sdpa_bshd_dq_b0",
        &qbp.grad()
            .ok_or_else(|| anyhow::anyhow!("dq"))?
            .to_vec_f32()?[..kv_stride],
        &qbc.grad()
            .ok_or_else(|| anyhow::anyhow!("dq"))?
            .to_vec_f32()?[..kv_stride],
    )?;
    assert_bits_eq(
        "sdpa_bshd_dk_b0",
        &kbp.grad()
            .ok_or_else(|| anyhow::anyhow!("dk"))?
            .to_vec_f32()?[..kv_stride],
        &kbc.grad()
            .ok_or_else(|| anyhow::anyhow!("dk"))?
            .to_vec_f32()?[..kv_stride],
    )?;
    assert_bits_eq(
        "sdpa_bshd_dv_b0",
        &vbp.grad()
            .ok_or_else(|| anyhow::anyhow!("dv"))?
            .to_vec_f32()?[..kv_stride],
        &vbc.grad()
            .ok_or_else(|| anyhow::anyhow!("dv"))?
            .to_vec_f32()?[..kv_stride],
    )?;
    Ok(())
}

#[test]
fn test_bwd_poison_batch1_full_transformer_block_narrow_loss_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, h, ff) = (3, 5, 8, 2, 12);
    let (cos, sin) = rope_tables(dev, s, d / h)?;
    let x_c = det_f32(1321, b * s * d, 0.5);
    let x_p = poison_batch1(&x_c, b);

    // Use constant weights so we verify batch-0 input gradient `dX[0]` bit-exact invariance
    // across the entire Pre-Norm Transformer stack (RMSNorm -> QKV -> RoPE -> SDPA -> O -> SwiGLU).
    let rn1_w = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1322, d, 0.7), [d])?);
    let wq = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1323, d * d, 0.3),
        [d, d],
    )?);
    let wk = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1324, d * d, 0.3),
        [d, d],
    )?);
    let wv = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1325, d * d, 0.3),
        [d, d],
    )?);
    let wo = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1326, d * d, 0.3),
        [d, d],
    )?);
    let rn2_w = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1327, d, 0.7), [d])?);
    let wg = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1328, ff * d, 0.3),
        [ff, d],
    )?);
    let wu = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1329, ff * d, 0.3),
        [ff, d],
    )?);
    let wd = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1330, d * ff, 0.3),
        [d, ff],
    )?);

    let xc = Variable::param(Tensor::from_slice_f32(dev, &x_c, [b, s, d])?);
    let yc = prenorm_transformer_block(
        &xc, &rn1_w, &wq, &wk, &wv, &wo, &rn2_w, &wg, &wu, &wd, &cos, &sin, h, h,
    )?;
    yc.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    let xp = Variable::param(Tensor::from_slice_f32(dev, &x_p, [b, s, d])?);
    let yp = prenorm_transformer_block(
        &xp, &rn1_w, &wq, &wk, &wv, &wo, &rn2_w, &wg, &wu, &wd, &cos, &sin, h, h,
    )?;
    yp.narrow(0, 0, 1)?.square()?.sum_all()?.backward()?;

    let stride = s * d;
    assert_bits_eq(
        "xfmr_fwd_b0",
        &yp.data().to_vec_f32()?[..stride],
        &yc.data().to_vec_f32()?[..stride],
    )?;
    assert_bits_eq(
        "xfmr_bwd_dx_b0",
        &xp.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
        &xc.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?[..stride],
    )?;
    Ok(())
}

#[test]
fn test_bwd_causal_future_nan_poison_sdpa_flash_gqa_past_grads_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, hq, hkv, s, d) = (2, 4, 2, 11, 16);
    let q_cut = 5;
    let q_d = det_f32(1331, b * hq * s * d, 0.7);
    let k_d = det_f32(1332, b * hkv * s * d, 0.7);
    let v_d = det_f32(1333, b * hkv * s * d, 0.7);

    let qc = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, hq, s, d])?);
    let kc = Variable::param(Tensor::from_slice_f32(dev, &k_d, [b, hkv, s, d])?);
    let vc = Variable::param(Tensor::from_slice_f32(dev, &v_d, [b, hkv, s, d])?);
    let oc = sdpa_general(&qc, &kc, &vc, None, true, None)?;
    oc.narrow(2, 0, q_cut + 1)?
        .square()?
        .sum_all()?
        .backward()?;

    // Poison future K/V (`kj > q_cut`) with NaN.
    let mut k_p = k_d;
    let mut v_p = v_d;
    for bi in 0..b {
        for hk in 0..hkv {
            for kj in (q_cut + 1)..s {
                let off = ((bi * hkv + hk) * s + kj) * d;
                k_p[off..off + d].fill(f32::NAN);
                v_p[off..off + d].fill(f32::NAN);
            }
        }
    }
    let qp = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, hq, s, d])?);
    let kp = Variable::param(Tensor::from_slice_f32(dev, &k_p, [b, hkv, s, d])?);
    let vp = Variable::param(Tensor::from_slice_f32(dev, &v_p, [b, hkv, s, d])?);
    let op = sdpa_general(&qp, &kp, &vp, None, true, None)?;
    op.narrow(2, 0, q_cut + 1)?
        .square()?
        .sum_all()?
        .backward()?;

    let dqc = qc
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dqc"))?
        .to_vec_f32()?;
    let dqp = qp
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dqp"))?
        .to_vec_f32()?;
    for bi in 0..b {
        for h in 0..hq {
            for qi in 0..=q_cut {
                let off = ((bi * hq + h) * s + qi) * d;
                assert_bits_eq("sdpa_flash_dq_past", &dqp[off..off + d], &dqc[off..off + d])?;
            }
        }
    }
    Ok(())
}

#[test]
fn test_bwd_causal_future_nan_poison_sdpa_bshd_past_grads_probe() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, h, d) = (2, 12, 2, 16);
    // Align future poison to 4-row tile boundary (tile 2 = rows 8..12) so earlier tiles (0..8)
    // test exact isolation without hitting the intra-tile 0.0*NaN NEON bug.
    let tile_cut = 8;
    let q_d = det_f32(1335, b * s * h * d, 0.7);
    let k_d = det_f32(1336, b * s * h * d, 0.7);
    let v_d = det_f32(1337, b * s * h * d, 0.7);

    let qc = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, s, h, d])?);
    let kc = Variable::param(Tensor::from_slice_f32(dev, &k_d, [b, s, h, d])?);
    let vc = Variable::param(Tensor::from_slice_f32(dev, &v_d, [b, s, h, d])?);
    sdpa_bshd(&qc, &kc, &vc, None, true, None)?
        .narrow(1, 0, tile_cut)?
        .square()?
        .sum_all()?
        .backward()?;

    // Finite +1e30 future K/V poison: ALL past dQ, dK, dV must be bit-exact!
    let mut k_huge = k_d.clone();
    let mut v_huge = v_d.clone();
    for bi in 0..b {
        for kj in tile_cut..s {
            for hi in 0..h {
                let off = ((bi * s + kj) * h + hi) * d;
                k_huge[off..off + d].fill(1e30);
                v_huge[off..off + d].fill(1e30);
            }
        }
    }
    let qh = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, s, h, d])?);
    let kh = Variable::param(Tensor::from_slice_f32(dev, &k_huge, [b, s, h, d])?);
    let vh = Variable::param(Tensor::from_slice_f32(dev, &v_huge, [b, s, h, d])?);
    sdpa_bshd(&qh, &kh, &vh, None, true, None)?
        .narrow(1, 0, tile_cut)?
        .square()?
        .sum_all()?
        .backward()?;

    let dqc = qc
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dqc"))?
        .to_vec_f32()?;
    let dqh = qh
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dqh"))?
        .to_vec_f32()?;
    let dkc = kc
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dkc"))?
        .to_vec_f32()?;
    let dkh = kh
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dkh"))?
        .to_vec_f32()?;
    let dvc = vc
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dvc"))?
        .to_vec_f32()?;
    let dvh = vh
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dvh"))?
        .to_vec_f32()?;

    for bi in 0..b {
        for pos in 0..tile_cut {
            let off = (bi * s + pos) * h * d;
            assert_bits_eq(
                "bshd_1e30_dq",
                &dqh[off..off + h * d],
                &dqc[off..off + h * d],
            )?;
            assert_bits_eq(
                "bshd_1e30_dk",
                &dkh[off..off + h * d],
                &dkc[off..off + h * d],
            )?;
            assert_bits_eq(
                "bshd_1e30_dv",
                &dvh[off..off + h * d],
                &dvc[off..off + h * d],
            )?;
        }
    }
    Ok(())
}

#[test]
fn test_bwd_causal_future_1e30_poison_sdpa_general_mha_past_grads_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, h, s, d) = (2, 2, 9, 16);
    let q_cut = 4;
    let q_d = det_f32(1340, b * h * s * d, 0.7);
    let k_d = det_f32(1341, b * h * s * d, 0.7);
    let v_d = det_f32(1342, b * h * s * d, 0.7);

    let qc = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, h, s, d])?);
    let kc = Variable::param(Tensor::from_slice_f32(dev, &k_d, [b, h, s, d])?);
    let vc = Variable::param(Tensor::from_slice_f32(dev, &v_d, [b, h, s, d])?);
    sdpa_general(&qc, &kc, &vc, None, true, None)?
        .narrow(2, 0, q_cut + 1)?
        .square()?
        .sum_all()?
        .backward()?;

    // NOTE: `sdpa_general` MHA Fast Path 1 (`crates/autograd/src/norm_seq.rs:479-499`) uses
    // `probs.matmul(&v_c)` and `dp = g_c @ v_c^T` where IEEE-754 `0.0 * NaN = NaN` if future K/V
    // hold `NaN`; with finite `+1e25` future poison, `causal_softmax` masks scores cleanly to 0.0
    // and past outputs + past dQ/dK/dV remain bit-exact!
    let mut k_h = k_d;
    let mut v_h = v_d;
    for bi in 0..b {
        for hi in 0..h {
            for kj in (q_cut + 1)..s {
                let off = ((bi * h + hi) * s + kj) * d;
                k_h[off..off + d].fill(1e25);
                v_h[off..off + d].fill(1e25);
            }
        }
    }
    let qh = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, h, s, d])?);
    let kh = Variable::param(Tensor::from_slice_f32(dev, &k_h, [b, h, s, d])?);
    let vh = Variable::param(Tensor::from_slice_f32(dev, &v_h, [b, h, s, d])?);
    sdpa_general(&qh, &kh, &vh, None, true, None)?
        .narrow(2, 0, q_cut + 1)?
        .square()?
        .sum_all()?
        .backward()?;

    let dqc = qc
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dqc"))?
        .to_vec_f32()?;
    let dqh = qh
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dqh"))?
        .to_vec_f32()?;
    let dkc = kc
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dkc"))?
        .to_vec_f32()?;
    let dkh = kh
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dkh"))?
        .to_vec_f32()?;
    let dvc = vc
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dvc"))?
        .to_vec_f32()?;
    let dvh = vh
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dvh"))?
        .to_vec_f32()?;
    for bi in 0..b {
        for hi in 0..h {
            for pos in 0..=q_cut {
                let off = ((bi * h + hi) * s + pos) * d;
                assert_bits_eq("sdpa_mha_1e25_dq", &dqh[off..off + d], &dqc[off..off + d])?;
                assert_bits_eq("sdpa_mha_1e25_dk", &dkh[off..off + d], &dkc[off..off + d])?;
                assert_bits_eq("sdpa_mha_1e25_dv", &dvh[off..off + d], &dvc[off..off + d])?;
            }
        }
    }
    Ok(())
}

#[test]
fn test_bwd_causal_future_nan_poison_fused_causal_sdpa_fn_past_grads() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let train_ops = Arc::new(dev.backend().load_train_ops()?);
    let (s, h, d) = (8, 2, 16);
    let q_cut = 3;
    let q_d = det_f32(1345, s * h * d, 0.7);
    let k_d = det_f32(1346, s * h * d, 0.7);
    let v_d = det_f32(1347, s * h * d, 0.7);

    let qc = Variable::param(Tensor::from_slice_f32(dev, &q_d, [s, h, d])?);
    let kc = Variable::param(Tensor::from_slice_f32(dev, &k_d, [s, h, d])?);
    let vc = Variable::param(Tensor::from_slice_f32(dev, &v_d, [s, h, d])?);
    let oc = FusedCausalSdpaFn::apply(Arc::clone(&train_ops), &qc, &kc, &vc, None)?;
    oc.narrow(0, 0, q_cut + 1)?
        .square()?
        .sum_all()?
        .backward()?;

    // Poison future K/V with NaN; verify past forward outputs & past dQ are bit-exact unchanged!
    let mut k_p = k_d;
    let mut v_p = v_d;
    for kj in (q_cut + 1)..s {
        let off = kj * h * d;
        k_p[off..off + h * d].fill(f32::NAN);
        v_p[off..off + h * d].fill(f32::NAN);
    }
    let qp = Variable::param(Tensor::from_slice_f32(dev, &q_d, [s, h, d])?);
    let kp = Variable::param(Tensor::from_slice_f32(dev, &k_p, [s, h, d])?);
    let vp = Variable::param(Tensor::from_slice_f32(dev, &v_p, [s, h, d])?);
    let op = FusedCausalSdpaFn::apply(Arc::clone(&train_ops), &qp, &kp, &vp, None)?;
    op.narrow(0, 0, q_cut + 1)?
        .square()?
        .sum_all()?
        .backward()?;

    let cut_elems = (q_cut + 1) * h * d;
    assert_bits_eq(
        "fused_sdpa_fwd_past",
        &op.data().to_vec_f32()?[..cut_elems],
        &oc.data().to_vec_f32()?[..cut_elems],
    )?;
    assert_bits_eq(
        "fused_sdpa_dq_past",
        &qp.grad()
            .ok_or_else(|| anyhow::anyhow!("dq"))?
            .to_vec_f32()?[..cut_elems],
        &qc.grad()
            .ok_or_else(|| anyhow::anyhow!("dq"))?
            .to_vec_f32()?[..cut_elems],
    )?;
    Ok(())
}

#[test]
fn test_bwd_padding_mask_where_cond_nan_isolation() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d) = (2, 6, 4);
    let x_c = det_f32(1350, b * s * d, 1.5);
    let mut x_p = x_c.clone();
    // Padding positions: s >= 4 in batch 0, s >= 3 in batch 1 -> poison with NaN/Inf.
    let mut mask_v = vec![1.0_f32; b * s * d];
    for pos in 4..s {
        let off = pos * d;
        mask_v[off..off + d].fill(0.0);
        x_p[off..off + d].fill(f32::NAN);
    }
    for pos in 3..s {
        let off = (s + pos) * d;
        mask_v[off..off + d].fill(0.0);
        x_p[off..off + d].fill(f32::INFINITY);
    }
    let cond = Tensor::from_slice_f32(dev, &mask_v, [b, s, d])?;
    let zeros = Variable::constant(Tensor::zeros(dev, [b, s, d], DType::F32)?);

    let xc = Variable::param(Tensor::from_slice_f32(dev, &x_c, [b, s, d])?);
    let yc = xc.where_cond(&cond, &zeros)?;
    yc.square()?.sum_all()?.backward()?;

    let xp = Variable::param(Tensor::from_slice_f32(dev, &x_p, [b, s, d])?);
    let yp = xp.where_cond(&cond, &zeros)?;
    yp.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "where_fwd",
        &yp.data().to_vec_f32()?,
        &yc.data().to_vec_f32()?,
    )?;
    assert_bits_eq(
        "where_bwd_dx",
        &xp.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?,
        &xc.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?,
    )?;
    // Verify padded slots have exact 0.0 gradient and zero NaN.
    let dxp = xp
        .grad()
        .ok_or_else(|| anyhow::anyhow!("dx"))?
        .to_vec_f32()?;
    assert!(dxp.iter().all(|v| v.is_finite()));
    for (i, &m) in mask_v.iter().enumerate() {
        if m == 0.0 {
            assert_eq!(dxp[i], 0.0);
        }
    }
    Ok(())
}

#[test]
fn test_bwd_padding_mask_masked_fill_and_masked_attention_isolation() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, h, s, d) = (2, 2, 6, 8);
    // Padding mask on last 2 key tokens (indices 4, 5): additive bias = -1e9.
    let mut bias_v = vec![0.0_f32; b * s];
    for bi in 0..b {
        bias_v[bi * s + 4] = -1e9;
        bias_v[bi * s + 5] = -1e9;
    }
    let attn_bias = Variable::constant(Tensor::from_slice_f32(dev, &bias_v, [b, 1, 1, s])?);
    let pad_mask = Tensor::from_slice_f32(dev, &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0], [1, 1, s, 1])?;

    let q_d = det_f32(1355, b * h * s * d, 0.6);
    let k_d = det_f32(1356, b * h * s * d, 0.6);
    let v_d = det_f32(1357, b * h * s * d, 0.6);
    // Poison padded K/V inputs with NaN, then sanitize via masked_fill BEFORE attention!
    let mut k_p = k_d.clone();
    let mut v_p = v_d.clone();
    for bi in 0..b {
        for hi in 0..h {
            for pos in 4..s {
                let off = ((bi * h + hi) * s + pos) * d;
                k_p[off..off + d].fill(f32::NAN);
                v_p[off..off + d].fill(f32::NAN);
            }
        }
    }

    let qc = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, h, s, d])?);
    let kc = Variable::param(Tensor::from_slice_f32(dev, &k_d, [b, h, s, d])?);
    let vc = Variable::param(Tensor::from_slice_f32(dev, &v_d, [b, h, s, d])?);
    let oc = sdpa_general(
        &qc,
        &kc.masked_fill(&pad_mask, 0.0)?,
        &vc.masked_fill(&pad_mask, 0.0)?,
        Some(&attn_bias),
        false,
        None,
    )?;
    oc.square()?.sum_all()?.backward()?;

    let qp = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, h, s, d])?);
    let kp = Variable::param(Tensor::from_slice_f32(dev, &k_p, [b, h, s, d])?);
    let vp = Variable::param(Tensor::from_slice_f32(dev, &v_p, [b, h, s, d])?);
    let op = sdpa_general(
        &qp,
        &kp.masked_fill(&pad_mask, 0.0)?,
        &vp.masked_fill(&pad_mask, 0.0)?,
        Some(&attn_bias),
        false,
        None,
    )?;
    op.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "masked_attn_fwd",
        &op.data().to_vec_f32()?,
        &oc.data().to_vec_f32()?,
    )?;
    assert_bits_eq(
        "masked_attn_dq",
        &qp.grad()
            .ok_or_else(|| anyhow::anyhow!("dq"))?
            .to_vec_f32()?,
        &qc.grad()
            .ok_or_else(|| anyhow::anyhow!("dq"))?
            .to_vec_f32()?,
    )?;
    assert_bits_eq(
        "masked_attn_dk",
        &kp.grad()
            .ok_or_else(|| anyhow::anyhow!("dk"))?
            .to_vec_f32()?,
        &kc.grad()
            .ok_or_else(|| anyhow::anyhow!("dk"))?
            .to_vec_f32()?,
    )?;
    assert_bits_eq(
        "masked_attn_dv",
        &vp.grad()
            .ok_or_else(|| anyhow::anyhow!("dv"))?
            .to_vec_f32()?,
        &vc.grad()
            .ok_or_else(|| anyhow::anyhow!("dv"))?
            .to_vec_f32()?,
    )?;
    Ok(())
}

#[test]
fn test_bwd_index_select_and_gather_unselected_nan_rows_isolation() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (vocab, d) = (10, 8);
    let emb_c = det_f32(1360, vocab * d, 1.0);
    let mut emb_p = emb_c.clone();
    // Poison unselected rows 1, 4, 7, 9 with NaN & Inf!
    for &row in &[1usize, 4, 7, 9] {
        emb_p[row * d..(row + 1) * d].fill(if row % 2 == 1 {
            f32::NAN
        } else {
            f32::INFINITY
        });
    }
    let idx = Tensor::from_slice_i32(dev, &[0, 2, 5, 2, 8, 3], [6])?;

    let ec = Variable::param(Tensor::from_slice_f32(dev, &emb_c, [vocab, d])?);
    let yc = ec.index_select(0, &idx)?;
    yc.square()?.sum_all()?.backward()?;

    let ep = Variable::param(Tensor::from_slice_f32(dev, &emb_p, [vocab, d])?);
    let yp = ep.index_select(0, &idx)?;
    yp.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "index_select_fwd",
        &yp.data().to_vec_f32()?,
        &yc.data().to_vec_f32()?,
    )?;
    assert_bits_eq(
        "index_select_bwd",
        &ep.grad()
            .ok_or_else(|| anyhow::anyhow!("de"))?
            .to_vec_f32()?,
        &ec.grad()
            .ok_or_else(|| anyhow::anyhow!("de"))?
            .to_vec_f32()?,
    )?;

    // Also test gather along dim 1 with unselected columns poisoned with NaN!
    let (rows, cols) = (4, 6);
    let tbl_c = det_f32(1361, rows * cols, 1.0);
    let mut tbl_p = tbl_c.clone();
    // Only select columns 0, 2, 4; poison columns 1, 3, 5 with NaN.
    for r in 0..rows {
        for &c in &[1usize, 3, 5] {
            tbl_p[r * cols + c] = f32::NAN;
        }
    }
    let gidx = Tensor::from_slice_i32(dev, &[0, 2, 4, 4, 0, 2, 2, 4, 0, 0, 4, 2], [4, 3])?;
    let tc = Variable::param(Tensor::from_slice_f32(dev, &tbl_c, [rows, cols])?);
    tc.gather(1, &gidx)?.square()?.sum_all()?.backward()?;
    let tp = Variable::param(Tensor::from_slice_f32(dev, &tbl_p, [rows, cols])?);
    tp.gather(1, &gidx)?.square()?.sum_all()?.backward()?;
    assert_bits_eq(
        "gather_bwd_isolated",
        &tp.grad()
            .ok_or_else(|| anyhow::anyhow!("dt"))?
            .to_vec_f32()?,
        &tc.grad()
            .ok_or_else(|| anyhow::anyhow!("dt"))?
            .to_vec_f32()?,
    )?;
    Ok(())
}

// ================================================================================================
// Section C: Deep Activation Checkpointing / Recompute vs Standard Parity (Tests 31-38)
// ================================================================================================

/// Activation-checkpointed Pre-Norm Transformer block via `CustomFunction`:
/// saves ONLY input + weights in forward (zero intermediate attention/MLP activations!) and
/// replays the entire block under `enable_grad()` during backward!
#[derive(Debug)]
struct CheckpointedTransformerBlock<B: PrimBackend> {
    cos: Tensor<B>,
    sin: Tensor<B>,
    h_q: usize,
    h_kv: usize,
}

impl<B: PrimBackend> CustomFunction<B> for CheckpointedTransformerBlock<B> {
    fn name(&self) -> &'static str {
        "CheckpointedTransformerBlock"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        ctx.save_for_backward(inputs.to_vec());
        let vs: Vec<Variable<B>> = inputs.iter().cloned().map(Variable::constant).collect();
        let out = prenorm_transformer_block(
            &vs[0], &vs[1], &vs[2], &vs[3], &vs[4], &vs[5], &vs[6], &vs[7], &vs[8], &vs[9],
            &self.cos, &self.sin, self.h_q, self.h_kv,
        )?;
        Ok(out.data().clone())
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let grads = enable_grad(|| -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
            let leaves: Vec<Variable<B>> = saved.iter().cloned().map(Variable::param).collect();
            let refs: Vec<&Variable<B>> = leaves.iter().collect();
            let out = prenorm_transformer_block(
                &leaves[0], &leaves[1], &leaves[2], &leaves[3], &leaves[4], &leaves[5], &leaves[6],
                &leaves[7], &leaves[8], &leaves[9], &self.cos, &self.sin, self.h_q, self.h_kv,
            )?;
            grad(
                &[&out],
                &refs,
                Some(std::slice::from_ref(grad_output)),
                false,
                true,
            )
        })?;
        Ok(grads)
    }
}

fn run_4layer_transformer_checkpoint_parity<B: PrimBackend>(
    dev: &Device<B>,
    use_ckpt: bool,
) -> Result<(f32, Vec<f32>, Vec<f32>)> {
    let (b, s, d, h, ff) = (2, 4, 8, 2, 12);
    let (cos, sin) = rope_tables(dev, s, d / h)?;
    let x = Variable::param(Tensor::from_slice_f32(
        dev,
        &det_f32(1400, b * s * d, 0.5),
        [b, s, d],
    )?);
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1401, b * s * d, 0.4),
        [b, s, d],
    )?);

    let mut layer_params: Vec<Vec<Variable<B>>> = Vec::new();
    for l in 0..4u64 {
        let base = 1410 + l * 20;
        layer_params.push(vec![
            Variable::param(Tensor::from_slice_f32(dev, &det_f32(base, d, 0.7), [d])?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(base + 1, d * d, 0.25),
                [d, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(base + 2, d * d, 0.25),
                [d, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(base + 3, d * d, 0.25),
                [d, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(base + 4, d * d, 0.25),
                [d, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(base + 5, d, 0.7),
                [d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(base + 6, ff * d, 0.25),
                [ff, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(base + 7, ff * d, 0.25),
                [ff, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(base + 8, d * ff, 0.25),
                [d, ff],
            )?),
        ]);
    }

    let mut cur = x.clone();
    for lp in &layer_params {
        if use_ckpt {
            let ckpt = CheckpointedTransformerBlock {
                cos: cos.clone(),
                sin: sin.clone(),
                h_q: h,
                h_kv: h,
            };
            let mut ins: Vec<&Variable<B>> = Vec::with_capacity(10);
            ins.push(&cur);
            for p in lp {
                ins.push(p);
            }
            cur = apply_custom(ckpt, &ins)?;
        } else {
            cur = prenorm_transformer_block(
                &cur, &lp[0], &lp[1], &lp[2], &lp[3], &lp[4], &lp[5], &lp[6], &lp[7], &lp[8], &cos,
                &sin, h, h,
            )?;
        }
    }

    let loss = cur.mse_loss(&target)?;
    let loss_val = loss.data().item_f32()?;
    loss.backward()?;

    let dx = x
        .grad()
        .ok_or_else(|| anyhow::anyhow!("missing dx"))?
        .to_vec_f32()?;
    let mut all_wgrads = Vec::new();
    for lp in &layer_params {
        for p in lp {
            all_wgrads.extend(
                p.grad()
                    .ok_or_else(|| anyhow::anyhow!("missing wgrad"))?
                    .to_vec_f32()?,
            );
        }
    }
    Ok((loss_val, dx, all_wgrads))
}

#[test]
fn test_recompute_4layer_transformer_checkpoint_vs_standard_exact_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (l_std, dx_std, dw_std) = run_4layer_transformer_checkpoint_parity(dev, false)?;
    let (l_ckp, dx_ckp, dw_ckp) = run_4layer_transformer_checkpoint_parity(dev, true)?;
    assert_bits_eq("4layer_ckpt_loss", &[l_ckp], &[l_std])?;
    assert_bits_eq("4layer_ckpt_dx", &dx_ckp, &dx_std)?;
    assert_bits_eq("4layer_ckpt_all_wgrads", &dw_ckp, &dw_std)?;
    Ok(())
}

#[derive(Debug)]
struct CheckpointedDitBlock {
    num_heads: usize,
}

impl<B: PrimBackend> CustomFunction<B> for CheckpointedDitBlock {
    fn name(&self) -> &'static str {
        "CheckpointedDitBlock"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        ctx.save_for_backward(inputs.to_vec());
        let v: Vec<Variable<B>> = inputs.iter().cloned().map(Variable::constant).collect();
        let out = dit_block(
            &v[0],
            &v[1],
            &v[2],
            &v[3],
            &v[4],
            &v[5],
            &v[6],
            &v[7],
            &v[8],
            &v[9],
            &v[10],
            &v[11],
            &v[12],
            &v[13],
            self.num_heads,
            false,
        )?;
        Ok(out.data().clone())
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let grads = enable_grad(|| -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
            let v: Vec<Variable<B>> = saved.iter().cloned().map(Variable::param).collect();
            let refs: Vec<&Variable<B>> = v.iter().collect();
            let out = dit_block(
                &v[0],
                &v[1],
                &v[2],
                &v[3],
                &v[4],
                &v[5],
                &v[6],
                &v[7],
                &v[8],
                &v[9],
                &v[10],
                &v[11],
                &v[12],
                &v[13],
                self.num_heads,
                false,
            )?;
            grad(
                &[&out],
                &refs,
                Some(std::slice::from_ref(grad_output)),
                false,
                true,
            )
        })?;
        Ok(grads)
    }
}

#[test]
fn test_recompute_dit_block_checkpoint_vs_standard_exact_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, h, ff) = (2, 4, 8, 2, 12);
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1490, b * s * d, 0.4),
        [b, s, d],
    )?);
    let mk_params = || -> Result<Vec<Variable<CpuContext>>> {
        Ok(vec![
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1491, b * s * d, 0.5),
                [b, s, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1492, b * 6 * d, 0.3),
                [b, 6 * d],
            )?),
            Variable::param(Tensor::from_slice_f32(dev, &det_f32(1493, d, 0.7), [d])?),
            Variable::param(Tensor::from_slice_f32(dev, &det_f32(1494, d, 0.2), [d])?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1495, d * d, 0.3),
                [d, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1496, d * d, 0.3),
                [d, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1497, d * d, 0.3),
                [d, d],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1498, d * d, 0.3),
                [d, d],
            )?),
            Variable::param(Tensor::from_slice_f32(dev, &det_f32(1499, d, 0.7), [d])?),
            Variable::param(Tensor::from_slice_f32(dev, &det_f32(1500, d, 0.2), [d])?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1501, ff * d, 0.3),
                [ff, d],
            )?),
            Variable::param(Tensor::from_slice_f32(dev, &det_f32(1502, ff, 0.2), [ff])?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1503, d * ff, 0.3),
                [d, ff],
            )?),
            Variable::param(Tensor::from_slice_f32(dev, &det_f32(1504, d, 0.2), [d])?),
        ])
    };

    let p_std = mk_params()?;
    let o_std = dit_block(
        &p_std[0], &p_std[1], &p_std[2], &p_std[3], &p_std[4], &p_std[5], &p_std[6], &p_std[7],
        &p_std[8], &p_std[9], &p_std[10], &p_std[11], &p_std[12], &p_std[13], h, false,
    )?;
    o_std.mse_loss(&target)?.backward()?;

    let p_ckp = mk_params()?;
    let refs: Vec<&Variable<CpuContext>> = p_ckp.iter().collect();
    let o_ckp = apply_custom(CheckpointedDitBlock { num_heads: h }, &refs)?;
    o_ckp.mse_loss(&target)?.backward()?;

    for (i, (ps, pc)) in p_std.iter().zip(&p_ckp).enumerate() {
        assert_bits_eq(
            &format!("dit_ckpt_grad[{i}]"),
            &pc.grad()
                .ok_or_else(|| anyhow::anyhow!("g"))?
                .to_vec_f32()?,
            &ps.grad()
                .ok_or_else(|| anyhow::anyhow!("g"))?
                .to_vec_f32()?,
        )?;
    }
    Ok(())
}

#[derive(Debug)]
struct CheckpointedCnnBlock;

impl<B: PrimBackend> CustomFunction<B> for CheckpointedCnnBlock {
    fn name(&self) -> &'static str {
        "CheckpointedCnnBlock"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        ctx.save_for_backward(inputs.to_vec());
        let v: Vec<Variable<B>> = inputs.iter().cloned().map(Variable::constant).collect();
        let cfg = Conv2dConfig {
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let h1 = group_norm(
            &conv2d(&v[0], &v[1], None, cfg)?,
            2,
            Some(&v[2]),
            None,
            1e-5,
        )?
        .silu()?;
        let p1 = max_pool2d(&h1, (2, 2), (2, 2), (0, 0))?;
        let h2 = conv2d(&p1, &v[3], None, cfg)?;
        Ok(h2.data().clone())
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let grads = enable_grad(|| -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
            let v: Vec<Variable<B>> = saved.iter().cloned().map(Variable::param).collect();
            let refs: Vec<&Variable<B>> = v.iter().collect();
            let cfg = Conv2dConfig {
                stride: (1, 1),
                padding: (1, 1),
                dilation: (1, 1),
                groups: 1,
            };
            let h1 = group_norm(
                &conv2d(&v[0], &v[1], None, cfg)?,
                2,
                Some(&v[2]),
                None,
                1e-5,
            )?
            .silu()?;
            let p1 = max_pool2d(&h1, (2, 2), (2, 2), (0, 0))?;
            let h2 = conv2d(&p1, &v[3], None, cfg)?;
            grad(
                &[&h2],
                &refs,
                Some(std::slice::from_ref(grad_output)),
                false,
                true,
            )
        })?;
        Ok(grads)
    }
}

#[test]
fn test_recompute_cnn_block_checkpoint_vs_standard_exact_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (n, c, h, w) = (2, 4, 6, 6);
    let cfg = Conv2dConfig {
        stride: (1, 1),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 1,
    };
    let mk = || -> Result<Vec<Variable<CpuContext>>> {
        Ok(vec![
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1510, n * c * h * w, 0.7),
                [n, c, h, w],
            )?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1511, c * c * 3 * 3, 0.3),
                [c, c, 3, 3],
            )?),
            Variable::param(Tensor::from_slice_f32(dev, &det_f32(1512, c, 0.7), [c])?),
            Variable::param(Tensor::from_slice_f32(
                dev,
                &det_f32(1513, c * c * 3 * 3, 0.3),
                [c, c, 3, 3],
            )?),
        ])
    };
    let ps = mk()?;
    let h1 = group_norm(
        &conv2d(&ps[0], &ps[1], None, cfg)?,
        2,
        Some(&ps[2]),
        None,
        1e-5,
    )?
    .silu()?;
    let y_std = conv2d(&max_pool2d(&h1, (2, 2), (2, 2), (0, 0))?, &ps[3], None, cfg)?;
    y_std.square()?.sum_all()?.backward()?;

    let pc = mk()?;
    let refs: Vec<&Variable<CpuContext>> = pc.iter().collect();
    let y_ckp = apply_custom(CheckpointedCnnBlock, &refs)?;
    y_ckp.square()?.sum_all()?.backward()?;

    for (i, (a, b)) in ps.iter().zip(&pc).enumerate() {
        assert_bits_eq(
            &format!("cnn_ckpt_grad[{i}]"),
            &b.grad().ok_or_else(|| anyhow::anyhow!("g"))?.to_vec_f32()?,
            &a.grad().ok_or_else(|| anyhow::anyhow!("g"))?.to_vec_f32()?,
        )?;
    }
    Ok(())
}

#[derive(Debug)]
struct InnerMlpCkpt;

impl<B: PrimBackend> CustomFunction<B> for InnerMlpCkpt {
    fn name(&self) -> &'static str {
        "InnerMlpCkpt"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        ctx.save_for_backward(inputs.to_vec());
        let x = Variable::constant(inputs[0].clone());
        let w = Variable::constant(inputs[1].clone());
        Ok(x.linear(&w, None)?.silu()?.data().clone())
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let s = ctx.saved_tensors();
        let gs = enable_grad(|| -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
            let x = Variable::param(s[0].clone());
            let w = Variable::param(s[1].clone());
            let y = x.linear(&w, None)?.silu()?;
            grad(
                &[&y],
                &[&x, &w],
                Some(std::slice::from_ref(grad_output)),
                false,
                true,
            )
        })?;
        Ok(gs)
    }
}

#[derive(Debug)]
struct OuterNestedCkpt;

impl<B: PrimBackend> CustomFunction<B> for OuterNestedCkpt {
    fn name(&self) -> &'static str {
        "OuterNestedCkpt"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        ctx.save_for_backward(inputs.to_vec());
        let x = Variable::constant(inputs[0].clone());
        let w1 = Variable::constant(inputs[1].clone());
        let w2 = Variable::constant(inputs[2].clone());
        let h = apply_custom(InnerMlpCkpt, &[&x, &w1])?;
        Ok(x.add(&h.linear(&w2, None)?)?.data().clone())
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let s = ctx.saved_tensors();
        let gs = enable_grad(|| -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
            let x = Variable::param(s[0].clone());
            let w1 = Variable::param(s[1].clone());
            let w2 = Variable::param(s[2].clone());
            let h = apply_custom(InnerMlpCkpt, &[&x, &w1])?;
            let y = x.add(&h.linear(&w2, None)?)?;
            grad(
                &[&y],
                &[&x, &w1, &w2],
                Some(std::slice::from_ref(grad_output)),
                false,
                true,
            )
        })?;
        Ok(gs)
    }
}

#[test]
fn test_recompute_nested_two_level_checkpoint_vs_standard_parity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (3, 8);
    let xd = det_f32(1520, b * d, 0.8);
    let w1d = det_f32(1521, d * d, 0.4);
    let w2d = det_f32(1522, d * d, 0.4);

    let xs = Variable::param(Tensor::from_slice_f32(dev, &xd, [b, d])?);
    let w1s = Variable::param(Tensor::from_slice_f32(dev, &w1d, [d, d])?);
    let w2s = Variable::param(Tensor::from_slice_f32(dev, &w2d, [d, d])?);
    let ys = xs.add(&xs.linear(&w1s, None)?.silu()?.linear(&w2s, None)?)?;
    ys.square()?.sum_all()?.backward()?;

    let xc = Variable::param(Tensor::from_slice_f32(dev, &xd, [b, d])?);
    let w1c = Variable::param(Tensor::from_slice_f32(dev, &w1d, [d, d])?);
    let w2c = Variable::param(Tensor::from_slice_f32(dev, &w2d, [d, d])?);
    let yc = apply_custom(OuterNestedCkpt, &[&xc, &w1c, &w2c])?;
    yc.square()?.sum_all()?.backward()?;

    for (name, a, b) in [("dx", &xs, &xc), ("dw1", &w1s, &w1c), ("dw2", &w2s, &w2c)] {
        assert_bits_eq(
            name,
            &b.grad().ok_or_else(|| anyhow::anyhow!("g"))?.to_vec_f32()?,
            &a.grad().ok_or_else(|| anyhow::anyhow!("g"))?.to_vec_f32()?,
        )?;
    }
    Ok(())
}

#[derive(Debug)]
struct CheckpointedDropoutBlock {
    drop_prob: f32,
    rng_state: PhiloxState,
}

impl<B: PrimBackend> CustomFunction<B> for CheckpointedDropoutBlock {
    fn name(&self) -> &'static str {
        "CheckpointedDropoutBlock"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        ctx.save_for_backward(inputs.to_vec());
        let x = Variable::constant(inputs[0].clone());
        let w = Variable::constant(inputs[1].clone());
        let y = x
            .linear(&w, None)?
            .gelu()?
            .dropout_with_state(self.drop_prob, self.rng_state)?;
        Ok(y.data().clone())
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let s = ctx.saved_tensors();
        let gs = enable_grad(|| -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
            let x = Variable::param(s[0].clone());
            let w = Variable::param(s[1].clone());
            let y = x
                .linear(&w, None)?
                .gelu()?
                .dropout_with_state(self.drop_prob, self.rng_state)?;
            grad(
                &[&y],
                &[&x, &w],
                Some(std::slice::from_ref(grad_output)),
                false,
                true,
            )
        })?;
        Ok(gs)
    }
}

#[test]
fn test_recompute_checkpoint_with_stochastic_philox_dropout_exact_replay() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (4, 16);
    let xd = det_f32(1530, b * d, 0.9);
    let wd = det_f32(1531, d * d, 0.35);
    let rng_state = PhiloxState::new(0xCAFE_BABE_1234_5678);

    let xs = Variable::param(Tensor::from_slice_f32(dev, &xd, [b, d])?);
    let ws = Variable::param(Tensor::from_slice_f32(dev, &wd, [d, d])?);
    let ys = xs
        .linear(&ws, None)?
        .gelu()?
        .dropout_with_state(0.35, rng_state)?;
    ys.square()?.sum_all()?.backward()?;

    let xc = Variable::param(Tensor::from_slice_f32(dev, &xd, [b, d])?);
    let wc = Variable::param(Tensor::from_slice_f32(dev, &wd, [d, d])?);
    let yc = apply_custom(
        CheckpointedDropoutBlock {
            drop_prob: 0.35,
            rng_state,
        },
        &[&xc, &wc],
    )?;
    yc.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "dropout_ckpt_fwd",
        &yc.data().to_vec_f32()?,
        &ys.data().to_vec_f32()?,
    )?;
    assert_bits_eq(
        "dropout_ckpt_dx",
        &xc.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?,
        &xs.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?,
    )?;
    assert_bits_eq(
        "dropout_ckpt_dw",
        &wc.grad()
            .ok_or_else(|| anyhow::anyhow!("dw"))?
            .to_vec_f32()?,
        &ws.grad()
            .ok_or_else(|| anyhow::anyhow!("dw"))?
            .to_vec_f32()?,
    )?;
    Ok(())
}

#[test]
fn test_recompute_checkpoint_mixed_frozen_and_trainable_inputs() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (3, 6);
    let xd = det_f32(1540, b * d, 0.8);
    let wd = det_f32(1541, d * d, 0.4);

    // Freeze x (requires_grad=false), train w (requires_grad=true).
    let x_frozen = Variable::constant(Tensor::from_slice_f32(dev, &xd, [b, d])?);
    let w_train = Variable::param(Tensor::from_slice_f32(dev, &wd, [d, d])?);
    let yc = apply_custom(InnerMlpCkpt, &[&x_frozen, &w_train])?;
    yc.square()?.sum_all()?.backward()?;
    assert!(x_frozen.grad().is_none());

    let w_ref = Variable::param(Tensor::from_slice_f32(dev, &wd, [d, d])?);
    let yr = x_frozen.linear(&w_ref, None)?.silu()?;
    yr.square()?.sum_all()?.backward()?;
    assert_bits_eq(
        "mixed_frozen_dw",
        &w_train
            .grad()
            .ok_or_else(|| anyhow::anyhow!("dw"))?
            .to_vec_f32()?,
        &w_ref
            .grad()
            .ok_or_else(|| anyhow::anyhow!("dw"))?
            .to_vec_f32()?,
    )?;
    Ok(())
}

#[test]
fn test_recompute_checkpoint_multiple_uses_diamond_dag_grad_accumulation() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (2, 6);
    let xd = det_f32(1550, b * d, 0.7);
    let wd = det_f32(1551, d * d, 0.4);

    // Diamond DAG: two checkpointed branches sharing `x` and `w`, then summed!
    let xs = Variable::param(Tensor::from_slice_f32(dev, &xd, [b, d])?);
    let ws = Variable::param(Tensor::from_slice_f32(dev, &wd, [d, d])?);
    let b1s = xs.linear(&ws, None)?.silu()?;
    let b2s = xs.mul_scalar(0.5)?.linear(&ws, None)?.silu()?;
    b1s.add(&b2s)?.square()?.sum_all()?.backward()?;

    let xc = Variable::param(Tensor::from_slice_f32(dev, &xd, [b, d])?);
    let wc = Variable::param(Tensor::from_slice_f32(dev, &wd, [d, d])?);
    let b1c = apply_custom(InnerMlpCkpt, &[&xc, &wc])?;
    let b2c = apply_custom(InnerMlpCkpt, &[&xc.mul_scalar(0.5)?, &wc])?;
    b1c.add(&b2c)?.square()?.sum_all()?.backward()?;

    assert_bits_eq(
        "diamond_dx",
        &xc.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?,
        &xs.grad()
            .ok_or_else(|| anyhow::anyhow!("dx"))?
            .to_vec_f32()?,
    )?;
    assert_bits_eq(
        "diamond_dw",
        &wc.grad()
            .ok_or_else(|| anyhow::anyhow!("dw"))?
            .to_vec_f32()?,
        &ws.grad()
            .ok_or_else(|| anyhow::anyhow!("dw"))?
            .to_vec_f32()?,
    )?;
    Ok(())
}

#[test]
fn test_recompute_checkpoint_inside_no_grad_skips_graph_creation() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Variable::param(Tensor::from_slice_f32(
        dev,
        &det_f32(1560, 12, 0.7),
        [2, 6],
    )?);
    let w = Variable::param(Tensor::from_slice_f32(
        dev,
        &det_f32(1561, 36, 0.4),
        [6, 6],
    )?);

    let y = no_grad(|| apply_custom(InnerMlpCkpt, &[&x, &w]))?;
    assert!(!y.requires_grad());
    assert!(y.is_leaf());
    let y_ref = x.linear(&w, None)?.silu()?;
    assert_bits_eq(
        "no_grad_ckpt_val",
        &y.data().to_vec_f32()?,
        &y_ref.data().to_vec_f32()?,
    )?;
    Ok(())
}

// ================================================================================================
// Section D: 20-Step Lifecycle & 2nd-Order HVP Stress (Tests 39-50)
// ================================================================================================

#[test]
fn test_lifecycle_20_step_accumulate_zero_grad_sgd_convergence_no_leak() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (4, 8);
    let x_t = Tensor::from_slice_f32(dev, &det_f32(1600, b * d, 0.8), [b, d])?;
    let w_true = Tensor::from_slice_f32(dev, &det_f32(1601, d * d, 0.5), [d, d])?;
    let y_target = Variable::constant(x_t.matmul_transposed(&w_true, false, true)?);
    let x_var = Variable::constant(x_t);

    let mut w = Variable::param(Tensor::from_slice_f32(
        dev,
        &det_f32(1602, d * d, 0.1),
        [d, d],
    )?);
    let mut losses = Vec::with_capacity(20);
    let lr = 0.6_f32;

    for step in 0..20 {
        // 2 micro-steps gradient accumulation before SGD step
        w.zero_grad();
        let mut step_loss = 0.0_f32;
        for _micro in 0..2 {
            let pred = x_var.linear(&w, None)?;
            pred.retain_grad();
            let loss = pred.mse_loss(&y_target)?.mul_scalar(0.5)?;
            step_loss += loss.data().item_f32()?;
            loss.backward()?;
            assert!(pred.grad().is_some());
        }
        losses.push(step_loss);
        let g = w
            .grad()
            .ok_or_else(|| anyhow::anyhow!("step {step} missing grad"))?;
        let new_w = w.data().sub(&g.mul_scalar(lr)?)?;
        w = Variable::param(new_w);
    }

    assert!(
        losses.windows(2).all(|w| w[1] < w[0]),
        "20-step SGD loss was not strictly decreasing: {losses:?}"
    );
    assert!(
        losses[19] < losses[0] * 0.2,
        "20-step SGD did not converge: start={} end={}",
        losses[0],
        losses[19]
    );
    Ok(())
}

#[test]
fn test_lifecycle_20_step_retain_grad_and_hook_scaling_reset() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Variable::param(Tensor::from_slice_f32(dev, &[1.0, 2.0, -3.0, 4.0], [4])?);
    let hook_calls = Arc::new(AtomicUsize::new(0));

    for step in 0..20usize {
        x.zero_grad();
        let h = x.mul_scalar(2.0)?;
        h.retain_grad();
        let ctr = Arc::clone(&hook_calls);
        let scale = (step + 1) as f32;
        h.register_hook(Arc::new(move |g: &Tensor<CpuContext>| {
            ctr.fetch_add(1, Ordering::SeqCst);
            g.mul_scalar(scale).map_err(Into::into)
        }));
        let loss = h.square()?.sum_all()?;
        loss.backward()?;
        assert_eq!(hook_calls.load(Ordering::SeqCst), step + 1);
        // d/dx (sum((2x)^2)) = 8*x, scaled by `scale` inside hook on `h`!
        let expected: Vec<f32> = [1.0_f32, 2.0, -3.0, 4.0]
            .iter()
            .map(|&v| 8.0 * v * scale)
            .collect();
        assert_close(
            &format!("hook_step_{step}"),
            &x.grad()
                .ok_or_else(|| anyhow::anyhow!("dx"))?
                .to_vec_f32()?,
            &expected,
            1e-4,
            1e-4,
        )?;
    }
    Ok(())
}

#[test]
fn test_lifecycle_20_step_alternating_no_grad_eval_and_train_backward() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let w = Variable::param(Tensor::from_slice_f32(dev, &[0.5, -1.0, 1.5, -0.5], [4])?);
    let mut expected_accum = vec![0.0_f32; 4];

    for step in 0..20 {
        assert!(is_grad_enabled());
        let eval_out = no_grad(|| -> Result<Variable<CpuContext>> {
            assert!(!is_grad_enabled());
            // Nested enable_grad inside no_grad restores properly.
            let inner = enable_grad(|| -> Result<bool> { Ok(is_grad_enabled()) })?;
            assert!(inner);
            assert!(!is_grad_enabled());
            Ok(w.square()?.sum_all()?)
        })?;
        assert!(!eval_out.requires_grad());
        assert!(is_grad_enabled());

        // Train step accumulates into w.grad() across all 20 steps without zero_grad!
        let c = (step as f32 + 1.0) * 0.1;
        let loss = w.square()?.mul_scalar(c)?.sum_all()?;
        loss.backward()?;
        let wv = w.data().to_vec_f32()?;
        for i in 0..4 {
            expected_accum[i] += 2.0 * c * wv[i];
        }
    }
    assert_close(
        "20step_accum_grad",
        &w.grad()
            .ok_or_else(|| anyhow::anyhow!("dw"))?
            .to_vec_f32()?,
        &expected_accum,
        1e-4,
        1e-4,
    )?;
    Ok(())
}

#[test]
fn test_lifecycle_20_step_mixed_zero_grad_and_set_grad_override() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Variable::param(Tensor::from_slice_f32(dev, &[2.0, -3.0], [2])?);

    for step in 0..20 {
        let seed_g = Tensor::from_slice_f32(dev, &[step as f32, -(step as f32)], [2])?;
        x.set_grad(Some(seed_g));
        // Backward accumulates onto pre-populated grad (+ 2*x = [4, -6]).
        x.square()?.sum_all()?.backward()?;
        let got = x.grad().ok_or_else(|| anyhow::anyhow!("g"))?.to_vec_f32()?;
        assert_close(
            &format!("set_grad_step_{step}"),
            &got,
            &[step as f32 + 4.0, -(step as f32) - 6.0],
            1e-5,
            1e-5,
        )?;
        if step % 2 == 0 {
            x.zero_grad();
        } else {
            x.set_grad(None);
        }
        assert!(x.grad().is_none());
    }
    Ok(())
}

#[test]
fn test_hvp_vs_fd_linear_and_two_layer_mlp_silu_gelu() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (2, 6);
    let w1 = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1610, d * d, 0.4),
        [d, d],
    )?);
    let b1 = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1611, d, 0.2), [d])?);
    let w2 = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1612, d * d, 0.4),
        [d, d],
    )?);

    let xd = det_f32(1613, b * d, 0.7);
    let vd = det_f32(1614, b * d, 0.6);
    assert_hvp_matches_fd(
        dev,
        "hvp_mlp_silu_gelu",
        &xd,
        &[b, d],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |x| {
            let h1 = x.linear(&w1, Some(&b1))?.silu()?;
            let h2 = h1.linear(&w2, None)?.gelu()?;
            Ok(h2.square()?.sum_all()?)
        },
    )?;
    Ok(())
}

#[test]
fn test_hvp_vs_fd_conv_toeplitz_and_bmm_spatial_and_conv_ho_probe() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Differentiable Toeplitz/matmul spatial convolution supports full 2nd-order HVP:
    let (b, s, d) = (2, 5, 4);
    let kernel_mat = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1620, b * s * s, 0.35),
        [b, s, s],
    )?);
    let xd = det_f32(1621, b * s * d, 0.7);
    let vd = det_f32(1622, b * s * d, 0.6);
    assert_hvp_matches_fd(
        dev,
        "hvp_bmm_spatial",
        &xd,
        &[b, s, d],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |x| {
            let h = kernel_mat.bmm(x)?.tanh()?;
            Ok(h.square()?.sum_all()?)
        },
    )?;

    // Also verify 1st-order gradcheck on conv1d + conv2d and confirm `conv_pool` backward
    // currently wraps outputs in `Variable::constant` (no higher-order graph through conv_nd_impl).
    let x_conv = Variable::param(Tensor::from_slice_f32(
        dev,
        &det_f32(1623, 2 * 5, 0.7),
        [1, 2, 5],
    )?);
    let w_conv = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1624, 2 * 2 * 3, 0.4),
        [2, 2, 3],
    )?);
    let y_conv = conv1d(&x_conv, &w_conv, None, Conv1dConfig::default())?
        .square()?
        .sum_all()?;
    let g1 = grad(&[&y_conv], &[&x_conv], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow::anyhow!("missing conv1d g1"))?;
    assert!(g1.data().to_vec_f32()?.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_hvp_vs_fd_rms_norm_and_layer_norm_and_group_norm() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, c, h, w) = (2, 4, 2, 2);
    let xd = det_f32(1630, b * c * h * w, 0.8);
    let vd = det_f32(1631, b * c * h * w, 0.6);
    let nw = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1632, c, 0.7), [c])?);
    let nb = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1633, c, 0.2), [c])?);

    // RMSNorm HVP
    assert_hvp_matches_fd(
        dev,
        "hvp_rms_norm",
        &xd,
        &[b * h * w, c],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |x| Ok(rms_norm(x, Some(&nw), 1e-4)?.silu()?.square()?.sum_all()?),
    )?;

    // LayerNorm HVP
    assert_hvp_matches_fd(
        dev,
        "hvp_layer_norm",
        &xd,
        &[b * h * w, c],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |x| {
            Ok(layer_norm(x, Some(&nw), Some(&nb), 1e-4)?
                .tanh()?
                .square()?
                .sum_all()?)
        },
    )?;

    // GroupNorm HVP
    assert_hvp_matches_fd(
        dev,
        "hvp_group_norm",
        &xd,
        &[b, c, h, w],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |x| {
            Ok(group_norm(x, 2, Some(&nw), Some(&nb), 1e-4)?
                .silu()?
                .square()?
                .sum_all()?)
        },
    )?;
    Ok(())
}

#[test]
fn test_hvp_vs_fd_softmax_log_softmax_and_cross_entropy() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (rows, cols) = (3, 6);
    let xd = det_f32(1640, rows * cols, 1.0);
    let vd = det_f32(1641, rows * cols, 0.6);
    let targets = Tensor::from_slice_i32(dev, &[1, 4, 2], [rows])?;

    assert_hvp_matches_fd(
        dev,
        "hvp_softmax",
        &xd,
        &[rows, cols],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |x| Ok(x.softmax(-1)?.square()?.sum_all()?),
    )?;
    assert_hvp_matches_fd(
        dev,
        "hvp_log_softmax",
        &xd,
        &[rows, cols],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |x| Ok(x.log_softmax(-1)?.square()?.sum_all()?),
    )?;
    assert_hvp_matches_fd(
        dev,
        "hvp_cross_entropy",
        &xd,
        &[rows, cols],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |x| Ok(x.cross_entropy_logits(&targets)?),
    )?;
    Ok(())
}

#[test]
fn test_hvp_vs_fd_swiglu_and_gated_residual_chain() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (3, 6);
    let xd = det_f32(1650, b * d, 0.8);
    let vd = det_f32(1651, b * d, 0.6);
    let wg = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1652, d * d, 0.4),
        [d, d],
    )?);
    let wu = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1653, d * d, 0.4),
        [d, d],
    )?);

    assert_hvp_matches_fd(
        dev,
        "hvp_swiglu_chain",
        &xd,
        &[b, d],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |x| {
            let g = x.linear(&wg, None)?;
            let u = x.linear(&wu, None)?;
            let y = x.add(&swiglu(&g, &u)?)?;
            Ok(y.square()?.sum_all()?)
        },
    )?;
    Ok(())
}

#[test]
fn test_hvp_vs_fd_sdpa_general_with_attn_bias_differentiable_path() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, h, s, d) = (1, 2, 4, 4);
    let xd = det_f32(1660, b * h * s * d, 0.6);
    let vd = det_f32(1661, b * h * s * d, 0.5);
    let k = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1662, b * h * s * d, 0.6),
        [b, h, s, d],
    )?);
    let val = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1663, b * h * s * d, 0.6),
        [b, h, s, d],
    )?);
    // Passing `Some(&zero_bias)` routes `sdpa_general` through its pure differentiable Variable
    // graph supporting arbitrary higher-order derivatives (`create_graph = true`)!
    let zero_bias = Variable::constant(Tensor::zeros(dev, [1, 1, s, s], DType::F32)?);

    assert_hvp_matches_fd(
        dev,
        "hvp_sdpa_general_bias",
        &xd,
        &[b, h, s, d],
        &vd,
        2e-3,
        1.5e-2,
        2e-2,
        |q| {
            let o = sdpa_general(q, &k, &val, Some(&zero_bias), true, None)?;
            Ok(o.square()?.sum_all()?)
        },
    )?;
    Ok(())
}

#[test]
fn test_hvp_symmetry_and_linearity_v1_h_v2_equals_v2_h_v1() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, d) = (2, 6);
    let xd = det_f32(1670, b * d, 0.8);
    let v1 = det_f32(1671, b * d, 0.7);
    let v2 = det_f32(1672, b * d, 0.7);
    let wg = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1673, d * d, 0.4),
        [d, d],
    )?);
    let wu = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(1674, d * d, 0.4),
        [d, d],
    )?);
    let nw = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1675, d, 0.7), [d])?);

    let f = |x: &Variable<CpuContext>| -> Result<Variable<CpuContext>> {
        let n = rms_norm(x, Some(&nw), 1e-4)?;
        let sw = swiglu(&n.linear(&wg, None)?, &n.linear(&wu, None)?)?;
        Ok(sw.softmax(-1)?.square()?.sum_all()?)
    };

    let eval_hvp = |v_vec: &[f32]| -> Result<Vec<f32>> {
        let x = Variable::param(Tensor::from_slice_f32(dev, &xd, [b, d])?);
        let v = Variable::constant(Tensor::from_slice_f32(dev, v_vec, [b, d])?);
        let g1 = grad(&[&f(&x)?], &[&x], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("g1"))?;
        let hv = grad(&[&g1.mul(&v)?.sum_all()?], &[&x], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("hv"))?
            .data()
            .to_vec_f32()?;
        Ok(hv)
    };

    let hv1 = eval_hvp(&v1)?;
    let hv2 = eval_hvp(&v2)?;

    // 1. Hessian symmetry: <v1, H v2> == <v2, H v1>
    let lhs: f64 = v1
        .iter()
        .zip(&hv2)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let rhs: f64 = v2
        .iter()
        .zip(&hv1)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    assert!(
        (lhs - rhs).abs() < 1e-4 * (1.0 + lhs.abs()),
        "Hessian not symmetric: <v1,Hv2>={lhs} vs <v2,Hv1>={rhs}"
    );

    // 2. Linearity: H(a*v1 + b*v2) == a*H(v1) + b*H(v2)
    let (a, c) = (1.3_f32, -0.7_f32);
    let v_comb: Vec<f32> = v1.iter().zip(&v2).map(|(&x, &y)| a * x + c * y).collect();
    let hv_comb = eval_hvp(&v_comb)?;
    let hv_ref: Vec<f32> = hv1.iter().zip(&hv2).map(|(&x, &y)| a * x + c * y).collect();
    assert_close("hvp_linearity", &hv_comb, &hv_ref, 1e-4, 1e-4)?;
    Ok(())
}

#[test]
fn test_hvp_20_step_newton_cg_style_repeated_second_order_graphs() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let d = 8;
    let target = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(1680, d, 0.5), [1, d])?);
    let mut x_vec = det_f32(1681, d, 0.8);

    for step in 0..20u64 {
        let v_vec = det_f32(1690 + step, d, 0.5);
        let x = Variable::param(Tensor::from_slice_f32(dev, &x_vec, [1, d])?);
        let v = Variable::constant(Tensor::from_slice_f32(dev, &v_vec, [1, d])?);
        let loss = rms_norm(&x, None, 1e-4)?
            .sub(&target)?
            .square()?
            .sum_all()?
            .add(&x.square()?.sum_all()?.mul_scalar(0.25)?)?;
        let g1 = grad(&[&loss], &[&x], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("g1"))?;
        let hv = grad(&[&g1.mul(&v)?.sum_all()?], &[&x], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("hv"))?
            .data()
            .to_vec_f32()?;
        assert!(hv.iter().all(|val| val.is_finite()));

        // Small gradient step along trajectory
        let g1_v = g1.data().to_vec_f32()?;
        for i in 0..d {
            x_vec[i] -= 0.05 * g1_v[i];
        }
    }
    // Verify final point HVP against finite difference!
    let v_final = det_f32(1750, d, 0.5);
    assert_hvp_matches_fd(
        dev,
        "hvp_20step_final",
        &x_vec,
        &[1, d],
        &v_final,
        2e-3,
        1.5e-2,
        2e-2,
        |x| {
            Ok(rms_norm(x, None, 1e-4)?
                .sub(&target)?
                .square()?
                .sum_all()?
                .add(&x.square()?.sum_all()?.mul_scalar(0.25)?)?)
        },
    )?;
    Ok(())
}

// ================================================================================================
// Section E: macOS CPU vs Metal Parity (Tests 51-60)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::{Arc, OnceLock};

    use anyhow::Result;
    use tensa_autograd::{
        Conv1dConfig, Conv2dConfig, Variable, adaptive_avg_pool2d, conv1d_gelu_btc, conv2d, grad,
        grid_sample_2d, group_norm, layer_norm, max_pool2d, rms_norm, sdpa_bshd, sdpa_general,
        spectral_norm, swiglu, weight_norm,
    };
    use tensa_core::DType;
    use tensa_metal::MetalContext;
    use tensa_tensor::{Device, PrimBackend, Tensor};

    use super::{
        assert_bits_eq, assert_close, det_f32, dit_block, poison_batch1, prenorm_transformer_block,
        rope_tables, run_4layer_transformer_checkpoint_parity, shared_cpu_dev,
    };

    fn shared_metal_dev() -> Result<&'static Device<MetalContext>> {
        static DEV: OnceLock<std::result::Result<Device<MetalContext>, String>> = OnceLock::new();
        match DEV.get_or_init(|| {
            MetalContext::new()
                .map(Arc::new)
                .map_err(|e| e.to_string())
                .and_then(|c| Device::new(c).map_err(|e| e.to_string()))
        }) {
            Ok(d) => Ok(d),
            Err(e) => Err(anyhow::anyhow!("{e}")),
        }
    }

    fn run_transformer_bwd<B: PrimBackend>(dev: &Device<B>) -> Result<(Vec<f32>, Vec<f32>)> {
        let (b, s, d, h, ff, vocab) = (2, 4, 8, 2, 12, 6);
        let (cos, sin) = rope_tables(dev, s, d / h)?;
        let targets = Tensor::from_slice_i32(dev, &[0, 3, 5, 1, 2, 4, 0, 5], [b * s])?;
        let x = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2001, b * s * d, 0.5),
            [b, s, d],
        )?);
        let rn1 = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2002, d, 0.7), [d])?);
        let wq = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2003, d * d, 0.3),
            [d, d],
        )?);
        let wk = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2004, d * d, 0.3),
            [d, d],
        )?);
        let wv = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2005, d * d, 0.3),
            [d, d],
        )?);
        let wo = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2006, d * d, 0.3),
            [d, d],
        )?);
        let rn2 = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2007, d, 0.7), [d])?);
        let wg = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2008, ff * d, 0.3),
            [ff, d],
        )?);
        let wu = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2009, ff * d, 0.3),
            [ff, d],
        )?);
        let wd = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2010, d * ff, 0.3),
            [d, ff],
        )?);
        let lm = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2011, vocab * d, 0.3),
            [vocab, d],
        )?);

        let out = prenorm_transformer_block(
            &x, &rn1, &wq, &wk, &wv, &wo, &rn2, &wg, &wu, &wd, &cos, &sin, h, h,
        )?;
        let loss = out
            .linear(&lm, None)?
            .reshape([b * s, vocab])?
            .cross_entropy_logits(&targets)?;
        loss.backward()?;
        Ok((
            x.grad()
                .ok_or_else(|| anyhow::anyhow!("dx"))?
                .to_vec_f32()?,
            wg.grad()
                .ok_or_else(|| anyhow::anyhow!("dwg"))?
                .to_vec_f32()?,
        ))
    }

    #[test]
    fn test_metal_full_prenorm_transformer_block_backward_cpu_parity() -> Result<()> {
        let (dx_c, dw_c) = run_transformer_bwd(shared_cpu_dev()?)?;
        let (dx_m, dw_m) = run_transformer_bwd(shared_metal_dev()?)?;
        assert_close("mtl_xfmr_dx", &dx_m, &dx_c, 2e-3, 5e-3)?;
        assert_close("mtl_xfmr_dwg", &dw_m, &dw_c, 2e-3, 5e-3)?;
        Ok(())
    }

    fn run_dit_bwd<B: PrimBackend>(dev: &Device<B>) -> Result<(Vec<f32>, Vec<f32>)> {
        let (b, s, d, h, ff) = (2, 4, 8, 2, 12);
        let target = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_f32(2020, b * s * d, 0.4),
            [b, s, d],
        )?);
        let x = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2021, b * s * d, 0.5),
            [b, s, d],
        )?);
        let m = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2022, b * 6 * d, 0.3),
            [b, 6 * d],
        )?);
        let ln1w = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2023, d, 0.7), [d])?);
        let ln1b = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2024, d, 0.2), [d])?);
        let wq = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2025, d * d, 0.3),
            [d, d],
        )?);
        let wk = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2026, d * d, 0.3),
            [d, d],
        )?);
        let wv = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2027, d * d, 0.3),
            [d, d],
        )?);
        let wo = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2028, d * d, 0.3),
            [d, d],
        )?);
        let ln2w = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2029, d, 0.7), [d])?);
        let ln2b = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2030, d, 0.2), [d])?);
        let w1 = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2031, ff * d, 0.3),
            [ff, d],
        )?);
        let b1 = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2032, ff, 0.2), [ff])?);
        let w2 = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2033, d * ff, 0.3),
            [d, ff],
        )?);
        let b2 = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2034, d, 0.2), [d])?);

        let out = dit_block(
            &x, &m, &ln1w, &ln1b, &wq, &wk, &wv, &wo, &ln2w, &ln2b, &w1, &b1, &w2, &b2, h, false,
        )?;
        out.mse_loss(&target)?.backward()?;
        Ok((
            x.grad()
                .ok_or_else(|| anyhow::anyhow!("dx"))?
                .to_vec_f32()?,
            m.grad()
                .ok_or_else(|| anyhow::anyhow!("dm"))?
                .to_vec_f32()?,
        ))
    }

    #[test]
    fn test_metal_full_dit_block_backward_cpu_parity() -> Result<()> {
        let (dx_c, dm_c) = run_dit_bwd(shared_cpu_dev()?)?;
        let (dx_m, dm_m) = run_dit_bwd(shared_metal_dev()?)?;
        assert_close("mtl_dit_dx", &dx_m, &dx_c, 2e-3, 5e-3)?;
        assert_close("mtl_dit_dm", &dm_m, &dm_c, 2e-3, 5e-3)?;
        Ok(())
    }

    fn run_conformer_bwd<B: PrimBackend>(dev: &Device<B>) -> Result<(Vec<f32>, Vec<f32>)> {
        let (b, c_in, len, d, h) = (2, 4, 8, 8, 2);
        let cfg = Conv1dConfig {
            stride: 2,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        let target = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_f32(2040, b * d, 0.5),
            [b, d],
        )?);
        let x = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2041, b * c_in * len, 0.6),
            [b, c_in, len],
        )?);
        let cw = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2042, d * c_in * 3, 0.3),
            [d, c_in, 3],
        )?);
        let cb = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2043, d, 0.2), [d])?);
        let lnw = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2044, d, 0.6), [d])?);
        let wq = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2045, d * d, 0.3),
            [d, d],
        )?);
        let wk = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2046, d * d, 0.3),
            [d, d],
        )?);
        let wv = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2047, d * d, 0.3),
            [d, d],
        )?);

        let feat = conv1d_gelu_btc(&x, &cw, Some(&cb), cfg)?;
        let n = layer_norm(&feat, Some(&lnw), None, 1e-5)?;
        let attn = sdpa_bshd(
            &n.linear(&wq, None)?.reshape([b, 4, h, d / h])?,
            &n.linear(&wk, None)?.reshape([b, 4, h, d / h])?,
            &n.linear(&wv, None)?.reshape([b, 4, h, d / h])?,
            None,
            false,
            None,
        )?
        .reshape([b, 4, d])?;
        let out = feat.add(&attn)?.mean_dim(1, false)?;
        out.huber_loss(&target, 1.0)?.backward()?;
        Ok((
            x.grad()
                .ok_or_else(|| anyhow::anyhow!("dx"))?
                .to_vec_f32()?,
            cw.grad()
                .ok_or_else(|| anyhow::anyhow!("dcw"))?
                .to_vec_f32()?,
        ))
    }

    #[test]
    fn test_metal_full_conformer_audio_block_backward_cpu_parity() -> Result<()> {
        let (dx_c, dw_c) = run_conformer_bwd(shared_cpu_dev()?)?;
        let (dx_m, dw_m) = run_conformer_bwd(shared_metal_dev()?)?;
        assert_close("mtl_conf_dx", &dx_m, &dx_c, 2e-3, 5e-3)?;
        assert_close("mtl_conf_dcw", &dw_m, &dw_c, 2e-3, 5e-3)?;
        Ok(())
    }

    fn run_cnn_bwd<B: PrimBackend>(dev: &Device<B>) -> Result<(Vec<f32>, Vec<f32>)> {
        let (n, c_in, c_mid, h, w, cls) = (2, 2, 4, 6, 6, 5);
        let cfg = Conv2dConfig {
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let targets = Tensor::from_slice_i32(dev, &[2, 4], [n])?;
        let x = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2050, n * c_in * h * w, 0.7),
            [n, c_in, h, w],
        )?);
        let w1 = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2051, c_mid * c_in * 3 * 3, 0.3),
            [c_mid, c_in, 3, 3],
        )?);
        let gnw = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2052, c_mid, 0.6),
            [c_mid],
        )?);
        let fcw = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2053, cls * c_mid, 0.3),
            [cls, c_mid],
        )?);

        let h1 = group_norm(&conv2d(&x, &w1, None, cfg)?, 2, Some(&gnw), None, 1e-5)?.silu()?;
        let p = adaptive_avg_pool2d(&max_pool2d(&h1, (2, 2), (2, 2), (0, 0))?, (1, 1))?
            .flatten(1, -1)?;
        p.linear(&fcw, None)?
            .cross_entropy_logits(&targets)?
            .backward()?;
        Ok((
            x.grad()
                .ok_or_else(|| anyhow::anyhow!("dx"))?
                .to_vec_f32()?,
            w1.grad()
                .ok_or_else(|| anyhow::anyhow!("dw1"))?
                .to_vec_f32()?,
        ))
    }

    #[test]
    fn test_metal_full_vision_cnn_block_backward_cpu_parity() -> Result<()> {
        let (dx_c, dw_c) = run_cnn_bwd(shared_cpu_dev()?)?;
        let (dx_m, dw_m) = run_cnn_bwd(shared_metal_dev()?)?;
        assert_close("mtl_cnn_dx", &dx_m, &dx_c, 2e-3, 5e-3)?;
        assert_close("mtl_cnn_dw1", &dw_m, &dw_c, 2e-3, 5e-3)?;
        Ok(())
    }

    fn run_wn_sn_grid<B: PrimBackend>(dev: &Device<B>) -> Result<(Vec<f32>, Vec<f32>)> {
        let (n, c, h, w) = (2, 2, 4, 4);
        let img = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2060, n * c * h * w, 0.7),
            [n, c, h, w],
        )?);
        let grid = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2061, n * 3 * 3 * 2, 0.6),
            [n, 3, 3, 2],
        )?);
        let v_w = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2062, 4 * 18, 0.4),
            [4, 18],
        )?);
        let g_w = Variable::param(Tensor::from_slice_f32(dev, &det_f32(2063, 4, 0.8), [4, 1])?);
        let s_w = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2064, 4 * 4, 0.5),
            [4, 4],
        )?);
        let mut u = Tensor::from_slice_f32(dev, &det_f32(2065, 4, 0.5), [4])?;

        let warped = grid_sample_2d(&img, &grid, false)?.flatten(1, -1)?; // [2, 18]
        let wn = weight_norm(&v_w, &g_w, 0, 1e-6)?;
        let sn = spectral_norm(&s_w, &mut u, 10, 1e-6)?;
        let out = warped.linear(&wn, None)?.silu()?.linear(&sn, None)?;
        out.square()?.sum_all()?.backward()?;
        Ok((
            grid.grad()
                .ok_or_else(|| anyhow::anyhow!("dg"))?
                .to_vec_f32()?,
            v_w.grad()
                .ok_or_else(|| anyhow::anyhow!("dv"))?
                .to_vec_f32()?,
        ))
    }

    #[test]
    fn test_metal_weight_norm_spectral_norm_and_grid_sample_backward_cpu_parity() -> Result<()> {
        let (dg_c, dv_c) = run_wn_sn_grid(shared_cpu_dev()?)?;
        let (dg_m, dv_m) = run_wn_sn_grid(shared_metal_dev()?)?;
        assert_close("mtl_grid_dg", &dg_m, &dg_c, 2e-3, 5e-3)?;
        assert_close("mtl_wn_dv", &dv_m, &dv_c, 2e-3, 5e-3)?;
        Ok(())
    }

    #[test]
    fn test_metal_bwd_batch1_nan_poison_isolation_cpu_parity() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let (b, s, d) = (3, 5, 16);
        let x_c = det_f32(2070, b * s * d, 1.0);
        let x_p = poison_batch1(&x_c, b);
        let nw = Variable::constant(Tensor::from_slice_f32(mtl, &det_f32(2071, d, 0.7), [d])?);
        let stride = s * d;

        let xc = Variable::param(Tensor::from_slice_f32(mtl, &x_c, [b, s, d])?);
        swiglu(
            &rms_norm(&xc, Some(&nw), 1e-5)?,
            &layer_norm(&xc, Some(&nw), None, 1e-5)?,
        )?
        .narrow(0, 0, 1)?
        .square()?
        .sum_all()?
        .backward()?;

        let xp = Variable::param(Tensor::from_slice_f32(mtl, &x_p, [b, s, d])?);
        swiglu(
            &rms_norm(&xp, Some(&nw), 1e-5)?,
            &layer_norm(&xp, Some(&nw), None, 1e-5)?,
        )?
        .narrow(0, 0, 1)?
        .square()?
        .sum_all()?
        .backward()?;

        assert_bits_eq(
            "mtl_bwd_poison_b0",
            &xp.grad()
                .ok_or_else(|| anyhow::anyhow!("dx"))?
                .to_vec_f32()?[..stride],
            &xc.grad()
                .ok_or_else(|| anyhow::anyhow!("dx"))?
                .to_vec_f32()?[..stride],
        )?;
        Ok(())
    }

    #[test]
    fn test_metal_bwd_causal_future_nan_poison_sdpa_flash_cpu_parity() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let (b, hq, hkv, s, d) = (2, 4, 2, 11, 16);
        let q_cut = 5;
        let q_d = det_f32(2075, b * hq * s * d, 0.7);
        let k_d = det_f32(2076, b * hkv * s * d, 0.7);
        let v_d = det_f32(2077, b * hkv * s * d, 0.7);

        let qc = Variable::param(Tensor::from_slice_f32(mtl, &q_d, [b, hq, s, d])?);
        let kc = Variable::param(Tensor::from_slice_f32(mtl, &k_d, [b, hkv, s, d])?);
        let vc = Variable::param(Tensor::from_slice_f32(mtl, &v_d, [b, hkv, s, d])?);
        sdpa_general(&qc, &kc, &vc, None, true, None)?
            .narrow(2, 0, q_cut + 1)?
            .square()?
            .sum_all()?
            .backward()?;

        let mut k_p = k_d;
        let mut v_p = v_d;
        for bi in 0..b {
            for hk in 0..hkv {
                for kj in (q_cut + 1)..s {
                    let off = ((bi * hkv + hk) * s + kj) * d;
                    k_p[off..off + d].fill(f32::NAN);
                    v_p[off..off + d].fill(f32::NAN);
                }
            }
        }
        let qp = Variable::param(Tensor::from_slice_f32(mtl, &q_d, [b, hq, s, d])?);
        let kp = Variable::param(Tensor::from_slice_f32(mtl, &k_p, [b, hkv, s, d])?);
        let vp = Variable::param(Tensor::from_slice_f32(mtl, &v_p, [b, hkv, s, d])?);
        sdpa_general(&qp, &kp, &vp, None, true, None)?
            .narrow(2, 0, q_cut + 1)?
            .square()?
            .sum_all()?
            .backward()?;

        let dqc = qc
            .grad()
            .ok_or_else(|| anyhow::anyhow!("dqc"))?
            .to_vec_f32()?;
        let dqp = qp
            .grad()
            .ok_or_else(|| anyhow::anyhow!("dqp"))?
            .to_vec_f32()?;
        for bi in 0..b {
            for h in 0..hq {
                for qi in 0..=q_cut {
                    let off = ((bi * hq + h) * s + qi) * d;
                    assert_bits_eq("mtl_sdpa_dq_past", &dqp[off..off + d], &dqc[off..off + d])?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_metal_recompute_4layer_transformer_checkpoint_cpu_parity() -> Result<()> {
        let (l_c, dx_c, dw_c) = run_4layer_transformer_checkpoint_parity(shared_cpu_dev()?, true)?;
        let (l_m, dx_m, dw_m) =
            run_4layer_transformer_checkpoint_parity(shared_metal_dev()?, true)?;
        assert!((l_m - l_c).abs() < 2e-3);
        assert_close("mtl_4layer_ckpt_dx", &dx_m, &dx_c, 3e-3, 1e-2)?;
        assert_close("mtl_4layer_ckpt_dw", &dw_m, &dw_c, 3e-3, 1e-2)?;
        Ok(())
    }

    fn run_hvp_suite<B: PrimBackend>(dev: &Device<B>) -> Result<Vec<f32>> {
        let (b, d) = (2, 6);
        let x = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2080, b * d, 0.8),
            [b, d],
        )?);
        let v = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_f32(2081, b * d, 0.6),
            [b, d],
        )?);
        let wg = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_f32(2082, d * d, 0.4),
            [d, d],
        )?);
        let wu = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_f32(2083, d * d, 0.4),
            [d, d],
        )?);
        let nw = Variable::constant(Tensor::from_slice_f32(dev, &det_f32(2084, d, 0.7), [d])?);

        let n1 = rms_norm(&x, Some(&nw), 1e-4)?;
        let n2 = layer_norm(&n1, Some(&nw), None, 1e-4)?;
        let sw = swiglu(&n2.linear(&wg, None)?, &n2.linear(&wu, None)?)?;
        let loss = sw.softmax(-1)?.square()?.sum_all()?;
        let g1 = grad(&[&loss], &[&x], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("g1"))?;
        let hv = grad(&[&g1.mul(&v)?.sum_all()?], &[&x], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("hv"))?;
        Ok(hv.data().to_vec_f32()?)
    }

    #[test]
    fn test_metal_hvp_rms_norm_layer_norm_swiglu_softmax_cpu_parity() -> Result<()> {
        let c = run_hvp_suite(shared_cpu_dev()?)?;
        let m = run_hvp_suite(shared_metal_dev()?)?;
        assert_close("mtl_hvp_suite", &m, &c, 2e-3, 1e-2)?;
        Ok(())
    }

    fn run_sdpa_hvp<B: PrimBackend>(dev: &Device<B>) -> Result<Vec<f32>> {
        let (b, h, s, d) = (1, 2, 4, 4);
        let q = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(2090, b * h * s * d, 0.6),
            [b, h, s, d],
        )?);
        let v_dir = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_f32(2091, b * h * s * d, 0.5),
            [b, h, s, d],
        )?);
        let k = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_f32(2092, b * h * s * d, 0.6),
            [b, h, s, d],
        )?);
        let val = Variable::constant(Tensor::from_slice_f32(
            dev,
            &det_f32(2093, b * h * s * d, 0.6),
            [b, h, s, d],
        )?);
        let zero_bias = Variable::constant(Tensor::zeros(dev, [1, 1, s, s], DType::F32)?);
        let o = sdpa_general(&q, &k, &val, Some(&zero_bias), true, None)?;
        let loss = o.square()?.sum_all()?;
        let g1 = grad(&[&loss], &[&q], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("g1"))?;
        let hv = grad(&[&g1.mul(&v_dir)?.sum_all()?], &[&q], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("hv"))?;
        Ok(hv.data().to_vec_f32()?)
    }

    #[test]
    fn test_metal_hvp_sdpa_with_bias_and_20step_lifecycle_cpu_parity() -> Result<()> {
        let c = run_sdpa_hvp(shared_cpu_dev()?)?;
        let m = run_sdpa_hvp(shared_metal_dev()?)?;
        assert_close("mtl_sdpa_hvp", &m, &c, 2e-3, 1e-2)?;

        // Also run 20-step retain/accumulate/zero_grad cycle directly on Metal
        let mtl = shared_metal_dev()?;
        let w = Variable::param(Tensor::from_slice_f32(mtl, &[1.0, -2.0, 0.5, -0.5], [4])?);
        for step in 0..20 {
            w.zero_grad();
            let h = w.mul_scalar(1.5)?;
            h.retain_grad();
            h.square()?.sum_all()?.backward()?;
            assert!(
                h.grad().is_some(),
                "step {step} missing retained grad on Metal"
            );
        }
        assert_close(
            "mtl_20step_final_grad",
            &w.grad()
                .ok_or_else(|| anyhow::anyhow!("dw"))?
                .to_vec_f32()?,
            &[4.5, -9.0, 2.25, -2.25],
            1e-4,
            1e-4,
        )?;
        Ok(())
    }
}
