#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::{
    fit::{PreparedExample, Rng, forward_eval, init_weights, out_dim_for},
    optim::{
        GradAccum, fit_temperature_on_examples, forward_backward_example, loss_and_grad_single,
    },
    *,
};
use crate::readout::code_probabilities;

#[test]
fn test_should_match_zero_shot_at_step_zero() {
    let d = 16;
    let hidden = vec![0.25_f32; d];
    let raw_logits = [2.4_f32, -1.1, 0.8, 3.1];
    let softcap = 30.0_f32;
    let base_t = 1.5456_f32;
    let capped: Vec<f32> = raw_logits
        .iter()
        .map(|&z| (z / softcap).tanh() * softcap)
        .collect();

    // Choice (4 options)
    let ref_choice = code_probabilities(&raw_logits, softcap, base_t);
    for arch in [
        HeadArch::TempOnly,
        HeadArch::LinearResidual,
        HeadArch::MlpResidual {
            hidden_dim: 8,
            dropout: 0.15,
            init: HeadInit::Residual,
        },
    ] {
        let mut rng = Rng::new(7);
        let weights = init_weights(arch, d, 4, &mut rng);
        let head = TrainedHead {
            name: "route".to_owned(),
            kind: QuestionKind::Choice,
            options: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            hidden_size: d,
            base_temperature: base_t,
            temperature: 1.0,
            arch,
            prompt_sha256: None,
            weights,
        };
        let probs = head.predict_probs(&hidden, &capped).unwrap();
        for (p, r) in probs.iter().zip(&ref_choice) {
            assert!((p - r).abs() < 1e-6, "choice mismatch: {p} vs {r}");
        }
    }

    // Noul (`["false", "true"]` option order)
    let ref_noul = code_probabilities(&raw_logits[..2], softcap, base_t);
    let mut rng = Rng::new(11);
    let weights = init_weights(HeadArch::LinearResidual, d, 1, &mut rng);
    let head = TrainedHead {
        name: "urgent".to_owned(),
        kind: QuestionKind::Noul,
        options: vec!["false".into(), "true".into()],
        hidden_size: d,
        base_temperature: base_t,
        temperature: 1.0,
        arch: HeadArch::LinearResidual,
        prompt_sha256: None,
        weights,
    };
    let probs = head.predict_probs(&hidden, &capped[..2]).unwrap();
    for (p, r) in probs.iter().zip(&ref_noul) {
        assert!((p - r).abs() < 1e-6, "noul mismatch: {p} vs {r}");
    }
}

fn check_finite_diff(arch: HeadArch, kind: QuestionKind, num_options: usize, target: HeadTarget) {
    let d = 6;
    let out_dim = out_dim_for(kind, num_options);
    let mut rng = Rng::new(123);
    let mut weights = init_weights(arch, d, out_dim, &mut rng);
    // Perturb zero-initialized output weights so all gradient paths are active.
    match &mut weights {
        HeadWeights::Linear {
            alpha,
            norm_weight,
            norm_bias,
            weight,
            bias,
        } => {
            *alpha = 0.85;
            for x in norm_weight
                .iter_mut()
                .chain(norm_bias)
                .chain(weight)
                .chain(bias)
            {
                *x = rng.uniform_range(0.3);
            }
        }
        HeadWeights::Mlp {
            alpha,
            norm_weight,
            norm_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            ..
        } => {
            *alpha = 0.85;
            for x in norm_weight
                .iter_mut()
                .chain(norm_bias)
                .chain(fc1_weight)
                .chain(fc1_bias)
                .chain(fc2_weight)
                .chain(fc2_bias)
            {
                *x = rng.uniform_range(0.3);
            }
        }
        HeadWeights::TempOnly => {}
    }

    let hidden: Vec<f32> = (0..d).map(|_| rng.uniform_range(1.5)).collect();
    let base: Vec<f32> = (0..out_dim).map(|_| rng.uniform_range(1.5)).collect();
    let ex = PreparedExample {
        hidden: &hidden,
        base,
        target,
    };

    let mut grads = GradAccum::for_weights(&weights);
    let mut drop_rng = Rng::new(999);
    forward_backward_example(&weights, kind, &ex, 0.0, &mut drop_rng, &mut grads);

    let eps = 1e-3_f32;
    let eval_one = |w: &HeadWeights| -> f64 {
        let logits = forward_eval(w, ex.hidden, &ex.base);
        let mut dummy = vec![0.0_f32; logits.len()];
        loss_and_grad_single(kind, &logits, ex.target, &mut dummy)
    };

    let check_scalar = |name: &str, analytical: f32, f_plus: f64, f_minus: f64| {
        let numerical = ((f_plus - f_minus) / (2.0 * f64::from(eps))) as f32;
        let diff = (analytical - numerical).abs();
        let tol = 5e-3_f32.max(1e-2 * numerical.abs());
        assert!(
            diff <= tol,
            "{name}: analytical={analytical} vs numerical={numerical} (diff={diff})"
        );
    };

    // Check alpha
    let orig_a = match &weights {
        HeadWeights::Linear { alpha, .. } | HeadWeights::Mlp { alpha, .. } => *alpha,
        HeadWeights::TempOnly => 0.0,
    };
    let set_alpha = |w: &mut HeadWeights, v: f32| match w {
        HeadWeights::Linear { alpha, .. } | HeadWeights::Mlp { alpha, .. } => *alpha = v,
        HeadWeights::TempOnly => {}
    };
    set_alpha(&mut weights, orig_a + eps);
    let fp = eval_one(&weights);
    set_alpha(&mut weights, orig_a - eps);
    let fm = eval_one(&weights);
    set_alpha(&mut weights, orig_a);
    check_scalar("alpha", grads.d_alpha, fp, fm);

    match arch {
        HeadArch::LinearResidual => {
            for idx in 0..grads.d_w1.len() {
                let orig = match &weights {
                    HeadWeights::Linear { weight, .. } => weight[idx],
                    _ => unreachable!(),
                };
                if let HeadWeights::Linear { weight, .. } = &mut weights {
                    weight[idx] = orig + eps;
                }
                let fp = eval_one(&weights);
                if let HeadWeights::Linear { weight, .. } = &mut weights {
                    weight[idx] = orig - eps;
                }
                let fm = eval_one(&weights);
                if let HeadWeights::Linear { weight, .. } = &mut weights {
                    weight[idx] = orig;
                }
                check_scalar(&format!("weight[{idx}]"), grads.d_w1[idx], fp, fm);
            }
            for idx in 0..grads.d_norm_weight.len() {
                let orig = match &weights {
                    HeadWeights::Linear { norm_weight, .. } => norm_weight[idx],
                    _ => unreachable!(),
                };
                if let HeadWeights::Linear { norm_weight, .. } = &mut weights {
                    norm_weight[idx] = orig + eps;
                }
                let fp = eval_one(&weights);
                if let HeadWeights::Linear { norm_weight, .. } = &mut weights {
                    norm_weight[idx] = orig - eps;
                }
                let fm = eval_one(&weights);
                if let HeadWeights::Linear { norm_weight, .. } = &mut weights {
                    norm_weight[idx] = orig;
                }
                check_scalar(
                    &format!("norm.weight[{idx}]"),
                    grads.d_norm_weight[idx],
                    fp,
                    fm,
                );
            }
        }
        HeadArch::MlpResidual { .. } => {
            for idx in 0..grads.d_w2.len() {
                let orig = match &weights {
                    HeadWeights::Mlp { fc2_weight, .. } => fc2_weight[idx],
                    _ => unreachable!(),
                };
                if let HeadWeights::Mlp { fc2_weight, .. } = &mut weights {
                    fc2_weight[idx] = orig + eps;
                }
                let fp = eval_one(&weights);
                if let HeadWeights::Mlp { fc2_weight, .. } = &mut weights {
                    fc2_weight[idx] = orig - eps;
                }
                let fm = eval_one(&weights);
                if let HeadWeights::Mlp { fc2_weight, .. } = &mut weights {
                    fc2_weight[idx] = orig;
                }
                check_scalar(&format!("fc2.weight[{idx}]"), grads.d_w2[idx], fp, fm);
            }
            for idx in 0..grads.d_w1.len() {
                let orig = match &weights {
                    HeadWeights::Mlp { fc1_weight, .. } => fc1_weight[idx],
                    _ => unreachable!(),
                };
                if let HeadWeights::Mlp { fc1_weight, .. } = &mut weights {
                    fc1_weight[idx] = orig + eps;
                }
                let fp = eval_one(&weights);
                if let HeadWeights::Mlp { fc1_weight, .. } = &mut weights {
                    fc1_weight[idx] = orig - eps;
                }
                let fm = eval_one(&weights);
                if let HeadWeights::Mlp { fc1_weight, .. } = &mut weights {
                    fc1_weight[idx] = orig;
                }
                check_scalar(&format!("fc1.weight[{idx}]"), grads.d_w1[idx], fp, fm);
            }
            for idx in 0..grads.d_norm_bias.len() {
                let orig = match &weights {
                    HeadWeights::Mlp { norm_bias, .. } => norm_bias[idx],
                    _ => unreachable!(),
                };
                if let HeadWeights::Mlp { norm_bias, .. } = &mut weights {
                    norm_bias[idx] = orig + eps;
                }
                let fp = eval_one(&weights);
                if let HeadWeights::Mlp { norm_bias, .. } = &mut weights {
                    norm_bias[idx] = orig - eps;
                }
                let fm = eval_one(&weights);
                if let HeadWeights::Mlp { norm_bias, .. } = &mut weights {
                    norm_bias[idx] = orig;
                }
                check_scalar(&format!("norm.bias[{idx}]"), grads.d_norm_bias[idx], fp, fm);
            }
        }
        HeadArch::TempOnly => {}
    }
}

#[test]
fn test_should_match_finite_difference_gradients_all_losses() {
    check_finite_diff(
        HeadArch::LinearResidual,
        QuestionKind::Choice,
        3,
        HeadTarget::Class(1),
    );
    check_finite_diff(
        HeadArch::MlpResidual {
            hidden_dim: 5,
            dropout: 0.0,
            init: HeadInit::Residual,
        },
        QuestionKind::Choice,
        3,
        HeadTarget::Class(2),
    );
    check_finite_diff(
        HeadArch::MlpResidual {
            hidden_dim: 5,
            dropout: 0.0,
            init: HeadInit::Residual,
        },
        QuestionKind::Noul,
        2,
        HeadTarget::Noul(0.75),
    );
    check_finite_diff(
        HeadArch::MlpResidual {
            hidden_dim: 5,
            dropout: 0.0,
            init: HeadInit::Residual,
        },
        QuestionKind::Score,
        4,
        HeadTarget::Class(1),
    );
}

#[test]
fn test_should_improve_separable_data_and_roundtrip_bundle() {
    let mut rng = Rng::new(77);
    let d = 16;
    let mut make_split = |n: usize| -> Vec<HeadExample> {
        (0..n)
            .map(|i| {
                let cls = i % 3;
                let mut h: Vec<f32> = (0..d).map(|_| rng.uniform_range(0.2)).collect();
                h[cls * 4] += 2.5;
                h[cls * 4 + 1] -= 1.8;
                HeadExample {
                    hidden: h,
                    // Deliberately uninformative zero-shot logits so the head must learn from
                    // `h`.
                    capped_logits: vec![0.0, 0.0, 0.0],
                    target: HeadTarget::Class(cls),
                }
            })
            .collect()
    };
    let train = make_split(60);
    let select = make_split(24);
    let test = make_split(30);

    let cfg = HeadTrainConfig::default_for(
        QuestionKind::Choice,
        vec!["a".into(), "b".into(), "c".into()],
        1.0,
    );
    let (mut head, report) = fit_head("cls", &train, Some(&select), &cfg).unwrap();
    head.prompt_sha256 = Some("deadbeef".to_owned());

    let zs = evaluate_zero_shot(QuestionKind::Choice, 3, 1.0, &test).unwrap();
    let fitted = head.evaluate(&test).unwrap();
    assert!(
        fitted.accuracy > 0.95,
        "expected >95% acc, got {}",
        fitted.accuracy
    );
    assert!(
        fitted.nll < zs.nll * 0.25,
        "expected large NLL drop: {} vs {}",
        fitted.nll,
        zs.nll
    );
    assert!(report.best_select_loss.unwrap() <= report.zero_shot_select_loss.unwrap());

    let tmp = tempfile::tempdir().unwrap();
    head.save_bundle(tmp.path()).unwrap();
    let reloaded = TrainedHead::load_bundle(tmp.path(), Some("deadbeef")).unwrap();
    let reloaded_metrics = reloaded.evaluate(&test).unwrap();
    assert!((reloaded_metrics.nll - fitted.nll).abs() < 1e-6);

    // Prompt mismatch must be rejected loudly.
    let err = TrainedHead::load_bundle(tmp.path(), Some("wrong_hash"));
    assert!(err.is_err());
}

#[test]
fn test_should_not_collapse_temperature_on_zero_error_small_selection_fold() {
    // 12 perfectly separated examples: unregularized MLE drives T -> 0, whereas Bayesian MAP
    // keeps T safely bounded and well-calibrated.
    let hidden = vec![0.0_f32; 4];
    let select: Vec<PreparedExample<'_>> = (0..12)
        .map(|i| {
            let c = i % 3;
            let mut base = vec![-0.5_f32; 3];
            base[c] = 1.5;
            PreparedExample {
                hidden: &hidden,
                base,
                target: HeadTarget::Class(c),
            }
        })
        .collect();
    let t = fit_temperature_on_examples(&HeadWeights::TempOnly, QuestionKind::Choice, &select);
    assert!(t > 0.45, "temperature collapsed on small 0-error fold: {t}");
    assert!(t <= 1.0, "expected modest sharpening <= 1.0, got {t}");
}

#[test]
fn test_should_keep_temp_only_when_high_dim_head_only_fits_noise() {
    // Pure-noise hidden states + already accurate base logits: 1-SE paired guard must keep
    // TempOnly rather than overfitting a high-dimensional head on a small selection fold.
    let mut rng = Rng::new(31415);
    let d = 32;
    let mut make_split = |n: usize| -> Vec<HeadExample> {
        (0..n)
            .map(|i| {
                let cls = i % 3;
                let hidden: Vec<f32> = (0..d).map(|_| rng.uniform_range(1.0)).collect();
                let mut capped = vec![-0.8_f32; 3];
                capped[cls] = 2.2;
                HeadExample {
                    hidden,
                    capped_logits: capped,
                    target: HeadTarget::Class(cls),
                }
            })
            .collect()
    };
    let train = make_split(48);
    let select = make_split(18);
    let cfg = HeadTrainConfig::default_for(
        QuestionKind::Choice,
        vec!["a".into(), "b".into(), "c".into()],
        1.5,
    );
    let (_head, report) = fit_head("noise_test", &train, Some(&select), &cfg).unwrap();
    assert_eq!(report.best_arch, HeadArch::TempOnly);
}
