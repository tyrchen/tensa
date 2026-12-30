//! Phase 1 (PR-1.2) zero-sync optimizer, GPU-Q8 AdamW, `lr_scale`, `HybridOptimizer`, and
//! `state_dict` lossless checkpoint resume verification suite (`clade:DES-545` §4.3,
//! `clade:PLAN-125` PR-1.2).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{DType, SyncAuditGuard, SyncAuditMode};
use tensa_cpu::CpuContext;
use tensa_nn::Parameter;
use tensa_optim::{
    Adafactor, AdamW, Ema, HybridOptimizer, Lion, Muon, Optimizer, ParamGroup, RmsProp, Sgd,
    clip_grad_norm, clip_grad_norm_device, compute_grad_clip_guard,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn make_param<B: PrimBackend>(
    dev: &Device<B>,
    data: &[f32],
    shape: &[usize],
) -> Result<Parameter<B>> {
    let t = Tensor::from_slice_f32(dev, data, shape.to_vec())?;
    Ok(Parameter::new(t))
}

fn assign_grad<B: PrimBackend>(p: &Parameter<B>, grad: &[f32]) -> Result<()> {
    let g = Tensor::from_slice_f32(p.data().device(), grad, p.shape().clone())?;
    p.var().set_grad(Some(g));
    Ok(())
}

fn verify_zero_sync_optimizers_and_guard<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    let ops = dev.backend().load_optim_fused_ops()?;
    let n = 320; // > 256 so Q8 spans 2 blocks (256 + 64 tail)
    let init_w: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect();
    let grad_w: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031).cos() * 0.8).collect();
    let init_b: Vec<f32> = (0..16).map(|i| (i as f32) * 0.02 - 0.1).collect();
    let grad_b: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();

    // 1. GPU-native 8-bit AdamW + device clip_grad_norm_device: strictly ZERO D2H syncs.
    let p_q8_w = make_param(dev, &init_w, &[20, 16])?;
    let p_q8_b = make_param(dev, &init_b, &[16])?;
    let mut opt_q8 = AdamW::new(vec![
        ParamGroup::new(vec![p_q8_w.clone()], 1e-2, 1e-2),
        ParamGroup::new(vec![p_q8_b.clone()], 1e-2, 0.0).with_lr_scale(2.0),
    ])
    .with_8bit_state(true);

    // Pre-verify lr_scale preserved across set_lr
    opt_q8.set_lr(5e-3);
    assert!((opt_q8.lr() - 5e-3).abs() < 1e-7);

    assign_grad(&p_q8_w, &grad_w)?;
    assign_grad(&p_q8_b, &grad_b)?;
    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let ctrl = clip_grad_norm_device(&ops, &[p_q8_w.clone(), p_q8_b.clone()], 1.0)?;
        opt_q8.step_with_guard(&ctrl)?;
        dev.flush()?;
        audit.assert_zero_syncs()?;
    }

    // 2. Non-finite gradient MUST skip update completely under step_with_guard (0 D2H syncs).
    let before_inf = p_q8_w.data().to_vec_f32()?;
    let mut bad_grad = grad_w.clone();
    bad_grad[7] = f32::NAN;
    assign_grad(&p_q8_w, &bad_grad)?;
    assign_grad(&p_q8_b, &grad_b)?;
    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let ctrl = clip_grad_norm_device(&ops, &[p_q8_w.clone(), p_q8_b.clone()], 1.0)?;
        opt_q8.step_with_guard(&ctrl)?;
        dev.flush()?;
        audit.assert_zero_syncs()?;
    }
    let after_inf = p_q8_w.data().to_vec_f32()?;
    assert_eq!(
        before_inf, after_inf,
        "step_with_guard must leave parameters untouched when gradient contains NaN/Inf"
    );

    // 3. Muon (2D Newton-Schulz) & Adafactor (factored 2D + 1D) MUST incur strictly zero D2H syncs.
    let p_m = make_param(dev, &init_w, &[20, 16])?;
    let mut muon = Muon::new(vec![ParamGroup::new(vec![p_m.clone()], 2e-2, 1e-2)]);
    assign_grad(&p_m, &grad_w)?;
    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        muon.step()?;
        dev.flush()?;
        audit.assert_zero_syncs()?;
    }

    let p_af_2d = make_param(dev, &init_w, &[20, 16])?;
    let p_af_1d = make_param(dev, &init_b, &[16])?;
    let mut adafactor = Adafactor::new(vec![ParamGroup::new(
        vec![p_af_2d.clone(), p_af_1d.clone()],
        1e-2,
        1e-2,
    )]);
    assign_grad(&p_af_2d, &grad_w)?;
    assign_grad(&p_af_1d, &grad_b)?;
    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        adafactor.step()?;
        dev.flush()?;
        audit.assert_zero_syncs()?;
    }

    // 4. Legacy clip_grad_norm returns exact pre-clip norm with at most 1 D2H sync (not O(P)).
    let p_c1 = make_param(dev, &init_w, &[20, 16])?;
    let p_c2 = make_param(dev, &init_b, &[16])?;
    assign_grad(&p_c1, &grad_w)?;
    assign_grad(&p_c2, &grad_b)?;
    let expected_norm = (grad_w
        .iter()
        .chain(&grad_b)
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>())
    .sqrt() as f32;
    let got_norm = {
        let audit = SyncAuditGuard::enter(SyncAuditMode::CountOnly);
        let norm = clip_grad_norm(&[p_c1, p_c2], 1.0)?;
        assert_eq!(
            audit.delta().d2h_calls,
            1,
            "clip_grad_norm should do exactly 1 D2H readback"
        );
        norm
    };
    assert!(
        (got_norm - expected_norm).abs() < 1e-3,
        "clip_grad_norm mismatch: got {got_norm} vs expected {expected_norm}"
    );
    Ok(())
}

fn verify_state_dict_resume_exact<B: PrimBackend>(
    dev: &Device<B>,
    name: &str,
    make_opt: impl Fn(&Parameter<B>, &Parameter<B>) -> Result<Box<dyn Optimizer<B>>>,
) -> Result<()> {
    let w0: Vec<f32> = (0..300).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect();
    let b0: Vec<f32> = (0..12).map(|i| (i as f32) * 0.03 - 0.15).collect();

    // Continuous 8-step reference run
    let pw_ref = make_param(dev, &w0, &[25, 12])?;
    let pb_ref = make_param(dev, &b0, &[12])?;
    let mut opt_ref = make_opt(&pw_ref, &pb_ref)?;

    // Split run: 3 steps -> export state_dict -> fresh optimizer -> load_state_dict -> 5 steps
    let pw_split = make_param(dev, &w0, &[25, 12])?;
    let pb_split = make_param(dev, &b0, &[12])?;
    let mut opt_split = make_opt(&pw_split, &pb_split)?;

    for step in 0..8usize {
        let gw: Vec<f32> = (0..300)
            .map(|i| (((i + step * 13) as f32) * 0.07).cos() * 0.3)
            .collect();
        let gb: Vec<f32> = (0..12)
            .map(|i| (((i + step * 5) as f32) * 0.19).sin() * 0.2)
            .collect();

        assign_grad(&pw_ref, &gw)?;
        assign_grad(&pb_ref, &gb)?;
        opt_ref.step()?;

        assign_grad(&pw_split, &gw)?;
        assign_grad(&pb_split, &gb)?;
        opt_split.step()?;

        if step == 2 {
            let sd = opt_split.state_dict()?;
            let w_snap = pw_split.data().deep_copy()?;
            let b_snap = pb_split.data().deep_copy()?;
            pw_split.set_data(w_snap);
            pb_split.set_data(b_snap);
            let mut resumed = make_opt(&pw_split, &pb_split)?;
            resumed.load_state_dict(&sd)?;
            opt_split = resumed;
        }
    }

    let ref_w = pw_ref.data().to_vec_f32()?;
    let split_w = pw_split.data().to_vec_f32()?;
    let max_diff = ref_w
        .iter()
        .zip(split_w.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 1e-5,
        "{name} state_dict resume drift too large: max_diff={max_diff}"
    );
    Ok(())
}

fn verify_all_optim_v2_contracts<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    verify_zero_sync_optimizers_and_guard(dev)?;

    verify_state_dict_resume_exact(dev, "AdamW-FP32", |w, b| {
        Ok(Box::new(AdamW::new(vec![
            ParamGroup::new(vec![w.clone()], 1e-2, 1e-2),
            ParamGroup::new(vec![b.clone()], 1e-2, 0.0).with_lr_scale(2.0),
        ])))
    })?;
    verify_state_dict_resume_exact(dev, "AdamW-Q8", |w, b| {
        Ok(Box::new(
            AdamW::new(vec![
                ParamGroup::new(vec![w.clone()], 1e-2, 1e-2),
                ParamGroup::new(vec![b.clone()], 1e-2, 0.0).with_lr_scale(2.0),
            ])
            .with_8bit_state(true),
        ))
    })?;
    verify_state_dict_resume_exact(dev, "Sgd", |w, b| {
        Ok(Box::new(Sgd::new(
            vec![ParamGroup::new(vec![w.clone(), b.clone()], 2e-2, 1e-3)],
            0.9,
            true,
        )))
    })?;
    verify_state_dict_resume_exact(dev, "Lion", |w, b| {
        Ok(Box::new(Lion::new(vec![ParamGroup::new(
            vec![w.clone(), b.clone()],
            5e-3,
            1e-2,
        )])))
    })?;
    verify_state_dict_resume_exact(dev, "RmsProp", |w, b| {
        Ok(Box::new(RmsProp::new(
            vec![ParamGroup::new(vec![w.clone(), b.clone()], 1e-2, 1e-3)],
            0.99,
            1e-8,
            0.9,
        )))
    })?;
    verify_state_dict_resume_exact(dev, "Muon", |w, b| {
        Ok(Box::new(Muon::new(vec![ParamGroup::new(
            vec![w.clone(), b.clone()],
            1e-2,
            1e-2,
        )])))
    })?;
    verify_state_dict_resume_exact(dev, "Adafactor", |w, b| {
        Ok(Box::new(Adafactor::new(vec![ParamGroup::new(
            vec![w.clone(), b.clone()],
            1e-2,
            1e-2,
        )])))
    })?;
    verify_state_dict_resume_exact(dev, "Hybrid-Muon-AdamW", |w, b| {
        Ok(Box::new(HybridOptimizer::muon_adamw(
            vec![w.clone()],
            vec![b.clone()],
            2e-2,
            5e-3,
            1e-2,
        )?))
    })?;

    // 6. Verify NO double-clipping (P0-1) + exact numerical match between: (a) reference
    //    `clip_grad_norm` + `AdamW::step`, (b) `clip_grad_norm_device` + `AdamW::step_with_guard`,
    //    and (c) fused single-pass `compute_grad_clip_guard` + `AdamW::step_with_guard`.
    {
        let ops = dev.backend().load_optim_fused_ops()?;
        let init = [1.0_f32, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, -0.75];
        let big_g = [4.0_f32, -3.0, 2.0, 5.0, -4.0, 1.0, -3.0, 2.0]; // norm ~ 9.38 >> max_norm=1.0
        let p_ref = make_param(dev, &init, &[8])?;
        let p_dev = make_param(dev, &init, &[8])?;
        let p_fused = make_param(dev, &init, &[8])?;
        let mut opt_ref = AdamW::new(vec![ParamGroup::new(vec![p_ref.clone()], 1e-2, 1e-2)]);
        let mut opt_dev = AdamW::new(vec![ParamGroup::new(vec![p_dev.clone()], 1e-2, 1e-2)]);
        let mut opt_fused = AdamW::new(vec![ParamGroup::new(vec![p_fused.clone()], 1e-2, 1e-2)]);
        for _ in 0..3 {
            assign_grad(&p_ref, &big_g)?;
            assign_grad(&p_dev, &big_g)?;
            assign_grad(&p_fused, &big_g)?;
            let _ = clip_grad_norm(std::slice::from_ref(&p_ref), 1.0)?;
            opt_ref.step()?;
            {
                let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
                let ctrl_dev = clip_grad_norm_device(&ops, std::slice::from_ref(&p_dev), 1.0)?;
                opt_dev.step_with_guard(&ctrl_dev)?;
                let ctrl_fused =
                    compute_grad_clip_guard(&ops, std::slice::from_ref(&p_fused), 1.0, 1.0)?;
                opt_fused.step_with_guard(&ctrl_fused)?;
                audit.assert_zero_syncs()?;
            }
        }
        let v_ref = p_ref.data().to_vec_f32()?;
        let v_dev = p_dev.data().to_vec_f32()?;
        let v_fused = p_fused.data().to_vec_f32()?;
        for i in 0..8 {
            assert!(
                (v_ref[i] - v_dev[i]).abs() < 1e-5,
                "clip_grad_norm_device + step_with_guard double-clip mismatch at {i}: {} vs {}",
                v_ref[i],
                v_dev[i]
            );
            assert!(
                (v_ref[i] - v_fused[i]).abs() < 1e-5,
                "compute_grad_clip_guard + step_with_guard mismatch at {i}: {} vs {}",
                v_ref[i],
                v_fused[i]
            );
        }

        // 7. Verify overflow skip does NOT advance AdamW step_count / bias correction (P1-2).
        let p_clean = make_param(dev, &init, &[8])?;
        let p_skip = make_param(dev, &init, &[8])?;
        let mut opt_clean = AdamW::new(vec![ParamGroup::new(vec![p_clean.clone()], 1e-2, 0.0)]);
        let mut opt_skip = AdamW::new(vec![ParamGroup::new(vec![p_skip.clone()], 1e-2, 0.0)]);
        // Inject an Inf step into `opt_skip` before step 1: must be skipped cleanly.
        assign_grad(&p_skip, &[1.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])?;
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let ctrl_inf = compute_grad_clip_guard(&ops, std::slice::from_ref(&p_skip), 1.0, 1.0)?;
            opt_skip.step_with_guard(&ctrl_inf)?;
            audit.assert_zero_syncs()?;
        }
        assert_eq!(opt_skip.sync_step_count()?, 0);
        // Now run 1 normal step on both: parameters must match bit-accurately.
        assign_grad(&p_clean, &big_g)?;
        assign_grad(&p_skip, &big_g)?;
        let ctrl_c = compute_grad_clip_guard(&ops, std::slice::from_ref(&p_clean), 1.0, 1.0)?;
        opt_clean.step_with_guard(&ctrl_c)?;
        let ctrl_s = compute_grad_clip_guard(&ops, std::slice::from_ref(&p_skip), 1.0, 1.0)?;
        opt_skip.step_with_guard(&ctrl_s)?;
        assert_eq!(opt_skip.sync_step_count()?, 1);
        for (a, b) in p_clean
            .data()
            .to_vec_f32()?
            .iter()
            .zip(p_skip.data().to_vec_f32()?.iter())
        {
            assert!(
                (a - b).abs() < 1e-6,
                "post-skip bias correction drift: {a} vs {b}"
            );
        }

        // 8. Verify ParamGroup::lr_scale survives 0.0 -> non-zero freeze/unfreeze (P1-1).
        let p_lr = make_param(dev, &[1.0, 2.0], &[2])?;
        let mut opt_lr = AdamW::new(vec![ParamGroup::new(vec![p_lr], 1e-3, 0.0)]);
        opt_lr.set_group_lr_scale(0, 0.0)?;
        assert_eq!(opt_lr.lr(), 0.0);
        opt_lr.set_group_lr_scale(0, 2.5)?;
        assert!(
            (opt_lr.lr() - 2.5e-3).abs() < 1e-7,
            "lr_scale 0->2.5 lost base_lr: {}",
            opt_lr.lr()
        );

        // 9. Verify on-disk `optimizer.safetensors` roundtrip for Q8 AdamW (I8/U8/I64/F32) (P1-3)
        //    and strict dtype/mode validation in `load_state_dict` (P1-4).
        let p_q8 = make_param(dev, &init, &[8])?;
        let mut opt_q8 =
            AdamW::new(vec![ParamGroup::new(vec![p_q8.clone()], 1e-2, 1e-2)]).with_8bit_state(true);
        assign_grad(&p_q8, &big_g)?;
        opt_q8.step()?;
        let sd_q8 = opt_q8.state_dict()?;
        let tmp_path = std::env::temp_dir().join(format!(
            "tensa_optim_q8_roundtrip_{}.safetensors",
            std::process::id()
        ));
        let pairs: Vec<(&str, &Tensor<B>)> = sd_q8.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_safetensors(&tmp_path, &pairs)?;
        let loaded_sd = Tensor::load_safetensors(dev, &tmp_path)?;
        #[allow(clippy::disallowed_methods)]
        let _ = std::fs::remove_file(&tmp_path);
        // Mode mismatch (loading Q8 state into FP32 AdamW) must fail.
        let mut opt_fp32_wrong = AdamW::new(vec![ParamGroup::new(vec![p_q8.clone()], 1e-2, 1e-2)]);
        assert!(opt_fp32_wrong.load_state_dict(&loaded_sd).is_err());
        // Reloading into Q8 AdamW succeeds and matches continued trajectory.
        let p_q8_b = make_param(dev, &p_q8.data().to_vec_f32()?, &[8])?;
        let mut opt_q8_b = AdamW::new(vec![ParamGroup::new(vec![p_q8_b.clone()], 1e-2, 1e-2)])
            .with_8bit_state(true);
        opt_q8_b.load_state_dict(&loaded_sd)?;
        assign_grad(&p_q8, &big_g)?;
        assign_grad(&p_q8_b, &big_g)?;
        opt_q8.step()?;
        opt_q8_b.step()?;
        for (a, b) in p_q8
            .data()
            .to_vec_f32()?
            .iter()
            .zip(p_q8_b.data().to_vec_f32()?.iter())
        {
            assert!(
                (a - b).abs() < 1e-6,
                "Q8 optimizer.safetensors roundtrip drift: {a} vs {b}"
            );
        }
    }

    // Verify EMA state_dict roundtrip
    let p_ema = make_param(dev, &[1.0, 2.0, 3.0, 4.0], &[4])?;
    let mut ema1 = Ema::new(std::slice::from_ref(&p_ema), 0.99)?;
    p_ema.set_data(Tensor::from_slice_f32(dev, &[2.0, 3.0, 4.0, 5.0], [4])?);
    ema1.update(std::slice::from_ref(&p_ema))?;
    let ema_sd = ema1.state_dict()?;
    let mut ema2 = Ema::new(std::slice::from_ref(&p_ema), 0.99)?;
    ema2.load_state_dict(&ema_sd)?;
    p_ema.set_data(Tensor::from_slice_f32(dev, &[0.5, 1.5, 2.5, 3.5], [4])?);
    ema1.update(std::slice::from_ref(&p_ema))?;
    ema2.update(std::slice::from_ref(&p_ema))?;
    let s1 = ema1.shadow_weights()[0].to_vec_f32()?;
    let s2 = ema2.shadow_weights()[0].to_vec_f32()?;
    for (a, b) in s1.iter().zip(&s2) {
        assert!((a - b).abs() < 1e-6, "EMA resume mismatch: {a} vs {b}");
    }
    Ok(())
}

/// Verifies BF16/FP16 master-weight accumulation prevents small-update underflow in both
/// FP32-moment and 8-bit AdamW, and roundtrips the FP32 master weights cleanly through
/// `state_dict`.
fn verify_bf16_master_weight_convergence<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    for quantized_8bit in [false, true] {
        // Naive BF16 update at w=1.0 with lr=1e-4, grad=1.0 rounds 0.9999 back to 1.0 every step
        // (half-ULP at 1.0 in BF16 is ~0.0039). With FP32 master weights, 100 steps must move
        // w by ~ -0.01 (well beyond 1 BF16 ULP of 0.0078125).
        let init_bf16 = Tensor::from_slice_f32(dev, &[1.0_f32; 8], [8])?.to_dtype(DType::BF16)?;
        let p = Parameter::new(init_bf16);
        let mut opt = AdamW::new(vec![ParamGroup::new(vec![p.clone()], 1e-4, 0.0)])
            .with_8bit_state(quantized_8bit);
        let const_grad = Tensor::from_slice_f32(dev, &[1.0_f32; 8], [8])?.to_dtype(DType::BF16)?;

        for _ in 0..50 {
            p.var().set_grad(Some(const_grad.clone()));
            opt.step()?;
        }

        // Checkpoint state_dict mid-run and verify master weight key exists and resumes
        // identically.
        let sd = opt.state_dict()?;
        assert!(
            sd.contains_key("g0.p0.master"),
            "BF16 AdamW (q8={quantized_8bit}) must persist FP32 master weight in state_dict"
        );
        let p_resumed = Parameter::new(p.data().deep_copy()?);
        let mut opt_resumed = AdamW::new(vec![ParamGroup::new(vec![p_resumed.clone()], 1e-4, 0.0)])
            .with_8bit_state(quantized_8bit);
        opt_resumed.load_state_dict(&sd)?;

        for _ in 0..50 {
            p.var().set_grad(Some(const_grad.clone()));
            opt.step()?;
            p_resumed.var().set_grad(Some(const_grad.clone()));
            opt_resumed.step()?;
        }

        let vals = p.data().to_dtype(DType::F32)?.to_vec_f32()?;
        let vals_resumed = p_resumed.data().to_dtype(DType::F32)?.to_vec_f32()?;
        assert_eq!(p.data().dtype(), DType::BF16);
        for (&v, &vr) in vals.iter().zip(&vals_resumed) {
            // Expected FP32 master after 100 steps of AdamW(lr=1e-4, wd=0, g=1.0) is ~0.9900;
            // rounded to BF16 -> 0.98828125 or 0.9921875 (delta ~ -0.01, definitely < 0.995).
            assert!(
                v < 0.995 && v > 0.980,
                "BF16 master-weight AdamW (q8={quantized_8bit}) failed to accumulate tiny \
                 updates: expected ~0.990, got {v}"
            );
            assert!(
                (v - vr).abs() < 1e-5,
                "BF16 master-weight resume mismatch (q8={quantized_8bit}): {v} vs {vr}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_should_verify_optim_v2_zero_sync_and_resume_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    verify_all_optim_v2_contracts(&dev)?;
    verify_bf16_master_weight_convergence(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_verify_optim_v2_zero_sync_and_resume_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    verify_all_optim_v2_contracts(&dev)?;
    verify_bf16_master_weight_convergence(&dev)
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_verify_optim_v2_zero_sync_and_resume_on_cuda() -> Result<()> {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(ctx) => ctx,
        Err(tensa_core::BackendError::NoDevice) => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    let dev = Device::new(Arc::new(cuda))?;
    verify_all_optim_v2_contracts(&dev)?;
    verify_bf16_master_weight_convergence(&dev)
}
