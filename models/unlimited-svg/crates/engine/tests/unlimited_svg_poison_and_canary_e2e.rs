//! Brutal hardware-poison, canary OOB sentinel, non-zero offset, adversarial `topp_sample_bf16`
//! stress matrix, and Split-KV vs Causal FlashAttn parity E2E suite (`clade:VP-50`, Domain D41).

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

mod common;

use common::{
    TestResult,
    canary::{
        CanaryBuf, NanInput, PRE_GUARD, PoisonAttnCase, assert_canaries, poison_head,
        run_argmax_canary, run_canary_moe, run_topp_canary,
    },
    cpu_ref::{
        assert_bf16_bits_eq, assert_bf16_close, assert_moe_topk_valid, cosine_sim_bf16,
        im2col_conv_ref, matmul_nt_f64, oihw_to_okki, sam_patch_embed_ref,
    },
    det_bf16, det_f32,
    metal::{AttnCfg, MoeCfg, ctx, run_batch},
};
use half::bf16;
use tensa_unlimited_svg::{
    core::Precision,
    metal_runtime::{DeviceBuffer, DeviceView, StorageMode, WeightMatrix, ops},
};

// ============================================================================
// Group A: Adversarial `topp_sample_bf16` Stress Matrix (Tests 1-10)
// ============================================================================

#[test]
fn topp_flat_vocab_1024_4096_16384_two_large_id_peaks_never_evicted() -> TestResult {
    let c = ctx();
    for &(vocab, p1, p2) in &[
        (1024usize, 777usize, 999usize),
        (4096, 777, 3999),
        (16384, 777, 12345),
    ] {
        let mut logits = vec![bf16::from_f32(0.0); vocab];
        logits[p1] = bf16::from_f32(10.0);
        logits[p2] = bf16::from_f32(10.0);
        assert_eq!(run_topp_canary(c, &logits, 1.0, 0.9, 0.1)?, p1 as u32);
        assert_eq!(run_topp_canary(c, &logits, 1.0, 0.9, 0.9)?, p2 as u32);
    }
    Ok(())
}

#[test]
fn topp_350_near_ties_with_two_peaks_binary_search_isolation() -> TestResult {
    let c = ctx();
    let mut logits = vec![bf16::from_f32(-10.0); 4096];
    logits[..350].fill(bf16::from_f32(4.5));
    logits[777] = bf16::from_f32(10.5);
    logits[3511] = bf16::from_f32(10.5);
    assert_eq!(run_topp_canary(c, &logits, 1.0, 0.6, 0.2)?, 777);
    assert_eq!(run_topp_canary(c, &logits, 1.0, 0.6, 0.8)?, 3511);
    Ok(())
}

#[test]
fn topp_extreme_temperatures_1e4_to_10_and_top_p_sweep() -> TestResult {
    let c = ctx();
    let vocab = 4096usize;
    let mut logits = vec![bf16::from_f32(-4.0); vocab];
    logits[777] = bf16::from_f32(8.0);
    logits[2345] = bf16::from_f32(6.0);
    for &temp in &[1e-4_f32, 0.01, 0.5, 1.0, 2.0, 10.0] {
        for &top_p in &[0.0_f32, 0.01, 0.5, 0.9, 0.99, 1.0] {
            let tok = run_topp_canary(c, &logits, temp, top_p, 0.0)?;
            assert!((tok as usize) < vocab);
            if top_p == 0.0 || (temp <= 0.01 && top_p < 1.0) {
                assert_eq!(tok, 777, "T={temp}, top_p={top_p}");
            }
        }
    }
    Ok(())
}

#[test]
fn topp_rand_u_boundaries_0_05_09999_bimodal_distribution() -> TestResult {
    let c = ctx();
    let mut logits = vec![bf16::from_f32(-20.0); 4096];
    for id in [500, 1500, 3500] {
        logits[id] = bf16::from_f32(7.0);
    }
    for (tp, ru, want) in [
        (0.9999_f32, 0.0_f32, 500u32),
        (0.9999, 0.5, 1500),
        (0.9999, 0.9999, 3500),
        (0.5, 0.0, 500),
        (0.5, 0.9999, 1500),
    ] {
        assert_eq!(run_topp_canary(c, &logits, 1.0, tp, ru)?, want);
    }
    Ok(())
}

#[test]
fn topp_negative_uniform_logits_minus_50_across_vocabs_finite_valid_id() -> TestResult {
    let c = ctx();
    for vocab in [1024usize, 4096, 16384] {
        let logits = vec![bf16::from_f32(-50.0); vocab];
        for &top_p in &[0.0_f32, 0.5, 1.0] {
            for &ru in &[0.0_f32, 0.5, 0.9999] {
                assert!((run_topp_canary(c, &logits, 1.0, top_p, ru)? as usize) < vocab);
            }
        }
    }
    Ok(())
}

#[test]
fn topp_single_peak_at_vocab_minus_1_against_flat_background() -> TestResult {
    let c = ctx();
    for vocab in [1024usize, 4096, 16384] {
        let mut logits = vec![bf16::from_f32(1.0); vocab];
        logits[vocab - 1] = bf16::from_f32(12.0);
        for &ru in &[0.0_f32, 0.5, 0.9999] {
            assert_eq!(
                run_topp_canary(c, &logits, 0.8, 0.9, ru)?,
                (vocab - 1) as u32
            );
        }
    }
    Ok(())
}

#[test]
fn topp_exact_tie_breaking_determinism_smallest_id_first() -> TestResult {
    let c = ctx();
    let mut logits = vec![bf16::from_f32(-25.0); 4096];
    let tied: Vec<u32> = (0..64usize)
        .map(|k| {
            let id = 419 + k * 53;
            logits[id] = bf16::from_f32(5.5);
            id as u32
        })
        .collect();
    for _ in 0..5 {
        assert_eq!(run_topp_canary(c, &logits, 1.0, 0.0, 0.0)?, tied[0]);
        assert_eq!(run_topp_canary(c, &logits, 1.0, 0.9999, 0.0)?, tied[0]);
        assert_eq!(
            run_topp_canary(c, &logits, 1.0, 0.9999, 0.9999)?,
            *tied.last().expect("last")
        );
        assert_eq!(run_argmax_canary(c, &logits)?, tied[0]);
    }
    Ok(())
}

#[test]
fn topp_and_argmax_canary_oob_and_nonzero_offset_isolation() -> TestResult {
    let c = ctx();
    let vocab = 12345usize;
    let mut logits = det_bf16(701, vocab, 1.0);
    logits[12340] = bf16::from_f32(15.0);
    for pre in [8usize, 64, 264, 520] {
        let li = NanInput::from_bf16(c, &logits, pre);
        let bv = CanaryBuf::f32_out(c, 256, pre)?;
        let bi = CanaryBuf::u32_out(c, 256, pre + 8)?;
        let oam = CanaryBuf::u32_out(c, 1, pre)?;
        let otp = CanaryBuf::u32_out(c, 1, pre + 16)?;
        run_batch(c, |b| {
            ops::argmax_bf16(c, b, li.view(), bv.view(), bi.view(), oam.view(), vocab)?;
            ops::sample_top_p_bf16(
                c,
                b,
                li.view(),
                bv.view(),
                bi.view(),
                otp.view(),
                vocab,
                0.5,
                0.9,
                0.5,
            )?;
            Ok(())
        })?;
        assert_canaries(&[("bv", &bv), ("bi", &bi), ("am", &oam), ("tp", &otp)]);
        assert_eq!((oam.read_u32()[0], otp.read_u32()[0]), (12340, 12340));
    }
    Ok(())
}

#[test]
fn topp_vs_argmax_agreement_at_tiny_temperature_and_zero_top_p() -> TestResult {
    let c = ctx();
    for (seed, vocab) in [(801u64, 1024usize), (802, 4096), (803, 16384)] {
        let mut logits = det_bf16(seed, vocab, 3.0);
        let winner = vocab - 17;
        logits[winner] = bf16::from_f32(11.0);
        let am = run_argmax_canary(c, &logits)?;
        assert_eq!(am, winner as u32);
        assert_eq!(run_topp_canary(c, &logits, 1e-4, 0.9, 0.9999)?, am);
        assert_eq!(run_topp_canary(c, &logits, 2.0, 0.0, 0.9999)?, am);
    }
    Ok(())
}

#[test]
fn topp_high_temperature_flat_tail_with_large_id_peaks_stability() -> TestResult {
    let c = ctx();
    let mut logits = vec![bf16::from_f32(-150.0); 16384];
    logits[777] = bf16::from_f32(12.0);
    logits[12345] = bf16::from_f32(12.0);
    assert_eq!(run_topp_canary(c, &logits, 10.0, 0.9, 0.1)?, 777);
    assert_eq!(run_topp_canary(c, &logits, 10.0, 0.9, 0.9)?, 12345);
    Ok(())
}

// ============================================================================
// Group B: Split-KV vs Causal FlashAttn Parity under NaN Future Poisoning (Tests 11-16)
// ============================================================================

fn verify_split_kv_vs_causal_under_nan_poison(seq_lens: &[usize]) -> TestResult {
    let c = ctx();
    let cfg = AttnCfg::new(4, 128, 10_000.0);
    let dim = cfg.dim();
    for &kv_len in seq_lens {
        let q = det_bf16(1000 + kv_len as u64, dim, 0.4);
        let kc = det_bf16(1100 + kv_len as u64, (kv_len + 17) * dim, 0.4);
        let vc = det_bf16(1200 + kv_len as u64, (kv_len + 17) * dim, 0.4);
        let (mut kp, mut vp) = (kc.clone(), vc.clone());
        kp[kv_len * dim..].fill(bf16::NAN);
        vp[kv_len * dim..].fill(bf16::NAN);

        let case = PoisonAttnCase::new(c, cfg, &q, (&kc, &vc), (&kp, &vp));
        let (cc, cp) = case.causal(1, kv_len - 1, "causal")?;
        assert_bf16_bits_eq(&cp, &cc, &format!("causal leaked NaN at kv_len={kv_len}"));

        for &splits in &[1usize, 2, 4, 8] {
            let tag = format!("split_l{kv_len}_s{splits}");
            let (sc, sp) = case.split_kv(kv_len, splits, &tag)?;
            assert_bf16_bits_eq(&sp, &sc, &format!("{tag} leaked NaN"));
            let diff = sc
                .iter()
                .zip(&cc)
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0_f32, f32::max);
            assert!(diff < 0.02, "{tag} vs causal max_diff={diff}");
        }
    }
    Ok(())
}

#[test]
fn poison_split_kv_vs_causal_flash_attn_prime_seq_1_3_7_17_all_splits() -> TestResult {
    verify_split_kv_vs_causal_under_nan_poison(&[1, 3, 7, 17])
}

#[test]
fn poison_split_kv_vs_causal_flash_attn_prime_seq_33_65_129_all_splits() -> TestResult {
    verify_split_kv_vs_causal_under_nan_poison(&[33, 65, 129])
}

#[test]
fn poison_causal_flash_attn_prefill_future_kv_nan_nonzero_pos_offset_bit_exact() -> TestResult {
    let cfg = AttnCfg::new(4, 128, 10_000.0);
    let (dim, s, pos_off, total_kv, cut_q) = (cfg.dim(), 17usize, 5usize, 37usize, 9usize);
    let q = det_bf16(1301, s * dim, 0.4);
    let kc = det_bf16(1302, total_kv * dim, 0.4);
    let vc = det_bf16(1303, total_kv * dim, 0.4);
    let (mut kp, mut vp) = (kc.clone(), vc.clone());
    kp[(pos_off + cut_q + 1) * dim..].fill(bf16::NAN);
    vp[(pos_off + cut_q + 1) * dim..].fill(bf16::NAN);

    let (cv, pv) = PoisonAttnCase::new(ctx(), cfg, &q, (&kc, &vc), (&kp, &vp))
        .causal(s, pos_off, "prefill")?;
    assert_bf16_bits_eq(
        &pv[..(cut_q + 1) * dim],
        &cv[..(cut_q + 1) * dim],
        "prefill future KV NaN leaked",
    );
    Ok(())
}

#[test]
fn poison_causal_flash_attn_head_isolation_head1_nan_head0_bit_exact() -> TestResult {
    let cfg = AttnCfg::new(4, 128, 10_000.0);
    let (dim, s) = (cfg.dim(), 11usize);
    let q = det_bf16(1401, s * dim, 0.4);
    let kc = det_bf16(1402, s * dim, 0.4);
    let vc = det_bf16(1403, s * dim, 0.4);
    let (kp, vp) = poison_head(&kc, &vc, s, dim, 1, cfg.hd);
    let (cv, pv) =
        PoisonAttnCase::new(ctx(), cfg, &q, (&kc, &vc), (&kp, &vp)).causal(s, 0, "causal_head")?;
    for t in 0..s {
        for h in [0usize, 2, 3] {
            let o = t * dim + h * cfg.hd;
            assert_bf16_bits_eq(&pv[o..o + cfg.hd], &cv[o..o + cfg.hd], "causal head leak");
        }
    }
    Ok(())
}

#[test]
fn poison_split_kv_head_isolation_head1_nan_head0_bit_exact() -> TestResult {
    let cfg = AttnCfg::new(4, 128, 10_000.0);
    let (dim, kv_len, splits) = (cfg.dim(), 37usize, 4usize);
    let q = det_bf16(1501, dim, 0.4);
    let kc = det_bf16(1502, kv_len * dim, 0.4);
    let vc = det_bf16(1503, kv_len * dim, 0.4);
    let (kp, vp) = poison_head(&kc, &vc, kv_len, dim, 1, cfg.hd);
    let (cv, pv) = PoisonAttnCase::new(ctx(), cfg, &q, (&kc, &vc), (&kp, &vp)).split_kv(
        kv_len,
        splits,
        "split_head",
    )?;
    for h in [0usize, 2, 3] {
        let o = h * cfg.hd;
        assert_bf16_bits_eq(&pv[o..o + cfg.hd], &cv[o..o + cfg.hd], "split_kv head leak");
    }
    Ok(())
}

#[test]
fn canary_rope_and_kv_write_both_split_and_fused_qkv_nonzero_offset() -> TestResult {
    let c = ctx();
    let cfg = AttnCfg::new(4, 128, 10_000.0);
    let (dim, s, pos_off, max_seq) = (cfg.dim(), 7usize, 5usize, 19usize);
    let (qkv, qkvi) = NanInput::det_bf16(c, 1601, s * 3 * dim, 0.5, PRE_GUARD);
    let (mut qs, mut ks, mut vs) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..s {
        qs.extend_from_slice(&qkv[t * 3 * dim..t * 3 * dim + dim]);
        ks.extend_from_slice(&qkv[t * 3 * dim + dim..t * 3 * dim + 2 * dim]);
        vs.extend_from_slice(&qkv[t * 3 * dim + 2 * dim..(t + 1) * 3 * dim]);
    }
    let qof = CanaryBuf::bf16_out(c, s * dim, PRE_GUARD)?;
    let kcf = CanaryBuf::bf16_out(c, max_seq * dim, 136)?;
    let vcf = CanaryBuf::bf16_out(c, max_seq * dim, 200)?;
    let qi = CanaryBuf::bf16_init(c, &qs, PRE_GUARD)?;
    let ki = CanaryBuf::bf16_init(c, &ks, 136)?;
    let vi = NanInput::from_bf16(c, &vs, 200);
    let kcs = CanaryBuf::bf16_out(c, max_seq * dim, 136)?;
    let vcs = CanaryBuf::bf16_out(c, max_seq * dim, 200)?;

    run_batch(c, |b| {
        cfg.rope_qkv(
            c,
            b,
            [qkvi.view(), qof.view(), kcf.view(), vcf.view()],
            s,
            pos_off,
        )?;
        cfg.rope_sep(
            c,
            b,
            [qi.view(), ki.view(), vi.view(), kcs.view(), vcs.view()],
            s,
            pos_off,
        )
    })?;
    assert_canaries(&[
        ("qf", &qof),
        ("kf", &kcf),
        ("vf", &vcf),
        ("qs", &qi),
        ("ks", &kcs),
        ("vs", &vcs),
    ]);
    assert_eq!(qof.read_bf16(), qi.read_bf16());
    let (kf, ks) = (kcf.read_bf16(), kcs.read_bf16());
    assert_eq!(
        &kf[pos_off * dim..(pos_off + s) * dim],
        &ks[pos_off * dim..(pos_off + s) * dim]
    );
    Ok(())
}

// ============================================================================
// Group C: Canary OOB Sentinels + Non-Zero Offsets Across Dense/MoE/Vision (Tests 17-30)
// ============================================================================

#[test]
fn canary_dense_linear_bf16_gemv_gemm_and_nax64_prime_dims_nonzero_offset() -> TestResult {
    let c = ctx();
    for (idx, &(m, k, n)) in [(1, 73, 37), (4, 67, 41), (19, 83, 53), (67, 65, 71)]
        .iter()
        .enumerate()
    {
        let (x, xi) = NanInput::det_bf16(c, 2000 + idx as u64, m * k, 0.3, PRE_GUARD);
        let (w, wi) = NanInput::det_bf16(c, 2050 + idx as u64, n * k, 0.3, 136);
        let (b, bi) = NanInput::det_bf16(c, 2080 + idx as u64, n, 0.2, 200);
        let yo = CanaryBuf::bf16_out(c, m * n, PRE_GUARD)?;
        run_batch(c, |bt| {
            ops::linear_bf16(
                c,
                bt,
                xi.view(),
                wi.view(),
                Some(bi.view()),
                yo.view(),
                m,
                n,
                k,
            )?;
            Ok(())
        })?;
        let tag = format!("svg_bf16_{m}x{k}x{n}");
        yo.assert_canaries_intact(&tag);
        assert_bf16_close(
            &yo.read_bf16(),
            &matmul_nt_f64(&x, &w, Some(&b), m, n, k),
            0.12,
            &tag,
        );
    }
    Ok(())
}

#[test]
fn canary_quant_linear_weight_q8_and_q4_m1_m3_m5_m35_nonzero_offset() -> TestResult {
    let c = ctx();
    let (k, n) = (128usize, 37usize);
    let w_bf16 = det_bf16(2101, n * k, 0.3);
    for prec in [Precision::Q8, Precision::Q4] {
        let wm = WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&w_bf16)?, n, k, prec)?;
        for m in [1usize, 3, 5, 35] {
            let (_, xi) = NanInput::det_bf16(c, 2110 + m as u64, m * k, 0.3, PRE_GUARD);
            let yo = CanaryBuf::bf16_out(c, m * n, PRE_GUARD)?;
            run_batch(c, |b| {
                ops::linear_weight(c, b, xi.view(), &wm, yo.view(), m)?;
                Ok(())
            })?;
            yo.assert_canaries_intact(&format!("quant_{prec:?}_m{m}"));
            assert!(yo.read_bf16().iter().all(|v| v.to_f32().is_finite()));
        }
    }
    Ok(())
}

#[test]
fn canary_rms_norm_add_rms_norm_and_layer_norm_prime_dims_nonzero_offset() -> TestResult {
    let c = ctx();
    let (rows, dim) = (13usize, 73usize);
    let (x, xi) = NanInput::det_bf16(c, 2201, rows * dim, 1.2, PRE_GUARD);
    let (_, di) = NanInput::det_bf16(c, 2202, rows * dim, 0.8, 136);
    let (_, wi) = NanInput::det_bf16(c, 2203, dim, 0.9, 200);
    let (_, bi) = NanInput::det_bf16(c, 2204, dim, 0.3, 264);
    let orms = CanaryBuf::bf16_out(c, rows * dim, PRE_GUARD)?;
    let hid = CanaryBuf::bf16_init(c, &x, 136)?;
    let oarms = CanaryBuf::bf16_out(c, rows * dim, 200)?;
    let oln = CanaryBuf::bf16_out(c, rows * dim, PRE_GUARD)?;

    run_batch(c, |b| {
        ops::rms_norm_bf16(c, b, xi.view(), wi.view(), orms.view(), rows, dim, 1e-6)?;
        ops::add_rms_norm_bf16(
            c,
            b,
            hid.view(),
            di.view(),
            wi.view(),
            oarms.view(),
            rows,
            dim,
            1e-6,
        )?;
        ops::layer_norm_bf16(
            c,
            b,
            xi.view(),
            wi.view(),
            bi.view(),
            oln.view(),
            rows,
            dim,
            1e-5,
        )?;
        Ok(())
    })?;
    assert_canaries(&[
        ("rms", &orms),
        ("add_rms.h", &hid),
        ("add_rms.o", &oarms),
        ("ln", &oln),
    ]);
    assert!(oln.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_gelu_exact_quick_gelu_residual_add_swiglu_and_logits_cast_nonzero_offset() -> TestResult {
    let c = ctx();
    let (rows, inter) = (11usize, 43usize);
    let n = rows * inter;
    let a = det_bf16(2301, n, 2.0);
    let (_, bi) = NanInput::det_bf16(c, 2302, n, 1.5, 136);
    let (_, gui) = NanInput::det_bf16(c, 2303, rows * 2 * inter, 1.5, PRE_GUARD);
    let gex = CanaryBuf::bf16_init(c, &a, PRE_GUARD)?;
    let gqk = CanaryBuf::bf16_init(c, &a, 136)?;
    let rdst = CanaryBuf::bf16_init(c, &a, 200)?;
    let swo = CanaryBuf::bf16_out(c, n, PRE_GUARD)?;
    let swso = CanaryBuf::bf16_out(c, n, 136)?;
    let f32o = CanaryBuf::f32_out(c, n, 256)?;

    run_batch(c, |b| {
        ops::gelu_exact_bf16(c, b, gex.view(), n)?;
        ops::quick_gelu_bf16(c, b, gqk.view(), n)?;
        ops::residual_add_bf16(c, b, rdst.view(), bi.view(), n)?;
        ops::swiglu_bf16(c, b, gex.view(), bi.view(), swo.view(), n)?;
        ops::swiglu_split_bf16(c, b, gui.view(), swso.view(), rows, inter)?;
        ops::logits_bf16_to_f32(c, b, swso.view(), f32o.view(), n)?;
        Ok(())
    })?;
    assert_canaries(&[
        ("gex", &gex),
        ("gqk", &gqk),
        ("res", &rdst),
        ("sw", &swo),
        ("sws", &swso),
        ("f32", &f32o),
    ]);
    assert!(f32o.read_f32().iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn canary_embed_lookup_and_scatter_vis_tokens_sentinel_isolation_nonzero_offset() -> TestResult {
    let c = ctx();
    let (vocab, seq, dim, dst_off, num_vis) = (31usize, 13usize, 53usize, 4usize, 5usize);
    let (table, ti) = NanInput::det_bf16(c, 2401, vocab * dim, 0.8, 136);
    let ids: Vec<u32> = (0..seq).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
    let (vis, vi) = NanInput::det_bf16(c, 2402, num_vis * dim, 0.9, 200);
    let idi = NanInput::from_u32(c, &ids, 128);
    let hid = CanaryBuf::bf16_out(c, seq * dim, PRE_GUARD)?;

    run_batch(c, |b| {
        ops::embed_lookup(c, b, idi.view(), ti.view(), hid.view(), seq, dim)?;
        ops::scatter_vis_tokens(c, b, vi.view(), hid.view(), dst_off, num_vis, dim)?;
        Ok(())
    })?;
    hid.assert_canaries_intact("embed_and_scatter_vis");

    let got = hid.read_bf16();
    for r in 0..seq {
        let want = if r >= dst_off && r < dst_off + num_vis {
            &vis[(r - dst_off) * dim..(r - dst_off + 1) * dim]
        } else {
            let tid = ids[r] as usize;
            &table[tid * dim..(tid + 1) * dim]
        };
        assert_eq!(&got[r * dim..(r + 1) * dim], want);
    }
    Ok(())
}

#[test]
fn canary_sam_patch_embed_nonzero_offset_and_fp64_oracle() -> TestResult {
    let c = ctx();
    let (img_sz, ps, out_c, grid) = (12usize, 4usize, 19usize, 3usize);
    let img = det_f32(2501, 3 * img_sz * img_sz, 0.6);
    let ii = NanInput::from_f32(c, &img, PRE_GUARD);
    let (w, wi) = NanInput::det_bf16(c, 2502, out_c * 3 * ps * ps, 0.25, 136);
    let (bias, bi) = NanInput::det_bf16(c, 2503, out_c, 0.2, 200);
    let (pos, pi) = NanInput::det_bf16(c, 2504, grid * grid * out_c, 0.3, 264);
    let out = CanaryBuf::bf16_out(c, grid * grid * out_c, PRE_GUARD)?;

    run_batch(c, |b| {
        ops::sam_patch_embed(
            c,
            b,
            ii.view(),
            wi.view(),
            bi.view(),
            pi.view(),
            out.view(),
            img_sz,
            ps,
            out_c,
        )?;
        Ok(())
    })?;
    out.assert_canaries_intact("sam_patch_embed");
    assert_bf16_close(
        &out.read_bf16(),
        &sam_patch_embed_ref(&img, &w, &bias, &pos, img_sz, ps, out_c),
        0.06,
        "sam_patch_embed",
    );
    Ok(())
}

#[test]
fn canary_window_partition_and_unpartition_pad_nan_isolation_nonzero_offset() -> TestResult {
    let c = ctx();
    let (h, w, hp, wp, ws, ch) = (5usize, 7usize, 8usize, 8usize, 4usize, 19usize);
    let (x, xi) = NanInput::det_bf16(c, 2601, h * w * ch, 1.0, PRE_GUARD);
    let wins = CanaryBuf::bf16_out(c, hp * wp * ch, 136)?;
    let rec = CanaryBuf::bf16_out(c, h * w * ch, PRE_GUARD)?;

    run_batch(c, |b| {
        ops::window_partition_bf16(c, b, xi.view(), wins.view(), h, w, hp, wp, ws, ch)?;
        ops::window_unpartition_bf16(c, b, wins.view(), rec.view(), h, w, hp, wp, ws, ch)?;
        Ok(())
    })?;
    assert_canaries(&[("window_partition", &wins), ("window_unpartition", &rec)]);
    assert_eq!(rec.read_bf16(), x);
    Ok(())
}

#[test]
fn canary_sam_flash_attn_relpos_batch_isolation_and_nonzero_offset() -> TestResult {
    let c = ctx();
    let (b, h, w, nh, hd) = (2usize, 3usize, 3usize, 2usize, 64usize);
    let (seq, dim) = (h * w, nh * hd);
    let qkv_c = det_bf16(2701, b * seq * 3 * dim, 0.4);
    let mut qkv_p = qkv_c.clone();
    qkv_p[seq * 3 * dim..].fill(bf16::NAN);
    let qc = NanInput::from_bf16(c, &qkv_c, PRE_GUARD);
    let qp = NanInput::from_bf16(c, &qkv_p, PRE_GUARD);
    let (_, rhi) = NanInput::det_bf16(c, 2702, (2 * h - 1) * hd, 0.2, 136);
    let (_, rwi) = NanInput::det_bf16(c, 2703, (2 * w - 1) * hd, 0.2, 200);
    let oc = CanaryBuf::bf16_out(c, b * seq * dim, PRE_GUARD)?;
    let op = CanaryBuf::bf16_out(c, b * seq * dim, PRE_GUARD)?;

    run_batch(c, |bt| {
        ops::sam_flash_attn_relpos(
            c,
            bt,
            qc.view(),
            rhi.view(),
            rwi.view(),
            oc.view(),
            b,
            h,
            w,
            nh,
            hd,
        )?;
        ops::sam_flash_attn_relpos(
            c,
            bt,
            qp.view(),
            rhi.view(),
            rwi.view(),
            op.view(),
            b,
            h,
            w,
            nh,
            hd,
        )?;
        Ok(())
    })?;
    op.assert_canaries_intact("sam_flash_attn_relpos");
    assert_bf16_bits_eq(
        &op.read_bf16()[..seq * dim],
        &oc.read_bf16()[..seq * dim],
        "SAM batch-1 leak",
    );
    Ok(())
}

#[test]
fn canary_im2col_2d_bf16_prime_dims_nonzero_offset_fp64_oracle() -> TestResult {
    let c = ctx();
    let (ih, iw, ic, oc, k, stride, pad) =
        (5usize, 7usize, 13usize, 17usize, 3usize, 1usize, 1usize);
    let (x, xi) = NanInput::det_bf16(c, 2801, ih * iw * ic, 0.5, PRE_GUARD);
    let w = det_bf16(2802, oc * ic * k * k, 0.25);
    let wi = NanInput::from_bf16(c, &oihw_to_okki(&w, oc, ic, k), 136);
    let col = CanaryBuf::bf16_out(c, ih * iw * k * k * ic, 136)?;
    let co = CanaryBuf::bf16_out(c, ih * iw * oc, PRE_GUARD)?;

    run_batch(c, |b| {
        ops::im2col_2d_bf16(
            c,
            b,
            xi.view(),
            col.view(),
            ih,
            iw,
            ic,
            ih,
            iw,
            k,
            stride,
            pad,
        )?;
        ops::linear_bf16(
            c,
            b,
            col.view(),
            wi.view(),
            None,
            co.view(),
            ih * iw,
            oc,
            k * k * ic,
        )?;
        Ok(())
    })?;
    assert_canaries(&[("im2col_2d", &col), ("im2col_gemm", &co)]);

    let col_f32: Vec<f32> = col.read_bf16().into_iter().map(bf16::to_f32).collect();
    let exp = im2col_conv_ref(&col_f32, &w, Some(&x), [ih, iw, ic, oc, k, stride, pad]);
    assert_bf16_close(&co.read_bf16(), &exp, 0.06, "im2col_gemm_vs_fp64");
    Ok(())
}

#[test]
fn canary_clip_embeddings_prep_clip_flash_attn_concat_and_pack_vis_nonzero_offset() -> TestResult {
    let c = ctx();
    let (np, dc, sa, nh, hd, grid, dv) =
        (5usize, 1024usize, 7usize, 2usize, 64usize, 3usize, 29usize);
    let (_, sami) = NanInput::det_bf16(c, 2901, np * dc, 0.4, PRE_GUARD);
    let (_, clsi) = NanInput::det_bf16(c, 2902, dc, 0.4, 136);
    let (_, posi) = NanInput::det_bf16(c, 2903, (np + 1) * dc, 0.2, 200);
    let (_, qkvi) = NanInput::det_bf16(c, 2904, sa * 3 * nh * hd, 0.4, 136);
    let (_, pi) = NanInput::det_bf16(c, 2905, grid * grid * dv, 0.5, 136);
    let (_, nli) = NanInput::det_bf16(c, 2906, dv, 0.5, 200);
    let (_, spi) = NanInput::det_bf16(c, 2907, dv, 0.5, 264);

    let prep = CanaryBuf::bf16_out(c, (np + 1) * dc, PRE_GUARD)?;
    let cat = CanaryBuf::bf16_out(c, np * 2048, 136)?;
    let attno = CanaryBuf::bf16_out(c, sa * nh * hd, PRE_GUARD)?;
    let packo = CanaryBuf::bf16_out(c, (grid * (grid + 1) + 1) * dv, PRE_GUARD)?;

    run_batch(c, |b| {
        ops::clip_embeddings_prep(
            c,
            b,
            sami.view(),
            clsi.view(),
            posi.view(),
            prep.view(),
            np,
            dc,
        )?;
        ops::concat_clip_sam(c, b, prep.view(), sami.view(), cat.view(), np)?;
        ops::clip_flash_attn(c, b, qkvi.view(), attno.view(), sa, nh, hd)?;
        ops::pack_vis_tokens(
            c,
            b,
            pi.view(),
            nli.view(),
            spi.view(),
            packo.view(),
            grid,
            dv,
        )?;
        Ok(())
    })?;
    assert_canaries(&[
        ("prep", &prep),
        ("cat", &cat),
        ("attn", &attno),
        ("pack", &packo),
    ]);
    assert!(attno.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_moe_router_topk6_softmax_prime_seq_nonzero_offset() -> TestResult {
    let c = ctx();
    let (s, d, e, top_k) = (13usize, 64usize, 16usize, 6usize);
    let (_, xi) = NanInput::det_bf16(c, 3001, s * d, 0.5, PRE_GUARD);
    let (_, rwi) = NanInput::det_bf16(c, 3002, e * d, 0.4, 136);
    let idxo = CanaryBuf::u32_out(c, s * top_k, 128)?;
    let wo = CanaryBuf::f32_out(c, s * top_k, 256)?;

    run_batch(c, |b| {
        ops::moe_router_topk6(
            c,
            b,
            xi.view(),
            rwi.view(),
            idxo.view(),
            wo.view(),
            s,
            d,
            e,
            top_k,
        )?;
        Ok(())
    })?;
    assert_canaries(&[("moe_router.idx", &idxo), ("moe_router.w", &wo)]);
    assert_moe_topk_valid(&idxo.read_u32(), &wo.read_f32(), s, e, top_k);
    Ok(())
}

#[test]
fn canary_moe_decode_bf16_q8_q4_gate_up_swiglu_and_down_combine_nonzero_offset() -> TestResult {
    let cfg = MoeCfg {
        s: 3,
        d: 64,
        inter: 64,
        e: 8,
        top_k: 2,
    };
    for prec in [Precision::Bf16, Precision::Q8, Precision::Q4] {
        let (hid, _) = run_canary_moe(ctx(), 3101, cfg, prec, false)?;
        assert!(hid.iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn canary_moe_grouped_prefill_vs_decode_parity_bf16_q8_q4_nonzero_offset() -> TestResult {
    let cfg = MoeCfg {
        s: 9,
        d: 64,
        inter: 64,
        e: 8,
        top_k: 2,
    };
    for prec in [Precision::Bf16, Precision::Q8, Precision::Q4] {
        let (hid_dec, hid_grp) = run_canary_moe(ctx(), 3201, cfg, prec, true)?;
        let sim = cosine_sim_bf16(&hid_dec, &hid_grp.expect("grouped output"));
        assert!(sim > 0.998, "MoE parity failed for {prec:?}: cos={sim}");
    }
    Ok(())
}

#[test]
fn arena_40_cycle_reuse_with_rewind_zero_drift_dense_and_attention() -> TestResult {
    let c = ctx();
    let mut arena = c.alloc_arena(256 * 1024, StorageMode::Shared)?;
    let (m, k, n) = (11usize, 64usize, 37usize);
    let x = c.buffer_from_slice(&det_bf16(3301, m * k, 0.5))?;
    let w_rms = c.buffer_from_slice(&det_bf16(3302, k, 1.0))?;
    let w_lin = c.buffer_from_slice(&det_bf16(3303, n * k, 0.3))?;

    let mut ref_bits: Option<Vec<u16>> = None;
    for cycle in 0..40usize {
        arena.reset();
        let _shift = arena.reserve(((cycle % 7) + 1) * 256)?;
        let cp = arena.checkpoint();
        let sn = arena.reserve(m * k * 2)?;
        let so = arena.reserve(m * n * 2)?;
        run_batch(c, |b| {
            ops::rms_norm_bf16(c, b, x.view(), w_rms.view(), arena.view(sn)?, m, k, 1e-6)?;
            ops::linear_bf16(
                c,
                b,
                arena.view(sn)?,
                w_lin.view(),
                None,
                arena.view(so)?,
                m,
                n,
                k,
            )?;
            Ok(())
        })?;
        let bits: Vec<u16> = arena
            .view(so)?
            .as_host_bytes()
            .expect("host bytes")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&ch| u16::from_le_bytes(ch))
            .collect();
        if let Some(ref exp) = ref_bits {
            assert_eq!(&bits, exp, "arena drift at cycle {cycle}");
        } else {
            ref_bits = Some(bits);
        }
        arena.rewind_to(cp);
    }
    Ok(())
}
