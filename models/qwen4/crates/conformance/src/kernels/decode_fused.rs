//! Decode-fused HC/MoE/argmax and parameter-validation kernel conformance checks.

use anyhow::Result;
use qwen4_rs_reference::{self as reference, AffineQuant, Rng};
use tensa_qwen4_backend::{
    BackendError, CommandList, DeviceBuffer, HcNormParams, IndexerParams, MoeParams, Placement,
    PleGateParams, QsaParams, Qwen4Backend, Qwen4Kernels,
};

use crate::support::{bf16_buffer, read_bf16, upload_quant};

/// Conformance check `should_reject_zero_compress_ratio_and_grid_overflow_in_ops`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_reject_zero_compress_ratio_and_grid_overflow_in_ops<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let dummy = ctx.alloc_buffer(64, Placement::Host)?;
    let v = dummy.view();
    let mut batch = ctx.begin_batch()?;

    let idx_zero_r = IndexerParams {
        s: 1,
        in_stride: 128,
        idx_off: 0,
        n_heads: 4,
        head_dim: 128,
        rotary_dim: 64,
        r: 0,
        prev_offset: 16,
        n_blocks: 4,
        block_topk: 2,
        eps: 1e-6,
        log_theta_inv: -1.0,
        scale: 1.0,
    };
    assert!(matches!(
        pipes.qsa_indexer_update(&mut batch, v, v, v, v, idx_zero_r),
        Err(BackendError::InvalidArgs {
            kernel: "encode_qsa_indexer_update",
            ..
        })
    ));

    let qsa_ok = QsaParams {
        s: 1,
        hq: 16,
        hk: 2,
        d: 256,
        rotary_dim: 64,
        in_stride: 128,
        k_off: 0,
        v_off: 0,
        offset: 0,
        max_ctx: 64,
        eps: 1e-6,
        log_theta_inv: -1.0,
        scale: 1.0,
    };
    let idx_overflow = IndexerParams {
        r: 4,
        block_topk: u32::MAX,
        ..idx_zero_r
    };
    assert!(matches!(
        pipes.qsa_indexed_gated(
            &mut batch,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            qsa_ok,
            idx_overflow,
        ),
        Err(BackendError::InvalidArgs {
            kernel: "encode_qsa_indexed_gated",
            ..
        })
    ));

    let moe_overflow = MoeParams {
        s: u32::MAX,
        d: 2048,
        i: 512,
        e: 256,
        top_k: 8,
        g: 64,
    };
    assert!(matches!(
        pipes.moe_gate_up_swiglu_4b(&mut batch, v, v, v, v, v, v, v, v, v, moe_overflow),
        Err(BackendError::InvalidArgs {
            kernel: "encode_moe_gate_up_swiglu_4b",
            ..
        })
    ));

    let ple_overflow = PleGateParams {
        s: 1,
        hc: u32::MAX,
        d: 2,
        conv_k: 3,
        dilation: 3,
        eps: 1e-6,
    };
    assert!(matches!(
        pipes.ple_gate_and_conv(&mut batch, v, v, v, v, v, v, v, v, v, v, v, ple_overflow,),
        Err(BackendError::InvalidArgs {
            kernel: "encode_ple_gate_and_conv",
            ..
        })
    ));

    batch.commit_and_wait()?;
    Ok(())
}

/// Conformance check `should_match_unfused_for_decode_fused_hc_moe_and_multiblock_argmax`:
/// verifies the backend-optional fused decode kernels (`hc_inject_norm_down` +
/// `hc_up_post_mix_presilu_m`, `moe_router_topk_fused`, `moe_down_shared_combine`, and
/// `argmax_bf16` tie-breaking / `vocab_map` / repeated atomic resets) against the unfused path.
///
/// # Errors
///
/// Returns an error when any fused kernel diverges from its unfused reference or fails to reset
/// internal completion counters across repeated launches.
pub fn should_match_unfused_for_decode_fused_hc_moe_and_multiblock_argmax<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let mut rng = Rng::new(0x4655_5345);

    // 1. Fused HC `inject + norm + down + pre-SiLU` paired with `hc_up_post_mix_presilu_m`.
    let (hc, d, lr, down_dim) = (4_u32, 2048_u32, 256_u32, 260_u32);
    for bits in [8_u32, 6_u32, 4_u32] {
        if !pipes.can_fuse_hc_inject_norm_down(1, hc, d, bits, 64) {
            continue;
        }
        let down_w = upload_quant(
            ctx,
            &AffineQuant::quantize(
                &rng.normal((down_dim * hc * d) as usize, 0.04),
                down_dim as usize,
                (hc * d) as usize,
                bits,
                64,
            )?,
        )?;
        let up_w = upload_quant(
            ctx,
            &AffineQuant::quantize(
                &rng.normal((hc * d * lr) as usize, 0.05),
                (hc * d) as usize,
                lr as usize,
                bits,
                64,
            )?,
        )?;
        let nw_buf = bf16_buffer(ctx, &rng.normal((hc * d) as usize, 0.5))?;

        for s in [1_u32, 3_u32] {
            for has_inject in [false, true] {
                let h_init = rng.normal((s * hc * d) as usize, 0.25);
                let px_vals = rng.normal((s * d) as usize, 0.2);
                let pinj_vals = rng.normal((s * hc) as usize, 0.5);

                let h_ref = bf16_buffer(ctx, &h_init)?;
                let h_in = bf16_buffer(ctx, &h_init)?;
                let h_out = ctx.alloc_buffer((s * hc * d) as usize * 2, Placement::Host)?;
                let px_buf = bf16_buffer(ctx, &px_vals)?;
                let pinj_buf = bf16_buffer(ctx, &pinj_vals)?;

                let normed_ref = ctx.alloc_buffer((s * hc * d) as usize * 2, Placement::Host)?;
                let normed_got = ctx.alloc_buffer((s * hc * d) as usize * 2, Placement::Host)?;
                let down_ref = ctx.alloc_buffer((s * down_dim) as usize * 2, Placement::Device)?;
                let w_silu = ctx.alloc_buffer((s * lr) as usize * 4, Placement::Device)?;
                let mix_ref = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
                let mix_got = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
                let inj_ref = ctx.alloc_buffer((s * hc) as usize * 2, Placement::Host)?;
                let inj_got = ctx.alloc_buffer((s * hc) as usize * 2, Placement::Host)?;

                let norm_p = HcNormParams {
                    s,
                    hc,
                    d,
                    eps: 1e-6,
                };
                let mut b = ctx.begin_concurrent_batch(true)?;
                // Unfused reference path
                if has_inject {
                    pipes.hc_inject_and_norm(
                        &mut b,
                        h_ref.view(),
                        px_buf.view(),
                        pinj_buf.view(),
                        nw_buf.view(),
                        normed_ref.view(),
                        norm_p,
                    )?;
                } else {
                    pipes.hc_norm(
                        &mut b,
                        h_ref.view(),
                        nw_buf.view(),
                        normed_ref.view(),
                        norm_p,
                    )?;
                }
                b.barrier()?;
                pipes.qmv_or_qmm(
                    &mut b,
                    normed_ref.view(),
                    down_w.as_view(),
                    down_ref.view(),
                    s,
                )?;
                b.barrier()?;
                pipes.hc_up_post_mix_fused_m(
                    &mut b,
                    down_ref.view(),
                    normed_ref.view(),
                    up_w.as_view(),
                    mix_ref.view(),
                    inj_ref.view(),
                    s,
                    hc,
                    d,
                    lr,
                    down_dim,
                    true,
                )?;
                b.barrier()?;
                // Fused Wave-2 path
                pipes.hc_inject_norm_down(
                    &mut b,
                    h_in.view(),
                    h_out.view(),
                    px_buf.view(),
                    pinj_buf.view(),
                    nw_buf.view(),
                    normed_got.view(),
                    down_w.as_view(),
                    w_silu.view(),
                    inj_got.view(),
                    norm_p,
                    lr,
                    has_inject,
                    true,
                )?;
                b.barrier()?;
                pipes.hc_up_post_mix_presilu_m(
                    &mut b,
                    w_silu.view(),
                    normed_got.view(),
                    up_w.as_view(),
                    mix_got.view(),
                    s,
                    hc,
                    d,
                    lr,
                    down_dim,
                )?;
                b.commit_and_wait()?;

                if has_inject {
                    let hr: Vec<f32> = read_bf16::<B>(&h_ref)?;
                    let dh = reference::bf16::max_abs_diff(&h_out.to_vec::<u16>()?, &hr);
                    assert!(
                        dh < 1e-2,
                        "hc_inject_norm_down h_out mismatch bits={bits} s={s}: dh={dh}"
                    );
                }
                let nr: Vec<f32> = read_bf16::<B>(&normed_ref)?;
                let mr: Vec<f32> = read_bf16::<B>(&mix_ref)?;
                let ir: Vec<f32> = read_bf16::<B>(&inj_ref)?;
                let dn = reference::bf16::max_abs_diff(&normed_got.to_vec::<u16>()?, &nr);
                let dm = reference::bf16::max_abs_diff(&mix_got.to_vec::<u16>()?, &mr);
                let di = reference::bf16::max_abs_diff(&inj_got.to_vec::<u16>()?, &ir);
                assert!(
                    dn < 2e-2 && dm < 3e-2 && di < 2e-2,
                    "fused HC mismatch bits={bits} s={s} has_inject={has_inject}: dn={dn} dm={dm} \
                     di={di}"
                );
            }
        }

        // Verify aliasing guards reject invalid in-place bindings (once, on 8-bit).
        if bits == 8 {
            let mut b = ctx.begin_batch()?;
            let dummy_h = ctx.alloc_buffer((hc * d) as usize * 2, Placement::Device)?;
            let dummy_inj = ctx.alloc_buffer(hc as usize * 2, Placement::Device)?;
            let dummy_inj2 = ctx.alloc_buffer(hc as usize * 2, Placement::Device)?;
            let dummy_w = ctx.alloc_buffer(lr as usize * 4, Placement::Device)?;
            let norm_p = HcNormParams {
                s: 1,
                hc,
                d,
                eps: 1e-6,
            };
            assert!(matches!(
                pipes.hc_inject_norm_down(
                    &mut b,
                    dummy_h.view(),
                    dummy_h.view(),
                    dummy_h.view(),
                    dummy_inj.view(),
                    nw_buf.view(),
                    dummy_h.view(),
                    down_w.as_view(),
                    dummy_w.view(),
                    dummy_inj2.view(),
                    norm_p,
                    lr,
                    true,
                    true,
                ),
                Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_down",
                    ..
                })
            ));
            assert!(matches!(
                pipes.hc_inject_norm_down(
                    &mut b,
                    dummy_h.view(),
                    dummy_w.view(),
                    dummy_h.view(),
                    dummy_inj.view(),
                    nw_buf.view(),
                    dummy_h.view(),
                    down_w.as_view(),
                    dummy_w.view(),
                    dummy_inj.view(),
                    norm_p,
                    lr,
                    true,
                    true,
                ),
                Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_down",
                    ..
                })
            ));
            b.commit_and_wait()?;
        }
    }

    // 2. Fused MoE router+topk vs unfused `moe_router_mv` + `moe_topk8` (including repeated
    //    launches to verify atomic completion counter reset).
    {
        let (e, top_k) = (256_u32, 8_u32);
        let gate_w = bf16_buffer(ctx, &rng.normal((e * d) as usize, 0.1))?;
        for s in [1_u32, 3_u32] {
            let params = MoeParams {
                s,
                d,
                i: 512,
                e,
                top_k,
                g: 64,
            };
            for rep in 0..3 {
                let x = bf16_buffer(ctx, &rng.normal((s * d) as usize, 0.25))?;
                let logits_ref = ctx.alloc_buffer((s * e) as usize * 4, Placement::Device)?;
                let logits_got = ctx.alloc_buffer((s * e) as usize * 4, Placement::Device)?;
                let idx_ref = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;
                let w_ref = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;
                let idx_got = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;
                let w_got = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;

                let mut b = ctx.begin_concurrent_batch(true)?;
                pipes.moe_router_mv(&mut b, x.view(), gate_w.view(), logits_ref.view(), params)?;
                b.barrier()?;
                pipes.moe_topk8(
                    &mut b,
                    logits_ref.view(),
                    idx_ref.view(),
                    w_ref.view(),
                    params,
                )?;
                pipes.moe_router_topk(
                    &mut b,
                    x.view(),
                    gate_w.view(),
                    logits_got.view(),
                    idx_got.view(),
                    w_got.view(),
                    params,
                )?;
                b.commit_and_wait()?;

                assert_eq!(
                    idx_got.to_vec::<i32>()?,
                    idx_ref.to_vec::<i32>()?,
                    "moe_router_topk idx mismatch s={s} rep={rep}"
                );
                let wr = w_ref.to_vec::<f32>()?;
                let wg = w_got.to_vec::<f32>()?;
                let max_dw = wr
                    .iter()
                    .zip(&wg)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_dw < 1e-6,
                    "moe_router_topk weight mismatch s={s} rep={rep}: max_dw={max_dw}"
                );
            }
        }
    }

    // 3. Fused `moe_down_shared_combine` vs unfused `qmv_or_qmm(shared_down)` +
    //    `moe_down_combine_4b` (`s = 1, 3`, `bits = 8, 6, 4`).
    {
        let (e, top_k, inter) = (32_u32, 8_u32, 512_u32);
        let dq = AffineQuant::random(&mut rng, (e * d) as usize, inter as usize, 4, 64, 0.12)?;
        let dn = upload_quant(ctx, &dq)?;
        for bits in [8_u32, 6_u32, 4_u32] {
            let p_check = MoeParams {
                s: 1,
                d,
                i: inter,
                e,
                top_k,
                g: 64,
            };
            if !pipes.can_fuse_moe_shared_down(p_check, inter, bits, 64) {
                continue;
            }
            let sd_q = AffineQuant::quantize(
                &rng.normal((d * inter) as usize, 0.05),
                d as usize,
                inter as usize,
                bits,
                64,
            )?;
            let sd = upload_quant(ctx, &sd_q)?;
            for s in [1_u32, 3_u32] {
                let params = MoeParams { s, ..p_check };
                let inter_b = bf16_buffer(ctx, &rng.normal((s * top_k * inter) as usize, 0.25))?;
                let sh_act = bf16_buffer(ctx, &rng.normal((s * inter) as usize, 0.25))?;
                let sh_gate = bf16_buffer(ctx, &rng.normal(s as usize, 0.5))?;
                let top_idx_vals: Vec<i32> =
                    (0..(s * top_k)).map(|k| ((k * 3 + 1) % e) as i32).collect();
                let top_w_vals = vec![1.0 / (top_k as f32); (s * top_k) as usize];
                let idx_b = ctx.buffer_from_slice(&top_idx_vals)?;
                let wt_b = ctx.buffer_from_slice(&top_w_vals)?;

                let sh_out_tmp = ctx.alloc_buffer((s * d) as usize * 2, Placement::Device)?;
                let out_ref = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
                let out_got = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;

                let mut b = ctx.begin_concurrent_batch(true)?;
                pipes.qmv_or_qmm(&mut b, sh_act.view(), sd.as_view(), sh_out_tmp.view(), s)?;
                b.barrier()?;
                pipes.moe_down_combine_4b(
                    &mut b,
                    inter_b.view(),
                    idx_b.view(),
                    wt_b.view(),
                    dn.w_q.view(),
                    dn.scales.view(),
                    dn.biases.view(),
                    sh_out_tmp.view(),
                    sh_gate.view(),
                    out_ref.view(),
                    params,
                )?;
                pipes.moe_down_shared_combine(
                    &mut b,
                    inter_b.view(),
                    idx_b.view(),
                    wt_b.view(),
                    dn.w_q.view(),
                    dn.scales.view(),
                    dn.biases.view(),
                    sh_act.view(),
                    sd.as_view(),
                    sh_gate.view(),
                    out_got.view(),
                    params,
                )?;
                b.commit_and_wait()?;

                let rv: Vec<f32> = read_bf16::<B>(&out_ref)?;
                let diff = reference::bf16::max_abs_diff(&out_got.to_vec::<u16>()?, &rv);
                assert!(
                    diff < 3e-2,
                    "moe_down_shared_combine mismatch bits={bits} s={s}: diff={diff}"
                );
            }
        }
    }

    // 4. Multi-block argmax tie-breaking (lowest index wins across blocks), `vocab_map`, and
    //    repeated launches verifying atomic completion counter reset.
    {
        let (s, v) = (3_u32, 65_536_u32);
        let vocab_map_vals: Vec<u32> = (0..v).map(|i| i * 3 + 7).collect();
        let vm_buf = ctx.buffer_from_slice(&vocab_map_vals)?;
        for rep in 0..3_u32 {
            let mut logits = vec![-1.0_f32; (s * v) as usize];
            let mut expected = Vec::with_capacity(s as usize);
            for t in 0..s {
                let first_pos = (1024 + t * 517 + rep * 137) % (v / 2);
                let second_pos = first_pos + v / 2;
                logits[(t * v + first_pos) as usize] = 42.0;
                logits[(t * v + second_pos) as usize] = 42.0;
                expected.push(first_pos);
            }
            let l_buf = bf16_buffer(ctx, &logits)?;
            let out_ids = ctx.alloc_buffer(s as usize * 4, Placement::Host)?;
            let out_mapped = ctx.alloc_buffer(s as usize * 4, Placement::Host)?;

            let mut b = ctx.begin_batch()?;
            pipes.argmax_bf16(&mut b, l_buf.view(), out_ids.view(), s, v)?;
            pipes.argmax_bf16_mapped(
                &mut b,
                l_buf.view(),
                out_mapped.view(),
                Some(vm_buf.view()),
                s,
                v,
            )?;
            b.commit_and_wait()?;

            assert_eq!(
                out_ids.to_vec::<u32>()?,
                expected,
                "argmax tie-break mismatch rep={rep}"
            );
            let expected_mapped: Vec<u32> = expected
                .iter()
                .map(|&i| vocab_map_vals[i as usize])
                .collect();
            assert_eq!(
                out_mapped.to_vec::<u32>()?,
                expected_mapped,
                "argmax vocab_map mismatch rep={rep}"
            );
        }
    }

    Ok(())
}
