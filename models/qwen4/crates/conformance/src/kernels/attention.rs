//! Hyper-Connections, GDN, QSA, Flash-Decoding, PLE lookup, and sampler compaction conformance
//! checks.

use anyhow::Result;
use half::bf16;
use qwen4_rs_reference::{self as reference, AffineQuant, Rng, ops::sigmoid};
use tensa_qwen4_backend::{
    CommandList, DeviceBuffer, GdnParams, HcMixParams, HcNormParams, KernelEncoder, Placement,
    PleHashParams, QsaParams, Qwen4Backend, Qwen4Kernels, Qwen4QuantExt, SampleParams,
};

use super::rb;
use crate::support::{bf16_buffer, read_bf16, upload_quant};

/// Conformance check `should_match_reference_for_hc_gdn_qsa_and_argmax`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_reference_for_hc_gdn_qsa_and_argmax<B: Qwen4Backend>(ctx: &B) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let mut rng = Rng::new(0x4843_4744);

    // 1. Hyper-Connections (inject_and_norm + scale_silu + post_mix)
    {
        let (s, hc, d, lr) = (3_i32, 4_i32, 2048_i32, 256_i32);
        let (su, hcu, du) = (s as usize, hc as usize, d as usize);
        let h = rng.normal(su * hcu * du, 0.2);
        let px = rng.normal(su * du, 0.2);
        let pinj = rng.normal(su * hcu, 0.5);
        let nw = vec![1.0_f32; hcu * du];
        let down = rng.normal(su * (lr + hc) as usize, 0.3);
        let up = rng.normal(su * hcu * du, 0.3);

        // Reference: h_upd = h + pinj ⊗ px (bf16), normed = rms_norm(h_upd) * nw (bf16),
        // mixed = mean_j(sigmoid(up) * normed) (f32).
        let h_upd: Vec<f32> = (0..su * hcu * du)
            .map(|i| {
                let (t, j, c) = (i / (hcu * du), (i / du) % hcu, i % du);
                rb(h[i] + rb(pinj[t * hcu + j] * px[t * du + c]))
            })
            .collect();
        let normed_ref: Vec<f32> =
            reference::ops::rms_norm(&h_upd, su * hcu, du, &vec![1.0; du], 1e-6)?
                .into_iter()
                .zip(nw.iter().cycle())
                .map(|(v, &w)| rb(rb(v) * w))
                .collect();
        #[allow(clippy::cast_precision_loss)]
        let inv_hc = 1.0 / hc as f32;
        let mixed_ref: Vec<f32> = (0..su * du)
            .map(|i| {
                let (t, c) = (i / du, i % du);
                (0..hcu)
                    .map(|j| {
                        let k = (t * hcu + j) * du + c;
                        sigmoid(up[k]) * normed_ref[k]
                    })
                    .sum::<f32>()
                    * inv_hc
            })
            .collect();

        let h_buf = bf16_buffer(ctx, &h)?;
        let px_buf = bf16_buffer(ctx, &px)?;
        let pinj_buf = bf16_buffer(ctx, &pinj)?;
        let nw_buf = bf16_buffer(ctx, &nw)?;
        let normed_buf = ctx.alloc_buffer((s * hc * d) as usize * 2, Placement::Host)?;
        let down_buf = bf16_buffer(ctx, &down)?;
        let up_buf = bf16_buffer(ctx, &up)?;
        let w_buf = ctx.alloc_buffer((s * lr) as usize * 2, Placement::Host)?;
        let mixed_buf = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
        let inj_out_buf = ctx.alloc_buffer((s * hc) as usize * 2, Placement::Host)?;

        let mut b = ctx.begin_batch()?;
        pipes.hc_inject_and_norm(
            &mut b,
            h_buf.view(),
            px_buf.view(),
            pinj_buf.view(),
            nw_buf.view(),
            normed_buf.view(),
            HcNormParams {
                s: s as u32,
                hc: hc as u32,
                d: d as u32,
                eps: 1e-6,
            },
        )?;
        let mp = HcMixParams {
            s: s as u32,
            hc: hc as u32,
            d: d as u32,
            lowrank: lr as u32,
            down_dim: (lr + hc) as u32,
            emit_inject: 1,
        };
        pipes.hc_scale_silu(&mut b, down_buf.view(), w_buf.view(), mp)?;
        pipes.hc_post_mix(
            &mut b,
            up_buf.view(),
            normed_buf.view(),
            down_buf.view(),
            mixed_buf.view(),
            inj_out_buf.view(),
            mp,
        )?;
        b.commit_and_wait()?;

        let d_mixed = reference::bf16::max_abs_diff(&mixed_buf.to_vec::<u16>()?, &mixed_ref);
        assert!(d_mixed < 5e-2, "HC post_mix diff={d_mixed}");
    }

    // 2. GDN core smoke + finite state update for S=3
    {
        let (s, hk, hv, d, ck) = (3_u32, 16_u32, 32_u32, 128_u32, 4_u32);
        let conv_dim = (2 * hk + hv) * d;
        let stride = conv_dim + hv * d + 2 * hv;
        let proj = bf16_buffer(ctx, &rng.normal((s * stride) as usize, 0.1))?;
        let cs0 = ctx.alloc_buffer(3 * conv_dim as usize * 2, Placement::Host)?;
        let cs1 = ctx.alloc_buffer(3 * conv_dim as usize * 2, Placement::Host)?;
        let cw = bf16_buffer(ctx, &rng.normal((conv_dim * ck) as usize, 0.1))?;
        let alog = ctx.buffer_from_slice(&vec![0.0_f32; hv as usize])?;
        let dtb = bf16_buffer(ctx, &vec![0.0; hv as usize])?;
        let nw = bf16_buffer(ctx, &vec![1.0; d as usize])?;
        let st = ctx.alloc_buffer((hv * d * d) as usize * 4, Placement::Host)?;
        let qb = ctx.alloc_buffer((s * hk * d) as usize * 2, Placement::Host)?;
        let kb = ctx.alloc_buffer((s * hk * d) as usize * 2, Placement::Host)?;
        let vb = ctx.alloc_buffer((s * hv * d) as usize * 2, Placement::Host)?;
        let gb = ctx.alloc_buffer((s * hv) as usize * 4, Placement::Host)?;
        let bb = ctx.alloc_buffer((s * hv) as usize * 4, Placement::Host)?;
        let yb = ctx.alloc_buffer((s * hv * d) as usize * 2, Placement::Host)?;
        let outb = ctx.alloc_buffer((s * hv * d) as usize * 2, Placement::Host)?;

        let mut b = ctx.begin_batch()?;
        pipes.gdn_core(
            &mut b,
            proj.view(),
            cs0.view(),
            cs1.view(),
            cw.view(),
            alog.view(),
            dtb.view(),
            nw.view(),
            st.view(),
            st.view(),
            qb.view(),
            kb.view(),
            vb.view(),
            gb.view(),
            bb.view(),
            yb.view(),
            outb.view(),
            GdnParams {
                s,
                hk,
                hv,
                d,
                conv_k: ck,
                in_stride: stride,
                z_off: conv_dim,
                b_off: conv_dim + hv * d,
                a_off: conv_dim + hv * d + hv,
                use_sigmoid: 0,
                eps: 1e-6,
            },
        )?;
        b.commit_and_wait()?;
        let outs = outb.to_vec::<u16>()?;
        assert!(
            outs.iter()
                .all(|&u| bf16::from_bits(u).to_f32().is_finite())
        );
    }

    // 3. QSA zero-copy QK norm + RoPE + KV write + dense SDPA + fused gate
    {
        let (s, hq, hk, d, max_ctx) = (3_u32, 16_u32, 2_u32, 256_u32, 64_u32);
        let stride = hq * 2 * d + hk * d + hk * d + 640;
        let proj = bf16_buffer(ctx, &rng.normal((s * stride) as usize, 0.2))?;
        let qw = bf16_buffer(ctx, &vec![1.0; d as usize])?;
        let kw = bf16_buffer(ctx, &vec![1.0; d as usize])?;
        let qbuf = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
        let kc = ctx.alloc_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
        let vc = ctx.alloc_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
        let outb = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;

        let mut b = ctx.begin_batch()?;
        pipes.qsa_dense_gated(
            &mut b,
            proj.view(),
            qw.view(),
            kw.view(),
            qbuf.view(),
            kc.view(),
            vc.view(),
            outb.view(),
            QsaParams {
                s,
                hq,
                hk,
                d,
                in_stride: stride,
                k_off: hq * 2 * d,
                v_off: hq * 2 * d + hk * d,
                rotary_dim: 64,
                offset: 0,
                max_ctx,
                eps: 1e-6,
                log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
                scale: (d as f32).sqrt().recip(),
            },
        )?;
        b.commit_and_wait()?;
        let outs = outb.to_vec::<u16>()?;
        assert!(
            outs.iter()
                .all(|&u| bf16::from_bits(u).to_f32().is_finite())
        );
    }

    // 4. Vectorized BF16 Argmax over 248,320 vocab (exact ID parity vs reference)
    {
        let (s, v) = (3_u32, 248_320_u32);
        let logits = rng.normal((s * v) as usize, 2.0);
        let ref_ids = logits
            .chunks_exact(v as usize)
            .map(|row| Ok(u32::try_from(reference::ops::argmax(row)?)?))
            .collect::<Result<Vec<u32>>>()?;

        let l_buf = bf16_buffer(ctx, &logits)?;
        let out_ids = ctx.alloc_buffer(s as usize * 4, Placement::Host)?;
        let mut b = ctx.begin_batch()?;
        pipes.argmax_bf16(&mut b, l_buf.view(), out_ids.view(), s, v)?;
        b.commit_and_wait()?;

        assert_eq!(out_ids.to_vec::<u32>()?, ref_ids);
    }

    Ok(())
}

/// Conformance check `should_match_flash_decoding_for_gqa8_prefill_qsa`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_flash_decoding_for_gqa8_prefill_qsa<B: Qwen4Backend>(ctx: &B) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let (s, hq, hk, d, max_ctx) = (16_u32, 16_u32, 2_u32, 256_u32, 128_u32);
    let in_stride = hq * 2 * d + 2 * hk * d;
    let mut rng = Rng::new(0x4751_4138);
    let q_buf = bf16_buffer(ctx, &rng.normal((s * hq * d) as usize, 0.3))?;
    let kc_buf = bf16_buffer(ctx, &rng.normal((hk * max_ctx * d) as usize, 0.3))?;
    let vc_buf = bf16_buffer(ctx, &rng.normal((hk * max_ctx * d) as usize, 0.3))?;
    let proj_buf = bf16_buffer(ctx, &rng.normal((s * in_stride) as usize, 0.3))?;
    let out_ref = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
    let out_gqa8 = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;

    let params = QsaParams {
        s,
        hq,
        hk,
        d,
        in_stride,
        k_off: hq * 2 * d,
        v_off: hq * 2 * d + hk * d,
        rotary_dim: 64,
        offset: 48,
        max_ctx,
        eps: 1e-6,
        log_theta_inv: -2.0 * 1_000_000.0_f32.log2() / 64.0,
        scale: (d as f32).sqrt().recip(),
    };

    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&pipes.qsa_dense_sdpa_gated)?;
    batch.set_buffer(0, q_buf.view())?;
    batch.set_buffer(1, kc_buf.view())?;
    batch.set_buffer(2, vc_buf.view())?;
    batch.set_buffer(3, proj_buf.view())?;
    batch.set_buffer(4, out_ref.view())?;
    batch.set_bytes(5, &params)?;
    batch.dispatch_threadgroups((1, hq as usize, s as usize), (256, 1, 1))?;

    batch.set_kernel(&pipes.qsa_dense_sdpa_prefill_gqa8)?;
    batch.set_buffer(0, q_buf.view())?;
    batch.set_buffer(1, kc_buf.view())?;
    batch.set_buffer(2, vc_buf.view())?;
    batch.set_buffer(3, proj_buf.view())?;
    batch.set_buffer(4, out_gqa8.view())?;
    batch.set_bytes(5, &params)?;
    batch.dispatch_threadgroups((1, hk as usize, s as usize), (256, 1, 1))?;
    batch.commit_and_wait()?;

    let mut max_dense = 0.0_f32;
    for (a, b) in out_ref
        .to_vec::<u16>()?
        .iter()
        .zip(out_gqa8.to_vec::<u16>()?.iter())
    {
        let e = (bf16::from_bits(*a).to_f32() - bf16::from_bits(*b).to_f32()).abs();
        max_dense = max_dense.max(e);
    }
    assert!(
        max_dense <= 2e-2,
        "dense GQA-8 QSA diverged from Flash-Decoding: max_err={max_dense}"
    );

    let sel_k = 36_u32;
    let mut idx_host = Vec::with_capacity((s * sel_k) as usize);
    for tok in 0..s {
        for j in 0..sel_k {
            idx_host.push(if j < 30 {
                ((tok * 3 + j) % (48 + tok + 1)) as i32
            } else {
                -1
            });
        }
    }
    let idx_buf = ctx.buffer_from_slice(&idx_host)?;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaSparseParams {
        base: QsaParams,
        sel_k: u32,
    }
    let sp = QsaSparseParams {
        base: params,
        sel_k,
    };

    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&pipes.qsa_indexed_sdpa_gated)?;
    batch.set_buffer(0, q_buf.view())?;
    batch.set_buffer(1, kc_buf.view())?;
    batch.set_buffer(2, vc_buf.view())?;
    batch.set_buffer(3, proj_buf.view())?;
    batch.set_buffer(4, idx_buf.view())?;
    batch.set_buffer(5, out_ref.view())?;
    batch.set_bytes(6, &sp)?;
    batch.dispatch_threadgroups((1, hq as usize, s as usize), (256, 1, 1))?;

    batch.set_kernel(&pipes.qsa_indexed_sdpa_prefill_gqa8)?;
    batch.set_buffer(0, q_buf.view())?;
    batch.set_buffer(1, kc_buf.view())?;
    batch.set_buffer(2, vc_buf.view())?;
    batch.set_buffer(3, proj_buf.view())?;
    batch.set_buffer(4, idx_buf.view())?;
    batch.set_buffer(5, out_gqa8.view())?;
    batch.set_bytes(6, &sp)?;
    batch.dispatch_threadgroups((1, hk as usize, s as usize), (256, 1, 1))?;
    batch.commit_and_wait()?;

    let mut max_sparse = 0.0_f32;
    for (a, b) in out_ref
        .to_vec::<u16>()?
        .iter()
        .zip(out_gqa8.to_vec::<u16>()?.iter())
    {
        let e = (bf16::from_bits(*a).to_f32() - bf16::from_bits(*b).to_f32()).abs();
        max_sparse = max_sparse.max(e);
    }
    assert!(
        max_sparse <= 2e-2,
        "sparse GQA-8 QSA diverged from Flash-Decoding: max_err={max_sparse}"
    );
    Ok(())
}

/// Conformance check `should_compact_quant_rows_and_remap_sampler_and_grammar_mask`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_compact_quant_rows_and_remap_sampler_and_grammar_mask<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let (full_v, d) = (128_u32, 256_u32);
    let mut rng = Rng::new(0x434f_4d50);
    let (vu, du) = (full_v as usize, d as usize);
    let owned = upload_quant(
        ctx,
        &AffineQuant::quantize(&rng.normal(vu * du, 0.1), vu, du, 6, 64)?,
    )?;
    let x = rng.normal(du, 0.4);
    // Keep only even rows (64 out of 128) -> compact row `c` corresponds to orig ID `2*c`.
    let keep: Vec<u32> = (0..full_v).filter(|id| id % 2 == 0).collect();
    let compact_v = keep.len() as u32;
    let mut orig_to_compact = vec![-1_i32; full_v as usize];
    for (c, &orig) in keep.iter().enumerate() {
        orig_to_compact[orig as usize] = c as i32;
    }
    let compacted = owned.compact_rows(ctx, &keep)?;
    assert_eq!(compacted.out_dim, compact_v);

    let x_buf = bf16_buffer(ctx, &x)?;
    let map_c2o = ctx.buffer_from_slice(&keep)?;
    let map_o2c = ctx.buffer_from_slice(&orig_to_compact)?;
    let logits_full = ctx.alloc_buffer(full_v as usize * 2, Placement::Host)?;
    let logits_comp = ctx.alloc_buffer(compact_v as usize * 2, Placement::Host)?;
    let logits_f32 = ctx.alloc_buffer(compact_v as usize * 4, Placement::Host)?;
    let out_id = ctx.alloc_buffer(4, Placement::Host)?;
    let out_prob = ctx.alloc_buffer(4, Placement::Host)?;

    let mut batch = ctx.begin_batch()?;
    pipes.qmv_or_qmm(
        &mut batch,
        x_buf.view(),
        owned.as_view(),
        logits_full.view(),
        1,
    )?;
    pipes.qmv_or_qmm(
        &mut batch,
        x_buf.view(),
        compacted.as_view(),
        logits_comp.view(),
        1,
    )?;
    pipes.argmax_bf16_mapped(
        &mut batch,
        logits_comp.view(),
        out_id.view(),
        Some(map_c2o.view()),
        1,
        compact_v,
    )?;
    batch.commit_and_wait()?;

    let full_l: Vec<f32> = read_bf16::<B>(&logits_full)?;
    let comp_l: Vec<f32> = read_bf16::<B>(&logits_comp)?;
    for (c, &orig) in keep.iter().enumerate() {
        assert_eq!(
            comp_l[c].to_bits(),
            full_l[orig as usize].to_bits(),
            "compacted logit mismatch at compact={c} orig={orig}"
        );
    }
    let expected_orig = keep
        .iter()
        .copied()
        .max_by(|&a, &b| {
            full_l[a as usize]
                .partial_cmp(&full_l[b as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    let got_orig = out_id.to_vec::<u32>()?[0];
    assert_eq!(
        got_orig, expected_orig,
        "mapped argmax must emit original token_id"
    );

    // Verify `llguidance` original-ID bitmask only allows orig token `42` (compact `21`).
    let mut mask = vec![0_u32; (full_v as usize).div_ceil(32)];
    mask[42 / 32] |= 1_u32 << (42 % 32);
    let mask_buf = ctx.buffer_from_slice(&mask)?;
    let sp = SampleParams {
        s: 1,
        v: compact_v,
        src_is_f32: 1,
        top_k: 0,
        inv_temp: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        rng_seed: 7,
        use_vocab_map: 1,
        full_vocab: full_v,
    };
    let draft_buf = ctx.buffer_from_slice(&[42_i32])?;
    let tprob_buf = ctx.alloc_buffer(4, Placement::Host)?;
    let mut batch = ctx.begin_batch()?;
    pipes.logits_bf16_to_f32_mask_mapped(
        &mut batch,
        logits_comp.view(),
        mask_buf.view(),
        logits_f32.view(),
        Some(map_c2o.view()),
        1,
        compact_v,
        true,
        mask.len() as u32,
    )?;
    pipes.sample_top_p_mapped(
        &mut batch,
        logits_f32.view(),
        out_id.view(),
        out_prob.view(),
        Some(map_c2o.view()),
        sp,
    )?;
    pipes.target_prob_of_token_mapped(
        &mut batch,
        logits_f32.view(),
        draft_buf.view(),
        tprob_buf.view(),
        Some(map_o2c.view()),
        SampleParams {
            inv_temp: 1.0,
            ..sp
        },
    )?;
    batch.commit_and_wait()?;

    assert_eq!(
        out_id.to_vec::<u32>()?[0],
        42,
        "masked sampler must select orig ID 42"
    );
    assert!(
        (tprob_buf.to_vec::<f32>()?[0] - 1.0).abs() < 1e-4,
        "target prob for sole allowed orig ID 42 must be 1.0"
    );
    Ok(())
}

/// Conformance check `should_match_4bit_ple_lookup_with_3bit_requantized_ple`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_4bit_ple_lookup_with_3bit_requantized_ple<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let (rows, head_dim) = (256_u32, 128_u32);
    let (ru, hu) = (rows as usize, head_dim as usize);
    let table = Rng::new(0x504c_4533).normal(ru * hu, 0.25);
    let owned4 = upload_quant(ctx, &AffineQuant::quantize(&table, ru, hu, 4, 32)?)?;
    let owned3 = owned4.requantize(ctx, &pipes, 3)?;
    assert_eq!(owned3.bits, 3);
    assert_eq!(owned3.group_size, 64);

    let mults = ctx.buffer_from_slice(&[13_i64, 37, 97])?;
    let head_sizes = ctx.buffer_from_slice(&[64_i64; 4])?;
    let head_offs = ctx.buffer_from_slice(&[0_i64, 64, 128, 192])?;
    let prev_tail = ctx.buffer_from_slice(&[10_i32, 20])?;
    let toks = ctx.buffer_from_slice(&[30_i32, 40, 50])?;
    let new_tail4 = ctx.alloc_buffer(8, Placement::Host)?;
    let new_tail3 = ctx.alloc_buffer(8, Placement::Host)?;
    let out4 = ctx.alloc_buffer(3 * 4 * (head_dim as usize) * 2, Placement::Host)?;
    let out3 = ctx.alloc_buffer(3 * 4 * (head_dim as usize) * 2, Placement::Host)?;

    let base_p = PleHashParams {
        s: 3,
        ngram_size: 3,
        heads_per_ngram: 2,
        num_heads: 4,
        head_dim,
        bits: 4,
        group_size: 32,
        _pad0: 0,
        eos_token_id: 2,
        weight_scale: 1.0,
        _pad1: 0,
    };
    let mut batch = ctx.begin_batch()?;
    pipes.ple_hash_lookup(
        &mut batch,
        prev_tail.view(),
        toks.view(),
        mults.view(),
        head_sizes.view(),
        head_offs.view(),
        owned4.w_q.view(),
        owned4.scales.view(),
        owned4.biases.view(),
        out4.view(),
        new_tail4.view(),
        base_p,
    )?;
    pipes.ple_hash_lookup(
        &mut batch,
        prev_tail.view(),
        toks.view(),
        mults.view(),
        head_sizes.view(),
        head_offs.view(),
        owned3.w_q.view(),
        owned3.scales.view(),
        owned3.biases.view(),
        out3.view(),
        new_tail3.view(),
        PleHashParams {
            bits: 3,
            group_size: 64,
            ..base_p
        },
    )?;
    batch.commit_and_wait()?;

    assert_eq!(new_tail4.to_vec::<i32>()?, new_tail3.to_vec::<i32>()?);
    let v4: Vec<f32> = read_bf16::<B>(&out4)?;
    let v3: Vec<f32> = read_bf16::<B>(&out3)?;
    let dot: f64 = v4
        .iter()
        .zip(v3.iter())
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let n4: f64 = v4
        .iter()
        .map(|a| f64::from(*a) * f64::from(*a))
        .sum::<f64>()
        .sqrt();
    let n3: f64 = v3
        .iter()
        .map(|b| f64::from(*b) * f64::from(*b))
        .sum::<f64>()
        .sqrt();
    let cos = dot / (n4 * n3);
    assert!(
        cos > 0.96,
        "3-bit PLE lookup cosine similarity too low: cos={cos}"
    );
    Ok(())
}
