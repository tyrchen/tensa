//! Orthogonal end-to-end integration tests for `unlimited-svg-metal-runtime`
//! (`clade:VP-50`, Domain D36).

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]

mod common;

use std::sync::Arc;

use common::{
    TestResult, bf16_bytes,
    cpu_ref::{
        assert_moe_topk_valid, attn_ref, cosine_sim_f32, im2col_conv_ref, matmul_nt_f32,
        oihw_to_okki, rms_norm_f32, sam_patch_embed_ref,
    },
    det_bf16, det_f32, f32_bytes, max_abs_diff_f32,
    metal::{
        AttnCfg, MoeCfg, MoeWeights, SplitKvScratch, alloc_s, ctx, read_bf16, run_batch, write_st,
    },
    to_bf16,
};
use half::bf16;
use safetensors::Dtype;
use tempfile::tempdir;
use tensa_core::Placement;
use tensa_unlimited_svg::{
    core::Precision,
    metal_runtime::{
        ARENA_ALIGN, CommandList, DeviceBuffer, MetalContext, MetalError, QUANT_GROUP_SIZE,
        SafetensorsReader, StorageMode, WeightMatrix, ops,
    },
};

#[test]
fn e2e_metal_context_introspection_from_shared_and_pipeline_errors() -> TestResult {
    let ctx = MetalContext::new()?;
    assert!(!ctx.device_name().is_empty());
    assert!(ctx.aot_metallib_bytes() > 0 && ctx.recommended_max_working_set_bytes() > 0);
    let (_alloc, _nax) = (ctx.current_allocated_bytes(), ctx.has_nax());

    let ctx2 = MetalContext::from_shared(Arc::clone(ctx.shared()))?;
    assert_eq!(ctx2.device_name(), ctx.device_name());
    assert_eq!(ctx2.aot_metallib_bytes(), ctx.aot_metallib_bytes());
    let _ok = ctx2.pipeline("sam_patch_embed_bf16")?;
    assert!(matches!(
        ctx2.pipeline("nonexistent_svg_kernel_xyz"),
        Err(MetalError::Pipeline { .. })
    ));
    Ok(())
}

#[test]
fn e2e_metal_storage_mode_placement_and_residency_set() -> TestResult {
    assert_eq!(StorageMode::Shared.into_placement(), Placement::Host);
    assert_eq!(StorageMode::Private.into_placement(), Placement::Device);
    assert_eq!(
        Placement::from(StorageMode::PrivateUntracked),
        Placement::DeviceUntracked
    );

    let c = ctx();
    let bs = c.alloc_buffer(256, StorageMode::Shared)?;
    let bp = c.alloc_buffer(256, StorageMode::Private)?;
    let bu = c.alloc_buffer(256, StorageMode::PrivateUntracked)?;
    assert_eq!([bs.len_bytes(), bp.len_bytes(), bu.len_bytes()], [256; 3]);
    assert!(!format!("{:?}", c.create_residency_set(&[&bs, &bp, &bu])?).is_empty());
    Ok(())
}

#[test]
fn e2e_metal_scratch_arena_alignment_isolation_exhaustion_and_reset() -> TestResult {
    assert_eq!(ARENA_ALIGN, 256);
    let mut arena = ctx().alloc_arena(1024, StorageMode::Shared)?;
    let s1 = arena.reserve(17)?;
    let mark = arena.checkpoint();
    let s2 = arena.reserve(300)?;
    assert_eq!([s1.offset % ARENA_ALIGN, s2.offset % ARENA_ALIGN], [0, 0]);
    assert!(
        s2.offset >= s1.offset + s1.len_bytes
            && arena.capacity_bytes() == 1024
            && arena.used_bytes() <= 1024
    );
    let (_v1, _v2) = (arena.view(s1)?, arena.view(s2)?);
    assert!(arena.reserve(512).is_err());

    let peak = arena.used_bytes();
    arena.rewind_to(mark);
    assert_eq!(
        (arena.reserve(256)?.offset, arena.used_bytes()),
        (s2.offset, peak)
    );

    arena.reset();
    assert_eq!((arena.used_bytes(), arena.reserve(1024)?.offset), (0, 0));
    Ok(())
}

#[test]
fn e2e_metal_unretained_and_concurrent_command_batches() -> TestResult {
    let c = ctx();
    let n = 32usize;
    let (a, b) = (det_bf16(1, n, 1.0), det_bf16(2, n, 1.0));
    let dst = c.buffer_from_slice(&a)?;
    let src = c.buffer_from_slice(&b)?;
    let mut b1 = c.begin_unretained_batch()?;
    ops::residual_add_bf16(c, &mut b1, dst.view(), src.view(), n)?;
    b1.commit_and_wait()?;
    for (i, got) in read_bf16(&dst, n)?.into_iter().enumerate() {
        assert!((got - (a[i].to_f32() + b[i].to_f32())).abs() < 3e-2);
    }
    for unretained in [false, true] {
        let buf = c.buffer_from_slice(&a)?;
        let mut cb = c.begin_concurrent_batch(unretained)?;
        ops::gelu_exact_bf16(c, &mut cb, buf.view(), n)?;
        cb.commit_and_wait()?;
        assert!(read_bf16(&buf, n)?.iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn e2e_metal_safetensors_reader_bf16_f32_stacked_experts_and_errors() -> TestResult {
    let c = ctx();
    let dir = tempdir()?;
    let path = dir.path().join("weights.safetensors");
    let (e0, e1, f32s) = (
        [1.0_f32, 2.0, 3.0, 4.0],
        [-1.0_f32, -2.0, -3.0, -4.0],
        [0.5_f32, 1.5, -2.5],
    );
    write_st(
        &path,
        &[
            (
                "exp.0.weight",
                Dtype::BF16,
                vec![2, 2],
                bf16_bytes(&to_bf16(&e0)),
            ),
            (
                "exp.1.weight",
                Dtype::BF16,
                vec![2, 2],
                bf16_bytes(&to_bf16(&e1)),
            ),
            (
                "exp.bad.weight",
                Dtype::BF16,
                vec![1, 2],
                bf16_bytes(&to_bf16(&[0.0, 0.0])),
            ),
            ("vec_f32", Dtype::F32, vec![3], f32_bytes(&f32s)),
            ("raw_u8", Dtype::U8, vec![4], vec![1u8, 2, 3, 4]),
        ],
    )?;

    let r = SafetensorsReader::open(&path)?;
    assert_eq!(
        (r.path(), r.len(), r.is_empty()),
        (path.as_path(), 5, false)
    );
    let (i32, v32) = r.read_f32("vec_f32")?;
    assert_eq!(
        (i32.dtype.as_str(), v32.as_slice()),
        ("F32", f32s.as_slice())
    );
    let (i16, v16) = r.read_f32("exp.0.weight")?;
    assert_eq!(
        (i16.dtype.as_str(), v16.as_slice()),
        ("BF16", e0.as_slice())
    );

    let (bi, gb) = r.load_bf16_buffer(c, "exp.0.weight")?;
    assert_eq!((bi.shape, read_bf16(&gb, 4)?), (vec![2, 2], e0.to_vec()));

    let (ss, sb) =
        r.load_stacked_bf16_experts(c, &["exp.0.weight".into(), "exp.1.weight".into()])?;
    assert_eq!(ss, vec![2, 2, 2]);
    let st = read_bf16(&sb, 8)?;
    assert_eq!((&st[0..4], &st[4..8]), (e0.as_slice(), e1.as_slice()));

    assert!(matches!(r.info("missing"), Err(MetalError::WeightLoad(_))));
    assert!(matches!(
        r.read_f32("raw_u8"),
        Err(MetalError::WeightLoad(_))
    ));
    assert!(matches!(
        r.load_bf16_buffer(c, "vec_f32"),
        Err(MetalError::WeightLoad(_))
    ));
    assert!(matches!(
        r.load_stacked_bf16_experts(c, &[]),
        Err(MetalError::WeightLoad(_))
    ));
    assert!(matches!(
        r.load_stacked_bf16_experts(c, &["exp.0.weight".into(), "exp.bad.weight".into()]),
        Err(MetalError::WeightLoad(_))
    ));
    Ok(())
}

#[test]
fn e2e_metal_weight_matrix_byte_len_push_buffers_and_invalid_cols() -> TestResult {
    assert_eq!(QUANT_GROUP_SIZE, 64);
    let c = ctx();
    let (rows, cols) = (16usize, 128usize);
    let data = det_bf16(10, rows * cols, 0.5);

    let wm16 = WeightMatrix::bf16(c.buffer_from_slice(&data)?, rows, cols);
    let wm8 =
        WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&data)?, rows, cols, Precision::Q8)?;
    let wm4 =
        WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&data)?, rows, cols, Precision::Q4)?;
    assert!(wm4.byte_len() < wm8.byte_len() && wm8.byte_len() < wm16.byte_len());

    let (mut b16, mut b8) = (Vec::new(), Vec::new());
    wm16.push_buffers(&mut b16);
    wm8.push_buffers(&mut b8);
    assert_eq!((b16.len(), b8.len()), (1, 3));

    let bad = c.buffer_from_slice(&det_bf16(11, 8 * 48, 0.5))?;
    assert!(matches!(
        WeightMatrix::from_bf16_buffer(c, bad, 8, 48, Precision::Q8),
        Err(MetalError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn e2e_metal_linear_bf16_gemm_with_bias_and_q8_q4_gemm_m_gt_4() -> TestResult {
    let c = ctx();
    let (m, n, k) = (8usize, 32usize, 64usize);
    let x = det_bf16(20, m * k, 0.5);
    let w = det_bf16(21, n * k, 0.4);
    let b = det_bf16(22, n, 0.2);
    let ref_nb = matmul_nt_f32(&x, &w, None, m, n, k);
    let ref_b = matmul_nt_f32(&x, &w, Some(&b), m, n, k);

    let xb = c.buffer_from_slice(&x)?;
    let wb = c.buffer_from_slice(&w)?;
    let bb = c.buffer_from_slice(&b)?;
    let yb = alloc_s(c, m * n * 2)?;
    run_batch(c, |bt| {
        ops::linear_bf16(
            c,
            bt,
            xb.view(),
            wb.view(),
            Some(bb.view()),
            yb.view(),
            m,
            n,
            k,
        )?;
        Ok(())
    })?;
    assert!(cosine_sim_f32(&read_bf16(&yb, m * n)?, &ref_b) > 0.999);

    for (prec, min_cos) in [(Precision::Q8, 0.995_f64), (Precision::Q4, 0.96)] {
        let wm = WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&w)?, n, k, prec)?;
        let yq = alloc_s(c, m * n * 2)?;
        run_batch(c, |bt| {
            ops::linear_weight(c, bt, xb.view(), &wm, yq.view(), m)?;
            Ok(())
        })?;
        let cos = cosine_sim_f32(&read_bf16(&yq, m * n)?, &ref_nb);
        assert!(cos > min_cos, "QMM prec={prec:?} cos={cos}");
    }
    Ok(())
}

#[test]
fn e2e_metal_add_rms_norm_gelu_exact_and_swiglu_split_parity() -> TestResult {
    let c = ctx();
    let (rows, dim, inter, eps) = (4usize, 64usize, 32usize, 1e-6_f32);
    let h0 = det_bf16(30, rows * dim, 0.8);
    let delta = det_bf16(31, rows * dim, 0.4);
    let weight = to_bf16(
        &det_f32(32, dim, 0.2)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>(),
    );
    let gu = det_bf16(33, rows * 2 * inter, 1.0);

    let hb = c.buffer_from_slice(&h0)?;
    let db = c.buffer_from_slice(&delta)?;
    let wb = c.buffer_from_slice(&weight)?;
    let norm = alloc_s(c, rows * dim * 2)?;
    let gelu = c.buffer_from_slice(&h0)?;
    let gub = c.buffer_from_slice(&gu)?;
    let swo = alloc_s(c, rows * inter * 2)?;

    run_batch(c, |b| {
        ops::add_rms_norm_bf16(
            c,
            b,
            hb.view(),
            db.view(),
            wb.view(),
            norm.view(),
            rows,
            dim,
            eps,
        )?;
        ops::gelu_exact_bf16(c, b, gelu.view(), rows * dim)?;
        ops::swiglu_split_bf16(c, b, gub.view(), swo.view(), rows, inter)?;
        Ok(())
    })?;

    let got_h = read_bf16(&hb, rows * dim)?;
    let got_n = read_bf16(&norm, rows * dim)?;
    let got_g = read_bf16(&gelu, rows * dim)?;
    let got_s = read_bf16(&swo, rows * inter)?;

    for r in 0..rows {
        let sum_row: Vec<f32> = (0..dim)
            .map(|col| h0[r * dim + col].to_f32() + delta[r * dim + col].to_f32())
            .collect();
        assert!(max_abs_diff_f32(&got_h[r * dim..(r + 1) * dim], &sum_row) < 3e-2);
        let exp_n = rms_norm_f32(&sum_row, &weight, eps);
        assert!(max_abs_diff_f32(&got_n[r * dim..(r + 1) * dim], &exp_n) < 3e-2);
        for i in 0..inter {
            let (g, u) = (
                gu[r * 2 * inter + i].to_f32(),
                gu[r * 2 * inter + inter + i].to_f32(),
            );
            assert!((got_s[r * inter + i] - (g / (1.0 + (-g).exp())) * u).abs() < 3e-2);
        }
    }
    assert!(got_g.iter().all(|v| v.is_finite()));
    for (g, x) in got_g.iter().zip(&h0) {
        if x.to_f32() > 1.5 {
            assert!((*g - x.to_f32()).abs() < 0.15);
        }
    }
    Ok(())
}

#[test]
fn e2e_metal_embed_lookup_and_scatter_vis_tokens_parity() -> TestResult {
    let c = ctx();
    let (vocab, seq, dim) = (16usize, 6usize, 32usize);
    let table = det_bf16(40, vocab * dim, 1.0);
    let ids = [3u32, 0, 15, 7, 2, 11];
    let vis = det_bf16(41, 3 * dim, 2.0);
    let idb = c.buffer_from_slice(&ids)?;
    let tbl = c.buffer_from_slice(&table)?;
    let hid = alloc_s(c, seq * dim * 2)?;
    let vb = c.buffer_from_slice(&vis)?;

    run_batch(c, |b| {
        ops::embed_lookup(c, b, idb.view(), tbl.view(), hid.view(), seq, dim)?;
        ops::scatter_vis_tokens(c, b, vb.view(), hid.view(), 1, 3, dim)?;
        Ok(())
    })?;

    let got = read_bf16(&hid, seq * dim)?;
    for s in 0..seq {
        for d in 0..dim {
            let want = if (1..4).contains(&s) {
                vis[(s - 1) * dim + d].to_f32()
            } else {
                table[(ids[s] as usize) * dim + d].to_f32()
            };
            assert_eq!(got[s * dim + d], want, "mismatch at s={s}, d={d}");
        }
    }
    Ok(())
}

#[test]
fn e2e_metal_sam_patch_embed_and_im2col_conv2d_nhwc_parity() -> TestResult {
    let c = ctx();
    let (img_sz, ps, out_c, grid) = (8usize, 4usize, 8usize, 2usize);
    let img = det_f32(50, 3 * img_sz * img_sz, 0.8);
    let w_pe = det_bf16(51, out_c * 3 * ps * ps, 0.2);
    let b_pe = det_bf16(52, out_c, 0.1);
    let pos_pe = det_bf16(53, grid * grid * out_c, 0.1);
    let ib = c.buffer_from_slice(&img)?;
    let wpb = c.buffer_from_slice(&w_pe)?;
    let bpb = c.buffer_from_slice(&b_pe)?;
    let pb = c.buffer_from_slice(&pos_pe)?;
    let peo = alloc_s(c, grid * grid * out_c * 2)?;

    let (ih, iw, ic, oc, k, stride, pad) = (4usize, 4usize, 4usize, 6usize, 3usize, 1usize, 1usize);
    let x_conv = det_bf16(54, ih * iw * ic, 0.7);
    let w_oihw = det_bf16(55, oc * ic * k * k, 0.2);
    let xcb = c.buffer_from_slice(&x_conv)?;
    let wcb = c.buffer_from_slice(&oihw_to_okki(&w_oihw, oc, ic, k))?;
    let col = alloc_s(c, ih * iw * k * k * ic * 2)?;
    let co = alloc_s(c, ih * iw * oc * 2)?;

    run_batch(c, |b| {
        ops::sam_patch_embed(
            c,
            b,
            ib.view(),
            wpb.view(),
            bpb.view(),
            pb.view(),
            peo.view(),
            img_sz,
            ps,
            out_c,
        )?;
        ops::im2col_2d_bf16(
            c,
            b,
            xcb.view(),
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
            wcb.view(),
            None,
            co.view(),
            ih * iw,
            oc,
            k * k * ic,
        )?;
        Ok(())
    })?;

    let exp_pe = sam_patch_embed_ref(&img, &w_pe, &b_pe, &pos_pe, img_sz, ps, out_c);
    for (g, e) in read_bf16(&peo, grid * grid * out_c)?.iter().zip(&exp_pe) {
        assert!((*g - *e as f32).abs() < 4e-2);
    }
    let got_col = read_bf16(&col, ih * iw * k * k * ic)?;
    let exp_conv = im2col_conv_ref(&got_col, &w_oihw, None, [ih, iw, ic, oc, k, stride, pad]);
    for (g, e) in read_bf16(&co, ih * iw * oc)?.iter().zip(&exp_conv) {
        assert!((*g - *e as f32).abs() < 4e-2);
    }
    Ok(())
}

#[test]
fn e2e_metal_clip_embeddings_prep_concat_clip_sam_and_pack_vis_tokens() -> TestResult {
    let c = ctx();
    let (np, dc, grid, dv) = (4usize, 1024usize, 2usize, 16usize);
    let sam = det_bf16(60, np * dc, 0.5);
    let cls = det_bf16(61, dc, 0.5);
    let pos = det_bf16(62, (np + 1) * dc, 0.2);
    let proj = det_bf16(63, grid * grid * dv, 1.0);
    let nl = det_bf16(64, dv, 1.0);
    let sep = det_bf16(65, dv, 1.0);

    let sb = c.buffer_from_slice(&sam)?;
    let cb = c.buffer_from_slice(&cls)?;
    let pb = c.buffer_from_slice(&pos)?;
    let prep = alloc_s(c, (np + 1) * dc * 2)?;
    let cat = alloc_s(c, np * 2048 * 2)?;
    let prb = c.buffer_from_slice(&proj)?;
    let nlb = c.buffer_from_slice(&nl)?;
    let spb = c.buffer_from_slice(&sep)?;
    let pack = alloc_s(c, (grid * (grid + 1) + 1) * dv * 2)?;

    run_batch(c, |b| {
        ops::clip_embeddings_prep(c, b, sb.view(), cb.view(), pb.view(), prep.view(), np, dc)?;
        ops::concat_clip_sam(c, b, prep.view(), sb.view(), cat.view(), np)?;
        ops::pack_vis_tokens(
            c,
            b,
            prb.view(),
            nlb.view(),
            spb.view(),
            pack.view(),
            grid,
            dv,
        )?;
        Ok(())
    })?;

    let gp = read_bf16(&prep, (np + 1) * dc)?;
    let gc = read_bf16(&cat, np * 2048)?;
    let gk = read_bf16(&pack, 7 * dv)?;
    for d in 0..16 {
        assert!((gp[d] - (cls[d].to_f32() + pos[d].to_f32())).abs() < 2e-2);
    }
    for tok in 0..np {
        assert_eq!(gc[tok * 2048], gp[(tok + 1) * 1024]);
        assert_eq!(gc[tok * 2048 + 1024], sam[tok * 1024].to_f32());
    }
    for d in 0..dv {
        assert_eq!(gk[d], proj[d].to_f32());
        assert_eq!(gk[2 * dv + d], nl[d].to_f32());
        assert_eq!(gk[5 * dv + d], nl[d].to_f32());
        assert_eq!(gk[6 * dv + d], sep[d].to_f32());
    }
    Ok(())
}

#[test]
fn e2e_metal_clip_flash_attn_and_sam_flash_attn_relpos_parity() -> TestResult {
    let c = ctx();
    let (seq, nh, hd, b, h, w) = (8usize, 2usize, 64usize, 1usize, 2usize, 2usize);
    let (dim, sseq) = (nh * hd, h * w);
    let qkv_c = det_bf16(70, seq * 3 * dim, 0.5);
    let qkv_s = det_bf16(71, b * sseq * 3 * dim, 0.5);
    let rh = det_bf16(72, (2 * h - 1) * hd, 0.2);
    let rw = det_bf16(73, (2 * w - 1) * hd, 0.2);

    let qc = c.buffer_from_slice(&qkv_c)?;
    let oc = alloc_s(c, seq * dim * 2)?;
    let qs = c.buffer_from_slice(&qkv_s)?;
    let rhb = c.buffer_from_slice(&rh)?;
    let rwb = c.buffer_from_slice(&rw)?;
    let os = alloc_s(c, b * sseq * dim * 2)?;

    run_batch(c, |bt| {
        ops::clip_flash_attn(c, bt, qc.view(), oc.view(), seq, nh, hd)?;
        ops::sam_flash_attn_relpos(
            c,
            bt,
            qs.view(),
            rhb.view(),
            rwb.view(),
            os.view(),
            b,
            h,
            w,
            nh,
            hd,
        )?;
        Ok(())
    })?;

    assert!(
        cosine_sim_f32(
            &read_bf16(&oc, seq * dim)?,
            &attn_ref(&qkv_c, seq, nh, hd, None)
        ) > 0.998
    );
    assert!(
        cosine_sim_f32(
            &read_bf16(&os, b * sseq * dim)?,
            &attn_ref(&qkv_s, sseq, nh, hd, Some((&rh, &rw, h, w)))
        ) > 0.998
    );
    Ok(())
}

#[test]
fn e2e_metal_rope_kv_write_causal_flash_attn_and_split_kv_decode_parity() -> TestResult {
    let c = ctx();
    let cfg = AttnCfg::new(2, 128, 10_000.0);
    let (dim, ps, max_seq) = (cfg.dim(), 8usize, 16usize);
    let qkv_p = det_bf16(80, ps * 3 * dim, 0.5);

    let qkv = c.buffer_from_slice(&qkv_p)?;
    let qp = alloc_s(c, ps * dim * 2)?;
    let kc = alloc_s(c, max_seq * dim * 2)?;
    let vc = alloc_s(c, max_seq * dim * 2)?;
    let ap = alloc_s(c, ps * dim * 2)?;
    let qd = c.buffer_from_slice(&det_bf16(81, dim, 0.5))?;
    let kd = c.buffer_from_slice(&det_bf16(82, dim, 0.5))?;
    let vd = c.buffer_from_slice(&det_bf16(83, dim, 0.5))?;
    let oc = alloc_s(c, dim * 2)?;
    let os = alloc_s(c, dim * 2)?;
    let split = SplitKvScratch::alloc(c, cfg, 4, StorageMode::Shared)?;

    run_batch(c, |b| {
        cfg.rope_qkv(c, b, [qkv.view(), qp.view(), kc.view(), vc.view()], ps, 0)?;
        cfg.causal(c, b, [qp.view(), kc.view(), vc.view(), ap.view()], ps, 0)?;
        cfg.rope_sep(
            c,
            b,
            [qd.view(), kd.view(), vd.view(), kc.view(), vc.view()],
            1,
            ps,
        )?;
        cfg.causal(c, b, [qd.view(), kc.view(), vc.view(), oc.view()], 1, ps)?;
        split.decode(c, b, [qd.view(), kc.view(), vc.view(), os.view()], ps + 1)
    })?;

    let gp = read_bf16(&ap, ps * dim)?;
    assert!(gp.iter().all(|v| v.is_finite()));
    for d in 0..dim {
        assert!((gp[d] - qkv_p[2 * dim + d].to_f32()).abs() < 2e-2);
    }
    assert!(cosine_sim_f32(&read_bf16(&oc, dim)?, &read_bf16(&os, dim)?) > 0.9995);
    Ok(())
}

#[test]
fn e2e_metal_moe_router_decode_and_grouped_prefill_parity_and_guard() -> TestResult {
    let c = ctx();
    let cfg = MoeCfg {
        s: 6,
        d: 64,
        inter: 64,
        e: 8,
        top_k: 2,
    };
    let xb = c.buffer_from_slice(&det_bf16(90, cfg.s * cfg.d, 0.5))?;
    let rw = c.buffer_from_slice(&det_bf16(91, cfg.e * cfg.d, 0.4))?;
    let gw = det_bf16(92, cfg.e * cfg.inter * cfg.d, 0.25);
    let uw = det_bf16(93, cfg.e * cfg.inter * cfg.d, 0.25);
    let dw = det_bf16(94, cfg.e * cfg.d * cfg.inter, 0.25);
    let sb = c.buffer_from_slice(&det_bf16(95, cfg.s * cfg.d, 0.3))?;
    let h0 = det_bf16(96, cfg.s * cfg.d, 0.3);

    let idx = alloc_s(c, cfg.s * cfg.top_k * 4)?;
    let tw = alloc_s(c, cfg.s * cfg.top_k * 4)?;
    let w = MoeWeights::from_bf16(c, cfg, &gw, &uw, &dw, Precision::Bf16)?;

    let up_q8 = WeightMatrix::from_bf16_buffer(
        c,
        c.buffer_from_slice(&uw)?,
        cfg.e * cfg.inter,
        cfg.d,
        Precision::Q8,
    )?;
    let dummy = alloc_s(c, cfg.s * cfg.top_k * cfg.inter * 2)?;
    {
        let mut be = c.begin_batch()?;
        let res = ops::moe_gate_up_swiglu(
            c,
            &mut be,
            xb.view(),
            &w.gate,
            &up_q8,
            idx.view(),
            dummy.view(),
            cfg.s,
            cfg.d,
            cfg.inter,
            cfg.e,
            cfg.top_k,
        );
        assert!(matches!(res, Err(MetalError::InvalidArgs { .. })));
    }

    let ha = c.buffer_from_slice(&h0)?;
    let ia = alloc_s(c, cfg.s * cfg.top_k * cfg.inter * 2)?;
    let hb = c.buffer_from_slice(&h0)?;
    let eo = alloc_s(c, (cfg.e + 1) * 4)?;
    let st = alloc_s(c, cfg.s * cfg.top_k * 4)?;
    let im = alloc_s(c, cfg.s * cfg.top_k * 4)?;
    let xg = alloc_s(c, cfg.s * cfg.top_k * cfg.d * 2)?;
    let ig = alloc_s(c, cfg.s * cfg.top_k * cfg.inter * 2)?;

    run_batch(c, |b| {
        cfg.run_decode(
            c,
            b,
            &w,
            [
                xb.view(),
                rw.view(),
                idx.view(),
                tw.view(),
                ia.view(),
                sb.view(),
                ha.view(),
            ],
        )?;
        cfg.run_grouped(
            c,
            b,
            &w,
            [xb.view(), idx.view(), tw.view(), sb.view(), hb.view()],
            [eo.view(), st.view(), im.view(), xg.view(), ig.view()],
        )
    })?;

    let (mut idxh, mut wh) = (
        vec![0u32; cfg.s * cfg.top_k],
        vec![0.0_f32; cfg.s * cfg.top_k],
    );
    idx.read_into(&mut idxh)?;
    tw.read_into(&mut wh)?;
    assert_moe_topk_valid(&idxh, &wh, cfg.s, cfg.e, cfg.top_k);
    assert!(
        cosine_sim_f32(
            &read_bf16(&ha, cfg.s * cfg.d)?,
            &read_bf16(&hb, cfg.s * cfg.d)?
        ) > 0.998
    );
    Ok(())
}

#[test]
fn e2e_metal_logits_bf16_to_f32_and_sample_top_p_bf16_invariants() -> TestResult {
    let c = ctx();
    let vocab = 1024usize;
    let mut logits = vec![bf16::from_f32(-30.0); vocab];
    logits[111] = bf16::from_f32(8.0);
    logits[777] = bf16::from_f32(8.0);

    let lb = c.buffer_from_slice(&logits)?;
    let f32o = alloc_s(c, vocab * 4)?;
    let bv = alloc_s(c, 256 * 4)?;
    let bi = alloc_s(c, 256 * 4)?;
    let olo = alloc_s(c, 4)?;
    let ohi = alloc_s(c, 4)?;
    run_batch(c, |b| {
        ops::logits_bf16_to_f32(c, b, lb.view(), f32o.view(), vocab)?;
        ops::sample_top_p_bf16(
            c,
            b,
            lb.view(),
            bv.view(),
            bi.view(),
            olo.view(),
            vocab,
            1.0,
            0.95,
            0.1,
        )?;
        ops::sample_top_p_bf16(
            c,
            b,
            lb.view(),
            bv.view(),
            bi.view(),
            ohi.view(),
            vocab,
            1.0,
            0.95,
            0.9,
        )?;
        Ok(())
    })?;

    let mut host = vec![0.0_f32; vocab];
    f32o.read_into(&mut host)?;
    assert_eq!([host[0], host[111], host[777]], [-30.0, 8.0, 8.0]);
    assert_eq!(
        (olo.read_scalar::<u32>(0)?, ohi.read_scalar::<u32>(0)?),
        (111, 777)
    );
    Ok(())
}

#[test]
fn e2e_metal_devpos_devlen_16step_decode_parity() -> TestResult {
    let c = ctx();
    let cfg = AttnCfg::new(4, 128, 10_000.0);
    let (dim, max_seq, ps, steps) = (cfg.dim(), 32usize, 4usize, 16usize);
    let qkv_p = c.buffer_from_slice(&det_bf16(301, ps * 3 * dim, 0.5))?;

    let kr = alloc_s(c, max_seq * dim * 2)?;
    let vr = alloc_s(c, max_seq * dim * 2)?;
    let qr = alloc_s(c, ps * dim * 2)?;
    let or = alloc_s(c, dim * 2)?;
    let kd = alloc_s(c, max_seq * dim * 2)?;
    let vd = alloc_s(c, max_seq * dim * 2)?;
    let qd = alloc_s(c, ps * dim * 2)?;
    let od = alloc_s(c, dim * 2)?;
    let mut pos_d = alloc_s(c, 4)?;
    let mut len_d = alloc_s(c, 4)?;
    let split = SplitKvScratch::alloc(c, cfg, 4, StorageMode::Shared)?;

    run_batch(c, |b| {
        cfg.rope_qkv(c, b, [qkv_p.view(), qr.view(), kr.view(), vr.view()], ps, 0)?;
        cfg.rope_qkv(c, b, [qkv_p.view(), qd.view(), kd.view(), vd.view()], ps, 0)
    })?;

    for step in 0..steps {
        let (pos, kv_len) = (ps + step, ps + step + 1);
        let qkv = c.buffer_from_slice(&det_bf16(400 + step as u64, 3 * dim, 0.5))?;
        pos_d.write_slice(&[pos as u32])?;
        len_d.write_slice(&[kv_len as u32])?;

        run_batch(c, |b| {
            cfg.rope_qkv(c, b, [qkv.view(), qr.view(), kr.view(), vr.view()], 1, pos)?;
            split.decode(c, b, [qr.view(), kr.view(), vr.view(), or.view()], kv_len)?;
            cfg.rope_devpos(
                c,
                b,
                [qkv.view(), qd.view(), kd.view(), vd.view(), pos_d.view()],
                1,
            )?;
            split.decode_devlen(
                c,
                b,
                [qd.view(), kd.view(), vd.view(), len_d.view(), od.view()],
            )
        })?;

        let (gr, gd) = (read_bf16(&or, dim)?, read_bf16(&od, dim)?);
        assert!(
            cosine_sim_f32(&gr, &gd) > 0.9999 && max_abs_diff_f32(&gr, &gd) < 1e-3,
            "step {step}"
        );
    }
    Ok(())
}
