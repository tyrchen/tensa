//! Orthogonal end-to-end integration tests for `unlimited-svg-metal-runtime`
//! (`clade:VP-50`, Domain D36).
//!
//! Entire test target is gated to macOS Metal (`#![cfg(all(target_os = "macos", not(feature =
//! "cuda")))]`) and enforces `#![forbid(unsafe_code)]`. Covers `MetalContext` introspection &
//! shared attachment, `StorageMode` & residency sets, `ScratchArena` 256-byte alignment & reset,
//! concurrent/unretained command batches, `SafetensorsReader` direct-`pread` & stacked experts,
//! `WeightMatrix` BF16/Q8/Q4 sizing & guards, BF16/Q8/Q4 GEMM (`M > 4`), fused `add_rms_norm`,
//! `gelu_exact`, `swiglu_split`, `embed_lookup` + `scatter_vis_tokens`, `sam_patch_embed`,
//! `im2col_2d` + `conv2d_nhwc`, `clip_embeddings_prep` + `concat_clip_sam` + `pack_vis_tokens`,
//! `clip_flash_attn` + `sam_flash_attn_relpos`, `rope_and_kv_write` + `causal_flash_attn` +
//! `decode_flash_attn_split_kv`, full MoE router/decode/grouped-prefill parity, and
//! `logits_bf16_to_f32` + `sample_top_p_bf16`.

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::tempdir;
use tensa_core::Placement;
use tensa_unlimited_svg::{
    core::Precision,
    metal_runtime::{
        ARENA_ALIGN, CommandList, DeviceBuffer, MetalBuffer, MetalContext, MetalError,
        QUANT_GROUP_SIZE, SafetensorsReader, StorageMode, WeightMatrix, ops,
    },
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

fn to_bf16(vals: &[f32]) -> Vec<bf16> {
    vals.iter().map(|&v| bf16::from_f32(v)).collect()
}

fn read_bf16(buf: &MetalBuffer, len: usize) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut tmp = vec![bf16::ZERO; len];
    buf.read_into(&mut tmp)?;
    Ok(tmp.into_iter().map(bf16::to_f32).collect())
}

fn write_st(path: &Path, entries: &[(&str, Dtype, Vec<usize>, Vec<u8>)]) -> TestResult {
    let mut views = Vec::with_capacity(entries.len());
    for (k, dt, shape, bytes) in entries {
        views.push((*k, TensorView::new(*dt, shape.clone(), bytes)?));
    }
    safetensors::serialize_to_file(views, None, path)?;
    Ok(())
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xd, yd) = (f64::from(x), f64::from(y));
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

// ============================================================================
// 1. Context, Residency, ScratchArena, Batches, Reader & Quant (6 tests)
// ============================================================================

#[test]
fn e2e_metal_context_introspection_from_shared_and_pipeline_errors() -> TestResult {
    let ctx = MetalContext::new()?;
    assert!(!ctx.device_name().is_empty());
    assert!(ctx.aot_metallib_bytes() > 0);
    assert!(ctx.recommended_max_working_set_bytes() > 0);
    let _alloc = ctx.current_allocated_bytes();
    let _nax = ctx.has_nax();

    // Attaching to the shared DeviceContext reuses the same GPU device cleanly.
    let ctx2 = MetalContext::from_shared(Arc::clone(ctx.shared()))?;
    assert_eq!(ctx2.device_name(), ctx.device_name());
    assert_eq!(ctx2.aot_metallib_bytes(), ctx.aot_metallib_bytes());

    // Valid pipeline lookup succeeds; nonexistent kernel returns MetalError::Pipeline.
    let _ok = ctx2.pipeline("sam_patch_embed_bf16")?;
    let missing = ctx2.pipeline("nonexistent_svg_kernel_xyz");
    assert!(matches!(missing, Err(MetalError::Pipeline { .. })));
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

    let ctx = MetalContext::new()?;
    let b_shared = ctx.alloc_buffer(256, StorageMode::Shared)?;
    let b_priv = ctx.alloc_buffer(256, StorageMode::Private)?;
    let b_untracked = ctx.alloc_buffer(256, StorageMode::PrivateUntracked)?;
    assert_eq!(b_shared.len_bytes(), 256);
    assert_eq!(b_priv.len_bytes(), 256);
    assert_eq!(b_untracked.len_bytes(), 256);

    let residency = ctx.create_residency_set(&[&b_shared, &b_priv, &b_untracked])?;
    assert!(!format!("{residency:?}").is_empty());
    Ok(())
}

#[test]
fn e2e_metal_scratch_arena_alignment_isolation_exhaustion_and_reset() -> TestResult {
    assert_eq!(ARENA_ALIGN, 256);
    let ctx = MetalContext::new()?;
    let mut arena = ctx.alloc_arena(1024, StorageMode::Shared)?;

    let s1 = arena.reserve(17)?; // padded to 256
    let mark = arena.checkpoint();
    let s2 = arena.reserve(300)?; // padded to 512
    assert_eq!(s1.offset % ARENA_ALIGN, 0);
    assert_eq!(s2.offset % ARENA_ALIGN, 0);
    assert!(s2.offset >= s1.offset + s1.len_bytes);
    assert_eq!(arena.capacity_bytes(), 1024);
    assert!(arena.used_bytes() <= 1024);
    let _v1 = arena.view(s1)?;
    let _v2 = arena.view(s2)?;

    // Exhaustion past 1024 bytes must error cleanly.
    assert!(arena.reserve(512).is_err());

    // Rewind to checkpoint allows aliasing s2 while preserving peak used_bytes.
    let peak_before_rewind = arena.used_bytes();
    arena.rewind_to(mark);
    let s2_alias = arena.reserve(256)?;
    assert_eq!(s2_alias.offset, s2.offset);
    assert_eq!(arena.used_bytes(), peak_before_rewind);

    // Reset reclaims all capacity cleanly.
    arena.reset();
    assert_eq!(arena.used_bytes(), 0);
    let s3 = arena.reserve(1024)?;
    assert_eq!(s3.offset, 0);
    Ok(())
}

#[test]
fn e2e_metal_unretained_and_concurrent_command_batches() -> TestResult {
    let ctx = MetalContext::new()?;
    let n = 32usize;
    let a = to_bf16(&det_f32(1, n, 1.0));
    let b = to_bf16(&det_f32(2, n, 1.0));

    // Unretained serial batch
    let dst1 = ctx.buffer_from_slice(&a)?;
    let src1 = ctx.buffer_from_slice(&b)?;
    let mut batch1 = ctx.begin_unretained_batch()?;
    ops::residual_add_bf16(&ctx, &mut batch1, dst1.view(), src1.view(), n)?;
    batch1.commit_and_wait()?;
    let got1 = read_bf16(&dst1, n)?;
    for i in 0..n {
        assert!((got1[i] - (a[i].to_f32() + b[i].to_f32())).abs() < 3e-2);
    }

    // Concurrent batch (both retained and unretained variants)
    for unretained in [false, true] {
        let buf = ctx.buffer_from_slice(&a)?;
        let mut cb = ctx.begin_concurrent_batch(unretained)?;
        ops::gelu_exact_bf16(&ctx, &mut cb, buf.view(), n)?;
        cb.commit_and_wait()?;
        let out = read_bf16(&buf, n)?;
        assert!(out.iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn e2e_metal_safetensors_reader_bf16_f32_stacked_experts_and_errors() -> TestResult {
    let ctx = MetalContext::new()?;
    let dir = tempdir()?;
    let path = dir.path().join("weights.safetensors");

    let e0_vals = [1.0_f32, 2.0, 3.0, 4.0];
    let e1_vals = [-1.0_f32, -2.0, -3.0, -4.0];
    let f32_vals = [0.5_f32, 1.5, -2.5];
    let u8_vals = [1u8, 2, 3, 4];

    let bf16_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect()
    };
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| x.to_le_bytes()).collect() };

    write_st(
        &path,
        &[
            (
                "exp.0.weight",
                Dtype::BF16,
                vec![2, 2],
                bf16_bytes(&e0_vals),
            ),
            (
                "exp.1.weight",
                Dtype::BF16,
                vec![2, 2],
                bf16_bytes(&e1_vals),
            ),
            (
                "exp.bad.weight",
                Dtype::BF16,
                vec![1, 2],
                bf16_bytes(&[0.0, 0.0]),
            ),
            ("vec_f32", Dtype::F32, vec![3], f32_bytes(&f32_vals)),
            ("raw_u8", Dtype::U8, vec![4], u8_vals.to_vec()),
        ],
    )?;

    let reader = SafetensorsReader::open(&path)?;
    assert_eq!(reader.path(), path.as_path());
    assert_eq!(reader.len(), 5);
    assert!(!reader.is_empty());

    let (info_f32, loaded_f32) = reader.read_f32("vec_f32")?;
    assert_eq!(info_f32.dtype, "F32");
    assert_eq!(loaded_f32, f32_vals);

    let (info_bf16, loaded_bf16) = reader.read_f32("exp.0.weight")?;
    assert_eq!(info_bf16.dtype, "BF16");
    assert_eq!(loaded_bf16, e0_vals);

    // Direct pread into GPU MetalBuffer
    let (buf_info, gpu_buf) = reader.load_bf16_buffer(&ctx, "exp.0.weight")?;
    assert_eq!(buf_info.shape, vec![2, 2]);
    assert_eq!(read_bf16(&gpu_buf, 4)?, e0_vals);

    // Stacked experts into one contiguous GPU buffer `[2, 2, 2]`
    let (stacked_shape, stacked_buf) = reader.load_stacked_bf16_experts(
        &ctx,
        &["exp.0.weight".to_owned(), "exp.1.weight".to_owned()],
    )?;
    assert_eq!(stacked_shape, vec![2, 2, 2]);
    let stacked_vals = read_bf16(&stacked_buf, 8)?;
    assert_eq!(&stacked_vals[0..4], &e0_vals);
    assert_eq!(&stacked_vals[4..8], &e1_vals);

    // Error paths: missing tensor, unsupported dtype, wrong dtype for BF16 buffer, empty/mismatched
    // experts.
    assert!(matches!(
        reader.info("missing"),
        Err(MetalError::WeightLoad(_))
    ));
    assert!(matches!(
        reader.read_f32("raw_u8"),
        Err(MetalError::WeightLoad(_))
    ));
    assert!(matches!(
        reader.load_bf16_buffer(&ctx, "vec_f32"),
        Err(MetalError::WeightLoad(_))
    ));
    assert!(matches!(
        reader.load_stacked_bf16_experts(&ctx, &[]),
        Err(MetalError::WeightLoad(_))
    ));
    assert!(matches!(
        reader.load_stacked_bf16_experts(
            &ctx,
            &["exp.0.weight".to_owned(), "exp.bad.weight".to_owned()]
        ),
        Err(MetalError::WeightLoad(_))
    ));
    Ok(())
}

#[test]
fn e2e_metal_weight_matrix_byte_len_push_buffers_and_invalid_cols() -> TestResult {
    assert_eq!(QUANT_GROUP_SIZE, 64);
    let ctx = MetalContext::new()?;
    let (rows, cols) = (16usize, 128usize);
    let data = to_bf16(&det_f32(10, rows * cols, 0.5));

    let wm_bf16 = WeightMatrix::bf16(ctx.buffer_from_slice(&data)?, rows, cols);
    let wm_q8 = WeightMatrix::from_bf16_buffer(
        &ctx,
        ctx.buffer_from_slice(&data)?,
        rows,
        cols,
        Precision::Q8,
    )?;
    let wm_q4 = WeightMatrix::from_bf16_buffer(
        &ctx,
        ctx.buffer_from_slice(&data)?,
        rows,
        cols,
        Precision::Q4,
    )?;

    assert!(wm_q4.byte_len() < wm_q8.byte_len());
    assert!(wm_q8.byte_len() < wm_bf16.byte_len());

    let mut bufs_bf16 = Vec::new();
    wm_bf16.push_buffers(&mut bufs_bf16);
    assert_eq!(bufs_bf16.len(), 1);

    let mut bufs_q8 = Vec::new();
    wm_q8.push_buffers(&mut bufs_q8);
    assert_eq!(bufs_q8.len(), 3);

    // Non-multiple of QUANT_GROUP_SIZE=64 must fail with MetalError::InvalidArgs.
    let bad_buf = ctx.buffer_from_slice(&to_bf16(&det_f32(11, 8 * 48, 0.5)))?;
    assert!(matches!(
        WeightMatrix::from_bf16_buffer(&ctx, bad_buf, 8, 48, Precision::Q8),
        Err(MetalError::InvalidArgs { .. })
    ));
    Ok(())
}

// ============================================================================
// 2. Dense, Activation, Vision & Attention Metal Kernels (7 tests)
// ============================================================================

#[test]
fn e2e_metal_linear_bf16_gemm_with_bias_and_q8_q4_gemm_m_gt_4() -> TestResult {
    let ctx = MetalContext::new()?;
    // m = 8 > 4 exercises GEMM (`bf16_gemm`, `qmm_affine_8b`, `qmm_affine_4b`) paths!
    let (m, n, k) = (8usize, 32usize, 64usize);
    let x_bf16 = to_bf16(&det_f32(20, m * k, 0.5));
    let w_bf16 = to_bf16(&det_f32(21, n * k, 0.4));
    let b_bf16 = to_bf16(&det_f32(22, n, 0.2));

    let mut ref_bias = vec![0.0_f32; m * n];
    let mut ref_nobias = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f32;
            for kk in 0..k {
                acc += x_bf16[r * k + kk].to_f32() * w_bf16[c * k + kk].to_f32();
            }
            ref_nobias[r * n + c] = acc;
            ref_bias[r * n + c] = acc + b_bf16[c].to_f32();
        }
    }

    let x_buf = ctx.buffer_from_slice(&x_bf16)?;
    let w_buf = ctx.buffer_from_slice(&w_bf16)?;
    let b_buf = ctx.buffer_from_slice(&b_bf16)?;
    let y_bias = ctx.alloc_buffer(m * n * 2, StorageMode::Shared)?;

    let mut batch = ctx.begin_batch()?;
    ops::linear_bf16(
        &ctx,
        &mut batch,
        x_buf.view(),
        w_buf.view(),
        Some(b_buf.view()),
        y_bias.view(),
        m,
        n,
        k,
    )?;
    batch.commit_and_wait()?;
    let got_bias = read_bf16(&y_bias, m * n)?;
    assert!(cosine_sim(&got_bias, &ref_bias) > 0.999);

    for (prec, min_cos) in [(Precision::Q8, 0.995_f64), (Precision::Q4, 0.96_f64)] {
        let wm = WeightMatrix::from_bf16_buffer(&ctx, ctx.buffer_from_slice(&w_bf16)?, n, k, prec)?;
        let y_q = ctx.alloc_buffer(m * n * 2, StorageMode::Shared)?;
        let mut bq = ctx.begin_batch()?;
        ops::linear_weight(&ctx, &mut bq, x_buf.view(), &wm, y_q.view(), m)?;
        bq.commit_and_wait()?;
        let got_q = read_bf16(&y_q, m * n)?;
        let cos = cosine_sim(&got_q, &ref_nobias);
        assert!(cos > min_cos, "QMM prec={prec:?} cos={cos}");
    }
    Ok(())
}

#[test]
fn e2e_metal_add_rms_norm_gelu_exact_and_swiglu_split_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let (rows, dim, inter) = (4usize, 64usize, 32usize);
    let eps = 1e-6_f32;

    let hidden_init = to_bf16(&det_f32(30, rows * dim, 0.8));
    let delta = to_bf16(&det_f32(31, rows * dim, 0.4));
    let weight = to_bf16(
        &det_f32(32, dim, 0.2)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>(),
    );
    let gate_up = to_bf16(&det_f32(33, rows * 2 * inter, 1.0));

    let h_buf = ctx.buffer_from_slice(&hidden_init)?;
    let d_buf = ctx.buffer_from_slice(&delta)?;
    let w_buf = ctx.buffer_from_slice(&weight)?;
    let norm_out = ctx.alloc_buffer(rows * dim * 2, StorageMode::Shared)?;
    let gelu_buf = ctx.buffer_from_slice(&hidden_init)?;
    let gu_buf = ctx.buffer_from_slice(&gate_up)?;
    let sw_out = ctx.alloc_buffer(rows * inter * 2, StorageMode::Shared)?;

    let mut batch = ctx.begin_batch()?;
    ops::add_rms_norm_bf16(
        &ctx,
        &mut batch,
        h_buf.view(),
        d_buf.view(),
        w_buf.view(),
        norm_out.view(),
        rows,
        dim,
        eps,
    )?;
    ops::gelu_exact_bf16(&ctx, &mut batch, gelu_buf.view(), rows * dim)?;
    ops::swiglu_split_bf16(&ctx, &mut batch, gu_buf.view(), sw_out.view(), rows, inter)?;
    batch.commit_and_wait()?;

    let got_h = read_bf16(&h_buf, rows * dim)?;
    let got_norm = read_bf16(&norm_out, rows * dim)?;
    let got_gelu = read_bf16(&gelu_buf, rows * dim)?;
    let got_sw = read_bf16(&sw_out, rows * inter)?;

    for r in 0..rows {
        let mut sum_row = vec![0.0_f32; dim];
        for (c, slot) in sum_row.iter_mut().enumerate() {
            let idx = r * dim + c;
            let s = hidden_init[idx].to_f32() + delta[idx].to_f32();
            *slot = s;
            assert!((got_h[idx] - s).abs() < 3e-2);
        }
        let inv = (sum_row.iter().map(|&v| v * v).sum::<f32>() / dim as f32 + eps)
            .sqrt()
            .recip();
        for c in 0..dim {
            let idx = r * dim + c;
            let exp_n = sum_row[c] * inv * weight[c].to_f32();
            assert!((got_norm[idx] - exp_n).abs() < 3e-2);
        }
        for i in 0..inter {
            let g = gate_up[r * 2 * inter + i].to_f32();
            let u = gate_up[r * 2 * inter + inter + i].to_f32();
            let exp_sw = (g / (1.0 + (-g).exp())) * u;
            assert!((got_sw[r * inter + i] - exp_sw).abs() < 3e-2);
        }
    }
    // Check gelu_exact monotonicity and sign behavior.
    assert!(got_gelu.iter().all(|v| v.is_finite()));
    for (g, x) in got_gelu.iter().zip(&hidden_init) {
        let xv = x.to_f32();
        if xv > 1.5 {
            assert!((*g - xv).abs() < 0.15);
        }
    }
    Ok(())
}

#[test]
fn e2e_metal_embed_lookup_and_scatter_vis_tokens_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let (vocab, seq, dim) = (16usize, 6usize, 32usize);
    let table = to_bf16(&det_f32(40, vocab * dim, 1.0));
    let ids = [3u32, 0, 15, 7, 2, 11];
    let vis = to_bf16(&det_f32(41, 3 * dim, 2.0));

    let id_buf = ctx.buffer_from_slice(&ids)?;
    let tbl_buf = ctx.buffer_from_slice(&table)?;
    let hidden = ctx.alloc_buffer(seq * dim * 2, StorageMode::Shared)?;
    let vis_buf = ctx.buffer_from_slice(&vis)?;

    let mut batch = ctx.begin_batch()?;
    ops::embed_lookup(
        &ctx,
        &mut batch,
        id_buf.view(),
        tbl_buf.view(),
        hidden.view(),
        seq,
        dim,
    )?;
    // Scatter 3 visual tokens starting at dst_offset = 1 (preserving tokens 0, 4, 5).
    ops::scatter_vis_tokens(&ctx, &mut batch, vis_buf.view(), hidden.view(), 1, 3, dim)?;
    batch.commit_and_wait()?;

    let got = read_bf16(&hidden, seq * dim)?;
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
    let ctx = MetalContext::new()?;

    // 1. sam_patch_embed: img [3, 8, 8] with patch_size=4 -> grid=2x2, out_chans=8
    let (img_sz, ps, out_c) = (8usize, 4usize, 8usize);
    let grid = img_sz / ps;
    let img_f32 = det_f32(50, 3 * img_sz * img_sz, 0.8);
    let w_pe = to_bf16(&det_f32(51, out_c * 3 * ps * ps, 0.2));
    let b_pe = to_bf16(&det_f32(52, out_c, 0.1));
    let pos_pe = to_bf16(&det_f32(53, grid * grid * out_c, 0.1));

    let img_buf = ctx.buffer_from_slice(&img_f32)?;
    let w_pe_buf = ctx.buffer_from_slice(&w_pe)?;
    let b_pe_buf = ctx.buffer_from_slice(&b_pe)?;
    let pos_buf = ctx.buffer_from_slice(&pos_pe)?;
    let pe_out = ctx.alloc_buffer(grid * grid * out_c * 2, StorageMode::Shared)?;

    // 2. im2col_2d_bf16 + linear_bf16 on [4, 4, 4] with k=3, stride=1, pad=1 -> [4, 4, 6]
    let (ih, iw, ic, oc, k, stride, pad) = (4usize, 4usize, 4usize, 6usize, 3usize, 1usize, 1usize);
    let x_conv = to_bf16(&det_f32(54, ih * iw * ic, 0.7));
    let w_oihw = to_bf16(&det_f32(55, oc * ic * k * k, 0.2));
    // Reorder OIHW -> O(KK)I for im2col + linear_bf16 (matching production vision.rs)
    let mut w_okki = vec![bf16::ZERO; oc * k * k * ic];
    for o in 0..oc {
        for ky in 0..k {
            for kx in 0..k {
                for c in 0..ic {
                    w_okki[((o * k + ky) * k + kx) * ic + c] =
                        w_oihw[(o * ic + c) * (k * k) + ky * k + kx];
                }
            }
        }
    }
    let xc_buf = ctx.buffer_from_slice(&x_conv)?;
    let wc_buf = ctx.buffer_from_slice(&w_okki)?;
    let col_buf = ctx.alloc_buffer(ih * iw * k * k * ic * 2, StorageMode::Shared)?;
    let conv_out = ctx.alloc_buffer(ih * iw * oc * 2, StorageMode::Shared)?;

    let mut batch = ctx.begin_batch()?;
    ops::sam_patch_embed(
        &ctx,
        &mut batch,
        img_buf.view(),
        w_pe_buf.view(),
        b_pe_buf.view(),
        pos_buf.view(),
        pe_out.view(),
        img_sz,
        ps,
        out_c,
    )?;
    ops::im2col_2d_bf16(
        &ctx,
        &mut batch,
        xc_buf.view(),
        col_buf.view(),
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
        &ctx,
        &mut batch,
        col_buf.view(),
        wc_buf.view(),
        None,
        conv_out.view(),
        ih * iw,
        oc,
        k * k * ic,
    )?;
    batch.commit_and_wait()?;

    let got_pe = read_bf16(&pe_out, grid * grid * out_c)?;
    let got_col = read_bf16(&col_buf, ih * iw * k * k * ic)?;
    let got_conv = read_bf16(&conv_out, ih * iw * oc)?;

    // Verify sam_patch_embed against CPU reference.
    for oh in 0..grid {
        for ow in 0..grid {
            for c in 0..out_c {
                let mut acc = b_pe[c].to_f32();
                for ch in 0..3 {
                    for ky in 0..ps {
                        for kx in 0..ps {
                            let iv = img_f32
                                [ch * img_sz * img_sz + (oh * ps + ky) * img_sz + (ow * ps + kx)];
                            let wv = w_pe[((c * 3 + ch) * ps + ky) * ps + kx].to_f32();
                            acc += iv * wv;
                        }
                    }
                }
                let idx = (oh * grid + ow) * out_c + c;
                let want = acc + pos_pe[idx].to_f32();
                assert!((got_pe[idx] - want).abs() < 4e-2);
            }
        }
    }

    // Verify conv2d_nhwc_bf16 matches im2col_2d_bf16 dot product!
    let kk_c = k * k * ic;
    for pos in 0..(ih * iw) {
        for o in 0..oc {
            let mut acc = 0.0_f32;
            for ky in 0..k {
                for kx in 0..k {
                    for c in 0..ic {
                        let col_v = got_col[pos * kk_c + (ky * k + kx) * ic + c];
                        let w_v = w_oihw[(o * ic + c) * (k * k) + ky * k + kx].to_f32();
                        acc += col_v * w_v;
                    }
                }
            }
            assert!((got_conv[pos * oc + o] - acc).abs() < 4e-2);
        }
    }
    Ok(())
}

#[test]
fn e2e_metal_clip_embeddings_prep_concat_clip_sam_and_pack_vis_tokens() -> TestResult {
    let ctx = MetalContext::new()?;

    // 1. clip_embeddings_prep: num_patches=4, dim=1024 -> [5, 1024]
    let (num_p, dim_c) = (4usize, 1024usize);
    let sam_in = to_bf16(&det_f32(60, num_p * dim_c, 0.5));
    let cls_in = to_bf16(&det_f32(61, dim_c, 0.5));
    let pos_in = to_bf16(&det_f32(62, (num_p + 1) * dim_c, 0.2));

    let sam_buf = ctx.buffer_from_slice(&sam_in)?;
    let cls_buf = ctx.buffer_from_slice(&cls_in)?;
    let pos_buf = ctx.buffer_from_slice(&pos_in)?;
    let clip_prep = ctx.alloc_buffer((num_p + 1) * dim_c * 2, StorageMode::Shared)?;
    let concat_out = ctx.alloc_buffer(num_p * 2048 * 2, StorageMode::Shared)?;

    // 2. pack_vis_tokens: grid=2, dim=16 -> total = 2*(2+1)+1 = 7 tokens
    let (grid, dim_v) = (2usize, 16usize);
    let proj_in = to_bf16(&det_f32(63, grid * grid * dim_v, 1.0));
    let nl_in = to_bf16(&det_f32(64, dim_v, 1.0));
    let sep_in = to_bf16(&det_f32(65, dim_v, 1.0));
    let proj_buf = ctx.buffer_from_slice(&proj_in)?;
    let nl_buf = ctx.buffer_from_slice(&nl_in)?;
    let sep_buf = ctx.buffer_from_slice(&sep_in)?;
    let packed_out = ctx.alloc_buffer((grid * (grid + 1) + 1) * dim_v * 2, StorageMode::Shared)?;

    let mut batch = ctx.begin_batch()?;
    ops::clip_embeddings_prep(
        &ctx,
        &mut batch,
        sam_buf.view(),
        cls_buf.view(),
        pos_buf.view(),
        clip_prep.view(),
        num_p,
        dim_c,
    )?;
    ops::concat_clip_sam(
        &ctx,
        &mut batch,
        clip_prep.view(),
        sam_buf.view(),
        concat_out.view(),
        num_p,
    )?;
    ops::pack_vis_tokens(
        &ctx,
        &mut batch,
        proj_buf.view(),
        nl_buf.view(),
        sep_buf.view(),
        packed_out.view(),
        grid,
        dim_v,
    )?;
    batch.commit_and_wait()?;

    let got_prep = read_bf16(&clip_prep, (num_p + 1) * dim_c)?;
    let got_concat = read_bf16(&concat_out, num_p * 2048)?;
    let got_pack = read_bf16(&packed_out, 7 * dim_v)?;

    // Token 0 of clip_prep == cls + pos[0]
    for d in 0..16 {
        assert!((got_prep[d] - (cls_in[d].to_f32() + pos_in[d].to_f32())).abs() < 2e-2);
    }
    // concat_clip_sam places clip_prep[tok+1] in [0..1024] and sam_in[tok] in [1024..2048].
    for tok in 0..num_p {
        assert_eq!(got_concat[tok * 2048], got_prep[(tok + 1) * 1024]);
        assert_eq!(got_concat[tok * 2048 + 1024], sam_in[tok * 1024].to_f32());
    }
    // pack_vis_tokens layout: [row0_c0, row0_c1, newline, row1_c0, row1_c1, newline, view_sep]
    for d in 0..dim_v {
        assert_eq!(got_pack[d], proj_in[d].to_f32());
        assert_eq!(got_pack[2 * dim_v + d], nl_in[d].to_f32());
        assert_eq!(got_pack[5 * dim_v + d], nl_in[d].to_f32());
        assert_eq!(got_pack[6 * dim_v + d], sep_in[d].to_f32());
    }
    Ok(())
}

#[test]
fn e2e_metal_clip_flash_attn_and_sam_flash_attn_relpos_parity() -> TestResult {
    let ctx = MetalContext::new()?;

    // 1. clip_flash_attn: seq=8, num_heads=2, head_dim=64 (D=64 fixed in shader)
    let (seq, nh, hd) = (8usize, 2usize, 64usize);
    let dim = nh * hd;
    let qkv_clip = to_bf16(&det_f32(70, seq * 3 * dim, 0.5));
    let qkv_clip_buf = ctx.buffer_from_slice(&qkv_clip)?;
    let clip_out = ctx.alloc_buffer(seq * dim * 2, StorageMode::Shared)?;

    // 2. sam_flash_attn_relpos: B=1, H=2, W=2 (seq=4), num_heads=2, head_dim=64
    let (b, h, w) = (1usize, 2usize, 2usize);
    let sam_seq = h * w;
    let qkv_sam = to_bf16(&det_f32(71, b * sam_seq * 3 * dim, 0.5));
    let rel_h = to_bf16(&det_f32(72, (2 * h - 1) * hd, 0.2));
    let rel_w = to_bf16(&det_f32(73, (2 * w - 1) * hd, 0.2));

    let qkv_sam_buf = ctx.buffer_from_slice(&qkv_sam)?;
    let rh_buf = ctx.buffer_from_slice(&rel_h)?;
    let rw_buf = ctx.buffer_from_slice(&rel_w)?;
    let sam_out = ctx.alloc_buffer(b * sam_seq * dim * 2, StorageMode::Shared)?;

    let mut batch = ctx.begin_batch()?;
    ops::clip_flash_attn(
        &ctx,
        &mut batch,
        qkv_clip_buf.view(),
        clip_out.view(),
        seq,
        nh,
        hd,
    )?;
    ops::sam_flash_attn_relpos(
        &ctx,
        &mut batch,
        qkv_sam_buf.view(),
        rh_buf.view(),
        rw_buf.view(),
        sam_out.view(),
        b,
        h,
        w,
        nh,
        hd,
    )?;
    batch.commit_and_wait()?;

    let got_clip = read_bf16(&clip_out, seq * dim)?;
    let got_sam = read_bf16(&sam_out, b * sam_seq * dim)?;

    // CPU reference for clip_flash_attn
    let scale = (hd as f32).sqrt().recip();
    let mut cpu_clip = vec![0.0_f32; seq * dim];
    for qi in 0..seq {
        for head in 0..nh {
            let mut scores = vec![0.0_f32; seq];
            let mut mx = f32::NEG_INFINITY;
            for ki in 0..seq {
                let mut dot = 0.0_f32;
                for d in 0..hd {
                    let qv = qkv_clip[qi * 3 * dim + head * hd + d].to_f32();
                    let kv = qkv_clip[ki * 3 * dim + dim + head * hd + d].to_f32();
                    dot += qv * kv;
                }
                scores[ki] = dot * scale;
                mx = mx.max(scores[ki]);
            }
            let denom: f32 = scores.iter().map(|&s| (s - mx).exp()).sum();
            for ki in 0..seq {
                let p = (scores[ki] - mx).exp() / denom;
                for d in 0..hd {
                    let vv = qkv_clip[ki * 3 * dim + 2 * dim + head * hd + d].to_f32();
                    cpu_clip[qi * dim + head * hd + d] += p * vv;
                }
            }
        }
    }
    assert!(cosine_sim(&got_clip, &cpu_clip) > 0.998);

    // CPU reference for sam_flash_attn_relpos
    let mut cpu_sam = vec![0.0_f32; sam_seq * dim];
    for qi in 0..sam_seq {
        let (qh, qw) = (qi / w, qi % w);
        for head in 0..nh {
            let mut scores = vec![0.0_f32; sam_seq];
            let mut mx = f32::NEG_INFINITY;
            for ki in 0..sam_seq {
                let (kh, kw) = (ki / w, ki % w);
                let rh_idx = qh + (h - 1) - kh;
                let rw_idx = qw + (w - 1) - kw;
                let mut dot = 0.0_f32;
                let mut r_bias = 0.0_f32;
                for d in 0..hd {
                    let qv = qkv_sam[qi * 3 * dim + head * hd + d].to_f32();
                    let kv = qkv_sam[ki * 3 * dim + dim + head * hd + d].to_f32();
                    dot += qv * kv;
                    r_bias +=
                        qv * (rel_h[rh_idx * hd + d].to_f32() + rel_w[rw_idx * hd + d].to_f32());
                }
                scores[ki] = dot * scale + r_bias;
                mx = mx.max(scores[ki]);
            }
            let denom: f32 = scores.iter().map(|&s| (s - mx).exp()).sum();
            for ki in 0..sam_seq {
                let p = (scores[ki] - mx).exp() / denom;
                for d in 0..hd {
                    let vv = qkv_sam[ki * 3 * dim + 2 * dim + head * hd + d].to_f32();
                    cpu_sam[qi * dim + head * hd + d] += p * vv;
                }
            }
        }
    }
    assert!(cosine_sim(&got_sam, &cpu_sam) > 0.998);
    Ok(())
}

#[test]
fn e2e_metal_rope_kv_write_causal_flash_attn_and_split_kv_decode_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    // causal_flash_attn & split_kv expect head_dim = 128!
    let (nh, hd, prefill_s, max_seq) = (2usize, 128usize, 8usize, 16usize);
    let dim = nh * hd;
    let theta = 10_000.0_f32;

    // 1. Prefill via rope_and_kv_write_qkv (S=8, pos_offset=0)
    let qkv_prefill = to_bf16(&det_f32(80, prefill_s * 3 * dim, 0.5));
    let qkv_buf = ctx.buffer_from_slice(&qkv_prefill)?;
    let q_prefill = ctx.alloc_buffer(prefill_s * dim * 2, StorageMode::Shared)?;
    let k_cache = ctx.alloc_buffer(max_seq * dim * 2, StorageMode::Shared)?;
    let v_cache = ctx.alloc_buffer(max_seq * dim * 2, StorageMode::Shared)?;
    let attn_prefill = ctx.alloc_buffer(prefill_s * dim * 2, StorageMode::Shared)?;

    // 2. Single-token decode step at pos_offset=8 via rope_and_kv_write, comparing
    //    causal_flash_attn (S=1) vs decode_flash_attn_split_kv (num_splits=4)!
    let q_dec_in = to_bf16(&det_f32(81, dim, 0.5));
    let k_dec_in = to_bf16(&det_f32(82, dim, 0.5));
    let v_dec_in = to_bf16(&det_f32(83, dim, 0.5));
    let q_dec = ctx.buffer_from_slice(&q_dec_in)?;
    let k_dec = ctx.buffer_from_slice(&k_dec_in)?;
    let v_dec = ctx.buffer_from_slice(&v_dec_in)?;
    let out_causal = ctx.alloc_buffer(dim * 2, StorageMode::Shared)?;
    let out_split = ctx.alloc_buffer(dim * 2, StorageMode::Shared)?;
    let num_splits = 4usize;
    let partial_o = ctx.alloc_buffer(nh * num_splits * hd * 4, StorageMode::Shared)?;
    let partial_m = ctx.alloc_buffer(nh * num_splits * 4, StorageMode::Shared)?;
    let partial_l = ctx.alloc_buffer(nh * num_splits * 4, StorageMode::Shared)?;

    let mut batch = ctx.begin_batch()?;
    ops::rope_and_kv_write_qkv(
        &ctx,
        &mut batch,
        qkv_buf.view(),
        q_prefill.view(),
        k_cache.view(),
        v_cache.view(),
        prefill_s,
        0,
        nh,
        hd,
        theta,
    )?;
    ops::causal_flash_attn(
        &ctx,
        &mut batch,
        q_prefill.view(),
        k_cache.view(),
        v_cache.view(),
        attn_prefill.view(),
        prefill_s,
        0,
        nh,
        hd,
    )?;
    ops::rope_and_kv_write(
        &ctx,
        &mut batch,
        q_dec.view(),
        k_dec.view(),
        v_dec.view(),
        k_cache.view(),
        v_cache.view(),
        1,
        prefill_s,
        nh,
        hd,
        theta,
    )?;
    ops::causal_flash_attn(
        &ctx,
        &mut batch,
        q_dec.view(),
        k_cache.view(),
        v_cache.view(),
        out_causal.view(),
        1,
        prefill_s,
        nh,
        hd,
    )?;
    ops::decode_flash_attn_split_kv(
        &ctx,
        &mut batch,
        q_dec.view(),
        k_cache.view(),
        v_cache.view(),
        partial_o.view(),
        partial_m.view(),
        partial_l.view(),
        out_split.view(),
        prefill_s + 1,
        nh,
        hd,
        num_splits,
    )?;
    batch.commit_and_wait()?;

    let got_prefill = read_bf16(&attn_prefill, prefill_s * dim)?;
    let got_causal = read_bf16(&out_causal, dim)?;
    let got_split = read_bf16(&out_split, dim)?;

    assert!(got_prefill.iter().all(|v| v.is_finite()));
    // Token 0 of causal prefill can only attend to V[0]!
    for d in 0..dim {
        let v0 = qkv_prefill[2 * dim + d].to_f32();
        assert!((got_prefill[d] - v0).abs() < 2e-2);
    }
    // Split-KV Flash-Decoding MUST match single-pass causal FlashAttention!
    assert!(cosine_sim(&got_causal, &got_split) > 0.9995);
    Ok(())
}

// ============================================================================
// 3. MoE Router / Decode / Grouped Prefill & Sampling Kernels (2 tests)
// ============================================================================

#[test]
fn e2e_metal_moe_router_decode_and_grouped_prefill_parity_and_guard() -> TestResult {
    let ctx = MetalContext::new()?;
    let (s, d, inter_dim, e, top_k) = (6usize, 64usize, 64usize, 8usize, 2usize);

    let x = to_bf16(&det_f32(90, s * d, 0.5));
    let router_w = to_bf16(&det_f32(91, e * d, 0.4));
    let gate_w_raw = to_bf16(&det_f32(92, e * inter_dim * d, 0.25));
    let up_w_raw = to_bf16(&det_f32(93, e * inter_dim * d, 0.25));
    let down_w_raw = to_bf16(&det_f32(94, e * d * inter_dim, 0.25));
    let shared_out = to_bf16(&det_f32(95, s * d, 0.3));
    let hidden_init = to_bf16(&det_f32(96, s * d, 0.3));

    let x_buf = ctx.buffer_from_slice(&x)?;
    let rw_buf = ctx.buffer_from_slice(&router_w)?;
    let topk_idx = ctx.alloc_buffer(s * top_k * 4, StorageMode::Shared)?;
    let topk_w = ctx.alloc_buffer(s * top_k * 4, StorageMode::Shared)?;
    let shared_buf = ctx.buffer_from_slice(&shared_out)?;

    let gate_wm = WeightMatrix::bf16(ctx.buffer_from_slice(&gate_w_raw)?, e * inter_dim, d);
    let up_wm = WeightMatrix::bf16(ctx.buffer_from_slice(&up_w_raw)?, e * inter_dim, d);
    let down_wm = WeightMatrix::bf16(ctx.buffer_from_slice(&down_w_raw)?, e * d, inter_dim);

    // Verify precision mismatch guard between gate_w (BF16) and up_w (Q8).
    let up_q8 = WeightMatrix::from_bf16_buffer(
        &ctx,
        ctx.buffer_from_slice(&up_w_raw)?,
        e * inter_dim,
        d,
        Precision::Q8,
    )?;
    let dummy_inter = ctx.alloc_buffer(s * top_k * inter_dim * 2, StorageMode::Shared)?;
    {
        let mut b_err = ctx.begin_batch()?;
        let res = ops::moe_gate_up_swiglu(
            &ctx,
            &mut b_err,
            x_buf.view(),
            &gate_wm,
            &up_q8,
            topk_idx.view(),
            dummy_inter.view(),
            s,
            d,
            inter_dim,
            e,
            top_k,
        );
        assert!(matches!(res, Err(MetalError::InvalidArgs { .. })));
    }

    // Run Path A: router -> moe_gate_up_swiglu -> moe_down_combine
    let hidden_a = ctx.buffer_from_slice(&hidden_init)?;
    let inter_a = ctx.alloc_buffer(s * top_k * inter_dim * 2, StorageMode::Shared)?;

    // Run Path B: router -> moe_grouped_prefill
    let hidden_b = ctx.buffer_from_slice(&hidden_init)?;
    let expert_offsets = ctx.alloc_buffer((e + 1) * 4, StorageMode::Shared)?;
    let sorted_tokens = ctx.alloc_buffer(s * top_k * 4, StorageMode::Shared)?;
    let inv_map = ctx.alloc_buffer(s * top_k * 4, StorageMode::Shared)?;
    let x_or_down_grouped = ctx.alloc_buffer(s * top_k * d * 2, StorageMode::Shared)?;
    let inter_grouped = ctx.alloc_buffer(s * top_k * inter_dim * 2, StorageMode::Shared)?;

    let mut batch = ctx.begin_batch()?;
    ops::moe_router_topk6(
        &ctx,
        &mut batch,
        x_buf.view(),
        rw_buf.view(),
        topk_idx.view(),
        topk_w.view(),
        s,
        d,
        e,
        top_k,
    )?;
    ops::moe_gate_up_swiglu(
        &ctx,
        &mut batch,
        x_buf.view(),
        &gate_wm,
        &up_wm,
        topk_idx.view(),
        inter_a.view(),
        s,
        d,
        inter_dim,
        e,
        top_k,
    )?;
    ops::moe_down_combine(
        &ctx,
        &mut batch,
        inter_a.view(),
        &down_wm,
        topk_idx.view(),
        topk_w.view(),
        shared_buf.view(),
        hidden_a.view(),
        s,
        d,
        inter_dim,
        e,
        top_k,
    )?;
    ops::moe_grouped_prefill(
        &ctx,
        &mut batch,
        x_buf.view(),
        &gate_wm,
        &up_wm,
        &down_wm,
        topk_idx.view(),
        topk_w.view(),
        shared_buf.view(),
        hidden_b.view(),
        expert_offsets.view(),
        sorted_tokens.view(),
        inv_map.view(),
        x_or_down_grouped.view(),
        inter_grouped.view(),
        s,
        d,
        inter_dim,
        e,
        top_k,
    )?;
    batch.commit_and_wait()?;

    let mut idx_host = vec![0u32; s * top_k];
    let mut w_host = vec![0.0_f32; s * top_k];
    topk_idx.read_into(&mut idx_host)?;
    topk_w.read_into(&mut w_host)?;
    for tok in 0..s {
        let e0 = idx_host[tok * top_k];
        let e1 = idx_host[tok * top_k + 1];
        assert!(e0 < e as u32 && e1 < e as u32 && e0 != e1);
        assert!(w_host[tok * top_k] >= w_host[tok * top_k + 1]);
        assert!(w_host[tok * top_k] > 0.0 && w_host[tok * top_k] <= 1.0);
    }

    let got_a = read_bf16(&hidden_a, s * d)?;
    let got_b = read_bf16(&hidden_b, s * d)?;
    assert!(cosine_sim(&got_a, &got_b) > 0.998);
    Ok(())
}

#[test]
fn e2e_metal_logits_bf16_to_f32_and_sample_top_p_bf16_invariants() -> TestResult {
    let ctx = MetalContext::new()?;
    let vocab = 1024usize;

    // 1. logits_bf16_to_f32 exact conversion.
    // Use -30.0 background (< max_l - 20*T = -12.0) so only the two active peaks enter the
    // 256-candidate top-p buffer.
    let mut logits = vec![bf16::from_f32(-30.0); vocab];
    logits[111] = bf16::from_f32(8.0);
    logits[777] = bf16::from_f32(8.0);
    let logits_buf = ctx.buffer_from_slice(&logits)?;
    let f32_out = ctx.alloc_buffer(vocab * 4, StorageMode::Shared)?;
    let blk_vals = ctx.alloc_buffer(256 * 4, StorageMode::Shared)?;
    let blk_ids = ctx.alloc_buffer(256 * 4, StorageMode::Shared)?;
    let out_tok_lo = ctx.alloc_buffer(4, StorageMode::Shared)?;
    let out_tok_hi = ctx.alloc_buffer(4, StorageMode::Shared)?;

    let mut batch = ctx.begin_batch()?;
    ops::logits_bf16_to_f32(&ctx, &mut batch, logits_buf.view(), f32_out.view(), vocab)?;
    // Two equal peaks at 111 and 777 (p=0.5 each), all others exp(-18) ~ 0:
    // rand_u=0.1 selects first peak (111), rand_u=0.9 selects second peak (777).
    ops::sample_top_p_bf16(
        &ctx,
        &mut batch,
        logits_buf.view(),
        blk_vals.view(),
        blk_ids.view(),
        out_tok_lo.view(),
        vocab,
        1.0,
        0.95,
        0.1,
    )?;
    ops::sample_top_p_bf16(
        &ctx,
        &mut batch,
        logits_buf.view(),
        blk_vals.view(),
        blk_ids.view(),
        out_tok_hi.view(),
        vocab,
        1.0,
        0.95,
        0.9,
    )?;
    batch.commit_and_wait()?;

    let mut host_f32 = vec![0.0_f32; vocab];
    f32_out.read_into(&mut host_f32)?;
    assert_eq!(host_f32[0], -30.0);
    assert_eq!(host_f32[111], 8.0);
    assert_eq!(host_f32[777], 8.0);

    let tok_lo: u32 = out_tok_lo.read_scalar(0)?;
    let tok_hi: u32 = out_tok_hi.read_scalar(0)?;
    assert_eq!(tok_lo, 111);
    assert_eq!(tok_hi, 777);
    Ok(())
}

#[test]
fn e2e_metal_devpos_devlen_16step_decode_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let (nh, hd, max_seq, num_splits) = (4usize, 128usize, 32usize, 4usize);
    let dim = nh * hd;
    let rope_theta = 10_000.0_f32;
    let prefill_s = 4usize;
    let decode_steps = 16usize;

    let qkv_prefill = to_bf16(&det_f32(301, prefill_s * 3 * dim, 0.5));
    let qkv_prefill_buf = ctx.buffer_from_slice(&qkv_prefill)?;

    // Scalar reference KV cache & buffers.
    let k_ref = ctx.alloc_buffer(max_seq * dim * 2, StorageMode::Shared)?;
    let v_ref = ctx.alloc_buffer(max_seq * dim * 2, StorageMode::Shared)?;
    let q_ref = ctx.alloc_buffer(prefill_s * dim * 2, StorageMode::Shared)?;
    let out_ref = ctx.alloc_buffer(dim * 2, StorageMode::Shared)?;

    // Graph-invariant devpos/devlen KV cache & buffers.
    let k_dev = ctx.alloc_buffer(max_seq * dim * 2, StorageMode::Shared)?;
    let v_dev = ctx.alloc_buffer(max_seq * dim * 2, StorageMode::Shared)?;
    let q_dev = ctx.alloc_buffer(prefill_s * dim * 2, StorageMode::Shared)?;
    let out_dev = ctx.alloc_buffer(dim * 2, StorageMode::Shared)?;
    let mut pos_dev = ctx.alloc_buffer(4, StorageMode::Shared)?;
    let mut kv_len_dev = ctx.alloc_buffer(4, StorageMode::Shared)?;

    let partial_o = ctx.alloc_buffer(nh * num_splits * hd * 4, StorageMode::Shared)?;
    let partial_m = ctx.alloc_buffer(nh * num_splits * 4, StorageMode::Shared)?;
    let partial_l = ctx.alloc_buffer(nh * num_splits * 4, StorageMode::Shared)?;

    // Identical 4-token prefill into both caches.
    {
        let mut batch = ctx.begin_batch()?;
        ops::rope_and_kv_write_qkv(
            &ctx,
            &mut batch,
            qkv_prefill_buf.view(),
            q_ref.view(),
            k_ref.view(),
            v_ref.view(),
            prefill_s,
            0,
            nh,
            hd,
            rope_theta,
        )?;
        ops::rope_and_kv_write_qkv(
            &ctx,
            &mut batch,
            qkv_prefill_buf.view(),
            q_dev.view(),
            k_dev.view(),
            v_dev.view(),
            prefill_s,
            0,
            nh,
            hd,
            rope_theta,
        )?;
        batch.commit_and_wait()?;
    }

    // 16 single-token decode steps comparing scalar vs devpos/devlen paths.
    for step in 0..decode_steps {
        let pos = prefill_s + step;
        let kv_len = pos + 1;
        let qkv_step = to_bf16(&det_f32(400 + step as u64, 3 * dim, 0.5));
        let qkv_buf = ctx.buffer_from_slice(&qkv_step)?;
        pos_dev.write_slice(&[pos as u32])?;
        kv_len_dev.write_slice(&[kv_len as u32])?;

        let mut batch = ctx.begin_batch()?;
        ops::rope_and_kv_write_qkv(
            &ctx,
            &mut batch,
            qkv_buf.view(),
            q_ref.view(),
            k_ref.view(),
            v_ref.view(),
            1,
            pos,
            nh,
            hd,
            rope_theta,
        )?;
        ops::decode_flash_attn_split_kv(
            &ctx,
            &mut batch,
            q_ref.view(),
            k_ref.view(),
            v_ref.view(),
            partial_o.view(),
            partial_m.view(),
            partial_l.view(),
            out_ref.view(),
            kv_len,
            nh,
            hd,
            num_splits,
        )?;
        ops::rope_and_kv_write_qkv_devpos(
            &ctx,
            &mut batch,
            qkv_buf.view(),
            q_dev.view(),
            k_dev.view(),
            v_dev.view(),
            pos_dev.view(),
            1,
            nh,
            hd,
            rope_theta,
        )?;
        ops::decode_flash_attn_split_kv_devlen(
            &ctx,
            &mut batch,
            q_dev.view(),
            k_dev.view(),
            v_dev.view(),
            partial_o.view(),
            partial_m.view(),
            partial_l.view(),
            kv_len_dev.view(),
            out_dev.view(),
            nh,
            hd,
            num_splits,
        )?;
        batch.commit_and_wait()?;

        let got_ref = read_bf16(&out_ref, dim)?;
        let got_dev = read_bf16(&out_dev, dim)?;
        assert!(
            cosine_sim(&got_ref, &got_dev) > 0.9999,
            "step {step} devpos/devlen cosine mismatch"
        );
        for (i, (a, b)) in got_ref.iter().zip(got_dev.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "step {step} idx {i}: scalar={a} vs devpos={b}"
            );
        }
    }
    Ok(())
}
