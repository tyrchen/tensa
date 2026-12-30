//! End-to-end Apple Metal kernel & loader parity tests for `voxcpm-metal-runtime`
//! (Domain D32 of VP-50).
//!
//! Exercises every compute kernel exposed by `MetalOps` and `AudioVaeOps`, plus `MetalContext`,
//! `ScratchArena`, `SafetensorsReader`, `LinearWeight`, and `EmbeddingWeight`, across prime/odd
//! dimensions against pure-Rust FP64/FP32 CPU references.

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::{path::Path, sync::Arc};

use half::{bf16, f16};
use tensa_voxcpm::metal_runtime::{
    AudioVaeOps, EmbeddingWeight, LinearWeight, LoraWeights, MetalContext, MetalError, MetalOps,
    MetalTier, SafetensorsReader, ScratchArena,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn det_f32(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = 0x517c_c1b7_2722_0a95_u64 ^ seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (((s >> 32) as u32) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn to_bf16(vals: &[f32]) -> Vec<bf16> {
    vals.iter().map(|&v| bf16::from_f32(v)).collect()
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_to_le_bytes(vals: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f16_to_le_bytes(vals: &[f16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_to_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i64_to_le_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Minimal pure-Rust `.safetensors` serializer supporting any dtype and shape.
fn write_safetensors(
    path: &Path,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) -> Result<(), std::io::Error> {
    let mut header = String::from("{");
    let mut data = Vec::new();
    for (idx, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        let shape_str = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[{start},\
             {end}]}}"
        ));
    }
    header.push('}');
    let hbytes = header.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + hbytes.len() + data.len());
    file_bytes.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hbytes);
    file_bytes.extend_from_slice(&data);
    std::fs::write(path, file_bytes)
}

/// Pack quantized unsigned integers into MLX `U32` little-endian bytes (`bits` in `{4, 8}`).
fn pack_mlx_affine_u32(rows: usize, cols: usize, bits: usize, seed: usize) -> (Vec<u8>, Vec<u8>) {
    let packed_bytes_per_row = (cols * bits) / 8;
    let mut packed = vec![0u8; rows * packed_bytes_per_row];
    let mut raw_q = vec![0u8; rows * cols];
    let mask = if bits == 8 { 0xFFu8 } else { 0x0Fu8 };
    for r in 0..rows {
        for c in 0..cols {
            let q = ((r.wrapping_mul(19) + c.wrapping_mul(37) + seed) as u8) & mask;
            raw_q[r * cols + c] = q;
            if bits == 8 {
                packed[r * packed_bytes_per_row + c] = q;
            } else if c % 2 == 0 {
                packed[r * packed_bytes_per_row + c / 2] |= q;
            } else {
                packed[r * packed_bytes_per_row + c / 2] |= q << 4;
            }
        }
    }
    (packed, raw_q)
}

// ============================================================================
// 1. Context, Residency, ScratchArena & Safetensors Loader (3 tests)
// ============================================================================

#[test]
fn e2e_metal_context_tiers_shared_residency_and_arena_lifecycle() -> TestResult {
    let ctx_default = MetalContext::new()?;
    let ctx_m3 = MetalContext::new_metal3()?;
    let ctx_m2 = MetalContext::new_metal2()?;

    assert_eq!(ctx_m3.tier(), MetalTier::Metal3);
    assert_eq!(ctx_m2.tier(), MetalTier::Metal2Compat);
    assert!(!ctx_default.tier().as_str().is_empty());
    assert!(!ctx_default.tier().to_string().is_empty());
    assert!(!MetalTier::Metal4Nax.as_str().is_empty());
    assert!(!MetalTier::Cuda.as_str().is_empty());

    let shared = ctx_default.shared_context();
    let ctx_from_shared = MetalContext::from_shared(shared)?;
    assert_eq!(ctx_from_shared.device_name(), ctx_default.device_name());

    let mut res = ctx_default.new_residency_set(8)?;
    let buf = ctx_default.alloc_buffer(4096)?;
    res.add_buffer(&buf);
    ctx_default.attach_residency_set(&mut res);
    assert!(res.total_bytes() >= 4096);
    ctx_default.detach_residency_set(&mut res);

    let arena = ScratchArena::new(&ctx_default, 16 * 1024)?;
    let m0 = arena.mark();
    let s1 = arena.alloc_slice(100)?;
    let s2 = arena.alloc_slice(200)?;
    assert!(s2.offset() >= s1.offset() + 100);
    arena.restore(m0);
    let s3 = arena.alloc_slice(100)?;
    assert_eq!(s3.offset(), s1.offset());
    Ok(())
}

#[test]
fn e2e_safetensors_reader_single_and_multishard_dtypes() -> TestResult {
    let dir = tempfile::tempdir()?;
    let shard1 = dir.path().join("s1.safetensors");
    let shard2 = dir.path().join("s2.safetensors");

    let bf_vals = to_bf16(&[1.5, -2.25, 0.5, 3.0]);
    let f32_vals = vec![0.25_f32, -0.75, 4.5];
    let f16_vals: Vec<f16> = [1.0_f32, -0.5, 2.0]
        .iter()
        .map(|&v| f16::from_f32(v))
        .collect();
    let i32_vals = vec![10_i32, -20, 30];
    let i64_vals = vec![100_i64, -200];
    let i64_overflow = vec![i64::MAX];
    let u32_bytes = 0x1234_5678_u32.to_le_bytes().to_vec();

    write_safetensors(
        &shard1,
        &[
            ("w_bf16", "BF16", vec![2, 2], bf16_to_le_bytes(&bf_vals)),
            ("w_f32", "F32", vec![3], f32_to_le_bytes(&f32_vals)),
            ("w_f16", "F16", vec![3], f16_to_le_bytes(&f16_vals)),
        ],
    )?;
    write_safetensors(
        &shard2,
        &[
            ("v_i32", "I32", vec![3], i32_to_le_bytes(&i32_vals)),
            ("v_i64", "I64", vec![2], i64_to_le_bytes(&i64_vals)),
            ("v_i64_big", "I64", vec![1], i64_to_le_bytes(&i64_overflow)),
            ("v_u32", "U32", vec![1], u32_bytes),
        ],
    )?;

    let reader = SafetensorsReader::open_files(&[shard1, shard2])?;
    assert_eq!(reader.len(), 7);
    assert!(!reader.is_empty());
    assert!(reader.contains("w_bf16"));
    assert!(reader.contains("v_i32"));
    assert!(!reader.contains("nonexistent"));
    assert_eq!(reader.keys().count(), 7);
    assert_eq!(
        reader.tensor_info("w_bf16").map(|i| i.shape.clone()),
        Some(vec![2, 2])
    );

    let ctx = MetalContext::new()?;
    let (b_bf, sh_bf) = reader.load_bf16_buffer("w_bf16", &ctx, None)?;
    assert_eq!(sh_bf, vec![2, 2]);
    assert_eq!(b_bf.read_vec::<bf16>(0, 4)?, bf_vals);

    let (b_from_f32, _) = reader.load_bf16_buffer("w_f32", &ctx, None)?;
    let got_bf: Vec<bf16> = b_from_f32.read_vec(0, 3)?;
    for (g, &e) in got_bf.iter().zip(&f32_vals) {
        assert!((g.to_f32() - e).abs() < 1e-2);
    }

    let (b_from_f16, _) = reader.load_bf16_buffer("w_f16", &ctx, None)?;
    let got_f16_bf: Vec<bf16> = b_from_f16.read_vec(0, 3)?;
    assert!((got_f16_bf[0].to_f32() - 1.0).abs() < 1e-2);

    let (f_from_bf, _) = reader.load_f32_buffer("w_bf16", &ctx, None)?;
    let got_f: Vec<f32> = f_from_bf.read_vec(0, 4)?;
    assert!((got_f[1] - (-2.25)).abs() < 1e-2);

    let (vec_f16, _) = reader.load_f32_vec("w_f16")?;
    assert!((vec_f16[2] - 2.0).abs() < 1e-3);

    assert_eq!(reader.load_i32_vec("v_i32")?.0, i32_vals);
    assert_eq!(reader.load_i32_vec("v_i64")?.0, vec![100, -200]);

    // Error paths: missing key, unsupported dtype, i64->i32 overflow.
    assert!(matches!(
        reader.load_bf16_buffer("missing", &ctx, None),
        Err(MetalError::Safetensors(_))
    ));
    assert!(matches!(
        reader.load_bf16_buffer("v_u32", &ctx, None),
        Err(MetalError::Safetensors(_))
    ));
    assert!(matches!(
        reader.load_f32_vec("v_i32"),
        Err(MetalError::Safetensors(_))
    ));
    assert!(matches!(
        reader.load_i32_vec("w_f32"),
        Err(MetalError::Safetensors(_))
    ));
    assert!(matches!(
        reader.load_i32_vec("v_i64_big"),
        Err(MetalError::Safetensors(_))
    ));
    Ok(())
}

#[test]
fn e2e_linear_weight_load_and_load_fused_bf16_and_quantized() -> TestResult {
    let dir = tempfile::tempdir()?;
    let st_path = dir.path().join("weights.safetensors");

    let k = 64usize;
    let n1 = 12usize;
    let n2 = 8usize;
    let gs = 32usize;
    let n_groups = k / gs;

    let w1 = to_bf16(&det_f32(n1 * k, 0.5, 1));
    let w2 = to_bf16(&det_f32(n2 * k, 0.5, 2));
    let b1 = to_bf16(&det_f32(n1, 0.2, 3));

    let (q1_bytes, _) = pack_mlx_affine_u32(n1, k, 4, 1);
    let (q2_bytes, _) = pack_mlx_affine_u32(n2, k, 4, 2);
    let (q8_bytes, _) = pack_mlx_affine_u32(n2, k, 8, 3);
    let s1 = to_bf16(&det_f32(n1 * n_groups, 0.05, 4));
    let z1 = to_bf16(&det_f32(n1 * n_groups, 0.1, 5));
    let s2 = to_bf16(&det_f32(n2 * n_groups, 0.05, 6));
    let z2 = to_bf16(&det_f32(n2 * n_groups, 0.1, 7));

    write_safetensors(
        &st_path,
        &[
            ("p1.weight", "BF16", vec![n1, k], bf16_to_le_bytes(&w1)),
            ("p1.bias", "BF16", vec![n1], bf16_to_le_bytes(&b1)),
            ("p2.weight", "BF16", vec![n2, k], bf16_to_le_bytes(&w2)),
            ("q1.weight", "U32", vec![n1, k * 4 / 32], q1_bytes),
            (
                "q1.scales",
                "BF16",
                vec![n1, n_groups],
                bf16_to_le_bytes(&s1),
            ),
            (
                "q1.biases",
                "BF16",
                vec![n1, n_groups],
                bf16_to_le_bytes(&z1),
            ),
            ("q2.weight", "U32", vec![n2, k * 4 / 32], q2_bytes),
            (
                "q2.scales",
                "BF16",
                vec![n2, n_groups],
                bf16_to_le_bytes(&s2),
            ),
            (
                "q2.biases",
                "BF16",
                vec![n2, n_groups],
                bf16_to_le_bytes(&z2),
            ),
            ("q8.weight", "U32", vec![n2, k * 8 / 32], q8_bytes),
            (
                "q8.scales",
                "BF16",
                vec![n2, n_groups],
                bf16_to_le_bytes(&s2),
            ),
            (
                "q8.biases",
                "BF16",
                vec![n2, n_groups],
                bf16_to_le_bytes(&z2),
            ),
        ],
    )?;

    let ctx = MetalContext::new()?;
    let reader = SafetensorsReader::open_file(&st_path)?;

    let lw_bf = LinearWeight::load(&reader, "p1", k, n1, true, None, None, &ctx, None)?;
    assert_eq!(lw_bf.in_features(), k);
    assert_eq!(lw_bf.out_features(), n1);

    // Fused BF16 with partial bias (p1 has bias, p2 does not -> p2 bias zeroed).
    let fused_bf = LinearWeight::load_fused(
        &reader,
        &[("p1", n1), ("p2", n2)],
        k,
        false,
        None,
        None,
        &ctx,
        None,
    )?;
    assert_eq!(fused_bf.out_features(), n1 + n2);
    if let LinearWeight::Bf16 { bias: Some(b), .. } = &fused_bf {
        let bv: Vec<bf16> = b.read_vec(0, n1 + n2)?;
        assert_eq!(&bv[..n1], &b1[..]);
        assert!(bv[n1..].iter().all(|v| v.to_f32() == 0.0));
    } else {
        return Err("expected fused Bf16 with bias".into());
    }

    // Fused quantized Q4.
    let fused_q4 = LinearWeight::load_fused(
        &reader,
        &[("q1", n1), ("q2", n2)],
        k,
        false,
        None,
        None,
        &ctx,
        None,
    )?;
    assert_eq!(fused_q4.out_features(), n1 + n2);

    // Reject empty parts, mismatched quant bit widths, and wrong shapes.
    assert!(matches!(
        LinearWeight::load_fused(&reader, &[], k, false, None, None, &ctx, None),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        LinearWeight::load_fused(
            &reader,
            &[("q1", n1), ("q8", n2)],
            k,
            false,
            None,
            None,
            &ctx,
            None
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        LinearWeight::load(&reader, "p1", k, n1 + 1, false, None, None, &ctx, None),
        Err(MetalError::Shape(_))
    ));
    Ok(())
}

// ============================================================================
// 2. MetalOps Dense, Quantized, LoRA, Embedding, Norm & Activation Kernels (10 tests)
// ============================================================================

#[test]
fn e2e_embedding_weight_load_and_lookup_bf16_and_affine_quant() -> TestResult {
    let dir = tempfile::tempdir()?;
    let st_path = dir.path().join("emb.safetensors");

    let vocab = 37usize;
    let dim = 64usize;
    let gs = 32usize;
    let n_groups = dim / gs;
    let seq_len = 11usize;
    let scale = 12.0_f32;

    let tbl_bf = to_bf16(&det_f32(vocab * dim, 0.5, 101));
    let (q4_packed, q4_raw) = pack_mlx_affine_u32(vocab, dim, 4, 5);
    let (q8_packed, q8_raw) = pack_mlx_affine_u32(vocab, dim, 8, 9);
    let sc = to_bf16(&det_f32(vocab * n_groups, 0.04, 102));
    let zr = to_bf16(&det_f32(vocab * n_groups, 0.15, 103));

    write_safetensors(
        &st_path,
        &[
            (
                "emb_bf.weight",
                "BF16",
                vec![vocab, dim],
                bf16_to_le_bytes(&tbl_bf),
            ),
            ("emb_q4.weight", "U32", vec![vocab, dim * 4 / 32], q4_packed),
            (
                "emb_q4.scales",
                "BF16",
                vec![vocab, n_groups],
                bf16_to_le_bytes(&sc),
            ),
            (
                "emb_q4.biases",
                "BF16",
                vec![vocab, n_groups],
                bf16_to_le_bytes(&zr),
            ),
            ("emb_q8.weight", "U32", vec![vocab, dim * 8 / 32], q8_packed),
            (
                "emb_q8.scales",
                "BF16",
                vec![vocab, n_groups],
                bf16_to_le_bytes(&sc),
            ),
            (
                "emb_q8.biases",
                "BF16",
                vec![vocab, n_groups],
                bf16_to_le_bytes(&zr),
            ),
        ],
    )?;

    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;
    let reader = SafetensorsReader::open_file(&st_path)?;

    let ids: Vec<i32> = (0..seq_len).map(|i| ((i * 7 + 3) % vocab) as i32).collect();
    let ids_buf = ctx.buffer_from_slice(&ids)?;
    let out_buf = ctx.alloc_buffer(seq_len * dim * 2)?;

    // Dense BF16 embedding
    let emb_bf = EmbeddingWeight::load(&reader, "emb_bf", vocab, dim, None, None, &ctx, None)?;
    assert_eq!(emb_bf.embed_dim(), dim);
    let batch = ctx.begin_batch()?;
    ops.embed_lookup(
        &batch,
        ids_buf.as_slice(),
        &emb_bf,
        out_buf.as_slice(),
        seq_len,
        scale,
    )?;
    batch.commit_and_wait()?;
    let got_bf: Vec<bf16> = out_buf.read_vec(0, seq_len * dim)?;
    for (s, &id) in ids.iter().enumerate() {
        for d in 0..dim {
            let exp = tbl_bf[id as usize * dim + d].to_f32() * scale;
            let got = got_bf[s * dim + d].to_f32();
            assert!(
                (got - exp).abs() < 0.08,
                "bf16 emb ({s},{d}): {got} vs {exp}"
            );
        }
    }

    // Quantized Q4 and Q8 embeddings
    for (prefix, raw_q) in [("emb_q4", &q4_raw), ("emb_q8", &q8_raw)] {
        let emb_q = EmbeddingWeight::load(&reader, prefix, vocab, dim, None, None, &ctx, None)?;
        let batch = ctx.begin_batch()?;
        ops.embed_lookup(
            &batch,
            ids_buf.as_slice(),
            &emb_q,
            out_buf.as_slice(),
            seq_len,
            scale,
        )?;
        batch.commit_and_wait()?;
        let got_q: Vec<bf16> = out_buf.read_vec(0, seq_len * dim)?;
        for (s, &id) in ids.iter().enumerate() {
            let row = id as usize;
            for d in 0..dim {
                let g = d / gs;
                let w = f32::from(raw_q[row * dim + d]) * sc[row * n_groups + g].to_f32()
                    + zr[row * n_groups + g].to_f32();
                let exp = w * scale;
                let got = got_q[s * dim + d].to_f32();
                let tol = exp.abs().max(1.0) * 0.02;
                assert!(
                    (got - exp).abs() < tol,
                    "{prefix} ({s},{d}): {got} vs {exp}"
                );
            }
        }
    }

    // Wrong shape rejected.
    assert!(matches!(
        EmbeddingWeight::load(&reader, "emb_bf", vocab + 1, dim, None, None, &ctx, None),
        Err(MetalError::Shape(_))
    ));
    Ok(())
}

#[test]
fn e2e_dense_bf16_linear_prime_dims_with_and_without_bias() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let k = 53usize;
    let n = 41usize;
    for with_bias in [false, true] {
        for m in [1usize, 3, 7, 19, 37] {
            let x_b = to_bf16(&det_f32(m * k, 0.4, 200 + m as u64));
            let w_b = to_bf16(&det_f32(n * k, 0.4, 210));
            let b_b = to_bf16(&det_f32(n, 0.2, 211));

            let x_buf = ctx.buffer_from_slice(&x_b)?;
            let y_buf = ctx.alloc_buffer(m * n * 2)?;
            let lw = LinearWeight::Bf16 {
                weight: ctx.buffer_from_slice(&w_b)?,
                bias: if with_bias {
                    Some(ctx.buffer_from_slice(&b_b)?)
                } else {
                    None
                },
                in_features: k,
                out_features: n,
            };

            let batch = ctx.begin_batch()?;
            ops.linear(&batch, x_buf.as_slice(), &lw, y_buf.as_slice(), m)?;
            batch.commit_and_wait()?;

            let got: Vec<bf16> = y_buf.read_vec(0, m * n)?;
            let mut max_err = 0.0_f64;
            for r in 0..m {
                for c in 0..n {
                    let mut acc = if with_bias {
                        f64::from(b_b[c].to_f32())
                    } else {
                        0.0
                    };
                    for kk in 0..k {
                        acc += f64::from(x_b[r * k + kk].to_f32())
                            * f64::from(w_b[c * k + kk].to_f32());
                    }
                    let err = (f64::from(got[r * n + c].to_f32()) - acc).abs();
                    max_err = max_err.max(err);
                }
            }
            assert!(
                max_err < 0.04,
                "bf16 linear M={m} K={k} N={n} bias={with_bias}: max_err={max_err}"
            );
        }
    }
    Ok(())
}

#[test]
fn e2e_affine_quantized_linear_4bit_8bit_all_group_sizes() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let m = 7usize;
    let k = 128usize;
    let n = 37usize;

    for bits in [4usize, 8] {
        for group_size in [32usize, 64, 128] {
            let n_groups = k / group_size;
            let x_b = to_bf16(&det_f32(m * k, 0.4, 301));
            let scales_b = to_bf16(&det_f32(n * n_groups, 0.04, 302));
            let biases_b = to_bf16(&det_f32(n * n_groups, 0.15, 303));
            let (packed, raw_q) = pack_mlx_affine_u32(n, k, bits, group_size);

            let lw = LinearWeight::AffineQuantized {
                weight: ctx.buffer_from_bytes(&packed)?,
                scales: ctx.buffer_from_slice(&scales_b)?,
                biases: ctx.buffer_from_slice(&biases_b)?,
                bias: None,
                in_features: k,
                out_features: n,
                group_size,
                bits,
            };
            let x_buf = ctx.buffer_from_slice(&x_b)?;
            let y_buf = ctx.alloc_buffer(m * n * 2)?;

            let batch = ctx.begin_batch()?;
            ops.linear(&batch, x_buf.as_slice(), &lw, y_buf.as_slice(), m)?;
            batch.commit_and_wait()?;

            let got: Vec<bf16> = y_buf.read_vec(0, m * n)?;
            let mut max_rel_l1 = 0.0_f64;
            let mut max_rel_bf16 = 0.0_f64;
            for r in 0..m {
                for c in 0..n {
                    let mut acc_f64 = 0.0_f64;
                    let mut acc_bf16_w = 0.0_f64;
                    let mut l1_norm = 0.0_f64;
                    for kk in 0..k {
                        let g = kk / group_size;
                        let xv = f64::from(x_b[r * k + kk].to_f32());
                        let w_f64 = f64::from(raw_q[c * k + kk])
                            * f64::from(scales_b[c * n_groups + g].to_f32())
                            + f64::from(biases_b[c * n_groups + g].to_f32());
                        let w_bf16 = f64::from(bf16::from_f32(w_f64 as f32).to_f32());
                        acc_f64 += xv * w_f64;
                        acc_bf16_w += xv * w_bf16;
                        l1_norm += (xv * w_f64).abs();
                    }
                    let got_v = f64::from(got[r * n + c].to_f32());
                    max_rel_l1 = max_rel_l1.max((got_v - acc_f64).abs() / l1_norm.max(1.0));
                    max_rel_bf16 =
                        max_rel_bf16.max((got_v - acc_bf16_w).abs() / acc_bf16_w.abs().max(1.0));
                }
            }
            assert!(
                max_rel_l1 < 0.005 && max_rel_bf16 < 0.02,
                "affine {bits}-bit gs={group_size}: max_rel_l1={max_rel_l1} \
                 max_rel_bf16={max_rel_bf16}"
            );
        }
    }
    Ok(())
}

#[test]
fn e2e_add_lora_prime_dims_and_zero_noop() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;
    let arena = ScratchArena::new(&ctx, 1024 * 1024)?;

    let m = 7usize;
    let in_f = 43usize;
    let out_f = 37usize;
    let rank = 5usize;
    let scale = 1.75_f32;

    let x_b = to_bf16(&det_f32(m * in_f, 0.5, 401));
    let a_b = to_bf16(&det_f32(rank * in_f, 0.4, 402));
    let b_b = to_bf16(&det_f32(out_f * rank, 0.4, 403));
    let y0_b = to_bf16(&det_f32(m * out_f, 0.3, 404));

    let x_buf = ctx.buffer_from_slice(&x_b)?;
    let y_buf = ctx.buffer_from_slice(&y0_b)?;
    let lora = LoraWeights {
        lora_a: ctx.buffer_from_slice(&a_b)?,
        lora_b: ctx.buffer_from_slice(&b_b)?,
        rank,
        in_features: in_f,
        out_features: out_f,
        scale,
    };

    let batch = ctx.begin_batch()?;
    ops.add_lora(&batch, &arena, x_buf.as_slice(), &lora, y_buf.as_slice(), m)?;
    // Zero-row no-op must leave y untouched.
    ops.add_lora(&batch, &arena, x_buf.as_slice(), &lora, y_buf.as_slice(), 0)?;
    batch.commit_and_wait()?;

    let got: Vec<bf16> = y_buf.read_vec(0, m * out_f)?;
    for r in 0..m {
        let mut h = vec![0.0_f64; rank];
        for k in 0..rank {
            for c in 0..in_f {
                h[k] +=
                    f64::from(x_b[r * in_f + c].to_f32()) * f64::from(a_b[k * in_f + c].to_f32());
            }
        }
        for o in 0..out_f {
            let mut delta = 0.0_f64;
            for k in 0..rank {
                delta += h[k] * f64::from(b_b[o * rank + k].to_f32());
            }
            let exp = f64::from(y0_b[r * out_f + o].to_f32()) + f64::from(scale) * delta;
            let err = (f64::from(got[r * out_f + o].to_f32()) - exp).abs();
            assert!(err < 0.06, "lora ({r},{o}): err={err}");
        }
    }
    Ok(())
}

#[test]
fn e2e_rmsnorm_bf16_prime_rows_and_dims() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    for (rows, d, eps) in [(11usize, 37usize, 1e-5_f32), (5, 131, 1e-3)] {
        let x_b = to_bf16(&det_f32(rows * d, 1.4, 501 + d as u64));
        let w_b = to_bf16(&det_f32(d, 0.9, 502));
        let x_buf = ctx.buffer_from_slice(&x_b)?;
        let w_buf = ctx.buffer_from_slice(&w_b)?;
        let y_buf = ctx.alloc_buffer(rows * d * 2)?;

        let batch = ctx.begin_batch()?;
        ops.rmsnorm_bf16(
            &batch,
            x_buf.as_slice(),
            &w_buf,
            y_buf.as_slice(),
            rows,
            d,
            eps,
        )?;
        batch.commit_and_wait()?;

        let got: Vec<bf16> = y_buf.read_vec(0, rows * d)?;
        for r in 0..rows {
            let mean_sq: f64 = (0..d)
                .map(|c| {
                    let v = f64::from(x_b[r * d + c].to_f32());
                    v * v
                })
                .sum::<f64>()
                / (d as f64);
            let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
            for c in 0..d {
                let exp = f64::from(x_b[r * d + c].to_f32()) * inv * f64::from(w_b[c].to_f32());
                let err = (f64::from(got[r * d + c].to_f32()) - exp).abs();
                assert!(err < 0.03, "rmsnorm ({rows}x{d}) at ({r},{c}): err={err}");
            }
        }
    }
    Ok(())
}

#[test]
fn e2e_add_rmsnorm_bf16_fused_residual_and_norm_parity() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let rows = 7usize;
    let d = 67usize;
    let scale = 0.35_f32;
    let eps = 1e-5_f32;

    let a_b = to_bf16(&det_f32(rows * d, 1.0, 511));
    let b_b = to_bf16(&det_f32(rows * d, 1.0, 512));
    let w_b = to_bf16(&det_f32(d, 0.8, 513));

    let a_buf = ctx.buffer_from_slice(&a_b)?;
    let b_buf = ctx.buffer_from_slice(&b_b)?;
    let w_buf = ctx.buffer_from_slice(&w_b)?;
    let res_buf = ctx.alloc_buffer(rows * d * 2)?;
    let norm_buf = ctx.alloc_buffer(rows * d * 2)?;

    let batch = ctx.begin_batch()?;
    ops.add_rmsnorm_bf16(
        &batch,
        a_buf.as_slice(),
        b_buf.as_slice(),
        &w_buf,
        res_buf.as_slice(),
        norm_buf.as_slice(),
        scale,
        rows,
        d,
        eps,
    )?;
    batch.commit_and_wait()?;

    let got_res: Vec<bf16> = res_buf.read_vec(0, rows * d)?;
    let got_norm: Vec<bf16> = norm_buf.read_vec(0, rows * d)?;
    for r in 0..rows {
        let mut res_row = Vec::with_capacity(d);
        for c in 0..d {
            let rv = f64::from(a_b[r * d + c].to_f32())
                + f64::from(scale) * f64::from(b_b[r * d + c].to_f32());
            assert!(
                (f64::from(got_res[r * d + c].to_f32()) - rv).abs() < 0.03,
                "res mismatch at ({r},{c})"
            );
            res_row.push(rv);
        }
        let mean_sq = res_row.iter().map(|v| v * v).sum::<f64>() / (d as f64);
        let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
        for c in 0..d {
            let exp_n = res_row[c] * inv * f64::from(w_b[c].to_f32());
            assert!(
                (f64::from(got_norm[r * d + c].to_f32()) - exp_n).abs() < 0.04,
                "norm mismatch at ({r},{c})"
            );
        }
    }
    Ok(())
}

#[test]
fn e2e_swiglu_split_swiglu_and_silu_bf16_prime_dims() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let rows = 7usize;
    let inter = 53usize;
    let count = rows * inter;

    let gate_b = to_bf16(&det_f32(count, 2.0, 601));
    let up_b = to_bf16(&det_f32(count, 1.5, 602));
    let mut gate_up_b = Vec::with_capacity(rows * 2 * inter);
    for r in 0..rows {
        gate_up_b.extend_from_slice(&gate_b[r * inter..(r + 1) * inter]);
        gate_up_b.extend_from_slice(&up_b[r * inter..(r + 1) * inter]);
    }

    let gate_buf = ctx.buffer_from_slice(&gate_b)?;
    let up_buf = ctx.buffer_from_slice(&up_b)?;
    let gu_buf = ctx.buffer_from_slice(&gate_up_b)?;
    let out_split = ctx.alloc_buffer(count * 2)?;
    let out_sep = ctx.alloc_buffer(count * 2)?;
    let out_silu = ctx.alloc_buffer(count * 2)?;

    let batch = ctx.begin_batch()?;
    ops.swiglu_split_bf16(&batch, gu_buf.as_slice(), out_split.as_slice(), rows, inter)?;
    ops.swiglu_bf16(
        &batch,
        gate_buf.as_slice(),
        up_buf.as_slice(),
        out_sep.as_slice(),
        count,
    )?;
    ops.silu_bf16(&batch, gate_buf.as_slice(), out_silu.as_slice(), count)?;
    batch.commit_and_wait()?;

    let g_split: Vec<bf16> = out_split.read_vec(0, count)?;
    let g_sep: Vec<bf16> = out_sep.read_vec(0, count)?;
    let g_silu: Vec<bf16> = out_silu.read_vec(0, count)?;

    for i in 0..count {
        let x = f64::from(gate_b[i].to_f32());
        let u = f64::from(up_b[i].to_f32());
        let exp_silu = x / (1.0 + (-x).exp());
        let exp_sw = exp_silu * u;
        assert!((f64::from(g_silu[i].to_f32()) - exp_silu).abs() < 0.03);
        assert!((f64::from(g_sep[i].to_f32()) - exp_sw).abs() < 0.04);
        assert!((f64::from(g_split[i].to_f32()) - exp_sw).abs() < 0.04);
    }
    Ok(())
}

#[test]
fn e2e_fsq_tanh_round_bf16_saturation_and_scales() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let mut vals = det_f32(134, 3.0, 610);
    vals.extend_from_slice(&[-100.0, -50.0, 0.0, 50.0, 100.0]);
    let count = vals.len(); // 139 (prime)
    let x_b = to_bf16(&vals);
    let x_buf = ctx.buffer_from_slice(&x_b)?;
    let out_buf = ctx.alloc_buffer(count * 2)?;

    for scale in [4.0_f32, 9.0, 15.0] {
        let batch = ctx.begin_batch()?;
        ops.fsq_tanh_round_bf16(&batch, x_buf.as_slice(), out_buf.as_slice(), scale, count)?;
        batch.commit_and_wait()?;

        let got: Vec<bf16> = out_buf.read_vec(0, count)?;
        for (i, (&x, &y)) in x_b.iter().zip(&got).enumerate() {
            let yf = y.to_f32();
            assert!(yf.is_finite(), "NaN/Inf in FSQ at i={i}");
            let clamped = x.to_f32().clamp(-20.0, 20.0);
            let exp = (clamped.tanh() * scale).round_ties_even() / scale;
            assert!(
                (yf - exp).abs() < 0.02,
                "FSQ scale={scale} i={i}: got={yf} exp={exp}"
            );
        }
        // Extreme saturating endpoints map to -1.0 and +1.0 cleanly.
        assert!((got[count - 5].to_f32() + 1.0).abs() < 0.01);
        assert!((got[count - 1].to_f32() - 1.0).abs() < 0.01);
    }
    Ok(())
}

#[test]
fn e2e_add_scaled_bf16_out_of_place_and_inplace() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let count = 211usize;
    let a_b = to_bf16(&det_f32(count, 1.0, 620));
    let b_b = to_bf16(&det_f32(count, 1.0, 621));

    for scale in [-1.25_f32, 0.0, 2.5] {
        let a_buf = ctx.buffer_from_slice(&a_b)?;
        let b_buf = ctx.buffer_from_slice(&b_b)?;
        let dst_buf = ctx.alloc_buffer(count * 2)?;

        let batch = ctx.begin_batch()?;
        ops.add_scaled_bf16(
            &batch,
            a_buf.as_slice(),
            b_buf.as_slice(),
            dst_buf.as_slice(),
            scale,
            count,
        )?;
        // In-place update on a_buf as well.
        ops.add_scaled_bf16(
            &batch,
            a_buf.as_slice(),
            b_buf.as_slice(),
            a_buf.as_slice(),
            scale,
            count,
        )?;
        batch.commit_and_wait()?;

        let got_oop: Vec<bf16> = dst_buf.read_vec(0, count)?;
        let got_ip: Vec<bf16> = a_buf.read_vec(0, count)?;
        for i in 0..count {
            let exp = f64::from(a_b[i].to_f32()) + f64::from(scale) * f64::from(b_b[i].to_f32());
            assert!((f64::from(got_oop[i].to_f32()) - exp).abs() < 0.03);
            assert_eq!(got_oop[i], got_ip[i]);
        }
    }
    Ok(())
}

#[test]
fn e2e_masked_blend_and_mask_rows_bf16_prime_dims() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let rows = 13usize;
    let cols = 47usize;
    let a_b = to_bf16(&det_f32(rows * cols, 1.0, 630));
    let b_b = to_bf16(&det_f32(rows * cols, 1.0, 631));
    let ma: Vec<f32> = (0..rows)
        .map(|r| {
            if r % 3 == 0 {
                0.0
            } else {
                (r as f32) * 0.25 - 0.5
            }
        })
        .collect();
    let mb: Vec<f32> = (0..rows).map(|r| 1.0 - ma[r]).collect();

    let a_buf = ctx.buffer_from_slice(&a_b)?;
    let b_buf = ctx.buffer_from_slice(&b_b)?;
    let ma_buf = ctx.buffer_from_slice(&ma)?;
    let mb_buf = ctx.buffer_from_slice(&mb)?;
    let blend_buf = ctx.alloc_buffer(rows * cols * 2)?;
    let mask_buf = ctx.alloc_buffer(rows * cols * 2)?;

    let batch = ctx.begin_batch()?;
    ops.masked_blend_bf16(
        &batch,
        a_buf.as_slice(),
        b_buf.as_slice(),
        ma_buf.as_slice(),
        mb_buf.as_slice(),
        blend_buf.as_slice(),
        rows,
        cols,
    )?;
    ops.mask_rows_bf16(
        &batch,
        a_buf.as_slice(),
        ma_buf.as_slice(),
        mask_buf.as_slice(),
        rows,
        cols,
    )?;
    batch.commit_and_wait()?;

    let got_blend: Vec<bf16> = blend_buf.read_vec(0, rows * cols)?;
    let got_mask: Vec<bf16> = mask_buf.read_vec(0, rows * cols)?;
    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let exp_m = f64::from(a_b[idx].to_f32()) * f64::from(ma[r]);
            let exp_b = exp_m + f64::from(b_b[idx].to_f32()) * f64::from(mb[r]);
            assert!((f64::from(got_mask[idx].to_f32()) - exp_m).abs() < 0.03);
            assert!((f64::from(got_blend[idx].to_f32()) - exp_b).abs() < 0.03);
        }
    }
    Ok(())
}

// ============================================================================
// 3. Structural, Sequence, Diffusion & Attention Kernels (10 tests)
// ============================================================================

#[test]
fn e2e_concat_last_dim_bf16_prime_dims() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let rows = 11usize;
    let d1 = 29usize;
    let d2 = 37usize;
    let a_b = to_bf16(&det_f32(rows * d1, 1.0, 640));
    let b_b = to_bf16(&det_f32(rows * d2, 1.0, 641));

    let a_buf = ctx.buffer_from_slice(&a_b)?;
    let b_buf = ctx.buffer_from_slice(&b_b)?;
    let dst_buf = ctx.alloc_buffer(rows * (d1 + d2) * 2)?;

    let batch = ctx.begin_batch()?;
    ops.concat_last_dim_bf16(
        &batch,
        a_buf.as_slice(),
        b_buf.as_slice(),
        dst_buf.as_slice(),
        rows,
        d1,
        d2,
    )?;
    batch.commit_and_wait()?;

    let got: Vec<bf16> = dst_buf.read_vec(0, rows * (d1 + d2))?;
    for r in 0..rows {
        let row_slice = &got[r * (d1 + d2)..(r + 1) * (d1 + d2)];
        assert_eq!(&row_slice[..d1], &a_b[r * d1..(r + 1) * d1]);
        assert_eq!(&row_slice[d1..], &b_b[r * d2..(r + 1) * d2]);
    }
    Ok(())
}

#[test]
fn e2e_prepend_cls_token_and_gather_seq_pos_bf16() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let batch_n = 3usize;
    let body_len = 5usize;
    let hidden = 41usize;
    let cls_b = to_bf16(&det_f32(hidden, 1.0, 650));
    let body_b = to_bf16(&det_f32(batch_n * body_len * hidden, 1.0, 651));

    let cls_buf = ctx.buffer_from_slice(&cls_b)?;
    let body_buf = ctx.buffer_from_slice(&body_b)?;
    let seq_buf = ctx.alloc_buffer(batch_n * (body_len + 1) * hidden * 2)?;
    let g0_buf = ctx.alloc_buffer(batch_n * hidden * 2)?;
    let g2_buf = ctx.alloc_buffer(batch_n * hidden * 2)?;
    let glast_buf = ctx.alloc_buffer(batch_n * hidden * 2)?;

    let batch = ctx.begin_batch()?;
    ops.prepend_cls_token_bf16(
        &batch,
        &cls_buf,
        body_buf.as_slice(),
        seq_buf.as_slice(),
        batch_n,
        body_len,
        hidden,
    )?;
    ops.gather_seq_pos_bf16(
        &batch,
        seq_buf.as_slice(),
        g0_buf.as_slice(),
        batch_n,
        body_len + 1,
        hidden,
        0,
    )?;
    ops.gather_seq_pos_bf16(
        &batch,
        seq_buf.as_slice(),
        g2_buf.as_slice(),
        batch_n,
        body_len + 1,
        hidden,
        2,
    )?;
    ops.gather_seq_pos_bf16(
        &batch,
        seq_buf.as_slice(),
        glast_buf.as_slice(),
        batch_n,
        body_len + 1,
        hidden,
        body_len,
    )?;
    batch.commit_and_wait()?;

    let got0: Vec<bf16> = g0_buf.read_vec(0, batch_n * hidden)?;
    let got2: Vec<bf16> = g2_buf.read_vec(0, batch_n * hidden)?;
    let got_last: Vec<bf16> = glast_buf.read_vec(0, batch_n * hidden)?;
    for b in 0..batch_n {
        assert_eq!(&got0[b * hidden..(b + 1) * hidden], &cls_b[..]);
        let b2_start = (b * body_len + 1) * hidden;
        assert_eq!(
            &got2[b * hidden..(b + 1) * hidden],
            &body_b[b2_start..b2_start + hidden]
        );
        let bl_start = (b * body_len + (body_len - 1)) * hidden;
        assert_eq!(
            &got_last[b * hidden..(b + 1) * hidden],
            &body_b[bl_start..bl_start + hidden]
        );
    }
    Ok(())
}

#[test]
fn e2e_f32_bf16_roundtrip_and_transpose_3d_12_involution() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    // 1. F32 <-> BF16 cast parity on prime count.
    let count = 173usize;
    let src_f32 = det_f32(count, 4.0, 660);
    let f32_in = ctx.buffer_from_slice(&src_f32)?;
    let bf_mid = ctx.alloc_buffer(count * 2)?;
    let f32_out = ctx.alloc_buffer(count * 4)?;

    // 2. 3D transpose + double-transpose involution on [3, 7, 13].
    let b_n = 3usize;
    let d1 = 7usize;
    let d2 = 13usize;
    let t_src = to_bf16(&det_f32(b_n * d1 * d2, 1.0, 661));
    let t_in = ctx.buffer_from_slice(&t_src)?;
    let t_mid = ctx.alloc_buffer(b_n * d1 * d2 * 2)?;
    let t_back = ctx.alloc_buffer(b_n * d1 * d2 * 2)?;

    let batch = ctx.begin_batch()?;
    ops.f32_to_bf16(&batch, f32_in.as_slice(), bf_mid.as_slice(), count)?;
    ops.bf16_to_f32(&batch, bf_mid.as_slice(), f32_out.as_slice(), count)?;
    ops.transpose_3d_12_bf16(&batch, t_in.as_slice(), t_mid.as_slice(), b_n, d1, d2)?;
    ops.transpose_3d_12_bf16(&batch, t_mid.as_slice(), t_back.as_slice(), b_n, d2, d1)?;
    batch.commit_and_wait()?;

    let got_f32: Vec<f32> = f32_out.read_vec(0, count)?;
    for (i, &orig) in src_f32.iter().enumerate() {
        let expected = bf16::from_f32(orig).to_f32();
        assert!((got_f32[i] - expected).abs() < 1e-6);
    }

    let got_t: Vec<bf16> = t_mid.read_vec(0, b_n * d1 * d2)?;
    let got_inv: Vec<bf16> = t_back.read_vec(0, b_n * d1 * d2)?;
    assert_eq!(got_inv, t_src);
    for b in 0..b_n {
        for i in 0..d1 {
            for j in 0..d2 {
                assert_eq!(got_t[(b * d2 + j) * d1 + i], t_src[(b * d1 + i) * d2 + j]);
            }
        }
    }
    Ok(())
}

#[test]
fn e2e_f32_euler_step_multistep_ode_accuracy() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let count = 257usize;
    let x0 = det_f32(count, 1.5, 670);
    let v = det_f32(count, 0.8, 671);
    let dts = [0.25_f32, 0.2, 0.15, 0.1, 0.05];

    let x_buf = ctx.buffer_from_slice(&x0)?;
    let v_buf = ctx.buffer_from_slice(&v)?;

    let batch = ctx.begin_batch()?;
    for &dt in &dts {
        ops.f32_euler_step(&batch, x_buf.as_slice(), v_buf.as_slice(), dt, count)?;
    }
    batch.commit_and_wait()?;

    let got: Vec<f32> = x_buf.read_vec(0, count)?;
    let total_dt: f64 = dts.iter().map(|&d| f64::from(d)).sum();
    for i in 0..count {
        let exp = f64::from(x0[i]) - total_dt * f64::from(v[i]);
        assert!((f64::from(got[i]) - exp).abs() < 1e-5, "euler idx={i}");
    }
    Ok(())
}

#[test]
fn e2e_cfm_cfg_euler_step_standard_and_zero_star_multibatch() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let batch_n = 3usize;
    let count_per_batch = 193usize;
    let total = batch_n * count_per_batch;
    let cfg = 2.25_f32;
    let dt = 0.125_f32;

    for use_zero_star in [false, true] {
        let x0 = det_f32(total, 1.0, 680);
        let pos_b = to_bf16(&det_f32(total, 0.7, 681));
        let neg_b = to_bf16(&det_f32(total, 0.6, 682));

        let x_buf = ctx.buffer_from_slice(&x0)?;
        let pos_buf = ctx.buffer_from_slice(&pos_b)?;
        let neg_buf = ctx.buffer_from_slice(&neg_b)?;

        let batch = ctx.begin_batch()?;
        ops.cfm_cfg_euler_step(
            &batch,
            x_buf.as_slice(),
            pos_buf.as_slice(),
            neg_buf.as_slice(),
            batch_n,
            count_per_batch,
            cfg,
            dt,
            use_zero_star,
        )?;
        batch.commit_and_wait()?;

        let got: Vec<f32> = x_buf.read_vec(0, total)?;
        for b in 0..batch_n {
            let off = b * count_per_batch;
            let st_star = if use_zero_star {
                let mut dot = 0.0_f64;
                let mut sq = 0.0_f64;
                for i in 0..count_per_batch {
                    let pv = f64::from(pos_b[off + i].to_f32());
                    let nv = f64::from(neg_b[off + i].to_f32());
                    dot += pv * nv;
                    sq += nv * nv;
                }
                dot / (sq + 1e-8)
            } else {
                1.0_f64
            };
            for i in 0..count_per_batch {
                let pv = f64::from(pos_b[off + i].to_f32());
                let nv = f64::from(neg_b[off + i].to_f32()) * st_star;
                let guided = nv + f64::from(cfg) * (pv - nv);
                let exp = f64::from(x0[off + i]) - f64::from(dt) * guided;
                assert!(
                    (f64::from(got[off + i]) - exp).abs() < 1e-4,
                    "cfm zs={use_zero_star} b={b} i={i}: got={} exp={exp}",
                    got[off + i]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn e2e_assemble_dit_tokens_and_slice_seq_tail_bf16() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let batch_n = 2usize;
    let num_mu = 3usize;
    let prefix_len = 5usize;
    let x_len = 7usize;
    let hidden = 37usize;
    let total_seq = num_mu + 1 + prefix_len + x_len;

    let mu_b = to_bf16(&det_f32(num_mu * hidden, 1.0, 690));
    let t_b = to_bf16(&det_f32(hidden, 1.0, 691));
    let cond_b = to_bf16(&det_f32(prefix_len * hidden, 1.0, 692));
    let x_b = to_bf16(&det_f32(x_len * hidden, 1.0, 693));

    let mu_buf = ctx.buffer_from_slice(&mu_b)?;
    let t_buf = ctx.buffer_from_slice(&t_b)?;
    let cond_buf = ctx.buffer_from_slice(&cond_b)?;
    let x_buf = ctx.buffer_from_slice(&x_b)?;
    let seq_buf = ctx.alloc_buffer(batch_n * total_seq * hidden * 2)?;
    let tail_buf = ctx.alloc_buffer(batch_n * x_len * hidden * 2)?;

    let batch = ctx.begin_batch()?;
    ops.assemble_dit_tokens_bf16(
        &batch,
        mu_buf.as_slice(),
        t_buf.as_slice(),
        cond_buf.as_slice(),
        x_buf.as_slice(),
        seq_buf.as_slice(),
        batch_n,
        num_mu,
        prefix_len,
        x_len,
        hidden,
    )?;
    ops.slice_seq_tail_bf16(
        &batch,
        seq_buf.as_slice(),
        tail_buf.as_slice(),
        batch_n,
        total_seq,
        num_mu + 1 + prefix_len,
        x_len,
        hidden,
    )?;
    batch.commit_and_wait()?;

    let got_seq: Vec<bf16> = seq_buf.read_vec(0, batch_n * total_seq * hidden)?;
    let got_tail: Vec<bf16> = tail_buf.read_vec(0, batch_n * x_len * hidden)?;

    // Batch 0 carries mu; batch 1 zeroes mu (CFG negative branch).
    assert_eq!(&got_seq[..num_mu * hidden], &mu_b[..]);
    let b1_base = total_seq * hidden;
    assert!(
        got_seq[b1_base..b1_base + num_mu * hidden]
            .iter()
            .all(|v| v.to_f32() == 0.0)
    );
    // Both batches share t_comb and cond_proj.
    for b in 0..batch_n {
        let base = b * total_seq * hidden;
        assert_eq!(
            &got_seq[base + num_mu * hidden..base + (num_mu + 1) * hidden],
            &t_b[..]
        );
        assert_eq!(
            &got_seq[base + (num_mu + 1) * hidden..base + (num_mu + 1 + prefix_len) * hidden],
            &cond_b[..]
        );
        assert_eq!(
            &got_tail[b * x_len * hidden..(b + 1) * x_len * hidden],
            &x_b[..]
        );
    }
    Ok(())
}

#[test]
fn e2e_apply_rope_bf16_multibatch_offset_and_norm_preservation() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let batch_n = 3usize;
    let seq_len = 7usize;
    let heads = 5usize;
    let head_dim = 34usize; // even, non-power-of-two
    let half_d = head_dim / 2;
    let pos_offset = 11usize;
    let table_len = pos_offset + seq_len + 4;

    // Build orthonormal cos/sin rotation table so L2 norm must be preserved per head vector.
    let mut cos_f = vec![0.0_f32; table_len * head_dim];
    let mut sin_f = vec![0.0_f32; table_len * head_dim];
    for pos in 0..table_len {
        for d in 0..half_d {
            let theta = (pos as f32) / 10000.0_f32.powf((2 * d) as f32 / head_dim as f32);
            let c = theta.cos();
            let s = theta.sin();
            cos_f[pos * head_dim + d] = c;
            cos_f[pos * head_dim + d + half_d] = c;
            sin_f[pos * head_dim + d] = s;
            sin_f[pos * head_dim + d + half_d] = s;
        }
    }

    let x_b = to_bf16(&det_f32(batch_n * seq_len * heads * head_dim, 1.0, 700));
    let x_buf = ctx.buffer_from_slice(&x_b)?;
    let cos_buf = ctx.buffer_from_slice(&cos_f)?;
    let sin_buf = ctx.buffer_from_slice(&sin_f)?;

    let batch = ctx.begin_batch()?;
    ops.apply_rope_bf16(
        &batch,
        x_buf.as_slice(),
        &cos_buf,
        &sin_buf,
        batch_n,
        seq_len,
        heads,
        head_dim,
        pos_offset,
    )?;
    batch.commit_and_wait()?;

    let got: Vec<bf16> = x_buf.read_vec(0, x_b.len())?;
    for b in 0..batch_n {
        for l in 0..seq_len {
            let pos = pos_offset + l;
            for h in 0..heads {
                let base = ((b * seq_len + l) * heads + h) * head_dim;
                let mut norm_in = 0.0_f64;
                let mut norm_out = 0.0_f64;
                for d in 0..half_d {
                    let x0 = f64::from(x_b[base + d].to_f32());
                    let x1 = f64::from(x_b[base + d + half_d].to_f32());
                    let c = f64::from(cos_f[pos * head_dim + d]);
                    let s = f64::from(sin_f[pos * head_dim + d]);
                    let e0 = x0 * c - x1 * s;
                    let e1 = x1 * c + x0 * s;
                    let g0 = f64::from(got[base + d].to_f32());
                    let g1 = f64::from(got[base + d + half_d].to_f32());
                    assert!((g0 - e0).abs() < 0.02);
                    assert!((g1 - e1).abs() < 0.02);
                    norm_in += x0 * x0 + x1 * x1;
                    norm_out += g0 * g0 + g1 * g1;
                }
                assert!((norm_in.sqrt() - norm_out.sqrt()).abs() < 0.04);
            }
        }
    }
    Ok(())
}

#[test]
fn e2e_kv_cache_write_and_split_qkv_rope_parity() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let seq_len = 5usize;
    let h_q = 6usize;
    let h_kv = 2usize;
    let hd = 36usize;
    let half_d = hd / 2;
    let rope_off = 7usize;
    let kv_off = 4usize;
    let max_seq = 16usize;

    let total_heads = h_q + 2 * h_kv;
    let qkv_b = to_bf16(&det_f32(seq_len * total_heads * hd, 0.8, 710));
    let cos_f = det_f32(20 * hd, 1.0, 711);
    let sin_f = det_f32(20 * hd, 1.0, 712);

    let qkv_buf = ctx.buffer_from_slice(&qkv_b)?;
    let cos_buf = ctx.buffer_from_slice(&cos_f)?;
    let sin_buf = ctx.buffer_from_slice(&sin_f)?;

    // Path A: Fused split_qkv_rope_bf16 directly into KV cache at kv_off.
    let q_fused = ctx.alloc_buffer(seq_len * h_q * hd * 2)?;
    let k_fused = ctx.alloc_buffer(max_seq * h_kv * hd * 2)?;
    let v_fused = ctx.alloc_buffer(max_seq * h_kv * hd * 2)?;

    // Path B: Unfused split (rope=None) -> apply_rope_bf16 -> kv_cache_write_bf16.
    let q_sep = ctx.alloc_buffer(seq_len * h_q * hd * 2)?;
    let k_tmp = ctx.alloc_buffer(seq_len * h_kv * hd * 2)?;
    let v_tmp = ctx.alloc_buffer(seq_len * h_kv * hd * 2)?;
    let k_sep = ctx.alloc_buffer(max_seq * h_kv * hd * 2)?;
    let v_sep = ctx.alloc_buffer(max_seq * h_kv * hd * 2)?;

    let batch = ctx.begin_batch()?;
    ops.split_qkv_rope_bf16(
        &batch,
        qkv_buf.as_slice(),
        q_fused.as_slice(),
        k_fused.as_slice(),
        v_fused.as_slice(),
        Some((&cos_buf, &sin_buf, rope_off)),
        1,
        seq_len,
        h_q,
        h_kv,
        hd,
        kv_off,
    )?;

    ops.split_qkv_rope_bf16(
        &batch,
        qkv_buf.as_slice(),
        q_sep.as_slice(),
        k_tmp.as_slice(),
        v_tmp.as_slice(),
        None,
        1,
        seq_len,
        h_q,
        h_kv,
        hd,
        0,
    )?;
    ops.apply_rope_bf16(
        &batch,
        q_sep.as_slice(),
        &cos_buf,
        &sin_buf,
        1,
        seq_len,
        h_q,
        hd,
        rope_off,
    )?;
    ops.apply_rope_bf16(
        &batch,
        k_tmp.as_slice(),
        &cos_buf,
        &sin_buf,
        1,
        seq_len,
        h_kv,
        hd,
        rope_off,
    )?;
    ops.kv_cache_write_bf16(
        &batch,
        k_tmp.as_slice(),
        v_tmp.as_slice(),
        &k_sep,
        &v_sep,
        seq_len,
        h_kv * hd,
        kv_off,
    )?;
    batch.commit_and_wait()?;

    let q_a: Vec<bf16> = q_fused.read_vec(0, seq_len * h_q * hd)?;
    let q_b: Vec<bf16> = q_sep.read_vec(0, seq_len * h_q * hd)?;
    assert_eq!(q_a, q_b, "fused vs unfused Q must match identically");

    let k_a: Vec<bf16> = k_fused.read_vec(kv_off * h_kv * hd * 2, seq_len * h_kv * hd)?;
    let k_b: Vec<bf16> = k_sep.read_vec(kv_off * h_kv * hd * 2, seq_len * h_kv * hd)?;
    assert_eq!(k_a, k_b, "fused vs unfused K cache must match identically");

    let v_a: Vec<bf16> = v_fused.read_vec(kv_off * h_kv * hd * 2, seq_len * h_kv * hd)?;
    let v_b: Vec<bf16> = v_sep.read_vec(kv_off * h_kv * hd * 2, seq_len * h_kv * hd)?;
    assert_eq!(v_a, v_b, "fused vs unfused V cache must match identically");

    // Also spot-check against CPU formula for Q[0, 0].
    for d in 0..half_d {
        let x0 = qkv_b[d].to_f32();
        let x1 = qkv_b[d + half_d].to_f32();
        let e0 = x0 * cos_f[rope_off * hd + d] - x1 * sin_f[rope_off * hd + d];
        assert!((q_a[d].to_f32() - e0).abs() < 0.02);
    }
    Ok(())
}

#[test]
fn e2e_sdpa_causal_gqa_prefill_plus_incremental_decode_parity() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let h_q = 6usize;
    let h_kv = 2usize;
    let hd = 42usize; // non-power-of-two > 32
    let prefill_len = 5usize;
    let total_len = 7usize;
    let scale = 1.0 / (hd as f32).sqrt();

    let q_all = to_bf16(&det_f32(total_len * h_q * hd, 0.5, 720));
    let k_all = to_bf16(&det_f32(total_len * h_kv * hd, 0.5, 721));
    let v_all = to_bf16(&det_f32(total_len * h_kv * hd, 0.5, 722));

    let k_cache = ctx.alloc_buffer(16 * h_kv * hd * 2)?;
    let v_cache = ctx.alloc_buffer(16 * h_kv * hd * 2)?;

    // Prefill positions 0..5.
    let q_pre = ctx.buffer_from_slice(&q_all[..prefill_len * h_q * hd])?;
    let k_pre = ctx.buffer_from_slice(&k_all[..prefill_len * h_kv * hd])?;
    let v_pre = ctx.buffer_from_slice(&v_all[..prefill_len * h_kv * hd])?;
    let out_pre = ctx.alloc_buffer(prefill_len * h_q * hd * 2)?;

    // Decode positions 5 and 6 one token at a time.
    let q_d5 = ctx.buffer_from_slice(&q_all[5 * h_q * hd..6 * h_q * hd])?;
    let k_d5 = ctx.buffer_from_slice(&k_all[5 * h_kv * hd..6 * h_kv * hd])?;
    let v_d5 = ctx.buffer_from_slice(&v_all[5 * h_kv * hd..6 * h_kv * hd])?;
    let out_d5 = ctx.alloc_buffer(h_q * hd * 2)?;

    let q_d6 = ctx.buffer_from_slice(&q_all[6 * h_q * hd..7 * h_q * hd])?;
    let k_d6 = ctx.buffer_from_slice(&k_all[6 * h_kv * hd..7 * h_kv * hd])?;
    let v_d6 = ctx.buffer_from_slice(&v_all[6 * h_kv * hd..7 * h_kv * hd])?;
    let out_d6 = ctx.alloc_buffer(h_q * hd * 2)?;

    let batch = ctx.begin_batch()?;
    ops.kv_cache_write_bf16(
        &batch,
        k_pre.as_slice(),
        v_pre.as_slice(),
        &k_cache,
        &v_cache,
        prefill_len,
        h_kv * hd,
        0,
    )?;
    ops.sdpa_causal_gqa_bf16(
        &batch,
        q_pre.as_slice(),
        &k_cache,
        &v_cache,
        out_pre.as_slice(),
        prefill_len,
        prefill_len,
        0,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    ops.kv_cache_write_bf16(
        &batch,
        k_d5.as_slice(),
        v_d5.as_slice(),
        &k_cache,
        &v_cache,
        1,
        h_kv * hd,
        5,
    )?;
    ops.sdpa_causal_gqa_bf16(
        &batch,
        q_d5.as_slice(),
        &k_cache,
        &v_cache,
        out_d5.as_slice(),
        1,
        6,
        5,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    ops.kv_cache_write_bf16(
        &batch,
        k_d6.as_slice(),
        v_d6.as_slice(),
        &k_cache,
        &v_cache,
        1,
        h_kv * hd,
        6,
    )?;
    ops.sdpa_causal_gqa_bf16(
        &batch,
        q_d6.as_slice(),
        &k_cache,
        &v_cache,
        out_d6.as_slice(),
        1,
        7,
        6,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;

    let mut got_all = out_pre.read_vec::<bf16>(0, prefill_len * h_q * hd)?;
    got_all.extend(out_d5.read_vec::<bf16>(0, h_q * hd)?);
    got_all.extend(out_d6.read_vec::<bf16>(0, h_q * hd)?);

    let mut max_err = 0.0_f64;
    for qp in 0..total_len {
        for h in 0..h_q {
            let kvh = h / (h_q / h_kv);
            let mut scores = Vec::with_capacity(qp + 1);
            let mut m_val = f64::NEG_INFINITY;
            for kp in 0..=qp {
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    dot += f64::from(q_all[(qp * h_q + h) * hd + d].to_f32())
                        * f64::from(k_all[(kp * h_kv + kvh) * hd + d].to_f32());
                }
                let sc = dot * f64::from(scale);
                m_val = m_val.max(sc);
                scores.push(sc);
            }
            let exps: Vec<f64> = scores.iter().map(|s| (s - m_val).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0_f64;
                for kp in 0..=qp {
                    acc += (exps[kp] / sum) * f64::from(v_all[(kp * h_kv + kvh) * hd + d].to_f32());
                }
                let g = f64::from(got_all[(qp * h_q + h) * hd + d].to_f32());
                max_err = max_err.max((g - acc).abs());
            }
        }
    }
    assert!(max_err < 0.02, "causal GQA incremental max_err={max_err}");
    Ok(())
}

#[test]
fn e2e_sdpa_full_bf16_bidirectional_multibatch_gqa() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let batch_n = 3usize;
    let seq_len = 7usize;
    let h_q = 6usize;
    let h_kv = 3usize;
    let hd = 50usize;
    let scale = 1.0 / (hd as f32).sqrt();

    let q_b = to_bf16(&det_f32(batch_n * seq_len * h_q * hd, 0.5, 730));
    let k_b = to_bf16(&det_f32(batch_n * seq_len * h_kv * hd, 0.5, 731));
    let v_b = to_bf16(&det_f32(batch_n * seq_len * h_kv * hd, 0.5, 732));

    let q_buf = ctx.buffer_from_slice(&q_b)?;
    let k_buf = ctx.buffer_from_slice(&k_b)?;
    let v_buf = ctx.buffer_from_slice(&v_b)?;
    let out_buf = ctx.alloc_buffer(q_b.len() * 2)?;

    let batch = ctx.begin_batch()?;
    ops.sdpa_full_bf16(
        &batch,
        q_buf.as_slice(),
        k_buf.as_slice(),
        v_buf.as_slice(),
        out_buf.as_slice(),
        batch_n,
        seq_len,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;

    let got: Vec<bf16> = out_buf.read_vec(0, q_b.len())?;
    let mut max_err = 0.0_f64;
    for b in 0..batch_n {
        for qp in 0..seq_len {
            for h in 0..h_q {
                let kvh = h / (h_q / h_kv);
                let mut scores = Vec::with_capacity(seq_len);
                let mut m_val = f64::NEG_INFINITY;
                for kp in 0..seq_len {
                    let mut dot = 0.0_f64;
                    for d in 0..hd {
                        let qv = q_b[((b * seq_len + qp) * h_q + h) * hd + d].to_f32();
                        let kv = k_b[((b * seq_len + kp) * h_kv + kvh) * hd + d].to_f32();
                        dot += f64::from(qv) * f64::from(kv);
                    }
                    let sc = dot * f64::from(scale);
                    m_val = m_val.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f64> = scores.iter().map(|s| (s - m_val).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0_f64;
                    for kp in 0..seq_len {
                        let vv = v_b[((b * seq_len + kp) * h_kv + kvh) * hd + d].to_f32();
                        acc += (exps[kp] / sum) * f64::from(vv);
                    }
                    let g = f64::from(got[((b * seq_len + qp) * h_q + h) * hd + d].to_f32());
                    max_err = max_err.max((g - acc).abs());
                }
            }
        }
    }
    assert!(max_err < 0.02, "bidirectional sdpa_full max_err={max_err}");
    Ok(())
}

// ============================================================================
// 4. AudioVaeOps FP32 Kernels Across All Dispatch Paths (7 tests)
// ============================================================================

#[test]
fn e2e_vae_pad_or_concat_left_and_slice_time_f32() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let vae = AudioVaeOps::new(Arc::clone(&ctx))?;

    let left_len = 7usize;
    let t_in = 13usize;
    let ch = 29usize;
    let total_t = left_len + t_in;

    let prev = det_f32(left_len * ch, 1.0, 800);
    let x = det_f32(t_in * ch, 1.0, 801);

    let prev_buf = ctx.buffer_from_slice(&prev)?;
    let x_buf = ctx.buffer_from_slice(&x)?;
    let pad_zero_buf = ctx.alloc_buffer(total_t * ch * 4)?;
    let pad_cat_buf = ctx.alloc_buffer(total_t * ch * 4)?;
    let tail_buf = ctx.alloc_buffer(left_len * ch * 4)?;

    let batch = ctx.begin_batch()?;
    vae.pad_or_concat_left_f32(
        &batch,
        None,
        x_buf.as_slice(),
        pad_zero_buf.as_slice(),
        left_len,
        t_in,
        ch,
    )?;
    vae.pad_or_concat_left_f32(
        &batch,
        Some(prev_buf.as_slice()),
        x_buf.as_slice(),
        pad_cat_buf.as_slice(),
        left_len,
        t_in,
        ch,
    )?;
    vae.slice_time_f32(
        &batch,
        pad_cat_buf.as_slice(),
        tail_buf.as_slice(),
        t_in,
        left_len,
        ch,
    )?;
    batch.commit_and_wait()?;

    let got_z: Vec<f32> = pad_zero_buf.read_vec(0, total_t * ch)?;
    let got_c: Vec<f32> = pad_cat_buf.read_vec(0, total_t * ch)?;
    let got_tail: Vec<f32> = tail_buf.read_vec(0, left_len * ch)?;

    assert!(got_z[..left_len * ch].iter().all(|&v| v == 0.0));
    assert_eq!(&got_z[left_len * ch..], &x[..]);
    assert_eq!(&got_c[..left_len * ch], &prev[..]);
    assert_eq!(&got_c[left_len * ch..], &x[..]);
    assert_eq!(&got_tail[..], &got_c[t_in * ch..]);
    Ok(())
}

#[test]
fn e2e_vae_conv1d_depthwise_dilated_and_bias_parity() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let vae = AudioVaeOps::new(Arc::clone(&ctx))?;

    let c = 37usize;
    let t_in = 41usize;
    for (k, dilation, with_bias) in [(7usize, 1usize, true), (7, 3, false)] {
        let eff_k = (k - 1) * dilation + 1;
        let t_out_exp = t_in - eff_k + 1;
        let x = det_f32(t_in * c, 1.0, 810 + dilation as u64);
        let w = det_f32(c * k, 0.5, 811);
        let bias = det_f32(c, 0.3, 812);

        let x_buf = ctx.buffer_from_slice(&x)?;
        let w_buf = ctx.buffer_from_slice(&w)?;
        let b_buf = ctx.buffer_from_slice(&bias)?;
        let y_buf = ctx.alloc_buffer(t_out_exp * c * 4)?;

        let batch = ctx.begin_batch()?;
        let t_out = vae.conv1d_f32(
            &batch,
            x_buf.as_slice(),
            &w_buf,
            with_bias.then_some(&b_buf),
            y_buf.as_slice(),
            t_in,
            c,
            c,
            k,
            1,
            dilation,
            c,
        )?;
        assert_eq!(t_out, t_out_exp);
        batch.commit_and_wait()?;

        let got: Vec<f32> = y_buf.read_vec(0, t_out * c)?;
        let mut max_err = 0.0_f64;
        for t in 0..t_out {
            for ch in 0..c {
                let mut acc = if with_bias { f64::from(bias[ch]) } else { 0.0 };
                for ki in 0..k {
                    acc += f64::from(x[(t + ki * dilation) * c + ch]) * f64::from(w[ch * k + ki]);
                }
                max_err = max_err.max((f64::from(got[t * c + ch]) - acc).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "dw_conv1d d={dilation} bias={with_bias}: max_err={max_err}"
        );
    }
    Ok(())
}

#[test]
fn e2e_vae_conv1d_pointwise_small_and_tiled_sg_parity() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let vae = AudioVaeOps::new(Arc::clone(&ctx))?;

    // Case 1 hits `conv1d_k1_f32` (c_in < 16); Case 2 & 3 hit `conv1d_k1_sg_f32` with prime dims.
    for (t_in, c_in, c_out, with_bias) in [
        (11usize, 13usize, 11usize, true),
        (37, 53, 41, true),
        (35, 33, 47, false),
    ] {
        let x = det_f32(t_in * c_in, 1.0, 820 + c_in as u64);
        let w = det_f32(c_out * c_in, 0.5, 821);
        let bias = det_f32(c_out, 0.25, 822);

        let x_buf = ctx.buffer_from_slice(&x)?;
        let w_buf = ctx.buffer_from_slice(&w)?;
        let b_buf = ctx.buffer_from_slice(&bias)?;
        let y_buf = ctx.alloc_buffer(t_in * c_out * 4)?;

        let batch = ctx.begin_batch()?;
        let t_out = vae.conv1d_f32(
            &batch,
            x_buf.as_slice(),
            &w_buf,
            with_bias.then_some(&b_buf),
            y_buf.as_slice(),
            t_in,
            c_in,
            c_out,
            1,
            1,
            1,
            1,
        )?;
        assert_eq!(t_out, t_in);
        batch.commit_and_wait()?;

        let got: Vec<f32> = y_buf.read_vec(0, t_in * c_out)?;
        let mut max_err = 0.0_f64;
        for t in 0..t_in {
            for co in 0..c_out {
                let mut acc = if with_bias { f64::from(bias[co]) } else { 0.0 };
                for ci in 0..c_in {
                    acc += f64::from(x[t * c_in + ci]) * f64::from(w[co * c_in + ci]);
                }
                max_err = max_err.max((f64::from(got[t * c_out + co]) - acc).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "k1 conv ({t_in}x{c_in}->{c_out} bias={with_bias}): max_err={max_err}"
        );
    }
    Ok(())
}

#[test]
fn e2e_vae_conv1d_general_grouped_strided_dilated_parity() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let vae = AudioVaeOps::new(Arc::clone(&ctx))?;

    let t_in = 43usize;
    let groups = 3usize;
    let c_in = 15usize;
    let c_out = 21usize;
    let k = 5usize;
    let stride = 3usize;
    let dilation = 2usize;
    let eff_k = (k - 1) * dilation + 1;
    let t_out_exp = (t_in - eff_k) / stride + 1;
    let c_in_g = c_in / groups;
    let c_out_g = c_out / groups;

    let x = det_f32(t_in * c_in, 1.0, 830);
    let w = det_f32(c_out * k * c_in_g, 0.5, 831);
    let bias = det_f32(c_out, 0.3, 832);

    let x_buf = ctx.buffer_from_slice(&x)?;
    let w_buf = ctx.buffer_from_slice(&w)?;
    let b_buf = ctx.buffer_from_slice(&bias)?;
    let y_buf = ctx.alloc_buffer(t_out_exp * c_out * 4)?;

    let batch = ctx.begin_batch()?;
    let t_out = vae.conv1d_f32(
        &batch,
        x_buf.as_slice(),
        &w_buf,
        Some(&b_buf),
        y_buf.as_slice(),
        t_in,
        c_in,
        c_out,
        k,
        stride,
        dilation,
        groups,
    )?;
    assert_eq!(t_out, t_out_exp);
    batch.commit_and_wait()?;

    let got: Vec<f32> = y_buf.read_vec(0, t_out * c_out)?;
    let mut max_err = 0.0_f64;
    for to in 0..t_out {
        for co in 0..c_out {
            let g = co / c_out_g;
            let ci_base = g * c_in_g;
            let mut acc = f64::from(bias[co]);
            for ki in 0..k {
                let ti = to * stride + ki * dilation;
                for ci in 0..c_in_g {
                    let xv = x[ti * c_in + ci_base + ci];
                    let wv = w[(co * k + ki) * c_in_g + ci];
                    acc += f64::from(xv) * f64::from(wv);
                }
            }
            max_err = max_err.max((f64::from(got[to * c_out + co]) - acc).abs());
        }
    }
    assert!(max_err < 1e-4, "general grouped conv1d max_err={max_err}");
    Ok(())
}

#[test]
fn e2e_vae_conv_transpose1d_general_and_tiled_with_left_skip() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let vae = AudioVaeOps::new(Arc::clone(&ctx))?;

    // Case 1: general kernel (c_in < 16); Case 2 & 3: tiled simdgroup kernel with prime dims.
    for (t_in, c_in, c_out, k, stride, left_skip, with_bias) in [
        (7usize, 11usize, 13usize, 7usize, 3usize, 2usize, true),
        (11, 19, 37, 10, 5, 3, true),
        (13, 32, 40, 16, 8, 5, false),
    ] {
        let raw_len = (t_in - 1) * stride + k;
        let t_out_len = raw_len - left_skip - 2;

        let x = det_f32(t_in * c_in, 1.0, 840 + c_in as u64);
        let w = det_f32(c_out * k * c_in, 0.4, 841);
        let bias = det_f32(c_out, 0.25, 842);

        let x_buf = ctx.buffer_from_slice(&x)?;
        let w_buf = ctx.buffer_from_slice(&w)?;
        let b_buf = ctx.buffer_from_slice(&bias)?;
        let y_buf = ctx.alloc_buffer(t_out_len * c_out * 4)?;

        let batch = ctx.begin_batch()?;
        vae.conv_transpose1d_f32(
            &batch,
            x_buf.as_slice(),
            &w_buf,
            with_bias.then_some(&b_buf),
            y_buf.as_slice(),
            t_in,
            t_out_len,
            left_skip,
            c_in,
            c_out,
            k,
            stride,
        )?;
        batch.commit_and_wait()?;

        let got: Vec<f32> = y_buf.read_vec(0, t_out_len * c_out)?;
        let mut max_err = 0.0_f64;
        for out_i in 0..t_out_len {
            let t_raw = left_skip + out_i;
            for co in 0..c_out {
                let mut acc = if with_bias { f64::from(bias[co]) } else { 0.0 };
                let mut ki = t_raw % stride;
                while ki < k {
                    if t_raw >= ki {
                        let ti = (t_raw - ki) / stride;
                        if ti < t_in {
                            for ci in 0..c_in {
                                acc += f64::from(x[ti * c_in + ci])
                                    * f64::from(w[(co * k + ki) * c_in + ci]);
                            }
                        }
                    }
                    ki += stride;
                }
                max_err = max_err.max((f64::from(got[out_i * c_out + co]) - acc).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "conv_transpose1d ({t_in},{c_in}->{c_out},k={k},s={stride},skip={left_skip}): \
             max_err={max_err}"
        );
    }
    Ok(())
}

#[test]
fn e2e_vae_snake1d_add_tanh_and_noise_block_f32() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let vae = AudioVaeOps::new(Arc::clone(&ctx))?;

    let t_len = 17usize;
    let ch = 37usize;
    let total = t_len * ch;

    let mut x = det_f32(total, 2.0, 850);
    x[0] = -100.0;
    x[total - 1] = 100.0;
    let h = det_f32(total, 0.8, 851);
    let noise = det_f32(t_len, 0.5, 852);
    let alpha: Vec<f32> = (0..ch).map(|c| 0.3 + (c as f32) * 0.07).collect();
    let inv_alpha: Vec<f32> = alpha.iter().map(|&a| 1.0 / a).collect();

    let x_buf = ctx.buffer_from_slice(&x)?;
    let h_buf = ctx.buffer_from_slice(&h)?;
    let noise_buf = ctx.buffer_from_slice(&noise)?;
    let alpha_buf = ctx.buffer_from_slice(&alpha)?;
    let inv_buf = ctx.buffer_from_slice(&inv_alpha)?;

    let snake_out = ctx.alloc_buffer(total * 4)?;
    let add_out = ctx.alloc_buffer(total * 4)?;
    let tanh_out = ctx.alloc_buffer(total * 4)?;
    let nb_out = ctx.alloc_buffer(total * 4)?;

    let batch = ctx.begin_batch()?;
    vae.snake1d_f32(
        &batch,
        x_buf.as_slice(),
        &alpha_buf,
        &inv_buf,
        snake_out.as_slice(),
        t_len,
        ch,
    )?;
    vae.add_f32(
        &batch,
        x_buf.as_slice(),
        h_buf.as_slice(),
        add_out.as_slice(),
        total,
    )?;
    vae.tanh_f32(&batch, x_buf.as_slice(), tanh_out.as_slice(), total)?;
    vae.noise_block_f32(
        &batch,
        x_buf.as_slice(),
        h_buf.as_slice(),
        noise_buf.as_slice(),
        nb_out.as_slice(),
        t_len,
        ch,
    )?;
    batch.commit_and_wait()?;

    let g_snake: Vec<f32> = snake_out.read_vec(0, total)?;
    let g_add: Vec<f32> = add_out.read_vec(0, total)?;
    let g_tanh: Vec<f32> = tanh_out.read_vec(0, total)?;
    let g_nb: Vec<f32> = nb_out.read_vec(0, total)?;

    for (t, &noise_t) in noise.iter().enumerate().take(t_len) {
        for c in 0..ch {
            let idx = t * ch + c;
            let s = (f64::from(alpha[c]) * f64::from(x[idx])).sin();
            let exp_sn = f64::from(x[idx]) + f64::from(inv_alpha[c]) * s * s;
            assert!((f64::from(g_snake[idx]) - exp_sn).abs() < 1e-4);
            assert!((g_add[idx] - (x[idx] + h[idx])).abs() < 1e-5);
            let exp_th = x[idx].clamp(-20.0, 20.0).tanh();
            assert!((g_tanh[idx] - exp_th).abs() < 1e-5 && g_tanh[idx].is_finite());
            let exp_nb = x[idx] + noise_t * h[idx];
            assert!((g_nb[idx] - exp_nb).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn e2e_vae_sr_cond_scale_bias_add_and_concat_f32() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let vae = AudioVaeOps::new(Arc::clone(&ctx))?;

    let t_len = 13usize;
    let c_in = 23usize;
    let cond_dim = 17usize;
    let buckets = 4usize;

    let x = det_f32(t_len * c_in, 1.0, 860);
    let scale_emb = det_f32(buckets * c_in, 1.2, 861);
    let bias_emb = det_f32(buckets * c_in, 0.5, 862);
    let cat_emb = det_f32(buckets * cond_dim, 0.9, 863);

    let x_buf = ctx.buffer_from_slice(&x)?;
    let sc_buf = ctx.buffer_from_slice(&scale_emb)?;
    let bi_buf = ctx.buffer_from_slice(&bias_emb)?;
    let cat_buf = ctx.buffer_from_slice(&cat_emb)?;

    let out_sb = ctx.alloc_buffer(t_len * c_in * 4)?;
    let out_add = ctx.alloc_buffer(t_len * c_in * 4)?;
    let out_cat = ctx.alloc_buffer(t_len * (c_in + cond_dim) * 4)?;

    for sr_idx in [0usize, 2, 3] {
        let batch = ctx.begin_batch()?;
        vae.sr_cond_scale_bias_f32(
            &batch,
            x_buf.as_slice(),
            &sc_buf,
            &bi_buf,
            out_sb.as_slice(),
            t_len,
            c_in,
            sr_idx,
        )?;
        vae.sr_cond_add_f32(
            &batch,
            x_buf.as_slice(),
            &bi_buf,
            out_add.as_slice(),
            t_len,
            c_in,
            sr_idx,
        )?;
        vae.sr_cond_concat_f32(
            &batch,
            x_buf.as_slice(),
            &cat_buf,
            out_cat.as_slice(),
            t_len,
            c_in,
            cond_dim,
            sr_idx,
        )?;
        batch.commit_and_wait()?;

        let g_sb: Vec<f32> = out_sb.read_vec(0, t_len * c_in)?;
        let g_add: Vec<f32> = out_add.read_vec(0, t_len * c_in)?;
        let g_cat: Vec<f32> = out_cat.read_vec(0, t_len * (c_in + cond_dim))?;

        for t in 0..t_len {
            for c in 0..c_in {
                let idx = t * c_in + c;
                let e_idx = sr_idx * c_in + c;
                let exp_sb = x[idx] * scale_emb[e_idx] + bias_emb[e_idx];
                assert!((g_sb[idx] - exp_sb).abs() < 1e-5);
                assert!((g_add[idx] - (x[idx] + bias_emb[e_idx])).abs() < 1e-5);
                assert_eq!(g_cat[t * (c_in + cond_dim) + c], x[idx]);
            }
            for d in 0..cond_dim {
                assert_eq!(
                    g_cat[t * (c_in + cond_dim) + c_in + d],
                    cat_emb[sr_idx * cond_dim + d]
                );
            }
        }
    }
    Ok(())
}

// ============================================================================
// 5. Bounds, Alignment & Parameter Error Rejection (1 comprehensive test)
// ============================================================================

#[test]
fn e2e_bounds_alignment_and_param_error_rejection() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;
    let vae = AudioVaeOps::new(Arc::clone(&ctx))?;

    let tiny = ctx.alloc_buffer(16)?;
    let big = ctx.alloc_buffer(4096)?;
    let batch = ctx.begin_batch()?;

    // MetalOps rejections
    assert!(matches!(
        ops.fsq_tanh_round_bf16(&batch, tiny.as_slice(), big.as_slice(), 9.0, 100),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.gather_seq_pos_bf16(&batch, big.as_slice(), big.as_slice(), 1, 4, 8, 4),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.slice_seq_tail_bf16(&batch, big.as_slice(), big.as_slice(), 1, 8, 5, 4, 8),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.apply_rope_bf16(&batch, big.as_slice(), &big, &big, 1, 2, 2, 15, 0),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.apply_rope_bf16(&batch, big.as_slice(), &tiny, &big, 1, 2, 2, 16, 0),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.split_qkv_rope_bf16(
            &batch,
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            None,
            1,
            2,
            2,
            2,
            0,
            0
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.kv_cache_write_bf16(
            &batch,
            big.as_slice(),
            big.as_slice(),
            &tiny,
            &big,
            4,
            16,
            0
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.sdpa_causal_gqa_bf16(
            &batch,
            big.as_slice(),
            &big,
            &big,
            big.as_slice(),
            2,
            2,
            0,
            5,
            2,
            16,
            0.25
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.sdpa_causal_gqa_bf16(
            &batch,
            big.as_slice(),
            &big,
            &big,
            big.as_slice(),
            2,
            2,
            0,
            4,
            2,
            260,
            0.25
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        ops.sdpa_full_bf16(
            &batch,
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            big.as_slice(),
            1,
            2,
            4,
            0,
            16,
            0.25
        ),
        Err(MetalError::Shape(_))
    ));

    // AudioVaeOps rejections
    assert!(matches!(
        vae.conv1d_f32(
            &batch,
            big.as_slice(),
            &big,
            None,
            big.as_slice(),
            10,
            4,
            4,
            0,
            1,
            1,
            1
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        vae.conv1d_f32(
            &batch,
            big.as_slice(),
            &big,
            None,
            big.as_slice(),
            10,
            5,
            4,
            3,
            1,
            1,
            2
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        vae.conv1d_f32(
            &batch,
            big.as_slice(),
            &big,
            None,
            big.as_slice(),
            2,
            4,
            4,
            5,
            1,
            1,
            1
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        vae.conv1d_f32(
            &batch,
            big.as_slice(),
            &tiny,
            None,
            big.as_slice(),
            10,
            8,
            8,
            3,
            1,
            1,
            1
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        vae.conv_transpose1d_f32(
            &batch,
            big.as_slice(),
            &big,
            None,
            big.as_slice(),
            2,
            100,
            0,
            4,
            4,
            4,
            2
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        vae.sr_cond_scale_bias_f32(
            &batch,
            big.as_slice(),
            &tiny,
            &big,
            big.as_slice(),
            2,
            16,
            1
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        vae.sr_cond_add_f32(&batch, big.as_slice(), &tiny, big.as_slice(), 2, 16, 1),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        vae.sr_cond_concat_f32(&batch, big.as_slice(), &tiny, big.as_slice(), 2, 8, 16, 1),
        Err(MetalError::Shape(_))
    ));

    // Unaligned slice offset rejected.
    let unaligned_bf16 = big.subslice(1, 32)?;
    assert!(matches!(
        ops.fsq_tanh_round_bf16(&batch, unaligned_bf16, big.as_slice(), 4.0, 4),
        Err(MetalError::Shape(_))
    ));
    let unaligned_f32 = big.subslice(2, 32)?;
    assert!(matches!(
        vae.add_f32(&batch, unaligned_f32, big.as_slice(), big.as_slice(), 4),
        Err(MetalError::Shape(_))
    ));

    batch.commit_and_wait()?;
    Ok(())
}

#[test]
fn e2e_devpos_devlen_sdpa_and_copy_bf16_16step_parity() -> TestResult {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(Arc::clone(&ctx))?;

    let (num_heads, num_kv_heads, head_dim) = (4usize, 2usize, 64usize);
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let max_seq = 32usize;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let cos_vals: Vec<f32> = (0..max_seq * head_dim)
        .map(|i| ((i as f32) * 0.017).cos())
        .collect();
    let sin_vals: Vec<f32> = (0..max_seq * head_dim)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let cos_buf = ctx.buffer_from_slice(&cos_vals)?;
    let sin_buf = ctx.buffer_from_slice(&sin_vals)?;

    let k_ref = ctx.alloc_buffer(max_seq * kv_dim * 2)?;
    let v_ref = ctx.alloc_buffer(max_seq * kv_dim * 2)?;
    let q_ref = ctx.alloc_buffer(q_dim * 2)?;
    let out_ref = ctx.alloc_buffer(q_dim * 2)?;

    let k_dev = ctx.alloc_buffer(max_seq * kv_dim * 2)?;
    let v_dev = ctx.alloc_buffer(max_seq * kv_dim * 2)?;
    let q_dev = ctx.alloc_buffer(q_dim * 2)?;
    let out_dev = ctx.alloc_buffer(q_dim * 2)?;
    let out_copied = ctx.alloc_buffer(q_dim * 2)?;
    let mut pos_dev = ctx.alloc_buffer(4)?;
    let mut kv_len_dev = ctx.alloc_buffer(4)?;

    for step in 0..16usize {
        let qkv_b = to_bf16(&det_f32(qkv_dim, 0.5, 8100 + step as u64));
        let qkv_buf = ctx.buffer_from_slice(&qkv_b)?;
        pos_dev.write_slice(0, &[step as u32])?;
        kv_len_dev.write_slice(0, &[(step + 1) as u32])?;

        let batch = ctx.begin_batch()?;
        ops.split_qkv_rope_bf16(
            &batch,
            qkv_buf.as_slice(),
            q_ref.as_slice(),
            k_ref.as_slice(),
            v_ref.as_slice(),
            Some((&cos_buf, &sin_buf, step)),
            1,
            1,
            num_heads,
            num_kv_heads,
            head_dim,
            step,
        )?;
        ops.sdpa_causal_gqa_bf16(
            &batch,
            q_ref.as_slice(),
            &k_ref,
            &v_ref,
            out_ref.as_slice(),
            1,
            step + 1,
            step,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )?;
        ops.split_qkv_rope_devpos_bf16(
            &batch,
            qkv_buf.as_slice(),
            q_dev.as_slice(),
            k_dev.as_slice(),
            v_dev.as_slice(),
            Some((&cos_buf, &sin_buf)),
            &pos_dev,
            1,
            1,
            num_heads,
            num_kv_heads,
            head_dim,
        )?;
        ops.sdpa_causal_gqa_devlen_bf16(
            &batch,
            q_dev.as_slice(),
            &k_dev,
            &v_dev,
            out_dev.as_slice(),
            &kv_len_dev,
            &pos_dev,
            1,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )?;
        ops.copy_bf16(&batch, out_dev.as_slice(), out_copied.as_slice(), q_dim)?;
        batch.commit_and_wait()?;

        let got_ref: Vec<bf16> = out_ref.read_vec(0, q_dim)?;
        let got_dev: Vec<bf16> = out_dev.read_vec(0, q_dim)?;
        let got_cpy: Vec<bf16> = out_copied.read_vec(0, q_dim)?;
        assert_eq!(
            got_cpy, got_dev,
            "copy_bf16 must be bit-exact at step {step}"
        );
        for (i, (a, b)) in got_ref.iter().zip(got_dev.iter()).enumerate() {
            assert!(
                (a.to_f32() - b.to_f32()).abs() < 1e-3,
                "step {step} idx {i}: scalar={} vs devpos={}",
                a.to_f32(),
                b.to_f32()
            );
        }
    }
    Ok(())
}
