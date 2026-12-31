//! Numerical parity tests for [`tensa_ops::SharedQuantOps`] (`clade:DES-479` Phase 1).
#![forbid(unsafe_code)]

#[cfg(any(target_os = "macos", feature = "cuda"))]
mod gpu_parity {
    use std::sync::Arc;

    use half::bf16;
    use tensa_core::{
        Backend, CommandList, DeviceBuffer, DeviceView, Placement, QuantWeight, Result,
    };
    use tensa_ops::{LM_HEAD_ARGMAX_MAX_TGS, SharedOpsLibrary, SharedQuantOps};

    #[cfg(feature = "cuda")]
    type TestBackend = tensa_cuda::CudaContext;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    type TestBackend = tensa_metal::MetalContext;

    fn load_ops() -> Result<(Arc<TestBackend>, SharedQuantOps<TestBackend>)> {
        #[cfg(feature = "cuda")]
        let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let dev = Arc::new(tensa_metal::MetalContext::new()?);
        let lib = SharedOpsLibrary::load(Arc::clone(&dev))?;
        let ops = SharedQuantOps::from_library(dev.as_ref(), lib.library())?;
        Ok((dev, ops))
    }

    fn bf16_to_bytes(vals: &[bf16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_bf16(bytes: &[u8]) -> Vec<bf16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c))
            .collect()
    }

    fn pseudo_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
                bf16::from_f32((u * 2.0 - 1.0) * scale)
            })
            .collect()
    }

    fn gelu_tanh(g: f32) -> f32 {
        let inner = (0.044_715_f32 * g * g * g + g) * 0.797_884_6_f32;
        let clamped = inner.clamp(-15.0, 15.0);
        0.5 * g * (1.0 + clamped.tanh())
    }

    // Pack one bit at a time, independently of the vectorized GPU extraction.
    fn packed_fixture(
        dev: &TestBackend,
        bits: usize,
        gs: usize,
        n: usize,
        k: usize,
    ) -> Result<(QuantWeight<TestBackend>, Vec<f32>)> {
        let mut raw = vec![0u8; n * k * bits / 8];
        let mut dense = Vec::new();
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        for i in 0..n * k {
            let g = i / gs;
            let scale = ((g % 3) + 1) as f32 / 128.0;
            let bias = -((g % 7 + 1) as f32) / 16.0;
            if i % gs == 0 {
                scales.push(bf16::from_f32(scale));
                biases.push(bf16::from_f32(bias));
            }
            let code = (i * 23 + i / 11 + (i / 7) * 13) % (1 << bits);
            for j in 0..bits {
                let b = i * bits + j;
                raw[b / 8] |= (((code >> j) & 1) as u8) << (b % 8);
            }
            dense.push(code as f32 * scale + bias);
        }
        Ok((
            QuantWeight {
                w_q: dev.device_buffer_from_slice(&raw)?,
                scales: dev.device_buffer_from_slice(&bf16_to_bytes(&scales))?,
                biases: dev.device_buffer_from_slice(&bf16_to_bytes(&biases))?,
                out_dim: n as u32,
                in_dim: k as u32,
                bits: bits as u32,
                group_size: gs as u32,
            },
            dense,
        ))
    }

    #[test]
    fn packed_q5_q6_forward_matches_cpu() -> Result<()> {
        let (dev, ops) = load_ops()?;
        // Dyadic inputs keep the CPU dot product exact through the final BF16 round.
        let (k, n) = (384, 70);
        let inputs: Vec<_> = (0..35 * k)
            .map(|i| bf16::from_f32(((i * 13 + i / 9) % 17) as f32 / 16.0 - 0.5))
            .collect();
        let x = dev.device_buffer_from_slice(&bf16_to_bytes(&inputs))?;
        let ids = dev.device_buffer_from_slice(&[69_i32, 1, -1, 70])?;
        for bits in [5, 6] {
            for gs in [32, 64, 128] {
                let (qw, dense) = packed_fixture(&dev, bits, gs, n, k)?;
                let w = qw.as_view();
                let mut reference = Vec::new();
                for row in inputs.chunks_exact(k) {
                    for weight in dense.chunks_exact(k) {
                        reference.push(bf16::from_f32(
                            row.iter().zip(weight).map(|(a, b)| a.to_f32() * b).sum(),
                        ));
                    }
                }
                for m in [1, 3, 35] {
                    let y = dev.alloc_buffer(m * n * 2, Placement::Host)?;
                    let mut batch = dev.begin_batch()?;
                    ops.linear_affine_quantized(&mut batch, x.view(), w, y.view(), m as u32)?;
                    batch.commit_and_wait()?;
                    for (i, v) in bytes_to_bf16(y.as_bytes()?).iter().enumerate() {
                        assert_eq!(*v, reference[i], "bits={bits}, gs={gs}, m={m}, i={i}");
                    }
                }

                let alloc = |len| dev.alloc_buffer(len, Placement::Host);
                let embed = alloc(4 * k * 2)?;
                let gate = alloc(n)?;
                let ple = alloc(n * 2)?;
                let vals = alloc(LM_HEAD_ARGMAX_MAX_TGS * 4)?;
                let idxs = alloc(LM_HEAD_ARGMAX_MAX_TGS * 4)?;
                let top = alloc(4)?;
                let mut batch = dev.begin_batch()?;
                ops.embed_lookup_affine_quantized(&mut batch, ids.view(), w, embed.view(), 4, 0.5)?;
                ops.qmv_geglu_quantized(&mut batch, x.view(), w, gate.view())?;
                ops.qmv_geglu_mul_quantized(&mut batch, x.view(), w, x.view(), ple.view())?;
                ops.lm_head_argmax_quantized(
                    &mut batch,
                    x.view(),
                    w,
                    vals.view(),
                    idxs.view(),
                    top.view(),
                )?;
                batch.commit_and_wait()?;
                for (row, id) in bytes_to_bf16(embed.as_bytes()?)
                    .chunks_exact(k)
                    .zip([69, 1, 0, 0])
                {
                    for i in 0..k {
                        assert_eq!(row[i], bf16::from_f32(dense[id * k + i] * 0.5));
                    }
                }
                for (out, mul) in [(&gate, &reference[n / 2..n]), (&ple, &inputs[..n])] {
                    for (i, v) in bytes_to_bf16(out.as_bytes()?).iter().enumerate() {
                        let expected = gelu_tanh(reference[i].to_f32()) * mul[i].to_f32();
                        assert!((v.to_f32() - expected).abs() <= 0.01 * expected.abs().max(1.0));
                    }
                }
                let expected = (0..n)
                    .reduce(|a, b| if reference[b] > reference[a] { b } else { a })
                    .unwrap_or(0);
                assert_eq!(top.as_bytes()?, (expected as u32).to_le_bytes());
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_handle_unaligned_input_for_packed_q5_q6() -> Result<()> {
        let (dev, ops) = load_ops()?;
        let (k, n) = (384, 70);
        let mut padded = vec![bf16::ZERO];
        padded.extend(
            (0..35 * k).map(|i| bf16::from_f32(((i * 13 + i / 9) % 17) as f32 / 16.0 - 0.5)),
        );
        let x_buf = dev.device_buffer_from_slice(&bf16_to_bytes(&padded))?;
        let inputs = &padded[1..];
        for bits in [5, 6] {
            let (qw, dense) = packed_fixture(&dev, bits, 64, n, k)?;
            let w = qw.as_view();
            let mut reference = Vec::new();
            for row in inputs.chunks_exact(k) {
                for weight in dense.chunks_exact(k) {
                    reference.push(bf16::from_f32(
                        row.iter().zip(weight).map(|(a, b)| a.to_f32() * b).sum(),
                    ));
                }
            }
            for m in [1, 3, 35] {
                let x_unaligned = x_buf.view().subslice(2, m * k * 2)?;
                let y = dev.alloc_buffer(m * n * 2, Placement::Host)?;
                let mut batch = dev.begin_batch()?;
                ops.linear_affine_quantized(&mut batch, x_unaligned, w, y.view(), m as u32)?;
                batch.commit_and_wait()?;
                for (i, v) in bytes_to_bf16(y.as_bytes()?).iter().enumerate() {
                    assert_eq!(*v, reference[i], "unaligned bits={bits}, m={m}, i={i}");
                }
            }
            let x1 = x_buf.view().subslice(2, k * 2)?;
            let gate = dev.alloc_buffer(n, Placement::Host)?;
            let ple = dev.alloc_buffer(n * 2, Placement::Host)?;
            let vals = dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Host)?;
            let idxs = dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Host)?;
            let top = dev.alloc_buffer(4, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.qmv_geglu_quantized(&mut batch, x1, w, gate.view())?;
            ops.qmv_geglu_mul_quantized(&mut batch, x1, w, x1, ple.view())?;
            ops.lm_head_argmax_quantized(&mut batch, x1, w, vals.view(), idxs.view(), top.view())?;
            batch.commit_and_wait()?;
            for (out, mul) in [(&gate, &reference[n / 2..n]), (&ple, &inputs[..n])] {
                for (i, v) in bytes_to_bf16(out.as_bytes()?).iter().enumerate() {
                    let expected = gelu_tanh(reference[i].to_f32()) * mul[i].to_f32();
                    assert!((v.to_f32() - expected).abs() <= 0.01 * expected.abs().max(1.0));
                }
            }
            let expected = (0..n)
                .reduce(|a, b| if reference[b] > reference[a] { b } else { a })
                .unwrap_or(0);
            assert_eq!(top.as_bytes()?, (expected as u32).to_le_bytes());
        }
        Ok(())
    }

    #[test]
    fn test_should_match_cpu_for_strided_mixed_width_linear() -> Result<()> {
        let (dev, ops) = load_ops()?;
        let k = 256;
        let parts_spec = [(4_usize, 13_usize), (5, 17), (6, 19), (8, 21)];
        let total_n: usize = parts_spec.iter().map(|&(_, n)| n).sum();
        let inputs: Vec<_> = (0..35 * k)
            .map(|i| bf16::from_f32(((i * 7 + i / 5) % 15) as f32 / 16.0 - 0.5))
            .collect();
        let x = dev.device_buffer_from_slice(&bf16_to_bytes(&inputs))?;
        let mut weights = Vec::new();
        let mut dense_rows = Vec::new();
        for &(bits, part_n) in &parts_spec {
            let (qw, dense) = packed_fixture(&dev, bits, 64, part_n, k)?;
            weights.push(qw);
            dense_rows.extend_from_slice(&dense);
        }
        let mut ref_f32 = Vec::new();
        let mut ref_bf16_w = Vec::new();
        for row in inputs.chunks_exact(k) {
            for weight in dense_rows.chunks_exact(k) {
                ref_f32.push(bf16::from_f32(
                    row.iter().zip(weight).map(|(a, b)| a.to_f32() * b).sum(),
                ));
                ref_bf16_w.push(bf16::from_f32(
                    row.iter()
                        .zip(weight)
                        .map(|(a, b)| a.to_f32() * bf16::from_f32(*b).to_f32())
                        .sum(),
                ));
            }
        }
        for m in [1_usize, 3, 35] {
            let y = dev.alloc_buffer(m * total_n * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            let mut col_offset = 0_u32;
            for qw in &weights {
                ops.linear_affine_quantized_strided(
                    &mut batch,
                    x.view(),
                    qw.as_view(),
                    y.view(),
                    m as u32,
                    total_n as u32,
                    col_offset,
                )?;
                col_offset += qw.out_dim;
            }
            batch.commit_and_wait()?;
            // CUDA `qmm_affine_*` dequantizes weights into BF16 SMEM before MMA; Metal keeps FP32.
            let expected = if cfg!(feature = "cuda") && m > 1 {
                &ref_bf16_w
            } else {
                &ref_f32
            };
            for (i, v) in bytes_to_bf16(y.as_bytes()?).iter().enumerate() {
                assert_eq!(*v, expected[i], "strided mixed m={m}, i={i}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_match_unfused_qmv_geglu_for_q8_and_q4() -> Result<()> {
        let (dev, ops) = load_ops()?;
        for bits in [8_u32, 4_u32] {
            for group_size in [32_u32, 64_u32, 128_u32] {
                let k = 256_usize;
                let inter = 131_usize; // deliberately non-multiple of 8
                let x = pseudo_bf16(k, 11 + u64::from(bits), 0.7);
                let w_bf16 = pseudo_bf16(2 * inter * k, 97 + u64::from(group_size), 0.5);
                let w_bytes = bf16_to_bytes(&w_bf16);
                let qw = QuantWeight::from_bf16_bytes(
                    dev.as_ref(),
                    &w_bytes,
                    2 * inter,
                    k,
                    bits,
                    group_size,
                )?;

                let x_buf = dev.device_buffer_from_slice(&bf16_to_bytes(&x))?;
                let unfused_buf = dev.alloc_buffer(2 * inter * 2, Placement::Host)?;
                let fused_buf = dev.alloc_buffer(inter * 2, Placement::Host)?;

                let mut batch = dev.begin_batch()?;
                ops.linear_affine_quantized(
                    &mut batch,
                    x_buf.view(),
                    qw.as_view(),
                    unfused_buf.view(),
                    1,
                )?;
                ops.qmv_geglu_quantized(&mut batch, x_buf.view(), qw.as_view(), fused_buf.view())?;
                batch.commit_and_wait()?;

                let unfused = bytes_to_bf16(unfused_buf.as_bytes()?);
                let fused = bytes_to_bf16(fused_buf.as_bytes()?);
                for i in 0..inter {
                    let g = unfused[i].to_f32();
                    let u = unfused[inter + i].to_f32();
                    let expected = bf16::from_f32(gelu_tanh(g) * u).to_f32();
                    let actual = fused[i].to_f32();
                    let diff = (expected - actual).abs();
                    assert!(
                        diff <= 1e-2 * expected.abs().max(1.0),
                        "bits={bits} gs={group_size} i={i}: expected={expected} actual={actual} \
                         diff={diff}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_match_exact_lm_head_argmax_for_bf16_q8_and_q4() -> Result<()> {
        let (dev, ops) = load_ops()?;
        let k = 256_usize;
        let vocab = 4099_usize; // non-power-of-two large vocab
        let x = pseudo_bf16(k, 42, 0.5);
        let mut w_bf16 = pseudo_bf16(vocab * k, 1337, 0.25);

        // Plant a clear unique winner at a high odd index so every TG reduction path is exercised.
        let target_idx = 3197_usize;
        for c in 0..k {
            w_bf16[target_idx * k + c] = bf16::from_f32(x[c].to_f32().signum() * 1.5);
        }

        let x_buf = dev.device_buffer_from_slice(&bf16_to_bytes(&x))?;
        let w_bytes = bf16_to_bytes(&w_bf16);
        let w_buf = dev.device_buffer_from_slice(&w_bytes)?;
        let p_vals = dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?;
        let p_idxs = dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?;
        let out_idx = dev.alloc_buffer(4, Placement::Host)?;

        // 1. BF16
        let mut batch = dev.begin_batch()?;
        ops.lm_head_argmax_bf16(
            &mut batch,
            x_buf.view(),
            w_buf.view(),
            p_vals.view(),
            p_idxs.view(),
            out_idx.view(),
            vocab as u32,
            k as u32,
        )?;
        batch.commit_and_wait()?;
        let got_bf16: u32 = out_idx.read_scalar(0)?;
        assert_eq!(got_bf16 as usize, target_idx);

        // 2. Q8 and Q4
        for bits in [8_u32, 4_u32] {
            let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes, vocab, k, bits, 64)?;
            let mut batch = dev.begin_batch()?;
            ops.lm_head_argmax_quantized(
                &mut batch,
                x_buf.view(),
                qw.as_view(),
                p_vals.view(),
                p_idxs.view(),
                out_idx.view(),
            )?;
            batch.commit_and_wait()?;
            let got: u32 = out_idx.read_scalar(0)?;
            assert_eq!(got as usize, target_idx, "bits={bits}");
        }

        // 3. Fused sparse `allow_mask` argmax (denying `target_idx`, allowing a narrow subset).
        let allowed_alt = 19usize;
        let allowed_top = 413usize;
        for row_idx in [allowed_alt, allowed_top] {
            let gain = if row_idx == allowed_top { 1.5 } else { 0.8 };
            for i in 0..k {
                w_bf16[row_idx * k + i] = bf16::from_f32(x[i].to_f32() * gain);
            }
        }
        let w_bytes2 = bf16_to_bytes(&w_bf16);
        let w_buf2 = dev.device_buffer_from_slice(&w_bytes2)?;
        let mut mask_words = vec![0u32; vocab.div_ceil(32)];
        mask_words[allowed_alt / 32] |= 1u32 << (allowed_alt % 32);
        mask_words[allowed_top / 32] |= 1u32 << (allowed_top % 32);
        let mask_buf = dev.device_buffer_from_slice(&mask_words)?;

        if ops.has_masked_lm_head_argmax(None) {
            let mut batch = dev.begin_batch()?;
            ops.lm_head_argmax_bf16_masked(
                &mut batch,
                x_buf.view(),
                w_buf2.view(),
                mask_buf.view(),
                p_vals.view(),
                p_idxs.view(),
                out_idx.view(),
                vocab as u32,
                k as u32,
            )?;
            batch.commit_and_wait()?;
            let got: u32 = out_idx.read_scalar(0)?;
            assert_eq!(got as usize, allowed_top, "masked BF16 argmax mismatch");
        }
        for bits in [8_u32, 4_u32] {
            if ops.has_masked_lm_head_argmax(Some(bits)) {
                let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes2, vocab, k, bits, 64)?;
                let mut batch = dev.begin_batch()?;
                ops.lm_head_argmax_quantized_masked(
                    &mut batch,
                    x_buf.view(),
                    qw.as_view(),
                    mask_buf.view(),
                    p_vals.view(),
                    p_idxs.view(),
                    out_idx.view(),
                )?;
                batch.commit_and_wait()?;
                let got: u32 = out_idx.read_scalar(0)?;
                assert_eq!(got as usize, allowed_top, "masked Q{bits} argmax mismatch");
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_match_cpu_for_q4_smallm_and_medm_all_groups() -> Result<()> {
        let (dev, ops) = load_ops()?;
        // Exercises `qmv_affine_4b` (m=1), `qmv_affine_4b_smallm` (m=2..=8), `qmv_affine_4b_medm`
        // (m=9..=16), and `qmm_affine_4b` (m=35) across all affine group sizes {32, 64, 128} and
        // both aligned (k=512, n=130) and non-power-of-two (k=384, n=70) shapes.
        for (k, n) in [(384_usize, 70_usize), (512, 130)] {
            let max_m = 35_usize;
            let inputs: Vec<_> = (0..max_m * k)
                .map(|i| bf16::from_f32(((i * 17 + i / 11) % 15) as f32 / 16.0 - 0.5))
                .collect();
            let x = dev.device_buffer_from_slice(&bf16_to_bytes(&inputs))?;
            for gs in [32_usize, 64, 128] {
                let (qw, dense) = packed_fixture(&dev, 4, gs, n, k)?;
                let w = qw.as_view();
                let mut ref_f32 = Vec::with_capacity(max_m * n);
                let mut ref_bf16_w = Vec::with_capacity(max_m * n);
                for row in inputs.chunks_exact(k) {
                    for weight in dense.chunks_exact(k) {
                        ref_f32.push(bf16::from_f32(
                            row.iter().zip(weight).map(|(a, b)| a.to_f32() * b).sum(),
                        ));
                        ref_bf16_w.push(bf16::from_f32(
                            row.iter()
                                .zip(weight)
                                .map(|(a, b)| a.to_f32() * bf16::from_f32(*b).to_f32())
                                .sum(),
                        ));
                    }
                }
                for m in [1_usize, 2, 3, 4, 8, 9, 12, 16, 35] {
                    let y = dev.alloc_buffer(m * n * 2, Placement::Host)?;
                    let mut batch = dev.begin_batch()?;
                    ops.linear_affine_quantized(&mut batch, x.view(), w, y.view(), m as u32)?;
                    batch.commit_and_wait()?;
                    let got = bytes_to_bf16(y.as_bytes()?);
                    let expected = if cfg!(feature = "cuda") && m > 16 {
                        &ref_bf16_w[..m * n]
                    } else {
                        &ref_f32[..m * n]
                    };
                    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                        let diff = (g.to_f32() - e.to_f32()).abs();
                        assert!(
                            diff <= 2e-2 * e.to_f32().abs().max(1.0),
                            "q4 k={k} n={n} gs={gs} m={m} i={i}: got={g} expected={e} diff={diff}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_should_match_cpu_for_linear_bf16_cuda_all_small_and_medium_m() -> Result<()> {
        let (dev, ops) = load_ops()?;
        // Regression test covering every `m` in `1..=16` across:
        // - `(k=128, n=8)`  : small-N MoE router shape (`n < 64`, exercises `bf16_gemv_smallm` for
        //   `2..=8` and `bf16_gemv_medm` for `9..=16`; previously `m=7,8` hit `bf16_gemv_medm`
        //   which only handles `9..=16` and was a no-op!).
        // - `(k=128, n=128)`: `bf16_gemm_m16n8_tc` path (`4..=16`).
        // - `(k=96,  n=128)`: non-64-aligned K fallback to `smallm` (`2..=8`) / `medm` (`9..=16`).
        for &(k, n) in &[(128_usize, 8_usize), (128, 128), (96, 128)] {
            let max_m = 16_usize;
            let x_vals = pseudo_bf16(max_m * k, 0x1001 + (k as u64) * 31 + n as u64, 0.5);
            let w_vals = pseudo_bf16(n * k, 0x2002 + (k as u64) * 17 + n as u64, 0.5);
            let x_buf = dev.device_buffer_from_slice(&bf16_to_bytes(&x_vals))?;
            let w_buf = dev.device_buffer_from_slice(&bf16_to_bytes(&w_vals))?;

            let mut ref_y = Vec::with_capacity(max_m * n);
            for r in 0..max_m {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for j in 0..k {
                        acc += x_vals[r * k + j].to_f32() * w_vals[c * k + j].to_f32();
                    }
                    ref_y.push(acc);
                }
            }

            // Initialize output with non-zero sentinel so any silent no-op kernel fails loudly.
            let sentinel = vec![bf16::from_f32(123.5); max_m * n];
            let sentinel_bytes = bf16_to_bytes(&sentinel);
            for m in 1..=max_m {
                let mut y_buf = dev.alloc_buffer(m * n * 2, Placement::Host)?;
                y_buf
                    .as_mut_bytes()?
                    .copy_from_slice(&sentinel_bytes[..m * n * 2]);
                let mut batch = dev.begin_batch()?;
                let dispatched = ops.linear_bf16_cuda(
                    &mut batch,
                    x_buf.view(),
                    w_buf.view(),
                    y_buf.view(),
                    m,
                    k,
                    n,
                )?;
                assert!(dispatched);
                batch.commit_and_wait()?;
                let got = bytes_to_bf16(y_buf.as_bytes()?);
                for (i, (&g, &e)) in got.iter().zip(ref_y[..m * n].iter()).enumerate() {
                    let diff = (g.to_f32() - e).abs();
                    assert!(
                        diff <= 3e-2 * e.abs().max(1.0),
                        "linear_bf16_cuda k={k} n={n} m={m} i={i}: got={g} expected={e} \
                         diff={diff}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_reject_invalid_quant_ops_arguments() -> Result<()> {
        let (dev, ops) = load_ops()?;
        let w_bytes = bf16_to_bytes(&pseudo_bf16(3 * 64, 7, 0.2));
        let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes, 3, 64, 8, 64)?;
        let x_buf = dev.alloc_buffer(64 * 2, Placement::Device)?;
        let out_buf = dev.alloc_buffer(64 * 2, Placement::Device)?;
        let mut batch = dev.begin_batch()?;
        // Odd out_dim (3) must be rejected by qmv_geglu_quantized.
        let err = ops.qmv_geglu_quantized(&mut batch, x_buf.view(), qw.as_view(), out_buf.view());
        assert!(err.is_err());
        Ok(())
    }
}
