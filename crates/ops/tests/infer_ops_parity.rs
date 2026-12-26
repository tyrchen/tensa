//! Real-GPU numerical parity suite for [`tensa_ops::SharedInferOps`] and
//! [`tensa_ops::SharedAudioInferOps`] across both [`ActivationDType::F16`] and
//! [`ActivationDType::Bf16`] (`clade:DES-509`).
#![forbid(unsafe_code)]

#[cfg(any(target_os = "macos", target_os = "ios", feature = "cuda"))]
mod gpu_parity {
    use std::sync::Arc;

    use half::{bf16, f16};
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
    use tensa_ops::{
        ActivationDType, AudioInferBiasActParams, AudioInferConvReorderParams,
        AudioInferGemmParams, AudioInferIm2ColParams, AudioInferNormParams,
        AudioInferPosEmbChunkParams, AudioInferWindowedMhaParams, InferArgmaxParams,
        InferCausalAttnParams, InferEmbedParams, InferLoraDownParams, InferLoraUpAddParams,
        InferNormParams, InferPagedAttnParams, InferQkRopeParams, InferQuantParams,
        InferSparseBiasEntry, InferSparseBiasParams, InferSwiGluParams, SharedAudioInferOps,
        SharedInferOps, SharedOpsLibrary,
    };

    #[cfg(feature = "cuda")]
    type TestBackend = tensa_cuda::CudaContext;
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    type TestBackend = tensa_metal::MetalContext;

    fn host_buf_from_bytes(
        dev: &TestBackend,
        bytes: &[u8],
    ) -> Result<<TestBackend as Backend>::Buffer> {
        dev.buffer_from_slice(bytes)
    }

    fn init_backend() -> Result<(Arc<TestBackend>, SharedOpsLibrary)> {
        #[cfg(feature = "cuda")]
        let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
        let dev = Arc::new(tensa_metal::MetalContext::new()?);
        let lib = SharedOpsLibrary::load(Arc::clone(&dev))?;
        Ok((dev, lib))
    }

    fn encode_acts(vals: &[f32], dtype: ActivationDType) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        match dtype {
            ActivationDType::F16 => {
                for &v in vals {
                    out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
            }
            ActivationDType::Bf16 => {
                for &v in vals {
                    out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
        }
        out
    }

    fn quantize_roundtrip(v: f32, dtype: ActivationDType) -> f32 {
        match dtype {
            ActivationDType::F16 => f16::from_f32(v).to_f32(),
            ActivationDType::Bf16 => bf16::from_f32(v).to_f32(),
        }
    }

    fn decode_acts(bytes: &[u8], dtype: ActivationDType) -> Vec<f32> {
        let chunks = bytes.as_chunks::<2>().0;
        match dtype {
            ActivationDType::F16 => chunks
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f32())
                .collect(),
            ActivationDType::Bf16 => chunks
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect(),
        }
    }

    fn pseudo_f32(len: usize, seed: u64, scale: f32, dtype: ActivationDType) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
                quantize_roundtrip((u * 2.0 - 1.0) * scale, dtype)
            })
            .collect()
    }

    fn silu(x: f32) -> f32 {
        if x >= -80.0 {
            x / (1.0 + (-x).exp())
        } else {
            0.0
        }
    }

    fn gelu_exact(x: f32) -> f32 {
        let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * z);
        let poly = t
            * (0.254_829_6
                + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
        let erf_abs = 1.0 - poly * (-z * z).exp();
        let erf_x = if x >= 0.0 { erf_abs } else { -erf_abs };
        0.5 * x * (1.0 + erf_x)
    }

    fn tol_for(dtype: ActivationDType) -> (f32, f32) {
        match dtype {
            ActivationDType::F16 => (2e-2, 2e-2),
            ActivationDType::Bf16 => (6e-2, 4e-2),
        }
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mut max_err = 0.0_f32;
        let mut worst_idx = 0;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g.is_finite(), "{label}[{i}]: non-finite GPU output {g}");
            let err = (g - w).abs();
            let limit = atol + rtol * w.abs();
            if err > max_err {
                max_err = err;
                worst_idx = i;
            }
            assert!(
                err <= limit,
                "{label}[{i}]: got={g}, want={w}, err={err} > limit={limit}"
            );
        }
        let _ = (max_err, worst_idx);
    }

    type PackedQuantFixture = (
        <TestBackend as Backend>::Buffer,
        <TestBackend as Backend>::Buffer,
        <TestBackend as Backend>::Buffer,
        Vec<f32>,
    );

    /// Packs `[n, k]` affine quantized weights bit-by-bit (independent of GPU extraction).
    fn make_packed_quant(
        dev: &TestBackend,
        bits: usize,
        g: usize,
        n: usize,
        k: usize,
        dtype: ActivationDType,
    ) -> Result<PackedQuantFixture> {
        let row_bytes = (k * bits) / 8;
        let mut raw = vec![0u8; n * row_bytes];
        let mut scales = Vec::with_capacity(n * (k / g));
        let mut biases = Vec::with_capacity(n * (k / g));
        let mut dense = Vec::with_capacity(n * k);

        for r in 0..n {
            for c in 0..k {
                let grp = c / g;
                let sc = quantize_roundtrip(((r + grp) % 4 + 1) as f32 / 64.0, dtype);
                let bi = quantize_roundtrip(-(((r * 3 + grp) % 5) as f32) / 32.0, dtype);
                if c % g == 0 {
                    scales.push(sc);
                    biases.push(bi);
                }
                let code = (r * 17 + c * 29 + (c / 7) * 11) % (1 << bits);
                let bit_off = c * bits;
                for b in 0..bits {
                    let pos = bit_off + b;
                    raw[r * row_bytes + pos / 8] |= (((code >> b) & 1) as u8) << (pos % 8);
                }
                dense.push(code as f32 * sc + bi);
            }
        }
        Ok((
            dev.device_buffer_from_slice(&raw)?,
            dev.device_buffer_from_slice(&encode_acts(&scales, dtype))?,
            dev.device_buffer_from_slice(&encode_acts(&biases, dtype))?,
            dense,
        ))
    }

    fn run_quant_parity(dtype: ActivationDType) -> Result<()> {
        let (dev, lib) = init_backend()?;
        let ops = SharedInferOps::from_library(lib.library(), dtype)?;
        let (atol, rtol) = tol_for(dtype);

        // 1. Quantized embedding lookups (Q4 / Q6 / Q8) including out-of-range clamping.
        let (vocab, hidden, g) = (16usize, 128usize, 32usize);
        let tok_ids = [0u32, 7, 15, 99];
        let tok_buf = dev.device_buffer_from_slice(&tok_ids)?;
        for bits in [4usize, 6, 8] {
            let (wq, sc, bi, dense) = make_packed_quant(&dev, bits, g, vocab, hidden, dtype)?;
            let out_buf = dev.alloc_buffer(tok_ids.len() * hidden * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.embed_lookup_quant(
                &mut batch,
                tok_buf.view(),
                wq.view(),
                sc.view(),
                bi.view(),
                out_buf.view(),
                bits as u32,
                InferEmbedParams {
                    m: tok_ids.len() as u32,
                    hidden: hidden as u32,
                    g: g as u32,
                    vocab_size: vocab as u32,
                },
            )?;
            batch.commit_and_wait()?;
            let got = decode_acts(out_buf.as_bytes()?, dtype);
            let mut want = Vec::with_capacity(tok_ids.len() * hidden);
            for &id in &tok_ids {
                let clamped = (id as usize).min(vocab - 1);
                want.extend_from_slice(&dense[clamped * hidden..(clamped + 1) * hidden]);
            }
            assert_close(&format!("embed_q{bits}_{dtype:?}"), &got, &want, atol, rtol);
        }

        // 2. QMV (M=1), narrow 4b, fixed-M QMM (M=2, 5, 8), tiled QMM (M=37, N=70, K=192, G=32),
        //    with and without residual add.
        let (n, k, g_q) = (70usize, 192usize, 32usize);
        for bits in [3usize, 4, 6, 8] {
            let (wq, sc, bi, dense) = make_packed_quant(&dev, bits, g_q, n, k, dtype)?;
            for &m in &[1usize, 2, 5, 8, 37] {
                let x_vals = pseudo_f32(m * k, 100 + m as u64 + bits as u64, 0.5, dtype);
                let init_y = pseudo_f32(m * n, 500 + m as u64, 0.25, dtype);
                let x_buf = dev.device_buffer_from_slice(&encode_acts(&x_vals, dtype))?;

                for add_res in [0u32, 1u32] {
                    let y_buf = host_buf_from_bytes(&dev, &encode_acts(&init_y, dtype))?;
                    let mut batch = dev.begin_batch()?;
                    ops.linear_affine(
                        &mut batch,
                        x_buf.view(),
                        wq.view(),
                        sc.view(),
                        bi.view(),
                        y_buf.view(),
                        bits as u32,
                        InferQuantParams {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            g: g_q as u32,
                            add_residual: add_res,
                        },
                    )?;
                    batch.commit_and_wait()?;
                    let got = decode_acts(&y_buf.as_bytes()?[..m * n * 2], dtype);

                    let mut want = vec![0.0f32; m * n];
                    for mi in 0..m {
                        for ni in 0..n {
                            let mut acc = 0.0f32;
                            for ki in 0..k {
                                acc += x_vals[mi * k + ki] * dense[ni * k + ki];
                            }
                            if add_res != 0 {
                                acc += init_y[mi * n + ni];
                            }
                            want[mi * n + ni] = acc;
                        }
                    }
                    assert_close(
                        &format!("linear_q{bits}_m{m}_res{add_res}_{dtype:?}"),
                        &got,
                        &want,
                        atol,
                        rtol,
                    );
                }
            }
        }

        // Also explicitly test qmv_affine (NR=4) for Q4 at M=1 (linear_affine uses narrow_4b for
        // N<=256).
        {
            let (wq, sc, bi, dense) = make_packed_quant(&dev, 4, g_q, n, k, dtype)?;
            let x_vals = pseudo_f32(k, 777, 0.5, dtype);
            let x_buf = dev.device_buffer_from_slice(&encode_acts(&x_vals, dtype))?;
            let y_buf = dev.alloc_buffer(n * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.qmv_affine(
                &mut batch,
                x_buf.view(),
                wq.view(),
                sc.view(),
                bi.view(),
                y_buf.view(),
                4,
                InferQuantParams {
                    m: 1,
                    n: n as u32,
                    k: k as u32,
                    g: g_q as u32,
                    add_residual: 0,
                },
            )?;
            batch.commit_and_wait()?;
            let got = decode_acts(y_buf.as_bytes()?, dtype);
            let want: Vec<f32> = (0..n)
                .map(|ni| (0..k).map(|ki| x_vals[ki] * dense[ni * k + ki]).sum())
                .collect();
            assert_close(&format!("qmv_4b_nr4_{dtype:?}"), &got, &want, atol, rtol);
        }

        // 3. Fused Gate+Up SwiGLU affine (Q3 & Q4, M = 1, 4, 8).
        let inter = 36usize;
        for bits in [3usize, 4] {
            let (wq, sc, bi, dense) = make_packed_quant(&dev, bits, g_q, inter * 2, k, dtype)?;
            for &m in &[1usize, 4, 8] {
                let x_vals = pseudo_f32(m * k, 900 + m as u64 + bits as u64, 0.5, dtype);
                let x_buf = dev.device_buffer_from_slice(&encode_acts(&x_vals, dtype))?;
                let y_buf = dev.alloc_buffer(m * inter * 2, Placement::Host)?;
                let mut batch = dev.begin_batch()?;
                ops.gate_up_swiglu_affine(
                    &mut batch,
                    x_buf.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    y_buf.view(),
                    bits as u32,
                    InferQuantParams {
                        m: m as u32,
                        n: (inter * 2) as u32,
                        k: k as u32,
                        g: g_q as u32,
                        add_residual: 0,
                    },
                )?;
                batch.commit_and_wait()?;
                let got = decode_acts(y_buf.as_bytes()?, dtype);
                let mut want = vec![0.0f32; m * inter];
                for mi in 0..m {
                    for ci in 0..inter {
                        let g_row = ci * 2;
                        let u_row = ci * 2 + 1;
                        let g_val: f32 = (0..k)
                            .map(|ki| x_vals[mi * k + ki] * dense[g_row * k + ki])
                            .sum();
                        let u_val: f32 = (0..k)
                            .map(|ki| x_vals[mi * k + ki] * dense[u_row * k + ki])
                            .sum();
                        want[mi * inter + ci] = silu(g_val) * u_val;
                    }
                }
                assert_close(
                    &format!("gate_up_q{bits}_m{m}_{dtype:?}"),
                    &got,
                    &want,
                    atol,
                    rtol,
                );
            }
        }

        // Reject non-16-aligned group sizes (e.g. G=24) that would cross 16-weight chunk
        // boundaries.
        {
            let dummy = dev.alloc_buffer(64, Placement::Device)?;
            let mut batch = dev.begin_batch()?;
            let err = ops.linear_affine(
                &mut batch,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                4,
                InferQuantParams {
                    m: 1,
                    n: 16,
                    k: 48,
                    g: 24,
                    add_residual: 0,
                },
            );
            assert!(err.is_err(), "G=24 must be rejected by linear_affine");
        }
        Ok(())
    }

    fn run_attn_lora_parity(dtype: ActivationDType) -> Result<()> {
        let (dev, lib) = init_backend()?;
        let ops = SharedInferOps::from_library(lib.library(), dtype)?;
        let (atol, rtol) = tol_for(dtype);

        // 1. RMSNorm (aligned D=128 and tail D=130).
        for &d in &[128usize, 130] {
            let m = 5usize;
            let eps = 1e-6_f32;
            let x_vals = pseudo_f32(m * d, 11 + d as u64, 1.5, dtype);
            let w_vals = pseudo_f32(d, 22 + d as u64, 1.2, dtype);
            let x_buf = dev.device_buffer_from_slice(&encode_acts(&x_vals, dtype))?;
            let w_buf = dev.device_buffer_from_slice(&encode_acts(&w_vals, dtype))?;
            let y_buf = dev.alloc_buffer(m * d * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.rms_norm(
                &mut batch,
                x_buf.view(),
                w_buf.view(),
                y_buf.view(),
                InferNormParams {
                    m: m as u32,
                    d: d as u32,
                    eps,
                },
            )?;
            batch.commit_and_wait()?;
            let got = decode_acts(y_buf.as_bytes()?, dtype);
            let mut want = vec![0.0f32; m * d];
            for mi in 0..m {
                let row = &x_vals[mi * d..(mi + 1) * d];
                let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
                let inv = 1.0 / (mean_sq + eps).sqrt();
                for i in 0..d {
                    want[mi * d + i] = row[i] * inv * w_vals[i];
                }
            }
            assert_close(&format!("rms_norm_d{d}_{dtype:?}"), &got, &want, atol, rtol);
        }

        // 2. Fused QK-Norm + Neox RoPE + KV pool scatter.
        for &head_dim in &[64usize, 128] {
            for &has_qk_norm in &[0u32, 1u32] {
                let (m, n_heads, n_kv, pool_slots) = (3usize, 4usize, 2usize, 8usize);
                let q_dim = n_heads * head_dim;
                let kv_dim = n_kv * head_dim;
                let qkv_stride = q_dim + 2 * kv_dim;
                let qkv = pseudo_f32(m * qkv_stride, 33 + head_dim as u64, 1.0, dtype);
                let q_nw = pseudo_f32(head_dim, 44, 1.1, dtype);
                let k_nw = pseudo_f32(head_dim, 55, 0.9, dtype);
                let rope_offsets = [0u32, 5, 13];
                let write_slots = [6u32, 2, 4];
                let eps = 1e-6_f32;
                let theta = 1_000_000.0_f32;

                let qkv_buf = dev.device_buffer_from_slice(&encode_acts(&qkv, dtype))?;
                let qnw_buf = dev.device_buffer_from_slice(&encode_acts(&q_nw, dtype))?;
                let knw_buf = dev.device_buffer_from_slice(&encode_acts(&k_nw, dtype))?;
                let rope_buf = dev.device_buffer_from_slice(&rope_offsets)?;
                let slots_buf = dev.device_buffer_from_slice(&write_slots)?;
                let q_out = dev.alloc_buffer(m * q_dim * 2, Placement::Host)?;
                let k_pool = dev.alloc_buffer(pool_slots * kv_dim * 2, Placement::Host)?;
                let v_pool = dev.alloc_buffer(pool_slots * kv_dim * 2, Placement::Host)?;

                let mut batch = dev.begin_batch()?;
                ops.qk_norm_rope_scatter_kv(
                    &mut batch,
                    qkv_buf.view(),
                    qnw_buf.view(),
                    knw_buf.view(),
                    rope_buf.view(),
                    slots_buf.view(),
                    q_out.view(),
                    k_pool.view(),
                    v_pool.view(),
                    InferQkRopeParams {
                        m: m as u32,
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        head_dim: head_dim as u32,
                        eps,
                        rope_theta: theta,
                        has_qk_norm,
                    },
                )?;
                batch.commit_and_wait()?;

                let got_q = decode_acts(q_out.as_bytes()?, dtype);
                let got_k = decode_acts(k_pool.as_bytes()?, dtype);
                let got_v = decode_acts(v_pool.as_bytes()?, dtype);

                let half_d = head_dim / 2;
                for mi in 0..m {
                    let pos = rope_offsets[mi] as f32;
                    let row = &qkv[mi * qkv_stride..(mi + 1) * qkv_stride];
                    // Verify Q
                    for h in 0..n_heads {
                        let src = &row[h * head_dim..(h + 1) * head_dim];
                        let inv = if has_qk_norm != 0 {
                            1.0 / (src.iter().map(|v| v * v).sum::<f32>() / head_dim as f32 + eps)
                                .sqrt()
                        } else {
                            1.0
                        };
                        let mut want = vec![0.0f32; head_dim];
                        for i in 0..half_d {
                            let n0 = if has_qk_norm != 0 {
                                src[i] * inv * q_nw[i]
                            } else {
                                src[i]
                            };
                            let n1 = if has_qk_norm != 0 {
                                src[i + half_d] * inv * q_nw[i + half_d]
                            } else {
                                src[i + half_d]
                            };
                            let ang = pos * theta.powf(-2.0 * i as f32 / head_dim as f32);
                            let (s, c) = ang.sin_cos();
                            want[i] = n0 * c - n1 * s;
                            want[i + half_d] = n1 * c + n0 * s;
                        }
                        let off = (mi * n_heads + h) * head_dim;
                        assert_close(
                            &format!("qk_rope_q_hd{head_dim}_n{has_qk_norm}_{dtype:?}"),
                            &got_q[off..off + head_dim],
                            &want,
                            atol,
                            rtol,
                        );
                    }
                    // Verify K & V scatter
                    let slot = write_slots[mi] as usize;
                    for h in 0..n_kv {
                        let k_src = &row[q_dim + h * head_dim..q_dim + (h + 1) * head_dim];
                        let v_src = &row
                            [q_dim + kv_dim + h * head_dim..q_dim + kv_dim + (h + 1) * head_dim];
                        let inv = if has_qk_norm != 0 {
                            1.0 / (k_src.iter().map(|v| v * v).sum::<f32>() / head_dim as f32 + eps)
                                .sqrt()
                        } else {
                            1.0
                        };
                        let mut want_k = vec![0.0f32; head_dim];
                        for i in 0..half_d {
                            let n0 = if has_qk_norm != 0 {
                                k_src[i] * inv * k_nw[i]
                            } else {
                                k_src[i]
                            };
                            let n1 = if has_qk_norm != 0 {
                                k_src[i + half_d] * inv * k_nw[i + half_d]
                            } else {
                                k_src[i + half_d]
                            };
                            let ang = pos * theta.powf(-2.0 * i as f32 / head_dim as f32);
                            let (s, c) = ang.sin_cos();
                            want_k[i] = n0 * c - n1 * s;
                            want_k[i + half_d] = n1 * c + n0 * s;
                        }
                        let off = (slot * n_kv + h) * head_dim;
                        assert_close(
                            &format!("qk_rope_k_hd{head_dim}_n{has_qk_norm}_{dtype:?}"),
                            &got_k[off..off + head_dim],
                            &want_k,
                            atol,
                            rtol,
                        );
                        assert_close(
                            &format!("qk_rope_v_hd{head_dim}_n{has_qk_norm}_{dtype:?}"),
                            &got_v[off..off + head_dim],
                            v_src,
                            1e-5,
                            0.0,
                        );
                    }
                }
            }
        }

        // 3. Paged GQA attention (tree-indexed & bidirectional max_seq_stride=0) + Causal GQA.
        {
            let (m, n_heads, n_kv, head_dim, pool_slots) =
                (4usize, 4usize, 2usize, 64usize, 12usize);
            let scale = (head_dim as f32).sqrt().recip();
            let q = pseudo_f32(m * n_heads * head_dim, 101, 0.8, dtype);
            let k_pool = pseudo_f32(pool_slots * n_kv * head_dim, 202, 0.8, dtype);
            let v_pool = pseudo_f32(pool_slots * n_kv * head_dim, 303, 0.8, dtype);
            let max_stride = 6usize;
            let slot_tables: Vec<u32> = vec![
                0, 3, 5, 0, 0, 0, // m=0 (len 3)
                1, 4, 7, 9, 2, 0, // m=1 (len 5)
                8, 0, 0, 0, 0, 0, // m=2 (len 1)
                11, 10, 6, 3, 0, 0, // m=3 (len 4)
            ];
            let seq_lens = [3u32, 5, 1, 4];

            let q_buf = dev.device_buffer_from_slice(&encode_acts(&q, dtype))?;
            let k_buf = dev.device_buffer_from_slice(&encode_acts(&k_pool, dtype))?;
            let v_buf = dev.device_buffer_from_slice(&encode_acts(&v_pool, dtype))?;
            let st_buf = dev.device_buffer_from_slice(&slot_tables)?;
            let sl_buf = dev.device_buffer_from_slice(&seq_lens)?;
            let out_buf = dev.alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            ops.paged_gqa_attn(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                st_buf.view(),
                sl_buf.view(),
                out_buf.view(),
                InferPagedAttnParams {
                    m: m as u32,
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: head_dim as u32,
                    max_seq_stride: max_stride as u32,
                    scale,
                },
            )?;
            batch.commit_and_wait()?;
            let got = decode_acts(out_buf.as_bytes()?, dtype);

            let mut want = vec![0.0f32; m * n_heads * head_dim];
            for mi in 0..m {
                let len = seq_lens[mi] as usize;
                for qh in 0..n_heads {
                    let kvh = qh / (n_heads / n_kv);
                    let q_vec =
                        &q[(mi * n_heads + qh) * head_dim..(mi * n_heads + qh + 1) * head_dim];
                    let mut scores = Vec::with_capacity(len);
                    for t in 0..len {
                        let slot = slot_tables[mi * max_stride + t] as usize;
                        let k_vec = &k_pool
                            [(slot * n_kv + kvh) * head_dim..(slot * n_kv + kvh + 1) * head_dim];
                        let dot: f32 = q_vec.iter().zip(k_vec).map(|(a, b)| a * b).sum();
                        scores.push(dot * scale);
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for t in 0..len {
                            let slot = slot_tables[mi * max_stride + t] as usize;
                            acc += (exps[t] / sum) * v_pool[(slot * n_kv + kvh) * head_dim + d];
                        }
                        want[(mi * n_heads + qh) * head_dim + d] = acc;
                    }
                }
            }
            assert_close(&format!("paged_gqa_{dtype:?}"), &got, &want, atol, rtol);

            // Causal GQA (`start_pos = 5`, seq_len = 6, 7, 8, 9 across m=0..4)
            let start_pos = 5usize;
            let causal_out = dev.alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.causal_gqa_attn(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                causal_out.view(),
                InferCausalAttnParams {
                    m: m as u32,
                    start_pos: start_pos as u32,
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: head_dim as u32,
                    scale,
                },
            )?;
            batch.commit_and_wait()?;
            let got_c = decode_acts(causal_out.as_bytes()?, dtype);

            let mut want_c = vec![0.0f32; m * n_heads * head_dim];
            for mi in 0..m {
                let len = start_pos + mi + 1;
                for qh in 0..n_heads {
                    let kvh = qh / (n_heads / n_kv);
                    let q_vec =
                        &q[(mi * n_heads + qh) * head_dim..(mi * n_heads + qh + 1) * head_dim];
                    let scores: Vec<f32> = (0..len)
                        .map(|t| {
                            let k_vec = &k_pool
                                [(t * n_kv + kvh) * head_dim..(t * n_kv + kvh + 1) * head_dim];
                            q_vec.iter().zip(k_vec).map(|(a, b)| a * b).sum::<f32>() * scale
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for t in 0..len {
                            acc += (exps[t] / sum) * v_pool[(t * n_kv + kvh) * head_dim + d];
                        }
                        want_c[(mi * n_heads + qh) * head_dim + d] = acc;
                    }
                }
            }
            assert_close(
                &format!("causal_gqa_{dtype:?}"),
                &got_c,
                &want_c,
                atol,
                rtol,
            );
        }

        // 4. Residual add, copy, SwiGLU split & interleaved, LoRA down + strided up-add.
        {
            let (m, inter) = (4usize, 37usize);
            let gu = pseudo_f32(m * inter * 2, 404, 1.2, dtype);
            let gu_buf = dev.device_buffer_from_slice(&encode_acts(&gu, dtype))?;
            let out_s = dev.alloc_buffer(m * inter * 2, Placement::Host)?;
            let out_i = dev.alloc_buffer(m * inter * 2, Placement::Host)?;
            let copy_dst = dev.alloc_buffer(m * inter * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.swiglu_split(
                &mut batch,
                gu_buf.view(),
                out_s.view(),
                InferSwiGluParams {
                    m: m as u32,
                    inter: inter as u32,
                },
            )?;
            ops.swiglu_interleaved(
                &mut batch,
                gu_buf.view(),
                out_i.view(),
                InferSwiGluParams {
                    m: m as u32,
                    inter: inter as u32,
                },
            )?;
            ops.copy(
                &mut batch,
                out_s.view(),
                copy_dst.view(),
                (m * inter) as u32,
            )?;
            ops.residual_add(
                &mut batch,
                copy_dst.view(),
                out_i.view(),
                (m * inter) as u32,
            )?;
            batch.commit_and_wait()?;

            let got_s = decode_acts(out_s.as_bytes()?, dtype);
            let got_i = decode_acts(out_i.as_bytes()?, dtype);
            let got_sum = decode_acts(copy_dst.as_bytes()?, dtype);
            let mut want_s = vec![0.0f32; m * inter];
            let mut want_i = vec![0.0f32; m * inter];
            for mi in 0..m {
                let row = &gu[mi * inter * 2..(mi + 1) * inter * 2];
                for i in 0..inter {
                    want_s[mi * inter + i] = silu(row[i]) * row[inter + i];
                    want_i[mi * inter + i] = silu(row[i * 2]) * row[i * 2 + 1];
                }
            }
            let want_sum: Vec<f32> = want_s.iter().zip(&want_i).map(|(a, b)| a + b).collect();
            assert_close(
                &format!("swiglu_split_{dtype:?}"),
                &got_s,
                &want_s,
                atol,
                rtol,
            );
            assert_close(
                &format!("swiglu_interleaved_{dtype:?}"),
                &got_i,
                &want_i,
                atol,
                rtol,
            );
            assert_close(
                &format!("copy_residual_add_{dtype:?}"),
                &got_sum,
                &want_sum,
                atol,
                rtol,
            );

            // LoRA down + up-add with interleaved col_stride=2, col_offset=1
            let (lm, lk, lr, ln) = (3usize, 66usize, 8usize, 12usize);
            let out_row_stride = ln * 2;
            let lscale = 0.5_f32;
            let lx = pseudo_f32(lm * lk, 505, 0.7, dtype);
            let la = pseudo_f32(lr * lk, 606, 0.5, dtype);
            let lb = pseudo_f32(ln * lr, 707, 0.5, dtype);
            let ly_init = pseudo_f32(lm * out_row_stride, 808, 0.3, dtype);

            let lx_buf = dev.device_buffer_from_slice(&encode_acts(&lx, dtype))?;
            let la_buf = dev.device_buffer_from_slice(&encode_acts(&la, dtype))?;
            let lb_buf = dev.device_buffer_from_slice(&encode_acts(&lb, dtype))?;
            let low_buf = dev.alloc_buffer(lm * lr * 4, Placement::Device)?;
            let ly_buf = host_buf_from_bytes(&dev, &encode_acts(&ly_init, dtype))?;

            let mut batch = dev.begin_batch()?;
            ops.lora_down(
                &mut batch,
                lx_buf.view(),
                la_buf.view(),
                low_buf.view(),
                InferLoraDownParams {
                    m: lm as u32,
                    r: lr as u32,
                    k: lk as u32,
                    scale: lscale,
                },
            )?;
            ops.lora_up_add(
                &mut batch,
                low_buf.view(),
                lb_buf.view(),
                ly_buf.view(),
                InferLoraUpAddParams {
                    m: lm as u32,
                    n: ln as u32,
                    r: lr as u32,
                    out_row_stride: out_row_stride as u32,
                    col_offset: 1,
                    col_stride: 2,
                },
            )?;
            batch.commit_and_wait()?;

            let got_y = decode_acts(&ly_buf.as_bytes()?[..lm * out_row_stride * 2], dtype);
            let mut want_y = ly_init.clone();
            for mi in 0..lm {
                let mut low = vec![0.0f32; lr];
                for ri in 0..lr {
                    low[ri] = (0..lk)
                        .map(|ki| lx[mi * lk + ki] * la[ri * lk + ki])
                        .sum::<f32>()
                        * lscale;
                }
                for ni in 0..ln {
                    let delta: f32 = (0..lr).map(|ri| low[ri] * lb[ni * lr + ri]).sum();
                    want_y[mi * out_row_stride + 1 + ni * 2] += delta;
                }
            }
            assert_close(
                &format!("lora_strided_{dtype:?}"),
                &got_y,
                &want_y,
                atol,
                rtol,
            );
        }

        // 5. Sparse biases + two-stage argmax & fused argmax+LSE.
        {
            let (m, vocab, num_blocks) = (3usize, 4099usize, 8usize);
            let mut logits = pseudo_f32(m * vocab, 909, 3.0, dtype);
            // Force a deterministic tie on row 1 (lowest index must win) and boost row 2 via sparse
            // bias.
            logits[vocab + 100] = quantize_roundtrip(9.5, dtype);
            logits[vocab + 2500] = quantize_roundtrip(9.5, dtype);

            let entries = [
                InferSparseBiasEntry {
                    row: 2,
                    col: 3333,
                    bias: 12.0,
                },
                InferSparseBiasEntry {
                    row: 0,
                    col: 99999, // out of bounds -> safely ignored
                    bias: 50.0,
                },
            ];
            let logits_buf = dev.device_buffer_from_slice(&encode_acts(&logits, dtype))?;
            let entries_buf = dev.device_buffer_from_slice(&entries)?;
            let p_vals = dev.alloc_buffer(m * num_blocks * 4, Placement::Device)?;
            let p_idxs = dev.alloc_buffer(m * num_blocks * 4, Placement::Device)?;
            let p_sums = dev.alloc_buffer(m * num_blocks * 4, Placement::Device)?;
            let out_ids = dev.alloc_buffer(m * 4, Placement::Host)?;
            let out_ids_lse = dev.alloc_buffer(m * 4, Placement::Host)?;
            let out_lps = dev.alloc_buffer(m * 4, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            ops.apply_sparse_biases(
                &mut batch,
                logits_buf.view(),
                entries_buf.view(),
                InferSparseBiasParams {
                    count: entries.len() as u32,
                    vocab_size: vocab as u32,
                },
            )?;
            ops.argmax_two_stage(
                &mut batch,
                logits_buf.view(),
                p_vals.view(),
                p_idxs.view(),
                out_ids.view(),
                InferArgmaxParams {
                    m: m as u32,
                    n: vocab as u32,
                    num_blocks: num_blocks as u32,
                },
            )?;
            ops.argmax_lse_two_stage(
                &mut batch,
                logits_buf.view(),
                p_vals.view(),
                p_idxs.view(),
                p_sums.view(),
                out_ids_lse.view(),
                out_lps.view(),
                InferArgmaxParams {
                    m: m as u32,
                    n: vocab as u32,
                    num_blocks: num_blocks as u32,
                },
            )?;
            batch.commit_and_wait()?;

            // Apply the valid sparse bias to CPU reference
            logits[2 * vocab + 3333] = quantize_roundtrip(logits[2 * vocab + 3333] + 12.0, dtype);

            let ids_bytes = out_ids.as_bytes()?;
            let ids: Vec<u32> = ids_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            let ids_lse_bytes = out_ids_lse.as_bytes()?;
            let ids_lse: Vec<u32> = ids_lse_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            let lps_bytes = out_lps.as_bytes()?;
            let lps: Vec<f32> = lps_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();

            for mi in 0..m {
                let row = &logits[mi * vocab..(mi + 1) * vocab];
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = 0u32;
                for (i, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i as u32;
                    }
                }
                let sum_e: f32 = row.iter().map(|&v| (v - best_v).exp()).sum();
                let want_lp = -sum_e.ln();
                assert_eq!(ids[mi], best_i, "argmax_{dtype:?} row {mi}");
                assert_eq!(ids_lse[mi], best_i, "argmax_lse_{dtype:?} row {mi}");
                assert!(
                    (lps[mi] - want_lp).abs() < 2e-2,
                    "argmax_lse lp row {mi}: got={}, want={want_lp}",
                    lps[mi]
                );
            }
            assert_eq!(ids[1], 100, "tie-break must select lowest index");
            assert_eq!(ids[2], 3333, "sparse bias must win argmax");
        }

        // 6. Masked -INFINITY logits before finite logits in argmax_lse_two_stage: first 256
        //    entries = -INFINITY, remaining 256 entries = 0.0 -> best_id=256, lp=-ln(256).
        {
            let mut masked = vec![f32::NEG_INFINITY; 256];
            masked.extend(std::iter::repeat_n(0.0f32, 256));
            let logits_buf = dev.device_buffer_from_slice(&encode_acts(&masked, dtype))?;
            let p_vals = dev.alloc_buffer(4, Placement::Device)?;
            let p_idxs = dev.alloc_buffer(4, Placement::Device)?;
            let p_sums = dev.alloc_buffer(4, Placement::Device)?;
            let out_ids = dev.alloc_buffer(4, Placement::Host)?;
            let out_lps = dev.alloc_buffer(4, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.argmax_lse_two_stage(
                &mut batch,
                logits_buf.view(),
                p_vals.view(),
                p_idxs.view(),
                p_sums.view(),
                out_ids.view(),
                out_lps.view(),
                InferArgmaxParams {
                    m: 1,
                    n: 512,
                    num_blocks: 1,
                },
            )?;
            batch.commit_and_wait()?;
            let id = u32::from_le_bytes(out_ids.as_bytes()?.as_chunks::<4>().0[0]);
            let lp = f32::from_le_bytes(out_lps.as_bytes()?.as_chunks::<4>().0[0]);
            let want_lp = -(256.0_f32.ln());
            assert_eq!(id, 256, "masked_argmax_lse_{dtype:?}: wrong argmax");
            assert!(
                (lp - want_lp).abs() < 1e-4,
                "masked_argmax_lse_{dtype:?}: got {lp}, want {want_lp}"
            );

            // All-masked row (-INFINITY everywhere): must return valid fallback index 0 and lp 0.0.
            let all_masked = vec![f32::NEG_INFINITY; 512];
            let all_buf = dev.device_buffer_from_slice(&encode_acts(&all_masked, dtype))?;
            let mut batch = dev.begin_batch()?;
            ops.argmax_lse_two_stage(
                &mut batch,
                all_buf.view(),
                p_vals.view(),
                p_idxs.view(),
                p_sums.view(),
                out_ids.view(),
                out_lps.view(),
                InferArgmaxParams {
                    m: 1,
                    n: 512,
                    num_blocks: 1,
                },
            )?;
            batch.commit_and_wait()?;
            let id_all = u32::from_le_bytes(out_ids.as_bytes()?.as_chunks::<4>().0[0]);
            let lp_all = f32::from_le_bytes(out_lps.as_bytes()?.as_chunks::<4>().0[0]);
            assert_eq!(
                id_all, 0,
                "all_masked_argmax_lse_{dtype:?}: must fallback to 0"
            );
            assert_eq!(
                lp_all, 0.0,
                "all_masked_argmax_lse_{dtype:?}: lp must be 0.0"
            );
        }

        // 7. Duplicate (row, col) sparse bias entries must combine deterministically.
        {
            let (m, vocab) = (2usize, 32usize);
            let init = vec![0.0f32; m * vocab];
            let logits_buf = host_buf_from_bytes(&dev, &encode_acts(&init, dtype))?;
            let dup_entries = [
                InferSparseBiasEntry {
                    row: 1,
                    col: 7,
                    bias: 1.0,
                },
                InferSparseBiasEntry {
                    row: 1,
                    col: 7,
                    bias: 2.0,
                },
                InferSparseBiasEntry {
                    row: 1,
                    col: 7,
                    bias: 0.5,
                },
                InferSparseBiasEntry {
                    row: 0,
                    col: 3,
                    bias: -1.5,
                },
            ];
            let entries_buf = dev.device_buffer_from_slice(&dup_entries)?;
            let mut batch = dev.begin_batch()?;
            ops.apply_sparse_biases(
                &mut batch,
                logits_buf.view(),
                entries_buf.view(),
                InferSparseBiasParams {
                    count: dup_entries.len() as u32,
                    vocab_size: vocab as u32,
                },
            )?;
            batch.commit_and_wait()?;
            let got = decode_acts(&logits_buf.as_bytes()?[..m * vocab * 2], dtype);
            let mut want = init;
            want[vocab + 7] = 3.5;
            want[3] = -1.5;
            assert_close(
                &format!("dup_sparse_biases_{dtype:?}"),
                &got,
                &want,
                1e-3,
                1e-3,
            );
        }
        Ok(())
    }

    fn run_audio_infer_parity(dtype: ActivationDType) -> Result<()> {
        let (dev, lib) = init_backend()?;
        let ops = SharedAudioInferOps::from_library(lib.library(), dtype)?;
        let (atol, rtol) = tol_for(dtype);

        // 1. im2col_3x3_s2_p1
        {
            let (b, h_in, w_in, c_in) = (2usize, 5usize, 7usize, 3usize);
            let (h_out, w_out) = (h_in.div_ceil(2), w_in.div_ceil(2));
            let inp = pseudo_f32(b * h_in * w_in * c_in, 1001, 1.0, dtype);
            let inp_buf = dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
            let out_buf = dev.alloc_buffer(b * h_out * w_out * 9 * c_in * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.im2col_3x3_s2_p1(
                &mut batch,
                inp_buf.view(),
                out_buf.view(),
                AudioInferIm2ColParams {
                    b: b as u32,
                    h_in: h_in as u32,
                    w_in: w_in as u32,
                    c_in: c_in as u32,
                    h_out: h_out as u32,
                    w_out: w_out as u32,
                },
            )?;
            batch.commit_and_wait()?;
            let got = decode_acts(out_buf.as_bytes()?, dtype);

            let k_dim = 9 * c_in;
            let mut want = vec![0.0f32; b * h_out * w_out * k_dim];
            for bi in 0..b {
                for ho in 0..h_out {
                    for wo in 0..w_out {
                        let row = (bi * h_out + ho) * w_out + wo;
                        for kh in 0..3 {
                            for kw in 0..3 {
                                let hi = (ho * 2 + kh) as isize - 1;
                                let wi = (wo * 2 + kw) as isize - 1;
                                for c in 0..c_in {
                                    let col = (kh * 3 + kw) * c_in + c;
                                    if hi >= 0
                                        && hi < h_in as isize
                                        && wi >= 0
                                        && wi < w_in as isize
                                    {
                                        let src = (((bi * h_in + hi as usize) * w_in
                                            + wi as usize)
                                            * c_in)
                                            + c;
                                        want[row * k_dim + col] = inp[src];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert_close(&format!("audio_im2col_{dtype:?}"), &got, &want, 1e-5, 0.0);
        }

        // 2. gemm_tiled (arbitrary K=9 and K=67, non-32 M=35, N=37, bias/gelu/residual combos).
        for &k in &[9usize, 67] {
            let (m, n) = (35usize, 37usize);
            let x = pseudo_f32(m * k, 1100 + k as u64, 0.5, dtype);
            let w = pseudo_f32(n * k, 1200 + k as u64, 0.5, dtype);
            let bias = pseudo_f32(n, 1300 + k as u64, 0.3, dtype);
            let y_init = pseudo_f32(m * n, 1400 + k as u64, 0.2, dtype);
            let x_buf = dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
            let w_buf = dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
            let b_buf = dev.device_buffer_from_slice(&encode_acts(&bias, dtype))?;

            for &(has_bias, apply_gelu, add_res) in &[(0u32, 0u32, 0u32), (1, 1, 0), (1, 1, 1)] {
                let y_buf = host_buf_from_bytes(&dev, &encode_acts(&y_init, dtype))?;
                let mut batch = dev.begin_batch()?;
                ops.gemm_tiled(
                    &mut batch,
                    x_buf.view(),
                    w_buf.view(),
                    b_buf.view(),
                    y_buf.view(),
                    AudioInferGemmParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        has_bias,
                        apply_gelu,
                        add_residual: add_res,
                    },
                )?;
                batch.commit_and_wait()?;
                let got = decode_acts(&y_buf.as_bytes()?[..m * n * 2], dtype);
                let mut want = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let mut acc: f32 = (0..k).map(|ki| x[mi * k + ki] * w[ni * k + ki]).sum();
                        if has_bias != 0 {
                            acc += bias[ni];
                        }
                        if apply_gelu != 0 {
                            acc = gelu_exact(acc);
                        }
                        if add_res != 0 {
                            acc += y_init[mi * n + ni];
                        }
                        want[mi * n + ni] = acc;
                    }
                }
                assert_close(
                    &format!("audio_gemm_k{k}_b{has_bias}_g{apply_gelu}_r{add_res}_{dtype:?}"),
                    &got,
                    &want,
                    atol,
                    rtol,
                );
            }
        }

        // 3. conv_reorder & add_pos_emb_chunks.
        {
            let (b, f, t, c) = (2usize, 4usize, 5usize, 3usize);
            let inp = pseudo_f32(b * f * t * c, 1500, 1.0, dtype);
            let inp_buf = dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
            let reordered = dev.alloc_buffer(b * t * c * f * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.conv_reorder(
                &mut batch,
                inp_buf.view(),
                reordered.view(),
                AudioInferConvReorderParams {
                    b: b as u32,
                    f: f as u32,
                    t: t as u32,
                    c: c as u32,
                },
            )?;
            batch.commit_and_wait()?;
            let got = decode_acts(reordered.as_bytes()?, dtype);
            let mut want = vec![0.0f32; b * t * c * f];
            for bi in 0..b {
                for ti in 0..t {
                    for ci in 0..c {
                        for fi in 0..f {
                            let src = (((bi * f + fi) * t + ti) * c) + ci;
                            let dst = (bi * t + ti) * (c * f) + (ci * f + fi);
                            want[dst] = inp[src];
                        }
                    }
                }
            }
            assert_close(&format!("conv_reorder_{dtype:?}"), &got, &want, 1e-5, 0.0);

            let (pb, pt, pd, last_valid_t) = (3usize, 5usize, 16usize, 2usize);
            let total_rows = (pb - 1) * pt + last_valid_t;
            let x_chunks = pseudo_f32(pb * pt * pd, 1600, 1.0, dtype);
            let pos_emb = pseudo_f32(pt * pd, 1700, 0.5, dtype);
            let x_buf = dev.device_buffer_from_slice(&encode_acts(&x_chunks, dtype))?;
            let pe_buf = dev.device_buffer_from_slice(&encode_acts(&pos_emb, dtype))?;
            let pe_out = dev.alloc_buffer(total_rows * pd * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.add_pos_emb_chunks(
                &mut batch,
                x_buf.view(),
                pe_buf.view(),
                pe_out.view(),
                AudioInferPosEmbChunkParams {
                    b: pb as u32,
                    t: pt as u32,
                    d: pd as u32,
                    last_valid_t: last_valid_t as u32,
                },
            )?;
            batch.commit_and_wait()?;
            let got_pe = decode_acts(pe_out.as_bytes()?, dtype);
            let mut want_pe = vec![0.0f32; total_rows * pd];
            for r in 0..total_rows {
                let ti = r % pt;
                for di in 0..pd {
                    want_pe[r * pd + di] = x_chunks[r * pd + di] + pos_emb[ti * pd + di];
                }
            }
            assert_close(
                &format!("pos_emb_chunks_{dtype:?}"),
                &got_pe,
                &want_pe,
                atol,
                rtol,
            );
        }

        // 4. layer_norm (aligned D=128 & tail D=130) & add_bias_act (modes 0, 1, 2).
        for &d in &[128usize, 130] {
            let m = 4usize;
            let eps = 1e-5_f32;
            let x = pseudo_f32(m * d, 1800 + d as u64, 1.5, dtype);
            let w = pseudo_f32(d, 1900 + d as u64, 1.0, dtype);
            let b = pseudo_f32(d, 2000 + d as u64, 0.3, dtype);
            let x_buf = dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
            let w_buf = dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
            let b_buf = dev.device_buffer_from_slice(&encode_acts(&b, dtype))?;
            let y_buf = dev.alloc_buffer(m * d * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.layer_norm(
                &mut batch,
                x_buf.view(),
                w_buf.view(),
                b_buf.view(),
                y_buf.view(),
                AudioInferNormParams {
                    m: m as u32,
                    d: d as u32,
                    eps,
                },
            )?;
            batch.commit_and_wait()?;
            let got = decode_acts(y_buf.as_bytes()?, dtype);
            let mut want = vec![0.0f32; m * d];
            for mi in 0..m {
                let row = &x[mi * d..(mi + 1) * d];
                let mean = row.iter().sum::<f32>() / d as f32;
                let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / d as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for i in 0..d {
                    want[mi * d + i] = (row[i] - mean) * inv * w[i] + b[i];
                }
            }
            assert_close(
                &format!("layer_norm_d{d}_{dtype:?}"),
                &got,
                &want,
                atol,
                rtol,
            );
        }

        {
            let (m, n) = (4usize, 33usize);
            let y_init = pseudo_f32(m * n, 2100, 1.0, dtype);
            let bias = pseudo_f32(n, 2200, 0.4, dtype);
            let delta = pseudo_f32(m * n, 2300, 0.6, dtype);
            let b_buf = dev.device_buffer_from_slice(&encode_acts(&bias, dtype))?;
            let d_buf = dev.device_buffer_from_slice(&encode_acts(&delta, dtype))?;
            for mode in 0u32..=2 {
                let y_buf = host_buf_from_bytes(&dev, &encode_acts(&y_init, dtype))?;
                let mut batch = dev.begin_batch()?;
                ops.add_bias_act(
                    &mut batch,
                    y_buf.view(),
                    b_buf.view(),
                    d_buf.view(),
                    AudioInferBiasActParams {
                        m: m as u32,
                        n: n as u32,
                        mode,
                    },
                )?;
                batch.commit_and_wait()?;
                let got = decode_acts(&y_buf.as_bytes()?[..m * n * 2], dtype);
                let mut want = vec![0.0f32; m * n];
                for mi in 0..m {
                    for (ni, &b_val) in bias.iter().enumerate() {
                        let idx = mi * n + ni;
                        want[idx] = match mode {
                            0 => y_init[idx] + b_val,
                            1 => gelu_exact(y_init[idx] + b_val),
                            _ => y_init[idx] + delta[idx] + b_val,
                        };
                    }
                }
                assert_close(
                    &format!("add_bias_act_m{mode}_{dtype:?}"),
                    &got,
                    &want,
                    atol,
                    rtol,
                );
            }
        }

        // 5. windowed_mha (head_dim = 64 and 128, seq_len not divisible by win_size).
        for &head_dim in &[64usize, 128] {
            let (seq_len, n_heads, win_size) = (11usize, 3usize, 4usize);
            let d_model = n_heads * head_dim;
            let scale = (head_dim as f32).sqrt().recip();
            let qkv = pseudo_f32(seq_len * 3 * d_model, 2400 + head_dim as u64, 0.7, dtype);
            let qkv_buf = dev.device_buffer_from_slice(&encode_acts(&qkv, dtype))?;
            let out_buf = dev.alloc_buffer(seq_len * d_model * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.windowed_mha(
                &mut batch,
                qkv_buf.view(),
                out_buf.view(),
                AudioInferWindowedMhaParams {
                    seq_len: seq_len as u32,
                    n_heads: n_heads as u32,
                    head_dim: head_dim as u32,
                    win_size: win_size as u32,
                    scale,
                },
            )?;
            batch.commit_and_wait()?;
            let got = decode_acts(out_buf.as_bytes()?, dtype);

            let mut want = vec![0.0f32; seq_len * d_model];
            for m in 0..seq_len {
                let ws = (m / win_size) * win_size;
                let we = (ws + win_size).min(seq_len);
                for h in 0..n_heads {
                    let q_off = m * 3 * d_model + h * head_dim;
                    let scores: Vec<f32> = (ws..we)
                        .map(|t| {
                            let k_off = t * 3 * d_model + d_model + h * head_dim;
                            (0..head_dim)
                                .map(|i| qkv[q_off + i] * qkv[k_off + i])
                                .sum::<f32>()
                                * scale
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for i in 0..head_dim {
                        let mut acc = 0.0f32;
                        for (j, t) in (ws..we).enumerate() {
                            let v_off = t * 3 * d_model + 2 * d_model + h * head_dim;
                            acc += (exps[j] / sum) * qkv[v_off + i];
                        }
                        want[m * d_model + h * head_dim + i] = acc;
                    }
                }
            }
            assert_close(
                &format!("windowed_mha_hd{head_dim}_{dtype:?}"),
                &got,
                &want,
                atol,
                rtol,
            );
        }
        Ok(())
    }

    #[test]
    fn shared_infer_quant_ops_match_cpu_f16_and_bf16() -> Result<()> {
        run_quant_parity(ActivationDType::F16)?;
        run_quant_parity(ActivationDType::Bf16)?;
        Ok(())
    }

    #[test]
    fn shared_infer_attn_lora_ops_match_cpu_f16_and_bf16() -> Result<()> {
        run_attn_lora_parity(ActivationDType::F16)?;
        run_attn_lora_parity(ActivationDType::Bf16)?;
        Ok(())
    }

    #[test]
    fn shared_audio_infer_ops_match_cpu_f16_and_bf16() -> Result<()> {
        run_audio_infer_parity(ActivationDType::F16)?;
        run_audio_infer_parity(ActivationDType::Bf16)?;
        Ok(())
    }
}
