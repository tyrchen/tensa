//! Domain D26 (`clade:VP-50`): Orthogonal E2E test suite for `v0.11.0` `tensa-ops` kernels:
//! - Pillar A (40 tests): Generic FP16/BF16 inference primitives (`SharedInferOps` — quantized
//!   embeddings, Q3/Q4/Q6/Q8 affine QMV/fixed-M QMM/tiled QMM/fused gate+up SwiGLU, RMSNorm, fused
//!   QK-Norm + Neox RoPE + KV pool scatter, paged & FlashDecoding causal GQA attention, SwiGLU,
//!   LoRA down/strided up-add, sparse logit biases, two-stage argmax & argmax+LSE).
//! - Pillar B (25 tests): Audio encoder inference frontend (`SharedAudioInferOps` — NHWC 3x3 s2 p1
//!   im2col, tiled GEMM with fused bias/GELU/residual, conv reorder, chunked positional embedding
//!   compaction, LayerNorm, bias+activation modes, block-diagonal bidirectional windowed MHA).
//! - Pillar C (30 tests): Mixed-precision BF16 2D vision primitives (`SharedVisionOps` BF16 —
//!   `linear_bf16` GEMV/BM32/BM64/NAX, `linear_f32_bf16_w`, `im2col_nchw_f32_to_bf16`,
//!   `deform_im2col_3x3_f32_to_bf16`, `nhwc_bf16_to_nchw_f32`, `conv2d_nchw_bf16_w`,
//!   `deform_conv2d_3x3_nchw_bf16_w`).
//!
//! All tests are deterministic, zero-network, `#![forbid(unsafe_code)]`, thread-safe under
//! parallel execution, and compile with zero warnings on both macOS Metal and Linux `--features
//! cuda`.
#![forbid(unsafe_code)]

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
mod v11_e2e {
    use std::sync::{Arc, OnceLock};

    use half::{bf16, f16};
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
    #[cfg(feature = "cuda")]
    use tensa_cuda::CudaContext as TestBackend;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    use tensa_metal::MetalContext as TestBackend;
    use tensa_ops::{
        ActivationDType, AudioInferBiasActParams, AudioInferConvReorderParams,
        AudioInferGemmParams, AudioInferIm2ColParams, AudioInferNormParams,
        AudioInferPosEmbChunkParams, AudioInferWindowedMhaParams, Conv2dSpec, InferArgmaxParams,
        InferCausalAttnParams, InferEmbedParams, InferLoraDownParams, InferLoraUpAddParams,
        InferNormParams, InferPagedAttnParams, InferQkRopeParams, InferQuantParams,
        InferSparseBiasEntry, InferSparseBiasParams, InferSwiGluParams, SharedAudioInferOps,
        SharedInferOps, SharedOpsLibrary, SharedVisionOps, VisionActivation, VisionBackend,
    };

    // ============================================================================================
    // Shared OnceLock GPU Fixture & Deterministic Reference Helpers
    // ============================================================================================

    struct GpuFixture {
        dev: Arc<TestBackend>,
        infer_f16: SharedInferOps<TestBackend>,
        infer_bf16: SharedInferOps<TestBackend>,
        audio_f16: SharedAudioInferOps<TestBackend>,
        audio_bf16: SharedAudioInferOps<TestBackend>,
        vision: SharedVisionOps<TestBackend>,
    }

    impl GpuFixture {
        fn infer(&self, dtype: ActivationDType) -> &SharedInferOps<TestBackend> {
            match dtype {
                ActivationDType::F16 => &self.infer_f16,
                ActivationDType::Bf16 => &self.infer_bf16,
            }
        }

        fn audio(&self, dtype: ActivationDType) -> &SharedAudioInferOps<TestBackend> {
            match dtype {
                ActivationDType::F16 => &self.audio_f16,
                ActivationDType::Bf16 => &self.audio_bf16,
            }
        }
    }

    fn gpu() -> &'static GpuFixture {
        static FIX: OnceLock<GpuFixture> = OnceLock::new();
        FIX.get_or_init(|| {
            #[cfg(feature = "cuda")]
            let dev = Arc::new(
                TestBackend::with_ordinal(0).unwrap_or_else(|e| panic!("CUDA init failed: {e}")),
            );
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            let dev =
                Arc::new(TestBackend::new().unwrap_or_else(|e| panic!("Metal init failed: {e}")));
            let lib = SharedOpsLibrary::load(Arc::clone(&dev))
                .unwrap_or_else(|e| panic!("SharedOpsLibrary load failed: {e}"));
            let infer_f16 = SharedInferOps::from_library(lib.library(), ActivationDType::F16)
                .unwrap_or_else(|e| panic!("SharedInferOps F16 failed: {e}"));
            let infer_bf16 = SharedInferOps::from_library(lib.library(), ActivationDType::Bf16)
                .unwrap_or_else(|e| panic!("SharedInferOps Bf16 failed: {e}"));
            let audio_f16 = SharedAudioInferOps::from_library(lib.library(), ActivationDType::F16)
                .unwrap_or_else(|e| panic!("SharedAudioInferOps F16 failed: {e}"));
            let audio_bf16 =
                SharedAudioInferOps::from_library(lib.library(), ActivationDType::Bf16)
                    .unwrap_or_else(|e| panic!("SharedAudioInferOps Bf16 failed: {e}"));
            let vision = dev
                .load_vision_ops()
                .unwrap_or_else(|e| panic!("SharedVisionOps failed: {e}"));
            GpuFixture {
                dev,
                infer_f16,
                infer_bf16,
                audio_f16,
                audio_bf16,
                vision,
            }
        })
    }

    const BOTH_DTYPES: [ActivationDType; 2] = [ActivationDType::F16, ActivationDType::Bf16];

    fn q_rt(v: f32, dtype: ActivationDType) -> f32 {
        match dtype {
            ActivationDType::F16 => f16::from_f32(v).to_f32(),
            ActivationDType::Bf16 => bf16::from_f32(v).to_f32(),
        }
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

    fn decode_acts(bytes: &[u8], len: usize, dtype: ActivationDType) -> Vec<f32> {
        let chunks = bytes[..len * 2].as_chunks::<2>().0;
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

    fn encode_bf16(vals: &[f32]) -> Vec<u8> {
        encode_acts(vals, ActivationDType::Bf16)
    }

    fn decode_bf16(bytes: &[u8], len: usize) -> Vec<f32> {
        decode_acts(bytes, len, ActivationDType::Bf16)
    }

    fn upload_f32(dev: &TestBackend, data: &[f32]) -> Result<<TestBackend as Backend>::Buffer> {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.device_buffer_from_slice(&bytes)
    }

    fn download_f32(buf: &<TestBackend as Backend>::Buffer, len: usize) -> Result<Vec<f32>> {
        let raw = buf.as_bytes()?;
        Ok(raw[..len * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    fn download_u32(buf: &<TestBackend as Backend>::Buffer, len: usize) -> Result<Vec<u32>> {
        let raw = buf.as_bytes()?;
        Ok(raw[..len * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect())
    }

    fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn det_acts(len: usize, seed: u64, scale: f32, dtype: ActivationDType) -> Vec<f32> {
        det_f32(len, seed, scale)
            .into_iter()
            .map(|v| q_rt(v, dtype))
            .collect()
    }

    fn tol_for(dtype: ActivationDType) -> (f32, f32) {
        match dtype {
            ActivationDType::F16 => (2.5e-2, 2.5e-2),
            ActivationDType::Bf16 => (7e-2, 4.5e-2),
        }
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g.is_finite(), "{label}[{i}]: non-finite GPU value {g}");
            assert!(w.is_finite(), "{label}[{i}]: non-finite ref value {w}");
            let err = (g - w).abs();
            let lim = atol + rtol * w.abs();
            assert!(
                err <= lim,
                "{label}[{i}]: got={g}, want={w}, err={err} > limit={lim}"
            );
        }
    }

    fn assert_rel_l2_or_abs(label: &str, got: &[f32], want: &[f32], max_rel: f64, max_abs: f32) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let (mut num, mut den, mut worst_abs) = (0.0_f64, 0.0_f64, 0.0_f32);
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g.is_finite(), "{label}[{i}]: non-finite got {g}");
            assert!(w.is_finite(), "{label}[{i}]: non-finite want {w}");
            let d = f64::from(g) - f64::from(w);
            num += d * d;
            den += f64::from(w) * f64::from(w);
            worst_abs = worst_abs.max((g - w).abs());
        }
        let rl2 = (num / den.max(1e-24)).sqrt();
        assert!(
            rl2 <= max_rel || worst_abs <= max_abs,
            "{label}: rel_l2={rl2:.6} (limit {max_rel}), max_abs={worst_abs:.6} (limit {max_abs})"
        );
    }

    fn silu_f64(x: f64) -> f64 {
        if x >= -80.0 {
            x / (1.0 + (-x).exp())
        } else {
            0.0
        }
    }

    fn sigmoid_f64(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn gelu_exact_f64(x: f64) -> f64 {
        let z = x.abs() * std::f64::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * z);
        let poly = t
            * (0.254_829_592
                + t * (-0.284_496_736
                    + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
        let erf_abs = 1.0 - poly * (-z * z).exp();
        let erf_x = if x >= 0.0 { erf_abs } else { -erf_abs };
        0.5 * x * (1.0 + erf_x)
    }

    fn apply_vision_act_f64(v: f64, act: VisionActivation) -> f64 {
        match act {
            VisionActivation::None => v,
            VisionActivation::Silu => silu_f64(v),
            VisionActivation::Relu => v.max(0.0),
            VisionActivation::Sigmoid => sigmoid_f64(v),
            VisionActivation::Tanh => v.clamp(-15.0, 15.0).tanh(),
        }
    }

    type PackedQuant = (
        <TestBackend as Backend>::Buffer,
        <TestBackend as Backend>::Buffer,
        <TestBackend as Backend>::Buffer,
        Vec<f64>,
    );

    #[allow(clippy::too_many_arguments)]
    fn pack_quant_fixture(
        dev: &TestBackend,
        bits: usize,
        g: usize,
        n: usize,
        k: usize,
        dtype: ActivationDType,
        seed: u64,
        zero_bias: bool,
    ) -> Result<PackedQuant> {
        let row_bytes = (k * bits) / 8;
        let mut raw = vec![0_u8; n * row_bytes];
        let mut scales = Vec::with_capacity(n * (k / g));
        let mut biases = Vec::with_capacity(n * (k / g));
        let mut dense = Vec::with_capacity(n * k);
        let mask = (1_usize << bits) - 1;

        for r in 0..n {
            for c in 0..k {
                let grp = c / g;
                let h = (r as u64)
                    .wrapping_mul(131)
                    .wrapping_add((grp as u64).wrapping_mul(37))
                    .wrapping_add(seed);
                let sc = q_rt(((h % 5) + 1) as f32 / 64.0, dtype);
                let bi = if zero_bias {
                    0.0_f32
                } else {
                    q_rt(-(((h.wrapping_mul(7)) % 5) as f32) / 32.0, dtype)
                };
                if c % g == 0 {
                    scales.push(sc);
                    biases.push(bi);
                }
                let code = (r * 19 + c * 31 + (c / 5) * 13 + seed as usize) & mask;
                let bit_off = c * bits;
                for b in 0..bits {
                    let pos = bit_off + b;
                    raw[r * row_bytes + pos / 8] |= (((code >> b) & 1) as u8) << (pos % 8);
                }
                dense.push((code as f64) * f64::from(sc) + f64::from(bi));
            }
        }
        Ok((
            dev.device_buffer_from_slice(&raw)?,
            dev.device_buffer_from_slice(&encode_acts(&scales, dtype))?,
            dev.device_buffer_from_slice(&encode_acts(&biases, dtype))?,
            dense,
        ))
    }

    fn ref_matmul_nt_f64(
        x: &[f32],
        dense_w: &[f64],
        init_y: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0_f64;
                for ki in 0..k {
                    acc += f64::from(x[mi * k + ki]) * dense_w[ni * k + ki];
                }
                if let Some(y0) = init_y {
                    acc += f64::from(y0[mi * n + ni]);
                }
                out[mi * n + ni] = acc as f32;
            }
        }
        out
    }

    fn ref_conv2d_nchw_f64(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        spec: Conv2dSpec,
        act: VisionActivation,
    ) -> Vec<f32> {
        let (h_out, w_out) = match spec.output_hw() {
            Ok(hw) => hw,
            Err(e) => panic!("invalid Conv2dSpec in reference: {e}"),
        };
        let mut out = vec![0.0_f32; spec.batch * spec.c_out * h_out * w_out];
        for bi in 0..spec.batch {
            for co in 0..spec.c_out {
                let b_val = bias.map_or(0.0_f64, |b| f64::from(b[co]));
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let mut acc = b_val;
                        for ci in 0..spec.c_in {
                            for ky in 0..spec.kh {
                                for kx in 0..spec.kw {
                                    let ih = (oh * spec.sh + ky) as isize - spec.ph as isize;
                                    let iw = (ow * spec.sw + kx) as isize - spec.pw as isize;
                                    if ih >= 0
                                        && ih < spec.h_in as isize
                                        && iw >= 0
                                        && iw < spec.w_in as isize
                                    {
                                        let xi = ((bi * spec.c_in + ci) * spec.h_in + ih as usize)
                                            * spec.w_in
                                            + iw as usize;
                                        let wi =
                                            ((co * spec.c_in + ci) * spec.kh + ky) * spec.kw + kx;
                                        acc += f64::from(x[xi]) * f64::from(w[wi]);
                                    }
                                }
                            }
                        }
                        let yi = ((bi * spec.c_out + co) * h_out + oh) * w_out + ow;
                        out[yi] = apply_vision_act_f64(acc, act) as f32;
                    }
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_bilinear_sample_f64(
        x: &[f32],
        bi: usize,
        ci: usize,
        c_in: usize,
        h: usize,
        w: usize,
        fy: f32,
        fx: f32,
    ) -> f64 {
        if fy <= -1.0 || fy >= h as f32 || fx <= -1.0 || fx >= w as f32 {
            return 0.0;
        }
        let y0 = fy.floor() as isize;
        let x0 = fx.floor() as isize;
        let ly = f64::from(fy - y0 as f32);
        let lx = f64::from(fx - x0 as f32);
        let get = |yy: isize, xx: isize| -> f64 {
            if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                f64::from(x[((bi * c_in + ci) * h + yy as usize) * w + xx as usize])
            } else {
                0.0
            }
        };
        (1.0 - ly) * ((1.0 - lx) * get(y0, x0) + lx * get(y0, x0 + 1))
            + ly * ((1.0 - lx) * get(y0 + 1, x0) + lx * get(y0 + 1, x0 + 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_deform_conv2d_3x3_f64(
        x: &[f32],
        offset: &[f32],
        w_mat: &[f32],
        bias: Option<&[f32]>,
        batch: usize,
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
        act: VisionActivation,
    ) -> Vec<f32> {
        let hw = h * w;
        let mut out = vec![0.0_f32; batch * c_out * hw];
        for bi in 0..batch {
            for co in 0..c_out {
                let b_val = bias.map_or(0.0_f64, |b| f64::from(b[co]));
                for oh in 0..h {
                    for ow in 0..w {
                        let mut acc = b_val;
                        let off_base = bi * 18 * hw + oh * w + ow;
                        for ci in 0..c_in {
                            for k_pos in 0..9 {
                                let ky = k_pos / 3;
                                let kx = k_pos % 3;
                                let dy = offset[off_base + (2 * k_pos) * hw];
                                let dx = offset[off_base + (2 * k_pos + 1) * hw];
                                let fy = (oh as isize + ky as isize - 1) as f32 + dy;
                                let fx = (ow as isize + kx as isize - 1) as f32 + dx;
                                let s = ref_bilinear_sample_f64(x, bi, ci, c_in, h, w, fy, fx);
                                acc += s * f64::from(w_mat[(co * c_in + ci) * 9 + k_pos]);
                            }
                        }
                        out[((bi * c_out + co) * h + oh) * w + ow] =
                            apply_vision_act_f64(acc, act) as f32;
                    }
                }
            }
        }
        out
    }

    // ============================================================================================
    // PILLAR A: v0.11.0 Generic FP16/BF16 Inference Ops (`SharedInferOps`, 40 tests)
    // ============================================================================================

    #[test]
    fn p_a01_infer_embed_q4_f16_vs_bf16_group64_and_128_parity() -> Result<()> {
        let fx = gpu();
        for &g in &[64_usize, 128] {
            let (vocab, hidden) = (23_usize, 256_usize);
            let tok_ids = [0_u32, 1, 11, 22, 5];
            let tok_buf = fx.dev.device_buffer_from_slice(&tok_ids)?;
            let mut results = Vec::new();
            for dtype in BOTH_DTYPES {
                assert_eq!(fx.infer(dtype).dtype(), dtype);
                let (wq, sc, bi, dense) =
                    pack_quant_fixture(&fx.dev, 4, g, vocab, hidden, dtype, 101, false)?;
                let out = fx
                    .dev
                    .alloc_buffer(tok_ids.len() * hidden * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).embed_lookup_quant(
                    &mut cmd,
                    tok_buf.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    out.view(),
                    4,
                    InferEmbedParams {
                        m: tok_ids.len() as u32,
                        hidden: hidden as u32,
                        g: g as u32,
                        vocab_size: vocab as u32,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(out.as_bytes()?, tok_ids.len() * hidden, dtype);
                let want: Vec<f32> = tok_ids
                    .iter()
                    .flat_map(|&id| {
                        let base = (id as usize) * hidden;
                        dense[base..base + hidden].iter().map(|&v| v as f32)
                    })
                    .collect();
                let (atol, rtol) = tol_for(dtype);
                assert_close(&format!("embed_q4_g{g}_{dtype:?}"), &got, &want, atol, rtol);
                results.push(got);
            }
            assert_close(
                &format!("embed_q4_g{g}_f16_vs_bf16"),
                &results[0],
                &results[1],
                3e-2,
                3e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn p_a02_infer_embed_q6_f16_and_bf16_unaligned_bit_boundaries() -> Result<()> {
        let fx = gpu();
        let (vocab, hidden) = (17_usize, 192_usize);
        let tok_ids = [0_u32, 3, 9, 16];
        let tok_buf = fx.dev.device_buffer_from_slice(&tok_ids)?;
        for &g in &[32_usize, 64] {
            for dtype in BOTH_DTYPES {
                let (wq, sc, bi, dense) =
                    pack_quant_fixture(&fx.dev, 6, g, vocab, hidden, dtype, 202, false)?;
                let out = fx
                    .dev
                    .alloc_buffer(tok_ids.len() * hidden * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).embed_lookup_quant(
                    &mut cmd,
                    tok_buf.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    out.view(),
                    6,
                    InferEmbedParams {
                        m: tok_ids.len() as u32,
                        hidden: hidden as u32,
                        g: g as u32,
                        vocab_size: vocab as u32,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(out.as_bytes()?, tok_ids.len() * hidden, dtype);
                let want: Vec<f32> = tok_ids
                    .iter()
                    .flat_map(|&id| {
                        let base = (id as usize) * hidden;
                        dense[base..base + hidden].iter().map(|&v| v as f32)
                    })
                    .collect();
                let (atol, rtol) = tol_for(dtype);
                assert_close(&format!("embed_q6_g{g}_{dtype:?}"), &got, &want, atol, rtol);
            }
        }
        Ok(())
    }

    #[test]
    fn p_a03_infer_embed_q8_f16_and_bf16_full_code_range_0_to_255() -> Result<()> {
        let fx = gpu();
        let (vocab, hidden, g) = (4_usize, 256_usize, 64_usize);
        let tok_ids = [0_u32, 1, 2, 3];
        let tok_buf = fx.dev.device_buffer_from_slice(&tok_ids)?;
        let mut raw = vec![0_u8; vocab * hidden];
        for r in 0..vocab {
            for c in 0..hidden {
                raw[r * hidden + c] = ((c + r * 64) & 0xFF) as u8;
            }
        }
        let wq = fx.dev.device_buffer_from_slice(&raw)?;
        for dtype in BOTH_DTYPES {
            let scales = det_acts(vocab * (hidden / g), 301, 0.05, dtype);
            let biases = det_acts(vocab * (hidden / g), 302, 1.5, dtype);
            let sc_buf = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&scales, dtype))?;
            let bi_buf = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&biases, dtype))?;
            let out = fx
                .dev
                .alloc_buffer(tok_ids.len() * hidden * 2, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).embed_lookup_quant(
                &mut cmd,
                tok_buf.view(),
                wq.view(),
                sc_buf.view(),
                bi_buf.view(),
                out.view(),
                8,
                InferEmbedParams {
                    m: tok_ids.len() as u32,
                    hidden: hidden as u32,
                    g: g as u32,
                    vocab_size: vocab as u32,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(out.as_bytes()?, tok_ids.len() * hidden, dtype);
            let mut want = Vec::with_capacity(vocab * hidden);
            for r in 0..vocab {
                for c in 0..hidden {
                    let grp = r * (hidden / g) + c / g;
                    let v = f64::from(raw[r * hidden + c]) * f64::from(scales[grp])
                        + f64::from(biases[grp]);
                    want.push(v as f32);
                }
            }
            let (atol, rtol) = tol_for(dtype);
            assert_close(&format!("embed_q8_full_{dtype:?}"), &got, &want, atol, rtol);
        }
        Ok(())
    }

    #[test]
    fn p_a04_infer_embed_oob_token_clamping_and_duplicate_ids() -> Result<()> {
        let fx = gpu();
        let (vocab, hidden, g) = (11_usize, 64_usize, 32_usize);
        let tok_ids = [10_u32, 11, 500, u32::MAX, 4, 4];
        let tok_buf = fx.dev.device_buffer_from_slice(&tok_ids)?;
        for dtype in BOTH_DTYPES {
            let (wq, sc, bi, _dense) =
                pack_quant_fixture(&fx.dev, 4, g, vocab, hidden, dtype, 404, false)?;
            let out = fx
                .dev
                .alloc_buffer(tok_ids.len() * hidden * 2, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).embed_lookup_quant(
                &mut cmd,
                tok_buf.view(),
                wq.view(),
                sc.view(),
                bi.view(),
                out.view(),
                4,
                InferEmbedParams {
                    m: tok_ids.len() as u32,
                    hidden: hidden as u32,
                    g: g as u32,
                    vocab_size: vocab as u32,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(out.as_bytes()?, tok_ids.len() * hidden, dtype);
            let last_row = &got[0..hidden];
            for row_idx in 1..=3 {
                assert_eq!(
                    &got[row_idx * hidden..(row_idx + 1) * hidden],
                    last_row,
                    "OOB token row {row_idx} must clamp identically to vocab-1 ({dtype:?})"
                );
            }
            assert_eq!(
                &got[4 * hidden..5 * hidden],
                &got[5 * hidden..6 * hidden],
                "duplicate token IDs must be bit-identical ({dtype:?})"
            );
        }
        Ok(())
    }

    #[test]
    fn p_a05_infer_embed_zero_dim_noop_guards() -> Result<()> {
        let fx = gpu();
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        for dtype in BOTH_DTYPES {
            let sentinel = vec![q_rt(3.25, dtype); 32];
            let out = fx.dev.buffer_from_slice(&encode_acts(&sentinel, dtype))?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).embed_lookup_quant(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                4,
                InferEmbedParams {
                    m: 0,
                    hidden: 32,
                    g: 32,
                    vocab_size: 8,
                },
            )?;
            fx.infer(dtype).embed_lookup_quant(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                8,
                InferEmbedParams {
                    m: 2,
                    hidden: 0,
                    g: 32,
                    vocab_size: 8,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(out.as_bytes()?, sentinel.len(), dtype);
            assert_eq!(got, sentinel, "zero-dim embed must not mutate output");
        }
        Ok(())
    }

    #[test]
    fn p_a06_infer_embed_invalid_args_rejection() -> Result<()> {
        let fx = gpu();
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let ops = fx.infer(ActivationDType::Bf16);
        let mut cmd = fx.dev.begin_batch()?;

        for bad_bits in [0_u32, 2, 3, 5, 7, 16] {
            assert!(
                ops.embed_lookup_quant(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    bad_bits,
                    InferEmbedParams {
                        m: 1,
                        hidden: 64,
                        g: 32,
                        vocab_size: 8,
                    },
                )
                .is_err(),
                "bits={bad_bits} must be rejected"
            );
        }
        for bad_params in [
            InferEmbedParams {
                m: 1,
                hidden: 64,
                g: 0,
                vocab_size: 8,
            },
            InferEmbedParams {
                m: 1,
                hidden: 48,
                g: 32,
                vocab_size: 8,
            },
            InferEmbedParams {
                m: 1,
                hidden: 64,
                g: 32,
                vocab_size: 0,
            },
        ] {
            assert!(
                ops.embed_lookup_quant(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    4,
                    bad_params,
                )
                .is_err(),
                "invalid embed params {bad_params:?} must be rejected"
            );
        }
        // Misaligned hidden for Q4 (odd) and Q6 (not multiple of 4).
        assert!(
            ops.embed_lookup_quant(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                4,
                InferEmbedParams {
                    m: 1,
                    hidden: 3,
                    g: 1,
                    vocab_size: 8,
                },
            )
            .is_err()
        );
        assert!(
            ops.embed_lookup_quant(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                6,
                InferEmbedParams {
                    m: 1,
                    hidden: 6,
                    g: 2,
                    vocab_size: 8,
                },
            )
            .is_err()
        );
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn p_a07_infer_qmv_3b_f16_and_bf16_prime_n_and_multi_group_sizes() -> Result<()> {
        let fx = gpu();
        let (n, k) = (37_usize, 256_usize);
        for &g in &[32_usize, 64, 128] {
            for dtype in BOTH_DTYPES {
                let (wq, sc, bi, dense) =
                    pack_quant_fixture(&fx.dev, 3, g, n, k, dtype, 700 + g as u64, false)?;
                let x = det_acts(k, 701 + g as u64, 0.45, dtype);
                let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                let y_buf = fx.dev.alloc_buffer(n * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).qmv_affine(
                    &mut cmd,
                    x_buf.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    y_buf.view(),
                    3,
                    InferQuantParams {
                        m: 1,
                        n: n as u32,
                        k: k as u32,
                        g: g as u32,
                        add_residual: 0,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(y_buf.as_bytes()?, n, dtype);
                let want = ref_matmul_nt_f64(&x, &dense, None, 1, n, k);
                let (atol, rtol) = tol_for(dtype);
                assert_close(&format!("qmv_3b_g{g}_{dtype:?}"), &got, &want, atol, rtol);
            }
        }
        Ok(())
    }

    #[test]
    fn p_a08_infer_qmv_4b_vs_narrow_4b_exact_equivalence_prime_n() -> Result<()> {
        let fx = gpu();
        let (k, g) = (192_usize, 32_usize);
        for &n in &[1_usize, 3, 5, 17, 67, 255, 257] {
            for dtype in BOTH_DTYPES {
                let (wq, sc, bi, dense) =
                    pack_quant_fixture(&fx.dev, 4, g, n, k, dtype, 800 + n as u64, false)?;
                let x = det_acts(k, 801 + n as u64, 0.4, dtype);
                let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                let y_wide = fx.dev.alloc_buffer(n * 2, Placement::Host)?;
                let y_narrow = fx.dev.alloc_buffer(n * 2, Placement::Host)?;
                let y_auto = fx.dev.alloc_buffer(n * 2, Placement::Host)?;
                let params = InferQuantParams {
                    m: 1,
                    n: n as u32,
                    k: k as u32,
                    g: g as u32,
                    add_residual: 0,
                };
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).qmv_affine(
                    &mut cmd,
                    x_buf.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    y_wide.view(),
                    4,
                    params,
                )?;
                fx.infer(dtype).qmv_narrow_4b(
                    &mut cmd,
                    x_buf.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    y_narrow.view(),
                    params,
                )?;
                fx.infer(dtype).linear_affine(
                    &mut cmd,
                    x_buf.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    y_auto.view(),
                    4,
                    params,
                )?;
                cmd.commit_and_wait()?;
                let g_wide = decode_acts(y_wide.as_bytes()?, n, dtype);
                let g_narrow = decode_acts(y_narrow.as_bytes()?, n, dtype);
                let g_auto = decode_acts(y_auto.as_bytes()?, n, dtype);
                let want = ref_matmul_nt_f64(&x, &dense, None, 1, n, k);
                assert_eq!(
                    g_wide, g_narrow,
                    "qmv_affine vs qmv_narrow_4b must be bit-identical (n={n}, {dtype:?})"
                );
                assert_eq!(g_wide, g_auto, "linear_affine must match qmv (n={n})");
                let (atol, rtol) = tol_for(dtype);
                assert_close(&format!("qmv4b_n{n}_{dtype:?}"), &g_wide, &want, atol, rtol);
            }
        }
        Ok(())
    }

    #[test]
    fn p_a09_infer_qmv_6b_and_8b_large_k_cross_512_chunks() -> Result<()> {
        let fx = gpu();
        let n = 29_usize;
        // K=528 = 512 + 16 (crosses 512-element QMV loop stride); K=768 = 512 + 256.
        for &(k, g) in &[(528_usize, 16_usize), (768, 64)] {
            for &bits in &[6_usize, 8] {
                for dtype in BOTH_DTYPES {
                    let (wq, sc, bi, dense) = pack_quant_fixture(
                        &fx.dev,
                        bits,
                        g,
                        n,
                        k,
                        dtype,
                        900 + k as u64 + bits as u64,
                        false,
                    )?;
                    let x = det_acts(k, 905 + k as u64, 0.25, dtype);
                    let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                    let y_buf = fx.dev.alloc_buffer(n * 2, Placement::Host)?;
                    let mut cmd = fx.dev.begin_batch()?;
                    fx.infer(dtype).qmv_affine(
                        &mut cmd,
                        x_buf.view(),
                        wq.view(),
                        sc.view(),
                        bi.view(),
                        y_buf.view(),
                        bits as u32,
                        InferQuantParams {
                            m: 1,
                            n: n as u32,
                            k: k as u32,
                            g: g as u32,
                            add_residual: 0,
                        },
                    )?;
                    cmd.commit_and_wait()?;
                    let got = decode_acts(y_buf.as_bytes()?, n, dtype);
                    let want = ref_matmul_nt_f64(&x, &dense, None, 1, n, k);
                    let (atol, rtol) = tol_for(dtype);
                    assert_close(
                        &format!("qmv_q{bits}_k{k}_{dtype:?}"),
                        &got,
                        &want,
                        atol * 2.0,
                        rtol,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_a10_infer_qmm_fixed_m_all_specializations_m2_to_m8_q3_q4() -> Result<()> {
        let fx = gpu();
        let (n, k, g) = (29_usize, 128_usize, 32_usize);
        for &bits in &[3_usize, 4] {
            for dtype in BOTH_DTYPES {
                let (wq, sc, bi, dense) =
                    pack_quant_fixture(&fx.dev, bits, g, n, k, dtype, 1000 + bits as u64, false)?;
                let (atol, rtol) = tol_for(dtype);
                for m in 2_usize..=8 {
                    let x = det_acts(m * k, 1010 + m as u64, 0.45, dtype);
                    let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                    let y_buf = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
                    let mut cmd = fx.dev.begin_batch()?;
                    fx.infer(dtype).qmm_fixed_m(
                        &mut cmd,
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
                            g: g as u32,
                            add_residual: 0,
                        },
                    )?;
                    cmd.commit_and_wait()?;
                    let got = decode_acts(y_buf.as_bytes()?, m * n, dtype);
                    let want = ref_matmul_nt_f64(&x, &dense, None, m, n, k);
                    assert_close(
                        &format!("qmm_fixed_q{bits}_m{m}_{dtype:?}"),
                        &got,
                        &want,
                        atol,
                        rtol,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_a11_infer_qmm_fixed_m_all_specializations_m2_to_m8_q6_q8() -> Result<()> {
        let fx = gpu();
        let (n, k, g) = (31_usize, 256_usize, 64_usize);
        for &bits in &[6_usize, 8] {
            for dtype in BOTH_DTYPES {
                let (wq, sc, bi, dense) =
                    pack_quant_fixture(&fx.dev, bits, g, n, k, dtype, 1100 + bits as u64, false)?;
                let (atol, rtol) = tol_for(dtype);
                for m in 2_usize..=8 {
                    let x = det_acts(m * k, 1110 + m as u64, 0.2, dtype);
                    let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                    let y_buf = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
                    let mut cmd = fx.dev.begin_batch()?;
                    fx.infer(dtype).qmm_fixed_m(
                        &mut cmd,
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
                            g: g as u32,
                            add_residual: 0,
                        },
                    )?;
                    cmd.commit_and_wait()?;
                    let got = decode_acts(y_buf.as_bytes()?, m * n, dtype);
                    let want = ref_matmul_nt_f64(&x, &dense, None, m, n, k);
                    assert_close(
                        &format!("qmm_fixed_q{bits}_m{m}_{dtype:?}"),
                        &got,
                        &want,
                        atol * 2.0,
                        rtol,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_a12_infer_qmm_fixed_m_multi_tile_m_gt_8() -> Result<()> {
        let fx = gpu();
        // M=17 -> 3 tiles of M_FIXED=8 (rows 0..8, 8..16, and partial single-row tile 16..17).
        let (m, n, k, g) = (17_usize, 23_usize, 128_usize, 32_usize);
        for &bits in &[4_usize, 8] {
            for dtype in BOTH_DTYPES {
                let (wq, sc, bi, dense) =
                    pack_quant_fixture(&fx.dev, bits, g, n, k, dtype, 1200 + bits as u64, false)?;
                let x = det_acts(m * k, 1205, 0.25, dtype);
                let y0 = det_acts(m * n, 1206, 0.3, dtype);
                let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                let y_buf = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).qmm_fixed_m(
                    &mut cmd,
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
                        g: g as u32,
                        add_residual: 1,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(y_buf.as_bytes()?, m * n, dtype);
                let want = ref_matmul_nt_f64(&x, &dense, Some(&y0), m, n, k);
                let (atol, rtol) = tol_for(dtype);
                assert_close(
                    &format!("qmm_fixed_m17_q{bits}_{dtype:?}"),
                    &got,
                    &want,
                    atol * 2.0,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a13_infer_qmm_tiled_prime_m_n_across_bm32_bn32_q3_q4_q6_q8() -> Result<()> {
        let fx = gpu();
        let (k, g) = (128_usize, 64_usize);
        for &(m, n) in &[(17_usize, 19_usize), (33, 37), (65, 67)] {
            for &bits in &[3_usize, 4, 6, 8] {
                for dtype in BOTH_DTYPES {
                    let (wq, sc, bi, dense) = pack_quant_fixture(
                        &fx.dev,
                        bits,
                        g,
                        n,
                        k,
                        dtype,
                        1300 + m as u64 + bits as u64,
                        false,
                    )?;
                    let x = det_acts(m * k, 1310 + m as u64, 0.2, dtype);
                    let y0 = det_acts(m * n, 1320 + n as u64, 0.25, dtype);
                    let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                    let add_res = u32::from(bits % 2 == 0);
                    let y_buf = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
                    let mut cmd = fx.dev.begin_batch()?;
                    fx.infer(dtype).qmm_tiled(
                        &mut cmd,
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
                            g: g as u32,
                            add_residual: add_res,
                        },
                    )?;
                    cmd.commit_and_wait()?;
                    let got = decode_acts(y_buf.as_bytes()?, m * n, dtype);
                    let want = ref_matmul_nt_f64(
                        &x,
                        &dense,
                        if add_res != 0 { Some(&y0) } else { None },
                        m,
                        n,
                        k,
                    );
                    let (atol, rtol) = tol_for(dtype);
                    assert_close(
                        &format!("qmm_tiled_q{bits}_{m}x{n}_{dtype:?}"),
                        &got,
                        &want,
                        atol * 2.0,
                        rtol,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_a14_infer_qmm_tiled_k_tail_non_multiple_of_64() -> Result<()> {
        let fx = gpu();
        // K=144 = 2*64 + 16 (non-multiple of both BK=64 for F16 and BK=32 for Bf16!), G=16.
        let (m, n, k, g) = (35_usize, 37_usize, 144_usize, 16_usize);
        for &bits in &[3_usize, 4, 6, 8] {
            for dtype in BOTH_DTYPES {
                let (wq, sc, bi, dense) =
                    pack_quant_fixture(&fx.dev, bits, g, n, k, dtype, 1400 + bits as u64, false)?;
                let x = det_acts(m * k, 1405, 0.25, dtype);
                let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                let y_buf = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).qmm_tiled(
                    &mut cmd,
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
                        g: g as u32,
                        add_residual: 0,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(y_buf.as_bytes()?, m * n, dtype);
                let want = ref_matmul_nt_f64(&x, &dense, None, m, n, k);
                let (atol, rtol) = tol_for(dtype);
                assert_close(
                    &format!("qmm_tiled_ktail_q{bits}_{dtype:?}"),
                    &got,
                    &want,
                    atol * 2.0,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a15_infer_linear_affine_group_size_16_to_128_fp16_vs_bf16() -> Result<()> {
        let fx = gpu();
        let (n, k) = (25_usize, 256_usize);
        for &g in &[16_usize, 32, 64, 128] {
            for &m in &[1_usize, 7, 33] {
                let mut outs = Vec::new();
                for dtype in BOTH_DTYPES {
                    let (wq, sc, bi, dense) = pack_quant_fixture(
                        &fx.dev,
                        4,
                        g,
                        n,
                        k,
                        dtype,
                        1500 + g as u64 + m as u64,
                        false,
                    )?;
                    let x = det_acts(m * k, 1501 + m as u64, 0.35, dtype);
                    let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                    let y_buf = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
                    let mut cmd = fx.dev.begin_batch()?;
                    fx.infer(dtype).linear_affine(
                        &mut cmd,
                        x_buf.view(),
                        wq.view(),
                        sc.view(),
                        bi.view(),
                        y_buf.view(),
                        4,
                        InferQuantParams {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            g: g as u32,
                            add_residual: 0,
                        },
                    )?;
                    cmd.commit_and_wait()?;
                    let got = decode_acts(y_buf.as_bytes()?, m * n, dtype);
                    let want = ref_matmul_nt_f64(&x, &dense, None, m, n, k);
                    let (atol, rtol) = tol_for(dtype);
                    assert_close(
                        &format!("linear_g{g}_m{m}_{dtype:?}"),
                        &got,
                        &want,
                        atol,
                        rtol,
                    );
                    outs.push(got);
                }
                assert_rel_l2_or_abs(
                    &format!("linear_g{g}_m{m}_f16_vs_bf16"),
                    &outs[0],
                    &outs[1],
                    2e-2,
                    8e-2,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a16_infer_gate_up_swiglu_q3_q4_all_m_and_prime_inter() -> Result<()> {
        let fx = gpu();
        let (k, g) = (128_usize, 32_usize);
        for &inter in &[17_usize, 37] {
            for &bits in &[3_usize, 4] {
                for dtype in BOTH_DTYPES {
                    let (wq, sc, bi, dense) = pack_quant_fixture(
                        &fx.dev,
                        bits,
                        g,
                        inter * 2,
                        k,
                        dtype,
                        1600 + inter as u64 + bits as u64,
                        false,
                    )?;
                    let (atol, rtol) = tol_for(dtype);
                    for &m in &[1_usize, 2, 3, 5, 7, 13] {
                        let x = det_acts(m * k, 1610 + m as u64, 0.45, dtype);
                        let x_buf = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                        let y_fused = fx.dev.alloc_buffer(m * inter * 2, Placement::Host)?;
                        let gu_tmp = fx.dev.alloc_buffer(m * inter * 2 * 2, Placement::Device)?;
                        let y_unfused = fx.dev.alloc_buffer(m * inter * 2, Placement::Host)?;
                        let q_params = InferQuantParams {
                            m: m as u32,
                            n: (inter * 2) as u32,
                            k: k as u32,
                            g: g as u32,
                            add_residual: 0,
                        };
                        let mut cmd = fx.dev.begin_batch()?;
                        fx.infer(dtype).gate_up_swiglu_affine(
                            &mut cmd,
                            x_buf.view(),
                            wq.view(),
                            sc.view(),
                            bi.view(),
                            y_fused.view(),
                            bits as u32,
                            q_params,
                        )?;
                        fx.infer(dtype).linear_affine(
                            &mut cmd,
                            x_buf.view(),
                            wq.view(),
                            sc.view(),
                            bi.view(),
                            gu_tmp.view(),
                            bits as u32,
                            q_params,
                        )?;
                        fx.infer(dtype).swiglu_interleaved(
                            &mut cmd,
                            gu_tmp.view(),
                            y_unfused.view(),
                            InferSwiGluParams {
                                m: m as u32,
                                inter: inter as u32,
                            },
                        )?;
                        cmd.commit_and_wait()?;

                        let got_fused = decode_acts(y_fused.as_bytes()?, m * inter, dtype);
                        let got_unfused = decode_acts(y_unfused.as_bytes()?, m * inter, dtype);
                        let mut want = vec![0.0_f32; m * inter];
                        for mi in 0..m {
                            for ci in 0..inter {
                                let g_val: f64 = (0..k)
                                    .map(|ki| f64::from(x[mi * k + ki]) * dense[(ci * 2) * k + ki])
                                    .sum();
                                let u_val: f64 = (0..k)
                                    .map(|ki| {
                                        f64::from(x[mi * k + ki]) * dense[(ci * 2 + 1) * k + ki]
                                    })
                                    .sum();
                                want[mi * inter + ci] = (silu_f64(g_val) * u_val) as f32;
                            }
                        }
                        assert_close(
                            &format!("gate_up_q{bits}_i{inter}_m{m}_{dtype:?}"),
                            &got_fused,
                            &want,
                            atol,
                            rtol,
                        );
                        assert_close(
                            &format!("gate_up_fused_vs_unfused_q{bits}_m{m}_{dtype:?}"),
                            &got_fused,
                            &got_unfused,
                            atol,
                            rtol,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_a17_infer_quant_linearity_and_residual_superposition() -> Result<()> {
        let fx = gpu();
        let (n, k, g) = (23_usize, 128_usize, 32_usize);
        for &m in &[1_usize, 4, 15] {
            for dtype in BOTH_DTYPES {
                // zero_bias=true makes dequant(W) strictly linear in x: W(a*x1 + b*x2) = a*Wx1 +
                // b*Wx2.
                let (wq, sc, bi, _dense) =
                    pack_quant_fixture(&fx.dev, 4, g, n, k, dtype, 1700 + m as u64, true)?;
                let x1 = det_acts(m * k, 1701, 0.4, dtype);
                let x2 = det_acts(m * k, 1702, 0.4, dtype);
                let (a, b) = (1.5_f32, -0.75_f32);
                let x12: Vec<f32> = x1
                    .iter()
                    .zip(&x2)
                    .map(|(&u, &v)| q_rt(a * u + b * v, dtype))
                    .collect();
                let y0 = det_acts(m * n, 1703, 0.5, dtype);

                let b_x1 = fx.dev.device_buffer_from_slice(&encode_acts(&x1, dtype))?;
                let b_x2 = fx.dev.device_buffer_from_slice(&encode_acts(&x2, dtype))?;
                let b_x12 = fx.dev.device_buffer_from_slice(&encode_acts(&x12, dtype))?;
                let b_y1 = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
                let b_y2 = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
                let b_y12 = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
                let b_yres = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
                let base_p = InferQuantParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    g: g as u32,
                    add_residual: 0,
                };
                let res_p = InferQuantParams {
                    add_residual: 1,
                    ..base_p
                };
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).linear_affine(
                    &mut cmd,
                    b_x1.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    b_y1.view(),
                    4,
                    base_p,
                )?;
                fx.infer(dtype).linear_affine(
                    &mut cmd,
                    b_x2.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    b_y2.view(),
                    4,
                    base_p,
                )?;
                fx.infer(dtype).linear_affine(
                    &mut cmd,
                    b_x12.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    b_y12.view(),
                    4,
                    base_p,
                )?;
                fx.infer(dtype).linear_affine(
                    &mut cmd,
                    b_x1.view(),
                    wq.view(),
                    sc.view(),
                    bi.view(),
                    b_yres.view(),
                    4,
                    res_p,
                )?;
                cmd.commit_and_wait()?;

                let y1 = decode_acts(b_y1.as_bytes()?, m * n, dtype);
                let y2 = decode_acts(b_y2.as_bytes()?, m * n, dtype);
                let y12 = decode_acts(b_y12.as_bytes()?, m * n, dtype);
                let yres = decode_acts(b_yres.as_bytes()?, m * n, dtype);
                let lin_comb: Vec<f32> = y1.iter().zip(&y2).map(|(&u, &v)| a * u + b * v).collect();
                let res_comb: Vec<f32> = y0.iter().zip(&y1).map(|(&u, &v)| u + v).collect();
                let (atol, rtol) = tol_for(dtype);
                assert_close(
                    &format!("quant_linearity_m{m}_{dtype:?}"),
                    &y12,
                    &lin_comb,
                    atol * 2.0,
                    rtol,
                );
                assert_close(
                    &format!("quant_residual_m{m}_{dtype:?}"),
                    &yres,
                    &res_comb,
                    atol,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a18_infer_quant_zero_dim_noops_and_invalid_args_rejection() -> Result<()> {
        let fx = gpu();
        let ops = fx.infer(ActivationDType::F16);
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let sentinel = vec![q_rt(-2.5, ActivationDType::F16); 16];
        let out = fx
            .dev
            .buffer_from_slice(&encode_acts(&sentinel, ActivationDType::F16))?;

        let mut cmd = fx.dev.begin_batch()?;
        for zero_p in [
            InferQuantParams {
                m: 0,
                n: 16,
                k: 32,
                g: 32,
                add_residual: 0,
            },
            InferQuantParams {
                m: 2,
                n: 0,
                k: 32,
                g: 32,
                add_residual: 0,
            },
            InferQuantParams {
                m: 2,
                n: 16,
                k: 0,
                g: 32,
                add_residual: 0,
            },
        ] {
            ops.linear_affine(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                4,
                zero_p,
            )?;
            ops.qmv_affine(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                4,
                zero_p,
            )?;
            ops.qmv_narrow_4b(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                zero_p,
            )?;
            ops.qmm_fixed_m(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                4,
                zero_p,
            )?;
            ops.qmm_tiled(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                4,
                zero_p,
            )?;
            ops.gate_up_swiglu_affine(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                4,
                zero_p,
            )?;
        }

        // Invalid bit widths, group sizes, m=1 on qmm_fixed_m, odd N / unsupported bits on gate_up.
        for bad_bits in [0_u32, 1, 2, 5, 7, 16] {
            assert!(
                ops.linear_affine(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    out.view(),
                    bad_bits,
                    InferQuantParams {
                        m: 1,
                        n: 16,
                        k: 64,
                        g: 32,
                        add_residual: 0,
                    },
                )
                .is_err()
            );
        }
        for bad_g in [0_u32, 8, 24, 48] {
            assert!(
                ops.linear_affine(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    out.view(),
                    4,
                    InferQuantParams {
                        m: 1,
                        n: 16,
                        k: 64,
                        g: bad_g,
                        add_residual: 0,
                    },
                )
                .is_err(),
                "bad group size g={bad_g} must be rejected for k=64"
            );
        }
        assert!(
            ops.qmm_fixed_m(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                4,
                InferQuantParams {
                    m: 1,
                    n: 16,
                    k: 64,
                    g: 32,
                    add_residual: 0,
                },
            )
            .is_err(),
            "qmm_fixed_m must reject m=1"
        );
        for bad_bits in [6_u32, 8] {
            assert!(
                ops.gate_up_swiglu_affine(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    out.view(),
                    bad_bits,
                    InferQuantParams {
                        m: 1,
                        n: 16,
                        k: 64,
                        g: 32,
                        add_residual: 0,
                    },
                )
                .is_err()
            );
        }
        assert!(
            ops.gate_up_swiglu_affine(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                dummy.view(),
                dummy.view(),
                out.view(),
                4,
                InferQuantParams {
                    m: 1,
                    n: 15,
                    k: 64,
                    g: 32,
                    add_residual: 0,
                },
            )
            .is_err(),
            "gate_up_swiglu_affine must reject odd N"
        );
        cmd.commit_and_wait()?;
        let got = decode_acts(out.as_bytes()?, sentinel.len(), ActivationDType::F16);
        assert_eq!(got, sentinel, "zero-dim quant noops must leave sentinel");
        Ok(())
    }

    #[test]
    fn p_a19_infer_rms_norm_prime_dims_and_scale_invariance() -> Result<()> {
        let fx = gpu();
        for &d in &[1_usize, 3, 17, 31, 33, 63, 129, 257] {
            let m = 4_usize;
            let eps = 1e-6_f32;
            for dtype in BOTH_DTYPES {
                let x = det_acts(m * d, 1900 + d as u64, 1.2, dtype);
                let x_scaled: Vec<f32> = x.iter().map(|&v| q_rt(v * 3.5, dtype)).collect();
                let w = det_acts(d, 1910 + d as u64, 1.1, dtype);
                let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                let bxs = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&x_scaled, dtype))?;
                let bw = fx.dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
                let by = fx.dev.alloc_buffer(m * d * 2, Placement::Host)?;
                let bys = fx.dev.alloc_buffer(m * d * 2, Placement::Host)?;
                let params = InferNormParams {
                    m: m as u32,
                    d: d as u32,
                    eps,
                };
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype)
                    .rms_norm(&mut cmd, bx.view(), bw.view(), by.view(), params)?;
                fx.infer(dtype)
                    .rms_norm(&mut cmd, bxs.view(), bw.view(), bys.view(), params)?;
                cmd.commit_and_wait()?;

                let got = decode_acts(by.as_bytes()?, m * d, dtype);
                let got_s = decode_acts(bys.as_bytes()?, m * d, dtype);
                let mut want = vec![0.0_f32; m * d];
                for mi in 0..m {
                    let row = &x[mi * d..(mi + 1) * d];
                    let mean_sq = row
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum::<f64>()
                        / d as f64;
                    let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
                    for i in 0..d {
                        want[mi * d + i] = (f64::from(row[i]) * inv * f64::from(w[i])) as f32;
                    }
                }
                let (atol, rtol) = tol_for(dtype);
                assert_close(&format!("rms_d{d}_{dtype:?}"), &got, &want, atol, rtol);
                assert_close(
                    &format!("rms_scale_inv_d{d}_{dtype:?}"),
                    &got,
                    &got_s,
                    atol,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a20_infer_rms_norm_zero_input_eps_guard_and_zero_dim_noop() -> Result<()> {
        let fx = gpu();
        for dtype in BOTH_DTYPES {
            let (m, d) = (2_usize, 37_usize);
            let mut x = vec![0.0_f32; m * d];
            // Row 0 = all zeros; Row 1 = constant +4.0.
            for v in &mut x[d..2 * d] {
                *v = 4.0;
            }
            let w = det_acts(d, 2001, 1.5, dtype);
            let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
            let bw = fx.dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
            let by = fx.dev.alloc_buffer(m * d * 2, Placement::Host)?;
            let sentinel = vec![q_rt(7.5, dtype); 16];
            let b_noop = fx.dev.buffer_from_slice(&encode_acts(&sentinel, dtype))?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).rms_norm(
                &mut cmd,
                bx.view(),
                bw.view(),
                by.view(),
                InferNormParams {
                    m: m as u32,
                    d: d as u32,
                    eps: 1e-6,
                },
            )?;
            fx.infer(dtype).rms_norm(
                &mut cmd,
                bx.view(),
                bw.view(),
                b_noop.view(),
                InferNormParams {
                    m: 0,
                    d: d as u32,
                    eps: 1e-6,
                },
            )?;
            fx.infer(dtype).rms_norm(
                &mut cmd,
                bx.view(),
                bw.view(),
                b_noop.view(),
                InferNormParams {
                    m: 1,
                    d: 0,
                    eps: 1e-6,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(by.as_bytes()?, m * d, dtype);
            for (i, &v) in got[0..d].iter().enumerate() {
                assert_eq!(v, 0.0, "zero row[{i}] must remain 0.0 (no NaN)");
            }
            let (atol, rtol) = tol_for(dtype);
            assert_close(
                &format!("rms_const_row_{dtype:?}"),
                &got[d..2 * d],
                &w,
                atol,
                rtol,
            );
            assert_eq!(
                decode_acts(b_noop.as_bytes()?, sentinel.len(), dtype),
                sentinel
            );
        }
        Ok(())
    }

    #[test]
    fn p_a21_infer_qk_rope_scatter_head_dim_192_and_256_multi_simdgroup() -> Result<()> {
        let fx = gpu();
        for &head_dim in &[192_usize, 256] {
            for &has_qk_norm in &[0_u32, 1] {
                for dtype in BOTH_DTYPES {
                    let (m, n_heads, n_kv, pool_slots) = (3_usize, 4_usize, 2_usize, 7_usize);
                    let q_dim = n_heads * head_dim;
                    let kv_dim = n_kv * head_dim;
                    let stride = q_dim + 2 * kv_dim;
                    let qkv = det_acts(m * stride, 2100 + head_dim as u64, 1.0, dtype);
                    let q_nw = det_acts(head_dim, 2101, 1.2, dtype);
                    let k_nw = det_acts(head_dim, 2102, 0.85, dtype);
                    let rope_offsets = [1_u32, 17, 63];
                    let write_slots = [5_u32, 0, 3];
                    let eps = 1e-6_f32;
                    let theta = 500_000.0_f32;

                    let b_qkv = fx.dev.device_buffer_from_slice(&encode_acts(&qkv, dtype))?;
                    let b_qnw = fx
                        .dev
                        .device_buffer_from_slice(&encode_acts(&q_nw, dtype))?;
                    let b_knw = fx
                        .dev
                        .device_buffer_from_slice(&encode_acts(&k_nw, dtype))?;
                    let b_rope = fx.dev.device_buffer_from_slice(&rope_offsets)?;
                    let b_slots = fx.dev.device_buffer_from_slice(&write_slots)?;
                    let q_out = fx.dev.alloc_buffer(m * q_dim * 2, Placement::Host)?;
                    let k_pool = fx
                        .dev
                        .alloc_zeroed_buffer(pool_slots * kv_dim * 2, Placement::Host)?;
                    let v_pool = fx
                        .dev
                        .alloc_zeroed_buffer(pool_slots * kv_dim * 2, Placement::Host)?;

                    let mut cmd = fx.dev.begin_batch()?;
                    fx.infer(dtype).qk_norm_rope_scatter_kv(
                        &mut cmd,
                        b_qkv.view(),
                        b_qnw.view(),
                        b_knw.view(),
                        b_rope.view(),
                        b_slots.view(),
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
                    cmd.commit_and_wait()?;

                    let got_q = decode_acts(q_out.as_bytes()?, m * q_dim, dtype);
                    let got_k = decode_acts(k_pool.as_bytes()?, pool_slots * kv_dim, dtype);
                    let got_v = decode_acts(v_pool.as_bytes()?, pool_slots * kv_dim, dtype);
                    let (atol, rtol) = tol_for(dtype);
                    let half_d = head_dim / 2;

                    for mi in 0..m {
                        let pos = f64::from(rope_offsets[mi]);
                        let row = &qkv[mi * stride..(mi + 1) * stride];
                        for h in 0..n_heads {
                            let src = &row[h * head_dim..(h + 1) * head_dim];
                            let inv = if has_qk_norm != 0 {
                                1.0 / (src
                                    .iter()
                                    .map(|&v| f64::from(v) * f64::from(v))
                                    .sum::<f64>()
                                    / head_dim as f64
                                    + f64::from(eps))
                                .sqrt()
                            } else {
                                1.0
                            };
                            let mut want = vec![0.0_f32; head_dim];
                            for i in 0..half_d {
                                let (n0, n1) = if has_qk_norm != 0 {
                                    (
                                        f64::from(src[i]) * inv * f64::from(q_nw[i]),
                                        f64::from(src[i + half_d])
                                            * inv
                                            * f64::from(q_nw[i + half_d]),
                                    )
                                } else {
                                    (f64::from(src[i]), f64::from(src[i + half_d]))
                                };
                                let ang =
                                    pos * f64::from(theta).powf(-2.0 * i as f64 / head_dim as f64);
                                let (s, c) = ang.sin_cos();
                                want[i] = (n0 * c - n1 * s) as f32;
                                want[i + half_d] = (n1 * c + n0 * s) as f32;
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
                        let slot = write_slots[mi] as usize;
                        for h in 0..n_kv {
                            let k_src = &row[q_dim + h * head_dim..q_dim + (h + 1) * head_dim];
                            let v_src = &row[q_dim + kv_dim + h * head_dim
                                ..q_dim + kv_dim + (h + 1) * head_dim];
                            let inv = if has_qk_norm != 0 {
                                1.0 / (k_src
                                    .iter()
                                    .map(|&v| f64::from(v) * f64::from(v))
                                    .sum::<f64>()
                                    / head_dim as f64
                                    + f64::from(eps))
                                .sqrt()
                            } else {
                                1.0
                            };
                            let mut want_k = vec![0.0_f32; head_dim];
                            for i in 0..half_d {
                                let (n0, n1) = if has_qk_norm != 0 {
                                    (
                                        f64::from(k_src[i]) * inv * f64::from(k_nw[i]),
                                        f64::from(k_src[i + half_d])
                                            * inv
                                            * f64::from(k_nw[i + half_d]),
                                    )
                                } else {
                                    (f64::from(k_src[i]), f64::from(k_src[i + half_d]))
                                };
                                let ang =
                                    pos * f64::from(theta).powf(-2.0 * i as f64 / head_dim as f64);
                                let (s, c) = ang.sin_cos();
                                want_k[i] = (n0 * c - n1 * s) as f32;
                                want_k[i + half_d] = (n1 * c + n0 * s) as f32;
                            }
                            let off = (slot * n_kv + h) * head_dim;
                            assert_close(
                                &format!("qk_rope_k_hd{head_dim}_n{has_qk_norm}_{dtype:?}"),
                                &got_k[off..off + head_dim],
                                &want_k,
                                atol,
                                rtol,
                            );
                            assert_eq!(&got_v[off..off + head_dim], v_src);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_a22_infer_qk_rope_norm_preservation_and_relative_pos_invariance() -> Result<()> {
        let fx = gpu();
        let (head_dim, n_heads, n_kv) = (64_usize, 1_usize, 1_usize);
        let stride = 3 * head_dim;
        for dtype in BOTH_DTYPES {
            let base_row = det_acts(stride, 2201, 1.0, dtype);
            // Duplicate the same Q, K, V across 4 rows at positions [0, 7, 100, 107]:
            // Relative distance (7 - 0) == (107 - 100) == 7 must produce identical <Q_rot, K_rot>!
            let m = 4_usize;
            let mut qkv = Vec::with_capacity(m * stride);
            for _ in 0..m {
                qkv.extend_from_slice(&base_row);
            }
            let rope_offsets = [0_u32, 7, 100, 107];
            let write_slots = [0_u32, 1, 2, 3];
            let ones = vec![1.0_f32; head_dim];

            let b_qkv = fx.dev.device_buffer_from_slice(&encode_acts(&qkv, dtype))?;
            let b_ones = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&ones, dtype))?;
            let b_rope = fx.dev.device_buffer_from_slice(&rope_offsets)?;
            let b_slots = fx.dev.device_buffer_from_slice(&write_slots)?;
            let q_out = fx.dev.alloc_buffer(m * head_dim * 2, Placement::Host)?;
            let k_pool = fx.dev.alloc_buffer(m * head_dim * 2, Placement::Host)?;
            let v_pool = fx.dev.alloc_buffer(m * head_dim * 2, Placement::Host)?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).qk_norm_rope_scatter_kv(
                &mut cmd,
                b_qkv.view(),
                b_ones.view(),
                b_ones.view(),
                b_rope.view(),
                b_slots.view(),
                q_out.view(),
                k_pool.view(),
                v_pool.view(),
                InferQkRopeParams {
                    m: m as u32,
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: head_dim as u32,
                    eps: 1e-6,
                    rope_theta: 10_000.0,
                    has_qk_norm: 0,
                },
            )?;
            cmd.commit_and_wait()?;

            let got_q = decode_acts(q_out.as_bytes()?, m * head_dim, dtype);
            let got_k = decode_acts(k_pool.as_bytes()?, m * head_dim, dtype);
            let norm_q0: f64 = base_row[0..head_dim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            for mi in 0..m {
                let nq: f64 = got_q[mi * head_dim..(mi + 1) * head_dim]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    (nq - norm_q0).abs() < 0.05,
                    "RoPE must preserve L2 norm (row {mi}, {dtype:?}): got={nq}, orig={norm_q0}"
                );
            }
            let dot_0_7: f64 = got_q[head_dim..2 * head_dim]
                .iter()
                .zip(&got_k[0..head_dim])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let dot_100_107: f64 = got_q[3 * head_dim..4 * head_dim]
                .iter()
                .zip(&got_k[2 * head_dim..3 * head_dim])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            assert!(
                (dot_0_7 - dot_100_107).abs() < 0.15,
                "RoPE dot product must depend only on relative distance ({dtype:?}): {dot_0_7} vs \
                 {dot_100_107}"
            );
        }
        Ok(())
    }

    #[test]
    fn p_a23_infer_qk_rope_zero_offset_identity_and_unwritten_slots_untouched() -> Result<()> {
        let fx = gpu();
        let (m, n_heads, n_kv, head_dim, pool_slots) =
            (2_usize, 2_usize, 2_usize, 64_usize, 5_usize);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let stride = q_dim + 2 * kv_dim;
        for dtype in BOTH_DTYPES {
            let qkv = det_acts(m * stride, 2301, 0.9, dtype);
            let rope_offsets = [0_u32, 0];
            let write_slots = [1_u32, 4]; // slots 0, 2, 3 untouched!
            let sentinel = vec![q_rt(-5.5, dtype); pool_slots * kv_dim];
            let ones = vec![1.0_f32; head_dim];

            let b_qkv = fx.dev.device_buffer_from_slice(&encode_acts(&qkv, dtype))?;
            let b_ones = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&ones, dtype))?;
            let b_rope = fx.dev.device_buffer_from_slice(&rope_offsets)?;
            let b_slots = fx.dev.device_buffer_from_slice(&write_slots)?;
            let q_out = fx.dev.alloc_buffer(m * q_dim * 2, Placement::Host)?;
            let k_pool = fx.dev.buffer_from_slice(&encode_acts(&sentinel, dtype))?;
            let v_pool = fx.dev.buffer_from_slice(&encode_acts(&sentinel, dtype))?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).qk_norm_rope_scatter_kv(
                &mut cmd,
                b_qkv.view(),
                b_ones.view(),
                b_ones.view(),
                b_rope.view(),
                b_slots.view(),
                q_out.view(),
                k_pool.view(),
                v_pool.view(),
                InferQkRopeParams {
                    m: m as u32,
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: head_dim as u32,
                    eps: 1e-6,
                    rope_theta: 10_000.0,
                    has_qk_norm: 0,
                },
            )?;
            cmd.commit_and_wait()?;

            let got_q = decode_acts(q_out.as_bytes()?, m * q_dim, dtype);
            let got_k = decode_acts(k_pool.as_bytes()?, pool_slots * kv_dim, dtype);
            let got_v = decode_acts(v_pool.as_bytes()?, pool_slots * kv_dim, dtype);
            for mi in 0..m {
                assert_eq!(
                    &got_q[mi * q_dim..(mi + 1) * q_dim],
                    &qkv[mi * stride..mi * stride + q_dim]
                );
                let sl = write_slots[mi] as usize;
                assert_eq!(
                    &got_k[sl * kv_dim..(sl + 1) * kv_dim],
                    &qkv[mi * stride + q_dim..mi * stride + q_dim + kv_dim]
                );
                assert_eq!(
                    &got_v[sl * kv_dim..(sl + 1) * kv_dim],
                    &qkv[mi * stride + q_dim + kv_dim..(mi + 1) * stride]
                );
            }
            for untouched in [0_usize, 2, 3] {
                assert_eq!(
                    &got_k[untouched * kv_dim..(untouched + 1) * kv_dim],
                    &sentinel[untouched * kv_dim..(untouched + 1) * kv_dim],
                    "unwritten k_pool slot {untouched} corrupted"
                );
                assert_eq!(
                    &got_v[untouched * kv_dim..(untouched + 1) * kv_dim],
                    &sentinel[untouched * kv_dim..(untouched + 1) * kv_dim],
                    "unwritten v_pool slot {untouched} corrupted"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a24_infer_qk_rope_invalid_head_dim_and_zero_dim_noop() -> Result<()> {
        let fx = gpu();
        let ops = fx.infer(ActivationDType::Bf16);
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let mut cmd = fx.dev.begin_batch()?;

        for bad_hd in [0_u32, 32, 48, 96, 100, 320] {
            assert!(
                ops.qk_norm_rope_scatter_kv(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    InferQkRopeParams {
                        m: 1,
                        n_heads: 2,
                        n_kv: 2,
                        head_dim: bad_hd,
                        eps: 1e-6,
                        rope_theta: 10_000.0,
                        has_qk_norm: 0,
                    },
                )
                .is_err(),
                "head_dim={bad_hd} must be rejected"
            );
        }
        // Zero-dim no-ops
        ops.qk_norm_rope_scatter_kv(
            &mut cmd,
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            InferQkRopeParams {
                m: 0,
                n_heads: 2,
                n_kv: 2,
                head_dim: 64,
                eps: 1e-6,
                rope_theta: 10_000.0,
                has_qk_norm: 1,
            },
        )?;
        ops.qk_norm_rope_scatter_kv(
            &mut cmd,
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            InferQkRopeParams {
                m: 2,
                n_heads: 0,
                n_kv: 0,
                head_dim: 64,
                eps: 1e-6,
                rope_theta: 10_000.0,
                has_qk_norm: 0,
            },
        )?;
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn p_a25_infer_paged_gqa_bidirectional_shared_slot_table() -> Result<()> {
        let fx = gpu();
        let (m, n_heads, n_kv, pool_slots) = (5_usize, 8_usize, 2_usize, 10_usize);
        let shared_slots = [9_u32, 2, 7, 0, 4, 6];
        let seq_lens = [6_u32; 5];
        for &head_dim in &[32_usize, 96, 128] {
            let scale = (head_dim as f32).sqrt().recip();
            for dtype in BOTH_DTYPES {
                let q = det_acts(m * n_heads * head_dim, 2501 + head_dim as u64, 0.7, dtype);
                let k_pool = det_acts(
                    pool_slots * n_kv * head_dim,
                    2502 + head_dim as u64,
                    0.7,
                    dtype,
                );
                let v_pool = det_acts(
                    pool_slots * n_kv * head_dim,
                    2503 + head_dim as u64,
                    0.7,
                    dtype,
                );
                let b_q = fx.dev.device_buffer_from_slice(&encode_acts(&q, dtype))?;
                let b_k = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&k_pool, dtype))?;
                let b_v = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&v_pool, dtype))?;
                let b_st = fx.dev.device_buffer_from_slice(&shared_slots)?;
                let b_sl = fx.dev.device_buffer_from_slice(&seq_lens)?;
                let out = fx
                    .dev
                    .alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;

                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).paged_gqa_attn(
                    &mut cmd,
                    b_q.view(),
                    b_k.view(),
                    b_v.view(),
                    b_st.view(),
                    b_sl.view(),
                    out.view(),
                    InferPagedAttnParams {
                        m: m as u32,
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        head_dim: head_dim as u32,
                        max_seq_stride: 0, // shared row 0 across all queries
                        scale,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(out.as_bytes()?, m * n_heads * head_dim, dtype);

                let mut want = vec![0.0_f32; m * n_heads * head_dim];
                for mi in 0..m {
                    for qh in 0..n_heads {
                        let kvh = qh / (n_heads / n_kv);
                        let q_vec = &q[(mi * n_heads + qh) * head_dim..][..head_dim];
                        let scores: Vec<f64> = shared_slots
                            .iter()
                            .map(|&sl| {
                                let k_vec =
                                    &k_pool[(sl as usize * n_kv + kvh) * head_dim..][..head_dim];
                                q_vec
                                    .iter()
                                    .zip(k_vec)
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                        let denom: f64 = exps.iter().sum();
                        for d in 0..head_dim {
                            let acc: f64 = shared_slots
                                .iter()
                                .enumerate()
                                .map(|(t, &sl)| {
                                    (exps[t] / denom)
                                        * f64::from(
                                            v_pool[(sl as usize * n_kv + kvh) * head_dim + d],
                                        )
                                })
                                .sum();
                            want[(mi * n_heads + qh) * head_dim + d] = acc as f32;
                        }
                    }
                }
                let (atol, rtol) = tol_for(dtype);
                assert_close(
                    &format!("paged_bidir_hd{head_dim}_{dtype:?}"),
                    &got,
                    &want,
                    atol,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a26_infer_paged_gqa_mqa_mha_small_head_dims_and_zero_seq_len() -> Result<()> {
        let fx = gpu();
        for &(n_heads, n_kv, head_dim) in &[(6_usize, 1_usize, 4_usize), (4, 4, 12), (4, 2, 44)] {
            let (m, pool_slots, max_stride) = (3_usize, 6_usize, 4_usize);
            let scale = (head_dim as f32).sqrt().recip();
            // Row 1 has seq_len == 0 -> must output exact zero!
            let slot_tables = [0_u32, 2, 5, 0, 1, 2, 3, 4, 4, 3, 0, 0];
            let seq_lens = [3_u32, 0, 2];
            for dtype in BOTH_DTYPES {
                let q = det_acts(m * n_heads * head_dim, 2601 + head_dim as u64, 0.8, dtype);
                let k_pool = det_acts(pool_slots * n_kv * head_dim, 2602, 0.8, dtype);
                let v_pool = det_acts(pool_slots * n_kv * head_dim, 2603, 0.8, dtype);
                let b_q = fx.dev.device_buffer_from_slice(&encode_acts(&q, dtype))?;
                let b_k = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&k_pool, dtype))?;
                let b_v = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&v_pool, dtype))?;
                let b_st = fx.dev.device_buffer_from_slice(&slot_tables)?;
                let b_sl = fx.dev.device_buffer_from_slice(&seq_lens)?;
                let out = fx
                    .dev
                    .alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;

                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).paged_gqa_attn(
                    &mut cmd,
                    b_q.view(),
                    b_k.view(),
                    b_v.view(),
                    b_st.view(),
                    b_sl.view(),
                    out.view(),
                    InferPagedAttnParams {
                        m: m as u32,
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        head_dim: head_dim as u32,
                        max_seq_stride: max_stride as u32,
                        scale,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(out.as_bytes()?, m * n_heads * head_dim, dtype);
                // Row 1 (seq_len=0) must be exact 0.0
                for &v in &got[n_heads * head_dim..2 * n_heads * head_dim] {
                    assert_eq!(v, 0.0, "seq_len=0 row must output exact zero");
                }
                // Verify rows 0 and 2 against FP64 reference.
                let (atol, rtol) = tol_for(dtype);
                for mi in [0_usize, 2] {
                    let len = seq_lens[mi] as usize;
                    for qh in 0..n_heads {
                        let kvh = qh / (n_heads / n_kv);
                        let q_vec = &q[(mi * n_heads + qh) * head_dim..][..head_dim];
                        let scores: Vec<f64> = (0..len)
                            .map(|t| {
                                let sl = slot_tables[mi * max_stride + t] as usize;
                                let k_vec = &k_pool[(sl * n_kv + kvh) * head_dim..][..head_dim];
                                q_vec
                                    .iter()
                                    .zip(k_vec)
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                        let denom: f64 = exps.iter().sum();
                        let want: Vec<f32> = (0..head_dim)
                            .map(|d| {
                                (0..len)
                                    .map(|t| {
                                        let sl = slot_tables[mi * max_stride + t] as usize;
                                        (exps[t] / denom)
                                            * f64::from(v_pool[(sl * n_kv + kvh) * head_dim + d])
                                    })
                                    .sum::<f64>() as f32
                            })
                            .collect();
                        let off = (mi * n_heads + qh) * head_dim;
                        assert_close(
                            &format!("paged_h{n_heads}_kv{n_kv}_hd{head_dim}_{dtype:?}"),
                            &got[off..off + head_dim],
                            &want,
                            atol,
                            rtol,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_a27_infer_paged_gqa_permutation_invariance_over_slots() -> Result<()> {
        let fx = gpu();
        let (m, n_heads, n_kv, head_dim, pool_slots) =
            (2_usize, 4_usize, 2_usize, 64_usize, 8_usize);
        let scale = (head_dim as f32).sqrt().recip();
        let slots_a = [0_u32, 1, 2, 3, 4, 5, 6, 7];
        let slots_b = [7_u32, 3, 5, 0, 6, 2, 4, 1];
        let seq_lens = [8_u32, 8];
        for dtype in BOTH_DTYPES {
            let q = det_acts(m * n_heads * head_dim, 2701, 0.7, dtype);
            let k_pool = det_acts(pool_slots * n_kv * head_dim, 2702, 0.7, dtype);
            let v_pool = det_acts(pool_slots * n_kv * head_dim, 2703, 0.7, dtype);
            let b_q = fx.dev.device_buffer_from_slice(&encode_acts(&q, dtype))?;
            let b_k = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&k_pool, dtype))?;
            let b_v = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&v_pool, dtype))?;
            let b_sa = fx.dev.device_buffer_from_slice(&slots_a)?;
            let b_sb = fx.dev.device_buffer_from_slice(&slots_b)?;
            let b_sl = fx.dev.device_buffer_from_slice(&seq_lens)?;
            let out_a = fx
                .dev
                .alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;
            let out_b = fx
                .dev
                .alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;
            let params = InferPagedAttnParams {
                m: m as u32,
                n_heads: n_heads as u32,
                n_kv: n_kv as u32,
                head_dim: head_dim as u32,
                max_seq_stride: 0,
                scale,
            };
            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).paged_gqa_attn(
                &mut cmd,
                b_q.view(),
                b_k.view(),
                b_v.view(),
                b_sa.view(),
                b_sl.view(),
                out_a.view(),
                params,
            )?;
            fx.infer(dtype).paged_gqa_attn(
                &mut cmd,
                b_q.view(),
                b_k.view(),
                b_v.view(),
                b_sb.view(),
                b_sl.view(),
                out_b.view(),
                params,
            )?;
            cmd.commit_and_wait()?;
            let ga = decode_acts(out_a.as_bytes()?, m * n_heads * head_dim, dtype);
            let gb = decode_acts(out_b.as_bytes()?, m * n_heads * head_dim, dtype);
            let (atol, rtol) = tol_for(dtype);
            assert_close(&format!("paged_perm_inv_{dtype:?}"), &ga, &gb, atol, rtol);
        }
        Ok(())
    }

    #[test]
    fn p_a28_infer_causal_gqa_flash_decoding_short_and_long_kv() -> Result<()> {
        let fx = gpu();
        // start_pos=0, m=5 -> seq_lens = 1, 2, 3 (some of the 4 simdgroups have -INF!), 4, 5.
        // start_pos=63, m=4 -> seq_lens = 64, 65, 66, 67 (long split-KV across 4 simdgroups).
        for &(start_pos, m, n_heads, n_kv, head_dim) in &[
            (0_usize, 5_usize, 6_usize, 1_usize, 64_usize),
            (63, 4, 8, 2, 128),
        ] {
            let total_kv = start_pos + m;
            let scale = (head_dim as f32).sqrt().recip();
            for dtype in BOTH_DTYPES {
                let q = det_acts(m * n_heads * head_dim, 2801 + start_pos as u64, 0.7, dtype);
                let k_pool = det_acts(
                    total_kv * n_kv * head_dim,
                    2802 + start_pos as u64,
                    0.7,
                    dtype,
                );
                let v_pool = det_acts(
                    total_kv * n_kv * head_dim,
                    2803 + start_pos as u64,
                    0.7,
                    dtype,
                );
                let b_q = fx.dev.device_buffer_from_slice(&encode_acts(&q, dtype))?;
                let b_k = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&k_pool, dtype))?;
                let b_v = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&v_pool, dtype))?;
                let out = fx
                    .dev
                    .alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).causal_gqa_attn(
                    &mut cmd,
                    b_q.view(),
                    b_k.view(),
                    b_v.view(),
                    out.view(),
                    InferCausalAttnParams {
                        m: m as u32,
                        start_pos: start_pos as u32,
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        head_dim: head_dim as u32,
                        scale,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(out.as_bytes()?, m * n_heads * head_dim, dtype);

                let mut want = vec![0.0_f32; m * n_heads * head_dim];
                for mi in 0..m {
                    let len = start_pos + mi + 1;
                    for qh in 0..n_heads {
                        let kvh = qh / (n_heads / n_kv);
                        let q_vec = &q[(mi * n_heads + qh) * head_dim..][..head_dim];
                        let scores: Vec<f64> = (0..len)
                            .map(|t| {
                                let k_vec = &k_pool[(t * n_kv + kvh) * head_dim..][..head_dim];
                                q_vec
                                    .iter()
                                    .zip(k_vec)
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                        let denom: f64 = exps.iter().sum();
                        for d in 0..head_dim {
                            let acc: f64 = (0..len)
                                .map(|t| {
                                    (exps[t] / denom)
                                        * f64::from(v_pool[(t * n_kv + kvh) * head_dim + d])
                                })
                                .sum();
                            want[(mi * n_heads + qh) * head_dim + d] = acc as f32;
                        }
                    }
                }
                let (atol, rtol) = tol_for(dtype);
                assert_close(
                    &format!("causal_gqa_sp{start_pos}_{dtype:?}"),
                    &got,
                    &want,
                    atol,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a29_infer_paged_vs_causal_gqa_exact_equivalence() -> Result<()> {
        let fx = gpu();
        let (m, start_pos, n_heads, n_kv) = (5_usize, 9_usize, 8_usize, 2_usize);
        let max_len = start_pos + m;
        let mut slot_tables = vec![0_u32; m * max_len];
        let mut seq_lens = Vec::with_capacity(m);
        for mi in 0..m {
            let len = start_pos + mi + 1;
            seq_lens.push(len as u32);
            for t in 0..len {
                slot_tables[mi * max_len + t] = t as u32;
            }
        }
        let b_st = fx.dev.device_buffer_from_slice(&slot_tables)?;
        let b_sl = fx.dev.device_buffer_from_slice(&seq_lens)?;
        for &head_dim in &[64_usize, 128] {
            let scale = (head_dim as f32).sqrt().recip();
            for dtype in BOTH_DTYPES {
                let q = det_acts(m * n_heads * head_dim, 2901 + head_dim as u64, 0.7, dtype);
                let k = det_acts(max_len * n_kv * head_dim, 2902, 0.7, dtype);
                let v = det_acts(max_len * n_kv * head_dim, 2903, 0.7, dtype);
                let b_q = fx.dev.device_buffer_from_slice(&encode_acts(&q, dtype))?;
                let b_k = fx.dev.device_buffer_from_slice(&encode_acts(&k, dtype))?;
                let b_v = fx.dev.device_buffer_from_slice(&encode_acts(&v, dtype))?;
                let out_p = fx
                    .dev
                    .alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;
                let out_c = fx
                    .dev
                    .alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).paged_gqa_attn(
                    &mut cmd,
                    b_q.view(),
                    b_k.view(),
                    b_v.view(),
                    b_st.view(),
                    b_sl.view(),
                    out_p.view(),
                    InferPagedAttnParams {
                        m: m as u32,
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        head_dim: head_dim as u32,
                        max_seq_stride: max_len as u32,
                        scale,
                    },
                )?;
                fx.infer(dtype).causal_gqa_attn(
                    &mut cmd,
                    b_q.view(),
                    b_k.view(),
                    b_v.view(),
                    out_c.view(),
                    InferCausalAttnParams {
                        m: m as u32,
                        start_pos: start_pos as u32,
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        head_dim: head_dim as u32,
                        scale,
                    },
                )?;
                cmd.commit_and_wait()?;
                let gp = decode_acts(out_p.as_bytes()?, m * n_heads * head_dim, dtype);
                let gc = decode_acts(out_c.as_bytes()?, m * n_heads * head_dim, dtype);
                let (atol, rtol) = tol_for(dtype);
                assert_close(
                    &format!("paged_vs_causal_hd{head_dim}_{dtype:?}"),
                    &gp,
                    &gc,
                    atol,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a30_infer_attn_extreme_logits_stability_and_invalid_geometry() -> Result<()> {
        let fx = gpu();
        let (m, start_pos, n_heads, n_kv, head_dim) =
            (2_usize, 5_usize, 2_usize, 2_usize, 32_usize);
        let total_kv = start_pos + m;
        for dtype in BOTH_DTYPES {
            // Large Q & K producing attention scores around +-40 (tests online softmax stability).
            let q = det_acts(m * n_heads * head_dim, 3001, 6.0, dtype);
            let k = det_acts(total_kv * n_kv * head_dim, 3002, 6.0, dtype);
            let v = det_acts(total_kv * n_kv * head_dim, 3003, 2.0, dtype);
            let v_min = v.iter().copied().fold(f32::INFINITY, f32::min);
            let v_max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let b_q = fx.dev.device_buffer_from_slice(&encode_acts(&q, dtype))?;
            let b_k = fx.dev.device_buffer_from_slice(&encode_acts(&k, dtype))?;
            let b_v = fx.dev.device_buffer_from_slice(&encode_acts(&v, dtype))?;
            let out = fx
                .dev
                .alloc_buffer(m * n_heads * head_dim * 2, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).causal_gqa_attn(
                &mut cmd,
                b_q.view(),
                b_k.view(),
                b_v.view(),
                out.view(),
                InferCausalAttnParams {
                    m: m as u32,
                    start_pos: start_pos as u32,
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: head_dim as u32,
                    scale: 1.0,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(out.as_bytes()?, m * n_heads * head_dim, dtype);
            for (i, &val) in got.iter().enumerate() {
                assert!(
                    val.is_finite() && val >= v_min - 5e-2 && val <= v_max + 5e-2,
                    "extreme attn[{i}]={val} outside convex hull [{v_min}, {v_max}] ({dtype:?})"
                );
            }
        }

        // Invalid geometry rejection & zero-dim no-ops.
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let ops = fx.infer(ActivationDType::Bf16);
        let mut cmd = fx.dev.begin_batch()?;
        for &(nh, nkv, hd) in &[
            (4_u32, 0_u32, 64_u32),
            (5, 2, 64),
            (4, 2, 0),
            (4, 2, 6),
            (4, 2, 132),
        ] {
            assert!(
                ops.paged_gqa_attn(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    InferPagedAttnParams {
                        m: 1,
                        n_heads: nh,
                        n_kv: nkv,
                        head_dim: hd,
                        max_seq_stride: 4,
                        scale: 0.125,
                    },
                )
                .is_err()
            );
            assert!(
                ops.causal_gqa_attn(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    InferCausalAttnParams {
                        m: 1,
                        start_pos: 0,
                        n_heads: nh,
                        n_kv: nkv,
                        head_dim: hd,
                        scale: 0.125,
                    },
                )
                .is_err()
            );
        }
        // Zero-dim no-ops
        ops.paged_gqa_attn(
            &mut cmd,
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            InferPagedAttnParams {
                m: 0,
                n_heads: 4,
                n_kv: 2,
                head_dim: 64,
                max_seq_stride: 4,
                scale: 0.125,
            },
        )?;
        ops.causal_gqa_attn(
            &mut cmd,
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            InferCausalAttnParams {
                m: 1,
                start_pos: 0,
                n_heads: 0,
                n_kv: 2,
                head_dim: 64,
                scale: 0.125,
            },
        )?;
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn p_a31_infer_swiglu_split_vs_interleaved_equivalence_and_extremes() -> Result<()> {
        let fx = gpu();
        for &inter in &[1_usize, 17, 257] {
            let m = 3_usize;
            for dtype in BOTH_DTYPES {
                let mut gate = det_acts(m * inter, 3101 + inter as u64, 4.0, dtype);
                let up = det_acts(m * inter, 3102 + inter as u64, 2.0, dtype);
                // Inject boundary extremes into row 0 (0.0, large negative, large positive).
                let ext = match dtype {
                    ActivationDType::F16 => 14.0_f32,
                    ActivationDType::Bf16 => 50.0_f32,
                };
                gate[0] = 0.0;
                if inter >= 3 {
                    gate[1] = -ext;
                    gate[2] = ext;
                }
                let mut split = vec![0.0_f32; m * inter * 2];
                let mut interlv = vec![0.0_f32; m * inter * 2];
                for mi in 0..m {
                    for i in 0..inter {
                        let g = gate[mi * inter + i];
                        let u = up[mi * inter + i];
                        split[mi * inter * 2 + i] = g;
                        split[mi * inter * 2 + inter + i] = u;
                        interlv[mi * inter * 2 + i * 2] = g;
                        interlv[mi * inter * 2 + i * 2 + 1] = u;
                    }
                }
                let b_s = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&split, dtype))?;
                let b_i = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&interlv, dtype))?;
                let o_s = fx.dev.alloc_buffer(m * inter * 2, Placement::Host)?;
                let o_i = fx.dev.alloc_buffer(m * inter * 2, Placement::Host)?;
                let p = InferSwiGluParams {
                    m: m as u32,
                    inter: inter as u32,
                };
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype)
                    .swiglu_split(&mut cmd, b_s.view(), o_s.view(), p)?;
                fx.infer(dtype)
                    .swiglu_interleaved(&mut cmd, b_i.view(), o_i.view(), p)?;
                cmd.commit_and_wait()?;

                let gs = decode_acts(o_s.as_bytes()?, m * inter, dtype);
                let gi = decode_acts(o_i.as_bytes()?, m * inter, dtype);
                assert_eq!(gs, gi, "split vs interleaved SwiGLU must be bit-identical");
                assert_eq!(gs[0], 0.0, "silu(0) * u must be 0.0");
                let want: Vec<f32> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&g, &u)| (silu_f64(f64::from(g)) * f64::from(u)) as f32)
                    .collect();
                let (atol, rtol) = tol_for(dtype);
                assert_close(
                    &format!("swiglu_i{inter}_{dtype:?}"),
                    &gs,
                    &want,
                    atol,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a32_infer_copy_and_residual_add_prime_counts_and_zero_noop() -> Result<()> {
        let fx = gpu();
        for &count in &[1_usize, 7, 255, 257, 1025] {
            for dtype in BOTH_DTYPES {
                let a = det_acts(count, 3201 + count as u64, 3.0, dtype);
                let b = det_acts(count, 3202 + count as u64, 3.0, dtype);
                let zeros = vec![0.0_f32; count];
                let ba = fx.dev.device_buffer_from_slice(&encode_acts(&a, dtype))?;
                let bb = fx.dev.device_buffer_from_slice(&encode_acts(&b, dtype))?;
                let bz = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&zeros, dtype))?;
                let dst_ab = fx.dev.alloc_buffer(count * 2, Placement::Host)?;
                let dst_ba = fx.dev.alloc_buffer(count * 2, Placement::Host)?;
                let dst_id = fx.dev.alloc_buffer(count * 2, Placement::Host)?;

                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype)
                    .copy(&mut cmd, ba.view(), dst_ab.view(), count as u32)?;
                fx.infer(dtype)
                    .residual_add(&mut cmd, dst_ab.view(), bb.view(), count as u32)?;
                fx.infer(dtype)
                    .copy(&mut cmd, bb.view(), dst_ba.view(), count as u32)?;
                fx.infer(dtype)
                    .residual_add(&mut cmd, dst_ba.view(), ba.view(), count as u32)?;
                fx.infer(dtype)
                    .copy(&mut cmd, ba.view(), dst_id.view(), count as u32)?;
                fx.infer(dtype)
                    .residual_add(&mut cmd, dst_id.view(), bz.view(), count as u32)?;
                // Zero-count no-ops
                fx.infer(dtype)
                    .copy(&mut cmd, bb.view(), dst_id.view(), 0)?;
                fx.infer(dtype)
                    .residual_add(&mut cmd, dst_id.view(), bb.view(), 0)?;
                cmd.commit_and_wait()?;

                let gab = decode_acts(dst_ab.as_bytes()?, count, dtype);
                let gba = decode_acts(dst_ba.as_bytes()?, count, dtype);
                let gid = decode_acts(dst_id.as_bytes()?, count, dtype);
                assert_eq!(gab, gba, "residual_add must be commutative");
                assert_eq!(gid, a, "copy + residual_add(0) must preserve a bit-exactly");
            }
        }
        Ok(())
    }

    #[test]
    fn p_a33_infer_lora_ranks_1_4_8_16_32_contiguous_and_scale_zero() -> Result<()> {
        let fx = gpu();
        let (m, k, n) = (7_usize, 67_usize, 43_usize);
        for &r in &[1_usize, 4, 8, 16, 32] {
            for dtype in BOTH_DTYPES {
                let x = det_acts(m * k, 3301 + r as u64, 0.5, dtype);
                let a = det_acts(r * k, 3302 + r as u64, 0.4, dtype);
                let b = det_acts(n * r, 3303 + r as u64, 0.4, dtype);
                let y0 = det_acts(m * n, 3304 + r as u64, 0.6, dtype);
                let scale = 2.0 / r as f32;

                let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                let ba = fx.dev.device_buffer_from_slice(&encode_acts(&a, dtype))?;
                let bb = fx.dev.device_buffer_from_slice(&encode_acts(&b, dtype))?;
                let low = fx.dev.alloc_buffer(m * r * 4, Placement::Device)?;
                let low_z = fx.dev.alloc_buffer(m * r * 4, Placement::Device)?;
                let by = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
                let by_z = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;

                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).lora_down(
                    &mut cmd,
                    bx.view(),
                    ba.view(),
                    low.view(),
                    InferLoraDownParams {
                        m: m as u32,
                        r: r as u32,
                        k: k as u32,
                        scale,
                    },
                )?;
                fx.infer(dtype).lora_up_add(
                    &mut cmd,
                    low.view(),
                    bb.view(),
                    by.view(),
                    InferLoraUpAddParams {
                        m: m as u32,
                        n: n as u32,
                        r: r as u32,
                        out_row_stride: n as u32,
                        col_offset: 0,
                        col_stride: 1,
                    },
                )?;
                // scale = 0.0 -> identity on y0
                fx.infer(dtype).lora_down(
                    &mut cmd,
                    bx.view(),
                    ba.view(),
                    low_z.view(),
                    InferLoraDownParams {
                        m: m as u32,
                        r: r as u32,
                        k: k as u32,
                        scale: 0.0,
                    },
                )?;
                fx.infer(dtype).lora_up_add(
                    &mut cmd,
                    low_z.view(),
                    bb.view(),
                    by_z.view(),
                    InferLoraUpAddParams {
                        m: m as u32,
                        n: n as u32,
                        r: r as u32,
                        out_row_stride: n as u32,
                        col_offset: 0,
                        col_stride: 1,
                    },
                )?;
                cmd.commit_and_wait()?;

                let got = decode_acts(by.as_bytes()?, m * n, dtype);
                let got_z = decode_acts(by_z.as_bytes()?, m * n, dtype);
                assert_eq!(got_z, y0, "LoRA scale=0 must preserve y0 bit-identically");

                let mut want = y0.clone();
                for mi in 0..m {
                    let mut low_ref = vec![0.0_f64; r];
                    for ri in 0..r {
                        low_ref[ri] = (0..k)
                            .map(|ki| f64::from(x[mi * k + ki]) * f64::from(a[ri * k + ki]))
                            .sum::<f64>()
                            * f64::from(scale);
                    }
                    for ni in 0..n {
                        let d: f64 = (0..r)
                            .map(|ri| low_ref[ri] * f64::from(b[ni * r + ri]))
                            .sum();
                        want[mi * n + ni] = (f64::from(want[mi * n + ni]) + d) as f32;
                    }
                }
                let (atol, rtol) = tol_for(dtype);
                assert_close(&format!("lora_r{r}_{dtype:?}"), &got, &want, atol, rtol);
            }
        }
        Ok(())
    }

    #[test]
    fn p_a34_infer_lora_qkv_slice_offset_and_interleaved_gate_up_isolation() -> Result<()> {
        let fx = gpu();
        let (m, k, r) = (5_usize, 37_usize, 8_usize);
        // Fused QKV row stride = 16 (Q) + 8 (K) + 8 (V) = 32; apply LoRA ONLY to K (offset=16, n=8,
        // stride=1).
        let (q_dim, k_dim, v_dim) = (16_usize, 8_usize, 8_usize);
        let qkv_stride = q_dim + k_dim + v_dim;
        for dtype in BOTH_DTYPES {
            let x = det_acts(m * k, 3401, 0.5, dtype);
            let a = det_acts(r * k, 3402, 0.5, dtype);
            let b = det_acts(k_dim * r, 3403, 0.5, dtype);
            let y0 = det_acts(m * qkv_stride, 3404, 0.8, dtype);

            let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
            let ba = fx.dev.device_buffer_from_slice(&encode_acts(&a, dtype))?;
            let bb = fx.dev.device_buffer_from_slice(&encode_acts(&b, dtype))?;
            let low = fx.dev.alloc_buffer(m * r * 4, Placement::Device)?;
            let by_qkv = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
            let by_even = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).lora_down(
                &mut cmd,
                bx.view(),
                ba.view(),
                low.view(),
                InferLoraDownParams {
                    m: m as u32,
                    r: r as u32,
                    k: k as u32,
                    scale: 0.75,
                },
            )?;
            fx.infer(dtype).lora_up_add(
                &mut cmd,
                low.view(),
                bb.view(),
                by_qkv.view(),
                InferLoraUpAddParams {
                    m: m as u32,
                    n: k_dim as u32,
                    r: r as u32,
                    out_row_stride: qkv_stride as u32,
                    col_offset: q_dim as u32,
                    col_stride: 1,
                },
            )?;
            // Even-lane interleaved write (col_offset=0, col_stride=2): odd lanes must stay
            // untouched.
            fx.infer(dtype).lora_up_add(
                &mut cmd,
                low.view(),
                bb.view(),
                by_even.view(),
                InferLoraUpAddParams {
                    m: m as u32,
                    n: k_dim as u32,
                    r: r as u32,
                    out_row_stride: qkv_stride as u32,
                    col_offset: 0,
                    col_stride: 2,
                },
            )?;
            cmd.commit_and_wait()?;

            let got_qkv = decode_acts(by_qkv.as_bytes()?, m * qkv_stride, dtype);
            let got_even = decode_acts(by_even.as_bytes()?, m * qkv_stride, dtype);
            for mi in 0..m {
                let row0 = &y0[mi * qkv_stride..(mi + 1) * qkv_stride];
                let rq = &got_qkv[mi * qkv_stride..(mi + 1) * qkv_stride];
                assert_eq!(
                    &rq[0..q_dim],
                    &row0[0..q_dim],
                    "Q slice must stay untouched"
                );
                assert_eq!(
                    &rq[q_dim + k_dim..qkv_stride],
                    &row0[q_dim + k_dim..qkv_stride],
                    "V slice must stay untouched"
                );
                let re = &got_even[mi * qkv_stride..(mi + 1) * qkv_stride];
                for c in (1..k_dim * 2).step_by(2) {
                    assert_eq!(
                        re[c], row0[c],
                        "odd interleaved lane {c} must stay untouched"
                    );
                }
                assert_eq!(
                    &re[k_dim * 2..qkv_stride],
                    &row0[k_dim * 2..qkv_stride],
                    "tail beyond interleaved slice must stay untouched"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a35_infer_lora_scaling_linearity_and_zero_dim_noops() -> Result<()> {
        let fx = gpu();
        let (m, k, r, n) = (4_usize, 33_usize, 6_usize, 19_usize);
        for dtype in BOTH_DTYPES {
            let x = det_acts(m * k, 3501, 0.5, dtype);
            let a = det_acts(r * k, 3502, 0.4, dtype);
            let b = det_acts(n * r, 3503, 0.4, dtype);
            let zeros = vec![0.0_f32; m * n];
            let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
            let ba = fx.dev.device_buffer_from_slice(&encode_acts(&a, dtype))?;
            let bb = fx.dev.device_buffer_from_slice(&encode_acts(&b, dtype))?;
            let low1 = fx.dev.alloc_buffer(m * r * 4, Placement::Device)?;
            let low2 = fx.dev.alloc_buffer(m * r * 4, Placement::Device)?;
            let y1 = fx.dev.buffer_from_slice(&encode_acts(&zeros, dtype))?;
            let y2 = fx.dev.buffer_from_slice(&encode_acts(&zeros, dtype))?;
            let sentinel = vec![q_rt(4.25, dtype); m * n];
            let y_noop = fx.dev.buffer_from_slice(&encode_acts(&sentinel, dtype))?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).lora_down(
                &mut cmd,
                bx.view(),
                ba.view(),
                low1.view(),
                InferLoraDownParams {
                    m: m as u32,
                    r: r as u32,
                    k: k as u32,
                    scale: 0.5,
                },
            )?;
            fx.infer(dtype).lora_up_add(
                &mut cmd,
                low1.view(),
                bb.view(),
                y1.view(),
                InferLoraUpAddParams {
                    m: m as u32,
                    n: n as u32,
                    r: r as u32,
                    out_row_stride: n as u32,
                    col_offset: 0,
                    col_stride: 1,
                },
            )?;
            fx.infer(dtype).lora_down(
                &mut cmd,
                bx.view(),
                ba.view(),
                low2.view(),
                InferLoraDownParams {
                    m: m as u32,
                    r: r as u32,
                    k: k as u32,
                    scale: 1.0,
                },
            )?;
            fx.infer(dtype).lora_up_add(
                &mut cmd,
                low2.view(),
                bb.view(),
                y2.view(),
                InferLoraUpAddParams {
                    m: m as u32,
                    n: n as u32,
                    r: r as u32,
                    out_row_stride: n as u32,
                    col_offset: 0,
                    col_stride: 1,
                },
            )?;
            // Zero-dim no-ops
            fx.infer(dtype).lora_down(
                &mut cmd,
                bx.view(),
                ba.view(),
                low1.view(),
                InferLoraDownParams {
                    m: 0,
                    r: r as u32,
                    k: k as u32,
                    scale: 1.0,
                },
            )?;
            fx.infer(dtype).lora_up_add(
                &mut cmd,
                low1.view(),
                bb.view(),
                y_noop.view(),
                InferLoraUpAddParams {
                    m: m as u32,
                    n: 0,
                    r: r as u32,
                    out_row_stride: n as u32,
                    col_offset: 0,
                    col_stride: 1,
                },
            )?;
            cmd.commit_and_wait()?;
            let g1 = decode_acts(y1.as_bytes()?, m * n, dtype);
            let g2 = decode_acts(y2.as_bytes()?, m * n, dtype);
            let two_g1: Vec<f32> = g1.iter().map(|&v| v * 2.0).collect();
            let (atol, rtol) = tol_for(dtype);
            assert_close(
                &format!("lora_scale_lin_{dtype:?}"),
                &g2,
                &two_g1,
                atol,
                rtol,
            );
            assert_eq!(decode_acts(y_noop.as_bytes()?, m * n, dtype), sentinel);
        }
        Ok(())
    }

    #[test]
    fn p_a36_infer_sparse_biases_edge_cases_and_multi_row_dedup() -> Result<()> {
        let fx = gpu();
        let (m, vocab) = (3_usize, 47_usize);
        for dtype in BOTH_DTYPES {
            let init = det_acts(m * vocab, 3601, 1.0, dtype);
            let entries = [
                InferSparseBiasEntry {
                    row: 0,
                    col: 5,
                    bias: 3.0,
                },
                InferSparseBiasEntry {
                    row: 2,
                    col: 46,
                    bias: -2.0,
                },
                InferSparseBiasEntry {
                    row: 0,
                    col: 5,
                    bias: -3.0, // cancels row=0, col=5 back to original!
                },
                InferSparseBiasEntry {
                    row: 1,
                    col: 47, // exact vocab_size -> out-of-bounds, ignored
                    bias: 100.0,
                },
                InferSparseBiasEntry {
                    row: 2,
                    col: 46,
                    bias: 5.5, // net +3.5 on (2, 46)
                },
            ];
            let b_log = fx.dev.buffer_from_slice(&encode_acts(&init, dtype))?;
            let b_ent = fx.dev.device_buffer_from_slice(&entries)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).apply_sparse_biases(
                &mut cmd,
                b_log.view(),
                b_ent.view(),
                InferSparseBiasParams {
                    count: entries.len() as u32,
                    vocab_size: vocab as u32,
                },
            )?;
            // Zero-count / zero-vocab no-ops
            fx.infer(dtype).apply_sparse_biases(
                &mut cmd,
                b_log.view(),
                b_ent.view(),
                InferSparseBiasParams {
                    count: 0,
                    vocab_size: vocab as u32,
                },
            )?;
            fx.infer(dtype).apply_sparse_biases(
                &mut cmd,
                b_log.view(),
                b_ent.view(),
                InferSparseBiasParams {
                    count: 1,
                    vocab_size: 0,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(b_log.as_bytes()?, m * vocab, dtype);
            let mut want = init;
            want[2 * vocab + 46] = q_rt(want[2 * vocab + 46] + 3.5, dtype);
            assert_close(&format!("sparse_dedup_{dtype:?}"), &got, &want, 1e-3, 1e-3);
        }
        Ok(())
    }

    #[test]
    fn p_a37_infer_argmax_multi_block_tie_break_and_prime_vocab() -> Result<()> {
        let fx = gpu();
        for &(vocab, num_blocks) in &[
            (1_usize, 1_usize),
            (17, 1),
            (255, 4),
            (256, 4),
            (257, 4),
            (1021, 16),
            (8191, 32),
        ] {
            let m = 2_usize;
            for dtype in BOTH_DTYPES {
                let mut logits = det_acts(m * vocab, 3701 + vocab as u64, 2.0, dtype);
                let tie_lo = if vocab > 10 { 3 } else { 0 };
                let tie_hi = vocab - 1;
                logits[tie_lo] = q_rt(8.0, dtype);
                logits[tie_hi] = q_rt(8.0, dtype);
                logits[vocab + tie_hi] = q_rt(9.5, dtype);

                let b_log = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&logits, dtype))?;
                let pv = fx.dev.alloc_buffer(m * num_blocks * 4, Placement::Device)?;
                let pi = fx.dev.alloc_buffer(m * num_blocks * 4, Placement::Device)?;
                let out = fx.dev.alloc_buffer(m * 4, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.infer(dtype).argmax_two_stage(
                    &mut cmd,
                    b_log.view(),
                    pv.view(),
                    pi.view(),
                    out.view(),
                    InferArgmaxParams {
                        m: m as u32,
                        n: vocab as u32,
                        num_blocks: num_blocks as u32,
                    },
                )?;
                cmd.commit_and_wait()?;
                let ids = download_u32(&out, m)?;
                assert_eq!(
                    ids[0], tie_lo as u32,
                    "row 0 tie must pick lowest index (vocab={vocab}, blocks={num_blocks}, \
                     {dtype:?})"
                );
                assert_eq!(
                    ids[1], tie_hi as u32,
                    "row 1 peak at last index (vocab={vocab}, {dtype:?})"
                );
            }
        }
        // Reject num_blocks=0
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let mut cmd = fx.dev.begin_batch()?;
        assert!(
            fx.infer(ActivationDType::F16)
                .argmax_two_stage(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    InferArgmaxParams {
                        m: 1,
                        n: 32,
                        num_blocks: 0,
                    },
                )
                .is_err()
        );
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn p_a38_infer_argmax_lse_shift_invariance_and_multi_block_parity() -> Result<()> {
        let fx = gpu();
        let (m, vocab) = (3_usize, 1531_usize);
        for dtype in BOTH_DTYPES {
            let base = det_acts(m * vocab, 3801, 2.5, dtype);
            let shifted: Vec<f32> = base.iter().map(|&v| q_rt(v + 24.0, dtype)).collect();
            let b_base = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&base, dtype))?;
            let b_sh = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&shifted, dtype))?;
            let max_blk = 16_usize;
            let pv = fx.dev.alloc_buffer(m * max_blk * 4, Placement::Device)?;
            let pi = fx.dev.alloc_buffer(m * max_blk * 4, Placement::Device)?;
            let ps = fx.dev.alloc_buffer(m * max_blk * 4, Placement::Device)?;
            let id1 = fx.dev.alloc_buffer(m * 4, Placement::Host)?;
            let lp1 = fx.dev.alloc_buffer(m * 4, Placement::Host)?;
            let id16 = fx.dev.alloc_buffer(m * 4, Placement::Host)?;
            let lp16 = fx.dev.alloc_buffer(m * 4, Placement::Host)?;
            let id_sh = fx.dev.alloc_buffer(m * 4, Placement::Host)?;
            let lp_sh = fx.dev.alloc_buffer(m * 4, Placement::Host)?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).argmax_lse_two_stage(
                &mut cmd,
                b_base.view(),
                pv.view(),
                pi.view(),
                ps.view(),
                id1.view(),
                lp1.view(),
                InferArgmaxParams {
                    m: m as u32,
                    n: vocab as u32,
                    num_blocks: 1,
                },
            )?;
            fx.infer(dtype).argmax_lse_two_stage(
                &mut cmd,
                b_base.view(),
                pv.view(),
                pi.view(),
                ps.view(),
                id16.view(),
                lp16.view(),
                InferArgmaxParams {
                    m: m as u32,
                    n: vocab as u32,
                    num_blocks: 16,
                },
            )?;
            fx.infer(dtype).argmax_lse_two_stage(
                &mut cmd,
                b_sh.view(),
                pv.view(),
                pi.view(),
                ps.view(),
                id_sh.view(),
                lp_sh.view(),
                InferArgmaxParams {
                    m: m as u32,
                    n: vocab as u32,
                    num_blocks: 16,
                },
            )?;
            cmd.commit_and_wait()?;

            let g_id1 = download_u32(&id1, m)?;
            let g_id16 = download_u32(&id16, m)?;
            let g_lp1 = download_f32(&lp1, m)?;
            let g_lp16 = download_f32(&lp16, m)?;
            let g_lp_sh = download_f32(&lp_sh, m)?;
            assert_eq!(g_id1, g_id16, "1-block vs 16-block argmax must agree");
            assert_close(
                &format!("lse_1_vs_16_{dtype:?}"),
                &g_lp1,
                &g_lp16,
                1e-4,
                1e-4,
            );
            // Constant shift +24.0 in F16/Bf16 quantizes slightly differently in Bf16 (~0.125 ULP
            // at 24).
            let sh_tol = match dtype {
                ActivationDType::F16 => 3e-2,
                ActivationDType::Bf16 => 1.5e-1,
            };
            assert_close(
                &format!("lse_shift_inv_{dtype:?}"),
                &g_lp16,
                &g_lp_sh,
                sh_tol,
                sh_tol,
            );
            // Verify against FP64 reference on exact base values.
            for mi in 0..m {
                let row = &base[mi * vocab..(mi + 1) * vocab];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_e: f64 = row
                    .iter()
                    .map(|&v| (f64::from(v) - f64::from(mx)).exp())
                    .sum();
                let want_lp = -(sum_e.ln()) as f32;
                assert!(
                    (g_lp16[mi] - want_lp).abs() < 2e-3,
                    "lse ref mismatch row {mi} ({dtype:?}): got={}, want={want_lp}",
                    g_lp16[mi]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_a39_infer_argmax_lse_uniform_and_one_hot_peak_invariants() -> Result<()> {
        let fx = gpu();
        let (m, vocab, num_blocks) = (2_usize, 509_usize, 4_usize);
        for dtype in BOTH_DTYPES {
            let mut logits = vec![q_rt(1.25, dtype); m * vocab];
            // Row 0: uniform [1.25; 509] -> id=0, lp = -ln(509).
            // Row 1: sharp peak +25.0 at index 313 -> id=313, lp ~= 0.0.
            logits[vocab + 313] = q_rt(25.0, dtype);
            let b_log = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&logits, dtype))?;
            let pv = fx.dev.alloc_buffer(m * num_blocks * 4, Placement::Device)?;
            let pi = fx.dev.alloc_buffer(m * num_blocks * 4, Placement::Device)?;
            let ps = fx.dev.alloc_buffer(m * num_blocks * 4, Placement::Device)?;
            let out_ids = fx.dev.alloc_buffer(m * 4, Placement::Host)?;
            let out_lps = fx.dev.alloc_buffer(m * 4, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.infer(dtype).argmax_lse_two_stage(
                &mut cmd,
                b_log.view(),
                pv.view(),
                pi.view(),
                ps.view(),
                out_ids.view(),
                out_lps.view(),
                InferArgmaxParams {
                    m: m as u32,
                    n: vocab as u32,
                    num_blocks: num_blocks as u32,
                },
            )?;
            // Zero-dim no-ops
            fx.infer(dtype).argmax_lse_two_stage(
                &mut cmd,
                b_log.view(),
                pv.view(),
                pi.view(),
                ps.view(),
                out_ids.view(),
                out_lps.view(),
                InferArgmaxParams {
                    m: 0,
                    n: vocab as u32,
                    num_blocks: num_blocks as u32,
                },
            )?;
            cmd.commit_and_wait()?;
            let ids = download_u32(&out_ids, m)?;
            let lps = download_f32(&out_lps, m)?;
            assert_eq!(ids[0], 0);
            assert!(
                (lps[0] - -(vocab as f32).ln()).abs() < 1e-3,
                "uniform lp mismatch ({dtype:?}): {}",
                lps[0]
            );
            assert_eq!(ids[1], 313);
            assert!(
                lps[1].abs() < 1e-3,
                "sharp peak lp should be ~0 ({dtype:?}): {}",
                lps[1]
            );
        }
        // Reject num_blocks == 0
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let mut cmd = fx.dev.begin_batch()?;
        assert!(
            fx.infer(ActivationDType::Bf16)
                .argmax_lse_two_stage(
                    &mut cmd,
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    dummy.view(),
                    InferArgmaxParams {
                        m: 1,
                        n: 16,
                        num_blocks: 0,
                    },
                )
                .is_err()
        );
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn p_a40_infer_e2e_transformer_block_pipeline_f16_and_bf16() -> Result<()> {
        let fx = gpu();
        // End-to-end single-batch chained decode step (M=2 tokens) exercising the complete
        // SharedInferOps pipeline: embed -> rms_norm -> QKV Q4 + LoRA -> qk_rope_scatter ->
        // causal_gqa -> residual -> gate_up_swiglu Q4 -> lm_head Q8 -> sparse_bias -> argmax_lse.
        let (m, vocab, hidden, g) = (2_usize, 64_usize, 128_usize, 32_usize);
        let (n_heads, n_kv, head_dim) = (2_usize, 1_usize, 64_usize);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let (lora_r, inter) = (4_usize, 64_usize);
        let tok_ids = [7_u32, 19];
        let rope_offsets = [0_u32, 1];
        let write_slots = [0_u32, 1];
        let bias_entries = [InferSparseBiasEntry {
            row: 1,
            col: 42,
            bias: 20.0,
        }];

        let b_tok = fx.dev.device_buffer_from_slice(&tok_ids)?;
        let b_rope = fx.dev.device_buffer_from_slice(&rope_offsets)?;
        let b_slots = fx.dev.device_buffer_from_slice(&write_slots)?;
        let b_sb = fx.dev.device_buffer_from_slice(&bias_entries)?;

        for dtype in BOTH_DTYPES {
            let (ewq, esc, ebi, _) =
                pack_quant_fixture(&fx.dev, 4, g, vocab, hidden, dtype, 4001, false)?;
            let (qwq, qsc, qbi, _) =
                pack_quant_fixture(&fx.dev, 4, g, qkv_dim, hidden, dtype, 4002, false)?;
            let (fwq, fsc, fbi, _) =
                pack_quant_fixture(&fx.dev, 4, g, inter * 2, hidden, dtype, 4003, false)?;
            let (lwq, lsc, lbi, _) =
                pack_quant_fixture(&fx.dev, 8, g, vocab, inter, dtype, 4004, false)?;

            let norm_w = det_acts(hidden, 4005, 1.0, dtype);
            let final_norm_w = det_acts(inter, 4009, 0.04, dtype);
            let qk_w = det_acts(head_dim, 4006, 1.0, dtype);
            let lora_a = det_acts(lora_r * hidden, 4007, 0.25, dtype);
            let lora_b = det_acts(q_dim * lora_r, 4008, 0.25, dtype);

            let b_nw = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&norm_w, dtype))?;
            let b_fnw = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&final_norm_w, dtype))?;
            let b_qkw = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&qk_w, dtype))?;
            let b_la = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&lora_a, dtype))?;
            let b_lb = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&lora_b, dtype))?;

            let x_buf = fx.dev.alloc_buffer(m * hidden * 2, Placement::Device)?;
            let xn_buf = fx.dev.alloc_buffer(m * hidden * 2, Placement::Device)?;
            let qkv_buf = fx.dev.alloc_buffer(m * qkv_dim * 2, Placement::Device)?;
            let low_buf = fx.dev.alloc_buffer(m * lora_r * 4, Placement::Device)?;
            let q_out = fx.dev.alloc_buffer(m * q_dim * 2, Placement::Device)?;
            let k_pool = fx.dev.alloc_buffer(m * kv_dim * 2, Placement::Device)?;
            let v_pool = fx.dev.alloc_buffer(m * kv_dim * 2, Placement::Device)?;
            let attn_out = fx.dev.alloc_buffer(m * hidden * 2, Placement::Device)?;
            let mlp_out = fx.dev.alloc_buffer(m * inter * 2, Placement::Device)?;
            let mlp_norm = fx.dev.alloc_buffer(m * inter * 2, Placement::Device)?;
            let logits = fx.dev.alloc_buffer(m * vocab * 2, Placement::Host)?;
            let pv = fx.dev.alloc_buffer(m * 4, Placement::Device)?;
            let pi = fx.dev.alloc_buffer(m * 4, Placement::Device)?;
            let ps = fx.dev.alloc_buffer(m * 4, Placement::Device)?;
            let out_ids = fx.dev.alloc_buffer(m * 4, Placement::Host)?;
            let out_lps = fx.dev.alloc_buffer(m * 4, Placement::Host)?;

            let ops = fx.infer(dtype);
            let mut cmd = fx.dev.begin_batch()?;
            ops.embed_lookup_quant(
                &mut cmd,
                b_tok.view(),
                ewq.view(),
                esc.view(),
                ebi.view(),
                x_buf.view(),
                4,
                InferEmbedParams {
                    m: m as u32,
                    hidden: hidden as u32,
                    g: g as u32,
                    vocab_size: vocab as u32,
                },
            )?;
            ops.rms_norm(
                &mut cmd,
                x_buf.view(),
                b_nw.view(),
                xn_buf.view(),
                InferNormParams {
                    m: m as u32,
                    d: hidden as u32,
                    eps: 1e-6,
                },
            )?;
            ops.linear_affine(
                &mut cmd,
                xn_buf.view(),
                qwq.view(),
                qsc.view(),
                qbi.view(),
                qkv_buf.view(),
                4,
                InferQuantParams {
                    m: m as u32,
                    n: qkv_dim as u32,
                    k: hidden as u32,
                    g: g as u32,
                    add_residual: 0,
                },
            )?;
            ops.lora_down(
                &mut cmd,
                xn_buf.view(),
                b_la.view(),
                low_buf.view(),
                InferLoraDownParams {
                    m: m as u32,
                    r: lora_r as u32,
                    k: hidden as u32,
                    scale: 0.5,
                },
            )?;
            ops.lora_up_add(
                &mut cmd,
                low_buf.view(),
                b_lb.view(),
                qkv_buf.view(),
                InferLoraUpAddParams {
                    m: m as u32,
                    n: q_dim as u32,
                    r: lora_r as u32,
                    out_row_stride: qkv_dim as u32,
                    col_offset: 0,
                    col_stride: 1,
                },
            )?;
            ops.qk_norm_rope_scatter_kv(
                &mut cmd,
                qkv_buf.view(),
                b_qkw.view(),
                b_qkw.view(),
                b_rope.view(),
                b_slots.view(),
                q_out.view(),
                k_pool.view(),
                v_pool.view(),
                InferQkRopeParams {
                    m: m as u32,
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: head_dim as u32,
                    eps: 1e-6,
                    rope_theta: 10_000.0,
                    has_qk_norm: 1,
                },
            )?;
            ops.causal_gqa_attn(
                &mut cmd,
                q_out.view(),
                k_pool.view(),
                v_pool.view(),
                attn_out.view(),
                InferCausalAttnParams {
                    m: m as u32,
                    start_pos: 0,
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: head_dim as u32,
                    scale: (head_dim as f32).sqrt().recip(),
                },
            )?;
            ops.residual_add(&mut cmd, x_buf.view(), attn_out.view(), (m * hidden) as u32)?;
            ops.rms_norm(
                &mut cmd,
                x_buf.view(),
                b_nw.view(),
                xn_buf.view(),
                InferNormParams {
                    m: m as u32,
                    d: hidden as u32,
                    eps: 1e-6,
                },
            )?;
            ops.gate_up_swiglu_affine(
                &mut cmd,
                xn_buf.view(),
                fwq.view(),
                fsc.view(),
                fbi.view(),
                mlp_out.view(),
                4,
                InferQuantParams {
                    m: m as u32,
                    n: (inter * 2) as u32,
                    k: hidden as u32,
                    g: g as u32,
                    add_residual: 0,
                },
            )?;
            ops.rms_norm(
                &mut cmd,
                mlp_out.view(),
                b_fnw.view(),
                mlp_norm.view(),
                InferNormParams {
                    m: m as u32,
                    d: inter as u32,
                    eps: 1e-6,
                },
            )?;
            ops.linear_affine(
                &mut cmd,
                mlp_norm.view(),
                lwq.view(),
                lsc.view(),
                lbi.view(),
                logits.view(),
                8,
                InferQuantParams {
                    m: m as u32,
                    n: vocab as u32,
                    k: inter as u32,
                    g: g as u32,
                    add_residual: 0,
                },
            )?;
            ops.apply_sparse_biases(
                &mut cmd,
                logits.view(),
                b_sb.view(),
                InferSparseBiasParams {
                    count: bias_entries.len() as u32,
                    vocab_size: vocab as u32,
                },
            )?;
            ops.argmax_lse_two_stage(
                &mut cmd,
                logits.view(),
                pv.view(),
                pi.view(),
                ps.view(),
                out_ids.view(),
                out_lps.view(),
                InferArgmaxParams {
                    m: m as u32,
                    n: vocab as u32,
                    num_blocks: 1,
                },
            )?;
            cmd.commit_and_wait()?;

            let got_logits = decode_acts(logits.as_bytes()?, m * vocab, dtype);
            let ids = download_u32(&out_ids, m)?;
            let lps = download_f32(&out_lps, m)?;
            assert!(got_logits.iter().all(|v| v.is_finite()));
            assert_eq!(ids[1], 42, "sparse bias +20 must win row 1 argmax");
            assert!(lps[0].is_finite() && lps[0] <= 0.0);
            assert!(lps[1].is_finite() && lps[1] <= 0.0 && lps[1] > -1.0);
        }
        Ok(())
    }

    // ============================================================================================
    // PILLAR B: v0.11.0 Audio Inference Ops (`SharedAudioInferOps`, 25 tests)
    // ============================================================================================

    #[test]
    fn p_b01_audio_infer_im2col_odd_and_1x1_spatial_dims_f16_bf16() -> Result<()> {
        let fx = gpu();
        for &(b, h_in, w_in, c_in) in &[
            (1_usize, 1_usize, 1_usize, 1_usize),
            (2, 2, 3, 5),
            (2, 7, 11, 3),
            (1, 13, 17, 5),
        ] {
            let (h_out, w_out) = (h_in.div_ceil(2), w_in.div_ceil(2));
            let k_dim = 9 * c_in;
            let m = b * h_out * w_out;
            for dtype in BOTH_DTYPES {
                assert_eq!(fx.audio(dtype).dtype(), dtype);
                let inp = det_acts(b * h_in * w_in * c_in, 4100 + h_in as u64, 1.5, dtype);
                let b_in = fx.dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
                let b_out = fx.dev.alloc_buffer(m * k_dim * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.audio(dtype).im2col_3x3_s2_p1(
                    &mut cmd,
                    b_in.view(),
                    b_out.view(),
                    AudioInferIm2ColParams {
                        b: b as u32,
                        h_in: h_in as u32,
                        w_in: w_in as u32,
                        c_in: c_in as u32,
                        h_out: h_out as u32,
                        w_out: w_out as u32,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(b_out.as_bytes()?, m * k_dim, dtype);
                let mut want = vec![0.0_f32; m * k_dim];
                for bi in 0..b {
                    for ho in 0..h_out {
                        for wo in 0..w_out {
                            let row = (bi * h_out + ho) * w_out + wo;
                            for kh in 0..3 {
                                for kw in 0..3 {
                                    let hi = (ho * 2 + kh) as isize - 1;
                                    let wi = (wo * 2 + kw) as isize - 1;
                                    if hi >= 0
                                        && hi < h_in as isize
                                        && wi >= 0
                                        && wi < w_in as isize
                                    {
                                        for c in 0..c_in {
                                            let src = (((bi * h_in + hi as usize) * w_in
                                                + wi as usize)
                                                * c_in)
                                                + c;
                                            let col = (kh * 3 + kw) * c_in + c;
                                            want[row * k_dim + col] = inp[src];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                assert_eq!(
                    got, want,
                    "audio im2col must be bit-exact ({h_in}x{w_in}x{c_in}, {dtype:?})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_b02_audio_infer_im2col_batch_isolation_and_zero_dim_noop() -> Result<()> {
        let fx = gpu();
        let (b, h_in, w_in, c_in) = (4_usize, 5_usize, 5_usize, 2_usize);
        let (h_out, w_out) = (h_in.div_ceil(2), w_in.div_ceil(2));
        let k_dim = 9 * c_in;
        for dtype in BOTH_DTYPES {
            // Only batch 2 is non-zero; batches 0, 1, 3 must remain exact zero!
            let plane = h_in * w_in * c_in;
            let mut inp = vec![0.0_f32; b * plane];
            let active = det_acts(plane, 4201, 2.0, dtype);
            inp[2 * plane..3 * plane].copy_from_slice(&active);

            let b_in = fx.dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
            let b_out = fx
                .dev
                .alloc_buffer(b * h_out * w_out * k_dim * 2, Placement::Host)?;
            let sentinel = vec![q_rt(6.5, dtype); 16];
            let b_noop = fx.dev.buffer_from_slice(&encode_acts(&sentinel, dtype))?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).im2col_3x3_s2_p1(
                &mut cmd,
                b_in.view(),
                b_out.view(),
                AudioInferIm2ColParams {
                    b: b as u32,
                    h_in: h_in as u32,
                    w_in: w_in as u32,
                    c_in: c_in as u32,
                    h_out: h_out as u32,
                    w_out: w_out as u32,
                },
            )?;
            for zero_p in [
                AudioInferIm2ColParams {
                    b: 0,
                    h_in: 5,
                    w_in: 5,
                    c_in: 2,
                    h_out: 3,
                    w_out: 3,
                },
                AudioInferIm2ColParams {
                    b: 2,
                    h_in: 5,
                    w_in: 5,
                    c_in: 0,
                    h_out: 3,
                    w_out: 3,
                },
                AudioInferIm2ColParams {
                    b: 2,
                    h_in: 5,
                    w_in: 5,
                    c_in: 2,
                    h_out: 0,
                    w_out: 3,
                },
            ] {
                fx.audio(dtype)
                    .im2col_3x3_s2_p1(&mut cmd, b_in.view(), b_noop.view(), zero_p)?;
            }
            cmd.commit_and_wait()?;

            let got = decode_acts(b_out.as_bytes()?, b * h_out * w_out * k_dim, dtype);
            let out_plane = h_out * w_out * k_dim;
            for bi in [0_usize, 1, 3] {
                assert!(
                    got[bi * out_plane..(bi + 1) * out_plane]
                        .iter()
                        .all(|&v| v == 0.0),
                    "batch {bi} leaked across im2col batches"
                );
            }
            assert!(
                got[2 * out_plane..3 * out_plane].iter().any(|&v| v != 0.0),
                "active batch 2 must be non-zero"
            );
            assert_eq!(
                decode_acts(b_noop.as_bytes()?, sentinel.len(), dtype),
                sentinel
            );
        }
        Ok(())
    }

    #[test]
    fn p_b03_audio_infer_im2col_plus_gemm_equals_strided_conv2d_ref() -> Result<()> {
        let fx = gpu();
        let (b, h_in, w_in, c_in, c_out) = (2_usize, 7_usize, 9_usize, 4_usize, 11_usize);
        let (h_out, w_out) = (h_in.div_ceil(2), w_in.div_ceil(2));
        let (m, k) = (b * h_out * w_out, 9 * c_in);
        for dtype in BOTH_DTYPES {
            let inp = det_acts(b * h_in * w_in * c_in, 4301, 0.7, dtype);
            let w = det_acts(c_out * k, 4302, 0.4, dtype);
            let bias = det_acts(c_out, 4303, 0.25, dtype);
            let b_in = fx.dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
            let b_w = fx.dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
            let b_b = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&bias, dtype))?;
            let col = fx.dev.alloc_buffer(m * k * 2, Placement::Device)?;
            let out = fx.dev.alloc_buffer(m * c_out * 2, Placement::Host)?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).im2col_3x3_s2_p1(
                &mut cmd,
                b_in.view(),
                col.view(),
                AudioInferIm2ColParams {
                    b: b as u32,
                    h_in: h_in as u32,
                    w_in: w_in as u32,
                    c_in: c_in as u32,
                    h_out: h_out as u32,
                    w_out: w_out as u32,
                },
            )?;
            fx.audio(dtype).gemm_tiled(
                &mut cmd,
                col.view(),
                b_w.view(),
                b_b.view(),
                out.view(),
                AudioInferGemmParams {
                    m: m as u32,
                    n: c_out as u32,
                    k: k as u32,
                    has_bias: 1,
                    apply_gelu: 1,
                    add_residual: 0,
                },
            )?;
            cmd.commit_and_wait()?;

            let got = decode_acts(out.as_bytes()?, m * c_out, dtype);
            let mut want = vec![0.0_f32; m * c_out];
            for bi in 0..b {
                for ho in 0..h_out {
                    for wo in 0..w_out {
                        let row = (bi * h_out + ho) * w_out + wo;
                        for co in 0..c_out {
                            let mut acc = f64::from(bias[co]);
                            for kh in 0..3 {
                                for kw in 0..3 {
                                    let hi = (ho * 2 + kh) as isize - 1;
                                    let wi = (wo * 2 + kw) as isize - 1;
                                    if hi >= 0
                                        && hi < h_in as isize
                                        && wi >= 0
                                        && wi < w_in as isize
                                    {
                                        for c in 0..c_in {
                                            let src = (((bi * h_in + hi as usize) * w_in
                                                + wi as usize)
                                                * c_in)
                                                + c;
                                            let wc = (kh * 3 + kw) * c_in + c;
                                            acc += f64::from(inp[src]) * f64::from(w[co * k + wc]);
                                        }
                                    }
                                }
                            }
                            want[row * c_out + co] = gelu_exact_f64(acc) as f32;
                        }
                    }
                }
            }
            let (atol, rtol) = tol_for(dtype);
            assert_close(
                &format!("audio_stem_conv_{dtype:?}"),
                &got,
                &want,
                atol,
                rtol,
            );
        }
        Ok(())
    }

    #[test]
    fn p_b04_audio_infer_gemm_tiled_small_and_prime_dims_all_8_flag_combos() -> Result<()> {
        let fx = gpu();
        for &(m, n, k) in &[(1_usize, 1_usize, 1_usize), (7, 11, 13)] {
            for dtype in BOTH_DTYPES {
                let x = det_acts(m * k, 4401 + m as u64, 0.8, dtype);
                let w = det_acts(n * k, 4402 + n as u64, 0.8, dtype);
                let bias = det_acts(n, 4403, 0.5, dtype);
                let y0 = det_acts(m * n, 4404, 0.6, dtype);
                let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                let bw = fx.dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
                let bb = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&bias, dtype))?;
                let (atol, rtol) = tol_for(dtype);

                for mask in 0_u32..8 {
                    let has_bias = mask & 1;
                    let apply_gelu = (mask >> 1) & 1;
                    let add_residual = (mask >> 2) & 1;
                    let by = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
                    let mut cmd = fx.dev.begin_batch()?;
                    fx.audio(dtype).gemm_tiled(
                        &mut cmd,
                        bx.view(),
                        bw.view(),
                        bb.view(),
                        by.view(),
                        AudioInferGemmParams {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            has_bias,
                            apply_gelu,
                            add_residual,
                        },
                    )?;
                    cmd.commit_and_wait()?;
                    let got = decode_acts(by.as_bytes()?, m * n, dtype);
                    let mut want = vec![0.0_f32; m * n];
                    for mi in 0..m {
                        for ni in 0..n {
                            let mut acc: f64 = (0..k)
                                .map(|ki| f64::from(x[mi * k + ki]) * f64::from(w[ni * k + ki]))
                                .sum();
                            if has_bias != 0 {
                                acc += f64::from(bias[ni]);
                            }
                            if apply_gelu != 0 {
                                acc = gelu_exact_f64(acc);
                            }
                            if add_residual != 0 {
                                acc += f64::from(y0[mi * n + ni]);
                            }
                            want[mi * n + ni] = acc as f32;
                        }
                    }
                    assert_close(
                        &format!("audio_gemm_{m}x{n}x{k}_mask{mask}_{dtype:?}"),
                        &got,
                        &want,
                        atol,
                        rtol,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_b05_audio_infer_gemm_tiled_multi_tile_boundaries_m65_n67_k97() -> Result<()> {
        let fx = gpu();
        let (m, n, k) = (65_usize, 67_usize, 97_usize);
        for dtype in BOTH_DTYPES {
            let x = det_acts(m * k, 4501, 0.35, dtype);
            let w = det_acts(n * k, 4502, 0.35, dtype);
            let bias = det_acts(n, 4503, 0.2, dtype);
            let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
            let bw = fx.dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
            let bb = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&bias, dtype))?;
            let by = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).gemm_tiled(
                &mut cmd,
                bx.view(),
                bw.view(),
                bb.view(),
                by.view(),
                AudioInferGemmParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    has_bias: 1,
                    apply_gelu: 0,
                    add_residual: 0,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(by.as_bytes()?, m * n, dtype);
            let mut want = vec![0.0_f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = f64::from(bias[ni]);
                    for ki in 0..k {
                        acc += f64::from(x[mi * k + ki]) * f64::from(w[ni * k + ki]);
                    }
                    want[mi * n + ni] = acc as f32;
                }
            }
            let (atol, rtol) = tol_for(dtype);
            assert_close(
                &format!("audio_gemm_65x67x97_{dtype:?}"),
                &got,
                &want,
                atol,
                rtol,
            );
        }
        Ok(())
    }

    #[test]
    fn p_b06_audio_infer_gemm_tiled_residual_gelu_order_and_zero_noop() -> Result<()> {
        let fx = gpu();
        // Distinct negative residual y0 = -4.0 and positive dot = +2.0:
        // y_old + gelu(+2.0) ~= -4.0 + 1.9545 = -2.0455 (NOT gelu(-4.0 + 2.0) = gelu(-2.0) ~=
        // -0.0455!).
        let (m, n, k) = (2_usize, 3_usize, 4_usize);
        for dtype in BOTH_DTYPES {
            let x = vec![1.0_f32; m * k];
            let w = vec![0.5_f32; n * k]; // dot = 2.0
            let bias = vec![0.0_f32; n];
            let y0 = vec![-4.0_f32; m * n];
            let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
            let bw = fx.dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
            let bb = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&bias, dtype))?;
            let by = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
            let by_noop = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).gemm_tiled(
                &mut cmd,
                bx.view(),
                bw.view(),
                bb.view(),
                by.view(),
                AudioInferGemmParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    has_bias: 0,
                    apply_gelu: 1,
                    add_residual: 1,
                },
            )?;
            for (zm, zn, zk) in [(0_u32, 3, 4), (2, 0, 4), (2, 3, 0)] {
                fx.audio(dtype).gemm_tiled(
                    &mut cmd,
                    bx.view(),
                    bw.view(),
                    bb.view(),
                    by_noop.view(),
                    AudioInferGemmParams {
                        m: zm,
                        n: zn,
                        k: zk,
                        has_bias: 0,
                        apply_gelu: 0,
                        add_residual: 0,
                    },
                )?;
            }
            cmd.commit_and_wait()?;
            let got = decode_acts(by.as_bytes()?, m * n, dtype);
            let expected = (-4.0 + gelu_exact_f64(2.0)) as f32;
            assert_close(
                &format!("audio_gemm_res_gelu_order_{dtype:?}"),
                &got,
                &vec![expected; m * n],
                3e-2,
                3e-2,
            );
            assert_eq!(decode_acts(by_noop.as_bytes()?, m * n, dtype), y0);
        }
        Ok(())
    }

    #[test]
    fn p_b07_audio_infer_gemm_tiled_bf16_extended_dynamic_range() -> Result<()> {
        let fx = gpu();
        // Values near 1e5 overflow FP16 (max 65504) but stay exact/finite in BF16 (max ~3.4e38).
        let (m, n, k) = (8_usize, 8_usize, 16_usize);
        let x = vec![q_rt(256.0, ActivationDType::Bf16); m * k];
        let w = vec![q_rt(64.0, ActivationDType::Bf16); n * k];
        let bias = vec![0.0_f32; n];
        // dot = 16 * 256 * 64 = 262_144.0 (exceeds F16 max 65504 by 4x!)
        let bx = fx.dev.device_buffer_from_slice(&encode_bf16(&x))?;
        let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
        let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&bias))?;
        let by = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
        let mut cmd = fx.dev.begin_batch()?;
        fx.audio(ActivationDType::Bf16).gemm_tiled(
            &mut cmd,
            bx.view(),
            bw.view(),
            bb.view(),
            by.view(),
            AudioInferGemmParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                has_bias: 0,
                apply_gelu: 0,
                add_residual: 0,
            },
        )?;
        cmd.commit_and_wait()?;
        let got = decode_bf16(by.as_bytes()?, m * n);
        assert_eq!(
            got,
            vec![262_144.0_f32; m * n],
            "BF16 tiled GEMM must preserve >65504 dynamic range without FP16 overflow"
        );
        Ok(())
    }

    #[test]
    fn p_b08_audio_infer_conv_reorder_prime_shapes_and_energy_conservation() -> Result<()> {
        let fx = gpu();
        for &(b, f, t, c) in &[
            (3_usize, 7_usize, 11_usize, 5_usize),
            (1, 1, 9, 13),
            (2, 13, 1, 1),
        ] {
            let total = b * f * t * c;
            for dtype in BOTH_DTYPES {
                let inp = det_acts(total, 4800 + f as u64 + c as u64, 2.0, dtype);
                let b_in = fx.dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
                let b_out = fx.dev.alloc_buffer(total * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.audio(dtype).conv_reorder(
                    &mut cmd,
                    b_in.view(),
                    b_out.view(),
                    AudioInferConvReorderParams {
                        b: b as u32,
                        f: f as u32,
                        t: t as u32,
                        c: c as u32,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(b_out.as_bytes()?, total, dtype);
                // Bijection invariants: exact L2 energy and exact sum conservation!
                let e_in: f64 = inp.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let e_out: f64 = got.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                assert!(
                    (e_in - e_out).abs() < 1e-6,
                    "conv_reorder must conserve L2 energy exactly"
                );
                let mut want = vec![0.0_f32; total];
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
                assert_eq!(got, want);
            }
        }
        Ok(())
    }

    #[test]
    fn p_b09_audio_infer_conv_reorder_unique_coord_mapping_and_zero_noop() -> Result<()> {
        let fx = gpu();
        let (b, f, t, c) = (2_usize, 3_usize, 4_usize, 5_usize);
        let total = b * f * t * c;
        // Encode unique integer coordinate markers representable exactly in both F16 & Bf16.
        let mut inp = vec![0.0_f32; total];
        for bi in 0..b {
            for fi in 0..f {
                for ti in 0..t {
                    for ci in 0..c {
                        let marker = (bi * 60 + fi * 20 + ti * 5 + ci) as f32;
                        inp[(((bi * f + fi) * t + ti) * c) + ci] = marker;
                    }
                }
            }
        }
        for dtype in BOTH_DTYPES {
            let b_in = fx.dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
            let b_out = fx.dev.alloc_buffer(total * 2, Placement::Host)?;
            let sentinel = vec![q_rt(-9.0, dtype); 16];
            let b_noop = fx.dev.buffer_from_slice(&encode_acts(&sentinel, dtype))?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).conv_reorder(
                &mut cmd,
                b_in.view(),
                b_out.view(),
                AudioInferConvReorderParams {
                    b: b as u32,
                    f: f as u32,
                    t: t as u32,
                    c: c as u32,
                },
            )?;
            fx.audio(dtype).conv_reorder(
                &mut cmd,
                b_in.view(),
                b_noop.view(),
                AudioInferConvReorderParams {
                    b: 0,
                    f: f as u32,
                    t: t as u32,
                    c: c as u32,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(b_out.as_bytes()?, total, dtype);
            for bi in 0..b {
                for ti in 0..t {
                    for ci in 0..c {
                        for fi in 0..f {
                            let expected = (bi * 60 + fi * 20 + ti * 5 + ci) as f32;
                            assert_eq!(got[(bi * t + ti) * (c * f) + (ci * f + fi)], expected);
                        }
                    }
                }
            }
            assert_eq!(
                decode_acts(b_noop.as_bytes()?, sentinel.len(), dtype),
                sentinel
            );
        }
        Ok(())
    }

    #[test]
    fn p_b10_audio_infer_pos_emb_single_chunk_partial_valid_t() -> Result<()> {
        let fx = gpu();
        let (b, t, d, last_valid_t) = (1_usize, 16_usize, 37_usize, 5_usize);
        for dtype in BOTH_DTYPES {
            let inp = det_acts(b * t * d, 5001, 1.0, dtype);
            let pe = det_acts(t * d, 5002, 0.5, dtype);
            let b_in = fx.dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
            let b_pe = fx.dev.device_buffer_from_slice(&encode_acts(&pe, dtype))?;
            let out = fx.dev.alloc_buffer(last_valid_t * d * 2, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).add_pos_emb_chunks(
                &mut cmd,
                b_in.view(),
                b_pe.view(),
                out.view(),
                AudioInferPosEmbChunkParams {
                    b: b as u32,
                    t: t as u32,
                    d: d as u32,
                    last_valid_t: last_valid_t as u32,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(out.as_bytes()?, last_valid_t * d, dtype);
            let want: Vec<f32> = (0..last_valid_t * d)
                .map(|i| (f64::from(inp[i]) + f64::from(pe[i])) as f32)
                .collect();
            let (atol, rtol) = tol_for(dtype);
            assert_close(&format!("pos_emb_b1_{dtype:?}"), &got, &want, atol, rtol);
        }
        Ok(())
    }

    #[test]
    fn p_b11_audio_infer_pos_emb_multi_chunk_full_and_partial_compaction() -> Result<()> {
        let fx = gpu();
        let (b, t, d) = (4_usize, 7_usize, 29_usize);
        for &last_valid_t in &[1_usize, 7] {
            let total_rows = (b - 1) * t + last_valid_t;
            for dtype in BOTH_DTYPES {
                let inp = det_acts(b * t * d, 5101 + last_valid_t as u64, 1.2, dtype);
                let pe = det_acts(t * d, 5102, 0.6, dtype);
                let b_in = fx.dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
                let b_pe = fx.dev.device_buffer_from_slice(&encode_acts(&pe, dtype))?;
                let out = fx.dev.alloc_buffer(total_rows * d * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.audio(dtype).add_pos_emb_chunks(
                    &mut cmd,
                    b_in.view(),
                    b_pe.view(),
                    out.view(),
                    AudioInferPosEmbChunkParams {
                        b: b as u32,
                        t: t as u32,
                        d: d as u32,
                        last_valid_t: last_valid_t as u32,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(out.as_bytes()?, total_rows * d, dtype);
                let mut want = vec![0.0_f32; total_rows * d];
                for r in 0..total_rows {
                    let ti = r % t;
                    for di in 0..d {
                        want[r * d + di] =
                            (f64::from(inp[r * d + di]) + f64::from(pe[ti * d + di])) as f32;
                    }
                }
                let (atol, rtol) = tol_for(dtype);
                assert_close(
                    &format!("pos_emb_lvt{last_valid_t}_{dtype:?}"),
                    &got,
                    &want,
                    atol,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_b12_audio_infer_pos_emb_zero_rows_noop_and_invalid_t0_rejection() -> Result<()> {
        let fx = gpu();
        let ops = fx.audio(ActivationDType::Bf16);
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let sentinel = vec![q_rt(3.5, ActivationDType::Bf16); 16];
        let out = fx.dev.buffer_from_slice(&encode_bf16(&sentinel))?;
        let mut cmd = fx.dev.begin_batch()?;
        // B=1, last_valid_t=0 -> 0 total rows (no-op)
        ops.add_pos_emb_chunks(
            &mut cmd,
            dummy.view(),
            dummy.view(),
            out.view(),
            AudioInferPosEmbChunkParams {
                b: 1,
                t: 8,
                d: 16,
                last_valid_t: 0,
            },
        )?;
        // D=0 -> no-op
        ops.add_pos_emb_chunks(
            &mut cmd,
            dummy.view(),
            dummy.view(),
            out.view(),
            AudioInferPosEmbChunkParams {
                b: 2,
                t: 8,
                d: 0,
                last_valid_t: 4,
            },
        )?;
        // T=0 with non-zero rows -> InvalidArgs
        assert!(
            ops.add_pos_emb_chunks(
                &mut cmd,
                dummy.view(),
                dummy.view(),
                out.view(),
                AudioInferPosEmbChunkParams {
                    b: 2,
                    t: 0,
                    d: 16,
                    last_valid_t: 3,
                },
            )
            .is_err(),
            "t=0 with total_rows>0 must be rejected"
        );
        cmd.commit_and_wait()?;
        assert_eq!(decode_bf16(out.as_bytes()?, sentinel.len()), sentinel);
        Ok(())
    }

    #[test]
    fn p_b13_audio_infer_layer_norm_prime_dims_and_zero_mean_unit_var() -> Result<()> {
        let fx = gpu();
        for &d in &[1_usize, 3, 17, 31, 33, 63, 129, 259] {
            let m = 3_usize;
            let eps = 1e-5_f32;
            for dtype in BOTH_DTYPES {
                let x = det_acts(m * d, 5300 + d as u64, 2.0, dtype);
                let ones = vec![1.0_f32; d];
                let zeros = vec![0.0_f32; d];
                let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
                let bw = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&ones, dtype))?;
                let bb = fx
                    .dev
                    .device_buffer_from_slice(&encode_acts(&zeros, dtype))?;
                let by = fx.dev.alloc_buffer(m * d * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.audio(dtype).layer_norm(
                    &mut cmd,
                    bx.view(),
                    bw.view(),
                    bb.view(),
                    by.view(),
                    AudioInferNormParams {
                        m: m as u32,
                        d: d as u32,
                        eps,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(by.as_bytes()?, m * d, dtype);
                let mut want = vec![0.0_f32; m * d];
                for mi in 0..m {
                    let row = &x[mi * d..(mi + 1) * d];
                    let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
                    let var: f64 = row
                        .iter()
                        .map(|&v| (f64::from(v) - mean).powi(2))
                        .sum::<f64>()
                        / d as f64;
                    let inv = 1.0 / (var + f64::from(eps)).sqrt();
                    for i in 0..d {
                        want[mi * d + i] = ((f64::from(row[i]) - mean) * inv) as f32;
                    }
                    // For d >= 17, normalized row must have mean ~= 0 and var ~= 1.
                    if d >= 17 {
                        let g_row = &got[mi * d..(mi + 1) * d];
                        let gm: f64 = g_row.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
                        let gv: f64 = g_row
                            .iter()
                            .map(|&v| (f64::from(v) - gm).powi(2))
                            .sum::<f64>()
                            / d as f64;
                        assert!(gm.abs() < 2e-2, "LN mean={gm} (d={d}, {dtype:?})");
                        assert!((gv - 1.0).abs() < 4e-2, "LN var={gv} (d={d}, {dtype:?})");
                    }
                }
                let (atol, rtol) = tol_for(dtype);
                assert_close(&format!("audio_ln_d{d}_{dtype:?}"), &got, &want, atol, rtol);
            }
        }
        Ok(())
    }

    #[test]
    fn p_b14_audio_infer_layer_norm_shift_and_scale_invariance() -> Result<()> {
        let fx = gpu();
        let (m, d, eps) = (4_usize, 73_usize, 1e-6_f32);
        for dtype in BOTH_DTYPES {
            let x = det_acts(m * d, 5401, 1.5, dtype);
            let x_aff: Vec<f32> = x.iter().map(|&v| q_rt(v * 2.5 + 3.0, dtype)).collect();
            let w = det_acts(d, 5402, 1.1, dtype);
            let b = det_acts(d, 5403, 0.4, dtype);
            let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
            let bxa = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&x_aff, dtype))?;
            let bw = fx.dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
            let bb = fx.dev.device_buffer_from_slice(&encode_acts(&b, dtype))?;
            let by1 = fx.dev.alloc_buffer(m * d * 2, Placement::Host)?;
            let by2 = fx.dev.alloc_buffer(m * d * 2, Placement::Host)?;
            let p = AudioInferNormParams {
                m: m as u32,
                d: d as u32,
                eps,
            };
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype)
                .layer_norm(&mut cmd, bx.view(), bw.view(), bb.view(), by1.view(), p)?;
            fx.audio(dtype).layer_norm(
                &mut cmd,
                bxa.view(),
                bw.view(),
                bb.view(),
                by2.view(),
                p,
            )?;
            cmd.commit_and_wait()?;
            let g1 = decode_acts(by1.as_bytes()?, m * d, dtype);
            let g2 = decode_acts(by2.as_bytes()?, m * d, dtype);
            let (atol, rtol) = tol_for(dtype);
            assert_close(&format!("audio_ln_aff_inv_{dtype:?}"), &g1, &g2, atol, rtol);
        }
        Ok(())
    }

    #[test]
    fn p_b15_audio_infer_layer_norm_constant_row_eps_guard_and_zero_noop() -> Result<()> {
        let fx = gpu();
        let (m, d) = (2_usize, 41_usize);
        for dtype in BOTH_DTYPES {
            let mut x = vec![q_rt(5.25, dtype); m * d];
            for v in &mut x[d..2 * d] {
                *v = 0.0;
            }
            let w = det_acts(d, 5501, 1.2, dtype);
            let b = det_acts(d, 5502, 0.7, dtype);
            let bx = fx.dev.device_buffer_from_slice(&encode_acts(&x, dtype))?;
            let bw = fx.dev.device_buffer_from_slice(&encode_acts(&w, dtype))?;
            let bb = fx.dev.device_buffer_from_slice(&encode_acts(&b, dtype))?;
            let by = fx.dev.alloc_buffer(m * d * 2, Placement::Host)?;
            let sentinel = vec![q_rt(-3.75, dtype); 16];
            let b_noop = fx.dev.buffer_from_slice(&encode_acts(&sentinel, dtype))?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).layer_norm(
                &mut cmd,
                bx.view(),
                bw.view(),
                bb.view(),
                by.view(),
                AudioInferNormParams {
                    m: m as u32,
                    d: d as u32,
                    eps: 1e-5,
                },
            )?;
            fx.audio(dtype).layer_norm(
                &mut cmd,
                bx.view(),
                bw.view(),
                bb.view(),
                b_noop.view(),
                AudioInferNormParams {
                    m: 0,
                    d: d as u32,
                    eps: 1e-5,
                },
            )?;
            fx.audio(dtype).layer_norm(
                &mut cmd,
                bx.view(),
                bw.view(),
                bb.view(),
                b_noop.view(),
                AudioInferNormParams {
                    m: 1,
                    d: 0,
                    eps: 1e-5,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(by.as_bytes()?, m * d, dtype);
            for mi in 0..m {
                assert_close(
                    &format!("ln_const_row{mi}_{dtype:?}"),
                    &got[mi * d..(mi + 1) * d],
                    &b,
                    1e-2,
                    1e-2,
                );
            }
            assert_eq!(
                decode_acts(b_noop.as_bytes()?, sentinel.len(), dtype),
                sentinel
            );
        }
        Ok(())
    }

    #[test]
    fn p_b16_audio_infer_add_bias_act_mode0_broadcast_and_zero_noop() -> Result<()> {
        let fx = gpu();
        let (m, n) = (7_usize, 259_usize);
        for dtype in BOTH_DTYPES {
            let y0 = det_acts(m * n, 5601, 2.0, dtype);
            let bias = det_acts(n, 5602, 1.0, dtype);
            let by = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
            let bb = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&bias, dtype))?;
            let bd = fx.dev.alloc_zeroed_buffer(m * n * 2, Placement::Device)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).add_bias_act(
                &mut cmd,
                by.view(),
                bb.view(),
                bd.view(),
                AudioInferBiasActParams {
                    m: m as u32,
                    n: n as u32,
                    mode: 0,
                },
            )?;
            fx.audio(dtype).add_bias_act(
                &mut cmd,
                by.view(),
                bb.view(),
                bd.view(),
                AudioInferBiasActParams {
                    m: 0,
                    n: n as u32,
                    mode: 0,
                },
            )?;
            fx.audio(dtype).add_bias_act(
                &mut cmd,
                by.view(),
                bb.view(),
                bd.view(),
                AudioInferBiasActParams {
                    m: m as u32,
                    n: 0,
                    mode: 0,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(by.as_bytes()?, m * n, dtype);
            let want: Vec<f32> = (0..m * n)
                .map(|idx| (f64::from(y0[idx]) + f64::from(bias[idx % n])) as f32)
                .collect();
            let (atol, rtol) = tol_for(dtype);
            assert_close(&format!("bias_act_m0_{dtype:?}"), &got, &want, atol, rtol);
        }
        Ok(())
    }

    #[test]
    fn p_b17_audio_infer_add_bias_act_mode1_exact_gelu_extremes() -> Result<()> {
        let fx = gpu();
        let grid_f16: Vec<f32> = vec![-12.0, -6.0, -3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 6.0, 12.0];
        let grid_bf16: Vec<f32> = vec![
            -30.0, -12.0, -4.0, -1.5, -0.5, 0.0, 0.5, 1.5, 4.0, 12.0, 30.0,
        ];
        for dtype in BOTH_DTYPES {
            let vals = match dtype {
                ActivationDType::F16 => &grid_f16,
                ActivationDType::Bf16 => &grid_bf16,
            };
            let n = vals.len();
            let zeros = vec![0.0_f32; n];
            let by = fx.dev.buffer_from_slice(&encode_acts(vals, dtype))?;
            let bb = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&zeros, dtype))?;
            let bd = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&zeros, dtype))?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).add_bias_act(
                &mut cmd,
                by.view(),
                bb.view(),
                bd.view(),
                AudioInferBiasActParams {
                    m: 1,
                    n: n as u32,
                    mode: 1,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(by.as_bytes()?, n, dtype);
            let want: Vec<f32> = vals
                .iter()
                .map(|&v| gelu_exact_f64(f64::from(v)) as f32)
                .collect();
            assert_eq!(got[5], 0.0, "gelu(0) must be exact 0.0");
            assert!(
                got[0].abs() < 1e-4,
                "gelu(large negative) must vanish ({dtype:?}): {}",
                got[0]
            );
            assert!(
                (got[n - 1] - vals[n - 1]).abs() < 0.25,
                "gelu(large positive) ~= x ({dtype:?})"
            );
            let (atol, rtol) = tol_for(dtype);
            assert_close(&format!("gelu_grid_{dtype:?}"), &got, &want, atol, rtol);
        }
        Ok(())
    }

    #[test]
    fn p_b18_audio_infer_add_bias_act_mode2_residual_commutativity() -> Result<()> {
        let fx = gpu();
        let (m, n) = (5_usize, 53_usize);
        for dtype in BOTH_DTYPES {
            let y0 = det_acts(m * n, 5801, 1.2, dtype);
            let delta = det_acts(m * n, 5802, 1.2, dtype);
            let bias = det_acts(n, 5803, 0.5, dtype);
            let by_a = fx.dev.buffer_from_slice(&encode_acts(&y0, dtype))?;
            let bd_a = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&delta, dtype))?;
            let by_b = fx.dev.buffer_from_slice(&encode_acts(&delta, dtype))?;
            let bd_b = fx.dev.device_buffer_from_slice(&encode_acts(&y0, dtype))?;
            let bb = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&bias, dtype))?;
            let p = AudioInferBiasActParams {
                m: m as u32,
                n: n as u32,
                mode: 2,
            };
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype)
                .add_bias_act(&mut cmd, by_a.view(), bb.view(), bd_a.view(), p)?;
            fx.audio(dtype)
                .add_bias_act(&mut cmd, by_b.view(), bb.view(), bd_b.view(), p)?;
            cmd.commit_and_wait()?;
            let ga = decode_acts(by_a.as_bytes()?, m * n, dtype);
            let gb = decode_acts(by_b.as_bytes()?, m * n, dtype);
            assert_eq!(
                ga, gb,
                "mode=2 (y + delta + bias) must be commutative in (y, delta)"
            );
            let want: Vec<f32> = (0..m * n)
                .map(|i| (f64::from(y0[i]) + f64::from(delta[i]) + f64::from(bias[i % n])) as f32)
                .collect();
            let (atol, rtol) = tol_for(dtype);
            assert_close(&format!("bias_act_m2_{dtype:?}"), &ga, &want, atol, rtol);
        }
        Ok(())
    }

    #[test]
    fn p_b19_audio_infer_windowed_mha_all_head_dims_32_64_96_128() -> Result<()> {
        let fx = gpu();
        let (seq_len, n_heads, win_size) = (13_usize, 4_usize, 5_usize);
        for &head_dim in &[32_usize, 64, 96, 128] {
            let d_model = n_heads * head_dim;
            let scale = (head_dim as f32).sqrt().recip();
            for dtype in BOTH_DTYPES {
                let qkv = det_acts(seq_len * 3 * d_model, 5900 + head_dim as u64, 0.7, dtype);
                let b_qkv = fx.dev.device_buffer_from_slice(&encode_acts(&qkv, dtype))?;
                let out = fx
                    .dev
                    .alloc_buffer(seq_len * d_model * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.audio(dtype).windowed_mha(
                    &mut cmd,
                    b_qkv.view(),
                    out.view(),
                    AudioInferWindowedMhaParams {
                        seq_len: seq_len as u32,
                        n_heads: n_heads as u32,
                        head_dim: head_dim as u32,
                        win_size: win_size as u32,
                        scale,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(out.as_bytes()?, seq_len * d_model, dtype);
                let mut want = vec![0.0_f32; seq_len * d_model];
                for m in 0..seq_len {
                    let ws = (m / win_size) * win_size;
                    let we = (ws + win_size).min(seq_len);
                    for h in 0..n_heads {
                        let q_off = m * 3 * d_model + h * head_dim;
                        let scores: Vec<f64> = (ws..we)
                            .map(|t| {
                                let k_off = t * 3 * d_model + d_model + h * head_dim;
                                (0..head_dim)
                                    .map(|i| f64::from(qkv[q_off + i]) * f64::from(qkv[k_off + i]))
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                        let denom: f64 = exps.iter().sum();
                        for i in 0..head_dim {
                            let acc: f64 = (ws..we)
                                .enumerate()
                                .map(|(j, t)| {
                                    let v_off = t * 3 * d_model + 2 * d_model + h * head_dim;
                                    (exps[j] / denom) * f64::from(qkv[v_off + i])
                                })
                                .sum();
                            want[m * d_model + h * head_dim + i] = acc as f32;
                        }
                    }
                }
                let (atol, rtol) = tol_for(dtype);
                assert_close(
                    &format!("win_mha_hd{head_dim}_{dtype:?}"),
                    &got,
                    &want,
                    atol,
                    rtol,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_b20_audio_infer_windowed_mha_win_size_1_identity_equals_v() -> Result<()> {
        let fx = gpu();
        let (seq_len, n_heads, head_dim) = (9_usize, 3_usize, 64_usize);
        let d_model = n_heads * head_dim;
        for dtype in BOTH_DTYPES {
            let qkv = det_acts(seq_len * 3 * d_model, 6001, 1.5, dtype);
            let b_qkv = fx.dev.device_buffer_from_slice(&encode_acts(&qkv, dtype))?;
            let out = fx
                .dev
                .alloc_buffer(seq_len * d_model * 2, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).windowed_mha(
                &mut cmd,
                b_qkv.view(),
                out.view(),
                AudioInferWindowedMhaParams {
                    seq_len: seq_len as u32,
                    n_heads: n_heads as u32,
                    head_dim: head_dim as u32,
                    win_size: 1,
                    scale: 0.125,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(out.as_bytes()?, seq_len * d_model, dtype);
            for m in 0..seq_len {
                let v_slice = &qkv[m * 3 * d_model + 2 * d_model..][..d_model];
                assert_eq!(
                    &got[m * d_model..(m + 1) * d_model],
                    v_slice,
                    "win_size=1 must return V[m] bit-identically (row {m}, {dtype:?})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_b21_audio_infer_windowed_mha_strict_block_diagonal_isolation() -> Result<()> {
        let fx = gpu();
        let (seq_len, n_heads, head_dim, win_size) = (11_usize, 2_usize, 32_usize, 4_usize);
        let d_model = n_heads * head_dim;
        for dtype in BOTH_DTYPES {
            let qkv_a = det_acts(seq_len * 3 * d_model, 6101, 0.8, dtype);
            let mut qkv_b = qkv_a.clone();
            // Heavily perturb ONLY window 1 (tokens 4..8); windows 0 (0..4) and 2 (8..11) must be
            // bit-identical!
            for t in 4..8 {
                for j in 0..3 * d_model {
                    qkv_b[t * 3 * d_model + j] = q_rt(-qkv_a[t * 3 * d_model + j] + 3.0, dtype);
                }
            }
            let ba = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&qkv_a, dtype))?;
            let bb = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&qkv_b, dtype))?;
            let oa = fx
                .dev
                .alloc_buffer(seq_len * d_model * 2, Placement::Host)?;
            let ob = fx
                .dev
                .alloc_buffer(seq_len * d_model * 2, Placement::Host)?;
            let p = AudioInferWindowedMhaParams {
                seq_len: seq_len as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                win_size: win_size as u32,
                scale: (head_dim as f32).sqrt().recip(),
            };
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype)
                .windowed_mha(&mut cmd, ba.view(), oa.view(), p)?;
            fx.audio(dtype)
                .windowed_mha(&mut cmd, bb.view(), ob.view(), p)?;
            cmd.commit_and_wait()?;
            let ga = decode_acts(oa.as_bytes()?, seq_len * d_model, dtype);
            let gb = decode_acts(ob.as_bytes()?, seq_len * d_model, dtype);
            assert_eq!(
                &ga[0..4 * d_model],
                &gb[0..4 * d_model],
                "window 0 must be completely isolated from window 1"
            );
            assert_eq!(
                &ga[8 * d_model..11 * d_model],
                &gb[8 * d_model..11 * d_model],
                "window 2 must be completely isolated from window 1"
            );
            assert_ne!(
                &ga[4 * d_model..8 * d_model],
                &gb[4 * d_model..8 * d_model],
                "perturbed window 1 must differ"
            );
        }
        Ok(())
    }

    #[test]
    fn p_b22_audio_infer_windowed_mha_global_window_and_seq_len_1() -> Result<()> {
        let fx = gpu();
        for &(seq_len, win_size) in &[(1_usize, 8_usize), (7, 64)] {
            let (n_heads, head_dim) = (2_usize, 64_usize);
            let d_model = n_heads * head_dim;
            let scale = (head_dim as f32).sqrt().recip();
            for dtype in BOTH_DTYPES {
                let qkv = det_acts(seq_len * 3 * d_model, 6200 + seq_len as u64, 0.7, dtype);
                let b_qkv = fx.dev.device_buffer_from_slice(&encode_acts(&qkv, dtype))?;
                let out = fx
                    .dev
                    .alloc_buffer(seq_len * d_model * 2, Placement::Host)?;
                let mut cmd = fx.dev.begin_batch()?;
                fx.audio(dtype).windowed_mha(
                    &mut cmd,
                    b_qkv.view(),
                    out.view(),
                    AudioInferWindowedMhaParams {
                        seq_len: seq_len as u32,
                        n_heads: n_heads as u32,
                        head_dim: head_dim as u32,
                        win_size: win_size as u32,
                        scale,
                    },
                )?;
                cmd.commit_and_wait()?;
                let got = decode_acts(out.as_bytes()?, seq_len * d_model, dtype);
                if seq_len == 1 {
                    assert_eq!(&got, &qkv[2 * d_model..3 * d_model]);
                } else {
                    let mut want = vec![0.0_f32; seq_len * d_model];
                    for m in 0..seq_len {
                        for h in 0..n_heads {
                            let q_off = m * 3 * d_model + h * head_dim;
                            let scores: Vec<f64> = (0..seq_len)
                                .map(|t| {
                                    let k_off = t * 3 * d_model + d_model + h * head_dim;
                                    (0..head_dim)
                                        .map(|i| {
                                            f64::from(qkv[q_off + i]) * f64::from(qkv[k_off + i])
                                        })
                                        .sum::<f64>()
                                        * f64::from(scale)
                                })
                                .collect();
                            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                            let denom: f64 = exps.iter().sum();
                            for i in 0..head_dim {
                                let acc: f64 = (0..seq_len)
                                    .map(|t| {
                                        let v_off = t * 3 * d_model + 2 * d_model + h * head_dim;
                                        (exps[t] / denom) * f64::from(qkv[v_off + i])
                                    })
                                    .sum();
                                want[m * d_model + h * head_dim + i] = acc as f32;
                            }
                        }
                    }
                    let (atol, rtol) = tol_for(dtype);
                    assert_close(
                        &format!("win_mha_global_{dtype:?}"),
                        &got,
                        &want,
                        atol,
                        rtol,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_b23_audio_infer_windowed_mha_extreme_scores_and_convex_hull() -> Result<()> {
        let fx = gpu();
        let (seq_len, n_heads, head_dim, win_size) = (6_usize, 2_usize, 32_usize, 6_usize);
        let d_model = n_heads * head_dim;
        for dtype in BOTH_DTYPES {
            let mut qkv = det_acts(seq_len * 3 * d_model, 6301, 5.0, dtype);
            // Bound V into [-1.0, 1.0] so convex-hull bounds are crisp.
            for t in 0..seq_len {
                for j in 0..d_model {
                    let idx = t * 3 * d_model + 2 * d_model + j;
                    qkv[idx] = q_rt(qkv[idx] / 5.0, dtype);
                }
            }
            let b_qkv = fx.dev.device_buffer_from_slice(&encode_acts(&qkv, dtype))?;
            let out = fx
                .dev
                .alloc_buffer(seq_len * d_model * 2, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.audio(dtype).windowed_mha(
                &mut cmd,
                b_qkv.view(),
                out.view(),
                AudioInferWindowedMhaParams {
                    seq_len: seq_len as u32,
                    n_heads: n_heads as u32,
                    head_dim: head_dim as u32,
                    win_size: win_size as u32,
                    scale: 1.0,
                },
            )?;
            cmd.commit_and_wait()?;
            let got = decode_acts(out.as_bytes()?, seq_len * d_model, dtype);
            for (i, &val) in got.iter().enumerate() {
                assert!(
                    val.is_finite() && (-1.05..=1.05).contains(&val),
                    "extreme windowed_mha[{i}]={val} violated convex hull ({dtype:?})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_b24_audio_infer_windowed_mha_invalid_args_and_zero_dim_noops() -> Result<()> {
        let fx = gpu();
        let ops = fx.audio(ActivationDType::F16);
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let sentinel = vec![q_rt(2.75, ActivationDType::F16); 16];
        let out = fx
            .dev
            .buffer_from_slice(&encode_acts(&sentinel, ActivationDType::F16))?;
        let mut cmd = fx.dev.begin_batch()?;

        for &(hd, ws) in &[
            (64_u32, 0_u32),
            (0, 4),
            (16, 4),
            (48, 4),
            (80, 4),
            (160, 4),
            (256, 4),
        ] {
            assert!(
                ops.windowed_mha(
                    &mut cmd,
                    dummy.view(),
                    out.view(),
                    AudioInferWindowedMhaParams {
                        seq_len: 8,
                        n_heads: 2,
                        head_dim: hd,
                        win_size: ws,
                        scale: 0.125,
                    },
                )
                .is_err(),
                "head_dim={hd}, win_size={ws} must be rejected"
            );
        }
        // Zero-dim no-ops
        ops.windowed_mha(
            &mut cmd,
            dummy.view(),
            out.view(),
            AudioInferWindowedMhaParams {
                seq_len: 0,
                n_heads: 2,
                head_dim: 64,
                win_size: 4,
                scale: 0.125,
            },
        )?;
        ops.windowed_mha(
            &mut cmd,
            dummy.view(),
            out.view(),
            AudioInferWindowedMhaParams {
                seq_len: 8,
                n_heads: 0,
                head_dim: 64,
                win_size: 4,
                scale: 0.125,
            },
        )?;
        cmd.commit_and_wait()?;
        assert_eq!(
            decode_acts(out.as_bytes()?, sentinel.len(), ActivationDType::F16),
            sentinel
        );
        Ok(())
    }

    #[test]
    fn p_b25_audio_infer_e2e_encoder_frontend_block_f16_and_bf16() -> Result<()> {
        let fx = gpu();
        // Full chained single-batch audio encoder frontend:
        // im2col_3x3_s2_p1 -> gemm_tiled(bias+gelu) -> conv_reorder -> add_pos_emb_chunks ->
        // layer_norm -> gemm_tiled(QKV) -> windowed_mha -> gemm_tiled(out_proj + residual) ->
        // add_bias_act(mode=2) -> layer_norm.
        let (b, h_in, w_in, c_in, c_out) = (2_usize, 7_usize, 9_usize, 2_usize, 16_usize);
        let (h_out, w_out) = (h_in.div_ceil(2), w_in.div_ceil(2)); // 4, 5
        let d_model = c_out * h_out; // 64
        let (n_heads, head_dim, win_size) = (2_usize, 32_usize, 4_usize);
        let last_valid_t = 3_usize;
        let seq_len = (b - 1) * w_out + last_valid_t; // 5 + 3 = 8

        for dtype in BOTH_DTYPES {
            let inp = det_acts(b * h_in * w_in * c_in, 6501, 0.7, dtype);
            let w_conv = det_acts(c_out * 9 * c_in, 6502, 0.3, dtype);
            let b_conv = det_acts(c_out, 6503, 0.1, dtype);
            let pos_emb = det_acts(w_out * d_model, 6504, 0.2, dtype);
            let ln_w = det_acts(d_model, 6505, 1.0, dtype);
            let ln_b = det_acts(d_model, 6506, 0.1, dtype);
            let w_qkv = det_acts(3 * d_model * d_model, 6507, 0.2, dtype);
            let b_qkv = det_acts(3 * d_model, 6508, 0.05, dtype);
            let w_o = det_acts(d_model * d_model, 6509, 0.2, dtype);
            let b_o = det_acts(d_model, 6510, 0.05, dtype);
            let extra_delta = det_acts(seq_len * d_model, 6511, 0.2, dtype);

            let d_in = fx.dev.device_buffer_from_slice(&encode_acts(&inp, dtype))?;
            let d_wc = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&w_conv, dtype))?;
            let d_bc = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&b_conv, dtype))?;
            let d_pe = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&pos_emb, dtype))?;
            let d_lw = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&ln_w, dtype))?;
            let d_lb = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&ln_b, dtype))?;
            let d_wqkv = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&w_qkv, dtype))?;
            let d_bqkv = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&b_qkv, dtype))?;
            let d_wo = fx.dev.device_buffer_from_slice(&encode_acts(&w_o, dtype))?;
            let d_bo = fx.dev.device_buffer_from_slice(&encode_acts(&b_o, dtype))?;
            let d_ed = fx
                .dev
                .device_buffer_from_slice(&encode_acts(&extra_delta, dtype))?;

            let m_conv = b * h_out * w_out;
            let col = fx
                .dev
                .alloc_buffer(m_conv * 9 * c_in * 2, Placement::Device)?;
            let conv_out = fx.dev.alloc_buffer(m_conv * c_out * 2, Placement::Device)?;
            let reordered = fx
                .dev
                .alloc_buffer(b * w_out * d_model * 2, Placement::Device)?;
            let seq_x = fx
                .dev
                .alloc_buffer(seq_len * d_model * 2, Placement::Device)?;
            let norm_x = fx
                .dev
                .alloc_buffer(seq_len * d_model * 2, Placement::Device)?;
            let qkv_buf = fx
                .dev
                .alloc_buffer(seq_len * 3 * d_model * 2, Placement::Device)?;
            let attn_out = fx
                .dev
                .alloc_buffer(seq_len * d_model * 2, Placement::Device)?;
            let final_out = fx
                .dev
                .alloc_buffer(seq_len * d_model * 2, Placement::Host)?;

            let ops = fx.audio(dtype);
            let mut cmd = fx.dev.begin_batch()?;
            ops.im2col_3x3_s2_p1(
                &mut cmd,
                d_in.view(),
                col.view(),
                AudioInferIm2ColParams {
                    b: b as u32,
                    h_in: h_in as u32,
                    w_in: w_in as u32,
                    c_in: c_in as u32,
                    h_out: h_out as u32,
                    w_out: w_out as u32,
                },
            )?;
            ops.gemm_tiled(
                &mut cmd,
                col.view(),
                d_wc.view(),
                d_bc.view(),
                conv_out.view(),
                AudioInferGemmParams {
                    m: m_conv as u32,
                    n: c_out as u32,
                    k: (9 * c_in) as u32,
                    has_bias: 1,
                    apply_gelu: 1,
                    add_residual: 0,
                },
            )?;
            ops.conv_reorder(
                &mut cmd,
                conv_out.view(),
                reordered.view(),
                AudioInferConvReorderParams {
                    b: b as u32,
                    f: h_out as u32,
                    t: w_out as u32,
                    c: c_out as u32,
                },
            )?;
            ops.add_pos_emb_chunks(
                &mut cmd,
                reordered.view(),
                d_pe.view(),
                seq_x.view(),
                AudioInferPosEmbChunkParams {
                    b: b as u32,
                    t: w_out as u32,
                    d: d_model as u32,
                    last_valid_t: last_valid_t as u32,
                },
            )?;
            ops.layer_norm(
                &mut cmd,
                seq_x.view(),
                d_lw.view(),
                d_lb.view(),
                norm_x.view(),
                AudioInferNormParams {
                    m: seq_len as u32,
                    d: d_model as u32,
                    eps: 1e-5,
                },
            )?;
            ops.gemm_tiled(
                &mut cmd,
                norm_x.view(),
                d_wqkv.view(),
                d_bqkv.view(),
                qkv_buf.view(),
                AudioInferGemmParams {
                    m: seq_len as u32,
                    n: (3 * d_model) as u32,
                    k: d_model as u32,
                    has_bias: 1,
                    apply_gelu: 0,
                    add_residual: 0,
                },
            )?;
            ops.windowed_mha(
                &mut cmd,
                qkv_buf.view(),
                attn_out.view(),
                AudioInferWindowedMhaParams {
                    seq_len: seq_len as u32,
                    n_heads: n_heads as u32,
                    head_dim: head_dim as u32,
                    win_size: win_size as u32,
                    scale: (head_dim as f32).sqrt().recip(),
                },
            )?;
            ops.gemm_tiled(
                &mut cmd,
                attn_out.view(),
                d_wo.view(),
                d_bo.view(),
                seq_x.view(),
                AudioInferGemmParams {
                    m: seq_len as u32,
                    n: d_model as u32,
                    k: d_model as u32,
                    has_bias: 1,
                    apply_gelu: 0,
                    add_residual: 1,
                },
            )?;
            ops.add_bias_act(
                &mut cmd,
                seq_x.view(),
                d_bo.view(),
                d_ed.view(),
                AudioInferBiasActParams {
                    m: seq_len as u32,
                    n: d_model as u32,
                    mode: 2,
                },
            )?;
            ops.layer_norm(
                &mut cmd,
                seq_x.view(),
                d_lw.view(),
                d_lb.view(),
                final_out.view(),
                AudioInferNormParams {
                    m: seq_len as u32,
                    d: d_model as u32,
                    eps: 1e-5,
                },
            )?;
            cmd.commit_and_wait()?;

            let got = decode_acts(final_out.as_bytes()?, seq_len * d_model, dtype);
            assert!(
                got.iter().all(|v| v.is_finite()),
                "e2e audio encoder block produced non-finite output ({dtype:?})"
            );
            let l2: f64 = got
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            assert!(
                l2 > 1.0 && l2 < 1000.0,
                "e2e audio encoder norm out of expected range ({dtype:?}): {l2}"
            );
        }
        Ok(())
    }

    // ============================================================================================
    // PILLAR C: v0.11.0 Symmetric BF16 2D Vision Ops (`vision_bf16.rs`, 30 tests)
    // ============================================================================================

    #[test]
    fn p_c01_vision_bf16_linear_gemv_m1_prime_k_n_with_and_without_bias() -> Result<()> {
        let fx = gpu();
        for &(k, n) in &[(1_usize, 1_usize), (7, 5), (33, 19), (129, 67)] {
            let x = det_acts(k, 7100 + k as u64, 0.7, ActivationDType::Bf16);
            let w = det_acts(n * k, 7101 + n as u64, 0.35, ActivationDType::Bf16);
            let b = det_acts(n, 7102 + n as u64, 0.4, ActivationDType::Bf16);
            let bx = fx.dev.device_buffer_from_slice(&encode_bf16(&x))?;
            let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
            let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;
            let y_b = fx.dev.alloc_buffer(n * 2, Placement::Host)?;
            let y_nb = fx.dev.alloc_buffer(n * 2, Placement::Host)?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.linear_bf16(
                &mut cmd,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                y_b.view(),
                1,
                k,
                n,
            )?;
            fx.vision
                .linear_bf16(&mut cmd, bx.view(), bw.view(), None, y_nb.view(), 1, k, n)?;
            cmd.commit_and_wait()?;

            let got_b = decode_bf16(y_b.as_bytes()?, n);
            let got_nb = decode_bf16(y_nb.as_bytes()?, n);
            let w64: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
            let want_nb = ref_matmul_nt_f64(&x, &w64, None, 1, n, k);
            let want_b: Vec<f32> = want_nb
                .iter()
                .zip(&b)
                .map(|(&u, &bv)| (f64::from(u) + f64::from(bv)) as f32)
                .collect();
            assert_close(
                &format!("vision_bf16_gemv_bias_{k}x{n}"),
                &got_b,
                &want_b,
                6e-2,
                4e-2,
            );
            assert_close(
                &format!("vision_bf16_gemv_nobias_{k}x{n}"),
                &got_nb,
                &want_nb,
                6e-2,
                4e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn p_c02_vision_bf16_linear_small_m_bm32_path_m2_7_17_33() -> Result<()> {
        let fx = gpu();
        for &(m, k, n) in &[
            (2_usize, 37_usize, 43_usize),
            (7, 37, 43),
            (17, 53, 67),
            (33, 65, 31),
        ] {
            let x = det_acts(m * k, 7200 + m as u64, 0.5, ActivationDType::Bf16);
            let w = det_acts(n * k, 7201 + n as u64, 0.3, ActivationDType::Bf16);
            let b = det_acts(n, 7202, 0.25, ActivationDType::Bf16);
            let bx = fx.dev.device_buffer_from_slice(&encode_bf16(&x))?;
            let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
            let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;
            let y_b = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;
            let y_nb = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.linear_bf16(
                &mut cmd,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                y_b.view(),
                m,
                k,
                n,
            )?;
            fx.vision
                .linear_bf16(&mut cmd, bx.view(), bw.view(), None, y_nb.view(), m, k, n)?;
            cmd.commit_and_wait()?;

            let got_b = decode_bf16(y_b.as_bytes()?, m * n);
            let got_nb = decode_bf16(y_nb.as_bytes()?, m * n);
            let w64: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
            let want_nb = ref_matmul_nt_f64(&x, &w64, None, m, n, k);
            let want_b: Vec<f32> = want_nb
                .iter()
                .enumerate()
                .map(|(i, &u)| (f64::from(u) + f64::from(b[i % n])) as f32)
                .collect();
            assert_rel_l2_or_abs(
                &format!("vision_bf16_bm32_b_{m}x{n}"),
                &got_b,
                &want_b,
                1.5e-2,
                6e-2,
            );
            assert_rel_l2_or_abs(
                &format!("vision_bf16_bm32_nb_{m}x{n}"),
                &got_nb,
                &want_nb,
                1.5e-2,
                6e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn p_c03_vision_bf16_linear_large_m_n_bm64_nax_path_m65_n67() -> Result<()> {
        let fx = gpu();
        for &(m, k, n) in &[(65_usize, 71_usize, 67_usize), (129, 65, 131)] {
            let x = det_acts(m * k, 7300 + m as u64, 0.4, ActivationDType::Bf16);
            let w = det_acts(n * k, 7301 + n as u64, 0.2, ActivationDType::Bf16);
            let b = det_acts(n, 7302, 0.2, ActivationDType::Bf16);
            let bx = fx.dev.device_buffer_from_slice(&encode_bf16(&x))?;
            let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
            let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;
            let by = fx.dev.alloc_buffer(m * n * 2, Placement::Host)?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.linear_bf16(
                &mut cmd,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                by.view(),
                m,
                k,
                n,
            )?;
            cmd.commit_and_wait()?;

            let got = decode_bf16(by.as_bytes()?, m * n);
            let w64: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
            let want_nb = ref_matmul_nt_f64(&x, &w64, None, m, n, k);
            let want: Vec<f32> = want_nb
                .iter()
                .enumerate()
                .map(|(i, &u)| (f64::from(u) + f64::from(b[i % n])) as f32)
                .collect();
            assert_rel_l2_or_abs(
                &format!("vision_bf16_bm64_{m}x{n}"),
                &got,
                &want,
                1.5e-2,
                6e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn p_c04_vision_bf16_linear_identity_and_zero_weight_invariants() -> Result<()> {
        let fx = gpu();
        let d = 67_usize;
        let mut eye = vec![0.0_f32; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        let zeros = vec![0.0_f32; d * d];
        let b_eye = fx.dev.device_buffer_from_slice(&encode_bf16(&eye))?;
        let b_zero = fx.dev.device_buffer_from_slice(&encode_bf16(&zeros))?;
        let bias = det_acts(d, 7401, 2.0, ActivationDType::Bf16);
        let b_bias = fx.dev.device_buffer_from_slice(&encode_bf16(&bias))?;

        for &m in &[1_usize, 17, 65] {
            let x = det_acts(m * d, 7402 + m as u64, 2.0, ActivationDType::Bf16);
            let bx = fx.dev.device_buffer_from_slice(&encode_bf16(&x))?;
            let y_id = fx.dev.alloc_buffer(m * d * 2, Placement::Host)?;
            let y_z = fx.dev.alloc_buffer(m * d * 2, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.linear_bf16(
                &mut cmd,
                bx.view(),
                b_eye.view(),
                None,
                y_id.view(),
                m,
                d,
                d,
            )?;
            fx.vision.linear_bf16(
                &mut cmd,
                bx.view(),
                b_zero.view(),
                Some(b_bias.view()),
                y_z.view(),
                m,
                d,
                d,
            )?;
            cmd.commit_and_wait()?;
            assert_eq!(
                decode_bf16(y_id.as_bytes()?, m * d),
                x,
                "X @ I must equal X bit-identically (m={m})"
            );
            let got_z = decode_bf16(y_z.as_bytes()?, m * d);
            for mi in 0..m {
                assert_eq!(
                    &got_z[mi * d..(mi + 1) * d],
                    &bias[..],
                    "X @ 0 + bias must equal bias (m={m}, row={mi})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_c05_vision_bf16_linear_f32_bf16_w_all_dispatch_regimes() -> Result<()> {
        let fx = gpu();
        for &(m, k, n) in &[(1_usize, 53_usize, 71_usize), (19, 53, 71), (67, 53, 71)] {
            let x = det_f32(m * k, 7500 + m as u64, 0.5);
            let w = det_f32(n * k, 7501 + n as u64, 0.25);
            let b = det_f32(n, 7502, 0.3);
            let bx = upload_f32(&fx.dev, &x)?;
            let bw_bf16 = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
            let bb_bf16 = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;
            let x_scr = fx.dev.alloc_buffer(m * k * 2, Placement::Device)?;
            let y_scr = fx.dev.alloc_buffer(m * n * 2, Placement::Device)?;
            let y_out = fx.dev.alloc_buffer(m * n * 4, Placement::Host)?;
            let y_nb = fx.dev.alloc_buffer(m * n * 4, Placement::Host)?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.linear_f32_bf16_w(
                &mut cmd,
                bx.view(),
                bw_bf16.view(),
                Some(bb_bf16.view()),
                y_out.view(),
                x_scr.view(),
                y_scr.view(),
                m,
                k,
                n,
            )?;
            fx.vision.linear_f32_bf16_w(
                &mut cmd,
                bx.view(),
                bw_bf16.view(),
                None,
                y_nb.view(),
                x_scr.view(),
                y_scr.view(),
                m,
                k,
                n,
            )?;
            cmd.commit_and_wait()?;

            let got = download_f32(&y_out, m * n)?;
            let got_nb = download_f32(&y_nb, m * n)?;
            let w64: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
            let want_nb = ref_matmul_nt_f64(&x, &w64, None, m, n, k);
            let want_b: Vec<f32> = want_nb
                .iter()
                .enumerate()
                .map(|(i, &u)| (f64::from(u) + f64::from(b[i % n])) as f32)
                .collect();
            assert_rel_l2_or_abs(&format!("lin_f32_bf16w_b_m{m}"), &got, &want_b, 2e-2, 7e-2);
            assert_rel_l2_or_abs(
                &format!("lin_f32_bf16w_nb_m{m}"),
                &got_nb,
                &want_nb,
                2e-2,
                7e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn p_c06_vision_bf16_linear_zero_dim_error_rejection_and_nax_cap() -> Result<()> {
        let fx = gpu();
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        // has_bf16_gemm_nax must only be true when hardware matrix units exist.
        if fx.vision.has_bf16_gemm_nax() {
            assert!(
                fx.dev.caps().has_matrix_units,
                "has_bf16_gemm_nax implies has_matrix_units"
            );
        }
        let mut cmd = fx.dev.begin_batch()?;
        for &(m, k, n) in &[(0_usize, 8_usize, 8_usize), (8, 0, 8), (8, 8, 0)] {
            assert!(
                fx.vision
                    .linear_bf16(
                        &mut cmd,
                        dummy.view(),
                        dummy.view(),
                        None,
                        dummy.view(),
                        m,
                        k,
                        n
                    )
                    .is_err(),
                "linear_bf16 must reject zero dim ({m},{k},{n})"
            );
            assert!(
                fx.vision
                    .linear_f32_bf16_w(
                        &mut cmd,
                        dummy.view(),
                        dummy.view(),
                        None,
                        dummy.view(),
                        dummy.view(),
                        dummy.view(),
                        m,
                        k,
                        n,
                    )
                    .is_err(),
                "linear_f32_bf16_w must reject zero dim ({m},{k},{n})"
            );
        }
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn p_c07_vision_bf16_im2col_odd_spatial_asymmetric_kernel_and_padding() -> Result<()> {
        let fx = gpu();
        for spec in [
            Conv2dSpec {
                batch: 2,
                c_in: 5,
                c_out: 1,
                h_in: 7,
                w_in: 5,
                kh: 3,
                kw: 5,
                sh: 2,
                sw: 1,
                ph: 1,
                pw: 2,
            },
            Conv2dSpec {
                batch: 1,
                c_in: 3,
                c_out: 1,
                h_in: 13,
                w_in: 19,
                kh: 5,
                kw: 3,
                sh: 1,
                sw: 3,
                ph: 2,
                pw: 1,
            },
        ] {
            let (h_out, w_out) = spec.output_hw()?;
            let m = spec.batch * h_out * w_out;
            let k_dim = spec.c_in * spec.kh * spec.kw;
            let x = det_f32(
                spec.batch * spec.c_in * spec.h_in * spec.w_in,
                7700 + spec.kh as u64,
                2.0,
            );
            let bx = upload_f32(&fx.dev, &x)?;
            let col = fx.dev.alloc_buffer(m * k_dim * 2, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.vision
                .im2col_nchw_f32_to_bf16(&mut cmd, bx.view(), col.view(), spec)?;
            cmd.commit_and_wait()?;
            let got = decode_bf16(col.as_bytes()?, m * k_dim);

            let mut want = vec![0.0_f32; m * k_dim];
            for bi in 0..spec.batch {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let row = (bi * h_out + oh) * w_out + ow;
                        for ci in 0..spec.c_in {
                            for ky in 0..spec.kh {
                                for kx in 0..spec.kw {
                                    let ih = (oh * spec.sh + ky) as isize - spec.ph as isize;
                                    let iw = (ow * spec.sw + kx) as isize - spec.pw as isize;
                                    let k_idx = (ci * spec.kh + ky) * spec.kw + kx;
                                    let v = if ih >= 0
                                        && ih < spec.h_in as isize
                                        && iw >= 0
                                        && iw < spec.w_in as isize
                                    {
                                        x[((bi * spec.c_in + ci) * spec.h_in + ih as usize)
                                            * spec.w_in
                                            + iw as usize]
                                    } else {
                                        0.0
                                    };
                                    want[row * k_dim + k_idx] = bf16::from_f32(v).to_f32();
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(
                got, want,
                "im2col_f32_to_bf16 must match exact BF16-rounded ref"
            );
        }
        Ok(())
    }

    #[test]
    fn p_c08_vision_bf16_im2col_1x1_s1_p0_equals_nchw_to_nhwc() -> Result<()> {
        let fx = gpu();
        let spec = Conv2dSpec {
            batch: 3,
            c_in: 11,
            c_out: 1,
            h_in: 7,
            w_in: 5,
            kh: 1,
            kw: 1,
            sh: 1,
            sw: 1,
            ph: 0,
            pw: 0,
        };
        let total = spec.batch * spec.c_in * spec.h_in * spec.w_in;
        let x = det_acts(total, 7801, 2.0, ActivationDType::Bf16);
        let bx = upload_f32(&fx.dev, &x)?;
        let col_bf16 = fx.dev.alloc_buffer(total * 2, Placement::Host)?;
        let nhwc_f32 = fx.dev.alloc_buffer(total * 4, Placement::Host)?;
        let mut cmd = fx.dev.begin_batch()?;
        fx.vision
            .im2col_nchw_f32_to_bf16(&mut cmd, bx.view(), col_bf16.view(), spec)?;
        fx.vision.nchw_to_nhwc_f32(
            &mut cmd,
            bx.view(),
            nhwc_f32.view(),
            spec.batch,
            spec.c_in,
            spec.h_in * spec.w_in,
        )?;
        cmd.commit_and_wait()?;
        assert_eq!(
            decode_bf16(col_bf16.as_bytes()?, total),
            download_f32(&nhwc_f32, total)?
        );
        Ok(())
    }

    #[test]
    fn p_c09_vision_bf16_im2col_invalid_spec_rejection() -> Result<()> {
        let fx = gpu();
        let dummy = fx.dev.alloc_zeroed_buffer(64, Placement::Device)?;
        let mut cmd = fx.dev.begin_batch()?;
        let base = Conv2dSpec {
            batch: 1,
            c_in: 4,
            c_out: 4,
            h_in: 4,
            w_in: 4,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        for bad in [
            Conv2dSpec { kh: 0, ..base },
            Conv2dSpec { kw: 0, ..base },
            Conv2dSpec { sh: 0, ..base },
            Conv2dSpec { sw: 0, ..base },
            Conv2dSpec {
                h_in: 2,
                ph: 0,
                kh: 3,
                ..base
            },
            Conv2dSpec {
                w_in: 2,
                pw: 0,
                kw: 5,
                ..base
            },
        ] {
            assert!(
                fx.vision
                    .im2col_nchw_f32_to_bf16(&mut cmd, dummy.view(), dummy.view(), bad)
                    .is_err(),
                "invalid spec {bad:?} must be rejected"
            );
        }
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn p_c10_vision_bf16_nhwc_to_nchw_f32_all_5_activations() -> Result<()> {
        let fx = gpu();
        let (b, c, hw) = (3_usize, 7_usize, 19_usize);
        let total = b * c * hw;
        let x = det_acts(total, 8001, 3.0, ActivationDType::Bf16);
        let bx = fx.dev.device_buffer_from_slice(&encode_bf16(&x))?;
        for act in [
            VisionActivation::None,
            VisionActivation::Silu,
            VisionActivation::Relu,
            VisionActivation::Sigmoid,
            VisionActivation::Tanh,
        ] {
            let by = fx.dev.alloc_buffer(total * 4, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.vision
                .nhwc_bf16_to_nchw_f32(&mut cmd, bx.view(), by.view(), b, c, hw, act)?;
            cmd.commit_and_wait()?;
            let got = download_f32(&by, total)?;
            let mut want = vec![0.0_f32; total];
            for bi in 0..b {
                for ci in 0..c {
                    for p in 0..hw {
                        let src = (bi * hw + p) * c + ci;
                        let dst = (bi * c + ci) * hw + p;
                        want[dst] = apply_vision_act_f64(f64::from(x[src]), act) as f32;
                    }
                }
            }
            assert_close(&format!("nhwc_bf16_nchw_{act:?}"), &got, &want, 1e-5, 1e-5);
        }
        Ok(())
    }

    #[test]
    fn p_c11_vision_bf16_nhwc_to_nchw_extreme_activation_stability() -> Result<()> {
        let fx = gpu();
        let vals = [
            -120.0_f32, -85.0, -80.0, -15.0, -1.0, 0.0, 1.0, 15.0, 80.0, 120.0,
        ];
        let n = vals.len();
        let bx = fx.dev.device_buffer_from_slice(&encode_bf16(&vals))?;
        for act in [
            VisionActivation::Silu,
            VisionActivation::Relu,
            VisionActivation::Sigmoid,
            VisionActivation::Tanh,
        ] {
            let by = fx.dev.alloc_buffer(n * 4, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.vision
                .nhwc_bf16_to_nchw_f32(&mut cmd, bx.view(), by.view(), 1, 1, n, act)?;
            cmd.commit_and_wait()?;
            let got = download_f32(&by, n)?;
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{act:?} produced non-finite"
            );
            match act {
                VisionActivation::Silu => assert_eq!(got[1], 0.0, "silu(-85) must be 0.0"),
                VisionActivation::Relu => assert!(got.iter().all(|&v| v >= 0.0)),
                VisionActivation::Sigmoid => {
                    assert!(got.iter().all(|&v| (0.0..=1.0).contains(&v)));
                }
                VisionActivation::Tanh => {
                    assert!(got.iter().all(|&v| (-1.0..=1.0).contains(&v)));
                }
                VisionActivation::None => {}
            }
        }
        Ok(())
    }

    #[test]
    fn p_c12_vision_bf16_conv2d_1x1_pointwise_odd_spatial_bias_and_nobias() -> Result<()> {
        let fx = gpu();
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 17,
            c_out: 23,
            h_in: 7,
            w_in: 13,
            kh: 1,
            kw: 1,
            sh: 1,
            sw: 1,
            ph: 0,
            pw: 0,
        };
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x = det_f32(spec.batch * spec.c_in * spec.h_in * spec.w_in, 8201, 0.5);
        let w = det_f32(spec.c_out * spec.c_in, 8202, 0.3);
        let b = det_f32(spec.c_out, 8203, 0.2);

        let bx = upload_f32(&fx.dev, &x)?;
        let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
        let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;
        let col = fx.dev.alloc_buffer(col_len * 2, Placement::Device)?;
        let gemm = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;
        let y_b = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;
        let y_nb = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.conv2d_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bw.view(),
            Some(bb.view()),
            y_b.view(),
            col.view(),
            gemm.view(),
            spec,
            VisionActivation::None,
        )?;
        fx.vision.conv2d_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bw.view(),
            None,
            y_nb.view(),
            col.view(),
            gemm.view(),
            spec,
            VisionActivation::None,
        )?;
        cmd.commit_and_wait()?;

        let got_b = download_f32(&y_b, gemm_len)?;
        let got_nb = download_f32(&y_nb, gemm_len)?;
        let want_b = ref_conv2d_nchw_f64(&x, &w, Some(&b), spec, VisionActivation::None);
        let want_nb = ref_conv2d_nchw_f64(&x, &w, None, spec, VisionActivation::None);
        assert_rel_l2_or_abs("conv2d_1x1_bf16_bias", &got_b, &want_b, 2e-2, 5e-2);
        assert_rel_l2_or_abs("conv2d_1x1_bf16_nobias", &got_nb, &want_nb, 2e-2, 5e-2);
        Ok(())
    }

    #[test]
    fn p_c13_vision_bf16_conv2d_3x3_odd_spatial_7x5_13x19_33x37() -> Result<()> {
        let fx = gpu();
        for &(h_in, w_in) in &[(7_usize, 5_usize), (13, 19), (33, 37)] {
            let spec = Conv2dSpec {
                batch: 1,
                c_in: 7,
                c_out: 11,
                h_in,
                w_in,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 1,
            };
            let (col_len, gemm_len) = spec.scratch_f32_lens()?;
            let x = det_f32(
                spec.batch * spec.c_in * h_in * w_in,
                8300 + h_in as u64,
                0.5,
            );
            let w = det_f32(spec.c_out * spec.c_in * 9, 8301 + w_in as u64, 0.25);
            let b = det_f32(spec.c_out, 8302, 0.15);

            let bx = upload_f32(&fx.dev, &x)?;
            let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
            let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;
            let col = fx.dev.alloc_buffer(col_len * 2, Placement::Device)?;
            let gemm = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;
            let y = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.conv2d_nchw_bf16_w(
                &mut cmd,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                y.view(),
                col.view(),
                gemm.view(),
                spec,
                VisionActivation::Silu,
            )?;
            cmd.commit_and_wait()?;

            let got = download_f32(&y, gemm_len)?;
            let want = ref_conv2d_nchw_f64(&x, &w, Some(&b), spec, VisionActivation::Silu);
            assert_rel_l2_or_abs(
                &format!("conv2d_3x3_bf16_{h_in}x{w_in}"),
                &got,
                &want,
                2e-2,
                6e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn p_c14_vision_bf16_conv2d_asymmetric_3x5_and_5x3_kernels() -> Result<()> {
        let fx = gpu();
        for spec in [
            Conv2dSpec {
                batch: 2,
                c_in: 5,
                c_out: 9,
                h_in: 11,
                w_in: 13,
                kh: 3,
                kw: 5,
                sh: 2,
                sw: 1,
                ph: 1,
                pw: 2,
            },
            Conv2dSpec {
                batch: 2,
                c_in: 5,
                c_out: 9,
                h_in: 13,
                w_in: 11,
                kh: 5,
                kw: 3,
                sh: 1,
                sw: 2,
                ph: 2,
                pw: 1,
            },
        ] {
            let (col_len, gemm_len) = spec.scratch_f32_lens()?;
            let x = det_f32(
                spec.batch * spec.c_in * spec.h_in * spec.w_in,
                8400 + spec.kh as u64,
                0.5,
            );
            let w = det_f32(
                spec.c_out * spec.c_in * spec.kh * spec.kw,
                8401 + spec.kw as u64,
                0.2,
            );
            let b = det_f32(spec.c_out, 8402, 0.1);
            let bx = upload_f32(&fx.dev, &x)?;
            let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
            let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;
            let col = fx.dev.alloc_buffer(col_len * 2, Placement::Device)?;
            let gemm = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;
            let y = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;

            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.conv2d_nchw_bf16_w(
                &mut cmd,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                y.view(),
                col.view(),
                gemm.view(),
                spec,
                VisionActivation::Relu,
            )?;
            cmd.commit_and_wait()?;

            let got = download_f32(&y, gemm_len)?;
            let want = ref_conv2d_nchw_f64(&x, &w, Some(&b), spec, VisionActivation::Relu);
            assert_rel_l2_or_abs(
                &format!("conv2d_asym_{}x{}", spec.kh, spec.kw),
                &got,
                &want,
                2.5e-2,
                6e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn p_c15_vision_bf16_conv2d_all_5_fused_activations() -> Result<()> {
        let fx = gpu();
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 9,
            c_out: 11,
            h_in: 7,
            w_in: 9,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x = det_f32(spec.batch * spec.c_in * spec.h_in * spec.w_in, 8501, 0.5);
        let w = det_f32(spec.c_out * spec.c_in * 9, 8502, 0.25);
        let b = det_f32(spec.c_out, 8503, 0.2);
        let bx = upload_f32(&fx.dev, &x)?;
        let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
        let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;
        let col = fx.dev.alloc_buffer(col_len * 2, Placement::Device)?;
        let gemm = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;

        for act in [
            VisionActivation::None,
            VisionActivation::Silu,
            VisionActivation::Relu,
            VisionActivation::Sigmoid,
            VisionActivation::Tanh,
        ] {
            let y = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.conv2d_nchw_bf16_w(
                &mut cmd,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                y.view(),
                col.view(),
                gemm.view(),
                spec,
                act,
            )?;
            cmd.commit_and_wait()?;
            let got = download_f32(&y, gemm_len)?;
            let want = ref_conv2d_nchw_f64(&x, &w, Some(&b), spec, act);
            assert_rel_l2_or_abs(&format!("conv2d_bf16_act_{act:?}"), &got, &want, 2e-2, 6e-2);
        }
        Ok(())
    }

    #[test]
    fn p_c16_vision_bf16_conv2d_strided_downsample_s2_and_s3_no_pad() -> Result<()> {
        let fx = gpu();
        for spec in [
            Conv2dSpec {
                batch: 2,
                c_in: 6,
                c_out: 10,
                h_in: 11,
                w_in: 13,
                kh: 4,
                kw: 4,
                sh: 2,
                sw: 2,
                ph: 1,
                pw: 1,
            },
            Conv2dSpec {
                batch: 2,
                c_in: 6,
                c_out: 10,
                h_in: 11,
                w_in: 13,
                kh: 3,
                kw: 3,
                sh: 3,
                sw: 3,
                ph: 0,
                pw: 0,
            },
        ] {
            let (col_len, gemm_len) = spec.scratch_f32_lens()?;
            let x = det_f32(
                spec.batch * spec.c_in * spec.h_in * spec.w_in,
                8600 + spec.sh as u64,
                0.5,
            );
            let w = det_f32(
                spec.c_out * spec.c_in * spec.kh * spec.kw,
                8601 + spec.sh as u64,
                0.2,
            );
            let bx = upload_f32(&fx.dev, &x)?;
            let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
            let col = fx.dev.alloc_buffer(col_len * 2, Placement::Device)?;
            let gemm = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;
            let y = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.conv2d_nchw_bf16_w(
                &mut cmd,
                bx.view(),
                bw.view(),
                None,
                y.view(),
                col.view(),
                gemm.view(),
                spec,
                VisionActivation::None,
            )?;
            cmd.commit_and_wait()?;
            let got = download_f32(&y, gemm_len)?;
            let want = ref_conv2d_nchw_f64(&x, &w, None, spec, VisionActivation::None);
            assert_rel_l2_or_abs(
                &format!("conv2d_stride{}", spec.sh),
                &got,
                &want,
                2e-2,
                6e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn p_c17_vision_bf16_conv2d_m1_single_pixel_output_gemv_path() -> Result<()> {
        let fx = gpu();
        // H_in=3, W_in=3, kh=3, kw=3, p=0 -> H_out=1, W_out=1, M=1 (routes into bf16_gemv!).
        let spec = Conv2dSpec {
            batch: 1,
            c_in: 13,
            c_out: 19,
            h_in: 3,
            w_in: 3,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 0,
            pw: 0,
        };
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x = det_f32(spec.c_in * 9, 8701, 0.6);
        let w = det_f32(spec.c_out * spec.c_in * 9, 8702, 0.25);
        let b = det_f32(spec.c_out, 8703, 0.2);
        let bx = upload_f32(&fx.dev, &x)?;
        let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
        let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;
        let col = fx.dev.alloc_buffer(col_len * 2, Placement::Device)?;
        let gemm = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;
        let y = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.conv2d_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bw.view(),
            Some(bb.view()),
            y.view(),
            col.view(),
            gemm.view(),
            spec,
            VisionActivation::Tanh,
        )?;
        cmd.commit_and_wait()?;
        let got = download_f32(&y, gemm_len)?;
        let want = ref_conv2d_nchw_f64(&x, &w, Some(&b), spec, VisionActivation::Tanh);
        assert_rel_l2_or_abs("conv2d_m1_gemv", &got, &want, 2e-2, 4e-2);
        Ok(())
    }

    #[test]
    fn p_c18_vision_bf16_conv2d_delta_kernel_spatial_shift_invariance() -> Result<()> {
        let fx = gpu();
        let (b, c, h, w) = (2_usize, 5_usize, 7_usize, 9_usize);
        let spec = Conv2dSpec {
            batch: b,
            c_in: c,
            c_out: c,
            h_in: h,
            w_in: w,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x = det_acts(b * c * h * w, 8801, 2.0, ActivationDType::Bf16);
        // Identity delta kernel (1 at center ky=1, kx=1 for co==ci)
        let mut w_id = vec![0.0_f32; c * c * 9];
        // Shifted delta kernel (1 at ky=0, kx=2 -> shifts image by (-1, +1) with zero border)
        let mut w_sh = vec![0.0_f32; c * c * 9];
        for ci in 0..c {
            w_id[((ci * c + ci) * 3 + 1) * 3 + 1] = 1.0;
            w_sh[(ci * c + ci) * 9 + 2] = 1.0;
        }
        let bx = upload_f32(&fx.dev, &x)?;
        let bw_id = fx.dev.device_buffer_from_slice(&encode_bf16(&w_id))?;
        let bw_sh = fx.dev.device_buffer_from_slice(&encode_bf16(&w_sh))?;
        let col = fx.dev.alloc_buffer(col_len * 2, Placement::Device)?;
        let gemm = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;
        let y_id = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;
        let y_sh = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.conv2d_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bw_id.view(),
            None,
            y_id.view(),
            col.view(),
            gemm.view(),
            spec,
            VisionActivation::None,
        )?;
        fx.vision.conv2d_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bw_sh.view(),
            None,
            y_sh.view(),
            col.view(),
            gemm.view(),
            spec,
            VisionActivation::None,
        )?;
        cmd.commit_and_wait()?;
        assert_eq!(
            download_f32(&y_id, gemm_len)?,
            x,
            "delta identity must equal x bit-exactly"
        );
        let got_sh = download_f32(&y_sh, gemm_len)?;
        for bi in 0..b {
            for ci in 0..c {
                for oh in 0..h {
                    for ow in 0..w {
                        let expected = if oh >= 1 && ow + 1 < w {
                            x[((bi * c + ci) * h + (oh - 1)) * w + (ow + 1)]
                        } else {
                            0.0
                        };
                        assert_eq!(got_sh[((bi * c + ci) * h + oh) * w + ow], expected);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p_c19_vision_bf16_conv2d_large_channels_bm64_nax_vs_fp32_parity() -> Result<()> {
        let fx = gpu();
        // M = 2 * 9 * 9 = 162 >= 64, N = 67 >= 64 -> triggers bf16_gemm_nax_bm64 / bm64!
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 33,
            c_out: 67,
            h_in: 9,
            w_in: 9,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x = det_f32(spec.batch * spec.c_in * spec.h_in * spec.w_in, 8901, 0.4);
        let w = det_f32(spec.c_out * spec.c_in * 9, 8902, 0.12);
        let b = det_f32(spec.c_out, 8903, 0.1);

        let bx = upload_f32(&fx.dev, &x)?;
        let bw_f32 = upload_f32(&fx.dev, &w)?;
        let bb_f32 = upload_f32(&fx.dev, &b)?;
        let bw_bf16 = fx.dev.device_buffer_from_slice(&encode_bf16(&w))?;
        let bb_bf16 = fx.dev.device_buffer_from_slice(&encode_bf16(&b))?;

        let col_f32 = fx.dev.alloc_buffer(col_len * 4, Placement::Device)?;
        let gemm_f32 = fx.dev.alloc_buffer(gemm_len * 4, Placement::Device)?;
        let y_f32 = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;
        let col_bf16 = fx.dev.alloc_buffer(col_len * 2, Placement::Device)?;
        let gemm_bf16 = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;
        let y_bf16 = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.conv2d_nchw_f32(
            &mut cmd,
            bx.view(),
            bw_f32.view(),
            Some(bb_f32.view()),
            y_f32.view(),
            col_f32.view(),
            gemm_f32.view(),
            spec,
            VisionActivation::Silu,
        )?;
        fx.vision.conv2d_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bw_bf16.view(),
            Some(bb_bf16.view()),
            y_bf16.view(),
            col_bf16.view(),
            gemm_bf16.view(),
            spec,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;

        let g_f32 = download_f32(&y_f32, gemm_len)?;
        let g_bf16 = download_f32(&y_bf16, gemm_len)?;
        assert_rel_l2_or_abs("conv2d_bm64_bf16_vs_f32", &g_bf16, &g_f32, 2e-2, 6e-2);
        Ok(())
    }

    #[test]
    fn p_c20_vision_bf16_conv2d_invalid_geometry_and_zero_cout_rejection() -> Result<()> {
        let fx = gpu();
        let dummy = fx.dev.alloc_zeroed_buffer(256, Placement::Device)?;
        let mut cmd = fx.dev.begin_batch()?;
        let base = Conv2dSpec {
            batch: 1,
            c_in: 4,
            c_out: 4,
            h_in: 4,
            w_in: 4,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        for bad in [
            Conv2dSpec { sh: 0, ..base },
            Conv2dSpec { kh: 0, ..base },
            Conv2dSpec {
                h_in: 1,
                ph: 0,
                kh: 3,
                ..base
            },
            Conv2dSpec { c_out: 0, ..base },
        ] {
            assert!(
                fx.vision
                    .conv2d_nchw_bf16_w(
                        &mut cmd,
                        dummy.view(),
                        dummy.view(),
                        None,
                        dummy.view(),
                        dummy.view(),
                        dummy.view(),
                        bad,
                        VisionActivation::None,
                    )
                    .is_err(),
                "conv2d_nchw_bf16_w must reject {bad:?}"
            );
        }
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn p_c21_vision_bf16_deform_im2col_zero_offset_equals_standard_im2col() -> Result<()> {
        let fx = gpu();
        let (b, c_in, h, w) = (2_usize, 5_usize, 7_usize, 9_usize);
        let spec = Conv2dSpec {
            batch: b,
            c_in,
            c_out: 1,
            h_in: h,
            w_in: w,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let col_len = b * h * w * c_in * 9;
        let x = det_f32(b * c_in * h * w, 9101, 2.0);
        let zero_off = vec![0.0_f32; b * 18 * h * w];
        let bx = upload_f32(&fx.dev, &x)?;
        let bo = upload_f32(&fx.dev, &zero_off)?;
        let col_std = fx.dev.alloc_buffer(col_len * 2, Placement::Host)?;
        let col_def = fx.dev.alloc_buffer(col_len * 2, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision
            .im2col_nchw_f32_to_bf16(&mut cmd, bx.view(), col_std.view(), spec)?;
        fx.vision.deform_im2col_3x3_f32_to_bf16(
            &mut cmd,
            bx.view(),
            bo.view(),
            col_def.view(),
            b,
            c_in,
            h,
            w,
        )?;
        cmd.commit_and_wait()?;
        assert_eq!(
            decode_bf16(col_def.as_bytes()?, col_len),
            decode_bf16(col_std.as_bytes()?, col_len),
            "zero-offset deform_im2col_3x3 must be bit-identical to standard 3x3 im2col"
        );
        Ok(())
    }

    #[test]
    fn p_c22_vision_bf16_deform_im2col_fractional_bilinear_ramp_exactness() -> Result<()> {
        let fx = gpu();
        // Linear ramp x(y, x) = 2*y + 3*x + 1: bilinear interpolation is algebraically exact
        // inside the interior [0, h-1] x [0, w-1]!
        let (b, c_in, h, w) = (1_usize, 2_usize, 7_usize, 7_usize);
        let mut x = vec![0.0_f32; b * c_in * h * w];
        for ci in 0..c_in {
            for y in 0..h {
                for xi in 0..w {
                    x[(ci * h + y) * w + xi] = (2 * y + 3 * xi + 1 + ci * 10) as f32;
                }
            }
        }
        // Set fractional offsets (dy=0.25, dx=0.75) on even k_pos and (dy=-0.3, dx=0.6) on odd
        // k_pos.
        let hw = h * w;
        let mut offset = vec![0.0_f32; 18 * hw];
        for oh in 0..h {
            for ow in 0..w {
                for k_pos in 0..9 {
                    let (dy, dx) = if k_pos % 2 == 0 {
                        (0.25_f32, 0.75_f32)
                    } else {
                        (-0.3_f32, 0.6_f32)
                    };
                    offset[(2 * k_pos) * hw + oh * w + ow] = dy;
                    offset[(2 * k_pos + 1) * hw + oh * w + ow] = dx;
                }
            }
        }
        let col_len = hw * c_in * 9;
        let bx = upload_f32(&fx.dev, &x)?;
        let bo = upload_f32(&fx.dev, &offset)?;
        let col = fx.dev.alloc_buffer(col_len * 2, Placement::Host)?;
        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.deform_im2col_3x3_f32_to_bf16(
            &mut cmd,
            bx.view(),
            bo.view(),
            col.view(),
            b,
            c_in,
            h,
            w,
        )?;
        cmd.commit_and_wait()?;
        let got = decode_bf16(col.as_bytes()?, col_len);

        let mut want = vec![0.0_f32; col_len];
        for oh in 0..h {
            for ow in 0..w {
                let row = oh * w + ow;
                for ci in 0..c_in {
                    for k_pos in 0..9 {
                        let ky = k_pos / 3;
                        let kx = k_pos % 3;
                        let dy = offset[(2 * k_pos) * hw + row];
                        let dx = offset[(2 * k_pos + 1) * hw + row];
                        let fy = (oh as isize + ky as isize - 1) as f32 + dy;
                        let fx_c = (ow as isize + kx as isize - 1) as f32 + dx;
                        let s = ref_bilinear_sample_f64(&x, 0, ci, c_in, h, w, fy, fx_c) as f32;
                        want[row * (c_in * 9) + ci * 9 + k_pos] = bf16::from_f32(s).to_f32();
                    }
                }
            }
        }
        assert_close("deform_im2col_ramp_bf16", &got, &want, 1e-2, 1e-2);
        Ok(())
    }

    #[test]
    fn p_c23_vision_bf16_deform_im2col_oob_negative_and_large_offset_zero_pad() -> Result<()> {
        let fx = gpu();
        let (b, c_in, h, w) = (1_usize, 2_usize, 5_usize, 5_usize);
        let hw = h * w;
        let x = vec![4.0_f32; c_in * hw];
        // Center pixel (oh=2, ow=2): test k_pos=4 (ky=1, kx=1 -> base fy=2, fx=2).
        let mut offset = vec![0.0_f32; 18 * hw];
        let center = 2 * w + 2;
        // k_pos=0: fy = 1 + (-10) = -9 (far negative OOB -> 0)
        offset[center] = -10.0;
        // k_pos=1: fy = 1 + (-2) = -1.0 (exact -1.0 boundary -> 0)
        offset[2 * hw + center] = -2.0;
        // k_pos=2: fy = 1 + 100 = 101 (large positive OOB -> 0)
        offset[4 * hw + center] = 100.0;
        // k_pos=3: fx = 1 + 4.0 = 5.0 (exact w boundary -> 0)
        offset[7 * hw + center] = 4.0;
        // k_pos=4: fy = 2 + (-2.5) = -0.5, fx = 2 + 0 = 2.0 -> 0.5 * 0 + 0.5 * 4.0 = 2.0!
        offset[8 * hw + center] = -2.5;
        // k_pos=5: fy = 2 + 0, fx = 3 + 1.5 = 4.5 (x0=4, x1=5 OOB) -> 0.5 * 4.0 + 0.5 * 0 = 2.0!
        offset[11 * hw + center] = 1.5;

        let col_len = hw * c_in * 9;
        let bx = upload_f32(&fx.dev, &x)?;
        let bo = upload_f32(&fx.dev, &offset)?;
        let col = fx.dev.alloc_buffer(col_len * 2, Placement::Host)?;
        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.deform_im2col_3x3_f32_to_bf16(
            &mut cmd,
            bx.view(),
            bo.view(),
            col.view(),
            b,
            c_in,
            h,
            w,
        )?;
        cmd.commit_and_wait()?;
        let got = decode_bf16(col.as_bytes()?, col_len);
        for ci in 0..c_in {
            let base = center * (c_in * 9) + ci * 9;
            assert_eq!(got[base], 0.0, "far negative OOB must be 0");
            assert_eq!(got[base + 1], 0.0, "exact -1.0 boundary must be 0");
            assert_eq!(got[base + 2], 0.0, "large positive OOB must be 0");
            assert_eq!(got[base + 3], 0.0, "exact w boundary must be 0");
            assert_eq!(
                got[base + 4],
                2.0,
                "fy=-0.5 half-border interpolation must equal 2.0"
            );
            assert_eq!(
                got[base + 5],
                2.0,
                "fx=w-0.5 half-border interpolation must equal 2.0"
            );
        }
        Ok(())
    }

    #[test]
    fn p_c24_vision_bf16_deform_conv2d_zero_offset_matches_conv2d_all_activations() -> Result<()> {
        let fx = gpu();
        let (b, c_in, c_out, h, w) = (2_usize, 5_usize, 7_usize, 7_usize, 9_usize);
        let spec = Conv2dSpec {
            batch: b,
            c_in,
            c_out,
            h_in: h,
            w_in: w,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x = det_f32(b * c_in * h * w, 9401, 0.6);
        let zero_off = vec![0.0_f32; b * 18 * h * w];
        let weight = det_f32(c_out * c_in * 9, 9402, 0.25);
        let bias = det_f32(c_out, 9403, 0.2);

        let bx = upload_f32(&fx.dev, &x)?;
        let bo = upload_f32(&fx.dev, &zero_off)?;
        let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&weight))?;
        let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&bias))?;
        let col = fx.dev.alloc_buffer(col_len * 2, Placement::Device)?;
        let gemm = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;

        for act in [
            VisionActivation::None,
            VisionActivation::Silu,
            VisionActivation::Relu,
            VisionActivation::Sigmoid,
            VisionActivation::Tanh,
        ] {
            let y_std = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;
            let y_def = fx.dev.alloc_buffer(gemm_len * 4, Placement::Host)?;
            let mut cmd = fx.dev.begin_batch()?;
            fx.vision.conv2d_nchw_bf16_w(
                &mut cmd,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                y_std.view(),
                col.view(),
                gemm.view(),
                spec,
                act,
            )?;
            fx.vision.deform_conv2d_3x3_nchw_bf16_w(
                &mut cmd,
                bx.view(),
                bo.view(),
                bw.view(),
                Some(bb.view()),
                y_def.view(),
                col.view(),
                gemm.view(),
                b,
                c_in,
                c_out,
                h,
                w,
                act,
            )?;
            cmd.commit_and_wait()?;
            let got_def = download_f32(&y_def, gemm_len)?;
            let got_std = download_f32(&y_std, gemm_len)?;
            if fx.vision.has_conv2d_implicit_nax() {
                // On Metal 4 NAX, `conv2d_nchw_bf16_w` runs the fused FP32-epilogue implicit-GEMM
                // kernel (no intermediate BF16 truncation), whereas `deform_conv2d_3x3_nchw_bf16_w`
                // materializes `gemm_bf16_scratch` before applying the activation.
                let max_diff = got_def
                    .iter()
                    .zip(&got_std)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff <= 1e-2,
                    "zero-offset deform_conv2d vs implicit-NAX conv2d max_diff={max_diff:.5} > \
                     1e-2 ({act:?})"
                );
            } else {
                assert_eq!(
                    got_def, got_std,
                    "zero-offset deform_conv2d must match conv2d bit-identically ({act:?})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p_c25_vision_bf16_deform_conv2d_integer_offset_spatial_translation() -> Result<()> {
        let fx = gpu();
        let (b, c_in, c_out, h, w) = (1_usize, 3_usize, 5_usize, 7_usize, 7_usize);
        let hw = h * w;
        let x = det_f32(b * c_in * hw, 9501, 0.7);
        let weight = det_f32(c_out * c_in * 9, 9502, 0.3);
        let bias = det_f32(c_out, 9503, 0.15);
        // Uniform integer offset (dy=+1, dx=-1) across all 9 taps.
        let mut offset = vec![0.0_f32; 18 * hw];
        for k_pos in 0..9 {
            for p in 0..hw {
                offset[(2 * k_pos) * hw + p] = 1.0;
                offset[(2 * k_pos + 1) * hw + p] = -1.0;
            }
        }
        let bx = upload_f32(&fx.dev, &x)?;
        let bo = upload_f32(&fx.dev, &offset)?;
        let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&weight))?;
        let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&bias))?;
        let col = fx.dev.alloc_buffer(hw * c_in * 9 * 2, Placement::Device)?;
        let gemm = fx.dev.alloc_buffer(hw * c_out * 2, Placement::Device)?;
        let y = fx.dev.alloc_buffer(hw * c_out * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.deform_conv2d_3x3_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bo.view(),
            bw.view(),
            Some(bb.view()),
            y.view(),
            col.view(),
            gemm.view(),
            b,
            c_in,
            c_out,
            h,
            w,
            VisionActivation::None,
        )?;
        cmd.commit_and_wait()?;
        let got = download_f32(&y, hw * c_out)?;
        let want = ref_deform_conv2d_3x3_f64(
            &x,
            &offset,
            &weight,
            Some(&bias),
            b,
            c_in,
            c_out,
            h,
            w,
            VisionActivation::None,
        );
        assert_rel_l2_or_abs("deform_conv2d_int_shift", &got, &want, 2e-2, 5e-2);
        Ok(())
    }

    #[test]
    fn p_c26_vision_bf16_deform_conv2d_odd_spatial_and_no_bias_vs_f32() -> Result<()> {
        let fx = gpu();
        let (b, c_in, c_out, h, w) = (2_usize, 7_usize, 13_usize, 7_usize, 11_usize);
        let hw = h * w;
        let x = det_f32(b * c_in * hw, 9601, 0.6);
        let offset = det_f32(b * 18 * hw, 9602, 2.5);
        let weight = det_f32(c_out * c_in * 9, 9603, 0.2);

        let bx = upload_f32(&fx.dev, &x)?;
        let bo = upload_f32(&fx.dev, &offset)?;
        let bw_f32 = upload_f32(&fx.dev, &weight)?;
        let bw_bf16 = fx.dev.device_buffer_from_slice(&encode_bf16(&weight))?;
        let col_f32 = fx
            .dev
            .alloc_buffer(b * hw * c_in * 9 * 4, Placement::Device)?;
        let gemm_f32 = fx.dev.alloc_buffer(b * hw * c_out * 4, Placement::Device)?;
        let col_bf16 = fx
            .dev
            .alloc_buffer(b * hw * c_in * 9 * 2, Placement::Device)?;
        let gemm_bf16 = fx.dev.alloc_buffer(b * hw * c_out * 2, Placement::Device)?;
        let y_f32 = fx.dev.alloc_buffer(b * c_out * hw * 4, Placement::Host)?;
        let y_bf16 = fx.dev.alloc_buffer(b * c_out * hw * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.deform_conv2d_3x3_nchw_f32(
            &mut cmd,
            bx.view(),
            bo.view(),
            bw_f32.view(),
            None,
            y_f32.view(),
            col_f32.view(),
            gemm_f32.view(),
            b,
            c_in,
            c_out,
            h,
            w,
        )?;
        fx.vision.deform_conv2d_3x3_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bo.view(),
            bw_bf16.view(),
            None,
            y_bf16.view(),
            col_bf16.view(),
            gemm_bf16.view(),
            b,
            c_in,
            c_out,
            h,
            w,
            VisionActivation::None,
        )?;
        cmd.commit_and_wait()?;
        let g_f32 = download_f32(&y_f32, b * c_out * hw)?;
        let g_bf16 = download_f32(&y_bf16, b * c_out * hw)?;
        let want = ref_deform_conv2d_3x3_f64(
            &x,
            &offset,
            &weight,
            None,
            b,
            c_in,
            c_out,
            h,
            w,
            VisionActivation::None,
        );
        assert_rel_l2_or_abs("deform_bf16_vs_f32", &g_bf16, &g_f32, 2e-2, 5e-2);
        assert_rel_l2_or_abs("deform_bf16_vs_f64", &g_bf16, &want, 2e-2, 5e-2);
        Ok(())
    }

    #[test]
    fn p_c27_vision_bf16_deform_conv2d_large_bm64_nax_path_with_silu() -> Result<()> {
        let fx = gpu();
        // M = 2 * 9 * 9 = 162 >= 64, N = 67 >= 64 -> triggers BM64 / NAX BF16 GEMM path!
        let (b, c_in, c_out, h, w) = (2_usize, 17_usize, 67_usize, 9_usize, 9_usize);
        let hw = h * w;
        let x = det_f32(b * c_in * hw, 9701, 0.5);
        let offset = det_f32(b * 18 * hw, 9702, 1.4);
        let weight = det_f32(c_out * c_in * 9, 9703, 0.15);
        let bias = det_f32(c_out, 9704, 0.1);

        let bx = upload_f32(&fx.dev, &x)?;
        let bo = upload_f32(&fx.dev, &offset)?;
        let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&weight))?;
        let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&bias))?;
        let col = fx
            .dev
            .alloc_buffer(b * hw * c_in * 9 * 2, Placement::Device)?;
        let gemm = fx.dev.alloc_buffer(b * hw * c_out * 2, Placement::Device)?;
        let y = fx.dev.alloc_buffer(b * c_out * hw * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.deform_conv2d_3x3_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bo.view(),
            bw.view(),
            Some(bb.view()),
            y.view(),
            col.view(),
            gemm.view(),
            b,
            c_in,
            c_out,
            h,
            w,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;
        let got = download_f32(&y, b * c_out * hw)?;
        let want = ref_deform_conv2d_3x3_f64(
            &x,
            &offset,
            &weight,
            Some(&bias),
            b,
            c_in,
            c_out,
            h,
            w,
            VisionActivation::Silu,
        );
        assert_rel_l2_or_abs("deform_bm64_silu", &got, &want, 2e-2, 6e-2);
        Ok(())
    }

    #[test]
    fn p_c28_vision_bf16_deform_conv2d_m1_1x1_spatial_gemv_path() -> Result<()> {
        let fx = gpu();
        // B=1, H=1, W=1 -> M=1 (routes into bf16_gemv!).
        let (b, c_in, c_out, h, w) = (1_usize, 9_usize, 13_usize, 1_usize, 1_usize);
        let x = det_f32(c_in, 9801, 1.0);
        let offset = det_f32(18, 9802, 0.8);
        let weight = det_f32(c_out * c_in * 9, 9803, 0.3);
        let bias = det_f32(c_out, 9804, 0.2);

        let bx = upload_f32(&fx.dev, &x)?;
        let bo = upload_f32(&fx.dev, &offset)?;
        let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&weight))?;
        let bb = fx.dev.device_buffer_from_slice(&encode_bf16(&bias))?;
        let col = fx.dev.alloc_buffer(c_in * 9 * 2, Placement::Device)?;
        let gemm = fx.dev.alloc_buffer(c_out * 2, Placement::Device)?;
        let y = fx.dev.alloc_buffer(c_out * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.deform_conv2d_3x3_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bo.view(),
            bw.view(),
            Some(bb.view()),
            y.view(),
            col.view(),
            gemm.view(),
            b,
            c_in,
            c_out,
            h,
            w,
            VisionActivation::Sigmoid,
        )?;
        cmd.commit_and_wait()?;
        let got = download_f32(&y, c_out)?;
        let want = ref_deform_conv2d_3x3_f64(
            &x,
            &offset,
            &weight,
            Some(&bias),
            b,
            c_in,
            c_out,
            h,
            w,
            VisionActivation::Sigmoid,
        );
        assert_rel_l2_or_abs("deform_1x1_gemv", &got, &want, 2e-2, 4e-2);
        Ok(())
    }

    #[test]
    fn p_c29_vision_bf16_deform_conv2d_batch_isolation_and_zero_cout_rejection() -> Result<()> {
        let fx = gpu();
        let (b, c_in, c_out, h, w) = (3_usize, 4_usize, 6_usize, 5_usize, 5_usize);
        let hw = h * w;
        // Identical input across batches, but batch 1 gets perturbed offsets while batches 0 and 2
        // keep identical offsets.
        let single_x = det_f32(c_in * hw, 9901, 0.7);
        let mut x = Vec::with_capacity(b * c_in * hw);
        for _ in 0..b {
            x.extend_from_slice(&single_x);
        }
        let off_base = det_f32(18 * hw, 9902, 1.2);
        let off_diff = det_f32(18 * hw, 9903, 1.2);
        let mut offset = Vec::with_capacity(b * 18 * hw);
        offset.extend_from_slice(&off_base);
        offset.extend_from_slice(&off_diff);
        offset.extend_from_slice(&off_base);
        let weight = det_f32(c_out * c_in * 9, 9904, 0.3);

        let bx = upload_f32(&fx.dev, &x)?;
        let bo = upload_f32(&fx.dev, &offset)?;
        let bw = fx.dev.device_buffer_from_slice(&encode_bf16(&weight))?;
        let col = fx
            .dev
            .alloc_buffer(b * hw * c_in * 9 * 2, Placement::Device)?;
        let gemm = fx.dev.alloc_buffer(b * hw * c_out * 2, Placement::Device)?;
        let y = fx.dev.alloc_buffer(b * c_out * hw * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.deform_conv2d_3x3_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bo.view(),
            bw.view(),
            None,
            y.view(),
            col.view(),
            gemm.view(),
            b,
            c_in,
            c_out,
            h,
            w,
            VisionActivation::None,
        )?;
        // c_out == 0 must be rejected by linear_bf16 inside deform_conv2d.
        assert!(
            fx.vision
                .deform_conv2d_3x3_nchw_bf16_w(
                    &mut cmd,
                    bx.view(),
                    bo.view(),
                    bw.view(),
                    None,
                    y.view(),
                    col.view(),
                    gemm.view(),
                    1,
                    c_in,
                    0,
                    h,
                    w,
                    VisionActivation::None,
                )
                .is_err()
        );
        cmd.commit_and_wait()?;

        let got = download_f32(&y, b * c_out * hw)?;
        let plane = c_out * hw;
        assert_eq!(
            &got[0..plane],
            &got[2 * plane..3 * plane],
            "identical batch items 0 and 2 must be bit-identical"
        );
        assert_ne!(
            &got[0..plane],
            &got[plane..2 * plane],
            "batch 1 with distinct offsets must differ"
        );
        Ok(())
    }

    #[test]
    fn p_c30_vision_bf16_e2e_deform_resnet_residual_block_and_head() -> Result<()> {
        let fx = gpu();
        // End-to-end single-batch BF16 vision residual block:
        // conv2d_nchw_bf16_w(3x3, SiLU) -> deform_conv2d_3x3_nchw_bf16_w(ReLU) ->
        // conv2d_nchw_bf16_w(1x1, None) -> add_scaled_f32(skip) -> linear_f32_bf16_w(head).
        let (b, c, h, w, num_classes) = (2_usize, 8_usize, 7_usize, 7_usize, 11_usize);
        let hw = h * w;
        let spec3 = Conv2dSpec {
            batch: b,
            c_in: c,
            c_out: c,
            h_in: h,
            w_in: w,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let spec1 = Conv2dSpec {
            kh: 1,
            kw: 1,
            ph: 0,
            pw: 0,
            ..spec3
        };
        let (col3_len, gemm_len) = spec3.scratch_f32_lens()?;

        let x = det_f32(b * c * hw, 10001, 0.5);
        let w1 = det_f32(c * c * 9, 10002, 0.2);
        let b1 = det_f32(c, 10003, 0.05);
        let off = det_f32(b * 18 * hw, 10004, 1.1);
        let w2 = det_f32(c * c * 9, 10005, 0.2);
        let b2 = det_f32(c, 10006, 0.05);
        let w3 = det_f32(c * c, 10007, 0.25);
        let b3 = det_f32(c, 10008, 0.05);
        let head_k = c * hw;
        let wh = det_f32(num_classes * head_k, 10009, 0.15);
        let bh = det_f32(num_classes, 10010, 0.1);

        let bx = upload_f32(&fx.dev, &x)?;
        let bw1 = fx.dev.device_buffer_from_slice(&encode_bf16(&w1))?;
        let bb1 = fx.dev.device_buffer_from_slice(&encode_bf16(&b1))?;
        let boff = upload_f32(&fx.dev, &off)?;
        let bw2 = fx.dev.device_buffer_from_slice(&encode_bf16(&w2))?;
        let bb2 = fx.dev.device_buffer_from_slice(&encode_bf16(&b2))?;
        let bw3 = fx.dev.device_buffer_from_slice(&encode_bf16(&w3))?;
        let bb3 = fx.dev.device_buffer_from_slice(&encode_bf16(&b3))?;
        let bwh = fx.dev.device_buffer_from_slice(&encode_bf16(&wh))?;
        let bbh = fx.dev.device_buffer_from_slice(&encode_bf16(&bh))?;

        let col_scr = fx.dev.alloc_buffer(col3_len * 2, Placement::Device)?;
        let gemm_scr = fx.dev.alloc_buffer(gemm_len * 2, Placement::Device)?;
        let h1 = fx.dev.alloc_buffer(b * c * hw * 4, Placement::Device)?;
        let h2 = fx.dev.alloc_buffer(b * c * hw * 4, Placement::Device)?;
        let h3 = fx.dev.alloc_buffer(b * c * hw * 4, Placement::Device)?;
        let res_out = fx.dev.alloc_buffer(b * c * hw * 4, Placement::Device)?;
        let lin_x_scr = fx.dev.alloc_buffer(b * head_k * 2, Placement::Device)?;
        let lin_y_scr = fx
            .dev
            .alloc_buffer(b * num_classes * 2, Placement::Device)?;
        let logits = fx.dev.alloc_buffer(b * num_classes * 4, Placement::Host)?;

        let mut cmd = fx.dev.begin_batch()?;
        fx.vision.conv2d_nchw_bf16_w(
            &mut cmd,
            bx.view(),
            bw1.view(),
            Some(bb1.view()),
            h1.view(),
            col_scr.view(),
            gemm_scr.view(),
            spec3,
            VisionActivation::Silu,
        )?;
        fx.vision.deform_conv2d_3x3_nchw_bf16_w(
            &mut cmd,
            h1.view(),
            boff.view(),
            bw2.view(),
            Some(bb2.view()),
            h2.view(),
            col_scr.view(),
            gemm_scr.view(),
            b,
            c,
            c,
            h,
            w,
            VisionActivation::Relu,
        )?;
        fx.vision.conv2d_nchw_bf16_w(
            &mut cmd,
            h2.view(),
            bw3.view(),
            Some(bb3.view()),
            h3.view(),
            col_scr.view(),
            gemm_scr.view(),
            spec1,
            VisionActivation::None,
        )?;
        fx.vision.add_scaled_f32(
            &mut cmd,
            bx.view(),
            h3.view(),
            res_out.view(),
            b * c * hw,
            1.0,
            1.0,
        )?;
        fx.vision.linear_f32_bf16_w(
            &mut cmd,
            res_out.view(),
            bwh.view(),
            Some(bbh.view()),
            logits.view(),
            lin_x_scr.view(),
            lin_y_scr.view(),
            b,
            head_k,
            num_classes,
        )?;
        cmd.commit_and_wait()?;

        let got = download_f32(&logits, b * num_classes)?;

        // Compute exact FP64 CPU reference through all 5 stages!
        let ref1 = ref_conv2d_nchw_f64(&x, &w1, Some(&b1), spec3, VisionActivation::Silu);
        let ref2 = ref_deform_conv2d_3x3_f64(
            &ref1,
            &off,
            &w2,
            Some(&b2),
            b,
            c,
            c,
            h,
            w,
            VisionActivation::Relu,
        );
        let ref3 = ref_conv2d_nchw_f64(&ref2, &w3, Some(&b3), spec1, VisionActivation::None);
        let ref_res: Vec<f32> = x.iter().zip(&ref3).map(|(&a, &r)| a + r).collect();
        let wh64: Vec<f64> = wh.iter().map(|&v| f64::from(v)).collect();
        let ref_nb = ref_matmul_nt_f64(&ref_res, &wh64, None, b, num_classes, head_k);
        let want: Vec<f32> = ref_nb
            .iter()
            .enumerate()
            .map(|(i, &u)| (f64::from(u) + f64::from(bh[i % num_classes])) as f32)
            .collect();
        assert_rel_l2_or_abs("vision_bf16_e2e_resnet", &got, &want, 3e-2, 7e-2);
        Ok(())
    }
}
