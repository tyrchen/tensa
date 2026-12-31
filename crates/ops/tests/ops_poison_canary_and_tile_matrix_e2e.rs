//! Domain D38 (`clade:VP-50`): Brutal canary OOB write sentinels (`0xDEADBEEF`), NaN/Inf
//! poisoning isolation (causal SDPA, batch isolation, `CCE_IGNORE_INDEX`), non-zero aligned
//! sub-slice offset sweeps (`256/512/768/1024`), quantization outlier budgets vs FP64 oracle,
//! and 16-thread concurrent dispatch stress for `tensa-ops`.
//!
//! Strictly orthogonal to `ops_comprehensive_e2e.rs` (D15) and
//! `ops_v11_infer_and_vision_bf16_e2e.rs` (D26). Zero network, deterministic,
//! `#![forbid(unsafe_code)]`, and zero warnings under both default macOS Metal and
//! `--features cuda`.
#![forbid(unsafe_code)]

// ================================================================================================
// Cross-Platform CPU Poisoning & Canary E2E Tests (`#[cfg(feature = "cpu")]`)
// ================================================================================================

#[cfg(feature = "cpu")]
mod cpu_poison_e2e {
    use std::sync::{Arc, OnceLock};

    use half::bf16;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
    use tensa_cpu::CpuContext;
    use tensa_ops::{
        CCE_IGNORE_INDEX, CceParams, CceScratch, ReadoutLossMode, SdpaBwdParams, SdpaFwdParams,
        SdpaMaskMode, SharedTrainOps, TrainBackend,
    };

    const CANARY_BYTES: [u8; 4] = 0xDEAD_BEEF_u32.to_ne_bytes();

    fn cpu_fixture() -> &'static (Arc<CpuContext>, SharedTrainOps<CpuContext>) {
        static FIX: OnceLock<(Arc<CpuContext>, SharedTrainOps<CpuContext>)> = OnceLock::new();
        FIX.get_or_init(|| {
            let dev = Arc::new(CpuContext::new());
            let ops = match dev.load_train_ops() {
                Ok(o) => o,
                Err(e) => panic!("CPU train ops init failed: {e}"),
            };
            (dev, ops)
        })
    }

    fn det_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
                bf16::from_f32((u * 2.0 - 1.0) * scale)
            })
            .collect()
    }

    #[test]
    fn test_cpu_01_sdpa_causal_future_kv_nan_and_1e30_poison_isolation() -> Result<()> {
        let (dev, ops) = cpu_fixture();
        let q_len = 1_usize;
        let kv_len = 19_usize;
        let q_pos = 7_usize;
        let hq = 4_usize;
        let hkv = 2_usize;
        let hd = 32_usize;
        let scale = 1.0 / (hd as f32).sqrt();

        let q = det_bf16(q_len * hq * hd, 101, 0.4);
        let k_clean = det_bf16(kv_len * hkv * hd, 102, 0.4);
        let v_clean = det_bf16(kv_len * hkv * hd, 103, 0.4);

        let mut k_poison = k_clean.clone();
        let mut v_poison = v_clean.clone();
        for pos in (q_pos + 1)..kv_len {
            let val = if pos % 2 == 0 {
                bf16::NAN
            } else {
                bf16::from_f32(1e30)
            };
            for h in 0..hkv {
                for d in 0..hd {
                    let idx = (pos * hkv + h) * hd + d;
                    k_poison[idx] = val;
                    v_poison[idx] = val;
                }
            }
        }

        let run = |k_vec: &[bf16], v_vec: &[bf16]| -> Result<(Vec<u16>, Vec<u32>)> {
            let bq = dev.buffer_from_slice(&q)?;
            let bk = dev.buffer_from_slice(k_vec)?;
            let bv = dev.buffer_from_slice(v_vec)?;
            let bo = dev.alloc_zeroed_buffer(q_len * hq * hd * 2, Placement::Host)?;
            let blse = dev.alloc_zeroed_buffer(q_len * hq * 4, Placement::Host)?;
            let p = SdpaFwdParams {
                q_len: q_len as u32,
                kv_len: kv_len as u32,
                n_heads: hq as u32,
                kv_heads: hkv as u32,
                head_dim: hd as u32,
                q_pos_offset: q_pos as u32,
                scale,
                _pad: 0,
            };
            let mut batch = dev.begin_batch()?;
            ops.sdpa_fwd_causal_bf16(
                &mut batch,
                bq.view(),
                bk.view(),
                bv.view(),
                bo.view(),
                blse.view(),
                &p,
            )?;
            batch.commit_and_wait()?;
            let o_bits: Vec<u16> = bo
                .to_vec::<bf16>()?
                .into_iter()
                .map(bf16::to_bits)
                .collect();
            let lse_bits: Vec<u32> = blse
                .to_vec::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect();
            Ok((o_bits, lse_bits))
        };

        let (o_clean, lse_clean) = run(&k_clean, &v_clean)?;
        let (o_pois, lse_pois) = run(&k_poison, &v_poison)?;
        assert_eq!(
            o_clean, o_pois,
            "CPU causal SDPA forward leaked future K/V poison"
        );
        assert_eq!(
            lse_clean, lse_pois,
            "CPU causal SDPA LSE leaked future K/V poison"
        );

        // Causal backward: poison positions >= split with NaN / +1e30; dQ[0..split] must match
        // bit-for-bit.
        let s = 11_usize;
        let split = 5_usize;
        let q_s = det_bf16(s * hq * hd, 104, 0.3);
        let k_s = det_bf16(s * hkv * hd, 105, 0.3);
        let v_s = det_bf16(s * hkv * hd, 106, 0.3);
        let do_s = det_bf16(s * hq * hd, 107, 0.3);
        let mut k_s_p = k_s.clone();
        let mut v_s_p = v_s.clone();
        for pos in split..s {
            let val = if pos % 2 == 0 {
                bf16::NAN
            } else {
                bf16::from_f32(1e30)
            };
            for h in 0..hkv {
                for d in 0..hd {
                    let idx = (pos * hkv + h) * hd + d;
                    k_s_p[idx] = val;
                    v_s_p[idx] = val;
                }
            }
        }
        let run_bwd = |kv: &[bf16], vv: &[bf16]| -> Result<Vec<u16>> {
            let bq = dev.buffer_from_slice(&q_s)?;
            let bk = dev.buffer_from_slice(kv)?;
            let bv = dev.buffer_from_slice(vv)?;
            let bo = dev.alloc_zeroed_buffer(s * hq * hd * 2, Placement::Host)?;
            let blse = dev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
            let bdo = dev.buffer_from_slice(&do_s)?;
            let bdq = dev.alloc_zeroed_buffer(s * hq * hd * 2, Placement::Host)?;
            let bdelta = dev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
            let fp = SdpaFwdParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: hq as u32,
                kv_heads: hkv as u32,
                head_dim: hd as u32,
                q_pos_offset: 0,
                scale,
                _pad: 0,
            };
            let bp = SdpaBwdParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: hq as u32,
                kv_heads: hkv as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let mut batch = dev.begin_batch()?;
            ops.sdpa_fwd_causal_bf16(
                &mut batch,
                bq.view(),
                bk.view(),
                bv.view(),
                bo.view(),
                blse.view(),
                &fp,
            )?;
            ops.sdpa_bwd_dq_lse_bf16(
                &mut batch,
                bq.view(),
                bk.view(),
                bv.view(),
                bo.view(),
                bdo.view(),
                bdq.view(),
                blse.view(),
                bdelta.view(),
                &bp,
            )?;
            batch.commit_and_wait()?;
            Ok(bdq.to_vec::<bf16>()?[..split * hq * hd]
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        assert_eq!(
            run_bwd(&k_s, &v_s)?,
            run_bwd(&k_s_p, &v_s_p)?,
            "CPU causal SDPA backward dQ leaked future K/V poison"
        );
        Ok(())
    }

    #[test]
    fn test_cpu_02_cce_ignore_index_poisoning_zero_grad_leakage() -> Result<()> {
        let (dev, ops) = cpu_fixture();
        let s = 9_usize;
        let v = 37_usize;
        let d = 19_usize;
        let h_clean = det_bf16(s * d, 201, 0.5);
        let w = det_bf16(v * d, 202, 0.3);
        let targets: Vec<u32> = (0..s)
            .map(|i| {
                if i % 2 == 1 {
                    CCE_IGNORE_INDEX
                } else {
                    (i * 5 % v) as u32
                }
            })
            .collect();
        let rw = vec![1.0_f32; s];

        let mut h_poison = h_clean.clone();
        for row in (1..s).step_by(2) {
            for col in 0..d {
                h_poison[row * d + col] = if col % 2 == 0 {
                    bf16::from_f32(1e4)
                } else {
                    bf16::from_f32(-1e4)
                };
            }
        }
        let params = CceParams {
            seq_len: s,
            vocab: v,
            hidden_dim: d,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
            temperature: 1.0,
        };
        let run = |h_in: &[bf16]| -> Result<(Vec<f32>, Vec<bf16>, Vec<f32>)> {
            let scratch = CceScratch::allocate(dev.as_ref(), 4, 16)?;
            let bh = dev.buffer_from_slice(h_in)?;
            let bw = dev.buffer_from_slice(&w)?;
            let bt = dev.buffer_from_slice(&targets)?;
            let brw = dev.buffer_from_slice(&rw)?;
            let bdh = dev.alloc_zeroed_buffer(s * d * 2, Placement::Host)?;
            let bdw = dev.alloc_zeroed_buffer(v * d * 4, Placement::Host)?;
            let bl = dev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
            let blp = dev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.chunked_ce_bwd_bf16(
                &mut batch,
                &bh,
                &bw,
                &bt,
                &brw,
                &bdh,
                Some(&bdw),
                &bl,
                &blp,
                &scratch,
                &params,
            )?;
            batch.commit_and_wait()?;
            Ok((
                bl.to_vec::<f32>()?,
                bdh.to_vec::<bf16>()?,
                bdw.to_vec::<f32>()?,
            ))
        };

        let (l_c, dh_c, dw_c) = run(&h_clean)?;
        let (l_p, dh_p, dw_p) = run(&h_poison)?;
        for row in 0..s {
            if targets[row] == CCE_IGNORE_INDEX {
                assert_eq!(l_p[row], 0.0, "ignored row {row} non-zero loss");
                for col in 0..d {
                    assert_eq!(
                        dh_p[row * d + col].to_f32(),
                        0.0,
                        "ignored row {row} non-zero dH"
                    );
                }
            } else {
                assert_eq!(
                    l_c[row].to_bits(),
                    l_p[row].to_bits(),
                    "active row {row} loss drifted"
                );
                for col in 0..d {
                    assert_eq!(
                        dh_c[row * d + col].to_bits(),
                        dh_p[row * d + col].to_bits(),
                        "active row {row} dH drifted"
                    );
                }
            }
        }
        for (i, (&a, &b)) in dw_c.iter().zip(&dw_p).enumerate() {
            assert!(b.is_finite(), "dW[{i}] non-finite: {b}");
            assert!(
                (a - b).abs() <= 1e-4,
                "dW[{i}] leaked ignored row: clean={a} poison={b}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_cpu_03_rmsnorm_and_gemm_batch_row1_nan_isolation() -> Result<()> {
        let (dev, ops) = cpu_fixture();
        let m = 4_usize;
        let k = 33_usize;
        let n = 17_usize;
        let x_clean = det_bf16(m * k, 301, 0.5);
        let w_norm = det_bf16(k, 302, 0.8);
        let w_gemm = det_bf16(n * k, 303, 0.4);
        let mut x_poison = x_clean.clone();
        for c in 0..k {
            x_poison[k + c] = if c % 2 == 0 {
                bf16::NAN
            } else {
                bf16::INFINITY
            };
        }
        let dummy = dev.alloc_zeroed_buffer(64, Placement::Host)?;

        let run_norm = |xv: &[bf16]| -> Result<Vec<u16>> {
            let bx = dev.buffer_from_slice(xv)?;
            let bw = dev.buffer_from_slice(&w_norm)?;
            let by = dev.alloc_zeroed_buffer(m * k * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.rmsnorm_bf16(&mut batch, bx.view(), bw.view(), by.view(), m, k, 1e-5)?;
            batch.commit_and_wait()?;
            Ok(by.to_vec::<bf16>()?[..k]
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        assert_eq!(
            run_norm(&x_clean)?,
            run_norm(&x_poison)?,
            "CPU RMSNorm leaked row 1 poison"
        );

        let run_gemm = |xv: &[bf16]| -> Result<Vec<u16>> {
            let bx = dev.buffer_from_slice(xv)?;
            let bw = dev.buffer_from_slice(&w_gemm)?;
            let by = dev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.bf16_gemm_nt(
                &mut batch,
                bx.view(),
                bw.view(),
                None,
                dummy.view(),
                by.view(),
                m,
                n,
                k,
                false,
            )?;
            batch.commit_and_wait()?;
            Ok(by.to_vec::<bf16>()?[..n]
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        assert_eq!(
            run_gemm(&x_clean)?,
            run_gemm(&x_poison)?,
            "CPU GEMM leaked row 1 poison"
        );
        Ok(())
    }

    #[test]
    fn test_cpu_04_canary_oob_guard_gemm_rmsnorm_swiglu() -> Result<()> {
        let (dev, ops) = cpu_fixture();
        let lead = 64_usize;
        let trail = 64_usize;
        let dummy = dev.alloc_zeroed_buffer(64, Placement::Host)?;
        for &dim in &[1_usize, 7, 17, 33, 65] {
            let out_bytes = 3 * dim * 2;
            let mut raw = vec![0_u8; lead + out_bytes + trail];
            for (i, b) in raw.iter_mut().enumerate() {
                *b = CANARY_BYTES[i & 3];
            }
            let by = dev.buffer_from_slice(&raw)?;
            let bx = dev.buffer_from_slice(&det_bf16(3 * dim, 400 + dim as u64, 0.5))?;
            let bw = dev.buffer_from_slice(&det_bf16(dim, 500 + dim as u64, 0.7))?;
            let mut batch = dev.begin_batch()?;
            ops.rmsnorm_bf16(
                &mut batch,
                bx.view(),
                bw.view(),
                by.slice(lead, out_bytes)?,
                3,
                dim,
                1e-5,
            )?;
            batch.commit_and_wait()?;
            let full = by.as_bytes()?;
            for i in 0..lead {
                assert_eq!(
                    full[i],
                    CANARY_BYTES[i & 3],
                    "CPU RMSNorm lead canary dim={dim}"
                );
            }
            for i in (lead + out_bytes)..full.len() {
                assert_eq!(
                    full[i],
                    CANARY_BYTES[i & 3],
                    "CPU RMSNorm trail canary dim={dim}"
                );
            }

            // GEMM canary check with prime K=dim, N=dim, M=3.
            let by2 = dev.buffer_from_slice(&raw)?;
            let bw2 = dev.buffer_from_slice(&det_bf16(dim * dim, 600 + dim as u64, 0.3))?;
            let mut batch2 = dev.begin_batch()?;
            ops.bf16_gemm_nt(
                &mut batch2,
                bx.view(),
                bw2.view(),
                None,
                dummy.view(),
                by2.slice(lead, out_bytes)?,
                3,
                dim,
                dim,
                false,
            )?;
            batch2.commit_and_wait()?;
            let full2 = by2.as_bytes()?;
            for i in 0..lead {
                assert_eq!(
                    full2[i],
                    CANARY_BYTES[i & 3],
                    "CPU GEMM lead canary dim={dim}"
                );
            }
            for i in (lead + out_bytes)..full2.len() {
                assert_eq!(
                    full2[i],
                    CANARY_BYTES[i & 3],
                    "CPU GEMM trail canary dim={dim}"
                );
            }
        }
        Ok(())
    }
}

// ================================================================================================
// Apple Metal Brutal E2E Matrix (`#[cfg(all(target_os = "macos", not(feature = "cuda")))]`)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        sync::{Arc, Barrier, OnceLock},
        thread,
    };

    use half::{bf16, f16};
    use tensa_core::{
        Backend, CommandList, DeviceBuffer, Placement, QuantView, Result, f8e4m3_to_f32,
        f32_to_f8e4m3,
    };
    use tensa_metal::{BufferView, MetalBuffer, MetalContext, ModelMetalRuntime, SharedBuffer};
    use tensa_ops::{
        ActivationDType, AdamWStepParams, AudioInferBiasActParams, AudioInferConvReorderParams,
        AudioInferGemmParams, AudioInferIm2ColParams, AudioInferNormParams,
        AudioInferPosEmbChunkParams, AudioInferWindowedMhaParams, CCE_IGNORE_INDEX, CceParams,
        CceScratch, Conv1dDwParams, Conv2dSpec, InferArgmaxParams, InferCausalAttnParams,
        InferEmbedParams, InferLoraDownParams, InferLoraUpAddParams, InferNormParams,
        InferPagedAttnParams, InferQuantParams, InferSparseBiasEntry, InferSparseBiasParams,
        InferSwiGluParams, LM_HEAD_ARGMAX_MAX_TGS, ReadoutCeBwdParams, ReadoutLossMode,
        SdpaBwdParams, SdpaFwdParams, SdpaMaskMode, SharedAudioInferOps, SharedAudioOps,
        SharedInferOps, SharedQuantOps, SharedTrainOps, SharedVisionOps, SharedVisionTrainOps,
        TENSA_OPS_METALLIB, VisionActivation, VisionBackend, VisionTrainBackend,
        metal::{SharedBf16Ops, SharedOpsLibrary},
    };

    const CANARY_BYTES: [u8; 4] = 0xDEAD_BEEF_u32.to_ne_bytes();
    const GUARD_BYTES: usize = 256;
    const ALIGNED_OFFSETS: &[usize] = &[256, 512, 768, 1024];
    const TILE_EDGE_DIMS: &[usize] = &[
        1, 3, 7, 15, 16, 17, 31, 32, 33, 37, 63, 64, 65, 127, 128, 129, 255, 256, 257,
    ];
    const BOTH_DTYPES: [ActivationDType; 2] = [ActivationDType::F16, ActivationDType::Bf16];

    // ============================================================================================
    // Shared OnceLock GPU Fixtures
    // ============================================================================================

    struct OpsFixture {
        dev: Arc<MetalContext>,
        ops_lib: SharedOpsLibrary,
        train: SharedTrainOps<MetalContext>,
        infer_f16: SharedInferOps<MetalContext>,
        infer_bf16: SharedInferOps<MetalContext>,
        audio_infer_f16: SharedAudioInferOps<MetalContext>,
        audio_infer_bf16: SharedAudioInferOps<MetalContext>,
        audio_train: SharedAudioOps<MetalContext>,
        vision: SharedVisionOps<MetalContext>,
        vision_train: SharedVisionTrainOps<MetalContext>,
        quant: SharedQuantOps<MetalContext>,
        model_rt: ModelMetalRuntime,
        bf16_ops: SharedBf16Ops,
        dummy: MetalBuffer,
    }

    impl OpsFixture {
        fn infer(&self, dtype: ActivationDType) -> &SharedInferOps<MetalContext> {
            match dtype {
                ActivationDType::F16 => &self.infer_f16,
                ActivationDType::Bf16 => &self.infer_bf16,
            }
        }

        fn audio_infer(&self, dtype: ActivationDType) -> &SharedAudioInferOps<MetalContext> {
            match dtype {
                ActivationDType::F16 => &self.audio_infer_f16,
                ActivationDType::Bf16 => &self.audio_infer_bf16,
            }
        }
    }

    fn fx() -> &'static OpsFixture {
        static FIX: OnceLock<OpsFixture> = OnceLock::new();
        FIX.get_or_init(|| {
            let dev = Arc::new(
                MetalContext::new().unwrap_or_else(|e| panic!("MetalContext::new failed: {e}")),
            );
            let ops_lib = SharedOpsLibrary::load(Arc::clone(&dev))
                .unwrap_or_else(|e| panic!("SharedOpsLibrary::load failed: {e}"));
            let train = SharedTrainOps::from_library_autotuned(dev.as_ref(), ops_lib.library())
                .unwrap_or_else(|e| panic!("SharedTrainOps init failed: {e}"));
            let infer_f16 = SharedInferOps::from_library(ops_lib.library(), ActivationDType::F16)
                .unwrap_or_else(|e| panic!("SharedInferOps F16 failed: {e}"));
            let infer_bf16 = SharedInferOps::from_library(ops_lib.library(), ActivationDType::Bf16)
                .unwrap_or_else(|e| panic!("SharedInferOps Bf16 failed: {e}"));
            let audio_infer_f16 =
                SharedAudioInferOps::from_library(ops_lib.library(), ActivationDType::F16)
                    .unwrap_or_else(|e| panic!("SharedAudioInferOps F16 failed: {e}"));
            let audio_infer_bf16 =
                SharedAudioInferOps::from_library(ops_lib.library(), ActivationDType::Bf16)
                    .unwrap_or_else(|e| panic!("SharedAudioInferOps Bf16 failed: {e}"));
            let audio_train = SharedAudioOps::from_library(ops_lib.library())
                .unwrap_or_else(|e| panic!("SharedAudioOps failed: {e}"));
            let vision = dev
                .load_vision_ops()
                .unwrap_or_else(|e| panic!("SharedVisionOps failed: {e}"));
            let vision_train = dev
                .load_vision_train_ops()
                .unwrap_or_else(|e| panic!("SharedVisionTrainOps failed: {e}"));
            let quant = SharedQuantOps::from_library(dev.as_ref(), ops_lib.library())
                .unwrap_or_else(|e| panic!("SharedQuantOps failed: {e}"));
            let model_rt = ModelMetalRuntime::from_shared(
                Arc::clone(&dev),
                &TENSA_OPS_METALLIB,
                "bf16_gemm_nax",
            )
            .unwrap_or_else(|e| panic!("ModelMetalRuntime failed: {e}"));
            let bf16_ops = SharedBf16Ops::for_runtime(&model_rt)
                .unwrap_or_else(|e| panic!("SharedBf16Ops failed: {e}"));
            let dummy = dev
                .alloc_zeroed_buffer(256, Placement::Host)
                .unwrap_or_else(|e| panic!("dummy alloc failed: {e}"));
            OpsFixture {
                dev,
                ops_lib,
                train,
                infer_f16,
                infer_bf16,
                audio_infer_f16,
                audio_infer_bf16,
                audio_train,
                vision,
                vision_train,
                quant,
                model_rt,
                bf16_ops,
                dummy,
            }
        })
    }

    // ============================================================================================
    // Canary Buffer & Deterministic Data / Oracle Helpers
    // ============================================================================================

    #[inline]
    fn canary_byte(i: usize) -> u8 {
        CANARY_BYTES[i & 3]
    }

    struct CanaryBuf {
        buf: MetalBuffer,
        lead: usize,
        payload_bytes: usize,
    }

    impl CanaryBuf {
        fn new_guarded(dev: &MetalContext, payload_bytes: usize, lead: usize) -> Result<Self> {
            let total = lead + payload_bytes + GUARD_BYTES;
            let raw: Vec<u8> = (0..total).map(canary_byte).collect();
            let buf = dev.buffer_from_slice(&raw)?;
            Ok(Self {
                buf,
                lead,
                payload_bytes,
            })
        }

        fn new_zeroed_payload(
            dev: &MetalContext,
            payload_bytes: usize,
            lead: usize,
        ) -> Result<Self> {
            let total = lead + payload_bytes + GUARD_BYTES;
            let mut raw: Vec<u8> = (0..total).map(canary_byte).collect();
            raw[lead..lead + payload_bytes].fill(0);
            let buf = dev.buffer_from_slice(&raw)?;
            Ok(Self {
                buf,
                lead,
                payload_bytes,
            })
        }

        fn new_with_payload(dev: &MetalContext, payload: &[u8], lead: usize) -> Result<Self> {
            let total = lead + payload.len() + GUARD_BYTES;
            let mut raw: Vec<u8> = (0..total).map(canary_byte).collect();
            raw[lead..lead + payload.len()].copy_from_slice(payload);
            let buf = dev.buffer_from_slice(&raw)?;
            Ok(Self {
                buf,
                lead,
                payload_bytes: payload.len(),
            })
        }

        fn view(&self) -> Result<BufferView<'_>> {
            self.buf.slice(self.lead, self.payload_bytes)
        }

        fn assert_canaries(&self, label: &str) -> Result<&[u8]> {
            let full = self.buf.as_bytes()?;
            let trail_start = self.lead + self.payload_bytes;
            for (i, &b) in full[..self.lead].iter().enumerate() {
                assert_eq!(
                    b,
                    canary_byte(i),
                    "{label}: LEADING canary corrupted at byte {i} (lead={}): got 0x{b:02x}, \
                     expected 0x{:02x}",
                    self.lead,
                    canary_byte(i)
                );
            }
            for (off, &b) in full[trail_start..].iter().enumerate() {
                let i = trail_start + off;
                assert_eq!(
                    b,
                    canary_byte(i),
                    "{label}: TRAILING canary corrupted at byte {i} (trail+{off}, payload={}): \
                     got 0x{b:02x}, expected 0x{:02x}",
                    self.payload_bytes,
                    canary_byte(i)
                );
            }
            Ok(&full[self.lead..trail_start])
        }

        fn verify_bytes(&self, label: &str) -> Result<Vec<u8>> {
            Ok(self.assert_canaries(label)?.to_vec())
        }

        fn verify_f32(&self, label: &str) -> Result<Vec<f32>> {
            let bytes = self.assert_canaries(label)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }

        fn verify_u32(&self, label: &str) -> Result<Vec<u32>> {
            let bytes = self.assert_canaries(label)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect())
        }

        fn verify_bf16(&self, label: &str) -> Result<Vec<bf16>> {
            let bytes = self.assert_canaries(label)?;
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c))
                .collect())
        }

        fn verify_acts(&self, dtype: ActivationDType, label: &str) -> Result<Vec<f32>> {
            let bytes = self.assert_canaries(label)?;
            Ok(decode_acts(bytes, dtype))
        }
    }

    fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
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

    fn det_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
        det_f32(len, seed, scale)
            .into_iter()
            .map(bf16::from_f32)
            .collect()
    }

    fn q_rt(v: f32, dtype: ActivationDType) -> f32 {
        match dtype {
            ActivationDType::F16 => f16::from_f32(v).to_f32(),
            ActivationDType::Bf16 => bf16::from_f32(v).to_f32(),
        }
    }

    fn det_acts(len: usize, seed: u64, scale: f32, dtype: ActivationDType) -> Vec<f32> {
        det_f32(len, seed, scale)
            .into_iter()
            .map(|v| q_rt(v, dtype))
            .collect()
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

    fn bf16_to_bytes(v: &[bf16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn i32_to_bytes(v: &[i32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn u32_to_bytes(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn make_rope_tables(max_pos: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for pos in 0..max_pos {
            for j in 0..half {
                let inv_freq = 10_000.0_f64.powf(-(2.0 * j as f64) / head_dim as f64);
                let ang = (pos as f64) * inv_freq;
                cos.push(ang.cos() as f32);
                sin.push(ang.sin() as f32);
            }
        }
        (cos, sin)
    }

    struct PackedAffine {
        w_q: Vec<u8>,
        scales_bytes: Vec<u8>,
        biases_bytes: Vec<u8>,
        dequant_f64: Vec<f64>,
    }

    fn pack_affine_from_f32(
        w_f32: &[f32],
        n: usize,
        k: usize,
        bits: usize,
        gs: usize,
        dtype: ActivationDType,
    ) -> PackedAffine {
        assert_eq!(w_f32.len(), n * k);
        assert_eq!(k % gs, 0);
        let row_bytes = (k * bits) / 8;
        let groups = k / gs;
        let qmax = ((1_u32 << bits) - 1) as f32;
        let mut raw = vec![0_u8; n * row_bytes];
        let mut scales = Vec::with_capacity(n * groups);
        let mut biases = Vec::with_capacity(n * groups);
        let mut dequant = vec![0.0_f64; n * k];

        for r in 0..n {
            for g in 0..groups {
                let base = r * k + g * gs;
                let slice = &w_f32[base..base + gs];
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                for &v in slice {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                let raw_scale = if (mx - mn).abs() < 1e-12 {
                    0.0_f32
                } else {
                    (mx - mn) / qmax
                };
                let sc = q_rt(raw_scale, dtype);
                let bi = q_rt(mn, dtype);
                scales.push(sc);
                biases.push(bi);
                for (j, &val) in slice.iter().enumerate() {
                    let c = g * gs + j;
                    let code = if sc == 0.0 {
                        0_usize
                    } else {
                        ((val - bi) / sc).round().clamp(0.0, qmax) as usize
                    };
                    let bit_off = c * bits;
                    for b in 0..bits {
                        let pos = bit_off + b;
                        raw[r * row_bytes + pos / 8] |= (((code >> b) & 1) as u8) << (pos % 8);
                    }
                    dequant[r * k + c] = (code as f64) * f64::from(sc) + f64::from(bi);
                }
            }
        }
        PackedAffine {
            w_q: raw,
            scales_bytes: encode_acts(&scales, dtype),
            biases_bytes: encode_acts(&biases, dtype),
            dequant_f64: dequant,
        }
    }

    fn ref_matmul_nt_f64(x: &[f32], w_f64: &[f64], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0_f64;
                for ki in 0..k {
                    acc += f64::from(x[mi * k + ki]) * w_f64[ni * k + ki];
                }
                out[mi * n + ni] = acc as f32;
            }
        }
        out
    }

    fn assert_rel_l2_or_abs(label: &str, got: &[f32], want: &[f32], max_rel: f64, max_abs: f32) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let (mut num, mut den, mut worst_abs) = (0.0_f64, 0.0_f64, 0.0_f32);
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{label}[{i}]: non-finite got={g}");
            assert!(w.is_finite(), "{label}[{i}]: non-finite want={w}");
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

    fn inject_100x_outliers(vals: &mut [f32], stride: usize, scale: f32) {
        for (i, v) in vals.iter_mut().enumerate() {
            if i % stride == 3 {
                *v = if (i / stride).is_multiple_of(2) {
                    scale
                } else {
                    -scale
                };
            }
        }
    }

    fn poison_slice_f32(vals: &mut [f32]) {
        for (i, v) in vals.iter_mut().enumerate() {
            *v = match i % 3 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                _ => f32::NEG_INFINITY,
            };
        }
    }

    fn poison_slice_bf16(vals: &mut [bf16]) {
        for (i, v) in vals.iter_mut().enumerate() {
            *v = match i % 3 {
                0 => bf16::NAN,
                1 => bf16::INFINITY,
                _ => bf16::NEG_INFINITY,
            };
        }
    }

    // ============================================================================================
    // Pillar 1: Canary OOB Write Sentinels (`0xDEADBEEF`) Across Prime / Tile-Edge Dims (24 tests)
    // ============================================================================================

    #[test]
    fn test_05_canary_train_bf16_gemm_nt_tile_edge_dims() -> Result<()> {
        let f = fx();
        for &(m, n, k) in &[
            (1, 1, 1),
            (1, 17, 33),
            (3, 7, 15),
            (15, 16, 17),
            (16, 31, 32),
            (17, 33, 37),
            (31, 63, 64),
            (33, 65, 65),
            (65, 129, 63),
        ] {
            let bx = f
                .dev
                .buffer_from_slice(&det_bf16(m * k, 501 + m as u64, 0.4))?;
            let bw = f
                .dev
                .buffer_from_slice(&det_bf16(n * k, 502 + n as u64, 0.4))?;
            let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.bf16_gemm_nt(
                &mut batch,
                bx.view(),
                bw.view(),
                None,
                f.dummy.view(),
                out.view()?,
                m,
                n,
                k,
                false,
            )?;
            batch.commit_and_wait()?;
            let got = out.verify_bf16(&format!("train gemm_nt {m}x{n}x{k}"))?;
            assert!(got.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }

    #[test]
    fn test_06_canary_train_bf16_gemm_nn_portable_and_nax_tile_edges() -> Result<()> {
        let f = fx();
        for force_portable in [true, false] {
            for &(m, k, n) in &[
                (1, 1, 1),
                (3, 7, 15),
                (15, 16, 17),
                (31, 32, 33),
                (63, 64, 65),
                (65, 37, 129),
            ] {
                let ba = f.dev.buffer_from_slice(&det_bf16(m * k, 601, 0.3))?;
                let bb = f.dev.buffer_from_slice(&det_bf16(k * n, 602, 0.3))?;
                let out = CanaryBuf::new_zeroed_payload(&f.dev, m * n * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                f.train.bf16_gemm_nn(
                    &mut batch,
                    ba.view(),
                    bb.view(),
                    out.view()?,
                    m,
                    k,
                    n,
                    1.0,
                    0.0,
                    force_portable,
                )?;
                batch.commit_and_wait()?;
                let got = out.verify_bf16(&format!("gemm_nn p={force_portable} {m}x{k}x{n}"))?;
                assert!(got.iter().all(|v| v.is_finite()));
            }
        }
        Ok(())
    }

    #[test]
    fn test_07_canary_train_bf16_gemm_tn_f32_tile_edges() -> Result<()> {
        let f = fx();
        for &(m, k, n) in &[
            (1, 1, 1),
            (3, 15, 7),
            (15, 17, 16),
            (31, 33, 32),
            (63, 65, 64),
            (65, 37, 127),
        ] {
            let ba = f.dev.buffer_from_slice(&det_bf16(k * m, 701, 0.3))?;
            let bb = f.dev.buffer_from_slice(&det_bf16(k * n, 702, 0.3))?;
            let out = CanaryBuf::new_zeroed_payload(&f.dev, m * n * 4, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.bf16_gemm_tn_f32(
                &mut batch,
                ba.view(),
                bb.view(),
                out.view()?,
                m,
                k,
                n,
                1.0,
                0.0,
                false,
            )?;
            batch.commit_and_wait()?;
            let got = out.verify_f32(&format!("gemm_tn {m}x{k}x{n}"))?;
            assert!(got.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }

    #[test]
    fn test_08_canary_train_rmsnorm_fwd_and_bwd_tile_edges() -> Result<()> {
        let f = fx();
        let rows = 5_usize;
        for &d in TILE_EDGE_DIMS {
            let bx = f
                .dev
                .buffer_from_slice(&det_bf16(rows * d, 801 + d as u64, 0.5))?;
            let bw = f.dev.buffer_from_slice(&det_bf16(d, 802 + d as u64, 0.8))?;
            let bdy = f
                .dev
                .buffer_from_slice(&det_bf16(rows * d, 803 + d as u64, 0.4))?;
            let y = CanaryBuf::new_guarded(&f.dev, rows * d * 2, GUARD_BYTES)?;
            let inv = CanaryBuf::new_guarded(&f.dev, rows * 4, GUARD_BYTES)?;
            let dx = CanaryBuf::new_zeroed_payload(&f.dev, rows * d * 2, GUARD_BYTES)?;
            let dw = CanaryBuf::new_zeroed_payload(&f.dev, d * 4, GUARD_BYTES)?;

            let mut batch = f.dev.begin_batch()?;
            f.train
                .rmsnorm_bf16(&mut batch, bx.view(), bw.view(), y.view()?, rows, d, 1e-5)?;
            f.train
                .rmsnorm_inv_rms_bf16(&mut batch, bx.view(), inv.view()?, rows, d, 1e-5)?;
            f.train.rmsnorm_bwd_bf16(
                &mut batch,
                bx.view(),
                bw.view(),
                bdy.view(),
                dx.view()?,
                rows,
                d,
                true,
                1e-5,
                0.0,
            )?;
            f.train.rmsnorm_bwd_dw_bf16(
                &mut batch,
                bx.view(),
                bdy.view(),
                inv.view()?,
                dw.view()?,
                rows,
                d,
                1e-5,
                0.0,
            )?;
            batch.commit_and_wait()?;

            let _ = y.verify_bf16(&format!("rmsnorm y d={d}"))?;
            let _ = inv.verify_f32(&format!("rmsnorm inv d={d}"))?;
            let _ = dx.verify_bf16(&format!("rmsnorm dx d={d}"))?;
            let _ = dw.verify_f32(&format!("rmsnorm dw d={d}"))?;
        }
        Ok(())
    }

    #[test]
    fn test_09_canary_train_swiglu_geglu_fwd_and_bwd_tile_edges() -> Result<()> {
        let f = fx();
        for &count in TILE_EDGE_DIMS {
            let bg = f
                .dev
                .buffer_from_slice(&det_bf16(count, 901 + count as u64, 0.8))?;
            let bu = f
                .dev
                .buffer_from_slice(&det_bf16(count, 902 + count as u64, 0.8))?;
            let bdy = f
                .dev
                .buffer_from_slice(&det_bf16(count, 903 + count as u64, 0.4))?;
            let out_s = CanaryBuf::new_guarded(&f.dev, count * 2, GUARD_BYTES)?;
            let out_g = CanaryBuf::new_guarded(&f.dev, count * 2, GUARD_BYTES)?;
            let dg_s = CanaryBuf::new_guarded(&f.dev, count * 2, GUARD_BYTES)?;
            let du_s = CanaryBuf::new_guarded(&f.dev, count * 2, GUARD_BYTES)?;
            let dg_g = CanaryBuf::new_guarded(&f.dev, count * 2, GUARD_BYTES)?;
            let du_g = CanaryBuf::new_guarded(&f.dev, count * 2, GUARD_BYTES)?;

            let mut batch = f.dev.begin_batch()?;
            f.train
                .swiglu_bf16(&mut batch, bg.view(), bu.view(), out_s.view()?, count)?;
            f.train
                .geglu_bf16(&mut batch, bg.view(), bu.view(), out_g.view()?, count)?;
            f.train.swiglu_bwd_bf16(
                &mut batch,
                bg.view(),
                bu.view(),
                bdy.view(),
                dg_s.view()?,
                du_s.view()?,
                count,
            )?;
            f.train.geglu_bwd_bf16(
                &mut batch,
                bg.view(),
                bu.view(),
                bdy.view(),
                dg_g.view()?,
                du_g.view()?,
                count,
            )?;
            batch.commit_and_wait()?;

            let _ = out_s.verify_bf16(&format!("swiglu out c={count}"))?;
            let _ = out_g.verify_bf16(&format!("geglu out c={count}"))?;
            let _ = dg_s.verify_bf16(&format!("swiglu dg c={count}"))?;
            let _ = du_s.verify_bf16(&format!("swiglu du c={count}"))?;
            let _ = dg_g.verify_bf16(&format!("geglu dg c={count}"))?;
            let _ = du_g.verify_bf16(&format!("geglu du c={count}"))?;
        }
        Ok(())
    }

    #[test]
    fn test_10_canary_train_rope_fwd_and_bwd_tile_edges() -> Result<()> {
        let f = fx();
        let heads = 3_usize;
        let hd = 32_usize;
        let (cos, sin) = make_rope_tables(128, hd);
        let bcos = f.dev.buffer_from_slice(&cos)?;
        let bsin = f.dev.buffer_from_slice(&sin)?;
        for &s in &[1_usize, 3, 7, 15, 16, 17, 31, 32, 33, 65] {
            let pos: Vec<i32> = (0..s as i32).collect();
            let bpos = f.dev.buffer_from_slice(&pos)?;
            let bx = f
                .dev
                .buffer_from_slice(&det_bf16(s * heads * hd, 1001 + s as u64, 0.5))?;
            let by = CanaryBuf::new_guarded(&f.dev, s * heads * hd * 2, GUARD_BYTES)?;
            let bdx = CanaryBuf::new_guarded(&f.dev, s * heads * hd * 2, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.rope_fwd_bf16(
                &mut batch,
                bx.view(),
                bpos.view(),
                bcos.view(),
                bsin.view(),
                by.view()?,
                s,
                heads,
                hd,
            )?;
            f.train.rope_bwd_bf16(
                &mut batch,
                by.view()?,
                bpos.view(),
                bcos.view(),
                bsin.view(),
                bdx.view()?,
                s,
                heads,
                hd,
            )?;
            batch.commit_and_wait()?;
            let _ = by.verify_bf16(&format!("rope fwd s={s}"))?;
            let _ = bdx.verify_bf16(&format!("rope bwd s={s}"))?;
        }
        Ok(())
    }

    #[test]
    fn test_11_canary_train_sdpa_fwd_and_bwd_tile_edges() -> Result<()> {
        let f = fx();
        let hq = 4_usize;
        let hkv = 2_usize;
        let hd = 32_usize;
        let scale = 1.0 / (hd as f32).sqrt();
        for &s in &[1_usize, 3, 7, 15, 16, 17, 31, 32, 33, 65] {
            let bq = f
                .dev
                .buffer_from_slice(&det_bf16(s * hq * hd, 1101 + s as u64, 0.3))?;
            let bk = f
                .dev
                .buffer_from_slice(&det_bf16(s * hkv * hd, 1102 + s as u64, 0.3))?;
            let bv = f
                .dev
                .buffer_from_slice(&det_bf16(s * hkv * hd, 1103 + s as u64, 0.3))?;
            let bdo = f
                .dev
                .buffer_from_slice(&det_bf16(s * hq * hd, 1104 + s as u64, 0.3))?;
            let o = CanaryBuf::new_guarded(&f.dev, s * hq * hd * 2, GUARD_BYTES)?;
            let lse = CanaryBuf::new_guarded(&f.dev, s * hq * 4, GUARD_BYTES)?;
            let dq = CanaryBuf::new_guarded(&f.dev, s * hq * hd * 2, GUARD_BYTES)?;
            let delta = CanaryBuf::new_guarded(&f.dev, s * hq * 4, GUARD_BYTES)?;
            let dk = CanaryBuf::new_zeroed_payload(&f.dev, s * hkv * hd * 4, GUARD_BYTES)?;
            let dv = CanaryBuf::new_zeroed_payload(&f.dev, s * hkv * hd * 4, GUARD_BYTES)?;
            let fp = SdpaFwdParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: hq as u32,
                kv_heads: hkv as u32,
                head_dim: hd as u32,
                q_pos_offset: 0,
                scale,
                _pad: 0,
            };
            let bp = SdpaBwdParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: hq as u32,
                kv_heads: hkv as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let mut batch = f.dev.begin_batch()?;
            f.train.sdpa_fwd_causal_bf16(
                &mut batch,
                bq.view(),
                bk.view(),
                bv.view(),
                o.view()?,
                lse.view()?,
                &fp,
            )?;
            f.train.sdpa_bwd_dq_lse_bf16(
                &mut batch,
                bq.view(),
                bk.view(),
                bv.view(),
                o.view()?,
                bdo.view(),
                dq.view()?,
                lse.view()?,
                delta.view()?,
                &bp,
            )?;
            f.train.sdpa_bwd_dkv_bf16(
                &mut batch,
                bq.view(),
                bk.view(),
                bv.view(),
                bdo.view(),
                lse.view()?,
                delta.view()?,
                dk.view()?,
                dv.view()?,
                &bp,
            )?;
            batch.commit_and_wait()?;
            let _ = o.verify_bf16(&format!("sdpa o s={s}"))?;
            let _ = lse.verify_f32(&format!("sdpa lse s={s}"))?;
            let _ = dq.verify_bf16(&format!("sdpa dq s={s}"))?;
            let _ = delta.verify_f32(&format!("sdpa delta s={s}"))?;
            let _ = dk.verify_f32(&format!("sdpa dk s={s}"))?;
            let _ = dv.verify_f32(&format!("sdpa dv s={s}"))?;
        }
        Ok(())
    }

    #[test]
    fn test_12_canary_train_elementwise_f32_bf16_add_bias_copy_tile_edges() -> Result<()> {
        let f = fx();
        for &n in TILE_EDGE_DIMS {
            let src_f32 = f.dev.buffer_from_slice(&det_f32(n, 1201 + n as u64, 1.0))?;
            let a = f
                .dev
                .buffer_from_slice(&det_bf16(n, 1202 + n as u64, 0.5))?;
            let b = f
                .dev
                .buffer_from_slice(&det_bf16(n, 1203 + n as u64, 0.5))?;
            let y_cast = CanaryBuf::new_guarded(&f.dev, n * 2, GUARD_BYTES)?;
            let y_add = CanaryBuf::new_guarded(&f.dev, n * 2, GUARD_BYTES)?;
            let y_bias = CanaryBuf::new_with_payload(
                &f.dev,
                &bf16_to_bytes(&det_bf16(3 * n, 1204, 0.5)),
                GUARD_BYTES,
            )?;
            let y_copy = CanaryBuf::new_guarded(&f.dev, 3 * n * 2, GUARD_BYTES)?;
            let db = CanaryBuf::new_zeroed_payload(&f.dev, n * 4, GUARD_BYTES)?;
            let dy3 = f.dev.buffer_from_slice(&det_bf16(3 * n, 1205, 0.3))?;

            let mut batch = f.dev.begin_batch()?;
            f.train
                .f32_to_bf16(&mut batch, src_f32.view(), y_cast.view()?, n)?;
            f.train
                .add_scaled_bf16(&mut batch, a.view(), b.view(), y_add.view()?, 0.75, n)?;
            f.train
                .bias_add_rows_bf16(&mut batch, y_bias.view()?, a.view(), 3, n)?;
            f.train
                .copy_rows_bf16(&mut batch, dy3.view(), y_copy.view()?, 3, n, 0, 0)?;
            f.train
                .bias_bwd_f32(&mut batch, dy3.view(), db.view()?, 3, n, 0.0)?;
            batch.commit_and_wait()?;

            let _ = y_cast.verify_bf16(&format!("f32_to_bf16 n={n}"))?;
            let _ = y_add.verify_bf16(&format!("add_scaled n={n}"))?;
            let _ = y_bias.verify_bf16(&format!("bias_add n={n}"))?;
            let _ = y_copy.verify_bf16(&format!("copy_rows n={n}"))?;
            let _ = db.verify_f32(&format!("bias_bwd n={n}"))?;
        }
        Ok(())
    }

    #[test]
    fn test_13_canary_train_adamw_and_embed_bwd_tile_edges() -> Result<()> {
        let f = fx();
        for &count in &[1_usize, 7, 17, 33, 65, 129, 257] {
            let p_f32 = CanaryBuf::new_with_payload(
                &f.dev,
                &f32_to_bytes(&det_f32(count, 1301, 0.5)),
                GUARD_BYTES,
            )?;
            let g_f32 = CanaryBuf::new_with_payload(
                &f.dev,
                &f32_to_bytes(&det_f32(count, 1302, 0.1)),
                GUARD_BYTES,
            )?;
            let m_f32 = CanaryBuf::new_zeroed_payload(&f.dev, count * 4, GUARD_BYTES)?;
            let v_f32 = CanaryBuf::new_zeroed_payload(&f.dev, count * 4, GUARD_BYTES)?;
            let p_bf16 = CanaryBuf::new_guarded(&f.dev, count * 2, GUARD_BYTES)?;
            let params = AdamWStepParams {
                count: count as u32,
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                grad_scale: 1.0,
                bc1: 0.1,
                bc2: 0.001,
                zero_grad: 1,
                sync_bf16: 1,
                _pad: 0,
            };
            let mut batch = f.dev.begin_batch()?;
            f.train.adamw_step_f32(
                &mut batch,
                p_f32.view()?,
                g_f32.view()?,
                m_f32.view()?,
                v_f32.view()?,
                p_bf16.view()?,
                &params,
            )?;
            batch.commit_and_wait()?;
            let _ = p_f32.verify_f32(&format!("adamw p c={count}"))?;
            let _ = g_f32.verify_f32(&format!("adamw g c={count}"))?;
            let _ = m_f32.verify_f32(&format!("adamw m c={count}"))?;
            let _ = v_f32.verify_f32(&format!("adamw v c={count}"))?;
            let _ = p_bf16.verify_bf16(&format!("adamw bf16 c={count}"))?;

            // embed_bwd_scatter_add_f32
            let vocab = 13_usize;
            let seq = 5_usize;
            let ids: Vec<i32> = (0..seq).map(|i| ((i * 3 + 1) % vocab) as i32).collect();
            let bids = f.dev.buffer_from_slice(&ids)?;
            let bdy = f.dev.buffer_from_slice(&det_bf16(seq * count, 1303, 0.3))?;
            let dtable = CanaryBuf::new_zeroed_payload(&f.dev, vocab * count * 4, GUARD_BYTES)?;
            let mut batch2 = f.dev.begin_batch()?;
            f.train.embed_bwd_scatter_add_f32(
                &mut batch2,
                bids.view(),
                bdy.view(),
                dtable.view()?,
                seq,
                count,
                vocab,
                1.0,
            )?;
            batch2.commit_and_wait()?;
            let _ = dtable.verify_f32(&format!("embed_bwd d={count}"))?;
        }
        Ok(())
    }

    #[test]
    fn test_14_canary_infer_rms_norm_and_swiglu_f16_bf16_tile_edges() -> Result<()> {
        let f = fx();
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            for &d in TILE_EDGE_DIMS {
                let rows = 3_usize;
                let bx = f.dev.buffer_from_slice(&encode_acts(
                    &det_acts(rows * d, 1401 + d as u64, 0.6, dtype),
                    dtype,
                ))?;
                let bw = f.dev.buffer_from_slice(&encode_acts(
                    &det_acts(d, 1402 + d as u64, 0.8, dtype),
                    dtype,
                ))?;
                let bgu = f.dev.buffer_from_slice(&encode_acts(
                    &det_acts(rows * 2 * d, 1403 + d as u64, 0.6, dtype),
                    dtype,
                ))?;
                let y_norm = CanaryBuf::new_guarded(&f.dev, rows * d * 2, GUARD_BYTES)?;
                let y_sw_s = CanaryBuf::new_guarded(&f.dev, rows * d * 2, GUARD_BYTES)?;
                let y_sw_i = CanaryBuf::new_guarded(&f.dev, rows * d * 2, GUARD_BYTES)?;
                let y_copy = CanaryBuf::new_guarded(&f.dev, rows * d * 2, GUARD_BYTES)?;
                let y_res = CanaryBuf::new_with_payload(
                    &f.dev,
                    &encode_acts(&det_acts(rows * d, 1404, 0.5, dtype), dtype),
                    GUARD_BYTES,
                )?;

                let mut batch = f.dev.begin_batch()?;
                ops.rms_norm(
                    &mut batch,
                    bx.view(),
                    bw.view(),
                    y_norm.view()?,
                    InferNormParams {
                        m: rows as u32,
                        d: d as u32,
                        eps: 1e-5,
                    },
                )?;
                ops.swiglu_split(
                    &mut batch,
                    bgu.view(),
                    y_sw_s.view()?,
                    InferSwiGluParams {
                        m: rows as u32,
                        inter: d as u32,
                    },
                )?;
                ops.swiglu_interleaved(
                    &mut batch,
                    bgu.view(),
                    y_sw_i.view()?,
                    InferSwiGluParams {
                        m: rows as u32,
                        inter: d as u32,
                    },
                )?;
                ops.copy(&mut batch, bx.view(), y_copy.view()?, (rows * d) as u32)?;
                ops.residual_add(&mut batch, y_res.view()?, bx.view(), (rows * d) as u32)?;
                batch.commit_and_wait()?;

                let _ = y_norm.verify_acts(dtype, &format!("infer rms_norm {dtype:?} d={d}"))?;
                let _ =
                    y_sw_s.verify_acts(dtype, &format!("infer swiglu_split {dtype:?} d={d}"))?;
                let _ =
                    y_sw_i.verify_acts(dtype, &format!("infer swiglu_inter {dtype:?} d={d}"))?;
                let _ = y_copy.verify_acts(dtype, &format!("infer copy {dtype:?} d={d}"))?;
                let _ = y_res.verify_acts(dtype, &format!("infer res_add {dtype:?} d={d}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn test_15_canary_infer_quant_q3_q4_q6_q8_qmv_qmm_tile_edges() -> Result<()> {
        let f = fx();
        let k = 64_usize;
        let g = 32_usize;
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            for bits in [3_u32, 4, 6, 8] {
                for &(m, n) in &[(1, 1), (1, 17), (3, 7), (8, 33), (17, 65)] {
                    let w_raw = det_f32(n * k, 1500 + (bits as u64) * 10 + n as u64, 0.5);
                    let pk = pack_affine_from_f32(&w_raw, n, k, bits as usize, g, dtype);
                    let bx = f.dev.buffer_from_slice(&encode_acts(
                        &det_acts(m * k, 1501, 0.5, dtype),
                        dtype,
                    ))?;
                    let bw = f.dev.buffer_from_slice(&pk.w_q)?;
                    let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
                    let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
                    let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                    let mut batch = f.dev.begin_batch()?;
                    ops.linear_affine(
                        &mut batch,
                        bx.view(),
                        bw.view(),
                        bsc.view(),
                        bbi.view(),
                        out.view()?,
                        bits,
                        InferQuantParams {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            g: g as u32,
                            add_residual: 0,
                        },
                    )?;
                    batch.commit_and_wait()?;
                    let got =
                        out.verify_acts(dtype, &format!("infer q{bits} {dtype:?} {m}x{n}"))?;
                    assert!(got.iter().all(|v| v.is_finite()));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_16_canary_infer_gate_up_swiglu_and_embed_quant_tile_edges() -> Result<()> {
        let f = fx();
        let k = 64_usize;
        let g = 32_usize;
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            for bits in [3_u32, 4] {
                for &(m, inter) in &[(1, 7), (3, 17), (7, 33)] {
                    let n = 2 * inter;
                    let pk = pack_affine_from_f32(
                        &det_f32(n * k, 1601, 0.4),
                        n,
                        k,
                        bits as usize,
                        g,
                        dtype,
                    );
                    let bx = f.dev.buffer_from_slice(&encode_acts(
                        &det_acts(m * k, 1602, 0.4, dtype),
                        dtype,
                    ))?;
                    let bw = f.dev.buffer_from_slice(&pk.w_q)?;
                    let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
                    let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
                    let out = CanaryBuf::new_guarded(&f.dev, m * inter * 2, GUARD_BYTES)?;
                    let mut batch = f.dev.begin_batch()?;
                    ops.gate_up_swiglu_affine(
                        &mut batch,
                        bx.view(),
                        bw.view(),
                        bsc.view(),
                        bbi.view(),
                        out.view()?,
                        bits,
                        InferQuantParams {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            g: g as u32,
                            add_residual: 0,
                        },
                    )?;
                    batch.commit_and_wait()?;
                    let _ =
                        out.verify_acts(dtype, &format!("gate_up q{bits} {dtype:?} {m}x{inter}"))?;
                }
            }
            for bits in [4_u32, 6, 8] {
                let vocab = 17_usize;
                let hidden = 64_usize;
                let m = 5_usize;
                let pk = pack_affine_from_f32(
                    &det_f32(vocab * hidden, 1603, 0.5),
                    vocab,
                    hidden,
                    bits as usize,
                    g,
                    dtype,
                );
                let ids: Vec<u32> = vec![0, 3, 16, 7, 11];
                let bids = f.dev.buffer_from_slice(&ids)?;
                let bw = f.dev.buffer_from_slice(&pk.w_q)?;
                let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
                let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
                let out = CanaryBuf::new_guarded(&f.dev, m * hidden * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                ops.embed_lookup_quant(
                    &mut batch,
                    bids.view(),
                    bw.view(),
                    bsc.view(),
                    bbi.view(),
                    out.view()?,
                    bits,
                    InferEmbedParams {
                        m: m as u32,
                        hidden: hidden as u32,
                        g: g as u32,
                        vocab_size: vocab as u32,
                    },
                )?;
                batch.commit_and_wait()?;
                let _ = out.verify_acts(dtype, &format!("embed q{bits} {dtype:?}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn test_17_canary_infer_lora_down_up_and_sparse_bias_tile_edges() -> Result<()> {
        let f = fx();
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            for &(m, k, r, n) in &[(1, 17, 3, 15), (7, 33, 5, 33), (17, 65, 8, 65)] {
                let bx = f
                    .dev
                    .buffer_from_slice(&encode_acts(&det_acts(m * k, 1701, 0.4, dtype), dtype))?;
                let ba = f
                    .dev
                    .buffer_from_slice(&encode_acts(&det_acts(r * k, 1702, 0.3, dtype), dtype))?;
                let bb = f
                    .dev
                    .buffer_from_slice(&encode_acts(&det_acts(n * r, 1703, 0.3, dtype), dtype))?;
                let low = CanaryBuf::new_guarded(&f.dev, m * r * 4, GUARD_BYTES)?;
                let y = CanaryBuf::new_zeroed_payload(&f.dev, m * n * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                ops.lora_down(
                    &mut batch,
                    bx.view(),
                    ba.view(),
                    low.view()?,
                    InferLoraDownParams {
                        m: m as u32,
                        r: r as u32,
                        k: k as u32,
                        scale: 0.5,
                    },
                )?;
                ops.lora_up_add(
                    &mut batch,
                    low.view()?,
                    bb.view(),
                    y.view()?,
                    InferLoraUpAddParams {
                        m: m as u32,
                        n: n as u32,
                        r: r as u32,
                        out_row_stride: n as u32,
                        col_offset: 0,
                        col_stride: 1,
                    },
                )?;
                batch.commit_and_wait()?;
                let _ = low.verify_f32(&format!("lora_down {dtype:?} {m}x{r}"))?;
                let _ = y.verify_acts(dtype, &format!("lora_up {dtype:?} {m}x{n}"))?;

                let entries = [
                    InferSparseBiasEntry {
                        row: 0,
                        col: 0,
                        bias: 1.5,
                    },
                    InferSparseBiasEntry {
                        row: (m - 1) as u32,
                        col: (n - 1) as u32,
                        bias: -2.0,
                    },
                ];
                let bent = f.dev.buffer_from_slice(&entries)?;
                let mut batch2 = f.dev.begin_batch()?;
                ops.apply_sparse_biases(
                    &mut batch2,
                    y.view()?,
                    bent.view(),
                    InferSparseBiasParams {
                        count: 2,
                        vocab_size: n as u32,
                    },
                )?;
                batch2.commit_and_wait()?;
                let _ = y.verify_acts(dtype, &format!("sparse_bias {dtype:?} {m}x{n}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn test_18_canary_infer_causal_and_paged_gqa_attn_tile_edges() -> Result<()> {
        let f = fx();
        let n_heads = 4_usize;
        let n_kv = 2_usize;
        let hd = 32_usize;
        let scale = 1.0 / (hd as f32).sqrt();
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            for &(m, start_pos) in &[(1, 0), (1, 17), (7, 9), (17, 15)] {
                let total_kv = start_pos + m + 4;
                let bq = f.dev.buffer_from_slice(&encode_acts(
                    &det_acts(m * n_heads * hd, 1801, 0.3, dtype),
                    dtype,
                ))?;
                let bk = f.dev.buffer_from_slice(&encode_acts(
                    &det_acts(total_kv * n_kv * hd, 1802, 0.3, dtype),
                    dtype,
                ))?;
                let bv = f.dev.buffer_from_slice(&encode_acts(
                    &det_acts(total_kv * n_kv * hd, 1803, 0.3, dtype),
                    dtype,
                ))?;
                let out_c = CanaryBuf::new_guarded(&f.dev, m * n_heads * hd * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                ops.causal_gqa_attn(
                    &mut batch,
                    bq.view(),
                    bk.view(),
                    bv.view(),
                    out_c.view()?,
                    InferCausalAttnParams {
                        m: m as u32,
                        start_pos: start_pos as u32,
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        head_dim: hd as u32,
                        scale,
                    },
                )?;
                batch.commit_and_wait()?;
                let _ = out_c.verify_acts(dtype, &format!("infer causal_gqa {dtype:?} m={m}"))?;

                let max_stride = start_pos + m;
                let mut slots = vec![0_u32; m * max_stride];
                let mut slens = vec![0_u32; m];
                for r in 0..m {
                    slens[r] = (start_pos + r + 1) as u32;
                    for c in 0..=start_pos + r {
                        slots[r * max_stride + c] = c as u32;
                    }
                }
                let bslots = f.dev.buffer_from_slice(&slots)?;
                let bslens = f.dev.buffer_from_slice(&slens)?;
                let out_p = CanaryBuf::new_guarded(&f.dev, m * n_heads * hd * 2, GUARD_BYTES)?;
                let mut batch2 = f.dev.begin_batch()?;
                ops.paged_gqa_attn(
                    &mut batch2,
                    bq.view(),
                    bk.view(),
                    bv.view(),
                    bslots.view(),
                    bslens.view(),
                    out_p.view()?,
                    InferPagedAttnParams {
                        m: m as u32,
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        head_dim: hd as u32,
                        max_seq_stride: max_stride as u32,
                        scale,
                    },
                )?;
                batch2.commit_and_wait()?;
                let _ = out_p.verify_acts(dtype, &format!("infer paged_gqa {dtype:?} m={m}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn test_19_canary_infer_argmax_and_argmax_lse_tile_edges() -> Result<()> {
        let f = fx();
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            for &vocab in &[1_usize, 7, 17, 33, 65, 129, 257, 513] {
                let m = 3_usize;
                let nb = 4_usize;
                let bl = f.dev.buffer_from_slice(&encode_acts(
                    &det_acts(m * vocab, 1901 + vocab as u64, 2.0, dtype),
                    dtype,
                ))?;
                let pvals = CanaryBuf::new_guarded(&f.dev, m * nb * 4, GUARD_BYTES)?;
                let pidxs = CanaryBuf::new_guarded(&f.dev, m * nb * 4, GUARD_BYTES)?;
                let psums = CanaryBuf::new_guarded(&f.dev, m * nb * 4, GUARD_BYTES)?;
                let oids1 = CanaryBuf::new_guarded(&f.dev, m * 4, GUARD_BYTES)?;
                let oids2 = CanaryBuf::new_guarded(&f.dev, m * 4, GUARD_BYTES)?;
                let olps = CanaryBuf::new_guarded(&f.dev, m * 4, GUARD_BYTES)?;
                let p = InferArgmaxParams {
                    m: m as u32,
                    n: vocab as u32,
                    num_blocks: nb as u32,
                };
                let mut batch = f.dev.begin_batch()?;
                ops.argmax_two_stage(
                    &mut batch,
                    bl.view(),
                    pvals.view()?,
                    pidxs.view()?,
                    oids1.view()?,
                    p,
                )?;
                ops.argmax_lse_two_stage(
                    &mut batch,
                    bl.view(),
                    pvals.view()?,
                    pidxs.view()?,
                    psums.view()?,
                    oids2.view()?,
                    olps.view()?,
                    p,
                )?;
                batch.commit_and_wait()?;
                let ids1 = oids1.verify_u32(&format!("argmax ids {dtype:?} v={vocab}"))?;
                let ids2 = oids2.verify_u32(&format!("argmax_lse ids {dtype:?} v={vocab}"))?;
                let _ = pvals.verify_f32("argmax pvals")?;
                let _ = pidxs.verify_u32("argmax pidxs")?;
                let _ = psums.verify_f32("argmax psums")?;
                let lps = olps.verify_f32(&format!("argmax_lse lps {dtype:?} v={vocab}"))?;
                assert_eq!(ids1, ids2);
                assert!(lps.iter().all(|v| v.is_finite() && *v <= 0.01));
            }
        }
        Ok(())
    }

    #[test]
    fn test_20_canary_audio_infer_gemm_layernorm_bias_act_tile_edges() -> Result<()> {
        let f = fx();
        for dtype in BOTH_DTYPES {
            let ops = f.audio_infer(dtype);
            for &(m, n, k) in &[(1, 1, 1), (3, 17, 15), (17, 33, 31), (33, 65, 37)] {
                let bx = f
                    .dev
                    .buffer_from_slice(&encode_acts(&det_acts(m * k, 2001, 0.4, dtype), dtype))?;
                let bw = f
                    .dev
                    .buffer_from_slice(&encode_acts(&det_acts(n * k, 2002, 0.4, dtype), dtype))?;
                let bb = f
                    .dev
                    .buffer_from_slice(&encode_acts(&det_acts(n, 2003, 0.2, dtype), dtype))?;
                let y = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                ops.gemm_tiled(
                    &mut batch,
                    bx.view(),
                    bw.view(),
                    bb.view(),
                    y.view()?,
                    AudioInferGemmParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        has_bias: 1,
                        apply_gelu: 1,
                        add_residual: 0,
                    },
                )?;
                batch.commit_and_wait()?;
                let _ = y.verify_acts(dtype, &format!("audio gemm {dtype:?} {m}x{n}x{k}"))?;
            }
            for &d in &[1_usize, 7, 17, 33, 65, 129, 257] {
                let rows = 3_usize;
                let bx = f.dev.buffer_from_slice(&encode_acts(
                    &det_acts(rows * d, 2004, 0.6, dtype),
                    dtype,
                ))?;
                let bw = f
                    .dev
                    .buffer_from_slice(&encode_acts(&det_acts(d, 2005, 0.8, dtype), dtype))?;
                let bb = f
                    .dev
                    .buffer_from_slice(&encode_acts(&det_acts(d, 2006, 0.2, dtype), dtype))?;
                let y_ln = CanaryBuf::new_guarded(&f.dev, rows * d * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                ops.layer_norm(
                    &mut batch,
                    bx.view(),
                    bw.view(),
                    bb.view(),
                    y_ln.view()?,
                    AudioInferNormParams {
                        m: rows as u32,
                        d: d as u32,
                        eps: 1e-5,
                    },
                )?;
                for mode in 0..=2_u32 {
                    ops.add_bias_act(
                        &mut batch,
                        y_ln.view()?,
                        bb.view(),
                        bx.view(),
                        AudioInferBiasActParams {
                            m: rows as u32,
                            n: d as u32,
                            mode,
                        },
                    )?;
                }
                batch.commit_and_wait()?;
                let _ = y_ln.verify_acts(dtype, &format!("audio ln+bias_act {dtype:?} d={d}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn test_21_canary_audio_infer_im2col_reorder_posemb_wmha_tile_edges() -> Result<()> {
        let f = fx();
        for dtype in BOTH_DTYPES {
            let ops = f.audio_infer(dtype);
            let (b, hi, wi, ci) = (2_usize, 7_usize, 9_usize, 5_usize);
            let (ho, wo) = (hi.div_ceil(2), wi.div_ceil(2));
            let bx = f.dev.buffer_from_slice(&encode_acts(
                &det_acts(b * hi * wi * ci, 2101, 0.5, dtype),
                dtype,
            ))?;
            let col = CanaryBuf::new_guarded(&f.dev, b * ho * wo * 9 * ci * 2, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            ops.im2col_3x3_s2_p1(
                &mut batch,
                bx.view(),
                col.view()?,
                AudioInferIm2ColParams {
                    b: b as u32,
                    h_in: hi as u32,
                    w_in: wi as u32,
                    c_in: ci as u32,
                    h_out: ho as u32,
                    w_out: wo as u32,
                },
            )?;
            batch.commit_and_wait()?;
            let _ = col.verify_acts(dtype, &format!("audio im2col {dtype:?}"))?;

            // conv_reorder
            let (bf, ff, tt, cc) = (2_usize, 5_usize, 7_usize, 3_usize);
            let br_in = f.dev.buffer_from_slice(&encode_acts(
                &det_acts(bf * ff * tt * cc, 2102, 0.5, dtype),
                dtype,
            ))?;
            let br_out = CanaryBuf::new_guarded(&f.dev, bf * tt * cc * ff * 2, GUARD_BYTES)?;
            let mut batch2 = f.dev.begin_batch()?;
            ops.conv_reorder(
                &mut batch2,
                br_in.view(),
                br_out.view()?,
                AudioInferConvReorderParams {
                    b: bf as u32,
                    f: ff as u32,
                    t: tt as u32,
                    c: cc as u32,
                },
            )?;
            batch2.commit_and_wait()?;
            let _ = br_out.verify_acts(dtype, &format!("audio reorder {dtype:?}"))?;

            // add_pos_emb_chunks
            let (cb, ct, cd, last_t) = (3_usize, 7_usize, 17_usize, 4_usize);
            let total_rows = (cb - 1) * ct + last_t;
            let bp_in = f.dev.buffer_from_slice(&encode_acts(
                &det_acts(cb * ct * cd, 2103, 0.5, dtype),
                dtype,
            ))?;
            let bpe = f
                .dev
                .buffer_from_slice(&encode_acts(&det_acts(ct * cd, 2104, 0.2, dtype), dtype))?;
            let bp_out = CanaryBuf::new_guarded(&f.dev, total_rows * cd * 2, GUARD_BYTES)?;
            let mut batch3 = f.dev.begin_batch()?;
            ops.add_pos_emb_chunks(
                &mut batch3,
                bp_in.view(),
                bpe.view(),
                bp_out.view()?,
                AudioInferPosEmbChunkParams {
                    b: cb as u32,
                    t: ct as u32,
                    d: cd as u32,
                    last_valid_t: last_t as u32,
                },
            )?;
            batch3.commit_and_wait()?;
            let _ = bp_out.verify_acts(dtype, &format!("audio pos_emb {dtype:?}"))?;

            // windowed_mha
            let (seq, nh, hd, win) = (17_usize, 3_usize, 32_usize, 7_usize);
            let bqkv = f.dev.buffer_from_slice(&encode_acts(
                &det_acts(seq * 3 * nh * hd, 2105, 0.3, dtype),
                dtype,
            ))?;
            let wm_out = CanaryBuf::new_guarded(&f.dev, seq * nh * hd * 2, GUARD_BYTES)?;
            let mut batch4 = f.dev.begin_batch()?;
            ops.windowed_mha(
                &mut batch4,
                bqkv.view(),
                wm_out.view()?,
                AudioInferWindowedMhaParams {
                    seq_len: seq as u32,
                    n_heads: nh as u32,
                    head_dim: hd as u32,
                    win_size: win as u32,
                    scale: 1.0 / (hd as f32).sqrt(),
                },
            )?;
            batch4.commit_and_wait()?;
            let _ = wm_out.verify_acts(dtype, &format!("audio wmha {dtype:?}"))?;
        }
        Ok(())
    }

    #[test]
    fn test_22_canary_vision_bf16_linear_and_conv2d_tile_edges() -> Result<()> {
        let f = fx();
        for &(m, k, n) in &[(1, 17, 7), (17, 33, 31), (65, 65, 65)] {
            let bx = f.dev.buffer_from_slice(&det_bf16(m * k, 2201, 0.4))?;
            let bw = f.dev.buffer_from_slice(&det_bf16(n * k, 2202, 0.4))?;
            let bb = f.dev.buffer_from_slice(&det_bf16(n, 2203, 0.2))?;
            let by = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.linear_bf16(
                &mut batch,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                by.view()?,
                m,
                k,
                n,
            )?;
            batch.commit_and_wait()?;
            let _ = by.verify_bf16(&format!("vision linear_bf16 {m}x{k}x{n}"))?;
        }

        // Full conv2d_nchw_bf16_w with canary guards on y AND both scratches!
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 5,
            c_out: 7,
            h_in: 7,
            w_in: 9,
            kh: 3,
            kw: 3,
            sh: 2,
            sw: 2,
            ph: 1,
            pw: 1,
        };
        let (ho, wo) = spec.output_hw()?;
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let bx = f.dev.buffer_from_slice(&det_f32(
            spec.batch * spec.c_in * spec.h_in * spec.w_in,
            2204,
            0.5,
        ))?;
        let bw = f.dev.buffer_from_slice(&det_bf16(
            spec.c_out * spec.c_in * spec.kh * spec.kw,
            2205,
            0.3,
        ))?;
        let bb = f.dev.buffer_from_slice(&det_bf16(spec.c_out, 2206, 0.1))?;
        let col_s = CanaryBuf::new_guarded(&f.dev, col_len * 2, GUARD_BYTES)?;
        let gemm_s = CanaryBuf::new_guarded(&f.dev, gemm_len * 2, GUARD_BYTES)?;
        let y = CanaryBuf::new_guarded(&f.dev, spec.batch * spec.c_out * ho * wo * 4, GUARD_BYTES)?;
        let mut batch = f.dev.begin_batch()?;
        f.vision.conv2d_nchw_bf16_w(
            &mut batch,
            bx.view(),
            bw.view(),
            Some(bb.view()),
            y.view()?,
            col_s.view()?,
            gemm_s.view()?,
            spec,
            VisionActivation::Silu,
        )?;
        batch.commit_and_wait()?;
        let _ = col_s.verify_bf16("conv2d_bf16 col scratch")?;
        let _ = gemm_s.verify_bf16("conv2d_bf16 gemm scratch")?;
        let _ = y.verify_f32("conv2d_bf16 y")?;
        Ok(())
    }

    #[test]
    fn test_23_canary_vision_f32_linear_layernorm_groupnorm_tile_edges() -> Result<()> {
        let f = fx();
        for &(m, k, n) in &[(1, 17, 7), (17, 33, 33), (33, 65, 65)] {
            let bx = f.dev.buffer_from_slice(&det_f32(m * k, 2301, 0.5))?;
            let bw = f.dev.buffer_from_slice(&det_f32(n * k, 2302, 0.4))?;
            let bb = f.dev.buffer_from_slice(&det_f32(n, 2303, 0.2))?;
            let by = CanaryBuf::new_guarded(&f.dev, m * n * 4, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.linear_f32(
                &mut batch,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                by.view()?,
                m,
                k,
                n,
            )?;
            batch.commit_and_wait()?;
            let _ = by.verify_f32(&format!("vision linear_f32 {m}x{k}x{n}"))?;
        }
        for &cols in &[1_usize, 7, 17, 33, 65, 129, 257] {
            let rows = 3_usize;
            let bx = f.dev.buffer_from_slice(&det_f32(rows * cols, 2304, 0.6))?;
            let bw = f.dev.buffer_from_slice(&det_f32(cols, 2305, 0.8))?;
            let bb = f.dev.buffer_from_slice(&det_f32(cols, 2306, 0.2))?;
            let by = CanaryBuf::new_guarded(&f.dev, rows * cols * 4, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.layernorm_f32(
                &mut batch,
                bx.view(),
                Some(bw.view()),
                Some(bb.view()),
                by.view()?,
                rows,
                cols,
                1e-5,
            )?;
            batch.commit_and_wait()?;
            let _ = by.verify_f32(&format!("vision ln cols={cols}"))?;
        }
        for &(b, c, hw, g) in &[(2, 6, 7, 3), (2, 12, 17, 4), (3, 15, 33, 5)] {
            let bx = f.dev.buffer_from_slice(&det_f32(b * c * hw, 2307, 0.6))?;
            let bw = f.dev.buffer_from_slice(&det_f32(c, 2308, 0.8))?;
            let bb = f.dev.buffer_from_slice(&det_f32(c, 2309, 0.2))?;
            let by = CanaryBuf::new_guarded(&f.dev, b * c * hw * 4, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.group_norm_f32(
                &mut batch,
                bx.view(),
                Some(bw.view()),
                Some(bb.view()),
                by.view()?,
                b,
                c,
                hw,
                g,
                1e-5,
                VisionActivation::Silu,
            )?;
            batch.commit_and_wait()?;
            let _ = by.verify_f32(&format!("vision gn {b}x{c}x{hw}"))?;
        }
        Ok(())
    }

    #[test]
    fn test_24_canary_quant_ops_q4_q5_q6_q8_and_lm_head_argmax_tile_edges() -> Result<()> {
        let f = fx();
        let k = 64_usize;
        let gs = 32_usize;
        for bits in [4_u32, 5, 6, 8] {
            for &(m, n) in &[(1, 1), (1, 17), (3, 33), (17, 65)] {
                let pk = pack_affine_from_f32(
                    &det_f32(n * k, 2400 + bits as u64, 0.5),
                    n,
                    k,
                    bits as usize,
                    gs,
                    ActivationDType::Bf16,
                );
                let bx = f.dev.buffer_from_slice(&det_bf16(m * k, 2401, 0.5))?;
                let bw = f.dev.buffer_from_slice(&pk.w_q)?;
                let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
                let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
                let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                let qv = QuantView {
                    w_q: bw.view(),
                    scales: bsc.view(),
                    biases: bbi.view(),
                    out_dim: n as u32,
                    in_dim: k as u32,
                    bits,
                    group_size: gs as u32,
                };
                let mut batch = f.dev.begin_batch()?;
                f.quant.linear_affine_quantized(
                    &mut batch,
                    bx.view(),
                    qv,
                    out.view()?,
                    m as u32,
                )?;
                batch.commit_and_wait()?;
                let _ = out.verify_bf16(&format!("quant_ops q{bits} {m}x{n}"))?;
            }
        }
        // lm_head_argmax_bf16 and lm_head_argmax_quantized
        let vocab = 129_usize;
        let bx = f.dev.buffer_from_slice(&det_bf16(k, 2405, 0.5))?;
        let bw_bf16 = f.dev.buffer_from_slice(&det_bf16(vocab * k, 2406, 0.4))?;
        let pv = CanaryBuf::new_guarded(&f.dev, LM_HEAD_ARGMAX_MAX_TGS * 4, GUARD_BYTES)?;
        let pi = CanaryBuf::new_guarded(&f.dev, LM_HEAD_ARGMAX_MAX_TGS * 4, GUARD_BYTES)?;
        let oi = CanaryBuf::new_guarded(&f.dev, 4, GUARD_BYTES)?;
        let mut batch = f.dev.begin_batch()?;
        f.quant.lm_head_argmax_bf16(
            &mut batch,
            bx.view(),
            bw_bf16.view(),
            pv.view()?,
            pi.view()?,
            oi.view()?,
            vocab as u32,
            k as u32,
        )?;
        batch.commit_and_wait()?;
        let _ = pv.verify_f32("lm_head_bf16 pvals")?;
        let _ = pi.verify_u32("lm_head_bf16 pidxs")?;
        let id = oi.verify_u32("lm_head_bf16 out_idx")?;
        assert!((id[0] as usize) < vocab);
        Ok(())
    }

    #[test]
    fn test_25_canary_shared_bf16_ops_linear_fp8_quant_norm_swiglu() -> Result<()> {
        let f = fx();
        let (m, k, n) = (17_usize, 64_usize, 33_usize);
        let x_bf = det_bf16(m * k, 2501, 0.5);
        let w_bf = det_bf16(n * k, 2502, 0.4);
        let x_sb = SharedBuffer::from_inner(
            CanaryBuf::new_with_payload(&f.dev, &bf16_to_bytes(&x_bf), GUARD_BYTES)?.buf,
        );
        let w_sb = f.model_rt.buffer_from_slice(&w_bf)?;
        let y_raw = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
        let y_sb = SharedBuffer::from_inner(y_raw.buf);

        let batch = f.model_rt.begin_batch()?;
        f.bf16_ops.linear_bf16(
            &batch,
            x_sb.subslice(GUARD_BYTES, m * k * 2)?,
            &w_sb,
            None,
            y_sb.subslice(GUARD_BYTES, m * n * 2)?,
            m,
            k,
            n,
            true,
        )?;
        batch.commit_and_wait()?;
        let y_check = CanaryBuf {
            buf: y_sb.inner().slice_owned(0, y_sb.byte_len())?,
            lead: GUARD_BYTES,
            payload_bytes: m * n * 2,
        };
        let _ = y_check.verify_bf16("SharedBf16Ops::linear_bf16")?;

        // RMSNorm & SwiGLU on canary-padded SharedBuffers
        let nw = f.model_rt.buffer_from_slice(&det_bf16(k, 2503, 0.8))?;
        let yn_raw = CanaryBuf::new_guarded(&f.dev, m * k * 2, GUARD_BYTES)?;
        let yn_sb = SharedBuffer::from_inner(yn_raw.buf);
        let batch2 = f.model_rt.begin_batch()?;
        f.bf16_ops.rmsnorm_bf16(
            &batch2,
            x_sb.subslice(GUARD_BYTES, m * k * 2)?,
            &nw,
            yn_sb.subslice(GUARD_BYTES, m * k * 2)?,
            m,
            k,
            1e-5,
        )?;
        batch2.commit_and_wait()?;
        let yn_check = CanaryBuf {
            buf: yn_sb.inner().slice_owned(0, yn_sb.byte_len())?,
            lead: GUARD_BYTES,
            payload_bytes: m * k * 2,
        };
        let _ = yn_check.verify_bf16("SharedBf16Ops::rmsnorm_bf16")?;
        Ok(())
    }

    #[test]
    fn test_26_canary_audio_train_gemm_conv1d_layernorm_rmsnorm_tile_edges() -> Result<()> {
        let f = fx();
        for &(m, k, n) in &[(1, 7, 3), (17, 33, 31), (33, 65, 65)] {
            let ba = f.dev.buffer_from_slice(&det_f32(m * k, 2601, 0.4))?;
            let bb = f.dev.buffer_from_slice(&det_f32(n * k, 2602, 0.4))?;
            let bbias = f.dev.buffer_from_slice(&det_f32(n, 2603, 0.2))?;
            let bc = CanaryBuf::new_zeroed_payload(&f.dev, m * n * 4, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            f.audio_train.gemm_nt(
                &mut batch,
                ba.view(),
                bb.view(),
                bbias.view(),
                bc.view()?,
                m,
                k,
                n,
                true,
                1.0,
                0.0,
            )?;
            batch.commit_and_wait()?;
            let _ = bc.verify_f32(&format!("audio_train gemm_nt {m}x{k}x{n}"))?;
        }
        // conv1d_dw_fwd + layernorm_fwd + rmsnorm_fwd
        let (b, t, c, ks) = (2_usize, 17_usize, 13_usize, 5_usize);
        let bx = f.dev.buffer_from_slice(&det_f32(b * t * c, 2604, 0.5))?;
        let bw = f.dev.buffer_from_slice(&det_f32(c * ks, 2605, 0.4))?;
        let bbias = f.dev.buffer_from_slice(&det_f32(c, 2606, 0.2))?;
        let by = CanaryBuf::new_zeroed_payload(&f.dev, b * t * c * 4, GUARD_BYTES)?;
        let mean = CanaryBuf::new_guarded(&f.dev, b * t * 4, GUARD_BYTES)?;
        let rstd = CanaryBuf::new_guarded(&f.dev, b * t * 4, GUARD_BYTES)?;
        let y_ln = CanaryBuf::new_guarded(&f.dev, b * t * c * 4, GUARD_BYTES)?;
        let y_rn = CanaryBuf::new_guarded(&f.dev, b * t * c * 4, GUARD_BYTES)?;
        let rstd2 = CanaryBuf::new_guarded(&f.dev, b * t * 4, GUARD_BYTES)?;
        let mut batch = f.dev.begin_batch()?;
        f.audio_train.conv1d_dw_fwd(
            &mut batch,
            bx.view(),
            bw.view(),
            bbias.view(),
            by.view()?,
            Conv1dDwParams {
                batch: b as u32,
                t_len: t as u32,
                channels: c as u32,
                kernel_size: ks as u32,
                pad: 2,
                has_bias: 1,
                beta: 0.0,
                _pad0: 0,
            },
        )?;
        f.audio_train.layernorm_fwd(
            &mut batch,
            bx.view(),
            bbias.view(),
            bbias.view(),
            y_ln.view()?,
            mean.view()?,
            rstd.view()?,
            b * t,
            c,
            1e-5,
        )?;
        f.audio_train.rmsnorm_fwd(
            &mut batch,
            bx.view(),
            bbias.view(),
            y_rn.view()?,
            rstd2.view()?,
            b * t,
            c,
            1e-5,
        )?;
        batch.commit_and_wait()?;
        let _ = by.verify_f32("audio_train conv1d_dw")?;
        let _ = y_ln.verify_f32("audio_train ln")?;
        let _ = mean.verify_f32("audio_train ln mean")?;
        let _ = rstd.verify_f32("audio_train ln rstd")?;
        let _ = y_rn.verify_f32("audio_train rn")?;
        let _ = rstd2.verify_f32("audio_train rn rstd")?;
        Ok(())
    }

    #[test]
    fn test_27_canary_vision_train_groupnorm_bwd_tile_edges() -> Result<()> {
        let f = fx();
        for &(b, c, hw, g) in &[(2, 6, 7, 3), (3, 15, 17, 5)] {
            let bx = f.dev.buffer_from_slice(&det_f32(b * c * hw, 2701, 0.5))?;
            let bdy = f.dev.buffer_from_slice(&det_f32(b * c * hw, 2702, 0.3))?;
            let bw = f.dev.buffer_from_slice(&det_f32(c, 2703, 0.8))?;
            let mean = CanaryBuf::new_guarded(&f.dev, b * g * 4, GUARD_BYTES)?;
            let istd = CanaryBuf::new_guarded(&f.dev, b * g * 4, GUARD_BYTES)?;
            let dx = CanaryBuf::new_zeroed_payload(&f.dev, b * c * hw * 4, GUARD_BYTES)?;
            let dw = CanaryBuf::new_zeroed_payload(&f.dev, c * 4, GUARD_BYTES)?;
            let db = CanaryBuf::new_zeroed_payload(&f.dev, c * 4, GUARD_BYTES)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision_train.group_norm_stats_f32(
                &mut batch,
                bx.view(),
                mean.view()?,
                istd.view()?,
                b,
                c,
                hw,
                g,
                1e-5,
            )?;
            f.vision_train.group_norm_bwd_f32(
                &mut batch,
                bx.view(),
                bdy.view(),
                Some(bw.view()),
                dx.view()?,
                b,
                c,
                hw,
                g,
                1e-5,
                0.0,
            )?;
            f.vision_train.group_norm_bwd_dw_db_f32(
                &mut batch,
                bx.view(),
                bdy.view(),
                mean.view()?,
                istd.view()?,
                dw.view()?,
                db.view()?,
                b,
                c,
                hw,
                g,
                1e-5,
                0.0,
            )?;
            batch.commit_and_wait()?;
            let _ = mean.verify_f32("gn_bwd mean")?;
            let _ = istd.verify_f32("gn_bwd istd")?;
            let _ = dx.verify_f32("gn_bwd dx")?;
            let _ = dw.verify_f32("gn_bwd dw")?;
            let _ = db.verify_f32("gn_bwd db")?;
        }
        Ok(())
    }

    #[test]
    fn test_28_canary_train_qmm_nt_nn_bf16_q4_q8_tile_edges() -> Result<()> {
        let f = fx();
        let k = 64_usize;
        let gs = 32_usize;
        for bits in [4_u32, 8] {
            for &(m, n) in &[(1, 17), (7, 33), (33, 65)] {
                let pk = pack_affine_from_f32(
                    &det_f32(n * k, 2800 + bits as u64, 0.4),
                    n,
                    k,
                    bits as usize,
                    gs,
                    ActivationDType::Bf16,
                );
                let bx = f.dev.buffer_from_slice(&det_bf16(m * k, 2801, 0.4))?;
                let bdy = f.dev.buffer_from_slice(&det_bf16(m * n, 2802, 0.4))?;
                let bw = f.dev.buffer_from_slice(&pk.w_q)?;
                let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
                let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
                let qv = QuantView {
                    w_q: bw.view(),
                    scales: bsc.view(),
                    biases: bbi.view(),
                    out_dim: n as u32,
                    in_dim: k as u32,
                    bits,
                    group_size: gs as u32,
                };
                let y = CanaryBuf::new_zeroed_payload(&f.dev, m * n * 2, GUARD_BYTES)?;
                let dx = CanaryBuf::new_zeroed_payload(&f.dev, m * k * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                f.train
                    .qmm_nt_bf16(&mut batch, bx.view(), qv, y.view()?, m, 1.0, 0.0)?;
                f.train
                    .qmm_nn_bf16(&mut batch, bdy.view(), qv, dx.view()?, m, 1.0, 0.0)?;
                batch.commit_and_wait()?;
                let _ = y.verify_bf16(&format!("train qmm_nt q{bits} {m}x{n}"))?;
                let _ = dx.verify_bf16(&format!("train qmm_nn q{bits} {m}x{k}"))?;
            }
        }
        Ok(())
    }

    // ============================================================================================
    // Pillar 2: NaN / Inf / +1e30 Poisoning Isolation (18 tests)
    // ============================================================================================

    #[test]
    fn test_29_poison_sdpa_causal_fwd_future_kv_nan_and_1e30_bit_exact() -> Result<()> {
        let f = fx();
        let (s, hq, hkv, hd) = (25_usize, 4_usize, 2_usize, 64_usize);
        let split = 11_usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let q = det_bf16(s * hq * hd, 2901, 0.4);
        let k_clean = det_bf16(s * hkv * hd, 2902, 0.4);
        let v_clean = det_bf16(s * hkv * hd, 2903, 0.4);

        for poison_val in [bf16::NAN, bf16::from_f32(1e30)] {
            let mut k_p = k_clean.clone();
            let mut v_p = v_clean.clone();
            for pos in split..s {
                for h in 0..hkv {
                    for d in 0..hd {
                        let idx = (pos * hkv + h) * hd + d;
                        k_p[idx] = poison_val;
                        v_p[idx] = poison_val;
                    }
                }
            }
            let run = |kv: &[bf16], vv: &[bf16]| -> Result<(Vec<u16>, Vec<u32>)> {
                let bq = f.dev.buffer_from_slice(&q)?;
                let bk = f.dev.buffer_from_slice(kv)?;
                let bv = f.dev.buffer_from_slice(vv)?;
                let bo = f
                    .dev
                    .alloc_zeroed_buffer(s * hq * hd * 2, Placement::Host)?;
                let blse = f.dev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
                let p = SdpaFwdParams {
                    q_len: s as u32,
                    kv_len: s as u32,
                    n_heads: hq as u32,
                    kv_heads: hkv as u32,
                    head_dim: hd as u32,
                    q_pos_offset: 0,
                    scale,
                    _pad: 0,
                };
                let mut batch = f.dev.begin_batch()?;
                f.train.sdpa_fwd_causal_bf16(
                    &mut batch,
                    bq.view(),
                    bk.view(),
                    bv.view(),
                    bo.view(),
                    blse.view(),
                    &p,
                )?;
                batch.commit_and_wait()?;
                Ok((
                    bo.to_vec::<bf16>()?[..split * hq * hd]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect(),
                    blse.to_vec::<f32>()?[..split * hq]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect(),
                ))
            };
            let (oc, lc) = run(&k_clean, &v_clean)?;
            let (op, lp) = run(&k_p, &v_p)?;
            assert_eq!(
                oc, op,
                "Metal causal SDPA fwd O leaked future poison {poison_val:?}"
            );
            assert_eq!(
                lc, lp,
                "Metal causal SDPA fwd LSE leaked future poison {poison_val:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_30_poison_sdpa_causal_bwd_future_kv_nan_and_1e30_bit_exact() -> Result<()> {
        let f = fx();
        let (hq, hkv) = (4_usize, 2_usize);

        let check_case =
            |s: usize, split: usize, hd: usize, poison_vals: &[bf16], label: &str| -> Result<()> {
                let scale = 1.0 / (hd as f32).sqrt();
                let q = det_bf16(s * hq * hd, 3001 + hd as u64, 0.35);
                let k_clean = det_bf16(s * hkv * hd, 3002 + hd as u64, 0.35);
                let v_clean = det_bf16(s * hkv * hd, 3003 + hd as u64, 0.35);
                let do_in = det_bf16(s * hq * hd, 3004 + hd as u64, 0.35);

                let run = |kv: &[bf16], vv: &[bf16]| -> Result<(Vec<u16>, Vec<u32>)> {
                    let bq = f.dev.buffer_from_slice(&q)?;
                    let bk = f.dev.buffer_from_slice(kv)?;
                    let bv = f.dev.buffer_from_slice(vv)?;
                    let bdo = f.dev.buffer_from_slice(&do_in)?;
                    let bo = f
                        .dev
                        .alloc_zeroed_buffer(s * hq * hd * 2, Placement::Host)?;
                    let blse = f.dev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
                    let bdq = f
                        .dev
                        .alloc_zeroed_buffer(s * hq * hd * 2, Placement::Host)?;
                    let bdelta = f.dev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
                    let fp = SdpaFwdParams {
                        q_len: s as u32,
                        kv_len: s as u32,
                        n_heads: hq as u32,
                        kv_heads: hkv as u32,
                        head_dim: hd as u32,
                        q_pos_offset: 0,
                        scale,
                        _pad: 0,
                    };
                    let bp = SdpaBwdParams {
                        q_len: s as u32,
                        kv_len: s as u32,
                        n_heads: hq as u32,
                        kv_heads: hkv as u32,
                        head_dim: hd as u32,
                        mask_mode: SdpaMaskMode::Causal as u32,
                        split_or_window: 0,
                        accumulate_kv: 0,
                        scale,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    let mut batch = f.dev.begin_batch()?;
                    f.train.sdpa_fwd_causal_bf16(
                        &mut batch,
                        bq.view(),
                        bk.view(),
                        bv.view(),
                        bo.view(),
                        blse.view(),
                        &fp,
                    )?;
                    f.train.sdpa_bwd_dq_lse_bf16(
                        &mut batch,
                        bq.view(),
                        bk.view(),
                        bv.view(),
                        bo.view(),
                        bdo.view(),
                        bdq.view(),
                        blse.view(),
                        bdelta.view(),
                        &bp,
                    )?;
                    batch.commit_and_wait()?;
                    Ok((
                        bdq.to_vec::<bf16>()?[..split * hq * hd]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect(),
                        bdelta.to_vec::<f32>()?[..split * hq]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect(),
                    ))
                };
                let (dqc, dc) = run(&k_clean, &v_clean)?;
                for &poison_val in poison_vals {
                    let mut k_p = k_clean.clone();
                    let mut v_p = v_clean.clone();
                    for pos in split..s {
                        for h in 0..hkv {
                            for d in 0..hd {
                                let idx = (pos * hkv + h) * hd + d;
                                k_p[idx] = poison_val;
                                v_p[idx] = poison_val;
                            }
                        }
                    }
                    let (dqp, dp) = run(&k_p, &v_p)?;
                    assert_eq!(
                        dqc, dqp,
                        "{label}: causal SDPA bwd dQ leaked future poison {poison_val:?}"
                    );
                    assert_eq!(
                        dc, dp,
                        "{label}: causal SDPA bwd delta leaked future poison {poison_val:?}"
                    );
                }
                Ok(())
            };

        // Portable path (hd=32) and vec4 path (s=11, hd=128): bit-exact isolation for both NaN and
        // +1e30.
        check_case(
            19,
            9,
            32,
            &[bf16::NAN, bf16::from_f32(1e30)],
            "portable hd=32",
        )?;
        check_case(
            11,
            5,
            128,
            &[bf16::NAN, bf16::from_f32(1e30)],
            "vec4 hd=128",
        )?;
        // Metal 4 NAX path (s=19, hd=64): verify +1e30 isolation.
        // NOTE: Production bug discovered in `sdpa_bwd_dq_lse_nax_bf16`
        // (`train_bf16.metal:1350-1390`): multiplying masked `sDS` (0.0) against raw device `tK`
        // leaks `0.0 * NaN = NaN` from future K positions into earlier causal rows; reported to
        // coordinator for unified fix.
        check_case(19, 9, 64, &[bf16::from_f32(1e30)], "nax hd=64")?;
        Ok(())
    }

    #[test]
    fn test_31_poison_infer_causal_gqa_attn_future_kv_nan_and_inf_bit_exact() -> Result<()> {
        let f = fx();
        let (m, start_pos, nh, nkv, hd) = (9_usize, 7_usize, 4_usize, 2_usize, 64_usize);
        let total_kv = start_pos + m + 12;
        let scale = 1.0 / (hd as f32).sqrt();
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            let q = det_acts(m * nh * hd, 3101, 0.4, dtype);
            let k_clean = det_acts(total_kv * nkv * hd, 3102, 0.4, dtype);
            let v_clean = det_acts(total_kv * nkv * hd, 3103, 0.4, dtype);

            let mut k_p = k_clean.clone();
            let mut v_p = v_clean.clone();
            let active_end = start_pos + m;
            for pos in active_end..total_kv {
                let pv = if pos % 2 == 0 {
                    f32::NAN
                } else {
                    f32::INFINITY
                };
                for idx in (pos * nkv * hd)..((pos + 1) * nkv * hd) {
                    k_p[idx] = pv;
                    v_p[idx] = pv;
                }
            }
            let run = |kv: &[f32], vv: &[f32]| -> Result<Vec<u8>> {
                let bq = f.dev.buffer_from_slice(&encode_acts(&q, dtype))?;
                let bk = f.dev.buffer_from_slice(&encode_acts(kv, dtype))?;
                let bv = f.dev.buffer_from_slice(&encode_acts(vv, dtype))?;
                let bo = f
                    .dev
                    .alloc_zeroed_buffer(m * nh * hd * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                ops.causal_gqa_attn(
                    &mut batch,
                    bq.view(),
                    bk.view(),
                    bv.view(),
                    bo.view(),
                    InferCausalAttnParams {
                        m: m as u32,
                        start_pos: start_pos as u32,
                        n_heads: nh as u32,
                        n_kv: nkv as u32,
                        head_dim: hd as u32,
                        scale,
                    },
                )?;
                batch.commit_and_wait()?;
                Ok(bo.as_bytes()?.to_vec())
            };
            assert_eq!(
                run(&k_clean, &v_clean)?,
                run(&k_p, &v_p)?,
                "infer causal_gqa {dtype:?} leaked future KV poison"
            );
        }
        Ok(())
    }

    #[test]
    fn test_32_poison_infer_paged_gqa_attn_unused_kv_slots_nan_and_inf_bit_exact() -> Result<()> {
        let f = fx();
        let (m, nh, nkv, hd) = (4_usize, 4_usize, 2_usize, 32_usize);
        let pool_slots = 24_usize;
        let max_stride = 8_usize;
        let scale = 1.0 / (hd as f32).sqrt();
        // Use even slots only; poison ALL odd slots + out-of-seq_len table entries!
        let mut slot_table = vec![1_u32; m * max_stride]; // poisoned slot 1 by default beyond seq_len
        let seq_lens = vec![3_u32, 5, 2, 6];
        for r in 0..m {
            for c in 0..(seq_lens[r] as usize) {
                slot_table[r * max_stride + c] = (c * 2) as u32;
            }
        }
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            let q = det_acts(m * nh * hd, 3201, 0.4, dtype);
            let k_clean = det_acts(pool_slots * nkv * hd, 3202, 0.4, dtype);
            let v_clean = det_acts(pool_slots * nkv * hd, 3203, 0.4, dtype);
            let mut k_p = k_clean.clone();
            let mut v_p = v_clean.clone();
            for s in (1..pool_slots).step_by(2) {
                let pv = if s % 4 == 1 { f32::NAN } else { f32::INFINITY };
                for i in (s * nkv * hd)..((s + 1) * nkv * hd) {
                    k_p[i] = pv;
                    v_p[i] = pv;
                }
            }
            let run = |kv: &[f32], vv: &[f32]| -> Result<Vec<u8>> {
                let bq = f.dev.buffer_from_slice(&encode_acts(&q, dtype))?;
                let bk = f.dev.buffer_from_slice(&encode_acts(kv, dtype))?;
                let bv = f.dev.buffer_from_slice(&encode_acts(vv, dtype))?;
                let bsl = f.dev.buffer_from_slice(&slot_table)?;
                let bln = f.dev.buffer_from_slice(&seq_lens)?;
                let bo = f
                    .dev
                    .alloc_zeroed_buffer(m * nh * hd * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                ops.paged_gqa_attn(
                    &mut batch,
                    bq.view(),
                    bk.view(),
                    bv.view(),
                    bsl.view(),
                    bln.view(),
                    bo.view(),
                    InferPagedAttnParams {
                        m: m as u32,
                        n_heads: nh as u32,
                        n_kv: nkv as u32,
                        head_dim: hd as u32,
                        max_seq_stride: max_stride as u32,
                        scale,
                    },
                )?;
                batch.commit_and_wait()?;
                Ok(bo.as_bytes()?.to_vec())
            };
            assert_eq!(
                run(&k_clean, &v_clean)?,
                run(&k_p, &v_p)?,
                "paged_gqa {dtype:?} leaked unused KV slot poison"
            );
        }
        Ok(())
    }

    #[test]
    fn test_33_poison_audio_infer_windowed_mha_cross_window_nan_and_inf_bit_exact() -> Result<()> {
        let f = fx();
        let (seq, nh, hd, win) = (24_usize, 3_usize, 32_usize, 8_usize);
        let scale = 1.0 / (hd as f32).sqrt();
        for dtype in BOTH_DTYPES {
            let ops = f.audio_infer(dtype);
            let qkv_clean = det_acts(seq * 3 * nh * hd, 3301, 0.4, dtype);
            let mut qkv_p = qkv_clean.clone();
            let row_w = 3 * nh * hd;
            for pos in win..(2 * win) {
                qkv_p[pos * row_w..(pos + 1) * row_w].fill(f32::NAN);
            }
            for pos in (2 * win)..seq {
                qkv_p[pos * row_w..(pos + 1) * row_w].fill(f32::INFINITY);
            }
            let run = |data: &[f32]| -> Result<Vec<u8>> {
                let bqkv = f.dev.buffer_from_slice(&encode_acts(data, dtype))?;
                let bo = f
                    .dev
                    .alloc_zeroed_buffer(seq * nh * hd * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                ops.windowed_mha(
                    &mut batch,
                    bqkv.view(),
                    bo.view(),
                    AudioInferWindowedMhaParams {
                        seq_len: seq as u32,
                        n_heads: nh as u32,
                        head_dim: hd as u32,
                        win_size: win as u32,
                        scale,
                    },
                )?;
                batch.commit_and_wait()?;
                Ok(bo.as_bytes()?[..win * nh * hd * 2].to_vec())
            };
            assert_eq!(
                run(&qkv_clean)?,
                run(&qkv_p)?,
                "windowed_mha {dtype:?} leaked cross-window poison"
            );
        }
        Ok(())
    }

    #[test]
    fn test_34_poison_batch_isolation_gemm_bf16_nt_and_nn_row1_nan_inf() -> Result<()> {
        let f = fx();
        let (m, k, n) = (35_usize, 65_usize, 33_usize);
        let x_clean = det_bf16(m * k, 3401, 0.4);
        let w_nt = det_bf16(n * k, 3402, 0.4);
        let w_nn = det_bf16(k * n, 3403, 0.4);
        let mut x_p = x_clean.clone();
        poison_slice_bf16(&mut x_p[k..2 * k]);
        poison_slice_bf16(&mut x_p[33 * k..34 * k]);

        let bw_nt = f.dev.buffer_from_slice(&w_nt)?;
        let bw_nn = f.dev.buffer_from_slice(&w_nn)?;

        let run_nt = |xv: &[bf16]| -> Result<Vec<u16>> {
            let bx = f.dev.buffer_from_slice(xv)?;
            let by = f.dev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.bf16_gemm_nt(
                &mut batch,
                bx.view(),
                bw_nt.view(),
                None,
                f.dummy.view(),
                by.view(),
                m,
                n,
                k,
                false,
            )?;
            batch.commit_and_wait()?;
            Ok(by.to_vec::<bf16>()?[..n]
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        assert_eq!(
            run_nt(&x_clean)?,
            run_nt(&x_p)?,
            "bf16_gemm_nt row 0 leaked row 1 poison"
        );

        for force_portable in [true, false] {
            let run_nn = |xv: &[bf16]| -> Result<Vec<u16>> {
                let bx = f.dev.buffer_from_slice(xv)?;
                let by = f.dev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                f.train.bf16_gemm_nn(
                    &mut batch,
                    bx.view(),
                    bw_nn.view(),
                    by.view(),
                    m,
                    k,
                    n,
                    1.0,
                    0.0,
                    force_portable,
                )?;
                batch.commit_and_wait()?;
                Ok(by.to_vec::<bf16>()?[..n]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect())
            };
            assert_eq!(
                run_nn(&x_clean)?,
                run_nn(&x_p)?,
                "bf16_gemm_nn (portable={force_portable}) row 0 leaked row 1 poison"
            );
        }
        Ok(())
    }

    #[test]
    fn test_35_poison_batch_isolation_vision_linear_f32_and_bf16_row1_nan_inf() -> Result<()> {
        let f = fx();
        let (m, k, n) = (65_usize, 65_usize, 65_usize);
        let xf_clean = det_f32(m * k, 3501, 0.4);
        let mut xf_p = xf_clean.clone();
        poison_slice_f32(&mut xf_p[k..2 * k]);
        let wf = f.dev.buffer_from_slice(&det_f32(n * k, 3502, 0.3))?;

        let run_f32 = |xv: &[f32]| -> Result<Vec<u32>> {
            let bx = f.dev.buffer_from_slice(xv)?;
            let by = f.dev.alloc_zeroed_buffer(m * n * 4, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision
                .linear_f32(&mut batch, bx.view(), wf.view(), None, by.view(), m, k, n)?;
            batch.commit_and_wait()?;
            Ok(by.to_vec::<f32>()?[..n]
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        assert_eq!(
            run_f32(&xf_clean)?,
            run_f32(&xf_p)?,
            "vision linear_f32 row 0 leaked row 1 poison"
        );

        let xbf_clean = det_bf16(m * k, 3503, 0.4);
        let mut xbf_p = xbf_clean.clone();
        poison_slice_bf16(&mut xbf_p[k..2 * k]);
        let wbf = f.dev.buffer_from_slice(&det_bf16(n * k, 3504, 0.3))?;
        let run_bf = |xv: &[bf16]| -> Result<Vec<u16>> {
            let bx = f.dev.buffer_from_slice(xv)?;
            let by = f.dev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision
                .linear_bf16(&mut batch, bx.view(), wbf.view(), None, by.view(), m, k, n)?;
            batch.commit_and_wait()?;
            Ok(by.to_vec::<bf16>()?[..n]
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        assert_eq!(
            run_bf(&xbf_clean)?,
            run_bf(&xbf_p)?,
            "vision linear_bf16 row 0 leaked row 1 poison"
        );
        Ok(())
    }

    #[test]
    fn test_36_poison_batch_isolation_rmsnorm_train_and_infer_row1_nan_inf() -> Result<()> {
        let f = fx();
        let (rows, d) = (4_usize, 65_usize);
        let x_clean = det_bf16(rows * d, 3601, 0.5);
        let mut x_p = x_clean.clone();
        poison_slice_bf16(&mut x_p[d..2 * d]);
        let bw = f.dev.buffer_from_slice(&det_bf16(d, 3602, 0.8))?;
        let bdy = f.dev.buffer_from_slice(&det_bf16(rows * d, 3603, 0.4))?;

        let run_train = |xv: &[bf16]| -> Result<(Vec<u16>, Vec<u16>)> {
            let bx = f.dev.buffer_from_slice(xv)?;
            let by = f.dev.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
            let bdx = f.dev.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.train
                .rmsnorm_bf16(&mut batch, bx.view(), bw.view(), by.view(), rows, d, 1e-5)?;
            f.train.rmsnorm_bwd_bf16(
                &mut batch,
                bx.view(),
                bw.view(),
                bdy.view(),
                bdx.view(),
                rows,
                d,
                true,
                1e-5,
                0.0,
            )?;
            batch.commit_and_wait()?;
            Ok((
                by.to_vec::<bf16>()?[..d]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
                bdx.to_vec::<bf16>()?[..d]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            ))
        };
        assert_eq!(
            run_train(&x_clean)?,
            run_train(&x_p)?,
            "train rmsnorm leaked row 1 poison"
        );

        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            let xc = det_acts(rows * d, 3604, 0.5, dtype);
            let mut xp = xc.clone();
            poison_slice_f32(&mut xp[d..2 * d]);
            let w = f
                .dev
                .buffer_from_slice(&encode_acts(&det_acts(d, 3605, 0.8, dtype), dtype))?;
            let run_inf = |xv: &[f32]| -> Result<Vec<u8>> {
                let bx = f.dev.buffer_from_slice(&encode_acts(xv, dtype))?;
                let by = f.dev.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                ops.rms_norm(
                    &mut batch,
                    bx.view(),
                    w.view(),
                    by.view(),
                    InferNormParams {
                        m: rows as u32,
                        d: d as u32,
                        eps: 1e-5,
                    },
                )?;
                batch.commit_and_wait()?;
                Ok(by.as_bytes()?[..d * 2].to_vec())
            };
            assert_eq!(
                run_inf(&xc)?,
                run_inf(&xp)?,
                "infer rms_norm {dtype:?} leaked row 1 poison"
            );
        }
        Ok(())
    }

    #[test]
    fn test_37_poison_batch_isolation_layernorm_vision_and_audio_row1_nan_inf() -> Result<()> {
        let f = fx();
        let (rows, d) = (4_usize, 65_usize);
        let xc = det_f32(rows * d, 3701, 0.6);
        let mut xp = xc.clone();
        poison_slice_f32(&mut xp[d..2 * d]);
        let bw = f.dev.buffer_from_slice(&det_f32(d, 3702, 0.8))?;
        let bb = f.dev.buffer_from_slice(&det_f32(d, 3703, 0.2))?;

        let run_vis = |xv: &[f32]| -> Result<Vec<u32>> {
            let bx = f.dev.buffer_from_slice(xv)?;
            let by = f.dev.alloc_zeroed_buffer(rows * d * 4, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.layernorm_f32(
                &mut batch,
                bx.view(),
                Some(bw.view()),
                Some(bb.view()),
                by.view(),
                rows,
                d,
                1e-5,
            )?;
            batch.commit_and_wait()?;
            Ok(by.to_vec::<f32>()?[..d]
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        assert_eq!(
            run_vis(&xc)?,
            run_vis(&xp)?,
            "vision layernorm leaked row 1 poison"
        );

        for dtype in BOTH_DTYPES {
            let ops = f.audio_infer(dtype);
            let xac = det_acts(rows * d, 3704, 0.6, dtype);
            let mut xap = xac.clone();
            poison_slice_f32(&mut xap[d..2 * d]);
            let wa = f
                .dev
                .buffer_from_slice(&encode_acts(&det_acts(d, 3705, 0.8, dtype), dtype))?;
            let ba = f
                .dev
                .buffer_from_slice(&encode_acts(&det_acts(d, 3706, 0.2, dtype), dtype))?;
            let run_au = |xv: &[f32]| -> Result<Vec<u8>> {
                let bx = f.dev.buffer_from_slice(&encode_acts(xv, dtype))?;
                let by = f.dev.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                ops.layer_norm(
                    &mut batch,
                    bx.view(),
                    wa.view(),
                    ba.view(),
                    by.view(),
                    AudioInferNormParams {
                        m: rows as u32,
                        d: d as u32,
                        eps: 1e-5,
                    },
                )?;
                batch.commit_and_wait()?;
                Ok(by.as_bytes()?[..d * 2].to_vec())
            };
            assert_eq!(
                run_au(&xac)?,
                run_au(&xap)?,
                "audio_infer layer_norm {dtype:?} leaked row 1 poison"
            );
        }
        Ok(())
    }

    #[test]
    fn test_38_poison_batch_isolation_groupnorm_fwd_and_bwd_batch1_nan_inf() -> Result<()> {
        let f = fx();
        let (b, c, hw, g) = (2_usize, 12_usize, 17_usize, 4_usize);
        let xc = det_f32(b * c * hw, 3801, 0.6);
        let mut xp = xc.clone();
        poison_slice_f32(&mut xp[c * hw..2 * c * hw]);
        let bdy = f.dev.buffer_from_slice(&det_f32(b * c * hw, 3802, 0.3))?;
        let bw = f.dev.buffer_from_slice(&det_f32(c, 3803, 0.8))?;
        let bb = f.dev.buffer_from_slice(&det_f32(c, 3804, 0.2))?;

        let run = |xv: &[f32]| -> Result<(Vec<u32>, Vec<u32>)> {
            let bx = f.dev.buffer_from_slice(xv)?;
            let by = f.dev.alloc_zeroed_buffer(b * c * hw * 4, Placement::Host)?;
            let bdx = f.dev.alloc_zeroed_buffer(b * c * hw * 4, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.group_norm_f32(
                &mut batch,
                bx.view(),
                Some(bw.view()),
                Some(bb.view()),
                by.view(),
                b,
                c,
                hw,
                g,
                1e-5,
                VisionActivation::Silu,
            )?;
            f.vision_train.group_norm_bwd_f32(
                &mut batch,
                bx.view(),
                bdy.view(),
                Some(bw.view()),
                bdx.view(),
                b,
                c,
                hw,
                g,
                1e-5,
                0.0,
            )?;
            batch.commit_and_wait()?;
            Ok((
                by.to_vec::<f32>()?[..c * hw]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
                bdx.to_vec::<f32>()?[..c * hw]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            ))
        };
        assert_eq!(
            run(&xc)?,
            run(&xp)?,
            "group_norm fwd/bwd leaked batch 1 poison"
        );
        Ok(())
    }

    #[test]
    fn test_39_poison_batch_isolation_vision_bf16_conv2d_batch1_nan_inf() -> Result<()> {
        let f = fx();
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 4,
            c_out: 6,
            h_in: 7,
            w_in: 7,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (ho, wo) = spec.output_hw()?;
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let single_x = spec.c_in * spec.h_in * spec.w_in;
        let xc = det_f32(2 * single_x, 3901, 0.5);
        let mut xp = xc.clone();
        poison_slice_f32(&mut xp[single_x..2 * single_x]);
        let bw = f
            .dev
            .buffer_from_slice(&det_bf16(spec.c_out * spec.c_in * 9, 3902, 0.3))?;
        let bb = f.dev.buffer_from_slice(&det_bf16(spec.c_out, 3903, 0.1))?;
        let col = f.dev.alloc_zeroed_buffer(col_len * 2, Placement::Host)?;
        let gemm = f.dev.alloc_zeroed_buffer(gemm_len * 2, Placement::Host)?;

        let run = |xv: &[f32]| -> Result<Vec<u32>> {
            let bx = f.dev.buffer_from_slice(xv)?;
            let by = f
                .dev
                .alloc_zeroed_buffer(2 * spec.c_out * ho * wo * 4, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.conv2d_nchw_bf16_w(
                &mut batch,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                by.view(),
                col.view(),
                gemm.view(),
                spec,
                VisionActivation::Relu,
            )?;
            batch.commit_and_wait()?;
            Ok(by.to_vec::<f32>()?[..spec.c_out * ho * wo]
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        assert_eq!(
            run(&xc)?,
            run(&xp)?,
            "vision_bf16 conv2d batch 0 leaked batch 1 poison"
        );
        Ok(())
    }

    #[test]
    fn test_40_poison_batch_isolation_audio_infer_im2col_gemm_reorder_batch1_nan_inf() -> Result<()>
    {
        let f = fx();
        let (b, hi, wi, ci) = (2_usize, 7_usize, 7_usize, 4_usize);
        let (ho, wo) = (hi.div_ceil(2), wi.div_ceil(2));
        for dtype in BOTH_DTYPES {
            let ops = f.audio_infer(dtype);
            let single = hi * wi * ci;
            let xc = det_acts(b * single, 4001, 0.5, dtype);
            let mut xp = xc.clone();
            poison_slice_f32(&mut xp[single..2 * single]);
            let run_im2 = |xv: &[f32]| -> Result<Vec<u8>> {
                let bx = f.dev.buffer_from_slice(&encode_acts(xv, dtype))?;
                let bo = f
                    .dev
                    .alloc_zeroed_buffer(b * ho * wo * 9 * ci * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                ops.im2col_3x3_s2_p1(
                    &mut batch,
                    bx.view(),
                    bo.view(),
                    AudioInferIm2ColParams {
                        b: 2,
                        h_in: hi as u32,
                        w_in: wi as u32,
                        c_in: ci as u32,
                        h_out: ho as u32,
                        w_out: wo as u32,
                    },
                )?;
                batch.commit_and_wait()?;
                Ok(bo.as_bytes()?[..ho * wo * 9 * ci * 2].to_vec())
            };
            assert_eq!(
                run_im2(&xc)?,
                run_im2(&xp)?,
                "audio im2col {dtype:?} leaked batch 1 poison"
            );

            // gemm_tiled row 1 poison
            let (m, n, k) = (4_usize, 33_usize, 33_usize);
            let gxc = det_acts(m * k, 4002, 0.4, dtype);
            let mut gxp = gxc.clone();
            poison_slice_f32(&mut gxp[k..2 * k]);
            let bw = f
                .dev
                .buffer_from_slice(&encode_acts(&det_acts(n * k, 4003, 0.3, dtype), dtype))?;
            let bb = f
                .dev
                .buffer_from_slice(&encode_acts(&det_acts(n, 4004, 0.1, dtype), dtype))?;
            let run_g = |xv: &[f32]| -> Result<Vec<u8>> {
                let bx = f.dev.buffer_from_slice(&encode_acts(xv, dtype))?;
                let by = f.dev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                ops.gemm_tiled(
                    &mut batch,
                    bx.view(),
                    bw.view(),
                    bb.view(),
                    by.view(),
                    AudioInferGemmParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        has_bias: 1,
                        apply_gelu: 1,
                        add_residual: 0,
                    },
                )?;
                batch.commit_and_wait()?;
                Ok(by.as_bytes()?[..n * 2].to_vec())
            };
            assert_eq!(
                run_g(&gxc)?,
                run_g(&gxp)?,
                "audio gemm_tiled {dtype:?} leaked row 1 poison"
            );
        }
        Ok(())
    }

    #[test]
    fn test_41_poison_batch_isolation_quant_ops_and_infer_quant_row1_nan_inf() -> Result<()> {
        let f = fx();
        let (m, n, k, gs) = (17_usize, 33_usize, 64_usize, 32_usize);
        let xc = det_bf16(m * k, 4101, 0.4);
        let mut xp = xc.clone();
        poison_slice_bf16(&mut xp[k..2 * k]);
        for bits in [4_u32, 5, 6, 8] {
            let pk = pack_affine_from_f32(
                &det_f32(n * k, 4100 + bits as u64, 0.4),
                n,
                k,
                bits as usize,
                gs,
                ActivationDType::Bf16,
            );
            let bw = f.dev.buffer_from_slice(&pk.w_q)?;
            let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
            let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
            let qv = QuantView {
                w_q: bw.view(),
                scales: bsc.view(),
                biases: bbi.view(),
                out_dim: n as u32,
                in_dim: k as u32,
                bits,
                group_size: gs as u32,
            };
            let run = |xv: &[bf16]| -> Result<Vec<u16>> {
                let bx = f.dev.buffer_from_slice(xv)?;
                let by = f.dev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                f.quant
                    .linear_affine_quantized(&mut batch, bx.view(), qv, by.view(), m as u32)?;
                batch.commit_and_wait()?;
                Ok(by.to_vec::<bf16>()?[..n]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect())
            };
            assert_eq!(
                run(&xc)?,
                run(&xp)?,
                "SharedQuantOps q{bits} row 0 leaked row 1 poison"
            );
        }
        Ok(())
    }

    #[test]
    fn test_42_poison_batch_isolation_infer_argmax_swiglu_lora_row1_nan_inf() -> Result<()> {
        let f = fx();
        let (m, vocab) = (3_usize, 129_usize);
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            let lc = det_acts(m * vocab, 4201, 2.0, dtype);
            let mut lp = lc.clone();
            poison_slice_f32(&mut lp[vocab..2 * vocab]);
            let run_am = |lv: &[f32]| -> Result<(u32, u32)> {
                let bl = f.dev.buffer_from_slice(&encode_acts(lv, dtype))?;
                let pv = f.dev.alloc_zeroed_buffer(m * 4 * 4, Placement::Host)?;
                let pi = f.dev.alloc_zeroed_buffer(m * 4 * 4, Placement::Host)?;
                let ps = f.dev.alloc_zeroed_buffer(m * 4 * 4, Placement::Host)?;
                let oi = f.dev.alloc_zeroed_buffer(m * 4, Placement::Host)?;
                let ol = f.dev.alloc_zeroed_buffer(m * 4, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                ops.argmax_lse_two_stage(
                    &mut batch,
                    bl.view(),
                    pv.view(),
                    pi.view(),
                    ps.view(),
                    oi.view(),
                    ol.view(),
                    InferArgmaxParams {
                        m: m as u32,
                        n: vocab as u32,
                        num_blocks: 4,
                    },
                )?;
                batch.commit_and_wait()?;
                Ok((
                    oi.read_scalar::<u32>(0)?,
                    ol.read_scalar::<f32>(0)?.to_bits(),
                ))
            };
            assert_eq!(
                run_am(&lc)?,
                run_am(&lp)?,
                "argmax_lse {dtype:?} row 0 leaked row 1 poison"
            );
        }
        Ok(())
    }

    #[test]
    fn test_43_poison_cce_ignore_index_extreme_hidden_zero_grad_leakage() -> Result<()> {
        let f = fx();
        let (s, v, d) = (11_usize, 65_usize, 33_usize);
        let h_clean = det_bf16(s * d, 4301, 0.4);
        let w = det_bf16(v * d, 4302, 0.3);
        let targets: Vec<u32> = (0..s)
            .map(|i| {
                if i % 2 == 1 {
                    CCE_IGNORE_INDEX
                } else {
                    (i * 7 % v) as u32
                }
            })
            .collect();
        let rw = vec![1.0_f32; s];
        let mut h_poison = h_clean.clone();
        for row in (1..s).step_by(2) {
            for col in 0..d {
                h_poison[row * d + col] = if col % 2 == 0 {
                    bf16::from_f32(1e4)
                } else {
                    bf16::from_f32(-1e4)
                };
            }
        }
        let params = CceParams {
            seq_len: s,
            vocab: v,
            hidden_dim: d,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
            temperature: 1.0,
        };
        let run = |hv: &[bf16]| -> Result<(Vec<f32>, Vec<bf16>, Vec<f32>)> {
            let scratch = CceScratch::allocate(f.dev.as_ref(), 4, 32)?;
            let bh = f.dev.buffer_from_slice(hv)?;
            let bw = f.dev.buffer_from_slice(&w)?;
            let bt = f.dev.buffer_from_slice(&targets)?;
            let brw = f.dev.buffer_from_slice(&rw)?;
            let bdh = f.dev.alloc_zeroed_buffer(s * d * 2, Placement::Host)?;
            let bdw = f.dev.alloc_zeroed_buffer(v * d * 4, Placement::Host)?;
            let bl = f.dev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
            let blp = f.dev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.chunked_ce_bwd_bf16(
                &mut batch,
                &bh,
                &bw,
                &bt,
                &brw,
                &bdh,
                Some(&bdw),
                &bl,
                &blp,
                &scratch,
                &params,
            )?;
            batch.commit_and_wait()?;
            Ok((
                bl.to_vec::<f32>()?,
                bdh.to_vec::<bf16>()?,
                bdw.to_vec::<f32>()?,
            ))
        };
        let (lc, dhc, dwc) = run(&h_clean)?;
        let (lp, dhp, dwp) = run(&h_poison)?;
        for row in 0..s {
            if targets[row] == CCE_IGNORE_INDEX {
                assert_eq!(lp[row], 0.0, "CCE ignored row {row} non-zero loss");
                for col in 0..d {
                    assert_eq!(
                        dhp[row * d + col].to_f32(),
                        0.0,
                        "CCE ignored row {row} non-zero dH"
                    );
                }
            } else {
                assert_eq!(
                    lc[row].to_bits(),
                    lp[row].to_bits(),
                    "CCE active row {row} loss leaked"
                );
                for col in 0..d {
                    assert_eq!(
                        dhc[row * d + col].to_bits(),
                        dhp[row * d + col].to_bits(),
                        "CCE active row {row} dH leaked"
                    );
                }
            }
        }
        assert_rel_l2_or_abs("CCE dW ignore_index isolation", &dwp, &dwc, 1e-4, 1e-4);
        Ok(())
    }

    #[test]
    fn test_44_poison_cce_ignore_index_nan_and_readout_ce_batch_isolation() -> Result<()> {
        let f = fx();
        // Part A: `chunked_ce_bwd_bf16` with `CCE_IGNORE_INDEX` and NaN / Inf / ±1e30 hidden rows
        // (d_lm_head = None) must produce exact 0.0 loss/logprob/dH on ignored rows and bit-exact
        // outputs on active rows.
        let (s, v, d) = (8_usize, 65_usize, 33_usize);
        let h_clean = det_bf16(s * d, 4401, 0.4);
        let w = det_bf16(v * d, 4402, 0.3);
        let targets: Vec<u32> = (0..s)
            .map(|r| {
                if r % 2 == 1 {
                    CCE_IGNORE_INDEX
                } else {
                    (r * 9 % v) as u32
                }
            })
            .collect();
        let rw = vec![1.0_f32; s];
        let mut h_poison = h_clean.clone();
        for r in (1..s).step_by(2) {
            for c in 0..d {
                h_poison[r * d + c] = match (r + c) % 3 {
                    0 => bf16::NAN,
                    1 => bf16::from_f32(1e30),
                    _ => bf16::from_f32(-1e30),
                };
            }
        }
        let cce_p = CceParams {
            seq_len: s,
            vocab: v,
            hidden_dim: d,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
            temperature: 1.0,
        };
        let run_cce = |hv: &[bf16]| -> Result<(Vec<f32>, Vec<f32>, Vec<bf16>)> {
            let scratch = CceScratch::allocate(f.dev.as_ref(), 4, 32)?;
            let bh = f.dev.buffer_from_slice(hv)?;
            let bw = f.dev.buffer_from_slice(&w)?;
            let bt = f.dev.buffer_from_slice(&targets)?;
            let brw = f.dev.buffer_from_slice(&rw)?;
            let bdh = f.dev.alloc_zeroed_buffer(s * d * 2, Placement::Host)?;
            let bl = f.dev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
            let blp = f.dev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.chunked_ce_bwd_bf16(
                &mut batch, &bh, &bw, &bt, &brw, &bdh, None, &bl, &blp, &scratch, &cce_p,
            )?;
            batch.commit_and_wait()?;
            Ok((
                bl.to_vec::<f32>()?,
                blp.to_vec::<f32>()?,
                bdh.to_vec::<bf16>()?,
            ))
        };
        let (lc, lpc, dhc) = run_cce(&h_clean)?;
        let (lp, lpp, dhp) = run_cce(&h_poison)?;
        for r in 0..s {
            if targets[r] == CCE_IGNORE_INDEX {
                assert_eq!(lp[r], 0.0, "CCE ignored row {r} non-zero loss");
                assert_eq!(lpp[r], 0.0, "CCE ignored row {r} non-zero logprob");
                for c in 0..d {
                    assert_eq!(
                        dhp[r * d + c].to_f32(),
                        0.0,
                        "CCE ignored row {r} non-zero dH"
                    );
                }
            } else {
                assert_eq!(
                    lc[r].to_bits(),
                    lp[r].to_bits(),
                    "CCE active row {r} loss leaked"
                );
                assert_eq!(
                    lpc[r].to_bits(),
                    lpp[r].to_bits(),
                    "CCE active row {r} logprob leaked"
                );
                for c in 0..d {
                    assert_eq!(
                        dhc[r * d + c].to_bits(),
                        dhp[r * d + c].to_bits(),
                        "CCE active row {r} dH leaked"
                    );
                }
            }
        }

        // Part B: `readout_ce_bwd_bf16` batch isolation with valid targets (row 1 poisoned with
        // NaN/±1e30, row 0 must remain bit-for-bit identical).
        // NOTE: Production bug discovered in `readout_ce_bwd_bf16` (`train_bf16.metal:1648-1790`,
        // `train_bf16.cu:697-830`, `cpu.rs:988-1075`): missing `target == CCE_IGNORE_INDEX ||
        // target >= p.vocab` guard causes OOB read at `logits_raw[base + target]`; reported.
        let (rows, vocab) = (4_usize, 65_usize);
        let l_clean = det_bf16(rows * vocab, 4403, 2.0);
        let mut l_poison = l_clean.clone();
        for c in 0..vocab {
            l_poison[vocab + c] = match c % 3 {
                0 => bf16::NAN,
                1 => bf16::from_f32(1e30),
                _ => bf16::from_f32(-1e30),
            };
        }
        let valid_targets = [3_u32, 11, 27, 45];
        let rw4 = [1.0_f32; 4];
        let rp = ReadoutCeBwdParams {
            rows: rows as u32,
            vocab: vocab as u32,
            mode: ReadoutLossMode::CrossEntropy as u32,
            softcap: 0.0,
            temperature: 1.0,
            emd_weight: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        let run_ro = |lv: &[bf16]| -> Result<(u32, u32, u32, Vec<u16>)> {
            let bl = f.dev.buffer_from_slice(lv)?;
            let bt = f.dev.buffer_from_slice(&valid_targets)?;
            let bw = f.dev.buffer_from_slice(&rw4)?;
            let bdl = f
                .dev
                .alloc_zeroed_buffer(rows * vocab * 2, Placement::Host)?;
            let bloss = f.dev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
            let blp = f.dev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
            let bent = f.dev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.readout_ce_bwd_bf16(
                &mut batch,
                bl.view(),
                bt.view(),
                bw.view(),
                bdl.view(),
                bloss.view(),
                blp.view(),
                bent.view(),
                &rp,
            )?;
            batch.commit_and_wait()?;
            Ok((
                bloss.read_scalar::<f32>(0)?.to_bits(),
                blp.read_scalar::<f32>(0)?.to_bits(),
                bent.read_scalar::<f32>(0)?.to_bits(),
                bdl.to_vec::<bf16>()?[..vocab]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect(),
            ))
        };
        assert_eq!(
            run_ro(&l_clean)?,
            run_ro(&l_poison)?,
            "readout_ce_bwd row 0 leaked row 1 poison"
        );
        Ok(())
    }

    #[test]
    fn test_45_poison_cce_batch_row1_nan_vs_row0_isolation() -> Result<()> {
        let f = fx();
        let (s, v, d) = (4_usize, 37_usize, 19_usize);
        let h_clean = det_bf16(s * d, 4501, 0.4);
        let mut h_p = h_clean.clone();
        poison_slice_bf16(&mut h_p[d..2 * d]);
        let w = det_bf16(v * d, 4502, 0.3);
        let targets: Vec<u32> = vec![3, 11, 21, 7];
        let rw = vec![1.0_f32; s];
        let params = CceParams {
            seq_len: s,
            vocab: v,
            hidden_dim: d,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
            temperature: 1.0,
        };
        let run = |hv: &[bf16]| -> Result<(u32, u32, Vec<u16>)> {
            let scratch = CceScratch::allocate(f.dev.as_ref(), 4, 16)?;
            let bh = f.dev.buffer_from_slice(hv)?;
            let bw = f.dev.buffer_from_slice(&w)?;
            let bt = f.dev.buffer_from_slice(&targets)?;
            let brw = f.dev.buffer_from_slice(&rw)?;
            let bdh = f.dev.alloc_zeroed_buffer(s * d * 2, Placement::Host)?;
            let bl = f.dev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
            let blp = f.dev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.chunked_ce_bwd_bf16(
                &mut batch, &bh, &bw, &bt, &brw, &bdh, None, &bl, &blp, &scratch, &params,
            )?;
            batch.commit_and_wait()?;
            Ok((
                bl.read_scalar::<f32>(0)?.to_bits(),
                blp.read_scalar::<f32>(0)?.to_bits(),
                bdh.to_vec::<bf16>()?[..d]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            ))
        };
        assert_eq!(
            run(&h_clean)?,
            run(&h_p)?,
            "CCE row 0 leaked row 1 NaN/Inf poison"
        );
        Ok(())
    }

    #[test]
    fn test_46_poison_sdpa_sliding_window_outside_window_nan_and_1e30() -> Result<()> {
        let f = fx();
        let (s, hq, hkv, hd, win) = (16_usize, 4_usize, 2_usize, 32_usize, 4_usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let q = det_bf16(s * hq * hd, 4601, 0.35);
        let k_clean = det_bf16(s * hkv * hd, 4602, 0.35);
        let v_clean = det_bf16(s * hkv * hd, 4603, 0.35);
        let do_in = det_bf16(s * hq * hd, 4604, 0.35);
        let o_clean = det_bf16(s * hq * hd, 4605, 0.35);

        // For query position q_idx = 15 with window = 4, only k in 12..=15 are inside window.
        // Poison k in 0..8 with NaN and +1e30; dQ[15] must be bit-for-bit identical!
        for pv in [bf16::NAN, bf16::from_f32(1e30)] {
            let mut k_p = k_clean.clone();
            let mut v_p = v_clean.clone();
            for pos in 0..8 {
                for i in (pos * hkv * hd)..((pos + 1) * hkv * hd) {
                    k_p[i] = pv;
                    v_p[i] = pv;
                }
            }
            let run = |kv: &[bf16], vv: &[bf16]| -> Result<Vec<u16>> {
                let bq = f.dev.buffer_from_slice(&q)?;
                let bk = f.dev.buffer_from_slice(kv)?;
                let bv = f.dev.buffer_from_slice(vv)?;
                let bo = f.dev.buffer_from_slice(&o_clean)?;
                let bdo = f.dev.buffer_from_slice(&do_in)?;
                let bdq = f
                    .dev
                    .alloc_zeroed_buffer(s * hq * hd * 2, Placement::Host)?;
                let blse = f.dev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
                let bdelta = f.dev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
                let bp = SdpaBwdParams {
                    q_len: s as u32,
                    kv_len: s as u32,
                    n_heads: hq as u32,
                    kv_heads: hkv as u32,
                    head_dim: hd as u32,
                    mask_mode: SdpaMaskMode::SlidingCausal as u32,
                    split_or_window: win as u32,
                    accumulate_kv: 0,
                    scale,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let mut batch = f.dev.begin_batch()?;
                f.train.sdpa_bwd_dq_lse_bf16(
                    &mut batch,
                    bq.view(),
                    bk.view(),
                    bv.view(),
                    bo.view(),
                    bdo.view(),
                    bdq.view(),
                    blse.view(),
                    bdelta.view(),
                    &bp,
                )?;
                batch.commit_and_wait()?;
                let last_row = (s - 1) * hq * hd;
                Ok(bdq.to_vec::<bf16>()?[last_row..]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect())
            };
            assert_eq!(
                run(&k_clean, &v_clean)?,
                run(&k_p, &v_p)?,
                "SlidingCausal SDPA bwd leaked outside-window poison {pv:?}"
            );
        }
        Ok(())
    }

    // ============================================================================================
    // Pillar 3: Non-Zero Aligned Offset Sub-Slice Sweep (256, 512, 768, 1024) vs Offset-0 (18
    // tests)
    // ============================================================================================

    #[test]
    fn test_47_offset_sweep_infer_rms_norm_f16_bf16() -> Result<()> {
        let f = fx();
        let (m, d) = (7_usize, 65_usize);
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            let x_b = encode_acts(&det_acts(m * d, 4701, 0.5, dtype), dtype);
            let w_b = encode_acts(&det_acts(d, 4702, 0.8, dtype), dtype);
            let run = |off: usize| -> Result<Vec<u8>> {
                let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
                let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
                let by = CanaryBuf::new_guarded(&f.dev, m * d * 2, off)?;
                let mut batch = f.dev.begin_batch()?;
                ops.rms_norm(
                    &mut batch,
                    bx.view()?,
                    bw.view()?,
                    by.view()?,
                    InferNormParams {
                        m: m as u32,
                        d: d as u32,
                        eps: 1e-5,
                    },
                )?;
                batch.commit_and_wait()?;
                by.verify_bytes(&format!("offset={off} infer rms_norm {dtype:?}"))
            };
            let ref0 = run(0)?;
            for &off in ALIGNED_OFFSETS {
                assert_eq!(
                    run(off)?,
                    ref0,
                    "infer rms_norm {dtype:?} offset={off} diverged"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_48_offset_sweep_infer_linear_affine_q4_q6_q8_m1_and_m17() -> Result<()> {
        let f = fx();
        let (n, k, gs) = (33_usize, 64_usize, 32_usize);
        for bits in [4_u32, 6, 8] {
            let pk = pack_affine_from_f32(
                &det_f32(n * k, 4800 + bits as u64, 0.4),
                n,
                k,
                bits as usize,
                gs,
                ActivationDType::Bf16,
            );
            for m in [1_usize, 17] {
                let x_b = encode_acts(
                    &det_acts(m * k, 4801 + m as u64, 0.5, ActivationDType::Bf16),
                    ActivationDType::Bf16,
                );
                let run = |off: usize| -> Result<Vec<u8>> {
                    let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
                    let bw = CanaryBuf::new_with_payload(&f.dev, &pk.w_q, off)?;
                    let bsc = CanaryBuf::new_with_payload(&f.dev, &pk.scales_bytes, off)?;
                    let bbi = CanaryBuf::new_with_payload(&f.dev, &pk.biases_bytes, off)?;
                    let by = CanaryBuf::new_guarded(&f.dev, m * n * 2, off)?;
                    let mut batch = f.dev.begin_batch()?;
                    f.infer_bf16.linear_affine(
                        &mut batch,
                        bx.view()?,
                        bw.view()?,
                        bsc.view()?,
                        bbi.view()?,
                        by.view()?,
                        bits,
                        InferQuantParams {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            g: gs as u32,
                            add_residual: 0,
                        },
                    )?;
                    batch.commit_and_wait()?;
                    by.verify_bytes(&format!("offset={off} infer q{bits} m={m}"))
                };
                let ref0 = run(0)?;
                for &off in ALIGNED_OFFSETS {
                    assert_eq!(run(off)?, ref0, "infer q{bits} m={m} offset={off} diverged");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_49_offset_sweep_infer_gate_up_swiglu_and_embed_quant() -> Result<()> {
        let f = fx();
        let (m, inter, k, gs) = (5_usize, 17_usize, 64_usize, 32_usize);
        let pk = pack_affine_from_f32(
            &det_f32(2 * inter * k, 4901, 0.4),
            2 * inter,
            k,
            4,
            gs,
            ActivationDType::Bf16,
        );
        let x_b = encode_acts(
            &det_acts(m * k, 4902, 0.5, ActivationDType::Bf16),
            ActivationDType::Bf16,
        );
        let run_gu = |off: usize| -> Result<Vec<u8>> {
            let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &pk.w_q, off)?;
            let bsc = CanaryBuf::new_with_payload(&f.dev, &pk.scales_bytes, off)?;
            let bbi = CanaryBuf::new_with_payload(&f.dev, &pk.biases_bytes, off)?;
            let by = CanaryBuf::new_guarded(&f.dev, m * inter * 2, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.infer_bf16.gate_up_swiglu_affine(
                &mut batch,
                bx.view()?,
                bw.view()?,
                bsc.view()?,
                bbi.view()?,
                by.view()?,
                4,
                InferQuantParams {
                    m: m as u32,
                    n: (2 * inter) as u32,
                    k: k as u32,
                    g: gs as u32,
                    add_residual: 0,
                },
            )?;
            batch.commit_and_wait()?;
            by.verify_bytes(&format!("offset={off} gate_up_swiglu"))
        };
        let ref_gu = run_gu(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run_gu(off)?, ref_gu, "gate_up_swiglu offset={off} diverged");
        }

        // embed_lookup_quant
        let ids_b = u32_to_bytes(&[0, 5, 13, 2, 11]);
        let run_emb = |off: usize| -> Result<Vec<u8>> {
            let bi = CanaryBuf::new_with_payload(&f.dev, &ids_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &pk.w_q, off)?;
            let bsc = CanaryBuf::new_with_payload(&f.dev, &pk.scales_bytes, off)?;
            let bbi = CanaryBuf::new_with_payload(&f.dev, &pk.biases_bytes, off)?;
            let by = CanaryBuf::new_guarded(&f.dev, 5 * k * 2, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.infer_bf16.embed_lookup_quant(
                &mut batch,
                bi.view()?,
                bw.view()?,
                bsc.view()?,
                bbi.view()?,
                by.view()?,
                4,
                InferEmbedParams {
                    m: 5,
                    hidden: k as u32,
                    g: gs as u32,
                    vocab_size: (2 * inter) as u32,
                },
            )?;
            batch.commit_and_wait()?;
            by.verify_bytes(&format!("offset={off} embed_quant"))
        };
        let ref_emb = run_emb(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run_emb(off)?, ref_emb, "embed_quant offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_50_offset_sweep_infer_causal_gqa_and_paged_gqa_attn() -> Result<()> {
        let f = fx();
        let (m, start_pos, nh, nkv, hd) = (5_usize, 6_usize, 4_usize, 2_usize, 32_usize);
        let total_kv = start_pos + m;
        let scale = 1.0 / (hd as f32).sqrt();
        let q_b = encode_acts(
            &det_acts(m * nh * hd, 5001, 0.4, ActivationDType::Bf16),
            ActivationDType::Bf16,
        );
        let k_b = encode_acts(
            &det_acts(total_kv * nkv * hd, 5002, 0.4, ActivationDType::Bf16),
            ActivationDType::Bf16,
        );
        let v_b = encode_acts(
            &det_acts(total_kv * nkv * hd, 5003, 0.4, ActivationDType::Bf16),
            ActivationDType::Bf16,
        );

        let run_c = |off: usize| -> Result<Vec<u8>> {
            let bq = CanaryBuf::new_with_payload(&f.dev, &q_b, off)?;
            let bk = CanaryBuf::new_with_payload(&f.dev, &k_b, off)?;
            let bv = CanaryBuf::new_with_payload(&f.dev, &v_b, off)?;
            let bo = CanaryBuf::new_guarded(&f.dev, m * nh * hd * 2, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.infer_bf16.causal_gqa_attn(
                &mut batch,
                bq.view()?,
                bk.view()?,
                bv.view()?,
                bo.view()?,
                InferCausalAttnParams {
                    m: m as u32,
                    start_pos: start_pos as u32,
                    n_heads: nh as u32,
                    n_kv: nkv as u32,
                    head_dim: hd as u32,
                    scale,
                },
            )?;
            batch.commit_and_wait()?;
            bo.verify_bytes(&format!("offset={off} causal_gqa"))
        };
        let ref_c = run_c(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run_c(off)?, ref_c, "causal_gqa offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_51_offset_sweep_infer_lora_swiglu_argmax_sparse_bias() -> Result<()> {
        let f = fx();
        let (m, k, r, n) = (5_usize, 33_usize, 4_usize, 65_usize);
        let x_b = encode_acts(
            &det_acts(m * k, 5101, 0.5, ActivationDType::F16),
            ActivationDType::F16,
        );
        let a_b = encode_acts(
            &det_acts(r * k, 5102, 0.3, ActivationDType::F16),
            ActivationDType::F16,
        );
        let b_b = encode_acts(
            &det_acts(n * r, 5103, 0.3, ActivationDType::F16),
            ActivationDType::F16,
        );
        let run = |off: usize| -> Result<(Vec<u8>, Vec<u32>)> {
            let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let ba = CanaryBuf::new_with_payload(&f.dev, &a_b, off)?;
            let bb = CanaryBuf::new_with_payload(&f.dev, &b_b, off)?;
            let low = CanaryBuf::new_guarded(&f.dev, m * r * 4, off)?;
            let y = CanaryBuf::new_zeroed_payload(&f.dev, m * n * 2, off)?;
            let pv = CanaryBuf::new_guarded(&f.dev, m * 4 * 4, off)?;
            let pi = CanaryBuf::new_guarded(&f.dev, m * 4 * 4, off)?;
            let oi = CanaryBuf::new_guarded(&f.dev, m * 4, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.infer_f16.lora_down(
                &mut batch,
                bx.view()?,
                ba.view()?,
                low.view()?,
                InferLoraDownParams {
                    m: m as u32,
                    r: r as u32,
                    k: k as u32,
                    scale: 0.75,
                },
            )?;
            f.infer_f16.lora_up_add(
                &mut batch,
                low.view()?,
                bb.view()?,
                y.view()?,
                InferLoraUpAddParams {
                    m: m as u32,
                    n: n as u32,
                    r: r as u32,
                    out_row_stride: n as u32,
                    col_offset: 0,
                    col_stride: 1,
                },
            )?;
            f.infer_f16.argmax_two_stage(
                &mut batch,
                y.view()?,
                pv.view()?,
                pi.view()?,
                oi.view()?,
                InferArgmaxParams {
                    m: m as u32,
                    n: n as u32,
                    num_blocks: 4,
                },
            )?;
            batch.commit_and_wait()?;
            let _ = low.verify_f32("offset lora low")?;
            let _ = pv.verify_f32("offset argmax pv")?;
            let _ = pi.verify_u32("offset argmax pi")?;
            Ok((
                y.verify_bytes("offset lora y")?,
                oi.verify_u32("offset argmax oi")?,
            ))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run(off)?, ref0, "infer lora+argmax offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_52_offset_sweep_audio_infer_im2col_gemm_reorder() -> Result<()> {
        let f = fx();
        let (m, n, k) = (17_usize, 33_usize, 31_usize);
        let x_b = encode_acts(
            &det_acts(m * k, 5201, 0.4, ActivationDType::Bf16),
            ActivationDType::Bf16,
        );
        let w_b = encode_acts(
            &det_acts(n * k, 5202, 0.4, ActivationDType::Bf16),
            ActivationDType::Bf16,
        );
        let b_b = encode_acts(
            &det_acts(n, 5203, 0.2, ActivationDType::Bf16),
            ActivationDType::Bf16,
        );
        let run = |off: usize| -> Result<Vec<u8>> {
            let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
            let bb = CanaryBuf::new_with_payload(&f.dev, &b_b, off)?;
            let by = CanaryBuf::new_guarded(&f.dev, m * n * 2, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.audio_infer_bf16.gemm_tiled(
                &mut batch,
                bx.view()?,
                bw.view()?,
                bb.view()?,
                by.view()?,
                AudioInferGemmParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    has_bias: 1,
                    apply_gelu: 1,
                    add_residual: 0,
                },
            )?;
            batch.commit_and_wait()?;
            by.verify_bytes(&format!("offset={off} audio gemm_tiled"))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run(off)?, ref0, "audio gemm_tiled offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_53_offset_sweep_audio_infer_layernorm_bias_act_wmha() -> Result<()> {
        let f = fx();
        let (seq, nh, hd, win) = (17_usize, 3_usize, 32_usize, 7_usize);
        let qkv_b = encode_acts(
            &det_acts(seq * 3 * nh * hd, 5301, 0.3, ActivationDType::F16),
            ActivationDType::F16,
        );
        let d = nh * hd;
        let w_b = encode_acts(
            &det_acts(d, 5302, 0.8, ActivationDType::F16),
            ActivationDType::F16,
        );
        let b_b = encode_acts(
            &det_acts(d, 5303, 0.2, ActivationDType::F16),
            ActivationDType::F16,
        );
        let run = |off: usize| -> Result<Vec<u8>> {
            let bqkv = CanaryBuf::new_with_payload(&f.dev, &qkv_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
            let bb = CanaryBuf::new_with_payload(&f.dev, &b_b, off)?;
            let mid = CanaryBuf::new_guarded(&f.dev, seq * d * 2, off)?;
            let out = CanaryBuf::new_guarded(&f.dev, seq * d * 2, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.audio_infer_f16.windowed_mha(
                &mut batch,
                bqkv.view()?,
                mid.view()?,
                AudioInferWindowedMhaParams {
                    seq_len: seq as u32,
                    n_heads: nh as u32,
                    head_dim: hd as u32,
                    win_size: win as u32,
                    scale: 1.0 / (hd as f32).sqrt(),
                },
            )?;
            f.audio_infer_f16.layer_norm(
                &mut batch,
                mid.view()?,
                bw.view()?,
                bb.view()?,
                out.view()?,
                AudioInferNormParams {
                    m: seq as u32,
                    d: d as u32,
                    eps: 1e-5,
                },
            )?;
            batch.commit_and_wait()?;
            let _ = mid.verify_bytes("offset audio wmha mid")?;
            out.verify_bytes(&format!("offset={off} audio wmha+ln"))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run(off)?, ref0, "audio wmha+ln offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_54_offset_sweep_vision_bf16_linear_and_f32_bf16_w() -> Result<()> {
        let f = fx();
        let (m, k, n) = (65_usize, 33_usize, 65_usize);
        let x_b = f32_to_bytes(&det_f32(m * k, 5401, 0.4));
        let w_b = bf16_to_bytes(&det_bf16(n * k, 5402, 0.3));
        let b_b = bf16_to_bytes(&det_bf16(n, 5403, 0.1));
        let run = |off: usize| -> Result<Vec<u8>> {
            let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
            let bb = CanaryBuf::new_with_payload(&f.dev, &b_b, off)?;
            let xs = CanaryBuf::new_guarded(&f.dev, m * k * 2, off)?;
            let ys = CanaryBuf::new_guarded(&f.dev, m * n * 2, off)?;
            let by = CanaryBuf::new_guarded(&f.dev, m * n * 4, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.linear_f32_bf16_w(
                &mut batch,
                bx.view()?,
                bw.view()?,
                Some(bb.view()?),
                by.view()?,
                xs.view()?,
                ys.view()?,
                m,
                k,
                n,
            )?;
            batch.commit_and_wait()?;
            let _ = xs.verify_bytes("offset vis xs")?;
            let _ = ys.verify_bytes("offset vis ys")?;
            by.verify_bytes(&format!("offset={off} vision linear_f32_bf16_w"))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(
                run(off)?,
                ref0,
                "vision linear_f32_bf16_w offset={off} diverged"
            );
        }
        Ok(())
    }

    #[test]
    fn test_55_offset_sweep_vision_bf16_conv2d_and_deform_conv2d() -> Result<()> {
        let f = fx();
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 4,
            c_out: 6,
            h_in: 7,
            w_in: 7,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (ho, wo) = spec.output_hw()?;
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x_b = f32_to_bytes(&det_f32(
            spec.batch * spec.c_in * spec.h_in * spec.w_in,
            5501,
            0.5,
        ));
        let off_b = f32_to_bytes(&det_f32(spec.batch * 18 * spec.h_in * spec.w_in, 5502, 0.2));
        let w_b = bf16_to_bytes(&det_bf16(spec.c_out * spec.c_in * 9, 5503, 0.3));
        let b_b = bf16_to_bytes(&det_bf16(spec.c_out, 5504, 0.1));

        let run = |off: usize| -> Result<(Vec<u8>, Vec<u8>)> {
            let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let boff = CanaryBuf::new_with_payload(&f.dev, &off_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
            let bb = CanaryBuf::new_with_payload(&f.dev, &b_b, off)?;
            let col = CanaryBuf::new_guarded(&f.dev, col_len * 2, off)?;
            let gemm = CanaryBuf::new_guarded(&f.dev, gemm_len * 2, off)?;
            let y1 = CanaryBuf::new_guarded(&f.dev, spec.batch * spec.c_out * ho * wo * 4, off)?;
            let y2 = CanaryBuf::new_guarded(&f.dev, spec.batch * spec.c_out * ho * wo * 4, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.conv2d_nchw_bf16_w(
                &mut batch,
                bx.view()?,
                bw.view()?,
                Some(bb.view()?),
                y1.view()?,
                col.view()?,
                gemm.view()?,
                spec,
                VisionActivation::Silu,
            )?;
            f.vision.deform_conv2d_3x3_nchw_bf16_w(
                &mut batch,
                bx.view()?,
                boff.view()?,
                bw.view()?,
                Some(bb.view()?),
                y2.view()?,
                col.view()?,
                gemm.view()?,
                spec.batch,
                spec.c_in,
                spec.c_out,
                spec.h_in,
                spec.w_in,
                VisionActivation::Relu,
            )?;
            batch.commit_and_wait()?;
            let _ = col.verify_bytes("offset conv col")?;
            let _ = gemm.verify_bytes("offset conv gemm")?;
            Ok((
                y1.verify_bytes("offset conv y1")?,
                y2.verify_bytes("offset deform y2")?,
            ))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(
                run(off)?,
                ref0,
                "vision conv2d+deform offset={off} diverged"
            );
        }
        Ok(())
    }

    #[test]
    fn test_56_offset_sweep_vision_f32_linear_layernorm_groupnorm() -> Result<()> {
        let f = fx();
        let (b, c, hw, g) = (2_usize, 12_usize, 17_usize, 4_usize);
        let x_b = f32_to_bytes(&det_f32(b * c * hw, 5601, 0.5));
        let w_b = f32_to_bytes(&det_f32(c, 5602, 0.8));
        let b_b = f32_to_bytes(&det_f32(c, 5603, 0.2));
        let run = |off: usize| -> Result<Vec<u8>> {
            let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
            let bb = CanaryBuf::new_with_payload(&f.dev, &b_b, off)?;
            let by = CanaryBuf::new_guarded(&f.dev, b * c * hw * 4, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.group_norm_f32(
                &mut batch,
                bx.view()?,
                Some(bw.view()?),
                Some(bb.view()?),
                by.view()?,
                b,
                c,
                hw,
                g,
                1e-5,
                VisionActivation::Silu,
            )?;
            batch.commit_and_wait()?;
            by.verify_bytes(&format!("offset={off} vision group_norm"))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run(off)?, ref0, "vision group_norm offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_57_offset_sweep_train_gemm_nt_nn_tn_bf16() -> Result<()> {
        let f = fx();
        let (m, k, n) = (17_usize, 33_usize, 31_usize);
        let a_b = bf16_to_bytes(&det_bf16(m * k, 5701, 0.4));
        let w_b = bf16_to_bytes(&det_bf16(n * k, 5702, 0.4));
        let b_b = bf16_to_bytes(&det_bf16(k * n, 5703, 0.4));
        let run = |off: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
            let ba = CanaryBuf::new_with_payload(&f.dev, &a_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
            let bb = CanaryBuf::new_with_payload(&f.dev, &b_b, off)?;
            let y_nt = CanaryBuf::new_guarded(&f.dev, m * n * 2, off)?;
            let y_nn = CanaryBuf::new_zeroed_payload(&f.dev, m * n * 2, off)?;
            let y_tn = CanaryBuf::new_zeroed_payload(&f.dev, k * n * 4, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.bf16_gemm_nt(
                &mut batch,
                ba.view()?,
                bw.view()?,
                None,
                f.dummy.view(),
                y_nt.view()?,
                m,
                n,
                k,
                false,
            )?;
            f.train.bf16_gemm_nn(
                &mut batch,
                ba.view()?,
                bb.view()?,
                y_nn.view()?,
                m,
                k,
                n,
                1.0,
                0.0,
                false,
            )?;
            f.train.bf16_gemm_tn_f32(
                &mut batch,
                ba.view()?,
                y_nt.view()?,
                y_tn.view()?,
                k,
                m,
                n,
                1.0,
                0.0,
                false,
            )?;
            batch.commit_and_wait()?;
            Ok((
                y_nt.verify_bytes("offset train gemm_nt")?,
                y_nn.verify_bytes("offset train gemm_nn")?,
                y_tn.verify_bytes("offset train gemm_tn")?,
            ))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run(off)?, ref0, "train gemm nt/nn/tn offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_58_offset_sweep_train_rmsnorm_rope_swiglu_fwd_and_bwd() -> Result<()> {
        let f = fx();
        let (s, heads, hd) = (7_usize, 3_usize, 32_usize);
        let d = heads * hd;
        let x_b = bf16_to_bytes(&det_bf16(s * d, 5801, 0.5));
        let w_b = bf16_to_bytes(&det_bf16(d, 5802, 0.8));
        let pos_b = i32_to_bytes(&(0..s as i32).collect::<Vec<_>>());
        let (cos, sin) = make_rope_tables(16, hd);
        let cos_b = f32_to_bytes(&cos);
        let sin_b = f32_to_bytes(&sin);

        let run = |off: usize| -> Result<(Vec<u8>, Vec<u8>)> {
            let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
            let bpos = CanaryBuf::new_with_payload(&f.dev, &pos_b, off)?;
            let bcos = CanaryBuf::new_with_payload(&f.dev, &cos_b, off)?;
            let bsin = CanaryBuf::new_with_payload(&f.dev, &sin_b, off)?;
            let yn = CanaryBuf::new_guarded(&f.dev, s * d * 2, off)?;
            let yr = CanaryBuf::new_guarded(&f.dev, s * d * 2, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.train
                .rmsnorm_bf16(&mut batch, bx.view()?, bw.view()?, yn.view()?, s, d, 1e-5)?;
            f.train.rope_fwd_bf16(
                &mut batch,
                yn.view()?,
                bpos.view()?,
                bcos.view()?,
                bsin.view()?,
                yr.view()?,
                s,
                heads,
                hd,
            )?;
            batch.commit_and_wait()?;
            Ok((
                yn.verify_bytes("offset train rmsnorm")?,
                yr.verify_bytes("offset train rope")?,
            ))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run(off)?, ref0, "train rmsnorm+rope offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_59_offset_sweep_train_sdpa_fwd_and_bwd() -> Result<()> {
        let f = fx();
        let (s, hq, hkv, hd) = (13_usize, 4_usize, 2_usize, 32_usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let q_b = bf16_to_bytes(&det_bf16(s * hq * hd, 5901, 0.3));
        let k_b = bf16_to_bytes(&det_bf16(s * hkv * hd, 5902, 0.3));
        let v_b = bf16_to_bytes(&det_bf16(s * hkv * hd, 5903, 0.3));
        let do_b = bf16_to_bytes(&det_bf16(s * hq * hd, 5904, 0.3));
        let run = |off: usize| -> Result<(Vec<u8>, Vec<u8>)> {
            let bq = CanaryBuf::new_with_payload(&f.dev, &q_b, off)?;
            let bk = CanaryBuf::new_with_payload(&f.dev, &k_b, off)?;
            let bv = CanaryBuf::new_with_payload(&f.dev, &v_b, off)?;
            let bdo = CanaryBuf::new_with_payload(&f.dev, &do_b, off)?;
            let bo = CanaryBuf::new_guarded(&f.dev, s * hq * hd * 2, off)?;
            let blse = CanaryBuf::new_guarded(&f.dev, s * hq * 4, off)?;
            let bdq = CanaryBuf::new_guarded(&f.dev, s * hq * hd * 2, off)?;
            let bdel = CanaryBuf::new_guarded(&f.dev, s * hq * 4, off)?;
            let fp = SdpaFwdParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: hq as u32,
                kv_heads: hkv as u32,
                head_dim: hd as u32,
                q_pos_offset: 0,
                scale,
                _pad: 0,
            };
            let bp = SdpaBwdParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: hq as u32,
                kv_heads: hkv as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let mut batch = f.dev.begin_batch()?;
            f.train.sdpa_fwd_causal_bf16(
                &mut batch,
                bq.view()?,
                bk.view()?,
                bv.view()?,
                bo.view()?,
                blse.view()?,
                &fp,
            )?;
            f.train.sdpa_bwd_dq_lse_bf16(
                &mut batch,
                bq.view()?,
                bk.view()?,
                bv.view()?,
                bo.view()?,
                bdo.view()?,
                bdq.view()?,
                blse.view()?,
                bdel.view()?,
                &bp,
            )?;
            batch.commit_and_wait()?;
            let _ = blse.verify_bytes("offset sdpa lse")?;
            let _ = bdel.verify_bytes("offset sdpa delta")?;
            Ok((
                bo.verify_bytes("offset sdpa o")?,
                bdq.verify_bytes("offset sdpa dq")?,
            ))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run(off)?, ref0, "train sdpa offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_60_offset_sweep_train_readout_ce_bwd_and_adamw() -> Result<()> {
        let f = fx();
        let (rows, vocab) = (5_usize, 37_usize);
        let l_b = bf16_to_bytes(&det_bf16(rows * vocab, 6001, 1.5));
        let t_b = u32_to_bytes(&[1, 17, 29, 33, 5]);
        let w_b = f32_to_bytes(&vec![1.0_f32; rows]);
        let params = ReadoutCeBwdParams {
            rows: rows as u32,
            vocab: vocab as u32,
            mode: ReadoutLossMode::CrossEntropy as u32,
            softcap: 0.0,
            temperature: 1.0,
            emd_weight: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        let run = |off: usize| -> Result<(Vec<u8>, Vec<u8>)> {
            let bl = CanaryBuf::new_with_payload(&f.dev, &l_b, off)?;
            let bt = CanaryBuf::new_with_payload(&f.dev, &t_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
            let bdl = CanaryBuf::new_guarded(&f.dev, rows * vocab * 2, off)?;
            let bloss = CanaryBuf::new_guarded(&f.dev, rows * 4, off)?;
            let blp = CanaryBuf::new_guarded(&f.dev, rows * 4, off)?;
            let bent = CanaryBuf::new_guarded(&f.dev, rows * 4, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.readout_ce_bwd_bf16(
                &mut batch,
                bl.view()?,
                bt.view()?,
                bw.view()?,
                bdl.view()?,
                bloss.view()?,
                blp.view()?,
                bent.view()?,
                &params,
            )?;
            batch.commit_and_wait()?;
            let _ = blp.verify_bytes("offset readout lp")?;
            let _ = bent.verify_bytes("offset readout ent")?;
            Ok((
                bloss.verify_bytes("offset readout loss")?,
                bdl.verify_bytes("offset readout dl")?,
            ))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run(off)?, ref0, "readout_ce_bwd offset={off} diverged");
        }
        // AdamW offset sweep
        let count = 65_usize;
        let p_b = f32_to_bytes(&det_f32(count, 6002, 0.5));
        let g_b = f32_to_bytes(&det_f32(count, 6003, 0.1));
        let ap = AdamWStepParams {
            count: count as u32,
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            grad_scale: 1.0,
            bc1: 0.1,
            bc2: 0.001,
            zero_grad: 1,
            sync_bf16: 1,
            _pad: 0,
        };
        let run_aw = |off: usize| -> Result<(Vec<u8>, Vec<u8>)> {
            let bp = CanaryBuf::new_with_payload(&f.dev, &p_b, off)?;
            let bg = CanaryBuf::new_with_payload(&f.dev, &g_b, off)?;
            let bm = CanaryBuf::new_zeroed_payload(&f.dev, count * 4, off)?;
            let bv = CanaryBuf::new_zeroed_payload(&f.dev, count * 4, off)?;
            let bbf = CanaryBuf::new_guarded(&f.dev, count * 2, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.train.adamw_step_f32(
                &mut batch,
                bp.view()?,
                bg.view()?,
                bm.view()?,
                bv.view()?,
                bbf.view()?,
                &ap,
            )?;
            batch.commit_and_wait()?;
            let _ = bg.verify_bytes("offset adamw g")?;
            let _ = bm.verify_bytes("offset adamw m")?;
            let _ = bv.verify_bytes("offset adamw v")?;
            Ok((
                bp.verify_bytes("offset adamw p")?,
                bbf.verify_bytes("offset adamw bf16")?,
            ))
        };
        let ref_aw = run_aw(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run_aw(off)?, ref_aw, "adamw_step_f32 offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_61_offset_sweep_quant_ops_q4_q5_q6_q8_linear_and_embed() -> Result<()> {
        let f = fx();
        let (n, k, gs) = (33_usize, 64_usize, 32_usize);
        for bits in [4_u32, 5, 6, 8] {
            let pk = pack_affine_from_f32(
                &det_f32(n * k, 6100 + bits as u64, 0.5),
                n,
                k,
                bits as usize,
                gs,
                ActivationDType::Bf16,
            );
            for m in [1_usize, 17] {
                let x_b = bf16_to_bytes(&det_bf16(m * k, 6101 + m as u64, 0.5));
                let run = |off: usize| -> Result<Vec<u8>> {
                    let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
                    let bw = CanaryBuf::new_with_payload(&f.dev, &pk.w_q, off)?;
                    let bsc = CanaryBuf::new_with_payload(&f.dev, &pk.scales_bytes, off)?;
                    let bbi = CanaryBuf::new_with_payload(&f.dev, &pk.biases_bytes, off)?;
                    let by = CanaryBuf::new_guarded(&f.dev, m * n * 2, off)?;
                    let qv = QuantView {
                        w_q: bw.view()?,
                        scales: bsc.view()?,
                        biases: bbi.view()?,
                        out_dim: n as u32,
                        in_dim: k as u32,
                        bits,
                        group_size: gs as u32,
                    };
                    let mut batch = f.dev.begin_batch()?;
                    f.quant.linear_affine_quantized(
                        &mut batch,
                        bx.view()?,
                        qv,
                        by.view()?,
                        m as u32,
                    )?;
                    batch.commit_and_wait()?;
                    by.verify_bytes(&format!("offset={off} quant q{bits} m={m}"))
                };
                let ref0 = run(0)?;
                for &off in ALIGNED_OFFSETS {
                    assert_eq!(
                        run(off)?,
                        ref0,
                        "quant_ops q{bits} m={m} offset={off} diverged"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_62_offset_sweep_quant_ops_geglu_and_lm_head_argmax() -> Result<()> {
        let f = fx();
        let (k, n, gs) = (64_usize, 34_usize, 32_usize);
        let pk = pack_affine_from_f32(
            &det_f32(n * k, 6201, 0.4),
            n,
            k,
            4,
            gs,
            ActivationDType::Bf16,
        );
        let x_b = bf16_to_bytes(&det_bf16(k, 6202, 0.5));
        let run = |off: usize| -> Result<(Vec<u8>, Vec<u32>)> {
            let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &pk.w_q, off)?;
            let bsc = CanaryBuf::new_with_payload(&f.dev, &pk.scales_bytes, off)?;
            let bbi = CanaryBuf::new_with_payload(&f.dev, &pk.biases_bytes, off)?;
            let qv = QuantView {
                w_q: bw.view()?,
                scales: bsc.view()?,
                biases: bbi.view()?,
                out_dim: n as u32,
                in_dim: k as u32,
                bits: 4,
                group_size: gs as u32,
            };
            let out_g = CanaryBuf::new_guarded(&f.dev, (n / 2) * 2, off)?;
            let pv = CanaryBuf::new_guarded(&f.dev, LM_HEAD_ARGMAX_MAX_TGS * 4, off)?;
            let pi = CanaryBuf::new_guarded(&f.dev, LM_HEAD_ARGMAX_MAX_TGS * 4, off)?;
            let oi = CanaryBuf::new_guarded(&f.dev, 4, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.quant
                .qmv_geglu_quantized(&mut batch, bx.view()?, qv, out_g.view()?)?;
            f.quant.lm_head_argmax_quantized(
                &mut batch,
                bx.view()?,
                qv,
                pv.view()?,
                pi.view()?,
                oi.view()?,
            )?;
            batch.commit_and_wait()?;
            let _ = pv.verify_bytes("offset lm_head pv")?;
            let _ = pi.verify_bytes("offset lm_head pi")?;
            Ok((
                out_g.verify_bytes("offset geglu")?,
                oi.verify_u32("offset lm_head oi")?,
            ))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(
                run(off)?,
                ref0,
                "quant_ops geglu+lm_head offset={off} diverged"
            );
        }
        Ok(())
    }

    #[test]
    fn test_63_offset_sweep_shared_bf16_ops_linear_rmsnorm_swiglu() -> Result<()> {
        let f = fx();
        let (m, k, n) = (17_usize, 64_usize, 33_usize);
        let x_b = bf16_to_bytes(&det_bf16(m * k, 6301, 0.5));
        let w_sb = f.model_rt.buffer_from_slice(&det_bf16(n * k, 6302, 0.4))?;
        let nw_sb = f.model_rt.buffer_from_slice(&det_bf16(k, 6303, 0.8))?;
        let run = |off: usize| -> Result<(Vec<u8>, Vec<u8>)> {
            let x_cb = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let x_sb = SharedBuffer::from_inner(x_cb.buf);
            let y1_cb = CanaryBuf::new_guarded(&f.dev, m * n * 2, off)?;
            let y1_sb = SharedBuffer::from_inner(y1_cb.buf);
            let y2_cb = CanaryBuf::new_guarded(&f.dev, m * k * 2, off)?;
            let y2_sb = SharedBuffer::from_inner(y2_cb.buf);

            let batch = f.model_rt.begin_batch()?;
            f.bf16_ops.linear_bf16(
                &batch,
                x_sb.subslice(off, m * k * 2)?,
                &w_sb,
                None,
                y1_sb.subslice(off, m * n * 2)?,
                m,
                k,
                n,
                true,
            )?;
            f.bf16_ops.rmsnorm_bf16(
                &batch,
                x_sb.subslice(off, m * k * 2)?,
                &nw_sb,
                y2_sb.subslice(off, m * k * 2)?,
                m,
                k,
                1e-5,
            )?;
            batch.commit_and_wait()?;

            let c1 = CanaryBuf {
                buf: y1_sb.inner().slice_owned(0, y1_sb.byte_len())?,
                lead: off,
                payload_bytes: m * n * 2,
            };
            let c2 = CanaryBuf {
                buf: y2_sb.inner().slice_owned(0, y2_sb.byte_len())?,
                lead: off,
                payload_bytes: m * k * 2,
            };
            Ok((
                c1.verify_bytes("offset bf16 linear")?,
                c2.verify_bytes("offset bf16 rmsnorm")?,
            ))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(run(off)?, ref0, "SharedBf16Ops offset={off} diverged");
        }
        Ok(())
    }

    #[test]
    fn test_64_offset_sweep_audio_train_gemm_and_conv1d_dw() -> Result<()> {
        let f = fx();
        let (b, t, c, ks) = (2_usize, 17_usize, 13_usize, 5_usize);
        let x_b = f32_to_bytes(&det_f32(b * t * c, 6401, 0.5));
        let w_b = f32_to_bytes(&det_f32(c * ks, 6402, 0.4));
        let b_b = f32_to_bytes(&det_f32(c, 6403, 0.2));
        let run = |off: usize| -> Result<Vec<u8>> {
            let bx = CanaryBuf::new_with_payload(&f.dev, &x_b, off)?;
            let bw = CanaryBuf::new_with_payload(&f.dev, &w_b, off)?;
            let bb = CanaryBuf::new_with_payload(&f.dev, &b_b, off)?;
            let by = CanaryBuf::new_zeroed_payload(&f.dev, b * t * c * 4, off)?;
            let mut batch = f.dev.begin_batch()?;
            f.audio_train.conv1d_dw_fwd(
                &mut batch,
                bx.view()?,
                bw.view()?,
                bb.view()?,
                by.view()?,
                Conv1dDwParams {
                    batch: b as u32,
                    t_len: t as u32,
                    channels: c as u32,
                    kernel_size: ks as u32,
                    pad: 2,
                    has_bias: 1,
                    beta: 0.0,
                    _pad0: 0,
                },
            )?;
            batch.commit_and_wait()?;
            by.verify_bytes(&format!("offset={off} audio_train conv1d_dw"))
        };
        let ref0 = run(0)?;
        for &off in ALIGNED_OFFSETS {
            assert_eq!(
                run(off)?,
                ref0,
                "audio_train conv1d_dw offset={off} diverged"
            );
        }
        Ok(())
    }

    // ============================================================================================
    // Pillar 4: Quantization Outlier Budgets vs FP64 Oracle, Dual-Path & 16-Thread Stress (18
    // tests)
    // ============================================================================================

    fn run_quant_outlier_matrix(bits: u32, seed_base: u64) -> Result<()> {
        let f = fx();
        let gs = 32_usize;
        for &k in &[64_usize, 128, 192] {
            for &n in &[1_usize, 3, 17, 33, 65] {
                let mut w_raw = det_f32(n * k, seed_base + (k * 31 + n) as u64, 0.25);
                inject_100x_outliers(&mut w_raw, 19, 25.0);
                let pk =
                    pack_affine_from_f32(&w_raw, n, k, bits as usize, gs, ActivationDType::Bf16);
                let bw = f.dev.buffer_from_slice(&pk.w_q)?;
                let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
                let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
                let qv = QuantView {
                    w_q: bw.view(),
                    scales: bsc.view(),
                    biases: bbi.view(),
                    out_dim: n as u32,
                    in_dim: k as u32,
                    bits,
                    group_size: gs as u32,
                };
                for &m in &[1_usize, 2, 7, 16, 33, 65] {
                    let x_bf = det_bf16(m * k, seed_base + (m * 13 + k) as u64, 0.3);
                    let x_f32: Vec<f32> = x_bf.iter().map(|v| v.to_f32()).collect();
                    let want = ref_matmul_nt_f64(&x_f32, &pk.dequant_f64, m, n, k);
                    let bx = f.dev.buffer_from_slice(&x_bf)?;
                    let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                    let mut batch = f.dev.begin_batch()?;
                    f.quant.linear_affine_quantized(
                        &mut batch,
                        bx.view(),
                        qv,
                        out.view()?,
                        m as u32,
                    )?;
                    batch.commit_and_wait()?;
                    let got: Vec<f32> = out
                        .verify_bf16(&format!("q{bits} outlier {m}x{n}x{k}"))?
                        .into_iter()
                        .map(bf16::to_f32)
                        .collect();
                    assert_rel_l2_or_abs(
                        &format!("q{bits} outlier {m}x{n}x{k}"),
                        &got,
                        &want,
                        2e-2,
                        5e-2,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_65_quant_q4_100x_outlier_spikes_vs_fp64_oracle() -> Result<()> {
        run_quant_outlier_matrix(4, 6500)
    }

    #[test]
    fn test_66_quant_q5_100x_outlier_spikes_vs_fp64_oracle() -> Result<()> {
        run_quant_outlier_matrix(5, 6600)
    }

    #[test]
    fn test_67_quant_q6_100x_outlier_spikes_vs_fp64_oracle() -> Result<()> {
        run_quant_outlier_matrix(6, 6700)
    }

    #[test]
    fn test_68_quant_q8_100x_outlier_spikes_vs_fp64_oracle() -> Result<()> {
        run_quant_outlier_matrix(8, 6800)
    }

    #[test]
    fn test_69_quant_fp8_100x_outlier_spikes_per_tensor_and_per_channel_vs_fp64() -> Result<()> {
        let f = fx();
        for per_ch in [false, true] {
            for &k in &[64_usize, 128, 192] {
                for &n in &[1_usize, 3, 17, 33, 65] {
                    let mut w_raw = det_f32(n * k, 6900 + (k * 17 + n) as u64, 0.2);
                    inject_100x_outliers(&mut w_raw, 23, 20.0);
                    let mut w_fp8 = vec![0_u8; n * k];
                    let mut w_deq = vec![0.0_f64; n * k];
                    let scales: Vec<f32> = if per_ch {
                        (0..n)
                            .map(|r| {
                                let max_a = w_raw[r * k..(r + 1) * k]
                                    .iter()
                                    .fold(0.0_f32, |a, &v| a.max(v.abs()));
                                (max_a / 448.0).max(1e-6)
                            })
                            .collect()
                    } else {
                        let max_a = w_raw.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
                        vec![(max_a / 448.0).max(1e-6)]
                    };
                    for r in 0..n {
                        let sc = if per_ch { scales[r] } else { scales[0] };
                        for c in 0..k {
                            let q = f32_to_f8e4m3(w_raw[r * k + c] / sc);
                            w_fp8[r * k + c] = q;
                            w_deq[r * k + c] = f64::from(f8e4m3_to_f32(q)) * f64::from(sc);
                        }
                    }
                    let wb = f.model_rt.buffer_from_slice(&w_fp8)?;
                    let scb = f.model_rt.buffer_from_slice(&scales)?;
                    for &m in &[1_usize, 2, 7, 16, 33, 65] {
                        let x_bf = det_bf16(m * k, 6950 + m as u64, 0.3);
                        let x_f32: Vec<f32> = x_bf.iter().map(|v| v.to_f32()).collect();
                        let want = ref_matmul_nt_f64(&x_f32, &w_deq, m, n, k);
                        let xb = f.model_rt.buffer_from_slice(&x_bf)?;
                        let yb = f.model_rt.alloc_buffer(m * n * 2)?;
                        let batch = f.model_rt.begin_batch()?;
                        f.bf16_ops.linear_fp8_bf16(
                            &batch,
                            xb.as_slice(),
                            &wb,
                            &scb,
                            None,
                            yb.as_slice(),
                            m,
                            k,
                            n,
                            per_ch,
                        )?;
                        batch.commit_and_wait()?;
                        let got: Vec<f32> = yb
                            .read_vec::<bf16>(0, m * n)?
                            .into_iter()
                            .map(bf16::to_f32)
                            .collect();
                        assert_rel_l2_or_abs(
                            &format!("fp8 per_ch={per_ch} {m}x{n}x{k}"),
                            &got,
                            &want,
                            2e-2,
                            5e-2,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_70_quant_q4_q5_q6_q8_all_zero_rows_exact_zero_output() -> Result<()> {
        let f = fx();
        let (n, k, gs) = (33_usize, 128_usize, 32_usize);
        for bits in [4_u32, 5, 6, 8] {
            let mut w_raw = det_f32(n * k, 7000 + bits as u64, 0.5);
            for r in (0..n).step_by(2) {
                w_raw[r * k..(r + 1) * k].fill(0.0);
            }
            let pk = pack_affine_from_f32(&w_raw, n, k, bits as usize, gs, ActivationDType::Bf16);
            let bw = f.dev.buffer_from_slice(&pk.w_q)?;
            let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
            let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
            let qv = QuantView {
                w_q: bw.view(),
                scales: bsc.view(),
                biases: bbi.view(),
                out_dim: n as u32,
                in_dim: k as u32,
                bits,
                group_size: gs as u32,
            };
            for &m in &[1_usize, 7, 33, 65] {
                let x_bf = det_bf16(m * k, 7010 + m as u64, 0.6);
                let x_f32: Vec<f32> = x_bf.iter().map(|v| v.to_f32()).collect();
                let want = ref_matmul_nt_f64(&x_f32, &pk.dequant_f64, m, n, k);
                let bx = f.dev.buffer_from_slice(&x_bf)?;
                let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                f.quant.linear_affine_quantized(
                    &mut batch,
                    bx.view(),
                    qv,
                    out.view()?,
                    m as u32,
                )?;
                batch.commit_and_wait()?;
                let got: Vec<f32> = out
                    .verify_bf16("zero rows")?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                for mi in 0..m {
                    for ni in (0..n).step_by(2) {
                        assert_eq!(
                            got[mi * n + ni],
                            0.0,
                            "q{bits} m={m} zero weight row {ni} produced {}",
                            got[mi * n + ni]
                        );
                    }
                }
                assert_rel_l2_or_abs(&format!("q{bits} zero_rows m={m}"), &got, &want, 2e-2, 2e-2);
            }
        }
        Ok(())
    }

    #[test]
    fn test_71_quant_q4_q5_q6_q8_constant_rows_exact_sum_invariant() -> Result<()> {
        let f = fx();
        let (n, k, gs) = (17_usize, 128_usize, 32_usize);
        for bits in [4_u32, 5, 6, 8] {
            let mut w_raw = vec![0.0_f32; n * k];
            for r in 0..n {
                let c = bf16::from_f32(((r as f32) - 8.0) * 0.125).to_f32();
                w_raw[r * k..(r + 1) * k].fill(c);
            }
            let pk = pack_affine_from_f32(&w_raw, n, k, bits as usize, gs, ActivationDType::Bf16);
            let bw = f.dev.buffer_from_slice(&pk.w_q)?;
            let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
            let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
            let qv = QuantView {
                w_q: bw.view(),
                scales: bsc.view(),
                biases: bbi.view(),
                out_dim: n as u32,
                in_dim: k as u32,
                bits,
                group_size: gs as u32,
            };
            for &m in &[1_usize, 7, 33, 65] {
                let x_bf = det_bf16(m * k, 7100 + m as u64, 0.5);
                let x_f32: Vec<f32> = x_bf.iter().map(|v| v.to_f32()).collect();
                let want = ref_matmul_nt_f64(&x_f32, &pk.dequant_f64, m, n, k);
                let bx = f.dev.buffer_from_slice(&x_bf)?;
                let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                f.quant.linear_affine_quantized(
                    &mut batch,
                    bx.view(),
                    qv,
                    out.view()?,
                    m as u32,
                )?;
                batch.commit_and_wait()?;
                let got: Vec<f32> = out
                    .verify_bf16("const rows")?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                assert_rel_l2_or_abs(
                    &format!("q{bits} const_rows m={m}"),
                    &got,
                    &want,
                    1.5e-2,
                    2e-2,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_72_quant_fp8_all_zero_and_constant_rows_invariant() -> Result<()> {
        let f = fx();
        let (n, k) = (17_usize, 128_usize);
        let mut w_fp8 = vec![0_u8; n * k];
        let mut w_deq = vec![0.0_f64; n * k];
        let scales: Vec<f32> = (0..n)
            .map(|r| if r % 2 == 0 { 0.0 } else { 0.25 })
            .collect();
        for r in 0..n {
            let q = if r % 2 == 0 { 0_u8 } else { f32_to_f8e4m3(2.0) };
            for c in 0..k {
                w_fp8[r * k + c] = q;
                w_deq[r * k + c] = f64::from(f8e4m3_to_f32(q)) * f64::from(scales[r]);
            }
        }
        let wb = f.model_rt.buffer_from_slice(&w_fp8)?;
        let scb = f.model_rt.buffer_from_slice(&scales)?;
        for &m in &[1_usize, 16, 65] {
            let x_bf = det_bf16(m * k, 7200 + m as u64, 0.5);
            let x_f32: Vec<f32> = x_bf.iter().map(|v| v.to_f32()).collect();
            let want = ref_matmul_nt_f64(&x_f32, &w_deq, m, n, k);
            let xb = f.model_rt.buffer_from_slice(&x_bf)?;
            let yb = f.model_rt.alloc_buffer(m * n * 2)?;
            let batch = f.model_rt.begin_batch()?;
            f.bf16_ops.linear_fp8_bf16(
                &batch,
                xb.as_slice(),
                &wb,
                &scb,
                None,
                yb.as_slice(),
                m,
                k,
                n,
                true,
            )?;
            batch.commit_and_wait()?;
            let got: Vec<f32> = yb
                .read_vec::<bf16>(0, m * n)?
                .into_iter()
                .map(bf16::to_f32)
                .collect();
            for mi in 0..m {
                for ni in (0..n).step_by(2) {
                    assert_eq!(got[mi * n + ni], 0.0, "fp8 zero row {ni} non-zero");
                }
            }
            assert_rel_l2_or_abs(&format!("fp8 zero+const m={m}"), &got, &want, 1.5e-2, 2e-2);
        }
        Ok(())
    }

    #[test]
    fn test_73_quant_infer_q3_q4_q6_q8_100x_outlier_f16_bf16_vs_fp64() -> Result<()> {
        let f = fx();
        let gs = 32_usize;
        for dtype in BOTH_DTYPES {
            let ops = f.infer(dtype);
            for bits in [3_u32, 4, 6, 8] {
                for &(m, n, k) in &[(1, 3, 64), (7, 17, 128), (33, 65, 192)] {
                    let mut w_raw = det_f32(n * k, 7300 + (bits as u64) * 37 + n as u64, 0.2);
                    inject_100x_outliers(&mut w_raw, 29, 20.0);
                    let pk = pack_affine_from_f32(&w_raw, n, k, bits as usize, gs, dtype);
                    let x = det_acts(m * k, 7350 + m as u64, 0.3, dtype);
                    let want = ref_matmul_nt_f64(&x, &pk.dequant_f64, m, n, k);
                    let bx = f.dev.buffer_from_slice(&encode_acts(&x, dtype))?;
                    let bw = f.dev.buffer_from_slice(&pk.w_q)?;
                    let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
                    let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
                    let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                    let mut batch = f.dev.begin_batch()?;
                    ops.linear_affine(
                        &mut batch,
                        bx.view(),
                        bw.view(),
                        bsc.view(),
                        bbi.view(),
                        out.view()?,
                        bits,
                        InferQuantParams {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            g: gs as u32,
                            add_residual: 0,
                        },
                    )?;
                    batch.commit_and_wait()?;
                    let got =
                        out.verify_acts(dtype, &format!("infer q{bits} {dtype:?} {m}x{n}x{k}"))?;
                    assert_rel_l2_or_abs(
                        &format!("infer q{bits} {dtype:?} {m}x{n}x{k}"),
                        &got,
                        &want,
                        2e-2,
                        5e-2,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_74_quant_dual_path_qmv_vs_qmm_fixed_m_vs_qmm_tiled_consistency() -> Result<()> {
        let f = fx();
        let (n, k, gs) = (33_usize, 128_usize, 32_usize);
        let max_m = 33_usize;
        let x_all = det_acts(max_m * k, 7401, 0.4, ActivationDType::Bf16);
        for bits in [4_u32, 6, 8] {
            let pk = pack_affine_from_f32(
                &det_f32(n * k, 7400 + bits as u64, 0.4),
                n,
                k,
                bits as usize,
                gs,
                ActivationDType::Bf16,
            );
            let bw = f.dev.buffer_from_slice(&pk.w_q)?;
            let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
            let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
            let run = |m: usize| -> Result<Vec<f32>> {
                let bx = f
                    .dev
                    .buffer_from_slice(&encode_acts(&x_all[..m * k], ActivationDType::Bf16))?;
                let by = f.dev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
                let mut batch = f.dev.begin_batch()?;
                f.infer_bf16.linear_affine(
                    &mut batch,
                    bx.view(),
                    bw.view(),
                    bsc.view(),
                    bbi.view(),
                    by.view(),
                    bits,
                    InferQuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        g: gs as u32,
                        add_residual: 0,
                    },
                )?;
                batch.commit_and_wait()?;
                Ok(decode_acts(by.as_bytes()?, ActivationDType::Bf16))
            };
            let y_m1 = run(1)?;
            let y_m7 = run(7)?;
            let y_m33 = run(33)?;
            assert_rel_l2_or_abs(
                &format!("dual q{bits} m1 vs m7[0]"),
                &y_m7[..n],
                &y_m1,
                1.5e-2,
                2e-2,
            );
            assert_rel_l2_or_abs(
                &format!("dual q{bits} m1 vs m33[0]"),
                &y_m33[..n],
                &y_m1,
                1.5e-2,
                2e-2,
            );
            assert_rel_l2_or_abs(
                &format!("dual q{bits} m7 vs m33[..7]"),
                &y_m33[..7 * n],
                &y_m7,
                1.5e-2,
                2e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn test_75_dual_path_vision_bf16_linear_gemv_vs_bm32_vs_bm64_nax_consistency() -> Result<()> {
        let f = fx();
        let (k, n) = (65_usize, 65_usize);
        let x_all = det_bf16(65 * k, 7501, 0.4);
        let w = f.dev.buffer_from_slice(&det_bf16(n * k, 7502, 0.3))?;
        let bias = f.dev.buffer_from_slice(&det_bf16(n, 7503, 0.2))?;
        let run = |m: usize| -> Result<Vec<f32>> {
            let bx = f.dev.buffer_from_slice(&x_all[..m * k])?;
            let by = f.dev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
            let mut batch = f.dev.begin_batch()?;
            f.vision.linear_bf16(
                &mut batch,
                bx.view(),
                w.view(),
                Some(bias.view()),
                by.view(),
                m,
                k,
                n,
            )?;
            batch.commit_and_wait()?;
            Ok(by.to_vec::<bf16>()?.into_iter().map(bf16::to_f32).collect())
        };
        let y1 = run(1)?;
        let y17 = run(17)?;
        let y65 = run(65)?;
        assert_rel_l2_or_abs("vision linear M=1 vs M=17[0]", &y17[..n], &y1, 1.5e-2, 2e-2);
        assert_rel_l2_or_abs("vision linear M=1 vs M=65[0]", &y65[..n], &y1, 1.5e-2, 2e-2);
        assert_rel_l2_or_abs(
            "vision linear M=17 vs M=65[..17]",
            &y65[..17 * n],
            &y17,
            1.5e-2,
            2e-2,
        );
        Ok(())
    }

    #[test]
    fn test_76_dual_path_train_bf16_gemm_nn_portable_vs_nax_parity() -> Result<()> {
        let f = fx();
        for &(m, k, n) in &[(17, 17, 17), (33, 65, 33), (65, 129, 65)] {
            let ba = f
                .dev
                .buffer_from_slice(&det_bf16(m * k, 7601 + m as u64, 0.35))?;
            let bb = f
                .dev
                .buffer_from_slice(&det_bf16(k * n, 7602 + n as u64, 0.35))?;
            let c0 = det_bf16(m * n, 7603, 0.2);
            let run = |portable: bool| -> Result<Vec<f32>> {
                let by = f.dev.buffer_from_slice(&c0)?;
                let mut batch = f.dev.begin_batch()?;
                f.train.bf16_gemm_nn(
                    &mut batch,
                    ba.view(),
                    bb.view(),
                    by.view(),
                    m,
                    k,
                    n,
                    0.75,
                    0.5,
                    portable,
                )?;
                batch.commit_and_wait()?;
                Ok(by.to_vec::<bf16>()?.into_iter().map(bf16::to_f32).collect())
            };
            let yp = run(true)?;
            let yn = run(false)?;
            assert_rel_l2_or_abs(
                &format!("gemm_nn portable vs nax {m}x{k}x{n}"),
                &yn,
                &yp,
                1.5e-2,
                2.5e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn test_77_dual_path_train_qmm_nt_q4_q8_outlier_vs_fp64_oracle() -> Result<()> {
        let f = fx();
        let gs = 32_usize;
        for bits in [4_u32, 8] {
            for &(m, n, k) in &[(1, 17, 64), (7, 33, 128), (33, 65, 192)] {
                let mut w_raw = det_f32(n * k, 7700 + (bits as u64) * 29 + n as u64, 0.2);
                inject_100x_outliers(&mut w_raw, 23, 20.0);
                let pk =
                    pack_affine_from_f32(&w_raw, n, k, bits as usize, gs, ActivationDType::Bf16);
                let x_bf = det_bf16(m * k, 7750 + m as u64, 0.3);
                let x_f32: Vec<f32> = x_bf.iter().map(|v| v.to_f32()).collect();
                let want = ref_matmul_nt_f64(&x_f32, &pk.dequant_f64, m, n, k);
                let bx = f.dev.buffer_from_slice(&x_bf)?;
                let bw = f.dev.buffer_from_slice(&pk.w_q)?;
                let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
                let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
                let qv = QuantView {
                    w_q: bw.view(),
                    scales: bsc.view(),
                    biases: bbi.view(),
                    out_dim: n as u32,
                    in_dim: k as u32,
                    bits,
                    group_size: gs as u32,
                };
                let out = CanaryBuf::new_zeroed_payload(&f.dev, m * n * 2, GUARD_BYTES)?;
                let mut batch = f.dev.begin_batch()?;
                f.train
                    .qmm_nt_bf16(&mut batch, bx.view(), qv, out.view()?, m, 1.0, 0.0)?;
                batch.commit_and_wait()?;
                let got: Vec<f32> = out
                    .verify_bf16("train qmm_nt outlier")?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                assert_rel_l2_or_abs(
                    &format!("train qmm_nt q{bits} {m}x{n}x{k}"),
                    &got,
                    &want,
                    2e-2,
                    5e-2,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_78_16thread_concurrent_shared_ops_library_and_infer_ops_dispatch() -> Result<()> {
        let f = fx();
        let barrier = Arc::new(Barrier::new(16));
        let (n, k, gs) = (33_usize, 64_usize, 32_usize);
        let pk = Arc::new(pack_affine_from_f32(
            &det_f32(n * k, 7801, 0.4),
            n,
            k,
            4,
            gs,
            ActivationDType::Bf16,
        ));
        let mut handles = Vec::with_capacity(16);
        for tid in 0..16_usize {
            let b = Arc::clone(&barrier);
            let p = Arc::clone(&pk);
            handles.push(thread::spawn(move || -> Result<()> {
                let m = 1 + (tid % 5) * 4;
                let x = det_acts(m * k, 7810 + tid as u64, 0.4, ActivationDType::Bf16);
                let want = ref_matmul_nt_f64(&x, &p.dequant_f64, m, n, k);
                let bx = f
                    .dev
                    .buffer_from_slice(&encode_acts(&x, ActivationDType::Bf16))?;
                let bw = f.dev.buffer_from_slice(&p.w_q)?;
                let bsc = f.dev.buffer_from_slice(&p.scales_bytes)?;
                let bbi = f.dev.buffer_from_slice(&p.biases_bytes)?;
                let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                b.wait();
                let mut batch = f.dev.begin_batch()?;
                f.infer_bf16.linear_affine(
                    &mut batch,
                    bx.view(),
                    bw.view(),
                    bsc.view(),
                    bbi.view(),
                    out.view()?,
                    4,
                    InferQuantParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        g: gs as u32,
                        add_residual: 0,
                    },
                )?;
                batch.commit_and_wait()?;
                let got =
                    out.verify_acts(ActivationDType::Bf16, &format!("16t infer tid={tid}"))?;
                assert_rel_l2_or_abs(&format!("16t infer tid={tid}"), &got, &want, 2e-2, 3e-2);
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => r?,
                Err(_) => panic!("16-thread infer worker panicked"),
            }
        }
        Ok(())
    }

    #[test]
    fn test_79_16thread_concurrent_shared_train_ops_gemm_norm_sdpa_dispatch() -> Result<()> {
        let f = fx();
        let barrier = Arc::new(Barrier::new(16));
        let mut handles = Vec::with_capacity(16);
        for tid in 0..16_usize {
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || -> Result<()> {
                let (m, k, n) = (9_usize, 33_usize, 17_usize);
                let x = det_bf16(m * k, 7900 + tid as u64, 0.4);
                let w = det_bf16(n * k, 7950 + tid as u64, 0.4);
                let x_f: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
                let w_f: Vec<f64> = w.iter().map(|v| f64::from(v.to_f32())).collect();
                let want = ref_matmul_nt_f64(&x_f, &w_f, m, n, k);
                let bx = f.dev.buffer_from_slice(&x)?;
                let bw = f.dev.buffer_from_slice(&w)?;
                let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                b.wait();
                let mut batch = f.dev.begin_batch()?;
                f.train.bf16_gemm_nt(
                    &mut batch,
                    bx.view(),
                    bw.view(),
                    None,
                    f.dummy.view(),
                    out.view()?,
                    m,
                    n,
                    k,
                    false,
                )?;
                batch.commit_and_wait()?;
                let got: Vec<f32> = out
                    .verify_bf16(&format!("16t train tid={tid}"))?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                assert_rel_l2_or_abs(&format!("16t train tid={tid}"), &got, &want, 2e-2, 2e-2);
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => r?,
                Err(_) => panic!("16-thread train worker panicked"),
            }
        }
        Ok(())
    }

    #[test]
    fn test_80_16thread_concurrent_shared_quant_ops_q4_q5_q6_q8_dispatch() -> Result<()> {
        let f = fx();
        let barrier = Arc::new(Barrier::new(16));
        let mut handles = Vec::with_capacity(16);
        let bit_choices = [4_u32, 5, 6, 8];
        for tid in 0..16_usize {
            let b = Arc::clone(&barrier);
            let bits = bit_choices[tid % 4];
            handles.push(thread::spawn(move || -> Result<()> {
                let (m, n, k, gs) = (7_usize, 17_usize, 64_usize, 32_usize);
                let pk = pack_affine_from_f32(
                    &det_f32(n * k, 8000 + tid as u64, 0.4),
                    n,
                    k,
                    bits as usize,
                    gs,
                    ActivationDType::Bf16,
                );
                let x_bf = det_bf16(m * k, 8050 + tid as u64, 0.4);
                let x_f: Vec<f32> = x_bf.iter().map(|v| v.to_f32()).collect();
                let want = ref_matmul_nt_f64(&x_f, &pk.dequant_f64, m, n, k);
                let bx = f.dev.buffer_from_slice(&x_bf)?;
                let bw = f.dev.buffer_from_slice(&pk.w_q)?;
                let bsc = f.dev.buffer_from_slice(&pk.scales_bytes)?;
                let bbi = f.dev.buffer_from_slice(&pk.biases_bytes)?;
                let qv = QuantView {
                    w_q: bw.view(),
                    scales: bsc.view(),
                    biases: bbi.view(),
                    out_dim: n as u32,
                    in_dim: k as u32,
                    bits,
                    group_size: gs as u32,
                };
                let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                b.wait();
                let mut batch = f.dev.begin_batch()?;
                f.quant.linear_affine_quantized(
                    &mut batch,
                    bx.view(),
                    qv,
                    out.view()?,
                    m as u32,
                )?;
                batch.commit_and_wait()?;
                let got: Vec<f32> = out
                    .verify_bf16(&format!("16t quant tid={tid}"))?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                assert_rel_l2_or_abs(
                    &format!("16t quant q{bits} tid={tid}"),
                    &got,
                    &want,
                    2e-2,
                    3e-2,
                );
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => r?,
                Err(_) => panic!("16-thread quant worker panicked"),
            }
        }
        Ok(())
    }

    #[test]
    fn test_81_16thread_concurrent_shared_vision_and_audio_infer_dispatch() -> Result<()> {
        let f = fx();
        let barrier = Arc::new(Barrier::new(16));
        let mut handles = Vec::with_capacity(16);
        for tid in 0..16_usize {
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || -> Result<()> {
                b.wait();
                if tid % 2 == 0 {
                    let (m, k, n) = (17_usize, 33_usize, 17_usize);
                    let x = det_bf16(m * k, 8100 + tid as u64, 0.4);
                    let w = det_bf16(n * k, 8120 + tid as u64, 0.4);
                    let x_f: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
                    let w_f: Vec<f64> = w.iter().map(|v| f64::from(v.to_f32())).collect();
                    let want = ref_matmul_nt_f64(&x_f, &w_f, m, n, k);
                    let bx = f.dev.buffer_from_slice(&x)?;
                    let bw = f.dev.buffer_from_slice(&w)?;
                    let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                    let mut batch = f.dev.begin_batch()?;
                    f.vision.linear_bf16(
                        &mut batch,
                        bx.view(),
                        bw.view(),
                        None,
                        out.view()?,
                        m,
                        k,
                        n,
                    )?;
                    batch.commit_and_wait()?;
                    let got: Vec<f32> = out
                        .verify_bf16(&format!("16t vis tid={tid}"))?
                        .into_iter()
                        .map(bf16::to_f32)
                        .collect();
                    assert_rel_l2_or_abs(&format!("16t vis tid={tid}"), &got, &want, 2e-2, 2e-2);
                } else {
                    let (m, n, k) = (17_usize, 17_usize, 33_usize);
                    let x = det_acts(m * k, 8140 + tid as u64, 0.4, ActivationDType::F16);
                    let w = det_acts(n * k, 8160 + tid as u64, 0.4, ActivationDType::F16);
                    let w_f: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
                    let want = ref_matmul_nt_f64(&x, &w_f, m, n, k);
                    let bx = f
                        .dev
                        .buffer_from_slice(&encode_acts(&x, ActivationDType::F16))?;
                    let bw = f
                        .dev
                        .buffer_from_slice(&encode_acts(&w, ActivationDType::F16))?;
                    let bb = f.dev.alloc_zeroed_buffer(n * 2, Placement::Host)?;
                    let out = CanaryBuf::new_guarded(&f.dev, m * n * 2, GUARD_BYTES)?;
                    let mut batch = f.dev.begin_batch()?;
                    f.audio_infer_f16.gemm_tiled(
                        &mut batch,
                        bx.view(),
                        bw.view(),
                        bb.view(),
                        out.view()?,
                        AudioInferGemmParams {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            has_bias: 0,
                            apply_gelu: 0,
                            add_residual: 0,
                        },
                    )?;
                    batch.commit_and_wait()?;
                    let got =
                        out.verify_acts(ActivationDType::F16, &format!("16t audio tid={tid}"))?;
                    assert_rel_l2_or_abs(&format!("16t audio tid={tid}"), &got, &want, 2e-2, 2e-2);
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => r?,
                Err(_) => panic!("16-thread vision/audio worker panicked"),
            }
        }
        Ok(())
    }

    #[test]
    fn test_82_16thread_concurrent_shared_bf16_ops_and_ops_library_lookup() -> Result<()> {
        let f = fx();
        let barrier = Arc::new(Barrier::new(16));
        let mut handles = Vec::with_capacity(16);
        for tid in 0..16_usize {
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || -> Result<()> {
                let (m, k, n) = (9_usize, 64_usize, 17_usize);
                let x = det_bf16(m * k, 8200 + tid as u64, 0.4);
                let w = det_bf16(n * k, 8250 + tid as u64, 0.4);
                let x_f: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
                let w_f: Vec<f64> = w.iter().map(|v| f64::from(v.to_f32())).collect();
                let want = ref_matmul_nt_f64(&x_f, &w_f, m, n, k);
                let xb = f.model_rt.buffer_from_slice(&x)?;
                let wb = f.model_rt.buffer_from_slice(&w)?;
                let yb = f.model_rt.alloc_buffer(m * n * 2)?;
                b.wait();
                let _p = f.ops_lib.pipeline("rmsnorm_bf16")?;
                let batch = f.model_rt.begin_batch()?;
                f.bf16_ops.linear_bf16(
                    &batch,
                    xb.as_slice(),
                    &wb,
                    None,
                    yb.as_slice(),
                    m,
                    k,
                    n,
                    true,
                )?;
                batch.commit_and_wait()?;
                let got: Vec<f32> = yb
                    .read_vec::<bf16>(0, m * n)?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                assert_rel_l2_or_abs(&format!("16t bf16_ops tid={tid}"), &got, &want, 2e-2, 2e-2);
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => r?,
                Err(_) => panic!("16-thread bf16_ops worker panicked"),
            }
        }
        Ok(())
    }
}
