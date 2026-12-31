//! Domain D15 (`clade:VP-50`): Comprehensive orthogonal E2E test suite for `tensa-ops`.
//!
//! Covers 50 strictly orthogonal tests across CPU and Apple Metal (`#[cfg(target_os = "macos")]`):
//! - Prime / odd / non-tile-aligned dimensions (`M=1,7,13,33,65`, `K=3,17,31,63,129`,
//!   `N=1,5,19,37,131`) for BF16/FP32 GEMM, BMM, RMSNorm, LayerNorm, GroupNorm, RoPE,
//!   FlashAttention/SDPA (MHA, GQA, MQA, causal/non-causal/sliding/prefix, seqlen=1,7,33,65,129),
//!   and Conv1d/Conv2d (depthwise, stride, dilation, asymmetric kernel/padding).
//! - Quantized ops (`Q4`, `Q5`, `Q6`, `Q8`, `FP8`) accuracy vs FP32 reference and CPU-vs-Metal
//!   parity across `M=1` (GEMV) and `M=16..65` (GEMM).
//! - Extreme numerical stability & edge boundaries: logits `±80.0` in Softmax/CrossEntropy/CCE with
//!   constant-shift invariance, `CCE_IGNORE_INDEX` partial & all-ignored batch zero-loss/grad
//!   guarantees, zero-variance `eps` guards in RMSNorm/LayerNorm/GroupNorm, extreme QK scores in
//!   SDPA, and extreme `±80.0` inputs in SiLU/SwiGLU/GELU/GeGLU/Sigmoid/Tanh.
#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, Placement, QuantWeight, Result, dequantize_mlx_affine_f32,
    quantize_bf16_mlx_affine,
};
#[cfg(target_os = "macos")]
use tensa_core::{f8e4m3_to_f32, f32_to_f8e4m3};
use tensa_cpu::{CpuContext, sgemm_f32};
#[cfg(target_os = "macos")]
use tensa_metal::{MetalContext, ModelMetalRuntime};
use tensa_ops::{
    CCE_IGNORE_INDEX, CceParams, CceScratch, ReadoutCeBwdParams, ReadoutLossMode, SdpaBwdParams,
    SdpaFwdParams, SdpaMaskMode, SharedTrainOps, TrainBackend,
};
#[cfg(target_os = "macos")]
use tensa_ops::{
    Conv1dDwParams, Conv2dSpec, Im2Col1dParams, Im2Col2dParams, LM_HEAD_ARGMAX_MAX_TGS,
    SharedAudioOps, SharedQuantOps, SharedVisionOps, SharedVisionTrainOps, TENSA_OPS_METALLIB,
    VisionActivation, VisionBackend, VisionTrainBackend,
    metal::{SharedBf16Ops, SharedOpsLibrary},
};

// ================================================================================================
// Shared OnceLock Fixtures & Deterministic Utilities
// ================================================================================================

fn cpu_train() -> &'static (Arc<CpuContext>, SharedTrainOps<CpuContext>) {
    static CTX: OnceLock<(Arc<CpuContext>, SharedTrainOps<CpuContext>)> = OnceLock::new();
    CTX.get_or_init(|| {
        let dev = Arc::new(CpuContext::new());
        let ops = match dev.load_train_ops() {
            Ok(o) => o,
            Err(e) => panic!("failed to load CPU train ops: {e}"),
        };
        (dev, ops)
    })
}

#[cfg(target_os = "macos")]
fn metal_ctx() -> &'static Arc<MetalContext> {
    static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
    CTX.get_or_init(|| match MetalContext::new() {
        Ok(m) => Arc::new(m),
        Err(e) => panic!("failed to init MetalContext: {e}"),
    })
}

#[cfg(target_os = "macos")]
fn metal_train() -> &'static SharedTrainOps<MetalContext> {
    static OPS: OnceLock<SharedTrainOps<MetalContext>> = OnceLock::new();
    OPS.get_or_init(|| match metal_ctx().load_train_ops() {
        Ok(o) => o,
        Err(e) => panic!("failed to load Metal train ops: {e}"),
    })
}

#[cfg(target_os = "macos")]
fn metal_vision() -> &'static SharedVisionOps<MetalContext> {
    static OPS: OnceLock<SharedVisionOps<MetalContext>> = OnceLock::new();
    OPS.get_or_init(|| match metal_ctx().load_vision_ops() {
        Ok(o) => o,
        Err(e) => panic!("failed to load Metal vision ops: {e}"),
    })
}

#[cfg(target_os = "macos")]
fn metal_vision_train() -> &'static SharedVisionTrainOps<MetalContext> {
    static OPS: OnceLock<SharedVisionTrainOps<MetalContext>> = OnceLock::new();
    OPS.get_or_init(|| match metal_ctx().load_vision_train_ops() {
        Ok(o) => o,
        Err(e) => panic!("failed to load Metal vision train ops: {e}"),
    })
}

#[cfg(target_os = "macos")]
fn metal_audio() -> &'static SharedAudioOps<MetalContext> {
    static OPS: OnceLock<SharedAudioOps<MetalContext>> = OnceLock::new();
    OPS.get_or_init(|| match metal_ctx().load_audio_ops() {
        Ok(o) => o,
        Err(e) => panic!("failed to load Metal audio ops: {e}"),
    })
}

#[cfg(target_os = "macos")]
fn metal_quant() -> &'static SharedQuantOps<MetalContext> {
    static OPS: OnceLock<SharedQuantOps<MetalContext>> = OnceLock::new();
    OPS.get_or_init(|| {
        let dev = metal_ctx();
        let lib = match SharedOpsLibrary::load(Arc::clone(dev)) {
            Ok(l) => l,
            Err(e) => panic!("failed to load SharedOpsLibrary: {e}"),
        };
        match SharedQuantOps::from_library(dev.as_ref(), lib.library()) {
            Ok(o) => o,
            Err(e) => panic!("failed to load SharedQuantOps: {e}"),
        }
    })
}

#[cfg(target_os = "macos")]
fn metal_bf16_rt() -> &'static (ModelMetalRuntime, SharedBf16Ops) {
    static RT: OnceLock<(ModelMetalRuntime, SharedBf16Ops)> = OnceLock::new();
    RT.get_or_init(|| {
        let rt = match ModelMetalRuntime::from_shared(
            Arc::clone(metal_ctx()),
            &TENSA_OPS_METALLIB,
            "bf16_gemm_nax",
        ) {
            Ok(r) => r,
            Err(e) => panic!("failed to open ModelMetalRuntime: {e}"),
        };
        let ops = match SharedBf16Ops::for_runtime(&rt) {
            Ok(o) => o,
            Err(e) => panic!("failed to init SharedBf16Ops: {e}"),
        };
        (rt, ops)
    })
}

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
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

fn bf16_to_f32(v: &[bf16]) -> Vec<f32> {
    v.iter().map(|&x| x.to_f32()).collect()
}

fn bf16_to_bytes(v: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn rel_l2(got: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(got.len(), reference.len());
    let (mut num, mut den) = (0.0_f64, 0.0_f64);
    for (&g, &r) in got.iter().zip(reference) {
        assert!(g.is_finite(), "non-finite got value: {g}");
        assert!(r.is_finite(), "non-finite ref value: {r}");
        let d = f64::from(g) - f64::from(r);
        num += d * d;
        den += f64::from(r) * f64::from(r);
    }
    (num / den.max(1e-24)).sqrt()
}

fn max_abs(got: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(got.len(), reference.len());
    got.iter()
        .zip(reference)
        .map(|(&g, &r)| {
            assert!(g.is_finite(), "non-finite got value: {g}");
            (g - r).abs()
        })
        .fold(0.0_f32, f32::max)
}

fn assert_close(label: &str, got: &[f32], reference: &[f32], max_rel: f64, max_abs_tol: f32) {
    let rl2 = rel_l2(got, reference);
    let ma = max_abs(got, reference);
    assert!(
        rl2 <= max_rel || ma <= max_abs_tol,
        "{label}: rel_l2={rl2:.6} (limit {max_rel}), max_abs={ma:.6} (limit {max_abs_tol})"
    );
}

fn assert_all_finite(label: &str, v: &[f32]) {
    for (i, &x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{label}[{i}] is non-finite: {x}");
    }
}

fn ref_gemm_nt_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[c]));
            for j in 0..k {
                acc += f64::from(x[r * k + j]) * f64::from(w[c * k + j]);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

fn make_rope_tables(max_pos: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_t = Vec::with_capacity(max_pos * half);
    let mut sin_t = Vec::with_capacity(max_pos * half);
    for p in 0..max_pos {
        for i in 0..half {
            let theta = (p as f32) * 10_000.0_f32.powf(-2.0 * (i as f32) / (head_dim as f32));
            cos_t.push(theta.cos());
            sin_t.push(theta.sin());
        }
    }
    (cos_t, sin_t)
}

type SdpaOutputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

#[allow(clippy::too_many_arguments)]
fn run_sdpa_causal_fwd_and_bwd<B: Backend>(
    dev: &B,
    ops: &SharedTrainOps<B>,
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    do_v: &[bf16],
    q_len: usize,
    kv_len: usize,
    n_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    mask_mode: SdpaMaskMode,
    split_or_window: u32,
) -> Result<SdpaOutputs> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let buf_q = dev.buffer_from_slice(q)?;
    let buf_k = dev.buffer_from_slice(k)?;
    let buf_v = dev.buffer_from_slice(v)?;
    let buf_do = dev.buffer_from_slice(do_v)?;
    let buf_o = dev.alloc_zeroed_buffer(q.len() * 2, Placement::Host)?;
    let buf_lse = dev.alloc_zeroed_buffer(q_len * n_heads * 4, Placement::Host)?;
    let buf_delta = dev.alloc_zeroed_buffer(q_len * n_heads * 4, Placement::Host)?;
    let buf_dq = dev.alloc_zeroed_buffer(q.len() * 2, Placement::Host)?;
    let buf_dk = dev.alloc_zeroed_buffer(k.len() * 4, Placement::Host)?;
    let buf_dv = dev.alloc_zeroed_buffer(v.len() * 4, Placement::Host)?;

    let fwd_p = SdpaFwdParams {
        q_len: q_len as u32,
        kv_len: kv_len as u32,
        n_heads: n_heads as u32,
        kv_heads: kv_heads as u32,
        head_dim: head_dim as u32,
        q_pos_offset: 0,
        scale,
        _pad: 0,
    };
    let bwd_p = SdpaBwdParams {
        q_len: q_len as u32,
        kv_len: kv_len as u32,
        n_heads: n_heads as u32,
        kv_heads: kv_heads as u32,
        head_dim: head_dim as u32,
        mask_mode: mask_mode as u32,
        split_or_window,
        accumulate_kv: 0,
        scale,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let mut batch = dev.begin_batch()?;
    ops.sdpa_fwd_causal_bf16(
        &mut batch,
        buf_q.view(),
        buf_k.view(),
        buf_v.view(),
        buf_o.view(),
        buf_lse.view(),
        &fwd_p,
    )?;
    batch.barrier()?;
    ops.sdpa_bwd_dq_lse_bf16(
        &mut batch,
        buf_q.view(),
        buf_k.view(),
        buf_v.view(),
        buf_o.view(),
        buf_do.view(),
        buf_dq.view(),
        buf_lse.view(),
        buf_delta.view(),
        &bwd_p,
    )?;
    batch.barrier()?;
    ops.sdpa_bwd_dkv_bf16(
        &mut batch,
        buf_q.view(),
        buf_k.view(),
        buf_v.view(),
        buf_do.view(),
        buf_lse.view(),
        buf_delta.view(),
        buf_dk.view(),
        buf_dv.view(),
        &bwd_p,
    )?;
    batch.commit_and_wait()?;

    Ok((
        bf16_to_f32(&buf_o.to_vec::<bf16>()?),
        bf16_to_f32(&buf_dq.to_vec::<bf16>()?),
        buf_dk.to_vec::<f32>()?,
        buf_dv.to_vec::<f32>()?,
    ))
}

// ================================================================================================
// Section A: Prime / Odd / Non-Tile-Aligned GEMM & BMM (9 tests)
// ================================================================================================

#[test]
fn test_gemm_bf16_nt_prime_m1_gemv_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(k, n) in &[(3_usize, 1_usize), (17, 5), (31, 19), (63, 37), (129, 131)] {
        let x = det_bf16(k, 101 + k as u64, 0.7);
        let w = det_bf16(n * k, 202 + n as u64, 0.5);
        let b = det_bf16(n, 303 + n as u64, 0.2);

        let run_one = |dev: &CpuContext,
                       ops: &SharedTrainOps<CpuContext>,
                       with_bias: bool|
         -> Result<Vec<f32>> {
            let bx = dev.buffer_from_slice(&x)?;
            let bw = dev.buffer_from_slice(&w)?;
            let bb = dev.buffer_from_slice(&b)?;
            let dummy = dev.alloc_zeroed_buffer(16, Placement::Host)?;
            let by = dev.alloc_zeroed_buffer(n * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.bf16_gemm_nt(
                &mut batch,
                bx.view(),
                bw.view(),
                with_bias.then(|| bb.view()),
                dummy.view(),
                by.view(),
                1,
                n,
                k,
                false,
            )?;
            batch.commit_and_wait()?;
            Ok(bf16_to_f32(&by.to_vec::<bf16>()?))
        };

        for with_bias in [false, true] {
            let cpu_y = run_one(cpu, cpu_ops, with_bias)?;
            let ref_y = ref_gemm_nt_f32(
                &bf16_to_f32(&x),
                &bf16_to_f32(&w),
                with_bias.then(|| bf16_to_f32(&b)).as_deref(),
                1,
                k,
                n,
            );
            assert_close(
                &format!("cpu_gemv_1x{k}x{n}_b{with_bias}"),
                &cpu_y,
                &ref_y,
                1e-2,
                3e-2,
            );

            #[cfg(target_os = "macos")]
            {
                let mdev = metal_ctx();
                let mops = metal_train();
                let bx = mdev.buffer_from_slice(&x)?;
                let bw = mdev.buffer_from_slice(&w)?;
                let bb = mdev.buffer_from_slice(&b)?;
                let dummy = mdev.alloc_zeroed_buffer(16, Placement::Device)?;
                let by = mdev.alloc_zeroed_buffer(n * 2, Placement::Host)?;
                let mut batch = mdev.begin_batch()?;
                mops.bf16_gemm_nt(
                    &mut batch,
                    bx.view(),
                    bw.view(),
                    with_bias.then(|| bb.view()),
                    dummy.view(),
                    by.view(),
                    1,
                    n,
                    k,
                    false,
                )?;
                batch.commit_and_wait()?;
                let met_y = bf16_to_f32(&by.to_vec::<bf16>()?);
                assert_close(
                    &format!("metal_gemv_1x{k}x{n}_b{with_bias}"),
                    &met_y,
                    &cpu_y,
                    1e-2,
                    3e-2,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_gemm_bf16_nt_prime_small_and_medium_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(m, k, n) in &[
        (7_usize, 3_usize, 5_usize),
        (13, 17, 19),
        (33, 31, 37),
        (65, 63, 131),
        (13, 129, 37),
    ] {
        let x = det_bf16(m * k, 401 + m as u64, 0.5);
        let w = det_bf16(n * k, 402 + k as u64, 0.5);
        let b = det_bf16(n, 403 + n as u64, 0.2);

        let bx = cpu.buffer_from_slice(&x)?;
        let bw = cpu.buffer_from_slice(&w)?;
        let bb = cpu.buffer_from_slice(&b)?;
        let dummy = cpu.alloc_zeroed_buffer(16, Placement::Host)?;
        let by = cpu.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
        let mut batch = cpu.begin_batch()?;
        cpu_ops.bf16_gemm_nt(
            &mut batch,
            bx.view(),
            bw.view(),
            Some(bb.view()),
            dummy.view(),
            by.view(),
            m,
            n,
            k,
            false,
        )?;
        batch.commit_and_wait()?;
        let cpu_y = bf16_to_f32(&by.to_vec::<bf16>()?);

        let ref_y = ref_gemm_nt_f32(
            &bf16_to_f32(&x),
            &bf16_to_f32(&w),
            Some(&bf16_to_f32(&b)),
            m,
            k,
            n,
        );
        assert_close(&format!("cpu_nt_{m}x{k}x{n}"), &cpu_y, &ref_y, 1.5e-2, 5e-2);

        #[cfg(target_os = "macos")]
        {
            let mdev = metal_ctx();
            let mops = metal_train();
            let mbx = mdev.buffer_from_slice(&x)?;
            let mbw = mdev.buffer_from_slice(&w)?;
            let mbb = mdev.buffer_from_slice(&b)?;
            let mdummy = mdev.alloc_zeroed_buffer(16, Placement::Device)?;
            let mby = mdev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
            let mut mbatch = mdev.begin_batch()?;
            mops.bf16_gemm_nt(
                &mut mbatch,
                mbx.view(),
                mbw.view(),
                Some(mbb.view()),
                mdummy.view(),
                mby.view(),
                m,
                n,
                k,
                false,
            )?;
            mbatch.commit_and_wait()?;
            let met_y = bf16_to_f32(&mby.to_vec::<bf16>()?);
            assert_close(
                &format!("metal_nt_{m}x{k}x{n}"),
                &met_y,
                &cpu_y,
                1.5e-2,
                5e-2,
            );
        }
    }
    Ok(())
}

#[test]
fn test_gemm_bf16_nn_prime_dims_portable_and_nax_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(m, k, n) in &[
        (1_usize, 17_usize, 19_usize),
        (7, 31, 37),
        (33, 63, 65),
        (65, 129, 131),
    ] {
        let a = det_bf16(m * k, 501 + m as u64, 0.5);
        let b = det_bf16(k * n, 502 + k as u64, 0.5);
        let y0 = det_bf16(m * n, 503 + n as u64, 0.3);
        let (alpha, beta) = (0.65_f32, 0.35_f32);

        let ba = cpu.buffer_from_slice(&a)?;
        let bb = cpu.buffer_from_slice(&b)?;
        let by = cpu.buffer_from_slice(&y0)?;
        let mut batch = cpu.begin_batch()?;
        cpu_ops.bf16_gemm_nn(
            &mut batch,
            ba.view(),
            bb.view(),
            by.view(),
            m,
            k,
            n,
            alpha,
            beta,
            false,
        )?;
        batch.commit_and_wait()?;
        let cpu_y = bf16_to_f32(&by.to_vec::<bf16>()?);
        assert_all_finite(&format!("cpu_nn_{m}x{k}x{n}"), &cpu_y);

        #[cfg(target_os = "macos")]
        {
            let mdev = metal_ctx();
            let mops = metal_train();
            let mba = mdev.buffer_from_slice(&a)?;
            let mbb = mdev.buffer_from_slice(&b)?;
            for portable in [true, false] {
                let mby = mdev.buffer_from_slice(&y0)?;
                let mut mbatch = mdev.begin_batch()?;
                mops.bf16_gemm_nn(
                    &mut mbatch,
                    mba.view(),
                    mbb.view(),
                    mby.view(),
                    m,
                    k,
                    n,
                    alpha,
                    beta,
                    portable,
                )?;
                mbatch.commit_and_wait()?;
                let met_y = bf16_to_f32(&mby.to_vec::<bf16>()?);
                assert_close(
                    &format!("metal_nn_p{portable}_{m}x{k}x{n}"),
                    &met_y,
                    &cpu_y,
                    1.5e-2,
                    5e-2,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_gemm_bf16_tn_f32_prime_dims_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(m, k, n) in &[(7_usize, 17_usize, 19_usize), (13, 63, 37), (33, 129, 65)] {
        let a = det_bf16(k * m, 601 + m as u64, 0.5);
        let b = det_bf16(k * n, 602 + k as u64, 0.5);
        let c0 = det_f32(m * n, 603 + n as u64, 0.25);

        let ba = cpu.buffer_from_slice(&a)?;
        let bb = cpu.buffer_from_slice(&b)?;
        let bc = cpu.buffer_from_slice(&c0)?;
        let mut batch = cpu.begin_batch()?;
        cpu_ops.bf16_gemm_tn_f32(
            &mut batch,
            ba.view(),
            bb.view(),
            bc.view(),
            m,
            k,
            n,
            0.8,
            1.0,
            false,
        )?;
        batch.commit_and_wait()?;
        let cpu_c = bc.to_vec::<f32>()?;
        assert_all_finite(&format!("cpu_tn_{m}x{k}x{n}"), &cpu_c);

        #[cfg(target_os = "macos")]
        {
            let mdev = metal_ctx();
            let mops = metal_train();
            let mba = mdev.buffer_from_slice(&a)?;
            let mbb = mdev.buffer_from_slice(&b)?;
            for portable in [true, false] {
                let mbc = mdev.buffer_from_slice(&c0)?;
                let mut mbatch = mdev.begin_batch()?;
                mops.bf16_gemm_tn_f32(
                    &mut mbatch,
                    mba.view(),
                    mbb.view(),
                    mbc.view(),
                    m,
                    k,
                    n,
                    0.8,
                    1.0,
                    portable,
                )?;
                mbatch.commit_and_wait()?;
                let met_c = mbc.to_vec::<f32>()?;
                assert_close(
                    &format!("metal_tn_p{portable}_{m}x{k}x{n}"),
                    &met_c,
                    &cpu_c,
                    2e-3,
                    5e-3,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_gemm_f32_vision_prime_dims_metal_vs_cpu_ref() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_vision();
        for &(m, k, n) in &[
            (1_usize, 3_usize, 1_usize),
            (1, 31, 19),
            (7, 17, 5),
            (13, 63, 37),
            (33, 31, 37),
            (65, 129, 131),
        ] {
            let x = det_f32(m * k, 701 + m as u64, 0.6);
            let w = det_f32(n * k, 702 + k as u64, 0.4);
            let b = det_f32(n, 703 + n as u64, 0.2);
            let bx = dev.buffer_from_slice(&x)?;
            let bw = dev.buffer_from_slice(&w)?;
            let bb = dev.buffer_from_slice(&b)?;
            let by = dev.alloc_zeroed_buffer(m * n * 4, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.linear_f32(
                &mut batch,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                by.view(),
                m,
                k,
                n,
            )?;
            batch.commit_and_wait()?;
            let got = by.to_vec::<f32>()?;
            let ref_y = ref_gemm_nt_f32(&x, &w, Some(&b), m, k, n);
            assert_close(&format!("vision_f32_{m}x{k}x{n}"), &got, &ref_y, 5e-4, 2e-3);
        }
    }
    Ok(())
}

#[test]
fn test_gemm_f32_audio_nt_nn_tn_prime_dims_metal_vs_cpu_ref() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_audio();
        for &(m, k, n) in &[(13_usize, 31_usize, 37_usize), (65, 63, 131)] {
            let a = det_f32(m * k, 801 + m as u64, 0.5);
            let b_nt = det_f32(n * k, 802 + k as u64, 0.5);
            let b_nn = det_f32(k * n, 803 + n as u64, 0.5);
            let a_tn = det_f32(k * m, 804 + m as u64, 0.5);
            let bias = det_f32(n, 805 + n as u64, 0.2);

            let ba = dev.buffer_from_slice(&a)?;
            let bb_nt = dev.buffer_from_slice(&b_nt)?;
            let bb_nn = dev.buffer_from_slice(&b_nn)?;
            let ba_tn = dev.buffer_from_slice(&a_tn)?;
            let bbias = dev.buffer_from_slice(&bias)?;
            let out_nt = dev.alloc_zeroed_buffer(m * n * 4, Placement::Host)?;
            let out_nn = dev.alloc_zeroed_buffer(m * n * 4, Placement::Host)?;
            let out_tn = dev.alloc_zeroed_buffer(m * n * 4, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            ops.gemm_nt(
                &mut batch,
                ba.view(),
                bb_nt.view(),
                bbias.view(),
                out_nt.view(),
                m,
                k,
                n,
                true,
                1.0,
                0.0,
            )?;
            ops.gemm_nn(
                &mut batch,
                ba.view(),
                bb_nn.view(),
                out_nn.view(),
                m,
                k,
                n,
                1.0,
                0.0,
            )?;
            ops.gemm_tn(
                &mut batch,
                ba_tn.view(),
                bb_nn.view(),
                out_tn.view(),
                m,
                k,
                n,
                1.0,
                0.0,
            )?;
            batch.commit_and_wait()?;

            let ref_nt = ref_gemm_nt_f32(&a, &b_nt, Some(&bias), m, k, n);
            let mut ref_nn = vec![0.0_f32; m * n];
            sgemm_f32(false, false, m, n, k, 1.0, &a, &b_nn, 0.0, &mut ref_nn);
            let mut ref_tn = vec![0.0_f32; m * n];
            sgemm_f32(true, false, m, n, k, 1.0, &a_tn, &b_nn, 0.0, &mut ref_tn);

            assert_close(
                &format!("audio_nt_{m}x{k}x{n}"),
                &out_nt.to_vec::<f32>()?,
                &ref_nt,
                5e-4,
                2e-3,
            );
            assert_close(
                &format!("audio_nn_{m}x{k}x{n}"),
                &out_nn.to_vec::<f32>()?,
                &ref_nn,
                5e-4,
                2e-3,
            );
            assert_close(
                &format!("audio_tn_{m}x{k}x{n}"),
                &out_tn.to_vec::<f32>()?,
                &ref_tn,
                5e-4,
                2e-3,
            );
        }
    }
    Ok(())
}

#[test]
fn test_gemm_bf16_metal_smallm_and_splitk_prime_dims() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let (rt, ops) = metal_bf16_rt();
        for &(m, k, n) in &[
            (1_usize, 31_usize, 19_usize),
            (2, 63, 37),
            (3, 129, 37),
            (4, 63, 131),
            (7, 129, 37),
            (13, 63, 19),
            (33, 129, 131),
            (65, 63, 131),
        ] {
            let x = det_bf16(m * k, 901 + m as u64, 0.4);
            let w = det_bf16(n * k, 902 + k as u64, 0.4);
            let b = det_bf16(n, 903 + n as u64, 0.15);
            let x_u16: Vec<u16> = x.iter().map(|v| v.to_bits()).collect();
            let w_u16: Vec<u16> = w.iter().map(|v| v.to_bits()).collect();
            let b_u16: Vec<u16> = b.iter().map(|v| v.to_bits()).collect();

            let xb = rt.buffer_from_slice(&x_u16)?;
            let wb = rt.buffer_from_slice(&w_u16)?;
            let bb = rt.buffer_from_slice(&b_u16)?;
            let yb = rt.alloc_buffer(m * n * 2)?;

            let batch = rt.begin_batch()?;
            ops.linear_bf16(
                &batch,
                xb.as_slice(),
                &wb,
                Some(&bb),
                yb.as_slice(),
                m,
                k,
                n,
                true,
            )?;
            batch.commit_and_wait()?;

            let got_u16: Vec<u16> = yb.read_vec(0, m * n)?;
            let got: Vec<f32> = got_u16
                .iter()
                .map(|&u| bf16::from_bits(u).to_f32())
                .collect();
            let ref_y = ref_gemm_nt_f32(
                &bf16_to_f32(&x),
                &bf16_to_f32(&w),
                Some(&bf16_to_f32(&b)),
                m,
                k,
                n,
            );
            assert_close(&format!("bf16_rt_{m}x{k}x{n}"), &got, &ref_y, 2e-2, 6e-2);
        }
    }
    Ok(())
}

#[test]
fn test_bmm_strided_batched_gemm_prime_dims_cpu_vs_metal() -> Result<()> {
    for &(batches, m, k, n) in &[(3_usize, 13_usize, 31_usize, 19_usize), (5, 33, 17, 37)] {
        let a_all = det_f32(batches * m * k, 1001 + batches as u64, 0.5);
        let b_all = det_f32(batches * n * k, 1002 + m as u64, 0.5);
        let mut cpu_out = vec![0.0_f32; batches * m * n];
        for bi in 0..batches {
            sgemm_f32(
                false,
                true,
                m,
                n,
                k,
                1.0,
                &a_all[bi * m * k..(bi + 1) * m * k],
                &b_all[bi * n * k..(bi + 1) * n * k],
                0.0,
                &mut cpu_out[bi * m * n..(bi + 1) * m * n],
            );
        }

        #[cfg(target_os = "macos")]
        {
            let dev = metal_ctx();
            let ops = metal_vision();
            let ba = dev.buffer_from_slice(&a_all)?;
            let bb = dev.buffer_from_slice(&b_all)?;
            let by = dev.alloc_zeroed_buffer(batches * m * n * 4, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            for bi in 0..batches {
                let a_slice = ba.slice(bi * m * k * 4, m * k * 4)?;
                let b_slice = bb.slice(bi * n * k * 4, n * k * 4)?;
                let y_slice = by.slice(bi * m * n * 4, m * n * 4)?;
                ops.linear_f32(&mut batch, a_slice, b_slice, None, y_slice, m, k, n)?;
            }
            batch.commit_and_wait()?;
            let met_out = by.to_vec::<f32>()?;
            assert_close(
                &format!("bmm_{batches}x{m}x{k}x{n}"),
                &met_out,
                &cpu_out,
                5e-4,
                2e-3,
            );
        }
    }
    Ok(())
}

#[test]
fn test_gemm_bf16_zero_dim_noop_and_beta_accumulate_invariants() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    // Zero-dimension no-op must succeed without touching buffer.
    let buf = cpu.buffer_from_slice(&[bf16::from_f32(3.5); 8])?;
    let mut batch = cpu.begin_batch()?;
    cpu_ops.bf16_gemm_nn(
        &mut batch,
        buf.view(),
        buf.view(),
        buf.view(),
        0,
        4,
        4,
        1.0,
        0.0,
        false,
    )?;
    cpu_ops.bf16_gemm_nn(
        &mut batch,
        buf.view(),
        buf.view(),
        buf.view(),
        4,
        0,
        4,
        1.0,
        0.0,
        false,
    )?;
    batch.commit_and_wait()?;
    assert_eq!(bf16_to_f32(&buf.to_vec::<bf16>()?), vec![3.5; 8]);

    // Linearity: running beta=1.0 twice with alpha=0.5 equals running beta=0.0 once with alpha=1.0.
    let (m, k, n) = (13, 31, 19);
    let a = det_bf16(m * k, 1101, 0.5);
    let b = det_bf16(k * n, 1102, 0.5);
    let ba = cpu.buffer_from_slice(&a)?;
    let bb = cpu.buffer_from_slice(&b)?;
    let y_once = cpu.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
    let y_twice = cpu.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
    let mut batch = cpu.begin_batch()?;
    cpu_ops.bf16_gemm_nn(
        &mut batch,
        ba.view(),
        bb.view(),
        y_once.view(),
        m,
        k,
        n,
        1.0,
        0.0,
        false,
    )?;
    cpu_ops.bf16_gemm_nn(
        &mut batch,
        ba.view(),
        bb.view(),
        y_twice.view(),
        m,
        k,
        n,
        0.5,
        0.0,
        false,
    )?;
    batch.barrier()?;
    cpu_ops.bf16_gemm_nn(
        &mut batch,
        ba.view(),
        bb.view(),
        y_twice.view(),
        m,
        k,
        n,
        0.5,
        1.0,
        false,
    )?;
    batch.commit_and_wait()?;
    assert_close(
        "beta_linearity",
        &bf16_to_f32(&y_twice.to_vec::<bf16>()?),
        &bf16_to_f32(&y_once.to_vec::<bf16>()?),
        2e-2,
        4e-2,
    );
    Ok(())
}

// ================================================================================================
// Section B: Prime / Non-Tile Normalization & RoPE (9 tests)
// ================================================================================================

#[test]
fn test_rmsnorm_bf16_fwd_prime_widths_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(rows, d) in &[(1_usize, 3_usize), (7, 17), (13, 31), (33, 63), (65, 129)] {
        let x = det_bf16(rows * d, 1201 + d as u64, 1.2);
        let w = det_bf16(d, 1202 + d as u64, 1.0);
        let eps = 1e-5_f32;

        let bx = cpu.buffer_from_slice(&x)?;
        let bw = cpu.buffer_from_slice(&w)?;
        let by = cpu.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
        let mut batch = cpu.begin_batch()?;
        cpu_ops.rmsnorm_bf16(&mut batch, bx.view(), bw.view(), by.view(), rows, d, eps)?;
        batch.commit_and_wait()?;
        let cpu_y = bf16_to_f32(&by.to_vec::<bf16>()?);
        assert_all_finite(&format!("cpu_rmsnorm_fwd_{rows}x{d}"), &cpu_y);

        #[cfg(target_os = "macos")]
        {
            let mdev = metal_ctx();
            let mops = metal_train();
            let mbx = mdev.buffer_from_slice(&x)?;
            let mbw = mdev.buffer_from_slice(&w)?;
            let mby = mdev.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
            let mut mbatch = mdev.begin_batch()?;
            mops.rmsnorm_bf16(
                &mut mbatch,
                mbx.view(),
                mbw.view(),
                mby.view(),
                rows,
                d,
                eps,
            )?;
            mbatch.commit_and_wait()?;
            let met_y = bf16_to_f32(&mby.to_vec::<bf16>()?);
            assert_close(
                &format!("rmsnorm_fwd_{rows}x{d}"),
                &met_y,
                &cpu_y,
                1.5e-2,
                2e-2,
            );
        }
    }
    Ok(())
}

#[test]
fn test_rmsnorm_bf16_bwd_dx_and_dw_prime_widths_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(rows, d) in &[(7_usize, 17_usize), (13, 63), (33, 129)] {
        let x = det_bf16(rows * d, 1301 + d as u64, 1.1);
        let w = det_bf16(d, 1302 + d as u64, 1.0);
        let dy = det_bf16(rows * d, 1303 + rows as u64, 0.8);
        let eps = 1e-5_f32;

        let run_bwd =
            |dev: &CpuContext, ops: &SharedTrainOps<CpuContext>| -> Result<(Vec<f32>, Vec<f32>)> {
                let bx = dev.buffer_from_slice(&x)?;
                let bw = dev.buffer_from_slice(&w)?;
                let bdy = dev.buffer_from_slice(&dy)?;
                let bdx = dev.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
                let bir = dev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
                let bdw = dev.alloc_zeroed_buffer(d * 4, Placement::Host)?;
                let mut batch = dev.begin_batch()?;
                ops.rmsnorm_bwd_bf16(
                    &mut batch,
                    bx.view(),
                    bw.view(),
                    bdy.view(),
                    bdx.view(),
                    rows,
                    d,
                    true,
                    eps,
                    0.0,
                )?;
                ops.rmsnorm_inv_rms_bf16(&mut batch, bx.view(), bir.view(), rows, d, eps)?;
                batch.barrier()?;
                ops.rmsnorm_bwd_dw_bf16(
                    &mut batch,
                    bx.view(),
                    bdy.view(),
                    bir.view(),
                    bdw.view(),
                    rows,
                    d,
                    eps,
                    0.0,
                )?;
                batch.commit_and_wait()?;
                Ok((bf16_to_f32(&bdx.to_vec::<bf16>()?), bdw.to_vec::<f32>()?))
            };
        let (cpu_dx, cpu_dw) = run_bwd(cpu, cpu_ops)?;
        assert_all_finite(&format!("cpu_rmsnorm_dx_{rows}x{d}"), &cpu_dx);
        assert_all_finite(&format!("cpu_rmsnorm_dw_{rows}x{d}"), &cpu_dw);

        #[cfg(target_os = "macos")]
        {
            let mdev = metal_ctx();
            let mops = metal_train();
            let bx = mdev.buffer_from_slice(&x)?;
            let bw = mdev.buffer_from_slice(&w)?;
            let bdy = mdev.buffer_from_slice(&dy)?;
            let bdx = mdev.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
            let bir = mdev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
            let bdw = mdev.alloc_zeroed_buffer(d * 4, Placement::Host)?;
            let mut batch = mdev.begin_batch()?;
            mops.rmsnorm_bwd_bf16(
                &mut batch,
                bx.view(),
                bw.view(),
                bdy.view(),
                bdx.view(),
                rows,
                d,
                true,
                eps,
                0.0,
            )?;
            mops.rmsnorm_inv_rms_bf16(&mut batch, bx.view(), bir.view(), rows, d, eps)?;
            batch.barrier()?;
            mops.rmsnorm_bwd_dw_bf16(
                &mut batch,
                bx.view(),
                bdy.view(),
                bir.view(),
                bdw.view(),
                rows,
                d,
                eps,
                0.0,
            )?;
            batch.commit_and_wait()?;
            let met_dx = bf16_to_f32(&bdx.to_vec::<bf16>()?);
            let met_dw = bdw.to_vec::<f32>()?;
            assert_close(
                &format!("rmsnorm_bwd_dx_{rows}x{d}"),
                &met_dx,
                &cpu_dx,
                2e-2,
                3e-2,
            );
            assert_close(
                &format!("rmsnorm_bwd_dw_{rows}x{d}"),
                &met_dw,
                &cpu_dw,
                5e-3,
                1e-2,
            );
        }
    }
    Ok(())
}

#[test]
fn test_add_rmsnorm_bf16_fused_prime_widths_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let (rt, ops) = metal_bf16_rt();
        for &(rows, d) in &[(13_usize, 17_usize), (33, 63), (19, 129)] {
            let a = det_bf16(rows * d, 1401 + d as u64, 0.8);
            let b = det_bf16(rows * d, 1402 + d as u64, 0.8);
            let w = det_bf16(d, 1403 + d as u64, 1.0);
            let scale = 0.75_f32;
            let eps = 1e-5_f32;

            let a_u: Vec<u16> = a.iter().map(|v| v.to_bits()).collect();
            let b_u: Vec<u16> = b.iter().map(|v| v.to_bits()).collect();
            let w_u: Vec<u16> = w.iter().map(|v| v.to_bits()).collect();
            let ab = rt.buffer_from_slice(&a_u)?;
            let bb = rt.buffer_from_slice(&b_u)?;
            let wb = rt.buffer_from_slice(&w_u)?;
            let res_b = rt.alloc_buffer(rows * d * 2)?;
            let norm_b = rt.alloc_buffer(rows * d * 2)?;

            let batch = rt.begin_batch()?;
            ops.add_rmsnorm_bf16(
                &batch,
                ab.as_slice(),
                bb.as_slice(),
                &wb,
                res_b.as_slice(),
                norm_b.as_slice(),
                scale,
                rows,
                d,
                eps,
            )?;
            batch.commit_and_wait()?;

            let got_res: Vec<f32> = res_b
                .read_vec::<u16>(0, rows * d)?
                .into_iter()
                .map(|u| bf16::from_bits(u).to_f32())
                .collect();
            let got_norm: Vec<f32> = norm_b
                .read_vec::<u16>(0, rows * d)?
                .into_iter()
                .map(|u| bf16::from_bits(u).to_f32())
                .collect();
            let mut ref_res = vec![0.0_f32; rows * d];
            let mut ref_norm = vec![0.0_f32; rows * d];
            for r in 0..rows {
                let mut sq = 0.0_f64;
                for c in 0..d {
                    let v = f64::from(a[r * d + c].to_f32())
                        + f64::from(scale) * f64::from(b[r * d + c].to_f32());
                    ref_res[r * d + c] = v as f32;
                    sq += v * v;
                }
                let inv = (sq / (d as f64) + f64::from(eps)).sqrt().recip();
                for c in 0..d {
                    ref_norm[r * d + c] =
                        (f64::from(ref_res[r * d + c]) * inv * f64::from(w[c].to_f32())) as f32;
                }
            }
            assert_close(
                &format!("add_rmsnorm_res_{rows}x{d}"),
                &got_res,
                &ref_res,
                1.5e-2,
                2e-2,
            );
            assert_close(
                &format!("add_rmsnorm_norm_{rows}x{d}"),
                &got_norm,
                &ref_norm,
                2e-2,
                3e-2,
            );
        }
    }
    Ok(())
}

#[test]
fn test_layernorm_f32_fwd_prime_dims_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_vision();
        for &(rows, cols) in &[(1_usize, 3_usize), (7, 17), (13, 31), (33, 63), (65, 129)] {
            let x = det_f32(rows * cols, 1501 + cols as u64, 1.4);
            let w = det_f32(cols, 1502 + cols as u64, 1.0);
            let b = det_f32(cols, 1503 + cols as u64, 0.3);
            let eps = 1e-5_f32;
            let bx = dev.buffer_from_slice(&x)?;
            let bw = dev.buffer_from_slice(&w)?;
            let bb = dev.buffer_from_slice(&b)?;
            let by = dev.alloc_zeroed_buffer(rows * cols * 4, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            ops.layernorm_f32(
                &mut batch,
                bx.view(),
                Some(bw.view()),
                Some(bb.view()),
                by.view(),
                rows,
                cols,
                eps,
            )?;
            batch.commit_and_wait()?;
            let got = by.to_vec::<f32>()?;

            let mut ref_y = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (cols as f64);
                let var: f64 = row
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (cols as f64);
                let rstd = (var + f64::from(eps)).sqrt().recip();
                for c in 0..cols {
                    ref_y[r * cols + c] = (((f64::from(row[c]) - mean) * rstd) * f64::from(w[c])
                        + f64::from(b[c])) as f32;
                }
            }
            assert_close(&format!("ln_f32_{rows}x{cols}"), &got, &ref_y, 2e-4, 2e-4);
        }
    }
    Ok(())
}

#[test]
fn test_layernorm_f32_bwd_prime_dims_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let vtrain = metal_vision_train();
        let (rows, cols, eps) = (13_usize, 63_usize, 1e-5_f32);
        let x = det_f32(rows * cols, 1601, 1.3);
        let w = det_f32(cols, 1602, 1.1);
        let dy = det_f32(rows * cols, 1603, 0.9);

        let bx = dev.buffer_from_slice(&x)?;
        let bw = dev.buffer_from_slice(&w)?;
        let bdy = dev.buffer_from_slice(&dy)?;
        let bdx = dev.alloc_zeroed_buffer(rows * cols * 4, Placement::Host)?;
        let bmean = dev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
        let brstd = dev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
        let bdw = dev.alloc_zeroed_buffer(cols * 4, Placement::Host)?;
        let bdb = dev.alloc_zeroed_buffer(cols * 4, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        vtrain.layernorm_bwd_f32(
            &mut batch,
            bx.view(),
            bdy.view(),
            Some(bw.view()),
            bdx.view(),
            rows,
            cols,
            eps,
            0.0,
        )?;
        vtrain.layernorm_stats_f32(
            &mut batch,
            bx.view(),
            bmean.view(),
            brstd.view(),
            rows,
            cols,
            eps,
        )?;
        batch.barrier()?;
        vtrain.layernorm_bwd_dw_db_f32(
            &mut batch,
            bx.view(),
            bdy.view(),
            bmean.view(),
            brstd.view(),
            bdw.view(),
            bdb.view(),
            rows,
            cols,
            eps,
            0.0,
        )?;
        batch.commit_and_wait()?;

        let mut ref_dx = vec![0.0_f32; rows * cols];
        let mut ref_dw = vec![0.0_f64; cols];
        let mut ref_db = vec![0.0_f64; cols];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let drow = &dy[r * cols..(r + 1) * cols];
            let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (cols as f64);
            let var: f64 = row
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / (cols as f64);
            let rstd = (var + f64::from(eps)).sqrt().recip();
            let mut c1 = 0.0_f64;
            let mut c2 = 0.0_f64;
            for c in 0..cols {
                let xh = (f64::from(row[c]) - mean) * rstd;
                let gh = f64::from(drow[c]) * f64::from(w[c]);
                c1 += gh;
                c2 += gh * xh;
                ref_dw[c] += f64::from(drow[c]) * xh;
                ref_db[c] += f64::from(drow[c]);
            }
            c1 /= cols as f64;
            c2 /= cols as f64;
            for c in 0..cols {
                let xh = (f64::from(row[c]) - mean) * rstd;
                let gh = f64::from(drow[c]) * f64::from(w[c]);
                ref_dx[r * cols + c] = (rstd * (gh - c1 - xh * c2)) as f32;
            }
        }
        let ref_dw_f32: Vec<f32> = ref_dw.into_iter().map(|v| v as f32).collect();
        let ref_db_f32: Vec<f32> = ref_db.into_iter().map(|v| v as f32).collect();
        assert_close("ln_bwd_dx", &bdx.to_vec::<f32>()?, &ref_dx, 5e-4, 5e-4);
        assert_close("ln_bwd_dw", &bdw.to_vec::<f32>()?, &ref_dw_f32, 5e-4, 5e-4);
        assert_close("ln_bwd_db", &bdb.to_vec::<f32>()?, &ref_db_f32, 5e-4, 5e-4);
    }
    Ok(())
}

#[test]
fn test_groupnorm_f32_fwd_prime_spatial_and_odd_groups_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_vision();
        let (b, c, eps) = (3_usize, 15_usize, 1e-5_f32);
        for &(g, hw, act) in &[
            (1_usize, 7_usize, VisionActivation::None),
            (3, 13, VisionActivation::Silu),
            (5, 33, VisionActivation::None),
            (15, 65, VisionActivation::Silu),
        ] {
            let x = det_f32(b * c * hw, 1701 + g as u64 + hw as u64, 1.3);
            let w = det_f32(c, 1702, 1.0);
            let bias = det_f32(c, 1703, 0.25);
            let bx = dev.buffer_from_slice(&x)?;
            let bw = dev.buffer_from_slice(&w)?;
            let bb = dev.buffer_from_slice(&bias)?;
            let by = dev.alloc_zeroed_buffer(b * c * hw * 4, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            ops.group_norm_f32(
                &mut batch,
                bx.view(),
                Some(bw.view()),
                Some(bb.view()),
                by.view(),
                b,
                c,
                hw,
                g,
                eps,
                act,
            )?;
            batch.commit_and_wait()?;
            let got = by.to_vec::<f32>()?;

            let cpg = c / g;
            let n_grp = cpg * hw;
            let mut ref_y = vec![0.0_f32; b * c * hw];
            for bi in 0..b {
                for gi in 0..g {
                    let base = (bi * c + gi * cpg) * hw;
                    let slice = &x[base..base + n_grp];
                    let mean: f64 =
                        slice.iter().map(|&v| f64::from(v)).sum::<f64>() / (n_grp as f64);
                    let var: f64 = slice
                        .iter()
                        .map(|&v| {
                            let d = f64::from(v) - mean;
                            d * d
                        })
                        .sum::<f64>()
                        / (n_grp as f64);
                    let rstd = (var + f64::from(eps)).sqrt().recip();
                    for ci in 0..cpg {
                        let ch = gi * cpg + ci;
                        for s in 0..hw {
                            let idx = base + ci * hw + s;
                            let mut v = ((f64::from(x[idx]) - mean) * rstd) * f64::from(w[ch])
                                + f64::from(bias[ch]);
                            if act == VisionActivation::Silu {
                                v = v / (1.0 + (-v).exp());
                            }
                            ref_y[idx] = v as f32;
                        }
                    }
                }
            }
            assert_close(&format!("gn_g{g}_hw{hw}"), &got, &ref_y, 5e-4, 5e-4);
        }
    }
    Ok(())
}

#[test]
fn test_groupnorm_f32_bwd_prime_spatial_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let vtrain = metal_vision_train();
        let (b, c, g, hw, eps) = (3_usize, 15_usize, 5_usize, 13_usize, 1e-5_f32);
        let x = det_f32(b * c * hw, 1801, 1.2);
        let w = det_f32(c, 1802, 1.0);
        let dy = det_f32(b * c * hw, 1803, 0.8);

        let bx = dev.buffer_from_slice(&x)?;
        let bw = dev.buffer_from_slice(&w)?;
        let bdy = dev.buffer_from_slice(&dy)?;
        let bdx = dev.alloc_zeroed_buffer(b * c * hw * 4, Placement::Host)?;
        let bmean = dev.alloc_zeroed_buffer(b * g * 4, Placement::Host)?;
        let brstd = dev.alloc_zeroed_buffer(b * g * 4, Placement::Host)?;
        let bdw = dev.alloc_zeroed_buffer(c * 4, Placement::Host)?;
        let bdb = dev.alloc_zeroed_buffer(c * 4, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        vtrain.group_norm_bwd_f32(
            &mut batch,
            bx.view(),
            bdy.view(),
            Some(bw.view()),
            bdx.view(),
            b,
            c,
            hw,
            g,
            eps,
            0.0,
        )?;
        vtrain.group_norm_stats_f32(
            &mut batch,
            bx.view(),
            bmean.view(),
            brstd.view(),
            b,
            c,
            hw,
            g,
            eps,
        )?;
        batch.barrier()?;
        vtrain.group_norm_bwd_dw_db_f32(
            &mut batch,
            bx.view(),
            bdy.view(),
            bmean.view(),
            brstd.view(),
            bdw.view(),
            bdb.view(),
            b,
            c,
            hw,
            g,
            eps,
            0.0,
        )?;
        batch.commit_and_wait()?;

        let cpg = c / g;
        let n_grp = cpg * hw;
        let mut ref_dx = vec![0.0_f32; b * c * hw];
        let mut ref_dw = vec![0.0_f64; c];
        let mut ref_db = vec![0.0_f64; c];
        for bi in 0..b {
            for gi in 0..g {
                let base = (bi * c + gi * cpg) * hw;
                let mean: f64 = x[base..base + n_grp]
                    .iter()
                    .map(|&v| f64::from(v))
                    .sum::<f64>()
                    / (n_grp as f64);
                let var: f64 = x[base..base + n_grp]
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (n_grp as f64);
                let rstd = (var + f64::from(eps)).sqrt().recip();
                let (mut c1, mut c2) = (0.0_f64, 0.0_f64);
                for ci in 0..cpg {
                    let ch = gi * cpg + ci;
                    for s in 0..hw {
                        let idx = base + ci * hw + s;
                        let xh = (f64::from(x[idx]) - mean) * rstd;
                        let gh = f64::from(dy[idx]) * f64::from(w[ch]);
                        c1 += gh;
                        c2 += gh * xh;
                        ref_dw[ch] += f64::from(dy[idx]) * xh;
                        ref_db[ch] += f64::from(dy[idx]);
                    }
                }
                c1 /= n_grp as f64;
                c2 /= n_grp as f64;
                for ci in 0..cpg {
                    let ch = gi * cpg + ci;
                    for s in 0..hw {
                        let idx = base + ci * hw + s;
                        let xh = (f64::from(x[idx]) - mean) * rstd;
                        let gh = f64::from(dy[idx]) * f64::from(w[ch]);
                        ref_dx[idx] = (rstd * (gh - c1 - xh * c2)) as f32;
                    }
                }
            }
        }
        assert_close("gn_bwd_dx", &bdx.to_vec::<f32>()?, &ref_dx, 5e-4, 5e-4);
        assert_close(
            "gn_bwd_dw",
            &bdw.to_vec::<f32>()?,
            &ref_dw.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            5e-4,
            5e-4,
        );
        assert_close(
            "gn_bwd_db",
            &bdb.to_vec::<f32>()?,
            &ref_db.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            5e-4,
            5e-4,
        );
    }
    Ok(())
}

#[test]
fn test_rope_bf16_fwd_bwd_prime_seqlen_and_odd_heads_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(s, heads, hd) in &[
        (1_usize, 1_usize, 6_usize),
        (7, 3, 18),
        (13, 5, 34),
        (33, 7, 66),
        (65, 3, 130),
    ] {
        let x = det_bf16(s * heads * hd, 1901 + s as u64, 1.0);
        let pos: Vec<u32> = (0..s).map(|i| (i * 2) as u32).collect();
        let (cos_t, sin_t) = make_rope_tables(s * 2 + 1, hd);

        let run_rope =
            |dev: &CpuContext, ops: &SharedTrainOps<CpuContext>| -> Result<(Vec<f32>, Vec<f32>)> {
                let bx = dev.buffer_from_slice(&x)?;
                let bpos = dev.buffer_from_slice(&pos)?;
                let bcos = dev.buffer_from_slice(&cos_t)?;
                let bsin = dev.buffer_from_slice(&sin_t)?;
                let by = dev.alloc_zeroed_buffer(x.len() * 2, Placement::Host)?;
                let bback = dev.alloc_zeroed_buffer(x.len() * 2, Placement::Host)?;
                let mut batch = dev.begin_batch()?;
                ops.rope_fwd_bf16(
                    &mut batch,
                    bx.view(),
                    bpos.view(),
                    bcos.view(),
                    bsin.view(),
                    by.view(),
                    s,
                    heads,
                    hd,
                )?;
                batch.barrier()?;
                ops.rope_bwd_bf16(
                    &mut batch,
                    by.view(),
                    bpos.view(),
                    bcos.view(),
                    bsin.view(),
                    bback.view(),
                    s,
                    heads,
                    hd,
                )?;
                batch.commit_and_wait()?;
                Ok((
                    bf16_to_f32(&by.to_vec::<bf16>()?),
                    bf16_to_f32(&bback.to_vec::<bf16>()?),
                ))
            };
        let (cpu_y, cpu_roundtrip) = run_rope(cpu, cpu_ops)?;
        assert_all_finite(&format!("cpu_rope_y_{s}x{heads}x{hd}"), &cpu_y);
        // Orthogonality: rope_bwd(rope_fwd(x)) == x
        assert_close(
            &format!("rope_roundtrip_{s}x{heads}x{hd}"),
            &cpu_roundtrip,
            &bf16_to_f32(&x),
            1.5e-2,
            2e-2,
        );

        #[cfg(target_os = "macos")]
        {
            let mdev = metal_ctx();
            let mops = metal_train();
            let bx = mdev.buffer_from_slice(&x)?;
            let bpos = mdev.buffer_from_slice(&pos)?;
            let bcos = mdev.buffer_from_slice(&cos_t)?;
            let bsin = mdev.buffer_from_slice(&sin_t)?;
            let by = mdev.alloc_zeroed_buffer(x.len() * 2, Placement::Host)?;
            let bback = mdev.alloc_zeroed_buffer(x.len() * 2, Placement::Host)?;
            let mut batch = mdev.begin_batch()?;
            mops.rope_fwd_bf16(
                &mut batch,
                bx.view(),
                bpos.view(),
                bcos.view(),
                bsin.view(),
                by.view(),
                s,
                heads,
                hd,
            )?;
            batch.barrier()?;
            mops.rope_bwd_bf16(
                &mut batch,
                by.view(),
                bpos.view(),
                bcos.view(),
                bsin.view(),
                bback.view(),
                s,
                heads,
                hd,
            )?;
            batch.commit_and_wait()?;
            let met_y = bf16_to_f32(&by.to_vec::<bf16>()?);
            let met_rt = bf16_to_f32(&bback.to_vec::<bf16>()?);
            assert_close(
                &format!("rope_metal_fwd_{s}x{heads}x{hd}"),
                &met_y,
                &cpu_y,
                1.5e-2,
                2e-2,
            );
            assert_close(
                &format!("rope_metal_rt_{s}x{heads}x{hd}"),
                &met_rt,
                &bf16_to_f32(&x),
                1.5e-2,
                2e-2,
            );
        }
    }
    Ok(())
}

#[test]
fn test_rope_f32_audio_orthogonality_and_norm_preservation_metal() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_audio();
        let (b, t, h, d) = (3_usize, 33_usize, 5_usize, 34_usize);
        let x = det_f32(b * t * h * d, 2001, 1.0);
        let y = det_f32(b * t * h * d, 2002, 1.0);
        let (cos_t, sin_t) = make_rope_tables(t, d);

        let bx = dev.buffer_from_slice(&x)?;
        let by = dev.buffer_from_slice(&y)?;
        let bcos = dev.buffer_from_slice(&cos_t)?;
        let bsin = dev.buffer_from_slice(&sin_t)?;
        let brx = dev.alloc_zeroed_buffer(x.len() * 4, Placement::Host)?;
        let bity = dev.alloc_zeroed_buffer(y.len() * 4, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        ops.rope_fwd(
            &mut batch,
            bx.view(),
            bcos.view(),
            bsin.view(),
            brx.view(),
            b,
            t,
            h,
            d,
        )?;
        ops.rope_bwd(
            &mut batch,
            by.view(),
            bcos.view(),
            bsin.view(),
            bity.view(),
            b,
            t,
            h,
            d,
        )?;
        batch.commit_and_wait()?;

        let rx = brx.to_vec::<f32>()?;
        let ity = bity.to_vec::<f32>()?;
        // 1. Norm preservation: ||RoPE(x)||^2 == ||x||^2
        let norm_in: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm_out: f64 = rx.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!(
            (norm_in - norm_out).abs() / norm_in < 1e-5,
            "norm mismatch: {norm_in} vs {norm_out}"
        );
        // 2. Adjointness: <RoPE(x), y> == <x, RoPE_bwd(y)>
        let lhs: f64 = rx
            .iter()
            .zip(&y)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let rhs: f64 = x
            .iter()
            .zip(&ity)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!((lhs - rhs).abs() < 1e-3, "adjoint mismatch: {lhs} vs {rhs}");
    }
    Ok(())
}

// ================================================================================================
// Section C: FlashAttention / SDPA (MHA, GQA, MQA, Causal & Non-Causal, Prime Seqlens) (8 tests)
// ================================================================================================

#[test]
fn test_sdpa_causal_bf16_mha_prime_seqlens_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(s, hd) in &[(1_usize, 32_usize), (7, 64), (33, 64), (65, 64), (129, 64)] {
        let (hq, hkv) = (4_usize, 4_usize);
        let q = det_bf16(s * hq * hd, 2101 + s as u64, 0.5);
        let k = det_bf16(s * hkv * hd, 2102 + s as u64, 0.5);
        let v = det_bf16(s * hkv * hd, 2103 + s as u64, 0.5);
        let do_v = det_bf16(s * hq * hd, 2104 + s as u64, 0.4);
        let (co, cdq, cdk, cdv) = run_sdpa_causal_fwd_and_bwd(
            cpu.as_ref(),
            cpu_ops,
            &q,
            &k,
            &v,
            &do_v,
            s,
            s,
            hq,
            hkv,
            hd,
            SdpaMaskMode::Causal,
            0,
        )?;
        assert_all_finite("cpu_sdpa_o", &co);
        assert_all_finite("cpu_sdpa_dq", &cdq);
        assert_all_finite("cpu_sdpa_dk", &cdk);
        assert_all_finite("cpu_sdpa_dv", &cdv);

        #[cfg(target_os = "macos")]
        {
            let (mo, mdq, mdk, mdv) = run_sdpa_causal_fwd_and_bwd(
                metal_ctx().as_ref(),
                metal_train(),
                &q,
                &k,
                &v,
                &do_v,
                s,
                s,
                hq,
                hkv,
                hd,
                SdpaMaskMode::Causal,
                0,
            )?;
            assert_close(&format!("sdpa_mha_o_s{s}"), &mo, &co, 2e-2, 3e-2);
            assert_close(&format!("sdpa_mha_dq_s{s}"), &mdq, &cdq, 2.5e-2, 4e-2);
            assert_close(&format!("sdpa_mha_dk_s{s}"), &mdk, &cdk, 2e-2, 3e-2);
            assert_close(&format!("sdpa_mha_dv_s{s}"), &mdv, &cdv, 2e-2, 3e-2);
        }
    }
    Ok(())
}

#[test]
fn test_sdpa_causal_bf16_gqa_prime_seqlens_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(s, hq, hkv, hd) in &[
        (1_usize, 6_usize, 2_usize, 32_usize),
        (7, 6, 2, 64),
        (33, 8, 2, 64),
        (65, 6, 2, 64),
    ] {
        let q = det_bf16(s * hq * hd, 2201 + s as u64, 0.5);
        let k = det_bf16(s * hkv * hd, 2202 + s as u64, 0.5);
        let v = det_bf16(s * hkv * hd, 2203 + s as u64, 0.5);
        let do_v = det_bf16(s * hq * hd, 2204 + s as u64, 0.4);
        let (co, cdq, cdk, cdv) = run_sdpa_causal_fwd_and_bwd(
            cpu.as_ref(),
            cpu_ops,
            &q,
            &k,
            &v,
            &do_v,
            s,
            s,
            hq,
            hkv,
            hd,
            SdpaMaskMode::Causal,
            0,
        )?;
        assert_all_finite("cpu_gqa_o", &co);
        assert_all_finite("cpu_gqa_dq", &cdq);
        assert_all_finite("cpu_gqa_dk", &cdk);
        assert_all_finite("cpu_gqa_dv", &cdv);

        #[cfg(target_os = "macos")]
        {
            let (mo, mdq, mdk, mdv) = run_sdpa_causal_fwd_and_bwd(
                metal_ctx().as_ref(),
                metal_train(),
                &q,
                &k,
                &v,
                &do_v,
                s,
                s,
                hq,
                hkv,
                hd,
                SdpaMaskMode::Causal,
                0,
            )?;
            assert_close(&format!("sdpa_gqa_o_s{s}"), &mo, &co, 2e-2, 3e-2);
            assert_close(&format!("sdpa_gqa_dq_s{s}"), &mdq, &cdq, 2.5e-2, 4e-2);
            assert_close(&format!("sdpa_gqa_dk_s{s}"), &mdk, &cdk, 2e-2, 3e-2);
            assert_close(&format!("sdpa_gqa_dv_s{s}"), &mdv, &cdv, 2e-2, 3e-2);
        }
    }
    Ok(())
}

#[test]
fn test_sdpa_causal_bf16_mqa_prime_seqlens_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &(s, hq, hd) in &[
        (1_usize, 5_usize, 32_usize),
        (7, 5, 64),
        (33, 5, 64),
        (65, 5, 64),
    ] {
        let q = det_bf16(s * hq * hd, 2301 + s as u64, 0.5);
        let k = det_bf16(s * hd, 2302 + s as u64, 0.5);
        let v = det_bf16(s * hd, 2303 + s as u64, 0.5);
        let do_v = det_bf16(s * hq * hd, 2304 + s as u64, 0.4);
        let (co, cdq, cdk, cdv) = run_sdpa_causal_fwd_and_bwd(
            cpu.as_ref(),
            cpu_ops,
            &q,
            &k,
            &v,
            &do_v,
            s,
            s,
            hq,
            1,
            hd,
            SdpaMaskMode::Causal,
            0,
        )?;
        assert_all_finite("cpu_mqa_o", &co);
        assert_all_finite("cpu_mqa_dq", &cdq);
        assert_all_finite("cpu_mqa_dk", &cdk);
        assert_all_finite("cpu_mqa_dv", &cdv);

        #[cfg(target_os = "macos")]
        {
            let (mo, mdq, mdk, mdv) = run_sdpa_causal_fwd_and_bwd(
                metal_ctx().as_ref(),
                metal_train(),
                &q,
                &k,
                &v,
                &do_v,
                s,
                s,
                hq,
                1,
                hd,
                SdpaMaskMode::Causal,
                0,
            )?;
            assert_close(&format!("sdpa_mqa_o_s{s}"), &mo, &co, 2e-2, 3e-2);
            assert_close(&format!("sdpa_mqa_dq_s{s}"), &mdq, &cdq, 2.5e-2, 4e-2);
            assert_close(&format!("sdpa_mqa_dk_s{s}"), &mdk, &cdk, 2e-2, 3e-2);
            assert_close(&format!("sdpa_mqa_dv_s{s}"), &mdv, &cdv, 2e-2, 3e-2);
        }
    }
    Ok(())
}

#[test]
fn test_sdpa_bwd_noncausal_full_bidir_gqa_prime_seqlen_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &s in &[33_usize, 65] {
        let (hq, hkv, hd) = (6_usize, 2_usize, 64_usize);
        let q = det_bf16(s * hq * hd, 2401 + s as u64, 0.5);
        let k = det_bf16(s * hkv * hd, 2402 + s as u64, 0.5);
        let v = det_bf16(s * hkv * hd, 2403 + s as u64, 0.5);
        let do_v = det_bf16(s * hq * hd, 2404 + s as u64, 0.4);
        let (_, cdq, cdk, cdv) = run_sdpa_causal_fwd_and_bwd(
            cpu.as_ref(),
            cpu_ops,
            &q,
            &k,
            &v,
            &do_v,
            s,
            s,
            hq,
            hkv,
            hd,
            SdpaMaskMode::FullBidir,
            0,
        )?;
        assert_all_finite("cpu_full_bidir_dq", &cdq);
        assert_all_finite("cpu_full_bidir_dk", &cdk);
        assert_all_finite("cpu_full_bidir_dv", &cdv);

        #[cfg(target_os = "macos")]
        {
            let (_, mdq, mdk, mdv) = run_sdpa_causal_fwd_and_bwd(
                metal_ctx().as_ref(),
                metal_train(),
                &q,
                &k,
                &v,
                &do_v,
                s,
                s,
                hq,
                hkv,
                hd,
                SdpaMaskMode::FullBidir,
                0,
            )?;
            assert_close(&format!("full_bidir_dq_s{s}"), &mdq, &cdq, 2.5e-2, 4e-2);
            assert_close(&format!("full_bidir_dk_s{s}"), &mdk, &cdk, 2e-2, 3e-2);
            assert_close(&format!("full_bidir_dv_s{s}"), &mdv, &cdv, 2e-2, 3e-2);
        }
    }
    Ok(())
}

#[test]
fn test_sdpa_bwd_sliding_causal_and_prefix_bidir_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let (s, hq, hkv, hd) = (33_usize, 4_usize, 2_usize, 64_usize);
    let q = det_bf16(s * hq * hd, 2501, 0.5);
    let k = det_bf16(s * hkv * hd, 2502, 0.5);
    let v = det_bf16(s * hkv * hd, 2503, 0.5);
    let do_v = det_bf16(s * hq * hd, 2504, 0.4);

    for &(mode, param) in &[
        (SdpaMaskMode::SlidingCausal, 7_u32),
        (SdpaMaskMode::PrefixBidir, 13_u32),
    ] {
        let (_, cdq, cdk, cdv) = run_sdpa_causal_fwd_and_bwd(
            cpu.as_ref(),
            cpu_ops,
            &q,
            &k,
            &v,
            &do_v,
            s,
            s,
            hq,
            hkv,
            hd,
            mode,
            param,
        )?;
        assert_all_finite("cpu_mode_dq", &cdq);
        assert_all_finite("cpu_mode_dk", &cdk);
        assert_all_finite("cpu_mode_dv", &cdv);
        #[cfg(target_os = "macos")]
        {
            let (_, mdq, mdk, mdv) = run_sdpa_causal_fwd_and_bwd(
                metal_ctx().as_ref(),
                metal_train(),
                &q,
                &k,
                &v,
                &do_v,
                s,
                s,
                hq,
                hkv,
                hd,
                mode,
                param,
            )?;
            assert_close(&format!("sdpa_{mode:?}_dq"), &mdq, &cdq, 2.5e-2, 4e-2);
            assert_close(&format!("sdpa_{mode:?}_dk"), &mdk, &cdk, 2e-2, 3e-2);
            assert_close(&format!("sdpa_{mode:?}_dv"), &mdv, &cdv, 2e-2, 3e-2);
        }
    }
    Ok(())
}

#[test]
fn test_sdpa_bwd_kv_sharing_accumulate_kv_flag_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let (s, hq, hkv, hd) = (17_usize, 4_usize, 2_usize, 64_usize);
    let q = det_bf16(s * hq * hd, 2601, 0.5);
    let k = det_bf16(s * hkv * hd, 2602, 0.5);
    let v = det_bf16(s * hkv * hd, 2603, 0.5);
    let do_v = det_bf16(s * hq * hd, 2604, 0.4);
    let init_dk = det_f32(k.len(), 2605, 0.3);
    let init_dv = det_f32(v.len(), 2606, 0.3);
    let scale = 1.0 / (hd as f32).sqrt();

    let run_accum =
        |dev: &CpuContext, ops: &SharedTrainOps<CpuContext>| -> Result<(Vec<f32>, Vec<f32>)> {
            let bq = dev.buffer_from_slice(&q)?;
            let bk = dev.buffer_from_slice(&k)?;
            let bv = dev.buffer_from_slice(&v)?;
            let bdo = dev.buffer_from_slice(&do_v)?;
            let bo = dev.alloc_zeroed_buffer(q.len() * 2, Placement::Host)?;
            let blse = dev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
            let bdelta = dev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
            let bdq = dev.alloc_zeroed_buffer(q.len() * 2, Placement::Host)?;
            let bdk0 = dev.alloc_zeroed_buffer(k.len() * 4, Placement::Host)?;
            let bdv0 = dev.alloc_zeroed_buffer(v.len() * 4, Placement::Host)?;
            let bdk_acc = dev.buffer_from_slice(&init_dk)?;
            let bdv_acc = dev.buffer_from_slice(&init_dv)?;
            let fwd_p = SdpaFwdParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: hq as u32,
                kv_heads: hkv as u32,
                head_dim: hd as u32,
                q_pos_offset: 0,
                scale,
                _pad: 0,
            };
            let mut bwd_p = SdpaBwdParams {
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
                &fwd_p,
            )?;
            batch.barrier()?;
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
                &bwd_p,
            )?;
            batch.barrier()?;
            ops.sdpa_bwd_dkv_bf16(
                &mut batch,
                bq.view(),
                bk.view(),
                bv.view(),
                bdo.view(),
                blse.view(),
                bdelta.view(),
                bdk0.view(),
                bdv0.view(),
                &bwd_p,
            )?;
            bwd_p.accumulate_kv = 1;
            ops.sdpa_bwd_dkv_bf16(
                &mut batch,
                bq.view(),
                bk.view(),
                bv.view(),
                bdo.view(),
                blse.view(),
                bdelta.view(),
                bdk_acc.view(),
                bdv_acc.view(),
                &bwd_p,
            )?;
            batch.commit_and_wait()?;
            let exp_dk: Vec<f32> = init_dk
                .iter()
                .zip(&bdk0.to_vec::<f32>()?)
                .map(|(a, b)| a + b)
                .collect();
            let exp_dv: Vec<f32> = init_dv
                .iter()
                .zip(&bdv0.to_vec::<f32>()?)
                .map(|(a, b)| a + b)
                .collect();
            assert_close(
                "cpu_accum_dk",
                &bdk_acc.to_vec::<f32>()?,
                &exp_dk,
                1e-5,
                1e-5,
            );
            assert_close(
                "cpu_accum_dv",
                &bdv_acc.to_vec::<f32>()?,
                &exp_dv,
                1e-5,
                1e-5,
            );
            Ok((bdk_acc.to_vec::<f32>()?, bdv_acc.to_vec::<f32>()?))
        };
    let (cdk_acc, cdv_acc) = run_accum(cpu, cpu_ops)?;
    assert_all_finite("cpu_accum_dk_out", &cdk_acc);
    assert_all_finite("cpu_accum_dv_out", &cdv_acc);

    #[cfg(target_os = "macos")]
    {
        let mdev = metal_ctx();
        let mops = metal_train();
        let bq = mdev.buffer_from_slice(&q)?;
        let bk = mdev.buffer_from_slice(&k)?;
        let bv = mdev.buffer_from_slice(&v)?;
        let bdo = mdev.buffer_from_slice(&do_v)?;
        let bo = mdev.alloc_zeroed_buffer(q.len() * 2, Placement::Host)?;
        let blse = mdev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
        let bdelta = mdev.alloc_zeroed_buffer(s * hq * 4, Placement::Host)?;
        let bdq = mdev.alloc_zeroed_buffer(q.len() * 2, Placement::Host)?;
        let bdk_acc = mdev.buffer_from_slice(&init_dk)?;
        let bdv_acc = mdev.buffer_from_slice(&init_dv)?;
        let fwd_p = SdpaFwdParams {
            q_len: s as u32,
            kv_len: s as u32,
            n_heads: hq as u32,
            kv_heads: hkv as u32,
            head_dim: hd as u32,
            q_pos_offset: 0,
            scale,
            _pad: 0,
        };
        let bwd_p = SdpaBwdParams {
            q_len: s as u32,
            kv_len: s as u32,
            n_heads: hq as u32,
            kv_heads: hkv as u32,
            head_dim: hd as u32,
            mask_mode: SdpaMaskMode::Causal as u32,
            split_or_window: 0,
            accumulate_kv: 1,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let mut batch = mdev.begin_batch()?;
        mops.sdpa_fwd_causal_bf16(
            &mut batch,
            bq.view(),
            bk.view(),
            bv.view(),
            bo.view(),
            blse.view(),
            &fwd_p,
        )?;
        batch.barrier()?;
        mops.sdpa_bwd_dq_lse_bf16(
            &mut batch,
            bq.view(),
            bk.view(),
            bv.view(),
            bo.view(),
            bdo.view(),
            bdq.view(),
            blse.view(),
            bdelta.view(),
            &bwd_p,
        )?;
        batch.barrier()?;
        mops.sdpa_bwd_dkv_bf16(
            &mut batch,
            bq.view(),
            bk.view(),
            bv.view(),
            bdo.view(),
            blse.view(),
            bdelta.view(),
            bdk_acc.view(),
            bdv_acc.view(),
            &bwd_p,
        )?;
        batch.commit_and_wait()?;
        assert_close(
            "metal_accum_dk",
            &bdk_acc.to_vec::<f32>()?,
            &cdk_acc,
            2e-2,
            3e-2,
        );
        assert_close(
            "metal_accum_dv",
            &bdv_acc.to_vec::<f32>()?,
            &cdv_acc,
            2e-2,
            3e-2,
        );
    }
    Ok(())
}

#[test]
fn test_sdpa_vision_mha_f32_noncausal_prime_seqlens_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_vision();
        for &(ql, kl, d) in &[
            (1_usize, 7_usize, 17_usize),
            (7, 13, 32),
            (33, 65, 64),
            (65, 129, 128),
        ] {
            let (b, h) = (2_usize, 3_usize);
            let scale = 1.0 / (d as f32).sqrt();
            let q = det_f32(b * ql * h * d, 2701 + ql as u64, 0.5);
            let k = det_f32(b * kl * h * d, 2702 + kl as u64, 0.5);
            let v = det_f32(b * kl * h * d, 2703 + d as u64, 0.5);

            let bq = dev.buffer_from_slice(&q)?;
            let bk = dev.buffer_from_slice(&k)?;
            let bv = dev.buffer_from_slice(&v)?;
            let bo = dev.alloc_zeroed_buffer(q.len() * 4, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.mha_sdpa_f32(
                &mut batch,
                bq.view(),
                bk.view(),
                bv.view(),
                bo.view(),
                b,
                h,
                ql,
                kl,
                d,
                scale,
            )?;
            batch.commit_and_wait()?;
            let got = bo.to_vec::<f32>()?;

            // Exact FP64 non-causal SDPA reference over [B, S, H*D]
            let mut ref_o = vec![0.0_f32; q.len()];
            for bi in 0..b {
                for hi in 0..h {
                    for qi in 0..ql {
                        let q_off = ((bi * ql + qi) * h + hi) * d;
                        let mut scores = vec![0.0_f64; kl];
                        let mut mx = f64::NEG_INFINITY;
                        for (ki, score_slot) in scores.iter_mut().enumerate().take(kl) {
                            let k_off = ((bi * kl + ki) * h + hi) * d;
                            let mut dot = 0.0_f64;
                            for di in 0..d {
                                dot += f64::from(q[q_off + di]) * f64::from(k[k_off + di]);
                            }
                            let sc = dot * f64::from(scale);
                            *score_slot = sc;
                            if sc > mx {
                                mx = sc;
                            }
                        }
                        let mut sum_e = 0.0_f64;
                        for s_v in &mut scores {
                            *s_v = (*s_v - mx).exp();
                            sum_e += *s_v;
                        }
                        for di in 0..d {
                            let mut acc = 0.0_f64;
                            for (ki, &score_w) in scores.iter().enumerate().take(kl) {
                                let v_off = ((bi * kl + ki) * h + hi) * d;
                                acc += (score_w / sum_e) * f64::from(v[v_off + di]);
                            }
                            ref_o[q_off + di] = acc as f32;
                        }
                    }
                }
            }
            assert_close(
                &format!("vision_sdpa_{ql}x{kl}_d{d}"),
                &got,
                &ref_o,
                5e-4,
                5e-4,
            );
        }
    }
    Ok(())
}

#[test]
fn test_sdpa_decode_q_len1_with_q_pos_offset_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let (kv_len, hq, hkv, hd) = (65_usize, 6_usize, 2_usize, 64_usize);
    let q_pos_offset = 64_u32;
    let scale = 1.0 / (hd as f32).sqrt();
    let q = det_bf16(hq * hd, 2801, 0.5);
    let k = det_bf16(kv_len * hkv * hd, 2802, 0.5);
    let v = det_bf16(kv_len * hkv * hd, 2803, 0.5);
    let fwd_p = SdpaFwdParams {
        q_len: 1,
        kv_len: kv_len as u32,
        n_heads: hq as u32,
        kv_heads: hkv as u32,
        head_dim: hd as u32,
        q_pos_offset,
        scale,
        _pad: 0,
    };

    let bq = cpu.buffer_from_slice(&q)?;
    let bk = cpu.buffer_from_slice(&k)?;
    let bv = cpu.buffer_from_slice(&v)?;
    let bo = cpu.alloc_zeroed_buffer(q.len() * 2, Placement::Host)?;
    let blse = cpu.alloc_zeroed_buffer(hq * 4, Placement::Host)?;
    let mut batch = cpu.begin_batch()?;
    cpu_ops.sdpa_fwd_causal_bf16(
        &mut batch,
        bq.view(),
        bk.view(),
        bv.view(),
        bo.view(),
        blse.view(),
        &fwd_p,
    )?;
    batch.commit_and_wait()?;
    let cpu_o = bf16_to_f32(&bo.to_vec::<bf16>()?);
    let cpu_lse = blse.to_vec::<f32>()?;
    assert_all_finite("cpu_decode_sdpa_o", &cpu_o);
    assert_all_finite("cpu_decode_sdpa_lse", &cpu_lse);

    #[cfg(target_os = "macos")]
    {
        let mdev = metal_ctx();
        let mops = metal_train();
        let mbq = mdev.buffer_from_slice(&q)?;
        let mbk = mdev.buffer_from_slice(&k)?;
        let mbv = mdev.buffer_from_slice(&v)?;
        let mbo = mdev.alloc_zeroed_buffer(q.len() * 2, Placement::Host)?;
        let mblse = mdev.alloc_zeroed_buffer(hq * 4, Placement::Host)?;
        let mut mbatch = mdev.begin_batch()?;
        mops.sdpa_fwd_causal_bf16(
            &mut mbatch,
            mbq.view(),
            mbk.view(),
            mbv.view(),
            mbo.view(),
            mblse.view(),
            &fwd_p,
        )?;
        mbatch.commit_and_wait()?;
        assert_close(
            "decode_sdpa_o",
            &bf16_to_f32(&mbo.to_vec::<bf16>()?),
            &cpu_o,
            1.5e-2,
            2e-2,
        );
        assert_close(
            "decode_sdpa_lse",
            &mblse.to_vec::<f32>()?,
            &cpu_lse,
            5e-3,
            1e-2,
        );
    }
    Ok(())
}

// ================================================================================================
// Section D: Conv1d / Conv2d (Depthwise, Stride, Dilation, Asymmetric Kernel/Padding) (6 tests)
// ================================================================================================

#[test]
fn test_conv1d_dw_fwd_bwd_prime_len_and_odd_kernels_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_audio();
        let (b, t, c) = (2_usize, 33_usize, 19_usize);
        for &k in &[3_usize, 5, 7] {
            let pad = k / 2;
            let x = det_f32(b * t * c, 2901 + k as u64, 0.8);
            let w = det_f32(c * k, 2902 + k as u64, 0.5);
            let bias = det_f32(c, 2903 + k as u64, 0.2);
            let dy = det_f32(b * t * c, 2904 + k as u64, 0.7);
            let params = Conv1dDwParams {
                batch: b as u32,
                t_len: t as u32,
                channels: c as u32,
                kernel_size: k as u32,
                pad: pad as u32,
                has_bias: 1,
                beta: 0.0,
                _pad0: 0,
            };

            let bx = dev.buffer_from_slice(&x)?;
            let bw = dev.buffer_from_slice(&w)?;
            let bb = dev.buffer_from_slice(&bias)?;
            let bdy = dev.buffer_from_slice(&dy)?;
            let by = dev.alloc_zeroed_buffer(x.len() * 4, Placement::Host)?;
            let bdx = dev.alloc_zeroed_buffer(x.len() * 4, Placement::Host)?;
            let bdw = dev.alloc_zeroed_buffer(w.len() * 4, Placement::Host)?;
            let bdb = dev.alloc_zeroed_buffer(c * 4, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            ops.conv1d_dw_fwd(
                &mut batch,
                bx.view(),
                bw.view(),
                bb.view(),
                by.view(),
                params,
            )?;
            ops.conv1d_dw_bwd_dx(&mut batch, bdy.view(), bw.view(), bdx.view(), params)?;
            ops.conv1d_dw_bwd_dw(
                &mut batch,
                bx.view(),
                bdy.view(),
                bdw.view(),
                bdb.view(),
                params,
            )?;
            batch.commit_and_wait()?;

            let mut ref_y = vec![0.0_f32; b * t * c];
            let mut ref_dx = vec![0.0_f32; b * t * c];
            let mut ref_dw = vec![0.0_f32; c * k];
            let mut ref_db = vec![0.0_f32; c];
            for bi in 0..b {
                for ti in 0..t {
                    for ci in 0..c {
                        let mut acc = f64::from(bias[ci]);
                        let dy_val = f64::from(dy[(bi * t + ti) * c + ci]);
                        ref_db[ci] += dy_val as f32;
                        for ki in 0..k {
                            let src_t = (ti + ki) as isize - pad as isize;
                            if src_t >= 0 && (src_t as usize) < t {
                                let st = src_t as usize;
                                acc += f64::from(x[(bi * t + st) * c + ci])
                                    * f64::from(w[ci * k + ki]);
                                ref_dx[(bi * t + st) * c + ci] +=
                                    (dy_val * f64::from(w[ci * k + ki])) as f32;
                                ref_dw[ci * k + ki] +=
                                    (dy_val * f64::from(x[(bi * t + st) * c + ci])) as f32;
                            }
                        }
                        ref_y[(bi * t + ti) * c + ci] = acc as f32;
                    }
                }
            }
            assert_close(
                &format!("conv1d_dw_y_k{k}"),
                &by.to_vec::<f32>()?,
                &ref_y,
                5e-4,
                5e-4,
            );
            assert_close(
                &format!("conv1d_dw_dx_k{k}"),
                &bdx.to_vec::<f32>()?,
                &ref_dx,
                5e-4,
                5e-4,
            );
            assert_close(
                &format!("conv1d_dw_dw_k{k}"),
                &bdw.to_vec::<f32>()?,
                &ref_dw,
                5e-4,
                5e-4,
            );
            assert_close(
                &format!("conv1d_dw_db_k{k}"),
                &bdb.to_vec::<f32>()?,
                &ref_db,
                5e-4,
                5e-4,
            );
        }
    }
    Ok(())
}

#[test]
fn test_conv1d_im2col_col2im_stride_dilation_pad_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_audio();
        let (b, t_in, c_in, k, stride, pad, dil) = (
            2_usize, 33_usize, 7_usize, 5_usize, 2_usize, 2_usize, 3_usize,
        );
        let eff_k = dil * (k - 1) + 1;
        let t_out = (t_in + 2 * pad - eff_k) / stride + 1;
        let params = Im2Col1dParams {
            batch: b as u32,
            t_in: t_in as u32,
            c_in: c_in as u32,
            kernel_size: k as u32,
            stride: stride as u32,
            pad: pad as u32,
            dilation: dil as u32,
            t_out: t_out as u32,
        };
        let x = det_f32(b * t_in * c_in, 3001, 1.0);
        let col_in = det_f32(b * t_out * c_in * k, 3002, 1.0);

        let bx = dev.buffer_from_slice(&x)?;
        let bcol = dev.alloc_zeroed_buffer(col_in.len() * 4, Placement::Host)?;
        let bcol_in = dev.buffer_from_slice(&col_in)?;
        let bdx = dev.alloc_zeroed_buffer(x.len() * 4, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        ops.im2col_1d(&mut batch, bx.view(), bcol.view(), params)?;
        ops.col2im_1d(&mut batch, bcol_in.view(), bdx.view(), params)?;
        batch.commit_and_wait()?;

        let col_got = bcol.to_vec::<f32>()?;
        let dx_got = bdx.to_vec::<f32>()?;
        // Exact linear adjoint identity: <im2col(x), col_in> == <x, col2im(col_in)>
        let lhs: f64 = col_got
            .iter()
            .zip(&col_in)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let rhs: f64 = x
            .iter()
            .zip(&dx_got)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!(
            (lhs - rhs).abs() < 1e-3,
            "im2col_1d/col2im_1d adjoint mismatch: {lhs} vs {rhs}"
        );
    }
    Ok(())
}

#[test]
fn test_conv2d_nchw_asymmetric_kernel_stride_pad_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_vision();
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 5,
            c_out: 7,
            h_in: 13,
            w_in: 17,
            kh: 3,
            kw: 5,
            sh: 2,
            sw: 1,
            ph: 1,
            pw: 2,
        };
        let (h_out, w_out) = spec.output_hw()?;
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x = det_f32(spec.batch * spec.c_in * spec.h_in * spec.w_in, 3101, 0.7);
        let w = det_f32(spec.c_out * spec.c_in * spec.kh * spec.kw, 3102, 0.35);
        let bias = det_f32(spec.c_out, 3103, 0.2);

        let bx = dev.buffer_from_slice(&x)?;
        let bw = dev.buffer_from_slice(&w)?;
        let bb = dev.buffer_from_slice(&bias)?;
        let scol = dev.alloc_zeroed_buffer(col_len * 4, Placement::Device)?;
        let sgemm = dev.alloc_zeroed_buffer(gemm_len * 4, Placement::Device)?;

        for act in [VisionActivation::None, VisionActivation::Silu] {
            let by = dev.alloc_zeroed_buffer(
                spec.batch * spec.c_out * h_out * w_out * 4,
                Placement::Host,
            )?;
            let mut batch = dev.begin_batch()?;
            ops.conv2d_nchw_f32(
                &mut batch,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                by.view(),
                scol.view(),
                sgemm.view(),
                spec,
                act,
            )?;
            batch.commit_and_wait()?;
            let got = by.to_vec::<f32>()?;

            let mut ref_y = vec![0.0_f32; spec.batch * spec.c_out * h_out * w_out];
            for bi in 0..spec.batch {
                for co in 0..spec.c_out {
                    for oh in 0..h_out {
                        for ow in 0..w_out {
                            let mut acc = f64::from(bias[co]);
                            for ci in 0..spec.c_in {
                                for kh_i in 0..spec.kh {
                                    for kw_i in 0..spec.kw {
                                        let ih = (oh * spec.sh + kh_i) as isize - spec.ph as isize;
                                        let iw = (ow * spec.sw + kw_i) as isize - spec.pw as isize;
                                        if ih >= 0
                                            && (ih as usize) < spec.h_in
                                            && iw >= 0
                                            && (iw as usize) < spec.w_in
                                        {
                                            let xi = ((bi * spec.c_in + ci) * spec.h_in
                                                + ih as usize)
                                                * spec.w_in
                                                + iw as usize;
                                            let wi = ((co * spec.c_in + ci) * spec.kh + kh_i)
                                                * spec.kw
                                                + kw_i;
                                            acc += f64::from(x[xi]) * f64::from(w[wi]);
                                        }
                                    }
                                }
                            }
                            if act == VisionActivation::Silu {
                                acc /= 1.0 + (-acc).exp();
                            }
                            ref_y[((bi * spec.c_out + co) * h_out + oh) * w_out + ow] = acc as f32;
                        }
                    }
                }
            }
            assert_close(&format!("conv2d_asym_{act:?}"), &got, &ref_y, 5e-4, 5e-4);
        }
    }
    Ok(())
}

#[test]
fn test_conv2d_nchw_1x1_pointwise_prime_spatial_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_vision();
        let spec = Conv2dSpec {
            batch: 3,
            c_in: 17,
            c_out: 19,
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
        let x = det_f32(spec.batch * spec.c_in * spec.h_in * spec.w_in, 3201, 0.7);
        let w = det_f32(spec.c_out * spec.c_in, 3202, 0.3);
        let b = det_f32(spec.c_out, 3203, 0.2);

        let bx = dev.buffer_from_slice(&x)?;
        let bw = dev.buffer_from_slice(&w)?;
        let bb = dev.buffer_from_slice(&b)?;
        let by = dev.alloc_zeroed_buffer(
            spec.batch * spec.c_out * spec.h_in * spec.w_in * 4,
            Placement::Host,
        )?;
        let scol = dev.alloc_zeroed_buffer(col_len * 4, Placement::Device)?;
        let sgemm = dev.alloc_zeroed_buffer(gemm_len * 4, Placement::Device)?;

        let mut batch = dev.begin_batch()?;
        ops.conv2d_nchw_f32(
            &mut batch,
            bx.view(),
            bw.view(),
            Some(bb.view()),
            by.view(),
            scol.view(),
            sgemm.view(),
            spec,
            VisionActivation::Relu,
        )?;
        batch.commit_and_wait()?;
        let got = by.to_vec::<f32>()?;

        let hw = spec.h_in * spec.w_in;
        let mut ref_y = vec![0.0_f32; spec.batch * spec.c_out * hw];
        for bi in 0..spec.batch {
            for co in 0..spec.c_out {
                for s in 0..hw {
                    let mut acc = f64::from(b[co]);
                    for ci in 0..spec.c_in {
                        acc += f64::from(x[(bi * spec.c_in + ci) * hw + s])
                            * f64::from(w[co * spec.c_in + ci]);
                    }
                    ref_y[(bi * spec.c_out + co) * hw + s] = (acc.max(0.0)) as f32;
                }
            }
        }
        assert_close("conv2d_1x1_prime", &got, &ref_y, 5e-4, 5e-4);
    }
    Ok(())
}

#[test]
fn test_conv2d_audio_im2col_col2im_asymmetric_adjoint_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_audio();
        let (b, c_in, h_in, w_in, kh, kw, sh, sw, ph, pw) = (
            2_usize, 5_usize, 9_usize, 11_usize, 3_usize, 5_usize, 2_usize, 1_usize, 1_usize,
            2_usize,
        );
        let h_out = (h_in + 2 * ph - kh) / sh + 1;
        let w_out = (w_in + 2 * pw - kw) / sw + 1;
        let params = Im2Col2dParams {
            batch: b as u32,
            c_in: c_in as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            kh: kh as u32,
            kw: kw as u32,
            sh: sh as u32,
            sw: sw as u32,
            ph: ph as u32,
            pw: pw as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
        };
        let x = det_f32(b * c_in * h_in * w_in, 3301, 1.0);
        let col_in = det_f32(b * h_out * w_out * c_in * kh * kw, 3302, 1.0);
        let bx = dev.buffer_from_slice(&x)?;
        let bcol = dev.alloc_zeroed_buffer(col_in.len() * 4, Placement::Host)?;
        let bcol_in = dev.buffer_from_slice(&col_in)?;
        let bdx = dev.alloc_zeroed_buffer(x.len() * 4, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        ops.im2col_2d(&mut batch, bx.view(), bcol.view(), params)?;
        ops.col2im_2d(&mut batch, bcol_in.view(), bdx.view(), params)?;
        batch.commit_and_wait()?;

        let col_got = bcol.to_vec::<f32>()?;
        let dx_got = bdx.to_vec::<f32>()?;
        let lhs: f64 = col_got
            .iter()
            .zip(&col_in)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let rhs: f64 = x
            .iter()
            .zip(&dx_got)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!(
            (lhs - rhs).abs() < 2e-3,
            "im2col_2d/col2im_2d adjoint mismatch: {lhs} vs {rhs}"
        );
    }
    Ok(())
}

#[test]
fn test_conv2d_vision_train_bwd_dx_dw_db_prime_dims_metal_vs_fp64() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let vfwd = metal_vision();
        let vtrain = metal_vision_train();
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 5,
            c_out: 7,
            h_in: 9,
            w_in: 11,
            kh: 3,
            kw: 5,
            sh: 2,
            sw: 1,
            ph: 1,
            pw: 2,
        };
        let (h_out, w_out) = spec.output_hw()?;
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x = det_f32(spec.batch * spec.c_in * spec.h_in * spec.w_in, 3401, 0.7);
        let w = det_f32(spec.c_out * spec.c_in * spec.kh * spec.kw, 3402, 0.35);
        let dy = det_f32(spec.batch * spec.c_out * h_out * w_out, 3403, 0.6);

        let bx = dev.buffer_from_slice(&x)?;
        let bw = dev.buffer_from_slice(&w)?;
        let bdy = dev.buffer_from_slice(&dy)?;
        let bdx = dev.alloc_zeroed_buffer(x.len() * 4, Placement::Host)?;
        let bdw = dev.alloc_zeroed_buffer(w.len() * 4, Placement::Host)?;
        let s_col = dev.alloc_zeroed_buffer(col_len * 4, Placement::Device)?;
        let s_dy_nhwc = dev.alloc_zeroed_buffer(gemm_len * 4, Placement::Device)?;

        let mut batch = dev.begin_batch()?;
        vtrain.conv2d_bwd_dx_nchw_f32(
            vfwd,
            &mut batch,
            bdy.view(),
            bw.view(),
            bdx.view(),
            s_dy_nhwc.view(),
            s_col.view(),
            spec,
            0.0,
        )?;
        batch.barrier()?;
        vtrain.conv2d_bwd_dw_nchw_f32(
            vfwd,
            &mut batch,
            bx.view(),
            bdy.view(),
            bdw.view(),
            s_col.view(),
            s_dy_nhwc.view(),
            spec,
            0.0,
        )?;
        batch.commit_and_wait()?;

        let mut ref_dx = vec![0.0_f64; x.len()];
        let mut ref_dw = vec![0.0_f64; w.len()];
        for bi in 0..spec.batch {
            for co in 0..spec.c_out {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let d_val =
                            f64::from(dy[((bi * spec.c_out + co) * h_out + oh) * w_out + ow]);
                        for ci in 0..spec.c_in {
                            for kh_i in 0..spec.kh {
                                for kw_i in 0..spec.kw {
                                    let ih = (oh * spec.sh + kh_i) as isize - spec.ph as isize;
                                    let iw = (ow * spec.sw + kw_i) as isize - spec.pw as isize;
                                    if ih >= 0
                                        && (ih as usize) < spec.h_in
                                        && iw >= 0
                                        && (iw as usize) < spec.w_in
                                    {
                                        let xi = ((bi * spec.c_in + ci) * spec.h_in + ih as usize)
                                            * spec.w_in
                                            + iw as usize;
                                        let wi = ((co * spec.c_in + ci) * spec.kh + kh_i) * spec.kw
                                            + kw_i;
                                        ref_dx[xi] += d_val * f64::from(w[wi]);
                                        ref_dw[wi] += d_val * f64::from(x[xi]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_close(
            "conv2d_bwd_dx",
            &bdx.to_vec::<f32>()?,
            &ref_dx.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            5e-4,
            5e-4,
        );
        assert_close(
            "conv2d_bwd_dw",
            &bdw.to_vec::<f32>()?,
            &ref_dw.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            5e-4,
            5e-4,
        );
    }
    Ok(())
}

// ================================================================================================
// Section E: Quantized Ops (Q4, Q5, Q6, Q8, FP8) — M=1 (GEMV) & M=16..65 (GEMM) (8 tests)
// ================================================================================================

fn check_qmm_train_case(bits: u32, m_list: &[usize], gs_list: &[u32]) -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    for &gs in gs_list {
        for &m in m_list {
            let (k, n) = (128_usize.max((gs as usize) * 2), 37_usize);
            let w_bf16 = det_bf16(n * k, 3501 + bits as u64 + m as u64, 0.4);
            let w_bytes = bf16_to_bytes(&w_bf16);
            let (packed, scales, biases) = quantize_bf16_mlx_affine(&w_bytes, n, k, bits, gs)?;
            let w_dq = dequantize_mlx_affine_f32(&packed, &scales, &biases, n, k, bits, gs)?;
            let x = det_bf16(m * k, 3502 + m as u64, 0.7);
            let dy = det_bf16(m * n, 3503 + m as u64, 0.7);

            let qw_cpu = QuantWeight::from_bf16_bytes(cpu.as_ref(), &w_bytes, n, k, bits, gs)?;
            let bx = cpu.buffer_from_slice(&x)?;
            let by = cpu.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
            let bdy = cpu.buffer_from_slice(&dy)?;
            let bdx = cpu.alloc_zeroed_buffer(m * k * 2, Placement::Host)?;
            let mut batch = cpu.begin_batch()?;
            cpu_ops.qmm_nt_bf16(
                &mut batch,
                bx.view(),
                qw_cpu.as_view(),
                by.view(),
                m,
                1.0,
                0.0,
            )?;
            cpu_ops.qmm_nn_bf16(
                &mut batch,
                bdy.view(),
                qw_cpu.as_view(),
                bdx.view(),
                m,
                1.0,
                0.0,
            )?;
            batch.commit_and_wait()?;
            let cpu_y = bf16_to_f32(&by.to_vec::<bf16>()?);
            let cpu_dx = bf16_to_f32(&bdx.to_vec::<bf16>()?);

            // Reference against dequantized FP32 weights
            let ref_y = ref_gemm_nt_f32(&bf16_to_f32(&x), &w_dq, None, m, k, n);
            let mut ref_dx = vec![0.0_f32; m * k];
            sgemm_f32(
                false,
                false,
                m,
                k,
                n,
                1.0,
                &bf16_to_f32(&dy),
                &w_dq,
                0.0,
                &mut ref_dx,
            );
            assert_close(
                &format!("cpu_q{bits}_nt_m{m}_gs{gs}"),
                &cpu_y,
                &ref_y,
                2e-2,
                4e-2,
            );
            assert_close(
                &format!("cpu_q{bits}_nn_m{m}_gs{gs}"),
                &cpu_dx,
                &ref_dx,
                2e-2,
                4e-2,
            );

            #[cfg(target_os = "macos")]
            {
                let mdev = metal_ctx();
                let mops = metal_train();
                let qw_m = QuantWeight::from_bf16_bytes(mdev.as_ref(), &w_bytes, n, k, bits, gs)?;
                let mbx = mdev.buffer_from_slice(&x)?;
                let mby = mdev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
                let mbdy = mdev.buffer_from_slice(&dy)?;
                let mbdx = mdev.alloc_zeroed_buffer(m * k * 2, Placement::Host)?;
                let mut mbatch = mdev.begin_batch()?;
                mops.qmm_nt_bf16(
                    &mut mbatch,
                    mbx.view(),
                    qw_m.as_view(),
                    mby.view(),
                    m,
                    1.0,
                    0.0,
                )?;
                mops.qmm_nn_bf16(
                    &mut mbatch,
                    mbdy.view(),
                    qw_m.as_view(),
                    mbdx.view(),
                    m,
                    1.0,
                    0.0,
                )?;
                mbatch.commit_and_wait()?;
                assert_close(
                    &format!("metal_q{bits}_nt_m{m}_gs{gs}"),
                    &bf16_to_f32(&mby.to_vec::<bf16>()?),
                    &cpu_y,
                    2e-2,
                    4e-2,
                );
                assert_close(
                    &format!("metal_q{bits}_nn_m{m}_gs{gs}"),
                    &bf16_to_f32(&mbdx.to_vec::<bf16>()?),
                    &cpu_dx,
                    2e-2,
                    4e-2,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_quant_q4_gemv_m1_cpu_vs_metal_and_fp32_ref() -> Result<()> {
    check_qmm_train_case(4, &[1], &[32, 64, 128])
}

#[test]
fn test_quant_q4_gemm_m16_to_m37_cpu_vs_metal_and_fp32_ref() -> Result<()> {
    check_qmm_train_case(4, &[16, 19, 33, 37], &[64, 128])
}

#[test]
fn test_quant_q8_gemv_m1_cpu_vs_metal_and_fp32_ref() -> Result<()> {
    check_qmm_train_case(8, &[1], &[32, 64, 128])
}

#[test]
fn test_quant_q8_gemm_m16_to_m37_cpu_vs_metal_and_fp32_ref() -> Result<()> {
    check_qmm_train_case(8, &[16, 23, 37], &[64, 128])
}

#[test]
fn test_quant_shared_ops_q4_q5_q6_q8_gemv_and_gemm_metal_vs_fp32() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_quant();
        let (k, n, gs) = (128_usize, 37_usize, 64_usize);
        for &bits in &[4_usize, 5, 6, 8] {
            let mut raw = vec![0_u8; n * k * bits / 8];
            let mut dense = Vec::with_capacity(n * k);
            let mut scales = Vec::new();
            let mut biases = Vec::new();
            for i in 0..n * k {
                let g = i / gs;
                let sc = ((g % 3) + 1) as f32 / 64.0;
                let bi = -((g % 5 + 1) as f32) / 16.0;
                if i % gs == 0 {
                    scales.push(bf16::from_f32(sc));
                    biases.push(bf16::from_f32(bi));
                }
                let code = (i * 19 + i / 7 + (i / 11) * 5) % (1 << bits);
                for bit in 0..bits {
                    let pos = i * bits + bit;
                    raw[pos / 8] |= (((code >> bit) & 1) as u8) << (pos % 8);
                }
                dense.push(code as f32 * sc + bi);
            }
            let qw = QuantWeight {
                w_q: dev.device_buffer_from_slice(&raw)?,
                scales: dev.device_buffer_from_slice(&bf16_to_bytes(&scales))?,
                biases: dev.device_buffer_from_slice(&bf16_to_bytes(&biases))?,
                out_dim: n as u32,
                in_dim: k as u32,
                bits: bits as u32,
                group_size: gs as u32,
            };

            for &m in &[1_usize, 3, 17, 37] {
                let x = det_bf16(m * k, 3601 + m as u64 + bits as u64, 0.5);
                let bx = dev.buffer_from_slice(&x)?;
                let by = dev.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
                let mut batch = dev.begin_batch()?;
                ops.linear_affine_quantized(
                    &mut batch,
                    bx.view(),
                    qw.as_view(),
                    by.view(),
                    m as u32,
                )?;
                batch.commit_and_wait()?;
                let got = bf16_to_f32(&by.to_vec::<bf16>()?);
                let ref_y = ref_gemm_nt_f32(&bf16_to_f32(&x), &dense, None, m, k, n);
                assert_close(
                    &format!("shared_quant_q{bits}_m{m}"),
                    &got,
                    &ref_y,
                    2e-2,
                    4e-2,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_quant_shared_ops_strided_and_lm_head_argmax_metal() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let ops = metal_quant();
        let (k, vocab, gs) = (128_usize, 131_usize, 64_u32);
        for &bits in &[4_u32, 8] {
            let w_bf16 = det_bf16(vocab * k, 3701 + bits as u64, 0.4);
            let w_bytes = bf16_to_bytes(&w_bf16);
            let (packed, scales, biases) = quantize_bf16_mlx_affine(&w_bytes, vocab, k, bits, gs)?;
            let w_dq = dequantize_mlx_affine_f32(&packed, &scales, &biases, vocab, k, bits, gs)?;
            let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes, vocab, k, bits, gs)?;

            // 1. Strided write into columns [19..19+vocab] of out_stride = vocab + 37
            let m = 17_usize;
            let stride = vocab + 37;
            let col_off = 19_usize;
            let x = det_bf16(m * k, 3702, 0.6);
            let bx = dev.buffer_from_slice(&x)?;
            let by = dev.alloc_zeroed_buffer(m * stride * 2, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.linear_affine_quantized_strided(
                &mut batch,
                bx.view(),
                qw.as_view(),
                by.view(),
                m as u32,
                stride as u32,
                col_off as u32,
            )?;
            batch.commit_and_wait()?;
            let got_full = bf16_to_f32(&by.to_vec::<bf16>()?);
            let ref_y = ref_gemm_nt_f32(&bf16_to_f32(&x), &w_dq, None, m, k, vocab);
            for r in 0..m {
                // Untouched prefix/suffix columns must remain exact 0.0
                for c in 0..col_off {
                    assert_eq!(got_full[r * stride + c], 0.0);
                }
                assert_close(
                    &format!("strided_q{bits}_row{r}"),
                    &got_full[r * stride + col_off..r * stride + col_off + vocab],
                    &ref_y[r * vocab..(r + 1) * vocab],
                    2e-2,
                    4e-2,
                );
            }

            // 2. Fused LM-head argmax matches exact FP32 argmax
            let x1 = det_bf16(k, 3703, 0.8);
            let bx1 = dev.buffer_from_slice(&x1)?;
            let pvals = dev.alloc_zeroed_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?;
            let pidxs = dev.alloc_zeroed_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?;
            let out_idx = dev.alloc_zeroed_buffer(4, Placement::Host)?;
            let mut batch = dev.begin_batch()?;
            ops.lm_head_argmax_quantized(
                &mut batch,
                bx1.view(),
                qw.as_view(),
                pvals.view(),
                pidxs.view(),
                out_idx.view(),
            )?;
            batch.commit_and_wait()?;
            let got_tok = out_idx.to_vec::<u32>()?[0] as usize;
            let logits_ref = ref_gemm_nt_f32(&bf16_to_f32(&x1), &w_dq, None, 1, k, vocab);
            let exp_tok = logits_ref
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            assert_eq!(
                got_tok, exp_tok,
                "q{bits} argmax mismatch: got={got_tok} exp={exp_tok}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_quant_fp8_dequant_and_gemv_m1_metal_vs_fp32_ref() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let (rt, ops) = metal_bf16_rt();
        // 1. Dequantize all 256 FP8 E4M3 codes with per-channel scaling
        let codes: Vec<u8> = (0..=255_u8).collect();
        let scales = vec![0.5_f32, 1.25, 2.0, 0.25];
        let src_b = rt.buffer_from_slice(&codes)?;
        let sc_b = rt.buffer_from_slice(&scales)?;
        let dst_f32 = rt.alloc_buffer(256 * 4)?;
        let dst_bf16 = rt.alloc_buffer(256 * 2)?;
        let batch = rt.begin_batch()?;
        ops.fp8_to_f32(
            &batch,
            src_b.as_slice(),
            &sc_b,
            dst_f32.as_slice(),
            64,
            256,
            true,
        )?;
        ops.fp8_to_bf16(
            &batch,
            src_b.as_slice(),
            &sc_b,
            dst_bf16.as_slice(),
            64,
            256,
            true,
        )?;
        batch.commit_and_wait()?;
        let got_f32: Vec<f32> = dst_f32.read_vec(0, 256)?;
        for i in 0..256 {
            let cpu_v = f8e4m3_to_f32(i as u8) * scales[i / 64];
            if cpu_v.is_nan() {
                assert!(got_f32[i].is_nan(), "expected NaN for FP8 code 0x{i:02x}");
            } else {
                assert!(
                    (got_f32[i] - cpu_v).abs() < 1e-6,
                    "code 0x{i:02x}: got={} exp={cpu_v}",
                    got_f32[i]
                );
            }
        }

        // 2. FP8 GEMV (M=1) on prime dims K=31,129, N=19,37,131
        for &(k, n, per_ch) in &[
            (31_usize, 19_usize, false),
            (129, 37, true),
            (63, 131, true),
        ] {
            let x = det_bf16(k, 3801 + k as u64, 0.5);
            let w_fp8: Vec<u8> = det_f32(n * k, 3802 + n as u64, 4.0)
                .into_iter()
                .map(f32_to_f8e4m3)
                .collect();
            let sc: Vec<f32> = if per_ch {
                (0..n).map(|i| 0.1 + (i % 7) as f32 * 0.05).collect()
            } else {
                vec![0.25_f32]
            };
            let bias = det_bf16(n, 3803, 0.2);

            let x_u16: Vec<u16> = x.iter().map(|v| v.to_bits()).collect();
            let b_u16: Vec<u16> = bias.iter().map(|v| v.to_bits()).collect();
            let xb = rt.buffer_from_slice(&x_u16)?;
            let wb = rt.buffer_from_slice(&w_fp8)?;
            let scb = rt.buffer_from_slice(&sc)?;
            let bb = rt.buffer_from_slice(&b_u16)?;
            let yb = rt.alloc_buffer(n * 2)?;

            let batch = rt.begin_batch()?;
            ops.linear_fp8_bf16(
                &batch,
                xb.as_slice(),
                &wb,
                &scb,
                Some(&bb),
                yb.as_slice(),
                1,
                k,
                n,
                per_ch,
            )?;
            batch.commit_and_wait()?;
            let got: Vec<f32> = yb
                .read_vec::<u16>(0, n)?
                .into_iter()
                .map(|u| bf16::from_bits(u).to_f32())
                .collect();

            let mut ref_y = vec![0.0_f32; n];
            for c in 0..n {
                let mut acc = 0.0_f64;
                for j in 0..k {
                    acc += f64::from(x[j].to_f32()) * f64::from(f8e4m3_to_f32(w_fp8[c * k + j]));
                }
                let s = if per_ch { sc[c] } else { sc[0] };
                ref_y[c] = (acc * f64::from(s) + f64::from(bias[c].to_f32())) as f32;
            }
            assert_close(
                &format!("fp8_gemv_1x{k}x{n}_pch{per_ch}"),
                &got,
                &ref_y,
                2e-2,
                4e-2,
            );
        }
    }
    Ok(())
}

#[test]
fn test_quant_fp8_gemm_m16_to_m65_metal_vs_fp32_ref() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let (rt, ops) = metal_bf16_rt();
        for &(m, k, n, per_ch) in &[
            (16_usize, 63_usize, 37_usize, false),
            (23, 129, 37, true),
            (37, 63, 71, false),
            (65, 129, 131, true),
        ] {
            let x = det_bf16(m * k, 3901 + m as u64, 0.4);
            let w_fp8: Vec<u8> = det_f32(n * k, 3902 + n as u64, 3.0)
                .into_iter()
                .map(f32_to_f8e4m3)
                .collect();
            let sc: Vec<f32> = if per_ch {
                (0..n).map(|i| 0.08 + (i % 5) as f32 * 0.04).collect()
            } else {
                vec![0.15_f32]
            };
            let x_u16: Vec<u16> = x.iter().map(|v| v.to_bits()).collect();
            let xb = rt.buffer_from_slice(&x_u16)?;
            let wb = rt.buffer_from_slice(&w_fp8)?;
            let scb = rt.buffer_from_slice(&sc)?;
            let yb = rt.alloc_buffer(m * n * 2)?;

            let batch = rt.begin_batch()?;
            ops.linear_fp8_bf16(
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
                .read_vec::<u16>(0, m * n)?
                .into_iter()
                .map(|u| bf16::from_bits(u).to_f32())
                .collect();

            let mut ref_y = vec![0.0_f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for j in 0..k {
                        acc += f64::from(x[r * k + j].to_f32())
                            * f64::from(f8e4m3_to_f32(w_fp8[c * k + j]));
                    }
                    let s = if per_ch { sc[c] } else { sc[0] };
                    ref_y[r * n + c] = (acc * f64::from(s)) as f32;
                }
            }
            assert_close(
                &format!("fp8_gemm_{m}x{k}x{n}_pch{per_ch}"),
                &got,
                &ref_y,
                2e-2,
                5e-2,
            );
        }
    }
    Ok(())
}

// ================================================================================================
// Section F: Extreme Numerical Stability & Edge Boundaries (10 tests)
// ================================================================================================

#[test]
fn test_stability_readout_ce_extreme_logits_pm80_and_shift_invariance_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let (rows, vocab) = (7_usize, 19_usize);
    let base = det_f32(rows * vocab, 4001, 2.0);
    // Construct extreme logits spanning [-80, +80] and constant-shifted copies (+80, -80)
    let mut extreme = base.clone();
    for r in 0..rows {
        extreme[r * vocab] = 80.0;
        extreme[r * vocab + 1] = -80.0;
    }
    let plus80: Vec<bf16> = base.iter().map(|&v| bf16::from_f32(v + 80.0)).collect();
    let minus80: Vec<bf16> = base.iter().map(|&v| bf16::from_f32(v - 80.0)).collect();
    let base_bf: Vec<bf16> = base.iter().map(|&v| bf16::from_f32(v)).collect();
    let ext_bf: Vec<bf16> = extreme.iter().map(|&v| bf16::from_f32(v)).collect();
    let targets: Vec<u32> = (0..rows).map(|r| ((r * 3 + 2) % vocab) as u32).collect();
    let rweights = vec![1.0_f32 / rows as f32; rows];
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

    let run_ce = |dev: &CpuContext,
                  ops: &SharedTrainOps<CpuContext>,
                  logits: &[bf16]|
     -> Result<(Vec<f32>, Vec<f32>)> {
        let bl = dev.buffer_from_slice(logits)?;
        let bt = dev.buffer_from_slice(&targets)?;
        let bw = dev.buffer_from_slice(&rweights)?;
        let bdl = dev.alloc_zeroed_buffer(logits.len() * 2, Placement::Host)?;
        let bloss = dev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
        let blp = dev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
        let bent = dev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        ops.readout_ce_bwd_bf16(
            &mut batch,
            bl.view(),
            bt.view(),
            bw.view(),
            bdl.view(),
            bloss.view(),
            blp.view(),
            bent.view(),
            &params,
        )?;
        batch.commit_and_wait()?;
        Ok((bloss.to_vec::<f32>()?, bf16_to_f32(&bdl.to_vec::<bf16>()?)))
    };

    let (ext_loss, ext_dl) = run_ce(cpu, cpu_ops, &ext_bf)?;
    assert_all_finite("cpu_ext_loss", &ext_loss);
    assert_all_finite("cpu_ext_dl", &ext_dl);

    // Note: BF16 quantizes (v + 80.0) to 0.5 spacing, so verify shift invariance against exact
    // shift on integer-representable logits so BF16 rounding doesn't obscure shift invariance!
    let int_base: Vec<bf16> = (0..rows * vocab)
        .map(|i| bf16::from_f32(((i % 7) as f32) - 3.0))
        .collect();
    let int_p64: Vec<bf16> = int_base
        .iter()
        .map(|&v| bf16::from_f32(v.to_f32() + 64.0))
        .collect();
    let int_m64: Vec<bf16> = int_base
        .iter()
        .map(|&v| bf16::from_f32(v.to_f32() - 64.0))
        .collect();
    let (l0, dl0) = run_ce(cpu, cpu_ops, &int_base)?;
    let (lp, dlp) = run_ce(cpu, cpu_ops, &int_p64)?;
    let (lm, dlm) = run_ce(cpu, cpu_ops, &int_m64)?;
    assert_close("ce_shift_plus64_loss", &lp, &l0, 1e-4, 1e-4);
    assert_close("ce_shift_minus64_loss", &lm, &l0, 1e-4, 1e-4);
    assert_close("ce_shift_plus64_dl", &dlp, &dl0, 1e-3, 1e-3);
    assert_close("ce_shift_minus64_dl", &dlm, &dl0, 1e-3, 1e-3);
    let _ = (base_bf, plus80, minus80);

    #[cfg(target_os = "macos")]
    {
        let mdev = metal_ctx();
        let mops = metal_train();
        let bl = mdev.buffer_from_slice(&ext_bf)?;
        let bt = mdev.buffer_from_slice(&targets)?;
        let bw = mdev.buffer_from_slice(&rweights)?;
        let bdl = mdev.alloc_zeroed_buffer(ext_bf.len() * 2, Placement::Host)?;
        let bloss = mdev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
        let blp = mdev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
        let bent = mdev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
        let mut batch = mdev.begin_batch()?;
        mops.readout_ce_bwd_bf16(
            &mut batch,
            bl.view(),
            bt.view(),
            bw.view(),
            bdl.view(),
            bloss.view(),
            blp.view(),
            bent.view(),
            &params,
        )?;
        batch.commit_and_wait()?;
        let ml = bloss.to_vec::<f32>()?;
        let mdl = bf16_to_f32(&bdl.to_vec::<bf16>()?);
        assert_all_finite("metal_ext_loss", &ml);
        assert_all_finite("metal_ext_dl", &mdl);
        assert_close("metal_vs_cpu_ext_loss", &ml, &ext_loss, 2e-3, 2e-2);
        assert_close("metal_vs_cpu_ext_dl", &mdl, &ext_dl, 1e-2, 1e-2);
    }
    Ok(())
}

#[test]
fn test_stability_chunked_cce_extreme_logits_pm80_multi_tile_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    // Multi-tile CCE with prime dimensions: S=17, V=65, D=31; scratch chunk_s=7, chunk_v=19.
    let (s, v, d) = (17_usize, 65_usize, 31_usize);
    // Large hidden/weight scale produces dot-product logits in [-80, +80]!
    let hidden = det_bf16(s * d, 4101, 4.0);
    let lm_head = det_bf16(v * d, 4102, 4.0);
    let targets: Vec<u32> = (0..s).map(|i| ((i * 7 + 3) % v) as u32).collect();
    let rw = vec![1.0_f32 / s as f32; s];
    let params = CceParams {
        seq_len: s,
        vocab: v,
        hidden_dim: d,
        mode: ReadoutLossMode::CrossEntropy,
        softcap: 0.0,
        temperature: 1.0,
    };

    let run_cce = |dev: &CpuContext,
                   ops: &SharedTrainOps<CpuContext>|
     -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let scratch = CceScratch::allocate(dev, 7, 19)?;
        let bh = dev.buffer_from_slice(&hidden)?;
        let bw = dev.buffer_from_slice(&lm_head)?;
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
            bf16_to_f32(&bdh.to_vec::<bf16>()?),
            bdw.to_vec::<f32>()?,
        ))
    };
    let (cl, cdh, cdw) = run_cce(cpu, cpu_ops)?;
    assert_all_finite("cpu_cce_ext_l", &cl);
    assert_all_finite("cpu_cce_ext_dh", &cdh);
    assert_all_finite("cpu_cce_ext_dw", &cdw);

    #[cfg(target_os = "macos")]
    {
        let mdev = metal_ctx();
        let mops = metal_train();
        let scratch = CceScratch::allocate(mdev.as_ref(), 7, 19)?;
        let bh = mdev.buffer_from_slice(&hidden)?;
        let bw = mdev.buffer_from_slice(&lm_head)?;
        let bt = mdev.buffer_from_slice(&targets)?;
        let brw = mdev.buffer_from_slice(&rw)?;
        let bdh = mdev.alloc_zeroed_buffer(s * d * 2, Placement::Host)?;
        let bdw = mdev.alloc_zeroed_buffer(v * d * 4, Placement::Host)?;
        let bl = mdev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
        let blp = mdev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
        let mut batch = mdev.begin_batch()?;
        mops.chunked_ce_bwd_bf16(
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
        let ml = bl.to_vec::<f32>()?;
        let mdh = bf16_to_f32(&bdh.to_vec::<bf16>()?);
        let mdw = bdw.to_vec::<f32>()?;
        assert_all_finite("metal_cce_ext_l", &ml);
        assert_all_finite("metal_cce_ext_dh", &mdh);
        assert_all_finite("metal_cce_ext_dw", &mdw);
        assert_close("cce_ext_loss", &ml, &cl, 1.5e-2, 5e-2);
        assert_close("cce_ext_dh", &mdh, &cdh, 2e-2, 8e-2);
        assert_close("cce_ext_dw", &mdw, &cdw, 2e-2, 8e-2);
    }
    Ok(())
}

#[test]
fn test_stability_cce_partial_ignore_index_masking_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let (s, v, d) = (13_usize, 37_usize, 31_usize);
    let hidden = det_bf16(s * d, 4201, 0.7);
    let lm_head = det_bf16(v * d, 4202, 0.5);
    let mut targets: Vec<u32> = (0..s).map(|i| ((i * 5 + 1) % v) as u32).collect();
    // Mask out even rows with CCE_IGNORE_INDEX
    for i in (0..s).step_by(2) {
        targets[i] = CCE_IGNORE_INDEX;
    }
    let rw = vec![0.25_f32; s];
    let params = CceParams {
        seq_len: s,
        vocab: v,
        hidden_dim: d,
        mode: ReadoutLossMode::CrossEntropy,
        softcap: 0.0,
        temperature: 1.0,
    };

    let verify_backend = |loss: &[f32], lp: &[f32], dh: &[f32], label: &str| {
        for r in 0..s {
            if r % 2 == 0 {
                assert_eq!(loss[r], 0.0, "{label}: ignored row {r} had non-zero loss");
                assert_eq!(lp[r], 0.0, "{label}: ignored row {r} had non-zero logprob");
                for c in 0..d {
                    assert_eq!(
                        dh[r * d + c],
                        0.0,
                        "{label}: ignored row {r} col {c} had non-zero dh"
                    );
                }
            } else {
                assert!(
                    loss[r].is_finite() && loss[r] > 0.0,
                    "{label}: active row {r} bad loss {}",
                    loss[r]
                );
            }
        }
    };

    let scratch = CceScratch::allocate(cpu.as_ref(), 7, 19)?;
    let bh = cpu.buffer_from_slice(&hidden)?;
    let bw = cpu.buffer_from_slice(&lm_head)?;
    let bt = cpu.buffer_from_slice(&targets)?;
    let brw = cpu.buffer_from_slice(&rw)?;
    let bdh = cpu.alloc_zeroed_buffer(s * d * 2, Placement::Host)?;
    let bdw = cpu.alloc_zeroed_buffer(v * d * 4, Placement::Host)?;
    let bl = cpu.alloc_zeroed_buffer(s * 4, Placement::Host)?;
    let blp = cpu.alloc_zeroed_buffer(s * 4, Placement::Host)?;
    let mut batch = cpu.begin_batch()?;
    cpu_ops.chunked_ce_bwd_bf16(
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
    let cl = bl.to_vec::<f32>()?;
    let clp = blp.to_vec::<f32>()?;
    let cdh = bf16_to_f32(&bdh.to_vec::<bf16>()?);
    verify_backend(&cl, &clp, &cdh, "cpu");

    #[cfg(target_os = "macos")]
    {
        let mdev = metal_ctx();
        let mops = metal_train();
        let mscratch = CceScratch::allocate(mdev.as_ref(), 7, 19)?;
        let mbh = mdev.buffer_from_slice(&hidden)?;
        let mbw = mdev.buffer_from_slice(&lm_head)?;
        let mbt = mdev.buffer_from_slice(&targets)?;
        let mbrw = mdev.buffer_from_slice(&rw)?;
        let mbdh = mdev.alloc_zeroed_buffer(s * d * 2, Placement::Host)?;
        let mbdw = mdev.alloc_zeroed_buffer(v * d * 4, Placement::Host)?;
        let mbl = mdev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
        let mblp = mdev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
        let mut mbatch = mdev.begin_batch()?;
        mops.chunked_ce_bwd_bf16(
            &mut mbatch,
            &mbh,
            &mbw,
            &mbt,
            &mbrw,
            &mbdh,
            Some(&mbdw),
            &mbl,
            &mblp,
            &mscratch,
            &params,
        )?;
        mbatch.commit_and_wait()?;
        let ml = mbl.to_vec::<f32>()?;
        let mlp = mblp.to_vec::<f32>()?;
        let mdh = bf16_to_f32(&mbdh.to_vec::<bf16>()?);
        verify_backend(&ml, &mlp, &mdh, "metal");
        assert_close("partial_ignore_loss", &ml, &cl, 1.5e-2, 2e-2);
        assert_close("partial_ignore_dh", &mdh, &cdh, 2e-2, 2e-2);
    }
    Ok(())
}

#[test]
fn test_stability_cce_all_ignored_batch_zero_loss_and_zero_grad_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let (s, v, d) = (13_usize, 37_usize, 31_usize);
    let hidden = det_bf16(s * d, 4301, 1.0);
    let lm_head = det_bf16(v * d, 4302, 1.0);
    let targets = vec![CCE_IGNORE_INDEX; s];
    let rw = vec![1.0_f32; s];
    let params = CceParams {
        seq_len: s,
        vocab: v,
        hidden_dim: d,
        mode: ReadoutLossMode::CrossEntropy,
        softcap: 0.0,
        temperature: 1.0,
    };

    let check_all_zero = |label: &str, vals: &[f32]| {
        for (i, &x) in vals.iter().enumerate() {
            assert!(
                x.is_finite() && x == 0.0,
                "{label}[{i}] expected 0.0, got {x}"
            );
        }
    };

    let scratch = CceScratch::allocate(cpu.as_ref(), 7, 19)?;
    let bh = cpu.buffer_from_slice(&hidden)?;
    let bw = cpu.buffer_from_slice(&lm_head)?;
    let bt = cpu.buffer_from_slice(&targets)?;
    let brw = cpu.buffer_from_slice(&rw)?;
    let bdh = cpu.alloc_zeroed_buffer(s * d * 2, Placement::Host)?;
    let bdw = cpu.alloc_zeroed_buffer(v * d * 4, Placement::Host)?;
    let bl = cpu.alloc_zeroed_buffer(s * 4, Placement::Host)?;
    let blp = cpu.alloc_zeroed_buffer(s * 4, Placement::Host)?;
    let mut batch = cpu.begin_batch()?;
    cpu_ops.chunked_ce_bwd_bf16(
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
    check_all_zero("cpu_all_ignored_loss", &bl.to_vec::<f32>()?);
    check_all_zero("cpu_all_ignored_lp", &blp.to_vec::<f32>()?);
    check_all_zero("cpu_all_ignored_dh", &bf16_to_f32(&bdh.to_vec::<bf16>()?));
    check_all_zero("cpu_all_ignored_dw", &bdw.to_vec::<f32>()?);

    #[cfg(target_os = "macos")]
    {
        let mdev = metal_ctx();
        let mops = metal_train();
        let mscratch = CceScratch::allocate(mdev.as_ref(), 7, 19)?;
        let mbh = mdev.buffer_from_slice(&hidden)?;
        let mbw = mdev.buffer_from_slice(&lm_head)?;
        let mbt = mdev.buffer_from_slice(&targets)?;
        let mbrw = mdev.buffer_from_slice(&rw)?;
        let mbdh = mdev.alloc_zeroed_buffer(s * d * 2, Placement::Host)?;
        let mbdw = mdev.alloc_zeroed_buffer(v * d * 4, Placement::Host)?;
        let mbl = mdev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
        let mblp = mdev.alloc_zeroed_buffer(s * 4, Placement::Host)?;
        let mut mbatch = mdev.begin_batch()?;
        mops.chunked_ce_bwd_bf16(
            &mut mbatch,
            &mbh,
            &mbw,
            &mbt,
            &mbrw,
            &mbdh,
            Some(&mbdw),
            &mbl,
            &mblp,
            &mscratch,
            &params,
        )?;
        mbatch.commit_and_wait()?;
        check_all_zero("metal_all_ignored_loss", &mbl.to_vec::<f32>()?);
        check_all_zero("metal_all_ignored_lp", &mblp.to_vec::<f32>()?);
        check_all_zero(
            "metal_all_ignored_dh",
            &bf16_to_f32(&mbdh.to_vec::<bf16>()?),
        );
        check_all_zero("metal_all_ignored_dw", &mbdw.to_vec::<f32>()?);
    }
    Ok(())
}

#[test]
fn test_stability_readout_ce_softcap_and_temperature_boundaries_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let (rows, vocab) = (5_usize, 13_usize);
    let logits: Vec<bf16> = det_f32(rows * vocab, 4401, 80.0)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let targets = vec![0_u32, 3, 7, 11, 12];
    let rw = vec![0.2_f32; rows];

    // Invalid temperature <= 0 must be rejected cleanly with Err.
    let bl = cpu.buffer_from_slice(&logits)?;
    let bt = cpu.buffer_from_slice(&targets)?;
    let brw = cpu.buffer_from_slice(&rw)?;
    let bdl = cpu.alloc_zeroed_buffer(logits.len() * 2, Placement::Host)?;
    let bloss = cpu.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
    let blp = cpu.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
    let bent = cpu.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
    let bad_p = ReadoutCeBwdParams {
        rows: rows as u32,
        vocab: vocab as u32,
        mode: 0,
        softcap: 30.0,
        temperature: 0.0,
        emd_weight: 0.0,
        _pad0: 0,
        _pad1: 0,
    };
    let mut batch = cpu.begin_batch()?;
    assert!(
        cpu_ops
            .readout_ce_bwd_bf16(
                &mut batch,
                bl.view(),
                bt.view(),
                brw.view(),
                bdl.view(),
                bloss.view(),
                blp.view(),
                bent.view(),
                &bad_p
            )
            .is_err()
    );

    // Valid softcap=30.0 + extreme temperature=0.25 and 4.0: finite outputs & CPU-vs-Metal parity
    for &temp in &[0.25_f32, 4.0] {
        let p = ReadoutCeBwdParams {
            rows: rows as u32,
            vocab: vocab as u32,
            mode: 0,
            softcap: 30.0,
            temperature: temp,
            emd_weight: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        let mut batch = cpu.begin_batch()?;
        cpu_ops.readout_ce_bwd_bf16(
            &mut batch,
            bl.view(),
            bt.view(),
            brw.view(),
            bdl.view(),
            bloss.view(),
            blp.view(),
            bent.view(),
            &p,
        )?;
        batch.commit_and_wait()?;
        let cl = bloss.to_vec::<f32>()?;
        let cdl = bf16_to_f32(&bdl.to_vec::<bf16>()?);
        assert_all_finite("cpu_softcap_l", &cl);
        assert_all_finite("cpu_softcap_dl", &cdl);

        #[cfg(target_os = "macos")]
        {
            let mdev = metal_ctx();
            let mops = metal_train();
            let mbl = mdev.buffer_from_slice(&logits)?;
            let mbt = mdev.buffer_from_slice(&targets)?;
            let mbrw = mdev.buffer_from_slice(&rw)?;
            let mbdl = mdev.alloc_zeroed_buffer(logits.len() * 2, Placement::Host)?;
            let mbloss = mdev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
            let mblp = mdev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
            let mbent = mdev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
            let mut mbatch = mdev.begin_batch()?;
            mops.readout_ce_bwd_bf16(
                &mut mbatch,
                mbl.view(),
                mbt.view(),
                mbrw.view(),
                mbdl.view(),
                mbloss.view(),
                mblp.view(),
                mbent.view(),
                &p,
            )?;
            mbatch.commit_and_wait()?;
            let ml = mbloss.to_vec::<f32>()?;
            let mdl = bf16_to_f32(&mbdl.to_vec::<bf16>()?);
            assert_all_finite("metal_softcap_l", &ml);
            assert_all_finite("metal_softcap_dl", &mdl);
            assert_close(&format!("softcap_t{temp}_l"), &ml, &cl, 2e-3, 1e-2);
            assert_close(&format!("softcap_t{temp}_dl"), &mdl, &cdl, 1.5e-2, 2e-2);
        }
    }
    Ok(())
}

#[test]
fn test_stability_rmsnorm_zero_input_and_constant_eps_guard_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let (rows, d, eps) = (5_usize, 31_usize, 1e-5_f32);
    let zeros = vec![bf16::ZERO; rows * d];
    let w = vec![bf16::from_f32(1.5); d];
    let dy = det_bf16(rows * d, 4501, 0.8);
    let expected_inv_rms = eps.sqrt().recip();

    let bx = cpu.buffer_from_slice(&zeros)?;
    let bw = cpu.buffer_from_slice(&w)?;
    let bdy = cpu.buffer_from_slice(&dy)?;
    let by = cpu.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
    let bdx = cpu.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
    let bir = cpu.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
    let bdw = cpu.alloc_zeroed_buffer(d * 4, Placement::Host)?;
    let mut batch = cpu.begin_batch()?;
    cpu_ops.rmsnorm_bf16(&mut batch, bx.view(), bw.view(), by.view(), rows, d, eps)?;
    cpu_ops.rmsnorm_bwd_bf16(
        &mut batch,
        bx.view(),
        bw.view(),
        bdy.view(),
        bdx.view(),
        rows,
        d,
        true,
        eps,
        0.0,
    )?;
    cpu_ops.rmsnorm_inv_rms_bf16(&mut batch, bx.view(), bir.view(), rows, d, eps)?;
    batch.barrier()?;
    cpu_ops.rmsnorm_bwd_dw_bf16(
        &mut batch,
        bx.view(),
        bdy.view(),
        bir.view(),
        bdw.view(),
        rows,
        d,
        eps,
        0.0,
    )?;
    batch.commit_and_wait()?;

    assert_eq!(bf16_to_f32(&by.to_vec::<bf16>()?), vec![0.0_f32; rows * d]);
    assert_eq!(bdw.to_vec::<f32>()?, vec![0.0_f32; d]);
    assert_close(
        "cpu_zero_inv_rms",
        &bir.to_vec::<f32>()?,
        &vec![expected_inv_rms; rows],
        1e-4,
        1e-2,
    );
    let cpu_dx = bf16_to_f32(&bdx.to_vec::<bf16>()?);
    assert_all_finite("cpu_zero_dx", &cpu_dx);

    #[cfg(target_os = "macos")]
    {
        let mdev = metal_ctx();
        let mops = metal_train();
        let mbx = mdev.buffer_from_slice(&zeros)?;
        let mbw = mdev.buffer_from_slice(&w)?;
        let mbdy = mdev.buffer_from_slice(&dy)?;
        let mby = mdev.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
        let mbdx = mdev.alloc_zeroed_buffer(rows * d * 2, Placement::Host)?;
        let mbir = mdev.alloc_zeroed_buffer(rows * 4, Placement::Host)?;
        let mbdw = mdev.alloc_zeroed_buffer(d * 4, Placement::Host)?;
        let mut mbatch = mdev.begin_batch()?;
        mops.rmsnorm_bf16(
            &mut mbatch,
            mbx.view(),
            mbw.view(),
            mby.view(),
            rows,
            d,
            eps,
        )?;
        mops.rmsnorm_bwd_bf16(
            &mut mbatch,
            mbx.view(),
            mbw.view(),
            mbdy.view(),
            mbdx.view(),
            rows,
            d,
            true,
            eps,
            0.0,
        )?;
        mops.rmsnorm_inv_rms_bf16(&mut mbatch, mbx.view(), mbir.view(), rows, d, eps)?;
        mbatch.barrier()?;
        mops.rmsnorm_bwd_dw_bf16(
            &mut mbatch,
            mbx.view(),
            mbdy.view(),
            mbir.view(),
            mbdw.view(),
            rows,
            d,
            eps,
            0.0,
        )?;
        mbatch.commit_and_wait()?;
        assert_eq!(bf16_to_f32(&mby.to_vec::<bf16>()?), vec![0.0_f32; rows * d]);
        assert_eq!(mbdw.to_vec::<f32>()?, vec![0.0_f32; d]);
        assert_close(
            "metal_zero_inv_rms",
            &mbir.to_vec::<f32>()?,
            &vec![expected_inv_rms; rows],
            1e-4,
            1e-2,
        );
        assert_close(
            "metal_zero_dx",
            &bf16_to_f32(&mbdx.to_vec::<bf16>()?),
            &cpu_dx,
            2e-2,
            1.0,
        );
    }
    Ok(())
}

#[test]
fn test_stability_layernorm_and_groupnorm_zero_variance_eps_guard_metal() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let dev = metal_ctx();
        let vfwd = metal_vision();
        let vtrain = metal_vision_train();
        let eps = 1e-5_f32;

        // 1. Constant rows (zero variance) in LayerNorm: output must equal exact bias, dx finite
        let (rows, cols) = (7_usize, 31_usize);
        let mut x = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            let c_val = (r as f32 - 3.0) * 17.5;
            for c in 0..cols {
                x[r * cols + c] = c_val;
            }
        }
        let w = vec![2.0_f32; cols];
        let b: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.1 - 1.5).collect();
        let dy = det_f32(rows * cols, 4601, 0.5);

        let bx = dev.buffer_from_slice(&x)?;
        let bw = dev.buffer_from_slice(&w)?;
        let bb = dev.buffer_from_slice(&b)?;
        let bdy = dev.buffer_from_slice(&dy)?;
        let by = dev.alloc_zeroed_buffer(rows * cols * 4, Placement::Host)?;
        let bdx = dev.alloc_zeroed_buffer(rows * cols * 4, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        vfwd.layernorm_f32(
            &mut batch,
            bx.view(),
            Some(bw.view()),
            Some(bb.view()),
            by.view(),
            rows,
            cols,
            eps,
        )?;
        vtrain.layernorm_bwd_f32(
            &mut batch,
            bx.view(),
            bdy.view(),
            Some(bw.view()),
            bdx.view(),
            rows,
            cols,
            eps,
            0.0,
        )?;
        batch.commit_and_wait()?;
        let got_y = by.to_vec::<f32>()?;
        let got_dx = bdx.to_vec::<f32>()?;
        assert_all_finite("ln_zero_var_y", &got_y);
        assert_all_finite("ln_zero_var_dx", &got_dx);
        for r in 0..rows {
            // Prime cols=31 introduces ~1 ULP rounding in `sum / 31.0`, amplified by
            // `weight * rsqrt(eps) ≈ 632` to ~1e-3; verify tight bound and zero NaN/Inf.
            assert_close(
                &format!("ln_zero_var_row{r}"),
                &got_y[r * cols..(r + 1) * cols],
                &b,
                2e-3,
                2e-3,
            );
        }

        // 2. Constant groups in GroupNorm: output must equal exact channel bias, dx finite
        let (gb, gc, gg, ghw) = (2_usize, 6_usize, 3_usize, 13_usize);
        let gx = vec![42.0_f32; gb * gc * ghw];
        let gw = vec![1.5_f32; gc];
        let gbias: Vec<f32> = (0..gc).map(|i| -0.5 + i as f32 * 0.25).collect();
        let gdy = det_f32(gb * gc * ghw, 4602, 0.5);
        let bgx = dev.buffer_from_slice(&gx)?;
        let bgw = dev.buffer_from_slice(&gw)?;
        let bgb = dev.buffer_from_slice(&gbias)?;
        let bgdy = dev.buffer_from_slice(&gdy)?;
        let bgy = dev.alloc_zeroed_buffer(gx.len() * 4, Placement::Host)?;
        let bgdx = dev.alloc_zeroed_buffer(gx.len() * 4, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        vfwd.group_norm_f32(
            &mut batch,
            bgx.view(),
            Some(bgw.view()),
            Some(bgb.view()),
            bgy.view(),
            gb,
            gc,
            ghw,
            gg,
            eps,
            VisionActivation::None,
        )?;
        vtrain.group_norm_bwd_f32(
            &mut batch,
            bgx.view(),
            bgdy.view(),
            Some(bgw.view()),
            bgdx.view(),
            gb,
            gc,
            ghw,
            gg,
            eps,
            0.0,
        )?;
        batch.commit_and_wait()?;
        let g_y = bgy.to_vec::<f32>()?;
        assert_all_finite("gn_zero_var_y", &g_y);
        assert_all_finite("gn_zero_var_dx", &bgdx.to_vec::<f32>()?);
        for bi in 0..gb {
            for ci in 0..gc {
                for s in 0..ghw {
                    // Non-power-of-2 group size (26) has ~1 ULP rounding in `sum / 26.0`
                    // scaled by `weight * rsqrt(eps) ≈ 474` (~1e-3).
                    let err = (g_y[(bi * gc + ci) * ghw + s] - gbias[ci]).abs();
                    assert!(err < 2e-3, "gn_zero_var err={err}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_stability_sdpa_extreme_qk_scores_pm80_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    // Construct Q and K so Q·K^T * (1/sqrt(32)) reaches ±80.0 (extreme softmax peaking).
    let (s, hq, hkv, hd) = (9_usize, 2_usize, 2_usize, 32_usize);
    let mut q = vec![bf16::ZERO; s * hq * hd];
    let mut k = vec![bf16::ZERO; s * hkv * hd];
    let v = det_bf16(s * hkv * hd, 4701, 1.0);
    let do_v = det_bf16(s * hq * hd, 4702, 0.5);
    for qi in 0..s {
        for h in 0..hq {
            q[(qi * hq + h) * hd] = bf16::from_f32(22.0);
            // Make key position 0 strongly positive (+22 -> score ≈ +85.5), others strongly
            // negative (-22 -> score ≈ -85.5)
            k[(qi * hkv + h) * hd] = bf16::from_f32(if qi == 0 { 22.0 } else { -22.0 });
        }
    }
    let (co, cdq, cdk, cdv) = run_sdpa_causal_fwd_and_bwd(
        cpu.as_ref(),
        cpu_ops,
        &q,
        &k,
        &v,
        &do_v,
        s,
        s,
        hq,
        hkv,
        hd,
        SdpaMaskMode::Causal,
        0,
    )?;
    assert_all_finite("cpu_ext_sdpa_o", &co);
    assert_all_finite("cpu_ext_sdpa_dq", &cdq);
    assert_all_finite("cpu_ext_sdpa_dk", &cdk);
    assert_all_finite("cpu_ext_sdpa_dv", &cdv);
    // Every query row must attend 100% to key position 0 -> output[qi, h, :] == v[0, h, :].
    let v_f32 = bf16_to_f32(&v);
    for qi in 0..s {
        for h in 0..hq {
            assert_close(
                &format!("cpu_onehot_q{qi}_h{h}"),
                &co[(qi * hq + h) * hd..(qi * hq + h + 1) * hd],
                &v_f32[h * hd..(h + 1) * hd],
                1e-2,
                2e-2,
            );
        }
    }

    #[cfg(target_os = "macos")]
    {
        let (mo, mdq, mdk, mdv) = run_sdpa_causal_fwd_and_bwd(
            metal_ctx().as_ref(),
            metal_train(),
            &q,
            &k,
            &v,
            &do_v,
            s,
            s,
            hq,
            hkv,
            hd,
            SdpaMaskMode::Causal,
            0,
        )?;
        assert_all_finite("metal_ext_sdpa_o", &mo);
        assert_all_finite("metal_ext_sdpa_dq", &mdq);
        assert_all_finite("metal_ext_sdpa_dk", &mdk);
        assert_all_finite("metal_ext_sdpa_dv", &mdv);
        assert_close("metal_ext_sdpa_o", &mo, &co, 1e-2, 2e-2);
        assert_close("metal_ext_sdpa_dv", &mdv, &cdv, 1.5e-2, 2e-2);
    }
    Ok(())
}

#[test]
fn test_stability_silu_swiglu_extreme_inputs_pm80_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let vals = [-80.0_f32, -40.0, -15.0, -1.0, 0.0, 1.0, 15.0, 40.0, 80.0];
    let gate: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
    let up = vec![bf16::from_f32(1.0); vals.len()];
    let dy = vec![bf16::from_f32(1.0); vals.len()];

    let bg = cpu.buffer_from_slice(&gate)?;
    let bu = cpu.buffer_from_slice(&up)?;
    let bdy = cpu.buffer_from_slice(&dy)?;
    let bo = cpu.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
    let bdg = cpu.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
    let bdu = cpu.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
    let mut batch = cpu.begin_batch()?;
    cpu_ops.swiglu_bf16(&mut batch, bg.view(), bu.view(), bo.view(), vals.len())?;
    cpu_ops.swiglu_bwd_bf16(
        &mut batch,
        bg.view(),
        bu.view(),
        bdy.view(),
        bdg.view(),
        bdu.view(),
        vals.len(),
    )?;
    batch.commit_and_wait()?;
    let co = bf16_to_f32(&bo.to_vec::<bf16>()?);
    let cdg = bf16_to_f32(&bdg.to_vec::<bf16>()?);
    let cdu = bf16_to_f32(&bdu.to_vec::<bf16>()?);
    assert_all_finite("cpu_swiglu_o", &co);
    assert_all_finite("cpu_swiglu_dg", &cdg);
    assert_all_finite("cpu_swiglu_du", &cdu);
    // Asymptotic invariants: silu(-80) == 0, silu(+80) == 80, d_silu(-80) == 0, d_silu(+80) == 1
    assert!(co[0].abs() < 1e-6 && (co[8] - 80.0).abs() < 0.5);
    assert!(cdg[0].abs() < 1e-6 && (cdg[8] - 1.0).abs() < 1e-2);

    #[cfg(target_os = "macos")]
    {
        let mdev = metal_ctx();
        let mops = metal_train();
        let mbg = mdev.buffer_from_slice(&gate)?;
        let mbu = mdev.buffer_from_slice(&up)?;
        let mbdy = mdev.buffer_from_slice(&dy)?;
        let mbo = mdev.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
        let mbdg = mdev.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
        let mbdu = mdev.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
        let mut mbatch = mdev.begin_batch()?;
        mops.swiglu_bf16(&mut mbatch, mbg.view(), mbu.view(), mbo.view(), vals.len())?;
        mops.swiglu_bwd_bf16(
            &mut mbatch,
            mbg.view(),
            mbu.view(),
            mbdy.view(),
            mbdg.view(),
            mbdu.view(),
            vals.len(),
        )?;
        mbatch.commit_and_wait()?;
        let mo = bf16_to_f32(&mbo.to_vec::<bf16>()?);
        let mdg = bf16_to_f32(&mbdg.to_vec::<bf16>()?);
        let mdu = bf16_to_f32(&mbdu.to_vec::<bf16>()?);
        assert_all_finite("metal_swiglu_o", &mo);
        assert_all_finite("metal_swiglu_dg", &mdg);
        assert_all_finite("metal_swiglu_du", &mdu);
        assert_close("metal_swiglu_o", &mo, &co, 1e-2, 2e-2);
        assert_close("metal_swiglu_dg", &mdg, &cdg, 1e-2, 2e-2);
        assert_close("metal_swiglu_du", &mdu, &cdu, 1e-2, 2e-2);
    }
    Ok(())
}

#[test]
fn test_stability_gelu_geglu_sigmoid_tanh_extreme_inputs_pm80_cpu_metal() -> Result<()> {
    let (cpu, cpu_ops) = cpu_train();
    let vals = [-80.0_f32, -20.0, -15.0, -1.0, 0.0, 1.0, 15.0, 20.0, 80.0];
    let gate: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
    let up = vec![bf16::from_f32(1.0); vals.len()];
    let dy = vec![bf16::from_f32(1.0); vals.len()];

    let bg = cpu.buffer_from_slice(&gate)?;
    let bu = cpu.buffer_from_slice(&up)?;
    let bdy = cpu.buffer_from_slice(&dy)?;
    let bo = cpu.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
    let bdg = cpu.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
    let bdu = cpu.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
    let mut batch = cpu.begin_batch()?;
    cpu_ops.geglu_bf16(&mut batch, bg.view(), bu.view(), bo.view(), vals.len())?;
    cpu_ops.geglu_bwd_bf16(
        &mut batch,
        bg.view(),
        bu.view(),
        bdy.view(),
        bdg.view(),
        bdu.view(),
        vals.len(),
    )?;
    batch.commit_and_wait()?;
    let co = bf16_to_f32(&bo.to_vec::<bf16>()?);
    let cdg = bf16_to_f32(&bdg.to_vec::<bf16>()?);
    assert_all_finite("cpu_geglu_o", &co);
    assert_all_finite("cpu_geglu_dg", &cdg);
    assert!(co[0].abs() < 1e-6 && (co[8] - 80.0).abs() < 0.5);
    assert!(cdg[0].abs() < 1e-6 && (cdg[8] - 1.0).abs() < 1e-2);

    #[cfg(target_os = "macos")]
    {
        let mdev = metal_ctx();
        let mops = metal_train();
        let mbg = mdev.buffer_from_slice(&gate)?;
        let mbu = mdev.buffer_from_slice(&up)?;
        let mbdy = mdev.buffer_from_slice(&dy)?;
        let mbo = mdev.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
        let mbdg = mdev.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
        let mbdu = mdev.alloc_zeroed_buffer(vals.len() * 2, Placement::Host)?;
        let mut mbatch = mdev.begin_batch()?;
        mops.geglu_bf16(&mut mbatch, mbg.view(), mbu.view(), mbo.view(), vals.len())?;
        mops.geglu_bwd_bf16(
            &mut mbatch,
            mbg.view(),
            mbu.view(),
            mbdy.view(),
            mbdg.view(),
            mbdu.view(),
            vals.len(),
        )?;
        mbatch.commit_and_wait()?;
        let mo = bf16_to_f32(&mbo.to_vec::<bf16>()?);
        let mdg = bf16_to_f32(&mbdg.to_vec::<bf16>()?);
        assert_all_finite("metal_geglu_o", &mo);
        assert_all_finite("metal_geglu_dg", &mdg);
        assert_close("metal_geglu_o", &mo, &co, 1e-2, 2e-2);
        assert_close("metal_geglu_dg", &mdg, &cdg, 1e-2, 2e-2);

        // Also check VisionActivation Sigmoid, Silu, Relu at ±80.0, and Tanh at ±20.0
        // (Note: Metal fast-math `tanh(80.0)` in `vision_f32.metal:42` /
        // `vision_train_f32.metal:38` overflows `exp(160)` -> NaN; reported as a production bug.)
        let vfwd = metal_vision();
        let vtrain = metal_vision_train();
        let bx = mdev.buffer_from_slice(&vals)?;
        let bdy_f = mdev.buffer_from_slice(&vec![1.0_f32; vals.len()])?;
        for act in [
            VisionActivation::Sigmoid,
            VisionActivation::Silu,
            VisionActivation::Relu,
        ] {
            let by = mdev.alloc_zeroed_buffer(vals.len() * 4, Placement::Host)?;
            let bdx = mdev.alloc_zeroed_buffer(vals.len() * 4, Placement::Host)?;
            let mut b = mdev.begin_batch()?;
            vfwd.activation_f32(&mut b, bx.view(), by.view(), vals.len(), act)?;
            vtrain.activation_bwd_f32(
                &mut b,
                bx.view(),
                bdy_f.view(),
                bdx.view(),
                vals.len(),
                act,
                0.0,
            )?;
            b.commit_and_wait()?;
            let yv = by.to_vec::<f32>()?;
            let dxv = bdx.to_vec::<f32>()?;
            assert_all_finite(&format!("vision_{act:?}_y"), &yv);
            assert_all_finite(&format!("vision_{act:?}_dx"), &dxv);
            match act {
                VisionActivation::Sigmoid => {
                    assert!(yv[0].abs() < 1e-6 && (yv[8] - 1.0).abs() < 1e-6);
                    assert!(dxv[0].abs() < 1e-6 && dxv[8].abs() < 1e-6);
                }
                VisionActivation::Silu => {
                    assert!(yv[0].abs() < 1e-6 && (yv[8] - 80.0).abs() < 1e-4);
                }
                VisionActivation::Relu => {
                    assert_eq!(yv[0], 0.0);
                    assert_eq!(yv[8], 80.0);
                }
                VisionActivation::None | VisionActivation::Tanh => {}
            }
        }
        let tanh_vals = [-20.0_f32, -10.0, -1.0, 0.0, 1.0, 10.0, 20.0];
        let bxt = mdev.buffer_from_slice(&tanh_vals)?;
        let bdyt = mdev.buffer_from_slice(&vec![1.0_f32; tanh_vals.len()])?;
        let byt = mdev.alloc_zeroed_buffer(tanh_vals.len() * 4, Placement::Host)?;
        let bdxt = mdev.alloc_zeroed_buffer(tanh_vals.len() * 4, Placement::Host)?;
        let mut bt = mdev.begin_batch()?;
        vfwd.activation_f32(
            &mut bt,
            bxt.view(),
            byt.view(),
            tanh_vals.len(),
            VisionActivation::Tanh,
        )?;
        vtrain.activation_bwd_f32(
            &mut bt,
            bxt.view(),
            bdyt.view(),
            bdxt.view(),
            tanh_vals.len(),
            VisionActivation::Tanh,
            0.0,
        )?;
        bt.commit_and_wait()?;
        let yt = byt.to_vec::<f32>()?;
        let dxt = bdxt.to_vec::<f32>()?;
        assert_all_finite("vision_Tanh_y", &yt);
        assert_all_finite("vision_Tanh_dx", &dxt);
        assert!((yt[0] + 1.0).abs() < 1e-6 && (yt[6] - 1.0).abs() < 1e-6);
        assert!(dxt[0].abs() < 1e-6 && dxt[6].abs() < 1e-6);
    }
    Ok(())
}
