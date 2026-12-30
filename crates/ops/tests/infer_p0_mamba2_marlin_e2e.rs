//! Orthogonal E2E parity tests for Option 2 Inference P0 (`tensa-ops`):
//! 1. Mamba-2 `SsmStatePrecision` (`Fp32`, `Fp16`, `Int8PerRow`) CPU & GPU multi-step (32-token)
//!    drift parity, state conversion roundtrips, `B = 1, 4, 16, 32` batch execution, and in-place
//!    `conv1d_silu_step_inplace_bf16` parity.
//! 2. NoPE Attention `kv_append_devpos_bf16` + `gqa_decode_splitkv_devlen_bf16` multi-step parity.
//! 3. Fused post-MoE (`routed_down + shared_down + add`) parity vs unfused ops (BF16 + MLX-4bit).
//! 4. Unified load-time Marlin Q4/Q8 repacking & `linear_marlin_affine` parity across aligned &
//!    non-multiple shapes, `group_size in {32, 64, 128}`, and `M in {1, 16, 64}` on CPU & GPU.
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, Placement, dequantize_mlx_affine_f32,
    quantize_bf16_mlx_affine,
};
#[cfg(feature = "cuda")]
use tensa_cuda::CudaContext as TestBackend;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_metal::MetalContext as TestBackend;
#[cfg(feature = "cuda")]
use tensa_ops::cuda::SharedOpsLibrary;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_ops::metal::SharedOpsLibrary;
use tensa_ops::{
    Mamba2ConvParams, Mamba2SsmParams, NopeAttnParams, NopeKvAppendParams, Relu2MoeParams,
    SharedMamba2Ops, SharedNopeAttnOps, SharedQuantOps, SharedRelu2MoeOps,
    mamba2::{
        CpuMamba2SsmState, MAMBA2_MAX_BATCH, SsmStatePrecision,
        mamba2_conv1d_silu_step_inplace_cpu, mamba2_ssm_step_cpu,
    },
    moe_relu2::MoeDownSharedAddParams,
    quant_ops::{
        MarlinAffineWeight, marlin_affine_matmul_cpu, quantize_bf16_to_affine_parts,
        repack_affine_marlin_2d,
    },
};

fn try_new_ctx() -> Option<Arc<TestBackend>> {
    #[cfg(feature = "cuda")]
    {
        match TestBackend::with_ordinal(0) {
            Ok(ctx) => Some(Arc::new(ctx)),
            Err(tensa_core::BackendError::NoDevice) => None,
            Err(err) => panic!("unexpected cuda context error: {err}"),
        }
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        Some(Arc::new(TestBackend::new().expect("metal context")))
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(scale)).collect()
    }
}

fn f32_to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
    }
    out
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u32_bytes(xs: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn read_f32<B: Backend>(buf: &B::Buffer) -> Vec<f32> {
    let raw = buf.to_vec().expect("read_f32");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_bf16<B: Backend>(buf: &B::Buffer) -> Vec<f32> {
    let raw = buf.to_vec().expect("read_bf16");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

#[test]
fn mamba2_ssm_precision_cpu_and_gpu_32_step_drift_and_batch32_parity() {
    assert_eq!(MAMBA2_MAX_BATCH, 32);
    let Some(dev) = try_new_ctx() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let m2 = SharedMamba2Ops::from_library(dev.as_ref(), lib.library()).expect("mamba2 ops");

    let n_heads = 4usize;
    let d_head = 16usize;
    let n_state = 16usize;
    let n_groups = 2usize;
    let d_inner = n_heads * d_head;
    let conv_dim = d_inner + 2 * n_groups * n_state;
    let in_stride = d_inner + conv_dim + n_heads;
    let conv_k = 4usize;
    let keep = conv_k - 1;
    let steps = 32usize;

    let mut rng = Rng::new(0x55A4_0001);
    let conv_w = rng.vec(conv_dim * conv_k, 0.25);
    let conv_b = rng.vec(conv_dim, 0.05);
    let a_log: Vec<f32> = (0..n_heads).map(|h| -1.2 - 0.15 * h as f32).collect();
    let dt_bias: Vec<f32> = (0..n_heads).map(|h| -0.5 + 0.1 * h as f32).collect();
    let d_skip = rng.vec(n_heads, 0.5);

    let conv_w_buf = dev
        .device_buffer_from_slice(&f32_to_bf16_bytes(&conv_w))
        .expect("conv_w");
    let conv_b_buf = dev
        .device_buffer_from_slice(&f32_to_bf16_bytes(&conv_b))
        .expect("conv_b");
    let a_log_buf = dev
        .device_buffer_from_slice(&f32_bytes(&a_log))
        .expect("a_log");
    let dt_bias_buf = dev
        .device_buffer_from_slice(&f32_bytes(&dt_bias))
        .expect("dt_bias");
    let d_skip_buf = dev
        .device_buffer_from_slice(&f32_bytes(&d_skip))
        .expect("d_skip");

    // 1. CPU reference vs GPU parity for Fp32, Fp16, Int8PerRow + in-place conv over 32 steps
    let mut cpu_conv_inplace = vec![bf16::ZERO; keep * conv_dim];
    let mut cpu_ssm_f32 =
        CpuMamba2SsmState::zeros(SsmStatePrecision::Fp32, n_heads, d_head, n_state);
    let mut cpu_ssm_f16 =
        CpuMamba2SsmState::zeros(SsmStatePrecision::Fp16, n_heads, d_head, n_state);
    let mut cpu_ssm_i8 =
        CpuMamba2SsmState::zeros(SsmStatePrecision::Int8PerRow, n_heads, d_head, n_state);

    let gpu_conv_inplace = dev
        .alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Device)
        .expect("conv_inplace");
    let mut gpu_conv_prev = dev
        .alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Device)
        .expect("conv_prev");
    let mut gpu_conv_next = dev
        .alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Device)
        .expect("conv_next");

    let ssm_rows = n_heads * d_head;
    let ssm_elems = ssm_rows * n_state;
    let gpu_ssm_f32 = dev
        .alloc_zeroed_buffer(ssm_elems * 4, Placement::Device)
        .expect("ssm_f32");
    let gpu_ssm_f16 = dev
        .alloc_zeroed_buffer(ssm_elems * 2, Placement::Device)
        .expect("ssm_f16");
    let gpu_ssm_i8_data = dev
        .alloc_zeroed_buffer(ssm_elems, Placement::Device)
        .expect("ssm_i8_data");
    let gpu_ssm_i8_scales = dev
        .alloc_zeroed_buffer(ssm_rows * 4, Placement::Device)
        .expect("ssm_i8_scales");

    let conv_w_bf16: Vec<bf16> = conv_w.iter().map(|&v| bf16::from_f32(v)).collect();
    let conv_b_bf16: Vec<bf16> = conv_b.iter().map(|&v| bf16::from_f32(v)).collect();

    let conv_p = Mamba2ConvParams {
        num_tokens: 1,
        in_stride: in_stride as u32,
        conv_off: d_inner as u32,
        conv_dim: conv_dim as u32,
        conv_k: conv_k as u32,
        has_bias: 1,
        pad0: 0,
        pad1: 0,
    };
    let ssm_p = Mamba2SsmParams {
        num_tokens: 1,
        in_stride: in_stride as u32,
        dt_off: (d_inner + conv_dim) as u32,
        conv_dim: conv_dim as u32,
        num_heads: n_heads as u32,
        d_head: d_head as u32,
        n_state: n_state as u32,
        n_groups: n_groups as u32,
        chunk_size: 4,
        num_chunks: 1,
        dt_min: 0.0,
        dt_max: f32::INFINITY,
    };

    for step in 0..steps {
        let proj_f32 = rng.vec(in_stride, 0.35);
        let proj_bf16: Vec<bf16> = proj_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let proj_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&proj_f32))
            .expect("proj");
        let xbc_inplace_buf = dev
            .alloc_buffer(conv_dim * 2, Placement::Host)
            .expect("xbc_in");
        let xbc_ref_buf = dev
            .alloc_buffer(conv_dim * 2, Placement::Host)
            .expect("xbc_ref");
        let y_f32_buf = dev
            .alloc_buffer(d_inner * 4, Placement::Host)
            .expect("y_f32");
        let y_f16_buf = dev
            .alloc_buffer(d_inner * 4, Placement::Host)
            .expect("y_f16");
        let y_i8_buf = dev
            .alloc_buffer(d_inner * 4, Placement::Host)
            .expect("y_i8");

        let mut enc = dev.begin_batch().expect("batch");
        m2.conv1d_silu_step_inplace_bf16(
            &mut enc,
            proj_buf.view(),
            gpu_conv_inplace.view(),
            conv_w_buf.view(),
            Some(conv_b_buf.view()),
            xbc_inplace_buf.view(),
            conv_p,
        )
        .expect("conv inplace");
        m2.conv1d_silu_bf16(
            &mut enc,
            proj_buf.view(),
            gpu_conv_prev.view(),
            conv_w_buf.view(),
            Some(conv_b_buf.view()),
            xbc_ref_buf.view(),
            gpu_conv_next.view(),
            conv_p,
        )
        .expect("conv ref");
        enc.barrier().expect("barrier");
        m2.ssm_step_f32(
            &mut enc,
            xbc_inplace_buf.view(),
            proj_buf.view(),
            a_log_buf.view(),
            dt_bias_buf.view(),
            d_skip_buf.view(),
            gpu_ssm_f32.view(),
            y_f32_buf.view(),
            ssm_p,
        )
        .expect("ssm f32");
        m2.ssm_step_f16(
            &mut enc,
            xbc_inplace_buf.view(),
            proj_buf.view(),
            a_log_buf.view(),
            dt_bias_buf.view(),
            d_skip_buf.view(),
            gpu_ssm_f16.view(),
            y_f16_buf.view(),
            ssm_p,
        )
        .expect("ssm f16");
        m2.ssm_step_i8(
            &mut enc,
            xbc_inplace_buf.view(),
            proj_buf.view(),
            a_log_buf.view(),
            dt_bias_buf.view(),
            d_skip_buf.view(),
            gpu_ssm_i8_data.view(),
            gpu_ssm_i8_scales.view(),
            y_i8_buf.view(),
            ssm_p,
        )
        .expect("ssm i8");
        enc.commit_and_wait().expect("wait");
        std::mem::swap(&mut gpu_conv_prev, &mut gpu_conv_next);

        let gpu_xbc_in = read_bf16::<TestBackend>(&xbc_inplace_buf);
        let gpu_xbc_ref = read_bf16::<TestBackend>(&xbc_ref_buf);
        assert_eq!(
            gpu_xbc_in, gpu_xbc_ref,
            "step {step}: in-place conv1d diverged from double-buffered conv1d"
        );

        let mut cpu_xbc = vec![bf16::ZERO; conv_dim];
        mamba2_conv1d_silu_step_inplace_cpu(
            &proj_bf16,
            &mut cpu_conv_inplace,
            &conv_w_bf16,
            Some(&conv_b_bf16),
            &mut cpu_xbc,
            conv_p,
        )
        .expect("cpu conv inplace");
        let cpu_xbc_f32: Vec<f32> = cpu_xbc.iter().map(|v| v.to_f32()).collect();
        assert!(
            max_abs_diff(&gpu_xbc_in, &cpu_xbc_f32) < 1e-2,
            "step {step}: CPU vs GPU in-place conv1d mismatch"
        );

        let mut cy_f32 = vec![0.0f32; d_inner];
        mamba2_ssm_step_cpu(
            &cpu_xbc,
            &proj_bf16,
            &a_log,
            &dt_bias,
            &d_skip,
            &mut cpu_ssm_f32,
            &mut cy_f32,
            ssm_p,
        )
        .expect("cpu ssm f32");
        let mut cy_f16 = vec![0.0f32; d_inner];
        mamba2_ssm_step_cpu(
            &cpu_xbc,
            &proj_bf16,
            &a_log,
            &dt_bias,
            &d_skip,
            &mut cpu_ssm_f16,
            &mut cy_f16,
            ssm_p,
        )
        .expect("cpu ssm f16");
        let mut cy_i8 = vec![0.0f32; d_inner];
        mamba2_ssm_step_cpu(
            &cpu_xbc,
            &proj_bf16,
            &a_log,
            &dt_bias,
            &d_skip,
            &mut cpu_ssm_i8,
            &mut cy_i8,
            ssm_p,
        )
        .expect("cpu ssm i8");

        let gy_f32 = read_f32::<TestBackend>(&y_f32_buf);
        let gy_f16 = read_f32::<TestBackend>(&y_f16_buf);
        let gy_i8 = read_f32::<TestBackend>(&y_i8_buf);

        for ys in [&gy_f32, &gy_f16, &gy_i8, &cy_f32, &cy_f16, &cy_i8] {
            assert!(
                ys.iter().all(|v| v.is_finite()),
                "step {step}: non-finite SSM output"
            );
        }
        assert!(
            max_abs_diff(&gy_f32, &cy_f32) < 2e-3,
            "step {step}: GPU vs CPU Fp32 SSM mismatch: {}",
            max_abs_diff(&gy_f32, &cy_f32)
        );
        assert!(
            max_abs_diff(&gy_f16, &cy_f16) < 3e-3,
            "step {step}: GPU vs CPU Fp16 SSM mismatch: {}",
            max_abs_diff(&gy_f16, &cy_f16)
        );
        assert!(
            max_abs_diff(&gy_i8, &cy_i8) < 1e-2,
            "step {step}: GPU vs CPU Int8PerRow SSM mismatch: {}",
            max_abs_diff(&gy_i8, &cy_i8)
        );
        // Quantization drift stays tightly bounded vs lossless FP32 across all 32 steps
        assert!(
            cosine(&gy_f32, &gy_f16) > 0.9999,
            "step {step}: Fp16 drift cosine={}",
            cosine(&gy_f32, &gy_f16)
        );
        assert!(
            cosine(&gy_f32, &gy_i8) > 0.995,
            "step {step}: Int8PerRow drift cosine={}",
            cosine(&gy_f32, &gy_i8)
        );
    }

    // 2. State conversion roundtrip parity (`f32 -> f16 -> f32` and `f32 -> i8 -> f32`)
    let f32_ref_out = dev
        .alloc_buffer(ssm_elems * 4, Placement::Host)
        .expect("ref_out");
    let f16_rt_out = dev
        .alloc_buffer(ssm_elems * 4, Placement::Host)
        .expect("f16_rt");
    let i8_rt_out = dev
        .alloc_buffer(ssm_elems * 4, Placement::Host)
        .expect("i8_rt");
    let tmp_f16 = dev
        .alloc_buffer(ssm_elems * 2, Placement::Device)
        .expect("tmp_f16");
    let tmp_i8 = dev
        .alloc_buffer(ssm_elems, Placement::Device)
        .expect("tmp_i8");
    let tmp_sc = dev
        .alloc_buffer(ssm_rows * 4, Placement::Device)
        .expect("tmp_sc");
    let mut enc = dev.begin_batch().expect("rt batch");
    m2.copy_bytes_u32(
        &mut enc,
        gpu_ssm_f32.view(),
        f32_ref_out.view(),
        ssm_elems * 4,
    )
    .expect("copy ref");
    m2.ssm_state_f32_to_f16(&mut enc, gpu_ssm_f32.view(), tmp_f16.view(), ssm_elems)
        .expect("f32->f16");
    m2.ssm_state_f32_to_i8(
        &mut enc,
        gpu_ssm_f32.view(),
        tmp_i8.view(),
        tmp_sc.view(),
        ssm_rows,
        n_state,
    )
    .expect("f32->i8");
    enc.barrier().expect("barrier");
    m2.ssm_state_f16_to_f32(&mut enc, tmp_f16.view(), f16_rt_out.view(), ssm_elems)
        .expect("f16->f32");
    m2.ssm_state_i8_to_f32(
        &mut enc,
        tmp_i8.view(),
        tmp_sc.view(),
        i8_rt_out.view(),
        ssm_rows,
        n_state,
    )
    .expect("i8->f32");
    enc.commit_and_wait().expect("wait rt");
    let st_ref = read_f32::<TestBackend>(&f32_ref_out);
    let st_f16 = read_f32::<TestBackend>(&f16_rt_out);
    let st_i8 = read_f32::<TestBackend>(&i8_rt_out);
    assert!(cosine(&st_ref, &st_f16) > 0.99999);
    assert!(cosine(&st_ref, &st_i8) > 0.999);

    // 3. Multi-batch execution for B in {1, 4, 16, 32} across Fp32, Fp16, Int8PerRow
    for b in [1usize, 4, 16, 32] {
        let proj_b = rng.vec(b * in_stride, 0.3);
        let xbc_b = rng.vec(b * conv_dim, 0.3);
        let proj_b_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&proj_b))
            .expect("proj_b");
        let xbc_b_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&xbc_b))
            .expect("xbc_b");
        let y_b_f32 = dev
            .alloc_buffer(b * d_inner * 4, Placement::Host)
            .expect("y_b_f32");
        let y_b_f16 = dev
            .alloc_buffer(b * d_inner * 4, Placement::Host)
            .expect("y_b_f16");
        let y_b_i8 = dev
            .alloc_buffer(b * d_inner * 4, Placement::Host)
            .expect("y_b_i8");

        let mut st_f32s = Vec::with_capacity(b);
        let mut st_f16s = Vec::with_capacity(b);
        let mut st_i8_datas = Vec::with_capacity(b);
        let mut st_i8_scales = Vec::with_capacity(b);
        for _ in 0..b {
            st_f32s.push(
                dev.alloc_zeroed_buffer(ssm_elems * 4, Placement::Device)
                    .expect("s32"),
            );
            st_f16s.push(
                dev.alloc_zeroed_buffer(ssm_elems * 2, Placement::Device)
                    .expect("s16"),
            );
            st_i8_datas.push(
                dev.alloc_zeroed_buffer(ssm_elems, Placement::Device)
                    .expect("si8"),
            );
            st_i8_scales.push(
                dev.alloc_zeroed_buffer(ssm_rows * 4, Placement::Device)
                    .expect("ssc"),
            );
        }

        let mut enc = dev.begin_batch().expect("b batch");
        let f32_views: Vec<_> = st_f32s.iter().map(DeviceBuffer::view).collect();
        let f16_views: Vec<_> = st_f16s.iter().map(DeviceBuffer::view).collect();
        let i8_d_views: Vec<_> = st_i8_datas.iter().map(DeviceBuffer::view).collect();
        let i8_s_views: Vec<_> = st_i8_scales.iter().map(DeviceBuffer::view).collect();

        if !m2
            .try_ssm_step_batched_f32(
                &mut enc,
                xbc_b_buf.view(),
                proj_b_buf.view(),
                a_log_buf.view(),
                dt_bias_buf.view(),
                d_skip_buf.view(),
                &f32_views,
                y_b_f32.view(),
                ssm_p,
            )
            .expect("batched f32")
        {
            for (i, sv) in f32_views.into_iter().enumerate() {
                m2.ssm_step_f32(
                    &mut enc,
                    xbc_b_buf.slice(i * conv_dim * 2, conv_dim * 2).expect("sl"),
                    proj_b_buf
                        .slice(i * in_stride * 2, in_stride * 2)
                        .expect("sl"),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    d_skip_buf.view(),
                    sv,
                    y_b_f32.slice(i * d_inner * 4, d_inner * 4).expect("sl"),
                    ssm_p,
                )
                .expect("step f32");
            }
        }
        if !m2
            .try_ssm_step_batched_f16(
                &mut enc,
                xbc_b_buf.view(),
                proj_b_buf.view(),
                a_log_buf.view(),
                dt_bias_buf.view(),
                d_skip_buf.view(),
                &f16_views,
                y_b_f16.view(),
                ssm_p,
            )
            .expect("batched f16")
        {
            for (i, sv) in f16_views.into_iter().enumerate() {
                m2.ssm_step_f16(
                    &mut enc,
                    xbc_b_buf.slice(i * conv_dim * 2, conv_dim * 2).expect("sl"),
                    proj_b_buf
                        .slice(i * in_stride * 2, in_stride * 2)
                        .expect("sl"),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    d_skip_buf.view(),
                    sv,
                    y_b_f16.slice(i * d_inner * 4, d_inner * 4).expect("sl"),
                    ssm_p,
                )
                .expect("step f16");
            }
        }
        if !m2
            .try_ssm_step_batched_i8(
                &mut enc,
                xbc_b_buf.view(),
                proj_b_buf.view(),
                a_log_buf.view(),
                dt_bias_buf.view(),
                d_skip_buf.view(),
                &i8_d_views,
                &i8_s_views,
                y_b_i8.view(),
                ssm_p,
            )
            .expect("batched i8")
        {
            for (i, (dv, sv)) in i8_d_views.into_iter().zip(i8_s_views).enumerate() {
                m2.ssm_step_i8(
                    &mut enc,
                    xbc_b_buf.slice(i * conv_dim * 2, conv_dim * 2).expect("sl"),
                    proj_b_buf
                        .slice(i * in_stride * 2, in_stride * 2)
                        .expect("sl"),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    d_skip_buf.view(),
                    dv,
                    sv,
                    y_b_i8.slice(i * d_inner * 4, d_inner * 4).expect("sl"),
                    ssm_p,
                )
                .expect("step i8");
            }
        }
        enc.commit_and_wait().expect("wait b");

        let v32 = read_f32::<TestBackend>(&y_b_f32);
        let v16 = read_f32::<TestBackend>(&y_b_f16);
        let v8 = read_f32::<TestBackend>(&y_b_i8);
        assert!(v32.iter().all(|v| v.is_finite()));
        assert!(v16.iter().all(|v| v.is_finite()));
        assert!(v8.iter().all(|v| v.is_finite()));
        assert!(cosine(&v32, &v16) > 0.9999, "B={b} f16 cosine");
        assert!(cosine(&v32, &v8) > 0.995, "B={b} i8 cosine");
    }
}

#[test]
fn nope_attn_devpos_devlen_matches_scalar_across_16_decode_steps() {
    let Some(dev) = try_new_ctx() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("ops lib");
    let nope = SharedNopeAttnOps::<TestBackend>::from_library(lib.library()).expect("nope ops");

    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 32usize;
    let capacity = 64usize;
    let num_splits = 4usize;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let k_ref = dev
        .alloc_zeroed_buffer(capacity * n_kv_heads * head_dim * 2, Placement::Device)
        .expect("k_ref");
    let v_ref = dev
        .alloc_zeroed_buffer(capacity * n_kv_heads * head_dim * 2, Placement::Device)
        .expect("v_ref");
    let k_dev = dev
        .alloc_zeroed_buffer(capacity * n_kv_heads * head_dim * 2, Placement::Device)
        .expect("k_dev");
    let v_dev = dev
        .alloc_zeroed_buffer(capacity * n_kv_heads * head_dim * 2, Placement::Device)
        .expect("v_dev");
    let mut pos_buf = dev.alloc_zeroed_buffer(4, Placement::Host).expect("pos");
    let mut len_buf = dev.alloc_zeroed_buffer(4, Placement::Host).expect("len");
    let split_o = dev
        .alloc_buffer(n_heads * num_splits * head_dim * 4, Placement::Device)
        .expect("split_o");
    let split_lse = dev
        .alloc_buffer(n_heads * num_splits * 2 * 4, Placement::Device)
        .expect("split_lse");

    let mut rng = Rng::new(0xA77E_0002);
    for step in 0..16usize {
        let q = rng.vec(n_heads * head_dim, 0.3);
        let k = rng.vec(n_kv_heads * head_dim, 0.3);
        let v = rng.vec(n_kv_heads * head_dim, 0.3);
        let q_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&q))
            .expect("q");
        let k_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&k))
            .expect("k");
        let v_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&v))
            .expect("v");
        let o_ref = dev
            .alloc_buffer(n_heads * head_dim * 2, Placement::Host)
            .expect("o_ref");
        let o_dev = dev
            .alloc_buffer(n_heads * head_dim * 2, Placement::Host)
            .expect("o_dev");

        dev.write_device_slice(&mut pos_buf, &[step as u32])
            .expect("write pos");
        dev.write_device_slice(&mut len_buf, &[(step + 1) as u32])
            .expect("write len");

        let mut enc = dev.begin_batch().expect("attn batch");
        nope.kv_append_bf16(
            &mut enc,
            k_buf.view(),
            v_buf.view(),
            k_ref.view(),
            v_ref.view(),
            NopeKvAppendParams {
                num_tokens: 1,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                start_pos: step as u32,
                capacity: capacity as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )
        .expect("append ref");
        nope.kv_append_devpos_bf16(
            &mut enc,
            k_buf.view(),
            v_buf.view(),
            k_dev.view(),
            v_dev.view(),
            pos_buf.view(),
            n_kv_heads,
            head_dim,
            capacity,
        )
        .expect("append devpos");
        enc.barrier().expect("barrier");
        nope.gqa_attn_bf16(
            &mut enc,
            q_buf.view(),
            k_ref.view(),
            v_ref.view(),
            o_ref.view(),
            NopeAttnParams {
                q_len: 1,
                kv_len: (step + 1) as u32,
                start_pos: step as u32,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                num_splits: 1,
                group_size: 32,
                scale,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )
        .expect("attn ref");
        nope.gqa_decode_splitkv_devlen_bf16(
            &mut enc,
            q_buf.view(),
            k_dev.view(),
            v_dev.view(),
            split_o.view(),
            split_lse.view(),
            len_buf.view(),
            o_dev.view(),
            n_heads,
            n_kv_heads,
            head_dim,
            num_splits,
            scale,
        )
        .expect("attn devlen");
        enc.commit_and_wait().expect("wait");

        let got_ref = read_bf16::<TestBackend>(&o_ref);
        let got_dev = read_bf16::<TestBackend>(&o_dev);
        let diff = max_abs_diff(&got_ref, &got_dev);
        assert!(
            diff < 2e-2,
            "step {step}: devpos/devlen attention mismatch: max_diff={diff}"
        );
    }
}

#[test]
fn fused_post_moe_routed_shared_add_matches_unfused_bf16_and_mlx4() {
    let Some(dev) = try_new_ctx() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("ops lib");
    let moe = SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("moe ops");
    let quant = SharedQuantOps::from_library(dev.as_ref(), lib.library()).expect("quant ops");

    let d = 128usize;
    let inter = 64usize;
    let sh_inter = 64usize;
    let e = 8usize;
    let k = 2usize;
    let gs = 64u32;

    let mut rng = Rng::new(0x0E0E_0003);
    let w2_f32 = rng.vec(e * d * inter, 0.2);
    let sh_w_f32 = rng.vec(d * sh_inter, 0.2);

    // 1. BF16 fused vs unfused for T in {1, 4}
    let w2_bf16_buf = dev
        .device_buffer_from_slice(&f32_to_bf16_bytes(&w2_f32))
        .expect("w2");
    let sh_w_bf16_buf = dev
        .device_buffer_from_slice(&f32_to_bf16_bytes(&sh_w_f32))
        .expect("sh_w");

    // 2. MLX-4bit fused vs unfused for T in {1, 4}
    let (w2_q, w2_s, w2_z) =
        quantize_bf16_mlx_affine(&f32_to_bf16_bytes(&w2_f32), e * d, inter, 4, gs).expect("q w2");
    let (sh_q, sh_s, sh_z) =
        quantize_bf16_mlx_affine(&f32_to_bf16_bytes(&sh_w_f32), d, sh_inter, 4, gs).expect("q sh");
    let w2_q_buf = dev.device_buffer_from_slice(&w2_q).expect("w2_q");
    let w2_s_buf = dev.device_buffer_from_slice(&w2_s).expect("w2_s");
    let w2_z_buf = dev.device_buffer_from_slice(&w2_z).expect("w2_z");
    let sh_q_buf = dev.device_buffer_from_slice(&sh_q).expect("sh_q");
    let sh_s_buf = dev.device_buffer_from_slice(&sh_s).expect("sh_s");
    let sh_z_buf = dev.device_buffer_from_slice(&sh_z).expect("sh_z");

    let sh_qw = tensa_core::QuantWeight {
        w_q: dev.device_buffer_from_slice(&sh_q).expect("qw"),
        scales: dev.device_buffer_from_slice(&sh_s).expect("qs"),
        biases: dev.device_buffer_from_slice(&sh_z).expect("qz"),
        out_dim: d as u32,
        in_dim: sh_inter as u32,
        bits: 4,
        group_size: gs,
    };

    for t in [1usize, 4] {
        let inter_f32 = rng.vec(t * k * inter, 0.3);
        let sh_in_f32 = rng.vec(t * sh_inter, 0.3);
        let hidden_f32 = rng.vec(t * d, 0.4);
        let topk_idx: Vec<u32> = (0..t * k).map(|i| ((i * 3 + 1) % e) as u32).collect();
        let topk_w: Vec<f32> = (0..t * k).map(|i| 0.4 + 0.1 * (i % 3) as f32).collect();

        let inter_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&inter_f32))
            .expect("inter");
        let sh_in_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&sh_in_f32))
            .expect("sh_in");
        let idx_buf = dev
            .device_buffer_from_slice(&u32_bytes(&topk_idx))
            .expect("idx");
        let w_buf = dev
            .device_buffer_from_slice(&f32_bytes(&topk_w))
            .expect("w");

        let fused_p = MoeDownSharedAddParams {
            num_tokens: t as u32,
            top_k: k as u32,
            hidden_dim: d as u32,
            inter_dim: inter as u32,
            num_experts: e as u32,
            group_size: gs,
            shared_inter_dim: sh_inter as u32,
            shared_group_size: gs,
        };
        let moe_p = Relu2MoeParams {
            num_tokens: t as u32,
            top_k: k as u32,
            hidden_dim: d as u32,
            inter_dim: inter as u32,
            num_experts: e as u32,
            group_size: gs,
            pad0: 0,
            outer_denom: 0.0,
        };

        // BF16 fused vs unfused
        let hid_fused = dev
            .alloc_buffer(t * d * 2, Placement::Host)
            .expect("hid_fused");
        let mut hid_fused = hid_fused;
        dev.write_device_slice(&mut hid_fused, &f32_to_bf16_bytes(&hidden_f32))
            .expect("init hid");
        let out_routed_f32 = dev.alloc_buffer(t * d * 4, Placement::Host).expect("out_r");
        let sh_out_bf16 = dev
            .alloc_buffer(t * d * 2, Placement::Host)
            .expect("sh_out");

        let mut enc = dev.begin_batch().expect("bf16 moe");
        let used = moe
            .try_bf16_moe_down_shared_add_bf16(
                &mut enc,
                inter_buf.view(),
                w2_bf16_buf.view(),
                idx_buf.view(),
                w_buf.view(),
                sh_in_buf.view(),
                sh_w_bf16_buf.view(),
                hid_fused.view(),
                fused_p,
            )
            .expect("bf16 fused");
        assert!(used, "bf16_moe_down_shared_add_bf16 must be available");
        moe.bf16_moe_down_combine_f32(
            &mut enc,
            inter_buf.view(),
            w2_bf16_buf.view(),
            idx_buf.view(),
            w_buf.view(),
            out_routed_f32.view(),
            moe_p,
        )
        .expect("bf16 down");
        enc.commit_and_wait().expect("wait bf16");

        let got_fused = read_bf16::<TestBackend>(&hid_fused);
        let routed_ref = read_f32::<TestBackend>(&out_routed_f32);
        // Compute reference shared_down in FP32 from BF16-rounded inputs/weights
        let mut expected = vec![0.0f32; t * d];
        for tok in 0..t {
            for col in 0..d {
                let mut sh_acc = 0.0f32;
                for kk in 0..sh_inter {
                    sh_acc += bf16::from_f32(sh_in_f32[tok * sh_inter + kk]).to_f32()
                        * bf16::from_f32(sh_w_f32[col * sh_inter + kk]).to_f32();
                }
                expected[tok * d + col] = bf16::from_f32(hidden_f32[tok * d + col]).to_f32()
                    + routed_ref[tok * d + col]
                    + sh_acc;
            }
        }
        assert!(
            max_abs_diff(&got_fused, &expected) < 3e-2,
            "BF16 fused post-MoE T={t} mismatch: {}",
            max_abs_diff(&got_fused, &expected)
        );

        // MLX-4bit fused vs unfused
        let mut hid_q4 = dev
            .alloc_buffer(t * d * 2, Placement::Host)
            .expect("hid_q4");
        dev.write_device_slice(&mut hid_q4, &f32_to_bf16_bytes(&hidden_f32))
            .expect("init hid q4");
        let mut enc = dev.begin_batch().expect("q4 moe");
        let used_q4 = moe
            .try_mlx_moe_down_shared_add_4b_bf16(
                &mut enc,
                inter_buf.view(),
                w2_q_buf.view(),
                w2_s_buf.view(),
                w2_z_buf.view(),
                idx_buf.view(),
                w_buf.view(),
                sh_in_buf.view(),
                sh_q_buf.view(),
                sh_s_buf.view(),
                sh_z_buf.view(),
                hid_q4.view(),
                fused_p,
            )
            .expect("mlx4 fused");
        assert!(used_q4, "mlx_moe_down_shared_add_4b_bf16 must be available");
        moe.mlx_moe_down_combine_f32(
            &mut enc,
            4,
            inter_buf.view(),
            w2_q_buf.view(),
            w2_s_buf.view(),
            w2_z_buf.view(),
            idx_buf.view(),
            w_buf.view(),
            out_routed_f32.view(),
            moe_p,
        )
        .expect("mlx4 down");
        quant
            .linear_affine_quantized(
                &mut enc,
                sh_in_buf.view(),
                sh_qw.as_view(),
                sh_out_bf16.view(),
                t as u32,
            )
            .expect("sh q4");
        enc.commit_and_wait().expect("wait q4");

        let got_q4 = read_bf16::<TestBackend>(&hid_q4);
        let r_q4 = read_f32::<TestBackend>(&out_routed_f32);
        let sh_q4 = read_bf16::<TestBackend>(&sh_out_bf16);
        let exp_q4: Vec<f32> = (0..t * d)
            .map(|i| bf16::from_f32(hidden_f32[i]).to_f32() + r_q4[i] + sh_q4[i])
            .collect();
        assert!(
            max_abs_diff(&got_q4, &exp_q4) < 4e-2,
            "MLX4 fused post-MoE T={t} mismatch: {}",
            max_abs_diff(&got_q4, &exp_q4)
        );
    }
}

#[test]
fn marlin_affine_q4_and_q8_repack_and_matmul_parity_across_shapes_and_m() {
    let Some(dev) = try_new_ctx() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("ops lib");
    let quant = SharedQuantOps::from_library(dev.as_ref(), lib.library()).expect("quant ops");

    let mut rng = Rng::new(0x0A41_0004);

    // Aligned and non-multiple K/N shapes, all group sizes {32, 64, 128}, bits {4, 8}, M {1, 16,
    // 64}
    let cases = [
        (128usize, 128usize, 4u32, 64u32),
        (128, 128, 8, 64),
        (192, 70, 4, 32),
        (192, 70, 8, 32),
        (128, 37, 4, 128),
        (256, 131, 8, 128),
    ];

    for (k, n, bits, group_size) in cases {
        let w_f32 = rng.vec(n * k, 0.25);
        let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        let (w_q, scales, biases) =
            quantize_bf16_to_affine_parts(&w_bf16, n, k, bits, group_size).expect("quant parts");
        let repacked = repack_affine_marlin_2d(&w_q, &scales, &biases, n, k, bits, group_size)
            .expect("repack");
        let marlin_gpu =
            MarlinAffineWeight::from_bf16_slice(dev.as_ref(), &w_bf16, n, k, bits, group_size)
                .expect("upload marlin");

        // Reference dequantized FP32 weights from original MLX affine representation
        let s_bf16: Vec<bf16> = scales.iter().map(|&b| bf16::from_bits(b)).collect();
        let b_bf16: Vec<bf16> = biases.iter().map(|&b| bf16::from_bits(b)).collect();
        let w_deq =
            dequantize_mlx_affine_f32(&w_q, &s_bf16, &b_bf16, n, k, bits, group_size).expect("deq");

        for m in [1usize, 16, 64] {
            let x_f32 = rng.vec(m * k, 0.3);
            let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();

            // 1. Reference FP32 matmul against dequantized MLX weights
            let mut ref_out = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += x_bf16[row * k + kk].to_f32() * w_deq[col * k + kk];
                    }
                    ref_out[row * n + col] = acc;
                }
            }

            // 2. CPU Marlin matmul parity
            let cpu_marlin =
                marlin_affine_matmul_cpu(&x_bf16, &repacked, m, n, k, bits).expect("cpu marlin");
            let cpu_diff = max_abs_diff(&cpu_marlin, &ref_out);
            assert!(
                cpu_diff < 5e-3,
                "CPU Marlin mismatch (M={m}, K={k}, N={n}, bits={bits}, gs={group_size}): \
                 diff={cpu_diff}"
            );

            // 3. GPU Marlin matmul parity
            let x_buf = dev
                .device_buffer_from_slice(&f32_to_bf16_bytes(&x_f32))
                .expect("x_buf");
            let y_buf = dev.alloc_buffer(m * n * 2, Placement::Host).expect("y_buf");
            let mut enc = dev.begin_batch().expect("marlin batch");
            quant
                .linear_marlin_affine(
                    &mut enc,
                    x_buf.view(),
                    marlin_gpu.as_view(),
                    y_buf.view(),
                    m as u32,
                )
                .expect("gpu marlin");
            enc.commit_and_wait().expect("wait marlin");

            let gpu_out = read_bf16::<TestBackend>(&y_buf);
            assert!(gpu_out.iter().all(|v| v.is_finite()));
            let gpu_diff = max_abs_diff(&gpu_out, &ref_out);
            let gpu_cos = cosine(&gpu_out, &ref_out);
            assert!(
                gpu_diff < 5e-2 && gpu_cos > 0.999,
                "GPU Marlin mismatch (M={m}, K={k}, N={n}, bits={bits}, gs={group_size}): \
                 diff={gpu_diff}, cos={gpu_cos}"
            );
        }
    }
}
