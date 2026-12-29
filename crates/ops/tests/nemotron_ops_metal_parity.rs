//! Metal GPU parity tests for Phase 1 `tensa-ops` shared kernels (`clade:RFC-160`,
//! `clade:PLAN-122`):
//! - `SharedMamba2Ops` (Conv1d+SiLU, `T=1` SSM step, Chunked SSD `Q=8/128`, `MambaRMSNormGated`)
//! - `SharedMoeRouterOps` (warp-parallel & group-limited Sigmoid + Bias Top-K)
//! - `SharedRelu2MoeOps` (BF16, NVFP4 ungrouped/grouped, MXFP8, MLX-Affine Q4/Q8 ungrouped/grouped)
//! - `SharedNopeAttnOps` (BF16 GQA, Split-KV FlashDecoding, 4-bit Hadamard Rotated KV)
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, Placement, dequantize_mlx_affine_f32,
    dequantize_mxfp8_block32_to_f32, dequantize_nvfp4_block16_to_f32, f32_to_f8e4m3,
    f32_to_fp4_e2m1, f32_to_ue8m0_ceil, quantize_bf16_mlx_affine,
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
    KvHadamardParams, KvRotQuant4bParams, LOGITS_TOPK_CHUNK_SIZE, Mamba2ConvParams,
    Mamba2NormParams, Mamba2SsmParams, MoeFusedRouterParams, MoeSigmoidRouterParams,
    NVFP_MOE_TILE_BYTES, NopeAttnParams, NopeKvAppendParams, Relu2MoeParams, SharedKvRotOps,
    SharedMamba2Ops, SharedMoeRouterOps, SharedNopeAttnOps, SharedNvfpOps, SharedRelu2MoeOps,
    kv_rot_4b_group_size,
};

fn new_test_ctx() -> Arc<TestBackend> {
    #[cfg(feature = "cuda")]
    {
        Arc::new(TestBackend::with_ordinal(0).expect("cuda context"))
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        Arc::new(TestBackend::new().expect("metal context"))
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

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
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
    let raw = buf.to_vec().expect("read_to_vec");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_u32<B: Backend>(buf: &B::Buffer) -> Vec<u32> {
    let raw = buf.to_vec().expect("read_to_vec");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn read_bf16<B: Backend>(buf: &B::Buffer) -> Vec<f32> {
    bf16_bytes_to_f32(&buf.to_vec().expect("read_to_vec"))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn silu(x: f32) -> f32 {
    if x < -80.0 {
        0.0
    } else {
        x / (1.0 + (-x).exp())
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn sigmoid(x: f32) -> f32 {
    if x < -80.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

fn relu2(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

#[test]
fn test_mamba2_conv_step_chunked_ssd_and_gated_norm_metal_parity() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let ops = SharedMamba2Ops::from_library(ctx.as_ref(), lib.library()).expect("mamba2 ops");

    let mut rng = Rng::new(0x1001);
    let t = 29usize;
    let h = 16usize;
    let d_head = 16usize;
    let d_inner = h * d_head;
    let n_groups = 4usize;
    let n_state = 64usize;
    let conv_k = 4usize;
    let conv_dim = d_inner + 2 * n_groups * n_state;
    let in_stride = d_inner + conv_dim + h;
    let chunk_size = 8usize;

    // Quantize inputs to BF16 first so CPU oracle sees identical BF16 inputs.
    let proj_raw = rng.vec(t * in_stride, 0.35);
    let proj_bytes = f32_to_bf16_bytes(&proj_raw);
    let proj = bf16_bytes_to_f32(&proj_bytes);

    let conv_w_bytes = f32_to_bf16_bytes(&rng.vec(conv_dim * conv_k, 0.2));
    let conv_w = bf16_bytes_to_f32(&conv_w_bytes);
    let conv_b_bytes = f32_to_bf16_bytes(&rng.vec(conv_dim, 0.05));
    let conv_b = bf16_bytes_to_f32(&conv_b_bytes);
    let a_log: Vec<f32> = (0..h).map(|i| ((i + 1) as f32 * 0.2).ln()).collect();
    let dt_bias = rng.vec(h, 0.25);
    let d_skip: Vec<f32> = (0..h).map(|_| 0.9 + rng.f32(0.1)).collect();
    let norm_w: Vec<f32> = (0..d_inner).map(|_| 1.0 + rng.f32(0.05)).collect();

    // 1. Run GPU Conv1d + SiLU + Chunked SSD (full T=29) + Grouped RMSNormGated
    let proj_buf = ctx.device_buffer_from_slice(&proj_bytes).expect("proj");
    let prev_conv = ctx
        .alloc_zeroed_buffer((conv_k - 1) * conv_dim * 2, Placement::Host)
        .expect("prev_conv");
    let new_conv = ctx
        .alloc_zeroed_buffer((conv_k - 1) * conv_dim * 2, Placement::Host)
        .expect("new_conv");
    let conv_w_buf = ctx.device_buffer_from_slice(&conv_w_bytes).expect("conv_w");
    let conv_b_buf = ctx.device_buffer_from_slice(&conv_b_bytes).expect("conv_b");
    let x_bc_buf = ctx
        .alloc_zeroed_buffer(t * conv_dim * 2, Placement::Host)
        .expect("x_bc");

    let a_log_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&a_log))
        .expect("a_log");
    let dt_bias_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&dt_bias))
        .expect("dt_bias");
    let d_skip_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&d_skip))
        .expect("d_skip");
    let norm_w_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&norm_w))
        .expect("norm_w");

    let ssm_chunk_buf = ctx
        .alloc_zeroed_buffer(h * d_head * n_state * 4, Placement::Host)
        .expect("ssm_chunk");
    let dt_scratch = ctx
        .alloc_zeroed_buffer(t * h * 4, Placement::Host)
        .expect("dt");
    let acs_scratch = ctx
        .alloc_zeroed_buffer(t * h * 4, Placement::Host)
        .expect("acs");
    let num_chunks = t.div_ceil(chunk_size);
    let chunk_states = ctx
        .alloc_zeroed_buffer(num_chunks * h * d_head * n_state * 4, Placement::Host)
        .expect("chunk_states");
    let y_chunk_buf = ctx
        .alloc_zeroed_buffer(t * d_inner * 4, Placement::Host)
        .expect("y_chunk");
    let norm_out_buf = ctx
        .alloc_zeroed_buffer(t * d_inner * 2, Placement::Host)
        .expect("norm_out");

    let mut batch = ctx.begin_batch().expect("batch");
    ops.conv1d_silu_bf16(
        &mut batch,
        proj_buf.view(),
        prev_conv.view(),
        conv_w_buf.view(),
        Some(conv_b_buf.view()),
        x_bc_buf.view(),
        new_conv.view(),
        Mamba2ConvParams {
            num_tokens: t as u32,
            in_stride: in_stride as u32,
            conv_off: d_inner as u32,
            conv_dim: conv_dim as u32,
            conv_k: conv_k as u32,
            has_bias: 1,
            pad0: 0,
            pad1: 0,
        },
    )
    .expect("conv1d");
    batch.barrier().expect("barrier");
    ops.chunked_ssd_window_f32(
        &mut batch,
        x_bc_buf.view(),
        proj_buf.view(),
        a_log_buf.view(),
        dt_bias_buf.view(),
        d_skip_buf.view(),
        ssm_chunk_buf.view(),
        dt_scratch.view(),
        acs_scratch.view(),
        chunk_states.view(),
        y_chunk_buf.view(),
        Mamba2SsmParams {
            num_tokens: t as u32,
            in_stride: in_stride as u32,
            dt_off: (d_inner + conv_dim) as u32,
            conv_dim: conv_dim as u32,
            num_heads: h as u32,
            d_head: d_head as u32,
            n_state: n_state as u32,
            n_groups: n_groups as u32,
            chunk_size: chunk_size as u32,
            num_chunks: num_chunks as u32,
            dt_min: 0.0,
            dt_max: f32::INFINITY,
        },
    )
    .expect("chunked_ssd");
    batch.barrier().expect("barrier");
    ops.grouped_rmsnorm_gated_bf16(
        &mut batch,
        y_chunk_buf.view(),
        proj_buf.view(),
        norm_w_buf.view(),
        norm_out_buf.view(),
        Mamba2NormParams {
            num_tokens: t as u32,
            in_stride: in_stride as u32,
            d_inner: d_inner as u32,
            n_groups: n_groups as u32,
            eps: 1e-5,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        },
    )
    .expect("grouped_norm");
    batch.commit_and_wait().expect("wait");

    // 2. Compare GPU Chunked SSD against GPU step-by-step `ssm_step_f32`!
    let ssm_step_buf = ctx
        .alloc_zeroed_buffer(h * d_head * n_state * 4, Placement::Host)
        .expect("ssm_step");
    let y_step_one = ctx
        .alloc_zeroed_buffer(d_inner * 4, Placement::Host)
        .expect("y_one");
    let mut y_step_all = Vec::with_capacity(t * d_inner);
    for step in 0..t {
        let mut sb = ctx.begin_batch().expect("step batch");
        ops.ssm_step_f32(
            &mut sb,
            x_bc_buf
                .slice(step * conv_dim * 2, conv_dim * 2)
                .expect("x_bc slice"),
            proj_buf
                .slice(step * in_stride * 2, in_stride * 2)
                .expect("proj slice"),
            a_log_buf.view(),
            dt_bias_buf.view(),
            d_skip_buf.view(),
            ssm_step_buf.view(),
            y_step_one.view(),
            Mamba2SsmParams {
                num_tokens: 1,
                in_stride: in_stride as u32,
                dt_off: (d_inner + conv_dim) as u32,
                conv_dim: conv_dim as u32,
                num_heads: h as u32,
                d_head: d_head as u32,
                n_state: n_state as u32,
                n_groups: n_groups as u32,
                chunk_size: chunk_size as u32,
                num_chunks: 1,
                dt_min: 0.0,
                dt_max: f32::INFINITY,
            },
        )
        .expect("ssm_step");
        sb.commit_and_wait().expect("step wait");
        y_step_all.extend_from_slice(&read_f32::<TestBackend>(&y_step_one));
    }

    let y_chunk = read_f32::<TestBackend>(&y_chunk_buf);
    let ssm_chunk = read_f32::<TestBackend>(&ssm_chunk_buf);
    let ssm_step = read_f32::<TestBackend>(&ssm_step_buf);
    assert!(
        max_abs_diff(&y_chunk, &y_step_all) < 5e-5,
        "GPU Chunked SSD vs GPU ssm_step Y diff: {}",
        max_abs_diff(&y_chunk, &y_step_all)
    );
    assert!(
        max_abs_diff(&ssm_chunk, &ssm_step) < 5e-5,
        "GPU Chunked SSD vs GPU ssm_step state diff: {}",
        max_abs_diff(&ssm_chunk, &ssm_step)
    );

    // 3. Compare against CPU FP32 oracle for Conv1d + SSM + Grouped RMSNormGated!
    let mut cpu_xbc = vec![0.0_f32; t * conv_dim];
    let keep = conv_k - 1;
    for step in 0..t {
        for ch in 0..conv_dim {
            let mut acc = conv_b[ch];
            for tap in 0..conv_k {
                let src = step as isize + tap as isize - keep as isize;
                if src >= 0 {
                    acc = proj[src as usize * in_stride + d_inner + ch]
                        .mul_add(conv_w[ch * conv_k + tap], acc);
                }
            }
            cpu_xbc[step * conv_dim + ch] = bf16::from_f32(silu(acc)).to_f32();
        }
    }
    let gpu_xbc = read_bf16::<TestBackend>(&x_bc_buf);
    assert!(
        max_abs_diff(&cpu_xbc, &gpu_xbc) < 5e-3,
        "conv1d_silu diff: {}",
        max_abs_diff(&cpu_xbc, &gpu_xbc)
    );

    let mut cpu_ssm = vec![0.0_f32; h * d_head * n_state];
    let mut cpu_y = vec![0.0_f32; t * d_inner];
    let h_per_g = h / n_groups;
    for step in 0..t {
        for hi in 0..h {
            let g = hi / h_per_g;
            let dt = softplus(proj[step * in_stride + d_inner + conv_dim + hi] + dt_bias[hi]);
            let da = (dt * (-a_log[hi].exp())).exp();
            let b_off = step * conv_dim + d_inner + g * n_state;
            let c_off = step * conv_dim + d_inner + (n_groups + g) * n_state;
            for p_idx in 0..d_head {
                let x_hp = gpu_xbc[step * conv_dim + hi * d_head + p_idx];
                let sb = (hi * d_head + p_idx) * n_state;
                let mut acc = d_skip[hi] * x_hp;
                for n in 0..n_state {
                    let s = cpu_ssm[sb + n] * da + dt * x_hp * gpu_xbc[b_off + n];
                    cpu_ssm[sb + n] = s;
                    acc = s.mul_add(gpu_xbc[c_off + n], acc);
                }
                cpu_y[step * d_inner + hi * d_head + p_idx] = acc;
            }
        }
    }
    assert!(
        max_abs_diff(&cpu_y, &y_chunk) < 5e-5,
        "CPU vs GPU Chunked SSD Y diff: {}",
        max_abs_diff(&cpu_y, &y_chunk)
    );

    let g_size = d_inner / n_groups;
    let mut cpu_norm = vec![0.0_f32; t * d_inner];
    for step in 0..t {
        for g in 0..n_groups {
            let g0 = g * g_size;
            let mut sq = 0.0_f32;
            for i in 0..g_size {
                let u = y_chunk[step * d_inner + g0 + i] * silu(proj[step * in_stride + g0 + i]);
                cpu_norm[step * d_inner + g0 + i] = u;
                sq = u.mul_add(u, sq);
            }
            let rstd = (sq / (g_size as f32) + 1e-5).sqrt().recip();
            for i in 0..g_size {
                cpu_norm[step * d_inner + g0 + i] =
                    bf16::from_f32(cpu_norm[step * d_inner + g0 + i] * rstd * norm_w[g0 + i])
                        .to_f32();
            }
        }
    }
    let gpu_norm = read_bf16::<TestBackend>(&norm_out_buf);
    assert!(
        max_abs_diff(&cpu_norm, &gpu_norm) <= 0.02,
        "grouped_rmsnorm_gated diff: {}",
        max_abs_diff(&cpu_norm, &gpu_norm)
    );
}

#[test]
fn test_moe_sigmoid_bias_router_warp_and_grouped_metal_parity() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let ops = SharedMoeRouterOps::from_library(ctx.as_ref(), lib.library()).expect("router ops");

    let mut rng = Rng::new(0x2002);
    for (e, k, ng, tkg, scale) in [
        (128usize, 6usize, 1usize, 1usize, 2.5_f32),
        (32, 4, 4, 2, 1.5),
    ] {
        let t = 7usize;
        let logits = rng.vec(t * e, 1.5);
        let bias = rng.vec(e, 0.25);

        let logits_buf = ctx
            .device_buffer_from_slice(&f32_bytes(&logits))
            .expect("logits");
        let bias_buf = ctx
            .device_buffer_from_slice(&f32_bytes(&bias))
            .expect("bias");
        let idx_buf = ctx
            .alloc_zeroed_buffer(t * k * 4, Placement::Host)
            .expect("idx");
        let w_buf = ctx
            .alloc_zeroed_buffer(t * k * 4, Placement::Host)
            .expect("w");

        let mut batch = ctx.begin_batch().expect("batch");
        ops.sigmoid_bias_topk_f32(
            &mut batch,
            logits_buf.view(),
            Some(bias_buf.view()),
            idx_buf.view(),
            w_buf.view(),
            MoeSigmoidRouterParams {
                num_tokens: t as u32,
                num_experts: e as u32,
                top_k: k as u32,
                n_group: ng as u32,
                topk_group: tkg as u32,
                has_bias: 1,
                norm_topk_prob: 1,
                route_scale: scale,
                norm_eps: 1e-20,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )
        .expect("router");
        batch.commit_and_wait().expect("wait");

        let gpu_idx = read_u32::<TestBackend>(&idx_buf);
        let gpu_w = read_f32::<TestBackend>(&w_buf);

        // Exact CPU reference
        let g_size = e / ng;
        for tok in 0..t {
            let scores: Vec<f32> = logits[tok * e..(tok + 1) * e]
                .iter()
                .map(|&v| sigmoid(v))
                .collect();
            let mut choice: Vec<f32> = scores.iter().zip(&bias).map(|(&s, &b)| s + b).collect();
            if ng > 1 && tkg < ng {
                let mut gs: Vec<(usize, f32)> = (0..ng)
                    .map(|g| {
                        let mut v = choice[g * g_size..(g + 1) * g_size].to_vec();
                        v.sort_by(|a, b| b.total_cmp(a));
                        (g, v.iter().take(2).sum())
                    })
                    .collect();
                gs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut ok = vec![false; ng];
                for &(g, _) in gs.iter().take(tkg) {
                    ok[g] = true;
                }
                for (g, &allow) in ok.iter().enumerate() {
                    if !allow {
                        for x in &mut choice[g * g_size..(g + 1) * g_size] {
                            *x = 0.0;
                        }
                    }
                }
            }
            let mut ranked: Vec<(usize, f32)> = choice.into_iter().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let w_sum: f32 = ranked.iter().take(k).map(|&(ei, _)| scores[ei]).sum();
            for j in 0..k {
                assert_eq!(gpu_idx[tok * k + j] as usize, ranked[j].0);
                let exp_w = scores[ranked[j].0] * scale / (w_sum + 1e-20);
                assert!((gpu_w[tok * k + j] - exp_w).abs() < 1e-5);
            }
        }
    }

    // Fused single-dispatch BF16 Linear + Sigmoid-Bias Top-K router parity (Cascade-3 E=128, K=6)
    let d = 256usize;
    let e = 128usize;
    let k = 6usize;
    let scale = 2.5f32;
    let x_bytes = f32_to_bf16_bytes(&rng.vec(d, 0.4));
    let w_bytes = f32_to_bf16_bytes(&rng.vec(e * d, 0.2));
    let bias = rng.vec(e, 0.05);
    let x_f32 = bf16_bytes_to_f32(&x_bytes);
    let w_f32 = bf16_bytes_to_f32(&w_bytes);

    let x_buf = ctx.device_buffer_from_slice(&x_bytes).expect("x");
    let gw_buf = ctx.device_buffer_from_slice(&w_bytes).expect("gw");
    let bias_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&bias))
        .expect("bias");
    let idx_buf = ctx
        .alloc_zeroed_buffer(k * 4, Placement::Host)
        .expect("idx");
    let topw_buf = ctx
        .alloc_zeroed_buffer(k * 4, Placement::Host)
        .expect("topw");

    let mut batch = ctx.begin_batch().expect("batch");
    ops.linear_sigmoid_bias_topk_bf16(
        &mut batch,
        x_buf.view(),
        gw_buf.view(),
        Some(bias_buf.view()),
        idx_buf.view(),
        topw_buf.view(),
        MoeFusedRouterParams {
            num_tokens: 1,
            hidden_dim: d as u32,
            num_experts: e as u32,
            top_k: k as u32,
            n_group: 1,
            topk_group: 1,
            has_bias: 1,
            norm_topk_prob: 1,
            route_scale: scale,
            norm_eps: 1e-20,
            pad0: 0,
            pad1: 0,
        },
    )
    .expect("fused router");
    batch.commit_and_wait().expect("wait");

    let gpu_idx = read_u32::<TestBackend>(&idx_buf);
    let gpu_w = read_f32::<TestBackend>(&topw_buf);
    let mut scores = vec![0.0f32; e];
    let mut choice = vec![0.0f32; e];
    for ei in 0..e {
        let dot: f32 = (0..d).map(|j| x_f32[j] * w_f32[ei * d + j]).sum();
        let s = sigmoid(dot);
        scores[ei] = s;
        choice[ei] = s + bias[ei];
    }
    let mut ranked: Vec<(usize, f32)> = choice.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let w_sum: f32 = ranked.iter().take(k).map(|&(ei, _)| scores[ei]).sum();
    for j in 0..k {
        assert_eq!(gpu_idx[j] as usize, ranked[j].0);
        let exp_w = scores[ranked[j].0] * scale / (w_sum + 1e-20);
        assert!(
            (gpu_w[j] - exp_w).abs() < 1e-4,
            "fused router weight mismatch at k={j}: gpu={} vs ref={exp_w}",
            gpu_w[j]
        );
    }
}

#[test]
fn test_relu2_moe_bf16_nvfp4_mxfp8_and_mlx_q4_q8_metal_parity() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let nvfp_ops = SharedNvfpOps::from_library(ctx.as_ref(), lib.library()).expect("nvfp ops");
    let moe_ops =
        SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("relu2 moe ops");

    let mut rng = Rng::new(0x3003);
    let t = 5usize;
    let e = 8usize;
    let k = 2usize;
    let d = 128usize;
    let inter = 64usize;
    let gs = 64usize;

    let x_bytes = f32_to_bf16_bytes(&rng.vec(t * d, 0.3));
    let x = bf16_bytes_to_f32(&x_bytes);
    let mut topk_idx = Vec::with_capacity(t * k);
    let mut topk_w = Vec::with_capacity(t * k);
    for tok in 0..t {
        topk_idx.push(((tok * 3) % e) as u32);
        topk_idx.push(((tok * 3 + 1) % e) as u32);
        topk_w.push(1.4);
        topk_w.push(1.1);
    }

    let x_buf = ctx.device_buffer_from_slice(&x_bytes).expect("x");
    let idx_buf = ctx
        .device_buffer_from_slice(&u32_bytes(&topk_idx))
        .expect("idx");
    let w_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&topk_w))
        .expect("w");
    let inter_buf = ctx
        .alloc_zeroed_buffer(t * k * inter * 2, Placement::Host)
        .expect("inter");
    let out_buf = ctx
        .alloc_zeroed_buffer(t * d * 4, Placement::Host)
        .expect("out");
    let tiles_buf = ctx
        .alloc_zeroed_buffer(t * k * NVFP_MOE_TILE_BYTES, Placement::Host)
        .expect("tiles");
    let tile_cnt_buf = ctx
        .alloc_zeroed_buffer(12, Placement::Host)
        .expect("tile_cnt");
    let partial_buf = ctx
        .alloc_zeroed_buffer(t * k * d * 4, Placement::Host)
        .expect("partial");

    let cpu_moe = |w1_deq: &[f32], w2_deq: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0_f32; t * d];
        for tok in 0..t {
            for j in 0..k {
                let ei = topk_idx[tok * k + j] as usize;
                let rw = topk_w[tok * k + j];
                let mut h_vec = vec![0.0_f32; inter];
                for r in 0..inter {
                    let mut acc = 0.0_f32;
                    for c in 0..d {
                        acc = x[tok * d + c].mul_add(w1_deq[(ei * inter + r) * d + c], acc);
                    }
                    h_vec[r] = bf16::from_f32(relu2(acc)).to_f32();
                }
                for r in 0..d {
                    let mut acc = 0.0_f32;
                    for c in 0..inter {
                        acc = h_vec[c].mul_add(w2_deq[(ei * d + r) * inter + c], acc);
                    }
                    out[tok * d + r] = rw.mul_add(acc, out[tok * d + r]);
                }
            }
        }
        out
    };

    let p = Relu2MoeParams {
        num_tokens: t as u32,
        top_k: k as u32,
        hidden_dim: d as u32,
        inter_dim: inter as u32,
        num_experts: e as u32,
        group_size: gs as u32,
        outer_denom: 1.0,
        pad0: 0,
    };

    // 1. BF16
    let w1_bf16_bytes = f32_to_bf16_bytes(&rng.vec(e * inter * d, 0.15));
    let w2_bf16_bytes = f32_to_bf16_bytes(&rng.vec(e * d * inter, 0.15));
    let w1_b = ctx.device_buffer_from_slice(&w1_bf16_bytes).expect("w1");
    let w2_b = ctx.device_buffer_from_slice(&w2_bf16_bytes).expect("w2");
    let mut b = ctx.begin_batch().expect("b");
    moe_ops
        .bf16_moe_forward_f32(
            &mut b,
            x_buf.view(),
            w1_b.view(),
            w2_b.view(),
            idx_buf.view(),
            w_buf.view(),
            inter_buf.view(),
            out_buf.view(),
            p,
        )
        .expect("bf16 moe");
    b.commit_and_wait().expect("wait");
    let exp_bf16 = cpu_moe(
        &bf16_bytes_to_f32(&w1_bf16_bytes),
        &bf16_bytes_to_f32(&w2_bf16_bytes),
    );
    assert!(max_abs_diff(&exp_bf16, &read_f32::<TestBackend>(&out_buf)) < 2e-3);

    // 2. MLX-Affine Q4 (ungrouped + grouped) and Q8
    for bits in [4u32, 8u32] {
        let (q1, s1, z1) =
            quantize_bf16_mlx_affine(&w1_bf16_bytes, e * inter, d, bits, gs as u32).expect("q1");
        let (q2, s2, z2) =
            quantize_bf16_mlx_affine(&w2_bf16_bytes, e * d, inter, bits, gs as u32).expect("q2");
        let w1_deq =
            dequantize_mlx_affine_f32(&q1, &s1, &z1, e * inter, d, bits, gs as u32).expect("deq1");
        let w2_deq =
            dequantize_mlx_affine_f32(&q2, &s2, &z2, e * d, inter, bits, gs as u32).expect("deq2");
        let exp_q = cpu_moe(&w1_deq, &w2_deq);

        let q1_b = ctx.device_buffer_from_slice(&q1).expect("q1b");
        let s1_b = ctx.device_buffer_from_slice(&s1).expect("s1b");
        let z1_b = ctx.device_buffer_from_slice(&z1).expect("z1b");
        let q2_b = ctx.device_buffer_from_slice(&q2).expect("q2b");
        let s2_b = ctx.device_buffer_from_slice(&s2).expect("s2b");
        let z2_b = ctx.device_buffer_from_slice(&z2).expect("z2b");

        // Ungrouped
        let mut b = ctx.begin_batch().expect("b");
        moe_ops
            .mlx_moe_relu2_forward_f32(
                &mut b,
                bits,
                x_buf.view(),
                q1_b.view(),
                s1_b.view(),
                z1_b.view(),
                q2_b.view(),
                s2_b.view(),
                z2_b.view(),
                idx_buf.view(),
                w_buf.view(),
                inter_buf.view(),
                out_buf.view(),
                None,
                p,
            )
            .expect("mlx moe");
        b.commit_and_wait().expect("wait");
        assert!(
            max_abs_diff(&exp_q, &read_f32::<TestBackend>(&out_buf)) < 2e-3,
            "mlx {bits}b ungrouped diff: {}",
            max_abs_diff(&exp_q, &read_f32::<TestBackend>(&out_buf))
        );

        // Grouped (4-bit)
        if bits == 4 {
            let mut b = ctx.begin_batch().expect("b");
            moe_ops
                .mlx_moe_relu2_forward_f32(
                    &mut b,
                    4,
                    x_buf.view(),
                    q1_b.view(),
                    s1_b.view(),
                    z1_b.view(),
                    q2_b.view(),
                    s2_b.view(),
                    z2_b.view(),
                    idx_buf.view(),
                    w_buf.view(),
                    inter_buf.view(),
                    out_buf.view(),
                    Some((tiles_buf.view(), tile_cnt_buf.view(), partial_buf.view())),
                    p,
                )
                .expect("mlx grouped moe");
            b.commit_and_wait().expect("wait");
            assert!(
                max_abs_diff(&exp_q, &read_f32::<TestBackend>(&out_buf)) < 2e-3,
                "mlx 4b grouped diff: {}",
                max_abs_diff(&exp_q, &read_f32::<TestBackend>(&out_buf))
            );
        }
    }

    // 3. NVFP4 (ungrouped + grouped, ModelOpt outer_denom = 1.0)
    let make_nvfp4 =
        |rows: usize, cols: usize, r: &mut Rng| -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
            let mut pk = vec![0u8; rows * (cols / 2)];
            let mut sc = vec![0u8; rows * (cols / 16)];
            let amax = vec![0.125_f32; e];
            let rows_per_e = rows / e;
            let mut deq = Vec::with_capacity(rows * cols);
            for ei in 0..e {
                for lr in 0..rows_per_e {
                    let row = ei * rows_per_e + lr;
                    for blk in 0..(cols / 16) {
                        let s_byte = f32_to_f8e4m3(0.5 + (blk % 3) as f32 * 0.25);
                        sc[row * (cols / 16) + blk] = s_byte;
                        for p2 in 0..8 {
                            let c0 = f32_to_fp4_e2m1(r.f32(3.0));
                            let c1 = f32_to_fp4_e2m1(r.f32(3.0));
                            pk[row * (cols / 2) + blk * 8 + p2] = (c0 & 0xF) | ((c1 & 0xF) << 4);
                        }
                    }
                }
                let e_pk = &pk[ei * rows_per_e * (cols / 2)..(ei + 1) * rows_per_e * (cols / 2)];
                let e_sc = &sc[ei * rows_per_e * (cols / 16)..(ei + 1) * rows_per_e * (cols / 16)];
                deq.extend_from_slice(
                    &dequantize_nvfp4_block16_to_f32(e_pk, e_sc, amax[ei], rows_per_e, cols)
                        .expect("deq nvfp4"),
                );
            }
            (pk, sc, amax, deq)
        };
    let (n1_pk, n1_sc, n1_am, n1_deq) = make_nvfp4(e * inter, d, &mut rng);
    let (n2_pk, n2_sc, n2_am, n2_deq) = make_nvfp4(e * d, inter, &mut rng);
    let exp_nvfp4 = cpu_moe(&n1_deq, &n2_deq);

    let n1_pk_b = ctx.device_buffer_from_slice(&n1_pk).expect("n1pk");
    let n1_sc_b = ctx.device_buffer_from_slice(&n1_sc).expect("n1sc");
    let n1_am_b = ctx
        .device_buffer_from_slice(&f32_bytes(&n1_am))
        .expect("n1am");
    let n2_pk_b = ctx.device_buffer_from_slice(&n2_pk).expect("n2pk");
    let n2_sc_b = ctx.device_buffer_from_slice(&n2_sc).expect("n2sc");
    let n2_am_b = ctx
        .device_buffer_from_slice(&f32_bytes(&n2_am))
        .expect("n2am");

    for grouped in [false, true] {
        let mut b = ctx.begin_batch().expect("b");
        moe_ops
            .nvfp4_moe_relu2_forward_f32(
                &mut b,
                &nvfp_ops,
                x_buf.view(),
                n1_pk_b.view(),
                n1_sc_b.view(),
                n1_am_b.view(),
                n2_pk_b.view(),
                n2_sc_b.view(),
                n2_am_b.view(),
                idx_buf.view(),
                w_buf.view(),
                inter_buf.view(),
                out_buf.view(),
                grouped.then(|| (tiles_buf.view(), tile_cnt_buf.view(), partial_buf.view())),
                p,
            )
            .expect("nvfp4 moe");
        b.commit_and_wait().expect("wait");
        assert!(
            max_abs_diff(&exp_nvfp4, &read_f32::<TestBackend>(&out_buf)) < 3e-3,
            "nvfp4 grouped={grouped} diff: {}",
            max_abs_diff(&exp_nvfp4, &read_f32::<TestBackend>(&out_buf))
        );
    }

    // 4. MXFP8
    let make_mxfp8 = |rows: usize, cols: usize, r: &mut Rng| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let mut w = vec![0u8; rows * cols];
        let mut sc = vec![0u8; rows * (cols / 32)];
        for s in &mut sc {
            *s = f32_to_ue8m0_ceil(0.25);
        }
        for wb in &mut w {
            *wb = f32_to_f8e4m3(r.f32(1.5));
        }
        let deq = dequantize_mxfp8_block32_to_f32(&w, &sc, rows, cols).expect("deq mxfp8");
        (w, sc, deq)
    };
    let (m1_w, m1_s, m1_deq) = make_mxfp8(e * inter, d, &mut rng);
    let (m2_w, m2_s, m2_deq) = make_mxfp8(e * d, inter, &mut rng);
    let exp_mxfp8 = cpu_moe(&m1_deq, &m2_deq);
    let m1_wb = ctx.device_buffer_from_slice(&m1_w).expect("m1w");
    let m1_sb = ctx.device_buffer_from_slice(&m1_s).expect("m1s");
    let m2_wb = ctx.device_buffer_from_slice(&m2_w).expect("m2w");
    let m2_sb = ctx.device_buffer_from_slice(&m2_s).expect("m2s");

    let mut b = ctx.begin_batch().expect("b");
    moe_ops
        .mxfp8_moe_relu2_forward_f32(
            &mut b,
            &nvfp_ops,
            x_buf.view(),
            m1_wb.view(),
            m1_sb.view(),
            m2_wb.view(),
            m2_sb.view(),
            idx_buf.view(),
            w_buf.view(),
            inter_buf.view(),
            out_buf.view(),
            p,
        )
        .expect("mxfp8 moe");
    b.commit_and_wait().expect("wait");
    assert!(
        max_abs_diff(&exp_mxfp8, &read_f32::<TestBackend>(&out_buf)) < 3e-3,
        "mxfp8 diff: {}",
        max_abs_diff(&exp_mxfp8, &read_f32::<TestBackend>(&out_buf))
    );
}

#[test]
fn test_nope_gqa_bf16_splitkv_and_rotq4_metal_parity() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let attn = SharedNopeAttnOps::<TestBackend>::from_library(lib.library()).expect("nope attn");
    let kv_rot = SharedKvRotOps::from_library(ctx.as_ref(), lib.library()).expect("kv rot");

    let mut rng = Rng::new(0x4004);
    let h_q = 32usize;
    let h_kv = 2usize;
    let hd = 128usize;
    let cap = 64usize;
    let t1 = 19usize;
    let t2 = 1usize;
    let scale = (hd as f32).sqrt().recip();

    let q1_bytes = f32_to_bf16_bytes(&rng.vec(t1 * h_q * hd, 0.35));
    let k1_bytes = f32_to_bf16_bytes(&rng.vec(t1 * h_kv * hd, 0.35));
    let v1_bytes = f32_to_bf16_bytes(&rng.vec(t1 * h_kv * hd, 0.35));
    let q2_bytes = f32_to_bf16_bytes(&rng.vec(t2 * h_q * hd, 0.35));
    let k2_bytes = f32_to_bf16_bytes(&rng.vec(t2 * h_kv * hd, 0.35));
    let v2_bytes = f32_to_bf16_bytes(&rng.vec(t2 * h_kv * hd, 0.35));

    let q1_b = ctx.device_buffer_from_slice(&q1_bytes).expect("q1");
    let k1_b = ctx.device_buffer_from_slice(&k1_bytes).expect("k1");
    let v1_b = ctx.device_buffer_from_slice(&v1_bytes).expect("v1");
    let q2_b = ctx.device_buffer_from_slice(&q2_bytes).expect("q2");
    let k2_b = ctx.device_buffer_from_slice(&k2_bytes).expect("k2");
    let v2_b = ctx.device_buffer_from_slice(&v2_bytes).expect("v2");

    let k_cache = ctx
        .alloc_zeroed_buffer(cap * h_kv * hd * 2, Placement::Host)
        .expect("kc");
    let v_cache = ctx
        .alloc_zeroed_buffer(cap * h_kv * hd * 2, Placement::Host)
        .expect("vc");
    let out1_b = ctx
        .alloc_zeroed_buffer(t1 * h_q * hd * 2, Placement::Host)
        .expect("o1");
    let out2_b = ctx
        .alloc_zeroed_buffer(t2 * h_q * hd * 2, Placement::Host)
        .expect("o2");
    let out2_split_b = ctx
        .alloc_zeroed_buffer(t2 * h_q * hd * 2, Placement::Host)
        .expect("o2s");

    let splits = 4usize;
    let partial_o = ctx
        .alloc_zeroed_buffer(h_q * splits * hd * 4, Placement::Host)
        .expect("po");
    let partial_lse = ctx
        .alloc_zeroed_buffer(h_q * splits * 2 * 4, Placement::Host)
        .expect("pl");

    let mut b = ctx.begin_batch().expect("b");
    attn.kv_append_bf16(
        &mut b,
        k1_b.view(),
        v1_b.view(),
        k_cache.view(),
        v_cache.view(),
        NopeKvAppendParams {
            num_tokens: t1 as u32,
            n_kv_heads: h_kv as u32,
            head_dim: hd as u32,
            start_pos: 0,
            capacity: cap as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        },
    )
    .expect("append1");
    b.barrier().expect("bar");
    attn.gqa_attn_bf16(
        &mut b,
        q1_b.view(),
        k_cache.view(),
        v_cache.view(),
        out1_b.view(),
        NopeAttnParams {
            q_len: t1 as u32,
            kv_len: t1 as u32,
            start_pos: 0,
            n_heads: h_q as u32,
            n_kv_heads: h_kv as u32,
            head_dim: hd as u32,
            num_splits: 1,
            group_size: 32,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        },
    )
    .expect("attn1");
    b.barrier().expect("bar");
    attn.kv_append_bf16(
        &mut b,
        k2_b.view(),
        v2_b.view(),
        k_cache.view(),
        v_cache.view(),
        NopeKvAppendParams {
            num_tokens: t2 as u32,
            n_kv_heads: h_kv as u32,
            head_dim: hd as u32,
            start_pos: t1 as u32,
            capacity: cap as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        },
    )
    .expect("append2");
    b.barrier().expect("bar");
    let dec_p = NopeAttnParams {
        q_len: 1,
        kv_len: (t1 + t2) as u32,
        start_pos: t1 as u32,
        n_heads: h_q as u32,
        n_kv_heads: h_kv as u32,
        head_dim: hd as u32,
        num_splits: splits as u32,
        group_size: 32,
        scale,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    attn.gqa_attn_bf16(
        &mut b,
        q2_b.view(),
        k_cache.view(),
        v_cache.view(),
        out2_b.view(),
        dec_p,
    )
    .expect("attn2");
    attn.gqa_decode_splitkv_bf16(
        &mut b,
        q2_b.view(),
        k_cache.view(),
        v_cache.view(),
        partial_o.view(),
        partial_lse.view(),
        out2_split_b.view(),
        dec_p,
    )
    .expect("splitkv2");
    b.commit_and_wait().expect("wait");

    let gpu_o2 = read_bf16::<TestBackend>(&out2_b);
    let gpu_o2_split = read_bf16::<TestBackend>(&out2_split_b);
    assert!(
        max_abs_diff(&gpu_o2, &gpu_o2_split) < 2e-3,
        "split-KV vs direct decode diff: {}",
        max_abs_diff(&gpu_o2, &gpu_o2_split)
    );

    // Verify RotQ4 KV pipeline end-to-end against BF16 output
    let gs = kv_rot_4b_group_size(hd);
    let n_grps = hd / gs;
    let k_pk = ctx
        .alloc_zeroed_buffer(cap * h_kv * (hd / 2), Placement::Host)
        .expect("kpk");
    let k_mt = ctx
        .alloc_zeroed_buffer(cap * h_kv * n_grps * 4, Placement::Host)
        .expect("kmt");
    let v_pk = ctx
        .alloc_zeroed_buffer(cap * h_kv * (hd / 2), Placement::Host)
        .expect("vpk");
    let v_mt = ctx
        .alloc_zeroed_buffer(cap * h_kv * n_grps * 4, Placement::Host)
        .expect("vmt");
    let q2_rot = ctx
        .alloc_zeroed_buffer(h_q * hd * 2, Placement::Host)
        .expect("q2r");
    let o2_rot = ctx
        .alloc_zeroed_buffer(h_q * hd * 2, Placement::Host)
        .expect("o2r");

    let mut b = ctx.begin_batch().expect("b");
    let q_p1 = KvRotQuant4bParams {
        num_tokens: t1 as u32,
        n_kv_heads: h_kv as u32,
        head_dim: hd as u32,
        group_size: gs as u32,
        start_pos: 0,
        capacity: cap as u32,
        page_size: 0,
        num_pages: 0,
    };
    kv_rot
        .rot_quant_4b_bf16(&mut b, k1_b.view(), None, k_pk.view(), k_mt.view(), q_p1)
        .expect("rk1");
    kv_rot
        .rot_quant_4b_bf16(&mut b, v1_b.view(), None, v_pk.view(), v_mt.view(), q_p1)
        .expect("rv1");
    let q_p2 = KvRotQuant4bParams {
        num_tokens: 1,
        start_pos: t1 as u32,
        ..q_p1
    };
    kv_rot
        .rot_quant_4b_bf16(&mut b, k2_b.view(), None, k_pk.view(), k_mt.view(), q_p2)
        .expect("rk2");
    kv_rot
        .rot_quant_4b_bf16(&mut b, v2_b.view(), None, v_pk.view(), v_mt.view(), q_p2)
        .expect("rv2");
    kv_rot
        .hadamard_rot_bf16(
            &mut b,
            q2_b.view(),
            q2_rot.view(),
            KvHadamardParams {
                num_rows: h_q as u32,
                head_dim: hd as u32,
                pad0: 0,
                pad1: 0,
            },
        )
        .expect("rotq");
    b.barrier().expect("bar");
    attn.gqa_decode_splitkv_rotq4_bf16(
        &mut b,
        q2_rot.view(),
        k_pk.view(),
        k_mt.view(),
        v_pk.view(),
        v_mt.view(),
        partial_o.view(),
        partial_lse.view(),
        o2_rot.view(),
        dec_p,
    )
    .expect("rotq4 splitkv");
    b.barrier().expect("bar");
    kv_rot
        .hadamard_rot_bf16(
            &mut b,
            o2_rot.view(),
            o2_rot.view(),
            KvHadamardParams {
                num_rows: h_q as u32,
                head_dim: hd as u32,
                pad0: 0,
                pad1: 0,
            },
        )
        .expect("unroto");
    b.commit_and_wait().expect("wait");

    let gpu_o2_rot = read_bf16::<TestBackend>(&o2_rot);
    let rot_diff = max_abs_diff(&gpu_o2, &gpu_o2_rot);
    assert!(rot_diff < 0.04, "RotQ4 split-KV diff too large: {rot_diff}");
}

#[test]
fn test_cascade3_fast_paths_metal_parity() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let attn = SharedNopeAttnOps::<TestBackend>::from_library(lib.library()).expect("attn");
    let kv_rot = SharedKvRotOps::from_library(ctx.as_ref(), lib.library()).expect("kv_rot");
    let mamba = SharedMamba2Ops::from_library(ctx.as_ref(), lib.library()).expect("mamba");
    let moe = SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("moe");

    let mut rng = Rng::new(0x5005);

    // 1. Exact Cascade-3 NoPE GQA fast path: head_dim = 128, n_heads = 32, n_kv_heads = 2 (gqa =
    //    16)
    let h_q = 32usize;
    let h_kv = 2usize;
    let hd = 128usize;
    let ql = 12usize;
    let kvl = 40usize;
    let start_pos = kvl - ql;
    let q_bytes = f32_to_bf16_bytes(&rng.vec(ql * h_q * hd, 0.3));
    let k_bytes = f32_to_bf16_bytes(&rng.vec(kvl * h_kv * hd, 0.3));
    let v_bytes = f32_to_bf16_bytes(&rng.vec(kvl * h_kv * hd, 0.3));
    let q_h = bf16_bytes_to_f32(&q_bytes);
    let k_h = bf16_bytes_to_f32(&k_bytes);
    let v_h = bf16_bytes_to_f32(&v_bytes);
    let q_b = ctx.device_buffer_from_slice(&q_bytes).expect("q");
    let k_b = ctx.device_buffer_from_slice(&k_bytes).expect("k");
    let v_b = ctx.device_buffer_from_slice(&v_bytes).expect("v");
    let out_b = ctx
        .alloc_zeroed_buffer(ql * h_q * hd * 2, Placement::Host)
        .expect("out");
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let attn_p = NopeAttnParams {
        q_len: ql as u32,
        kv_len: kvl as u32,
        start_pos: start_pos as u32,
        n_heads: h_q as u32,
        n_kv_heads: h_kv as u32,
        head_dim: hd as u32,
        num_splits: 1,
        group_size: 32,
        scale,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let mut b = ctx.begin_batch().expect("b");
    attn.gqa_attn_bf16(
        &mut b,
        q_b.view(),
        k_b.view(),
        v_b.view(),
        out_b.view(),
        attn_p,
    )
    .expect("attn128");
    b.commit_and_wait().expect("wait");
    let gpu_o = read_bf16::<TestBackend>(&out_b);

    let mut cpu_o = vec![0.0_f32; ql * h_q * hd];
    let gqa = h_q / h_kv;
    for qi in 0..ql {
        let max_k = (start_pos + qi + 1).min(kvl);
        for h in 0..h_q {
            let kvh = h / gqa;
            let q_off = (qi * h_q + h) * hd;
            let mut scores = vec![0.0_f32; max_k];
            let mut m = f32::NEG_INFINITY;
            for (ki, sc) in scores.iter_mut().enumerate() {
                let k_off = (ki * h_kv + kvh) * hd;
                let mut dot = 0.0_f32;
                for d in 0..hd {
                    dot += q_h[q_off + d] * k_h[k_off + d];
                }
                *sc = dot * scale;
                m = m.max(*sc);
            }
            let mut l = 0.0_f32;
            for sc in &mut scores {
                *sc = (*sc - m).exp();
                l += *sc;
            }
            for d in 0..hd {
                let mut acc = 0.0_f32;
                for (ki, &w) in scores.iter().enumerate() {
                    acc += w * v_h[(ki * h_kv + kvh) * hd + d];
                }
                cpu_o[q_off + d] = acc / l;
            }
        }
    }
    let attn_diff = max_abs_diff(&cpu_o, &gpu_o);
    assert!(
        attn_diff < 5e-3,
        "head_dim=128 gqa=16 BF16 FlashAttn diff: {attn_diff}"
    );

    // RotQ4 prefill at head_dim=128 gqa=16
    let gs = kv_rot_4b_group_size(hd);
    let n_grps = hd / gs;
    let k_pk = ctx
        .alloc_zeroed_buffer(kvl * h_kv * (hd / 2), Placement::Host)
        .expect("kpk");
    let k_mt = ctx
        .alloc_zeroed_buffer(kvl * h_kv * n_grps * 4, Placement::Host)
        .expect("kmt");
    let v_pk = ctx
        .alloc_zeroed_buffer(kvl * h_kv * (hd / 2), Placement::Host)
        .expect("vpk");
    let v_mt = ctx
        .alloc_zeroed_buffer(kvl * h_kv * n_grps * 4, Placement::Host)
        .expect("vmt");
    let q_rot = ctx
        .alloc_zeroed_buffer(ql * h_q * hd * 2, Placement::Host)
        .expect("qrot");
    let o_rot = ctx
        .alloc_zeroed_buffer(ql * h_q * hd * 2, Placement::Host)
        .expect("orot");
    let mut b = ctx.begin_batch().expect("b");
    let qp = KvRotQuant4bParams {
        num_tokens: kvl as u32,
        n_kv_heads: h_kv as u32,
        head_dim: hd as u32,
        group_size: gs as u32,
        start_pos: 0,
        capacity: kvl as u32,
        page_size: 0,
        num_pages: 0,
    };
    kv_rot
        .rot_quant_4b_bf16(&mut b, k_b.view(), None, k_pk.view(), k_mt.view(), qp)
        .expect("rk");
    kv_rot
        .rot_quant_4b_bf16(&mut b, v_b.view(), None, v_pk.view(), v_mt.view(), qp)
        .expect("rv");
    let hp = KvHadamardParams {
        num_rows: (ql * h_q) as u32,
        head_dim: hd as u32,
        pad0: 0,
        pad1: 0,
    };
    kv_rot
        .hadamard_rot_bf16(&mut b, q_b.view(), q_rot.view(), hp)
        .expect("hq");
    b.barrier().expect("bar");
    attn.gqa_attn_rotq4_bf16(
        &mut b,
        q_rot.view(),
        k_pk.view(),
        k_mt.view(),
        v_pk.view(),
        v_mt.view(),
        o_rot.view(),
        attn_p,
    )
    .expect("rot128");
    b.barrier().expect("bar");
    kv_rot
        .hadamard_rot_bf16(&mut b, o_rot.view(), o_rot.view(), hp)
        .expect("ho");
    b.commit_and_wait().expect("wait");
    let rot_o = read_bf16::<TestBackend>(&o_rot);
    let rot_diff = max_abs_diff(&cpu_o, &rot_o);
    assert!(
        rot_diff < 0.05,
        "head_dim=128 gqa=16 RotQ4 FlashAttn diff: {rot_diff}"
    );

    // 2. Exact Cascade-3 Mamba-2 fast path: d_head = 64, n_state = 128, 4-token BI=4 SSD vs step
    let t = 27usize;
    let mh = 8usize;
    let dh = 64usize;
    let ns = 128usize;
    let ng = 2usize;
    let q_sz = 16usize;
    let d_in = mh * dh;
    let c_dim = d_in + 2 * ng * ns;
    let in_st = d_in + c_dim + mh;
    let xbc_b = ctx
        .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(t * c_dim, 0.2)))
        .expect("xbc");
    let proj_b = ctx
        .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(t * in_st, 0.2)))
        .expect("proj");
    let a_b = ctx
        .device_buffer_from_slice(&f32_bytes(&rng.vec(mh, 0.4)))
        .expect("a");
    let dtb_b = ctx
        .device_buffer_from_slice(&f32_bytes(&rng.vec(mh, 0.2)))
        .expect("dtb");
    let dsk_b = ctx
        .device_buffer_from_slice(&f32_bytes(&rng.vec(mh, 0.5)))
        .expect("dsk");
    let ssm_chunk = ctx
        .alloc_zeroed_buffer(mh * dh * ns * 4, Placement::Host)
        .expect("st");
    let dt_s = ctx
        .alloc_zeroed_buffer(t * mh * 4, Placement::Host)
        .expect("dts");
    let acs_s = ctx
        .alloc_zeroed_buffer(t * mh * 4, Placement::Host)
        .expect("acss");
    let cs_s = ctx
        .alloc_zeroed_buffer(t.div_ceil(q_sz) * mh * dh * ns * 4, Placement::Host)
        .expect("css");
    let y_chunk = ctx
        .alloc_zeroed_buffer(t * d_in * 4, Placement::Host)
        .expect("ych");
    let mut b = ctx.begin_batch().expect("b");
    mamba
        .chunked_ssd_window_f32(
            &mut b,
            xbc_b.view(),
            proj_b.view(),
            a_b.view(),
            dtb_b.view(),
            dsk_b.view(),
            ssm_chunk.view(),
            dt_s.view(),
            acs_s.view(),
            cs_s.view(),
            y_chunk.view(),
            Mamba2SsmParams {
                num_tokens: t as u32,
                in_stride: in_st as u32,
                dt_off: (d_in + c_dim) as u32,
                conv_dim: c_dim as u32,
                num_heads: mh as u32,
                d_head: dh as u32,
                n_state: ns as u32,
                n_groups: ng as u32,
                chunk_size: q_sz as u32,
                num_chunks: t.div_ceil(q_sz) as u32,
                dt_min: 0.0,
                dt_max: f32::INFINITY,
            },
        )
        .expect("ssd128");
    b.commit_and_wait().expect("wait");

    let ssm_step = ctx
        .alloc_zeroed_buffer(mh * dh * ns * 4, Placement::Host)
        .expect("sts");
    let y_one = ctx
        .alloc_zeroed_buffer(d_in * 4, Placement::Host)
        .expect("yo");
    let mut y_step_all = Vec::with_capacity(t * d_in);
    for step in 0..t {
        let mut sb = ctx.begin_batch().expect("sb");
        mamba
            .ssm_step_f32(
                &mut sb,
                xbc_b.slice(step * c_dim * 2, c_dim * 2).expect("s"),
                proj_b.slice(step * in_st * 2, in_st * 2).expect("s"),
                a_b.view(),
                dtb_b.view(),
                dsk_b.view(),
                ssm_step.view(),
                y_one.view(),
                Mamba2SsmParams {
                    num_tokens: 1,
                    in_stride: in_st as u32,
                    dt_off: (d_in + c_dim) as u32,
                    conv_dim: c_dim as u32,
                    num_heads: mh as u32,
                    d_head: dh as u32,
                    n_state: ns as u32,
                    n_groups: ng as u32,
                    chunk_size: q_sz as u32,
                    num_chunks: 1,
                    dt_min: 0.0,
                    dt_max: f32::INFINITY,
                },
            )
            .expect("step");
        sb.commit_and_wait().expect("w");
        y_step_all.extend_from_slice(&read_f32::<TestBackend>(&y_one));
    }
    let y_ch_h = read_f32::<TestBackend>(&y_chunk);
    let ssd_diff = max_abs_diff(&y_ch_h, &y_step_all);
    assert!(
        ssd_diff < 5e-4,
        "d_head=64 n_state=128 SSD diff: {ssd_diff}"
    );

    // 3. BK=64 32-token NAX + top_k=6 full-warp decode + add_f32_bf16_to_bf16 parity
    let mt = 14usize;
    let d = 128usize;
    let inter = 128usize;
    let e = 8usize;
    let k = 6usize;
    let mgs = 64usize;
    let pairs = mt * k;
    let x_bytes = f32_to_bf16_bytes(&rng.vec(mt * d, 0.3));
    let x_m = bf16_bytes_to_f32(&x_bytes);
    let w1_bytes = f32_to_bf16_bytes(&rng.vec(e * inter * d, 0.2));
    let w2_bytes = f32_to_bf16_bytes(&rng.vec(e * d * inter, 0.2));
    let (w1q, s1, z1) =
        quantize_bf16_mlx_affine(&w1_bytes, e * inter, d, 4, mgs as u32).expect("q1");
    let (w2q, s2, z2) =
        quantize_bf16_mlx_affine(&w2_bytes, e * d, inter, 4, mgs as u32).expect("q2");
    let w1_dq = dequantize_mlx_affine_f32(&w1q, &s1, &z1, e * inter, d, 4, mgs as u32).expect("d1");
    let w2_dq = dequantize_mlx_affine_f32(&w2q, &s2, &z2, e * d, inter, 4, mgs as u32).expect("d2");
    let mut topk_idx = Vec::with_capacity(pairs);
    let mut topk_w = Vec::with_capacity(pairs);
    for ti in 0..mt {
        for ki in 0..k {
            topk_idx.push(((ti + ki) % e) as u32);
            topk_w.push(0.25 + 0.05 * ki as f32);
        }
    }
    let xm_b = ctx.device_buffer_from_slice(&x_bytes).expect("xm");
    let w1q_b = ctx.device_buffer_from_slice(&w1q).expect("w1q");
    let s1_b = ctx.device_buffer_from_slice(&s1).expect("s1");
    let z1_b = ctx.device_buffer_from_slice(&z1).expect("z1");
    let w2q_b = ctx.device_buffer_from_slice(&w2q).expect("w2q");
    let s2_b = ctx.device_buffer_from_slice(&s2).expect("s2");
    let z2_b = ctx.device_buffer_from_slice(&z2).expect("z2");
    let idx_b = ctx
        .device_buffer_from_slice(&u32_bytes(&topk_idx))
        .expect("idx");
    let w_b = ctx
        .device_buffer_from_slice(&f32_bytes(&topk_w))
        .expect("w");
    let inter_b = ctx
        .alloc_zeroed_buffer(pairs * inter * 2, Placement::Host)
        .expect("ib");
    let out_b = ctx
        .alloc_zeroed_buffer(mt * d * 4, Placement::Host)
        .expect("ob");
    let tiles_b = ctx
        .alloc_zeroed_buffer(pairs * NVFP_MOE_TILE_BYTES, Placement::Host)
        .expect("tb");
    let tcnt_b = ctx.alloc_zeroed_buffer(12, Placement::Host).expect("tcb");
    let part_b = ctx
        .alloc_zeroed_buffer(pairs * d * 4, Placement::Host)
        .expect("pb");
    let sh_bytes = f32_to_bf16_bytes(&rng.vec(mt * d, 0.2));
    let sh_h = bf16_bytes_to_f32(&sh_bytes);
    let sh_b = ctx.device_buffer_from_slice(&sh_bytes).expect("sh");
    let comb_b = ctx
        .alloc_zeroed_buffer(mt * d * 2, Placement::Host)
        .expect("cb");
    let mp = Relu2MoeParams {
        num_tokens: mt as u32,
        top_k: k as u32,
        hidden_dim: d as u32,
        inter_dim: inter as u32,
        num_experts: e as u32,
        group_size: mgs as u32,
        outer_denom: 1.0,
        pad0: 0,
    };
    let mut b = ctx.begin_batch().expect("b");
    moe.mlx_moe_relu2_forward_f32(
        &mut b,
        4,
        xm_b.view(),
        w1q_b.view(),
        s1_b.view(),
        z1_b.view(),
        w2q_b.view(),
        s2_b.view(),
        z2_b.view(),
        idx_b.view(),
        w_b.view(),
        inter_b.view(),
        out_b.view(),
        Some((tiles_b.view(), tcnt_b.view(), part_b.view())),
        mp,
    )
    .expect("nax64");
    b.barrier().expect("bar");
    moe.add_f32_bf16_to_bf16(&mut b, out_b.view(), sh_b.view(), comb_b.view(), mt * d)
        .expect("add");
    b.commit_and_wait().expect("wait");

    let mut cpu_moe = vec![0.0_f32; mt * d];
    for ti in 0..mt {
        for ki in 0..k {
            let ex = topk_idx[ti * k + ki] as usize;
            let rw = topk_w[ti * k + ki];
            let mut h_vec = vec![0.0_f32; inter];
            for r in 0..inter {
                let mut acc = 0.0_f32;
                for c in 0..d {
                    acc += x_m[ti * d + c] * w1_dq[(ex * inter + r) * d + c];
                }
                let v = acc.max(0.0);
                h_vec[r] = bf16::from_f32(v * v).to_f32();
            }
            for r in 0..d {
                let mut acc = 0.0_f32;
                for c in 0..inter {
                    acc += h_vec[c] * w2_dq[(ex * d + r) * inter + c];
                }
                cpu_moe[ti * d + r] += acc * rw;
            }
        }
    }
    let gpu_moe = read_f32::<TestBackend>(&out_b);
    let moe_diff = max_abs_diff(&cpu_moe, &gpu_moe);
    assert!(moe_diff < 5e-2, "BK=64 32-token NAX MoE diff: {moe_diff}");

    let cpu_comb: Vec<f32> = cpu_moe
        .iter()
        .zip(sh_h.iter())
        .map(|(a, b)| a + b)
        .collect();
    let gpu_comb = read_bf16::<TestBackend>(&comb_b);
    assert!(
        max_abs_diff(&cpu_comb, &gpu_comb) < 8e-2,
        "add_f32_bf16_to_bf16 diff: {}",
        max_abs_diff(&cpu_comb, &gpu_comb)
    );
}

#[test]
fn test_route_a_add3_rmsnorm_and_gpu_topk_metal_parity() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("lib");
    let moe = SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("moe ops");
    let router =
        SharedMoeRouterOps::<TestBackend>::from_library(&ctx, lib.library()).expect("router ops");
    let mut rng = Rng::new(0xA10A_2026);

    // 1. Fused 3-way add + RMSNorm parity across both D=2688 (register fast path) and D=128
    // (general path), with and without shared expert residual.
    for (t, d, has_shared) in [(3usize, 2688usize, true), (2, 2688, false), (2, 128, true)] {
        let eps = 1e-5_f32;
        let h_bytes = f32_to_bf16_bytes(&rng.vec(t * d, 0.5));
        let h_in = bf16_bytes_to_f32(&h_bytes);
        let routed = rng.vec(t * d, 0.35);
        let shared_bytes = f32_to_bf16_bytes(&rng.vec(t * d, 0.25));
        let shared_in = bf16_bytes_to_f32(&shared_bytes);
        let nw_bytes = f32_to_bf16_bytes(
            &rng.vec(d, 0.8)
                .into_iter()
                .map(|v| v + 1.0)
                .collect::<Vec<_>>(),
        );
        let nw = bf16_bytes_to_f32(&nw_bytes);

        let h_buf = ctx.buffer_from_slice(&h_bytes).expect("h");
        let r_buf = ctx
            .device_buffer_from_slice(&f32_bytes(&routed))
            .expect("r");
        let s_buf = ctx.device_buffer_from_slice(&shared_bytes).expect("s");
        let w_buf = ctx.device_buffer_from_slice(&nw_bytes).expect("w");
        let out_buf = ctx
            .alloc_zeroed_buffer(t * d * 2, Placement::Host)
            .expect("out");

        let mut b = ctx.begin_batch().expect("batch");
        moe.add3_f32_bf16_rmsnorm_bf16(
            &mut b,
            h_buf.view(),
            r_buf.view(),
            has_shared.then(|| s_buf.view()),
            w_buf.view(),
            out_buf.view(),
            t,
            d,
            eps,
        )
        .expect("add3_rmsnorm");
        b.commit_and_wait().expect("wait");

        let mut exp_h = vec![0.0_f32; t * d];
        let mut exp_h_f32 = vec![0.0_f32; t * d];
        let mut exp_norm = vec![0.0_f32; t * d];
        for ti in 0..t {
            let mut ss = 0.0_f32;
            for c in 0..d {
                let idx = ti * d + c;
                let v = h_in[idx] + routed[idx] + if has_shared { shared_in[idx] } else { 0.0 };
                exp_h_f32[idx] = v;
                exp_h[idx] = bf16::from_f32(v).to_f32();
                ss += v * v;
            }
            let inv = 1.0 / (ss / d as f32 + eps).sqrt();
            for (c, &w_c) in nw.iter().enumerate() {
                let idx = ti * d + c;
                exp_norm[idx] = bf16::from_f32(exp_h_f32[idx] * inv * w_c).to_f32();
            }
        }
        let got_h = read_bf16::<TestBackend>(&h_buf);
        let got_norm = read_bf16::<TestBackend>(&out_buf);
        assert!(
            max_abs_diff(&exp_h, &got_h) < 1.5e-2,
            "add3 hidden diff (D={d}, shared={has_shared}): {}",
            max_abs_diff(&exp_h, &got_h)
        );
        assert!(
            max_abs_diff(&exp_norm, &got_norm) <= 0.032,
            "add3 rmsnorm diff (D={d}, shared={has_shared}): {}",
            max_abs_diff(&exp_norm, &got_norm)
        );
    }

    // 2. Exact 2-stage GPU Top-K parity for M=1 and M=4, K=1 and K=40, V=10000 (spanning 3 chunks).
    for (m, v, k) in [(1usize, 10_000usize, 1usize), (4, 10_000, 40)] {
        let mut logits_f32 = rng.vec(m * v, 6.0);
        // Inject explicit ties across different chunks to verify deterministic lowest-ID tie-break.
        logits_f32[17] = 9.5;
        logits_f32[4111] = 9.5;
        logits_f32[9000] = 9.5;
        let logits_bytes = f32_to_bf16_bytes(&logits_f32);
        let logits_q = bf16_bytes_to_f32(&logits_bytes);
        let num_chunks = v.div_ceil(LOGITS_TOPK_CHUNK_SIZE);

        let logits_buf = ctx.device_buffer_from_slice(&logits_bytes).expect("logits");
        let pv = ctx
            .alloc_zeroed_buffer(m * num_chunks * k * 4, Placement::Device)
            .expect("pv");
        let pi = ctx
            .alloc_zeroed_buffer(m * num_chunks * k * 4, Placement::Device)
            .expect("pi");
        let ov = ctx
            .alloc_zeroed_buffer(m * k * 4, Placement::Host)
            .expect("ov");
        let oi = ctx
            .alloc_zeroed_buffer(m * k * 4, Placement::Host)
            .expect("oi");

        let mut b = ctx.begin_batch().expect("batch");
        router
            .bf16_logits_topk_f32(
                &mut b,
                logits_buf.view(),
                pv.view(),
                pi.view(),
                ov.view(),
                oi.view(),
                m,
                v,
                k,
            )
            .expect("gpu topk");
        b.commit_and_wait().expect("wait");

        let got_vals = read_f32::<TestBackend>(&ov);
        let got_idxs = read_u32::<TestBackend>(&oi);

        for row in 0..m {
            let mut pairs: Vec<(u32, f32)> =
                (0..v).map(|j| (j as u32, logits_q[row * v + j])).collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for ki in 0..k {
                let (exp_id, exp_val) = pairs[ki];
                assert_eq!(
                    got_idxs[row * k + ki],
                    exp_id,
                    "GPU Top-K id mismatch at row={row}, k={ki} (M={m}, K={k})"
                );
                assert!(
                    (got_vals[row * k + ki] - exp_val).abs() <= 1e-6,
                    "GPU Top-K val mismatch at row={row}, k={ki}"
                );
            }
        }
    }
}

#[test]
fn test_route_b_mamba2_verify_and_rollback_metal_parity() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("lib");
    let ops =
        SharedMamba2Ops::<TestBackend>::from_library(&ctx, lib.library()).expect("mamba2 ops");
    let mut rng = Rng::new(0xB20B_2026);

    let m = 4usize;
    let h = 8usize;
    let dh = 16usize;
    let ns = 32usize;
    let ng = 2usize;
    let ck = 4usize;
    let keep = ck - 1;
    let d_inner = h * dh;
    let conv_dim = d_inner + 2 * ng * ns;
    let in_stride = d_inner + conv_dim + h;

    let proj_bytes = f32_to_bf16_bytes(&rng.vec(m * in_stride, 0.3));
    let conv_w_bytes = f32_to_bf16_bytes(&rng.vec(conv_dim * ck, 0.25));
    let conv_b_bytes = f32_to_bf16_bytes(&rng.vec(conv_dim, 0.1));
    let init_conv_bytes = f32_to_bf16_bytes(&rng.vec(keep * conv_dim, 0.2));
    let init_ssm = rng.vec(h * dh * ns, 0.15);
    let a_log = rng
        .vec(h, 0.5)
        .into_iter()
        .map(|v| v - 1.0)
        .collect::<Vec<_>>();
    let dt_bias = rng.vec(h, 0.3);
    let d_skip = rng.vec(h, 0.4);

    // Reference: step token-by-token (T=1) saving every intermediate conv + ssm state.
    let mut ref_conv_cur = ctx.buffer_from_slice(&init_conv_bytes).expect("rc");
    let mut ref_conv_nxt = ctx
        .alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Host)
        .expect("rcn");
    let ref_ssm = ctx.buffer_from_slice(&f32_bytes(&init_ssm)).expect("rs");
    let conv_w_b = ctx.device_buffer_from_slice(&conv_w_bytes).expect("cw");
    let conv_b_b = ctx.device_buffer_from_slice(&conv_b_bytes).expect("cb");
    let a_b = ctx.device_buffer_from_slice(&f32_bytes(&a_log)).expect("a");
    let dt_b = ctx
        .device_buffer_from_slice(&f32_bytes(&dt_bias))
        .expect("dt");
    let d_b = ctx
        .device_buffer_from_slice(&f32_bytes(&d_skip))
        .expect("d");
    let proj_b = ctx.device_buffer_from_slice(&proj_bytes).expect("proj");
    let xbc_step = ctx
        .alloc_zeroed_buffer(conv_dim * 2, Placement::Host)
        .expect("xbc1");
    let y_step = ctx
        .alloc_zeroed_buffer(d_inner * 4, Placement::Host)
        .expect("y1");

    let mut ref_y = Vec::with_capacity(m * d_inner);
    let mut ref_conv_states = Vec::with_capacity(m);
    let mut ref_ssm_states = Vec::with_capacity(m);
    for t in 0..m {
        let proj_t = proj_b.slice(t * in_stride * 2, in_stride * 2).expect("pt");
        let mut b = ctx.begin_batch().expect("b");
        ops.conv1d_silu_bf16(
            &mut b,
            proj_t,
            ref_conv_cur.view(),
            conv_w_b.view(),
            Some(conv_b_b.view()),
            xbc_step.view(),
            ref_conv_nxt.view(),
            Mamba2ConvParams {
                num_tokens: 1,
                conv_dim: conv_dim as u32,
                conv_k: ck as u32,
                in_stride: in_stride as u32,
                conv_off: d_inner as u32,
                has_bias: 1,
                pad0: 0,
                pad1: 0,
            },
        )
        .expect("step conv");
        b.barrier().expect("bar");
        ops.ssm_step_f32(
            &mut b,
            xbc_step.view(),
            proj_t,
            a_b.view(),
            dt_b.view(),
            d_b.view(),
            ref_ssm.view(),
            y_step.view(),
            Mamba2SsmParams {
                num_tokens: 1,
                num_heads: h as u32,
                d_head: dh as u32,
                n_state: ns as u32,
                n_groups: ng as u32,
                conv_dim: conv_dim as u32,
                in_stride: in_stride as u32,
                dt_off: (d_inner + conv_dim) as u32,
                chunk_size: 8,
                num_chunks: 1,
                dt_min: 0.001,
                dt_max: 0.1,
            },
        )
        .expect("step ssm");
        b.commit_and_wait().expect("wait");
        std::mem::swap(&mut ref_conv_cur, &mut ref_conv_nxt);
        ref_y.extend_from_slice(&read_f32::<TestBackend>(&y_step));
        ref_conv_states.push(read_bf16::<TestBackend>(&ref_conv_cur));
        ref_ssm_states.push(read_f32::<TestBackend>(&ref_ssm));
    }

    // Speculative verify pass over all M=4 tokens in one batch!
    let v_conv_prev = ctx.device_buffer_from_slice(&init_conv_bytes).expect("vcp");
    let v_conv_new = ctx
        .alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Host)
        .expect("vcn");
    let v_conv_stage = ctx
        .alloc_zeroed_buffer((m - 1) * keep * conv_dim * 2, Placement::Host)
        .expect("vcs");
    let v_ssm = ctx.buffer_from_slice(&f32_bytes(&init_ssm)).expect("vs");
    let v_ssm_stage = ctx
        .alloc_zeroed_buffer((m - 1) * h * dh * ns * 4, Placement::Host)
        .expect("vss");
    let v_xbc = ctx
        .alloc_zeroed_buffer(m * conv_dim * 2, Placement::Host)
        .expect("vxbc");
    let v_y = ctx
        .alloc_zeroed_buffer(m * d_inner * 4, Placement::Host)
        .expect("vy");

    let mut b = ctx.begin_batch().expect("vb");
    ops.conv1d_silu_verify_bf16(
        &mut b,
        proj_b.view(),
        v_conv_prev.view(),
        conv_w_b.view(),
        Some(conv_b_b.view()),
        v_xbc.view(),
        v_conv_new.view(),
        v_conv_stage.view(),
        Mamba2ConvParams {
            num_tokens: m as u32,
            conv_dim: conv_dim as u32,
            conv_k: ck as u32,
            in_stride: in_stride as u32,
            conv_off: d_inner as u32,
            has_bias: 1,
            pad0: 0,
            pad1: 0,
        },
    )
    .expect("verify conv");
    b.barrier().expect("bar");
    ops.ssm_verify_f32(
        &mut b,
        v_xbc.view(),
        proj_b.view(),
        a_b.view(),
        dt_b.view(),
        d_b.view(),
        v_ssm.view(),
        v_ssm_stage.view(),
        v_y.view(),
        Mamba2SsmParams {
            num_tokens: m as u32,
            num_heads: h as u32,
            d_head: dh as u32,
            n_state: ns as u32,
            n_groups: ng as u32,
            conv_dim: conv_dim as u32,
            in_stride: in_stride as u32,
            dt_off: (d_inner + conv_dim) as u32,
            chunk_size: 8,
            num_chunks: 1,
            dt_min: 0.001,
            dt_max: 0.1,
        },
    )
    .expect("verify ssm");
    b.commit_and_wait().expect("wait");

    let got_y = read_f32::<TestBackend>(&v_y);
    assert!(
        max_abs_diff(&ref_y, &got_y) < 1e-4,
        "mamba2 verify y diff: {}",
        max_abs_diff(&ref_y, &got_y)
    );
    assert!(
        max_abs_diff(
            &ref_conv_states[m - 1],
            &read_bf16::<TestBackend>(&v_conv_new)
        ) < 1e-5,
        "mamba2 verify final conv state diff"
    );
    assert!(
        max_abs_diff(&ref_ssm_states[m - 1], &read_f32::<TestBackend>(&v_ssm)) < 1e-4,
        "mamba2 verify final ssm state diff"
    );

    // Verify O(1) GPU-to-GPU rollback via `copy_bytes_u32` restores every intermediate slot
    // t=0..m-1!
    let conv_slot_bytes = keep * conv_dim * 2;
    let ssm_slot_bytes = h * dh * ns * 4;
    for slot in 0..(m - 1) {
        let mut rb = ctx.begin_batch().expect("rb");
        ops.copy_bytes_u32(
            &mut rb,
            v_conv_stage
                .slice(slot * conv_slot_bytes, conv_slot_bytes)
                .expect("cs"),
            v_conv_new.view(),
            conv_slot_bytes,
        )
        .expect("copy conv");
        ops.copy_bytes_u32(
            &mut rb,
            v_ssm_stage
                .slice(slot * ssm_slot_bytes, ssm_slot_bytes)
                .expect("ss"),
            v_ssm.view(),
            ssm_slot_bytes,
        )
        .expect("copy ssm");
        rb.commit_and_wait().expect("wait");

        assert!(
            max_abs_diff(
                &ref_conv_states[slot],
                &read_bf16::<TestBackend>(&v_conv_new)
            ) < 1e-5,
            "mamba2 rollback conv slot {slot} mismatch"
        );
        assert!(
            max_abs_diff(&ref_ssm_states[slot], &read_f32::<TestBackend>(&v_ssm)) < 1e-4,
            "mamba2 rollback ssm slot {slot} mismatch"
        );
    }
}

#[test]
fn test_moe_sigmoid_bias_router_bf16_matches_f32() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let ops = SharedMoeRouterOps::from_library(ctx.as_ref(), lib.library()).expect("router ops");

    let mut rng = Rng::new(0xB16F_2026);
    for (n_group, topk_group) in [(1u32, 1u32), (8u32, 4u32)] {
        let t = 9usize;
        let e = 128usize;
        let k = 6usize;
        let logits_raw = rng.vec(t * e, 2.0);
        let logits_bf16_bytes = f32_to_bf16_bytes(&logits_raw);
        let logits_q_f32 = bf16_bytes_to_f32(&logits_bf16_bytes);
        let bias = rng.vec(e, 0.4);

        let lb_bf16 = ctx
            .device_buffer_from_slice(&logits_bf16_bytes)
            .expect("logits_bf16");
        let lb_f32 = ctx
            .device_buffer_from_slice(&f32_bytes(&logits_q_f32))
            .expect("logits_f32");
        let bias_b = ctx
            .device_buffer_from_slice(&f32_bytes(&bias))
            .expect("bias");

        let idx_f32 = ctx
            .alloc_zeroed_buffer(t * k * 4, Placement::Host)
            .expect("idx_f32");
        let w_f32 = ctx
            .alloc_zeroed_buffer(t * k * 4, Placement::Host)
            .expect("w_f32");
        let idx_bf16 = ctx
            .alloc_zeroed_buffer(t * k * 4, Placement::Host)
            .expect("idx_bf16");
        let w_bf16 = ctx
            .alloc_zeroed_buffer(t * k * 4, Placement::Host)
            .expect("w_bf16");

        let p = MoeSigmoidRouterParams {
            num_tokens: t as u32,
            num_experts: e as u32,
            top_k: k as u32,
            n_group,
            topk_group,
            has_bias: 1,
            norm_topk_prob: 1,
            route_scale: 2.5,
            norm_eps: 1e-20,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };

        let mut b = ctx.begin_batch().expect("batch");
        ops.sigmoid_bias_topk_f32(
            &mut b,
            lb_f32.view(),
            Some(bias_b.view()),
            idx_f32.view(),
            w_f32.view(),
            p,
        )
        .expect("f32 router");
        ops.sigmoid_bias_topk_bf16(
            &mut b,
            lb_bf16.view(),
            Some(bias_b.view()),
            idx_bf16.view(),
            w_bf16.view(),
            p,
        )
        .expect("bf16 router");
        b.commit_and_wait().expect("wait");

        assert_eq!(
            read_u32::<TestBackend>(&idx_f32),
            read_u32::<TestBackend>(&idx_bf16),
            "bf16 vs f32 router topk indices mismatch (n_group={n_group})"
        );
        let diff = max_abs_diff(
            &read_f32::<TestBackend>(&w_f32),
            &read_f32::<TestBackend>(&w_bf16),
        );
        assert!(
            diff < 1e-6,
            "bf16 vs f32 router topk weights diff={diff} (n_group={n_group})"
        );
    }
}

#[test]
fn test_bf16_moe_grouped_matches_ungrouped() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let ops = SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("relu2 moe ops");

    let mut rng = Rng::new(0xBF16_600D);
    let t = 40usize;
    let e = 16usize;
    let k = 4usize;
    let d = 64usize;
    let inter = 96usize;
    let pairs = t * k;

    let x_bytes = f32_to_bf16_bytes(&rng.vec(t * d, 0.35));
    let w1_bytes = f32_to_bf16_bytes(&rng.vec(e * inter * d, 0.15));
    let w2_bytes = f32_to_bf16_bytes(&rng.vec(e * d * inter, 0.15));

    // Mix heavily loaded experts (cnt >= 3 -> TC NAX tiles) and light experts (cnt <= 2 -> SIMT).
    let mut topk_idx = Vec::with_capacity(pairs);
    let mut topk_w = Vec::with_capacity(pairs);
    for tok in 0..t {
        let base = if tok < 2 { 12u32 } else { (tok % 4) as u32 * 3 };
        for ki in 0..k {
            topk_idx.push((base + ki as u32) % e as u32);
            topk_w.push(0.15 + 0.1 * (ki as f32));
        }
    }

    let x_b = ctx.device_buffer_from_slice(&x_bytes).expect("x");
    let w1_b = ctx.device_buffer_from_slice(&w1_bytes).expect("w1");
    let w2_b = ctx.device_buffer_from_slice(&w2_bytes).expect("w2");
    let idx_b = ctx
        .device_buffer_from_slice(&u32_bytes(&topk_idx))
        .expect("idx");
    let tw_b = ctx
        .device_buffer_from_slice(&f32_bytes(&topk_w))
        .expect("tw");
    let inter_u = ctx
        .alloc_zeroed_buffer(pairs * inter * 2, Placement::Device)
        .expect("inter_u");
    let out_u = ctx
        .alloc_zeroed_buffer(t * d * 4, Placement::Host)
        .expect("out_u");
    let inter_g = ctx
        .alloc_zeroed_buffer(pairs * inter * 2, Placement::Device)
        .expect("inter_g");
    let out_g = ctx
        .alloc_zeroed_buffer(t * d * 4, Placement::Host)
        .expect("out_g");
    let tiles_b = ctx
        .alloc_zeroed_buffer(pairs * NVFP_MOE_TILE_BYTES, Placement::Device)
        .expect("tiles");
    let tcnt_b = ctx
        .alloc_zeroed_buffer(64, Placement::Device)
        .expect("tcnt");
    let part_b = ctx
        .alloc_zeroed_buffer(pairs * d * 4, Placement::Device)
        .expect("part");

    let p = Relu2MoeParams {
        num_tokens: t as u32,
        top_k: k as u32,
        hidden_dim: d as u32,
        inter_dim: inter as u32,
        num_experts: e as u32,
        group_size: 1,
        outer_denom: 1.0,
        pad0: 0,
    };

    let mut b = ctx.begin_batch().expect("batch");
    ops.bf16_moe_forward_f32(
        &mut b,
        x_b.view(),
        w1_b.view(),
        w2_b.view(),
        idx_b.view(),
        tw_b.view(),
        inter_u.view(),
        out_u.view(),
        p,
    )
    .expect("ungrouped");
    b.barrier().expect("bar");
    ops.bf16_moe_forward_grouped_f32(
        &mut b,
        x_b.view(),
        w1_b.view(),
        w2_b.view(),
        idx_b.view(),
        tw_b.view(),
        inter_g.view(),
        out_g.view(),
        Some((tiles_b.view(), tcnt_b.view(), part_b.view())),
        p,
    )
    .expect("grouped");
    b.commit_and_wait().expect("wait");

    let diff = max_abs_diff(
        &read_f32::<TestBackend>(&out_u),
        &read_f32::<TestBackend>(&out_g),
    );
    assert!(diff < 2e-2, "bf16 grouped vs ungrouped max abs diff={diff}");
}

fn run_mamba2_chunked_ssd_dhead64_parity(t: usize, chunk_size: usize, tol: f32) {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let ops = SharedMamba2Ops::from_library(ctx.as_ref(), lib.library()).expect("mamba2 ops");

    // Exact Cascade-3 per-head dimensions (`d_head=64`, `n_state=128`).
    let mut rng = Rng::new(0xC0A1_E5CE ^ (t as u64));
    let h = 4usize;
    let d_head = 64usize;
    let d_inner = h * d_head;
    let n_groups = 2usize;
    let n_state = 128usize;
    let conv_dim = d_inner + 2 * n_groups * n_state;
    let in_stride = d_inner + conv_dim + h;
    let num_chunks = t.div_ceil(chunk_size);

    let proj_bytes = f32_to_bf16_bytes(&rng.vec(t * in_stride, 0.2));
    let x_bc_bytes = f32_to_bf16_bytes(&rng.vec(t * conv_dim, 0.2));
    let a_log: Vec<f32> = (0..h).map(|i| ((i + 1) as f32 * 0.25).ln()).collect();
    let dt_bias = rng.vec(h, 0.15);
    let d_skip: Vec<f32> = (0..h).map(|_| 0.9 + rng.f32(0.05)).collect();
    let init_ssm = rng.vec(h * d_head * n_state, 0.05);

    let proj_b = ctx.device_buffer_from_slice(&proj_bytes).expect("proj");
    let xbc_b = ctx.device_buffer_from_slice(&x_bc_bytes).expect("xbc");
    let a_b = ctx.device_buffer_from_slice(&f32_bytes(&a_log)).expect("a");
    let dtb_b = ctx
        .device_buffer_from_slice(&f32_bytes(&dt_bias))
        .expect("dtb");
    let d_b = ctx
        .device_buffer_from_slice(&f32_bytes(&d_skip))
        .expect("d");

    // Reference: T=1 sequential recurrence
    let ssm_ref = ctx.buffer_from_slice(&f32_bytes(&init_ssm)).expect("sref");
    let y_step = ctx
        .alloc_zeroed_buffer(d_inner * 4, Placement::Host)
        .expect("ys");
    let mut ref_y = Vec::with_capacity(t * d_inner);
    for ti in 0..t {
        let mut b = ctx.begin_batch().expect("b");
        ops.ssm_step_f32(
            &mut b,
            xbc_b.slice(ti * conv_dim * 2, conv_dim * 2).expect("xbc_t"),
            proj_b
                .slice(ti * in_stride * 2, in_stride * 2)
                .expect("proj_t"),
            a_b.view(),
            dtb_b.view(),
            d_b.view(),
            ssm_ref.view(),
            y_step.view(),
            Mamba2SsmParams {
                num_tokens: 1,
                num_heads: h as u32,
                d_head: d_head as u32,
                n_state: n_state as u32,
                n_groups: n_groups as u32,
                conv_dim: conv_dim as u32,
                in_stride: in_stride as u32,
                dt_off: (d_inner + conv_dim) as u32,
                chunk_size: chunk_size as u32,
                num_chunks: 1,
                dt_min: 0.001,
                dt_max: 0.1,
            },
        )
        .expect("step");
        b.commit_and_wait().expect("wait");
        ref_y.extend_from_slice(&read_f32::<TestBackend>(&y_step));
    }

    // Chunked SSD
    let ssm_chunk = ctx.buffer_from_slice(&f32_bytes(&init_ssm)).expect("sc");
    let dt_buf = ctx
        .alloc_zeroed_buffer(t * h * 4, Placement::Device)
        .expect("dt");
    let acs_buf = ctx
        .alloc_zeroed_buffer(t * h * 4, Placement::Device)
        .expect("acs");
    let cs_buf = ctx
        .alloc_zeroed_buffer(num_chunks * h * d_head * n_state * 4, Placement::Device)
        .expect("cs");
    let y_chunk = ctx
        .alloc_zeroed_buffer(t * d_inner * 4, Placement::Host)
        .expect("yc");

    let mut b = ctx.begin_batch().expect("bc");
    ops.chunked_ssd_window_f32(
        &mut b,
        xbc_b.view(),
        proj_b.view(),
        a_b.view(),
        dtb_b.view(),
        d_b.view(),
        ssm_chunk.view(),
        dt_buf.view(),
        acs_buf.view(),
        cs_buf.view(),
        y_chunk.view(),
        Mamba2SsmParams {
            num_tokens: t as u32,
            num_heads: h as u32,
            d_head: d_head as u32,
            n_state: n_state as u32,
            n_groups: n_groups as u32,
            conv_dim: conv_dim as u32,
            in_stride: in_stride as u32,
            dt_off: (d_inner + conv_dim) as u32,
            chunk_size: chunk_size as u32,
            num_chunks: num_chunks as u32,
            dt_min: 0.001,
            dt_max: 0.1,
        },
    )
    .expect("ssd");
    b.commit_and_wait().expect("wait");

    let y_diff = max_abs_diff(&ref_y, &read_f32::<TestBackend>(&y_chunk));
    let s_diff = max_abs_diff(
        &read_f32::<TestBackend>(&ssm_ref),
        &read_f32::<TestBackend>(&ssm_chunk),
    );
    assert!(
        y_diff < tol,
        "chunked SSD (t={t}, chunk={chunk_size}) d_head=64 n_state=128 y_diff={y_diff} >= {tol}"
    );
    assert!(
        s_diff < tol,
        "chunked SSD (t={t}, chunk={chunk_size}) d_head=64 n_state=128 s_diff={s_diff} >= {tol}"
    );
}

#[test]
fn test_mamba2_chunked_ssd_dhead64_nstate128_fast_path_parity() {
    run_mamba2_chunked_ssd_dhead64_parity(23, 16, 5e-4);
}

#[test]
fn test_mamba2_chunked_ssd_tc_chunk128_parity() {
    // Exercises SM80+ BF16 Tensor Core `mamba2_ssd_chunk_{dstate,output}_tc_f32` across one full
    // 128-token chunk plus a 64-token tail chunk with inter-chunk state handoff.
    run_mamba2_chunked_ssd_dhead64_parity(192, 128, 2.5e-2);
}

#[test]
fn test_nope_gqa_hd128_vectorized_matches_cpu_oracle() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let ops = SharedNopeAttnOps::<TestBackend>::from_library(lib.library()).expect("nope attn ops");

    let mut rng = Rng::new(0x40FE_0128);
    let q_len = 5usize;
    let kv_len = 37usize;
    let start_pos = kv_len - q_len;
    let n_heads = 16usize;
    let n_kv_heads = 2usize;
    let hd = 128usize;
    let scale = 1.0_f32 / (hd as f32).sqrt();

    let q_bytes = f32_to_bf16_bytes(&rng.vec(q_len * n_heads * hd, 0.3));
    let k_bytes = f32_to_bf16_bytes(&rng.vec(kv_len * n_kv_heads * hd, 0.3));
    let v_bytes = f32_to_bf16_bytes(&rng.vec(kv_len * n_kv_heads * hd, 0.3));
    let q_f32 = bf16_bytes_to_f32(&q_bytes);
    let k_f32 = bf16_bytes_to_f32(&k_bytes);
    let v_f32 = bf16_bytes_to_f32(&v_bytes);

    let q_b = ctx.device_buffer_from_slice(&q_bytes).expect("q");
    let k_b = ctx.device_buffer_from_slice(&k_bytes).expect("k");
    let v_b = ctx.device_buffer_from_slice(&v_bytes).expect("v");
    let out_b = ctx
        .alloc_zeroed_buffer(q_len * n_heads * hd * 2, Placement::Host)
        .expect("out");

    // Also test split-KV decode on the final query row
    let num_splits = 4usize;
    let part_o = ctx
        .alloc_zeroed_buffer(n_heads * num_splits * hd * 4, Placement::Device)
        .expect("po");
    let part_lse = ctx
        .alloc_zeroed_buffer(n_heads * num_splits * 2 * 4, Placement::Device)
        .expect("plse");
    let out_dec = ctx
        .alloc_zeroed_buffer(n_heads * hd * 2, Placement::Host)
        .expect("out_dec");

    let mut b = ctx.begin_batch().expect("b");
    ops.gqa_attn_bf16(
        &mut b,
        q_b.view(),
        k_b.view(),
        v_b.view(),
        out_b.view(),
        NopeAttnParams {
            q_len: q_len as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: hd as u32,
            num_splits: 1,
            group_size: 0,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        },
    )
    .expect("gqa");
    ops.gqa_decode_splitkv_bf16(
        &mut b,
        q_b.slice((q_len - 1) * n_heads * hd * 2, n_heads * hd * 2)
            .expect("q_last"),
        k_b.view(),
        v_b.view(),
        part_o.view(),
        part_lse.view(),
        out_dec.view(),
        NopeAttnParams {
            q_len: 1,
            kv_len: kv_len as u32,
            start_pos: (kv_len - 1) as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: hd as u32,
            num_splits: num_splits as u32,
            group_size: 0,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        },
    )
    .expect("splitkv");
    b.commit_and_wait().expect("wait");

    let got = read_bf16::<TestBackend>(&out_b);
    let got_dec = read_bf16::<TestBackend>(&out_dec);

    let gqa = n_heads / n_kv_heads;
    let mut oracle = vec![0.0_f32; q_len * n_heads * hd];
    for qi in 0..q_len {
        let max_k = (start_pos + qi + 1).min(kv_len);
        for h in 0..n_heads {
            let kvh = h / gqa;
            let q_off = (qi * n_heads + h) * hd;
            let mut scores = vec![0.0_f32; max_k];
            let mut m = f32::NEG_INFINITY;
            for (ki, score_slot) in scores.iter_mut().enumerate() {
                let k_off = (ki * n_kv_heads + kvh) * hd;
                let mut dot = 0.0_f32;
                for d in 0..hd {
                    dot += q_f32[q_off + d] * k_f32[k_off + d];
                }
                let s = dot * scale;
                *score_slot = s;
                m = m.max(s);
            }
            let mut l = 0.0_f32;
            for s in &mut scores {
                *s = (*s - m).exp();
                l += *s;
            }
            for d in 0..hd {
                let mut acc = 0.0_f32;
                for (ki, &w) in scores.iter().enumerate() {
                    acc += w * v_f32[(ki * n_kv_heads + kvh) * hd + d];
                }
                oracle[q_off + d] = acc / l;
            }
        }
    }

    let diff_prefill = max_abs_diff(&oracle, &got);
    assert!(
        diff_prefill < 5e-3,
        "nope gqa hd=128 prefill diff={diff_prefill}"
    );
    let last_oracle = &oracle[(q_len - 1) * n_heads * hd..];
    let diff_dec = max_abs_diff(last_oracle, &got_dec);
    assert!(diff_dec < 5e-3, "nope gqa hd=128 splitkv diff={diff_dec}");
}

fn make_modelopt_nvfp4(
    e_cnt: usize,
    rows_per_e: usize,
    cols: usize,
    r: &mut Rng,
) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
    let total_rows = e_cnt * rows_per_e;
    let mut pk = vec![0u8; total_rows * (cols / 2)];
    let mut sc = vec![0u8; total_rows * (cols / 16)];
    let mut amax = vec![0.0_f32; e_cnt];
    let mut deq = Vec::with_capacity(total_rows * cols);
    for ei in 0..e_cnt {
        amax[ei] = 5.4e-5_f32 * (0.7 + 0.1 * (ei as f32));
        for row in 0..rows_per_e {
            let gr = ei * rows_per_e + row;
            for blk in 0..(cols / 16) {
                // Realistic ModelOpt FP8 E4M3 scale magnitudes in [0.5 .. 384.0]
                let s_val = 0.5_f32 + (r.next_u64() % 380) as f32;
                let s_byte = f32_to_f8e4m3(s_val);
                sc[gr * (cols / 16) + blk] = s_byte;
                for pair in 0..8 {
                    let lo = f32_to_fp4_e2m1(r.f32(5.5));
                    let hi = f32_to_fp4_e2m1(r.f32(5.5));
                    pk[gr * (cols / 2) + blk * 8 + pair] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        }
        let e_pk = &pk[ei * rows_per_e * (cols / 2)..(ei + 1) * rows_per_e * (cols / 2)];
        let e_sc = &sc[ei * rows_per_e * (cols / 16)..(ei + 1) * rows_per_e * (cols / 16)];
        deq.extend_from_slice(
            &dequantize_nvfp4_block16_to_f32(e_pk, e_sc, amax[ei], rows_per_e, cols)
                .expect("deq modelopt nvfp4"),
        );
    }
    (pk, sc, amax, deq)
}

#[test]
fn test_nvfp4_moe_csr_simt_tc_and_nr2_modelopt_scales_parity() {
    use tensa_ops::Nvfp4View;

    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let nvfp_ops = SharedNvfpOps::from_library(ctx.as_ref(), lib.library()).expect("nvfp ops");
    let moe_ops =
        SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("relu2 moe ops");

    let mut rng = Rng::new(0x55AA_1337);

    // 1. T == 1 NR2 MoE path (inter >= 512, hidden >= 512, top_k = 6)
    {
        let (t, e, k, d, inter) = (1usize, 8usize, 6usize, 512usize, 512usize);
        let x_bytes = f32_to_bf16_bytes(&rng.vec(t * d, 0.25));
        let x = bf16_bytes_to_f32(&x_bytes);
        let topk_idx: Vec<u32> = vec![0, 2, 3, 5, 6, 7];
        let topk_w: Vec<f32> = vec![0.45, 0.42, 0.40, 0.39, 0.42, 0.42];
        let (w1_pk, w1_sc, w1_am, w1_deq) = make_modelopt_nvfp4(e, inter, d, &mut rng);
        let (w2_pk, w2_sc, w2_am, w2_deq) = make_modelopt_nvfp4(e, d, inter, &mut rng);

        let mut expected = vec![0.0_f32; d];
        for ki in 0..k {
            let ei = topk_idx[ki] as usize;
            let rw = topk_w[ki];
            let mut hidden_inter = vec![0.0_f32; inter];
            for (ir, slot) in hidden_inter.iter_mut().enumerate() {
                let mut dot = 0.0_f32;
                let base = (ei * inter + ir) * d;
                for c in 0..d {
                    dot += x[c] * w1_deq[base + c];
                }
                *slot = bf16::from_f32(relu2(dot)).to_f32();
            }
            for (or, slot) in expected.iter_mut().enumerate() {
                let mut dot = 0.0_f32;
                let base = (ei * d + or) * inter;
                for c in 0..inter {
                    dot += hidden_inter[c] * w2_deq[base + c];
                }
                *slot += dot * rw;
            }
        }

        let x_b = ctx.device_buffer_from_slice(&x_bytes).expect("x");
        let w1_pk_b = ctx.device_buffer_from_slice(&w1_pk).expect("w1pk");
        let w1_sc_b = ctx.device_buffer_from_slice(&w1_sc).expect("w1sc");
        let w1_am_b = ctx
            .device_buffer_from_slice(&f32_bytes(&w1_am))
            .expect("w1am");
        let w2_pk_b = ctx.device_buffer_from_slice(&w2_pk).expect("w2pk");
        let w2_sc_b = ctx.device_buffer_from_slice(&w2_sc).expect("w2sc");
        let w2_am_b = ctx
            .device_buffer_from_slice(&f32_bytes(&w2_am))
            .expect("w2am");
        let idx_b = ctx
            .device_buffer_from_slice(&u32_bytes(&topk_idx))
            .expect("idx");
        let w_b = ctx
            .device_buffer_from_slice(&f32_bytes(&topk_w))
            .expect("tw");
        let inter_b = ctx
            .alloc_zeroed_buffer(k * inter * 2, Placement::Device)
            .expect("inter");
        let out_b = ctx
            .alloc_zeroed_buffer(d * 4, Placement::Host)
            .expect("out");
        let p = Relu2MoeParams {
            num_tokens: t as u32,
            top_k: k as u32,
            hidden_dim: d as u32,
            inter_dim: inter as u32,
            num_experts: e as u32,
            group_size: 16,
            outer_denom: 1.0,
            pad0: 0,
        };
        let mut b = ctx.begin_batch().expect("b");
        moe_ops
            .nvfp4_moe_relu2_forward_f32(
                &mut b,
                &nvfp_ops,
                x_b.view(),
                w1_pk_b.view(),
                w1_sc_b.view(),
                w1_am_b.view(),
                w2_pk_b.view(),
                w2_sc_b.view(),
                w2_am_b.view(),
                idx_b.view(),
                w_b.view(),
                inter_b.view(),
                out_b.view(),
                None,
                p,
            )
            .expect("t1 nr2 moe");
        b.commit_and_wait().expect("wait");
        let diff = max_abs_diff(&expected, &read_f32::<TestBackend>(&out_b));
        assert!(diff < 2e-2, "nvfp4 T=1 NR2 MoE diff={diff}");
    }

    // 2. T == 32 Grouped Dual-Zone CSR SIMT (cnt=1,2) + CSR Tensor Core (cnt=3,17,35)
    {
        let (t, e, k, d, inter) = (32usize, 16usize, 6usize, 256usize, 128usize);
        let pairs = t * k;
        let x_bytes = f32_to_bf16_bytes(&rng.vec(t * d, 0.2));
        let x = bf16_bytes_to_f32(&x_bytes);
        // Deliberately skew expert distribution so we hit cnt=1, cnt=2, cnt=3, cnt=17, cnt=35
        let mut topk_idx = Vec::with_capacity(pairs);
        let mut topk_w = Vec::with_capacity(pairs);
        for tok in 0..t {
            let experts = [
                0u32,                         /* e=0 gets 32 (+4 below = 36 -> 1 full 32-tile +
                                               * 4-tile) */
                1u32,                         // e=1 gets 32 (full 32-tile)
                if tok < 17 { 2 } else { 3 }, // e=2 gets 17, e=3 gets 15
                if tok < 3 {
                    4
                } else if tok < 5 {
                    5
                } else {
                    6
                }, // e=4 gets 3, e=5 gets 2, e=6 gets 27
                if tok == 0 {
                    7
                } else if tok < 3 {
                    8
                } else if tok < 7 {
                    0
                } else {
                    9
                }, // e=7 gets 1, e=8 gets 2, e=0 +4=36, e=9 gets 25
                (10 + (tok % 6)) as u32,      // e=10..15 get 5..6 each
            ];
            for (ki, &ex) in experts.iter().enumerate() {
                topk_idx.push(ex);
                topk_w.push(0.35 + 0.03 * (ki as f32));
            }
        }
        let (w1_pk, w1_sc, w1_am, w1_deq) = make_modelopt_nvfp4(e, inter, d, &mut rng);
        let (w2_pk, w2_sc, w2_am, w2_deq) = make_modelopt_nvfp4(e, d, inter, &mut rng);

        let mut expected = vec![0.0_f32; t * d];
        for tok in 0..t {
            for ki in 0..k {
                let pr = tok * k + ki;
                let ei = topk_idx[pr] as usize;
                let rw = topk_w[pr];
                let mut hidden_inter = vec![0.0_f32; inter];
                for (ir, slot) in hidden_inter.iter_mut().enumerate() {
                    let mut dot = 0.0_f32;
                    let base = (ei * inter + ir) * d;
                    for c in 0..d {
                        dot += x[tok * d + c] * w1_deq[base + c];
                    }
                    *slot = bf16::from_f32(relu2(dot)).to_f32();
                }
                for or in 0..d {
                    let mut dot = 0.0_f32;
                    let base = (ei * d + or) * inter;
                    for c in 0..inter {
                        dot += hidden_inter[c] * w2_deq[base + c];
                    }
                    expected[tok * d + or] += dot * rw;
                }
            }
        }

        let x_b = ctx.device_buffer_from_slice(&x_bytes).expect("x");
        let w1_pk_b = ctx.device_buffer_from_slice(&w1_pk).expect("w1pk");
        let w1_sc_b = ctx.device_buffer_from_slice(&w1_sc).expect("w1sc");
        let w1_am_b = ctx
            .device_buffer_from_slice(&f32_bytes(&w1_am))
            .expect("w1am");
        let w2_pk_b = ctx.device_buffer_from_slice(&w2_pk).expect("w2pk");
        let w2_sc_b = ctx.device_buffer_from_slice(&w2_sc).expect("w2sc");
        let w2_am_b = ctx
            .device_buffer_from_slice(&f32_bytes(&w2_am))
            .expect("w2am");
        let idx_b = ctx
            .device_buffer_from_slice(&u32_bytes(&topk_idx))
            .expect("idx");
        let w_b = ctx
            .device_buffer_from_slice(&f32_bytes(&topk_w))
            .expect("tw");
        let inter_b = ctx
            .alloc_zeroed_buffer(pairs * inter * 2, Placement::Device)
            .expect("inter");
        let out_b = ctx
            .alloc_zeroed_buffer(t * d * 4, Placement::Host)
            .expect("out");
        let tiles_b = ctx
            .alloc_zeroed_buffer(pairs * NVFP_MOE_TILE_BYTES, Placement::Device)
            .expect("tiles");
        let cnt_b = ctx.alloc_zeroed_buffer(12, Placement::Device).expect("cnt");
        let partial_b = ctx
            .alloc_zeroed_buffer(pairs * d * 4, Placement::Device)
            .expect("partial");
        let p = Relu2MoeParams {
            num_tokens: t as u32,
            top_k: k as u32,
            hidden_dim: d as u32,
            inter_dim: inter as u32,
            num_experts: e as u32,
            group_size: 16,
            outer_denom: 1.0,
            pad0: 0,
        };
        let mut b = ctx.begin_batch().expect("b");
        moe_ops
            .nvfp4_moe_relu2_forward_f32(
                &mut b,
                &nvfp_ops,
                x_b.view(),
                w1_pk_b.view(),
                w1_sc_b.view(),
                w1_am_b.view(),
                w2_pk_b.view(),
                w2_sc_b.view(),
                w2_am_b.view(),
                idx_b.view(),
                w_b.view(),
                inter_b.view(),
                out_b.view(),
                Some((tiles_b.view(), cnt_b.view(), partial_b.view())),
                p,
            )
            .expect("grouped csr nvfp4 moe");
        b.commit_and_wait().expect("wait");
        let diff = max_abs_diff(&expected, &read_f32::<TestBackend>(&out_b));
        assert!(diff < 2e-2, "nvfp4 T=32 CSR SIMT+TC MoE diff={diff}");
    }

    // 3. linear_nvfp4 (out_f32=false) across M=1(NR2), 4(smallm), 8(smallm), 12(medm), 16(medm),
    //    128(128x128)
    for (m, n, k) in [
        (1usize, 1536usize, 256usize),
        (4, 256, 256),
        (8, 256, 256),
        (12, 256, 256),
        (16, 256, 256),
        (128, 256, 256),
    ] {
        let a_bytes = f32_to_bf16_bytes(&rng.vec(m * k, 0.25));
        let a = bf16_bytes_to_f32(&a_bytes);
        let (w_pk, w_sc, w_am, w_deq) = make_modelopt_nvfp4(1, n, k, &mut rng);
        let mut expected = vec![0.0_f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut dot = 0.0_f32;
                for ki in 0..k {
                    dot += a[mi * k + ki] * w_deq[ni * k + ki];
                }
                expected[mi * n + ni] = bf16::from_f32(dot).to_f32();
            }
        }
        let a_b = ctx.device_buffer_from_slice(&a_bytes).expect("a");
        let pk_b = ctx.device_buffer_from_slice(&w_pk).expect("pk");
        let sc_b = ctx.device_buffer_from_slice(&w_sc).expect("sc");
        let out_b = ctx
            .alloc_zeroed_buffer(m * n * 2, Placement::Host)
            .expect("out");
        let mut b = ctx.begin_batch().expect("b");
        nvfp_ops
            .linear_nvfp4(
                &mut b,
                a_b.view(),
                Nvfp4View {
                    packed: pk_b.view(),
                    scales: sc_b.view(),
                    outer_scale: w_am[0],
                    out_dim: n,
                    in_dim: k,
                },
                out_b.view(),
                m,
                false,
            )
            .expect("linear_nvfp4");
        b.commit_and_wait().expect("wait");
        let got = read_bf16::<TestBackend>(&out_b);
        let diff = max_abs_diff(&expected, &got);
        assert!(
            diff < 2e-2,
            "linear_nvfp4 bf16 M={m} N={n} K={k} diff={diff}"
        );
    }
}

#[test]
fn test_mamba2_and_nope_attn_batched_ptr_table_parity() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let mamba = SharedMamba2Ops::from_library(ctx.as_ref(), lib.library()).expect("mamba");
    let attn = SharedNopeAttnOps::<TestBackend>::from_library(lib.library()).expect("attn");
    let mut rng = Rng::new(0xBA7C_120A);

    // 1. Batched Mamba-2 Conv1d + SSM step vs serial per-slot reference across B=5 slots.
    let batch_sz = 5usize;
    let num_heads = 8usize;
    let d_head = 16usize;
    let d_inner = num_heads * d_head;
    let n_groups = 2usize;
    let n_state = 128usize;
    let conv_dim = d_inner + 2 * n_groups * n_state;
    let in_stride = d_inner + conv_dim + num_heads;
    let conv_k = 4usize;
    let keep = conv_k - 1;

    let proj_bytes = f32_to_bf16_bytes(&rng.vec(batch_sz * in_stride, 0.3));
    let conv_w_bytes = f32_to_bf16_bytes(&rng.vec(conv_dim * conv_k, 0.2));
    let conv_b_bytes = f32_to_bf16_bytes(&rng.vec(conv_dim, 0.1));
    let a_log = rng.vec(num_heads, 0.4);
    let dt_bias = rng.vec(num_heads, 0.2);
    let d_skip = rng.vec(num_heads, 0.3);

    let proj_buf = ctx.device_buffer_from_slice(&proj_bytes).expect("proj");
    let conv_w_buf = ctx.device_buffer_from_slice(&conv_w_bytes).expect("cw");
    let conv_b_buf = ctx.device_buffer_from_slice(&conv_b_bytes).expect("cb");
    let a_log_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&a_log))
        .expect("alog");
    let dt_bias_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&dt_bias))
        .expect("dtb");
    let d_skip_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&d_skip))
        .expect("dskip");

    let mut prev_ref = Vec::with_capacity(batch_sz);
    let mut prev_bat = Vec::with_capacity(batch_sz);
    let mut next_ref = Vec::with_capacity(batch_sz);
    let mut next_bat = Vec::with_capacity(batch_sz);
    let mut ssm_ref = Vec::with_capacity(batch_sz);
    let mut ssm_bat = Vec::with_capacity(batch_sz);
    for _ in 0..batch_sz {
        let cs = f32_to_bf16_bytes(&rng.vec(keep * conv_dim, 0.25));
        let ss = f32_bytes(&rng.vec(num_heads * d_head * n_state, 0.15));
        prev_ref.push(ctx.device_buffer_from_slice(&cs).expect("pr"));
        prev_bat.push(ctx.device_buffer_from_slice(&cs).expect("pb"));
        next_ref.push(
            ctx.alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Host)
                .expect("nr"),
        );
        next_bat.push(
            ctx.alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Host)
                .expect("nb"),
        );
        ssm_ref.push(ctx.buffer_from_slice(&ss).expect("sr"));
        ssm_bat.push(ctx.buffer_from_slice(&ss).expect("sb"));
    }
    let xbc_ref = ctx
        .alloc_zeroed_buffer(batch_sz * conv_dim * 2, Placement::Host)
        .expect("xbc_r");
    let xbc_bat = ctx
        .alloc_zeroed_buffer(batch_sz * conv_dim * 2, Placement::Host)
        .expect("xbc_b");
    let y_ref = ctx
        .alloc_zeroed_buffer(batch_sz * d_inner * 4, Placement::Host)
        .expect("y_r");
    let y_bat = ctx
        .alloc_zeroed_buffer(batch_sz * d_inner * 4, Placement::Host)
        .expect("y_b");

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
        num_heads: num_heads as u32,
        d_head: d_head as u32,
        n_state: n_state as u32,
        n_groups: n_groups as u32,
        chunk_size: 64,
        num_chunks: 1,
        dt_min: 0.0,
        dt_max: 1e6,
    };

    let mut enc = ctx.begin_batch().expect("enc");
    for i in 0..batch_sz {
        mamba
            .conv1d_silu_bf16(
                &mut enc,
                proj_buf.slice(i * in_stride * 2, in_stride * 2).expect("p"),
                prev_ref[i].view(),
                conv_w_buf.view(),
                Some(conv_b_buf.view()),
                xbc_ref.slice(i * conv_dim * 2, conv_dim * 2).expect("x"),
                next_ref[i].view(),
                conv_p,
            )
            .expect("ref conv");
    }
    enc.barrier().expect("bar");
    for (i, sr) in ssm_ref.iter().enumerate() {
        mamba
            .ssm_step_f32(
                &mut enc,
                xbc_ref.slice(i * conv_dim * 2, conv_dim * 2).expect("x"),
                proj_buf.slice(i * in_stride * 2, in_stride * 2).expect("p"),
                a_log_buf.view(),
                dt_bias_buf.view(),
                d_skip_buf.view(),
                sr.view(),
                y_ref.slice(i * d_inner * 4, d_inner * 4).expect("y"),
                ssm_p,
            )
            .expect("ref ssm");
    }
    enc.barrier().expect("bar");
    let prev_v: Vec<_> = prev_bat.iter().map(DeviceBuffer::view).collect();
    let next_v: Vec<_> = next_bat.iter().map(DeviceBuffer::view).collect();
    let ssm_v: Vec<_> = ssm_bat.iter().map(DeviceBuffer::view).collect();
    let conv_ok = mamba
        .try_conv1d_silu_batched_bf16(
            &mut enc,
            proj_buf.view(),
            &prev_v,
            conv_w_buf.view(),
            Some(conv_b_buf.view()),
            xbc_bat.view(),
            &next_v,
            conv_p,
        )
        .expect("bat conv");
    enc.barrier().expect("bar");
    let ssm_ok = mamba
        .try_ssm_step_batched_f32(
            &mut enc,
            xbc_bat.view(),
            proj_buf.view(),
            a_log_buf.view(),
            dt_bias_buf.view(),
            d_skip_buf.view(),
            &ssm_v,
            y_bat.view(),
            ssm_p,
        )
        .expect("bat ssm");
    enc.commit_and_wait().expect("wait");

    if conv_ok {
        assert!(
            max_abs_diff(
                &read_bf16::<TestBackend>(&xbc_ref),
                &read_bf16::<TestBackend>(&xbc_bat)
            ) < 1e-4
        );
        for i in 0..batch_sz {
            assert!(
                max_abs_diff(
                    &read_bf16::<TestBackend>(&next_ref[i]),
                    &read_bf16::<TestBackend>(&next_bat[i])
                ) < 1e-4
            );
        }
    }
    if ssm_ok {
        assert!(
            max_abs_diff(
                &read_f32::<TestBackend>(&y_ref),
                &read_f32::<TestBackend>(&y_bat)
            ) < 1e-4
        );
        for i in 0..batch_sz {
            assert!(
                max_abs_diff(
                    &read_f32::<TestBackend>(&ssm_ref[i]),
                    &read_f32::<TestBackend>(&ssm_bat[i])
                ) < 1e-4
            );
        }
    }

    // 2. Batched NoPE KV Append + Split-KV FlashDecoding across heterogeneous kv_lens.
    let h_q = 16usize;
    let h_kv = 2usize;
    let hd = 128usize;
    let cap = 256usize;
    let max_splits = 8usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let start_pos: [u32; 5] = [0, 15, 63, 127, 200];
    let kv_lens: [u32; 5] = [1, 16, 64, 128, 201];
    let caps_arr = [cap as u32; 5];

    let q_all = ctx
        .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(batch_sz * h_q * hd, 0.25)))
        .expect("q");
    let k_in = ctx
        .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(batch_sz * h_kv * hd, 0.25)))
        .expect("kin");
    let v_in = ctx
        .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(batch_sz * h_kv * hd, 0.25)))
        .expect("vin");

    let mut kc_ref = Vec::with_capacity(batch_sz);
    let mut vc_ref = Vec::with_capacity(batch_sz);
    let mut kc_bat = Vec::with_capacity(batch_sz);
    let mut vc_bat = Vec::with_capacity(batch_sz);
    for _ in 0..batch_sz {
        let kb = f32_to_bf16_bytes(&rng.vec(cap * h_kv * hd, 0.25));
        let vb = f32_to_bf16_bytes(&rng.vec(cap * h_kv * hd, 0.25));
        kc_ref.push(ctx.device_buffer_from_slice(&kb).expect("kr"));
        vc_ref.push(ctx.device_buffer_from_slice(&vb).expect("vr"));
        kc_bat.push(ctx.device_buffer_from_slice(&kb).expect("kb"));
        vc_bat.push(ctx.device_buffer_from_slice(&vb).expect("vb"));
    }
    let out_ref = ctx
        .alloc_zeroed_buffer(batch_sz * h_q * hd * 2, Placement::Host)
        .expect("or");
    let out_bat = ctx
        .alloc_zeroed_buffer(batch_sz * h_q * hd * 2, Placement::Host)
        .expect("ob");
    let part_o = ctx
        .alloc_zeroed_buffer(batch_sz * h_q * max_splits * hd * 4, Placement::Device)
        .expect("po");
    let part_lse = ctx
        .alloc_zeroed_buffer(batch_sz * h_q * max_splits * 2 * 4, Placement::Device)
        .expect("pl");

    let mut enc = ctx.begin_batch().expect("enc");
    for i in 0..batch_sz {
        attn.kv_append_bf16(
            &mut enc,
            k_in.slice(i * h_kv * hd * 2, h_kv * hd * 2).expect("ki"),
            v_in.slice(i * h_kv * hd * 2, h_kv * hd * 2).expect("vi"),
            kc_ref[i].view(),
            vc_ref[i].view(),
            NopeKvAppendParams {
                num_tokens: 1,
                n_kv_heads: h_kv as u32,
                head_dim: hd as u32,
                start_pos: start_pos[i],
                capacity: cap as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )
        .expect("ref append");
    }
    enc.barrier().expect("bar");
    for i in 0..batch_sz {
        attn.gqa_attn_bf16(
            &mut enc,
            q_all.slice(i * h_q * hd * 2, h_q * hd * 2).expect("qi"),
            kc_ref[i].view(),
            vc_ref[i].view(),
            out_ref.slice(i * h_q * hd * 2, h_q * hd * 2).expect("oi"),
            NopeAttnParams {
                q_len: 1,
                kv_len: kv_lens[i],
                start_pos: start_pos[i],
                n_heads: h_q as u32,
                n_kv_heads: h_kv as u32,
                head_dim: hd as u32,
                num_splits: 1,
                group_size: 32,
                scale,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )
        .expect("ref attn");
    }
    enc.barrier().expect("bar");
    let kv_v: Vec<_> = kc_bat.iter().map(DeviceBuffer::view).collect();
    let vv_v: Vec<_> = vc_bat.iter().map(DeviceBuffer::view).collect();
    let app_ok = attn
        .try_kv_append_batched_bf16(
            &mut enc,
            k_in.view(),
            v_in.view(),
            &kv_v,
            &vv_v,
            &start_pos,
            &caps_arr,
            h_kv,
            hd,
        )
        .expect("bat append");
    enc.barrier().expect("bar");
    let att_ok = attn
        .try_gqa_decode_splitkv_batched_bf16(
            &mut enc,
            q_all.view(),
            &kv_v,
            &vv_v,
            &kv_lens,
            part_o.view(),
            part_lse.view(),
            out_bat.view(),
            h_q,
            h_kv,
            hd,
            8,
            max_splits,
            scale,
        )
        .expect("bat splitkv");
    enc.commit_and_wait().expect("wait");

    if app_ok && att_ok {
        let diff = max_abs_diff(
            &read_bf16::<TestBackend>(&out_ref),
            &read_bf16::<TestBackend>(&out_bat),
        );
        assert!(diff < 3e-3, "batched splitkv diff too large: {diff}");
    }
}

#[test]
fn test_nvfp4_w4a4_dense_and_moe_sm120_parity() {
    use tensa_ops::Nvfp4View;

    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let nvfp_ops = SharedNvfpOps::from_library(ctx.as_ref(), lib.library()).expect("nvfp");
    let moe_ops = SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("moe");
    let mut rng = Rng::new(0x5120_F404);

    let cosine_sim = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite() && y.is_finite(), "non-finite output in W4A4");
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    };

    // 1. Dense W4A4: 16x8x128 (M=4,8,12,16,32 K%128==0), 16x32x64 (M=12 K=192), 64x64x64 (M=48),
    //    and 128x128x64 (M=160, N=192, K=256)
    for (m, n, k, in_scale) in [
        (4usize, 64usize, 256usize, 0.005_f32),
        (8usize, 64usize, 256usize, 0.005_f32),
        (12, 64, 192, 0.005_f32),
        (12, 128, 256, 0.005_f32),
        (16, 192, 256, 0.005_f32),
        (32, 128, 256, 0.005_f32),
        (48, 128, 256, 0.005_f32),
        (160, 192, 256, 0.01_f32),
    ] {
        let a_bytes = f32_to_bf16_bytes(&rng.vec(m * k, 0.35));
        let (w_pk, w_sc, w_am, _) = make_modelopt_nvfp4(1, n, k, &mut rng);
        let a_b = ctx.device_buffer_from_slice(&a_bytes).expect("a");
        let pk_b = ctx.device_buffer_from_slice(&w_pk).expect("pk");
        let sc_b = ctx.device_buffer_from_slice(&w_sc).expect("sc");
        let ref_b = ctx
            .alloc_zeroed_buffer(m * n * 2, Placement::Host)
            .expect("ref");
        let w4_b = ctx
            .alloc_zeroed_buffer(m * n * 2, Placement::Host)
            .expect("w4");
        let make_view = || Nvfp4View {
            packed: pk_b.view(),
            scales: sc_b.view(),
            outer_scale: w_am[0],
            out_dim: n,
            in_dim: k,
        };
        let w4_preq_b = ctx
            .alloc_zeroed_buffer(m * n * 2, Placement::Host)
            .expect("w4_preq");
        let dense_preq_b = ctx
            .alloc_zeroed_buffer(
                tensa_ops::nvfp4_dense_preq_scratch_bytes(m, k).max(64),
                Placement::Device,
            )
            .expect("dense_preq");
        let mut enc = ctx.begin_batch().expect("enc");
        nvfp_ops
            .linear_nvfp4(&mut enc, a_b.view(), make_view(), ref_b.view(), m, false)
            .expect("ref w4a16");
        nvfp_ops
            .linear_nvfp4_w4a4(
                &mut enc,
                a_b.view(),
                make_view(),
                in_scale,
                w4_b.view(),
                m,
                false,
            )
            .expect("w4a4");
        enc.barrier().expect("bar_preq");
        nvfp_ops
            .linear_nvfp4_w4a4_preq(
                &mut enc,
                a_b.view(),
                make_view(),
                in_scale,
                w4_preq_b.view(),
                Some(dense_preq_b.view()),
                m,
                false,
            )
            .expect("w4a4 preq");
        enc.commit_and_wait().expect("wait");
        let ref_vals = read_bf16::<TestBackend>(&ref_b);
        let cos = cosine_sim(&ref_vals, &read_bf16::<TestBackend>(&w4_b));
        assert!(
            cos > 0.985,
            "dense NVFP4 W4A4 vs W4A16 cosine too low for M={m} N={n} K={k}: {cos}"
        );
        let cos_preq = cosine_sim(&ref_vals, &read_bf16::<TestBackend>(&w4_preq_b));
        assert!(
            cos_preq > 0.985,
            "dense NVFP4 W4A4 PreQ vs W4A16 cosine too low for M={m} N={n} K={k}: {cos_preq}"
        );
    }

    // 2. Grouped CSR MoE W4A4 (T=24, top_k=4, E=8, D=256, I=192) vs W4A16 reference
    let (t, k_top, e, d, inter) = (24usize, 4usize, 8usize, 256usize, 192usize);
    let pairs = t * k_top;
    let x_bytes = f32_to_bf16_bytes(&rng.vec(t * d, 0.35));
    let (w1_pk, w1_sc, w1_am, _) = make_modelopt_nvfp4(e, inter, d, &mut rng);
    let (w2_pk, w2_sc, w2_am, _) = make_modelopt_nvfp4(e, d, inter, &mut rng);
    let is1 = vec![0.005_f32; e];
    let is2 = vec![0.01_f32; e];
    let mut topk_idx = Vec::with_capacity(pairs);
    let mut topk_w = Vec::with_capacity(pairs);
    for tok in 0..t {
        for j in 0..k_top {
            topk_idx.push(((tok + j) % e) as u32);
            topk_w.push(0.25_f32);
        }
    }
    let x_b = ctx.device_buffer_from_slice(&x_bytes).expect("x");
    let w1_pk_b = ctx.device_buffer_from_slice(&w1_pk).expect("w1pk");
    let w1_sc_b = ctx.device_buffer_from_slice(&w1_sc).expect("w1sc");
    let w1_am_b = ctx
        .device_buffer_from_slice(&f32_bytes(&w1_am))
        .expect("w1am");
    let is1_b = ctx.device_buffer_from_slice(&f32_bytes(&is1)).expect("is1");
    let w2_pk_b = ctx.device_buffer_from_slice(&w2_pk).expect("w2pk");
    let w2_sc_b = ctx.device_buffer_from_slice(&w2_sc).expect("w2sc");
    let w2_am_b = ctx
        .device_buffer_from_slice(&f32_bytes(&w2_am))
        .expect("w2am");
    let is2_b = ctx.device_buffer_from_slice(&f32_bytes(&is2)).expect("is2");
    let idx_b = ctx
        .device_buffer_from_slice(&u32_bytes(&topk_idx))
        .expect("idx");
    let tw_b = ctx
        .device_buffer_from_slice(&f32_bytes(&topk_w))
        .expect("tw");
    let inter_b = ctx
        .alloc_zeroed_buffer(pairs * inter * 2, Placement::Device)
        .expect("inter");
    let tiles_b = ctx
        .alloc_zeroed_buffer(pairs * NVFP_MOE_TILE_BYTES, Placement::Device)
        .expect("tiles");
    let cnt_b = ctx.alloc_zeroed_buffer(12, Placement::Device).expect("cnt");
    let part_b = ctx
        .alloc_zeroed_buffer(pairs * d * 4, Placement::Device)
        .expect("part");
    let out_ref = ctx
        .alloc_zeroed_buffer(t * d * 4, Placement::Host)
        .expect("out_ref");
    let out_w4 = ctx
        .alloc_zeroed_buffer(t * d * 4, Placement::Host)
        .expect("out_w4");
    let out_w4_preq = ctx
        .alloc_zeroed_buffer(t * d * 4, Placement::Host)
        .expect("out_w4_preq");
    let preq_bytes = tensa_ops::nvfp4_moe_preq_scratch_bytes(t, pairs, d, inter);
    let preq_b = ctx
        .alloc_zeroed_buffer(preq_bytes, Placement::Device)
        .expect("preq");
    let p = Relu2MoeParams {
        num_tokens: t as u32,
        top_k: k_top as u32,
        hidden_dim: d as u32,
        inter_dim: inter as u32,
        num_experts: e as u32,
        group_size: 16,
        outer_denom: 1.0,
        pad0: 0,
    };
    let mut enc = ctx.begin_batch().expect("enc");
    moe_ops
        .nvfp4_moe_relu2_forward_f32(
            &mut enc,
            &nvfp_ops,
            x_b.view(),
            w1_pk_b.view(),
            w1_sc_b.view(),
            w1_am_b.view(),
            w2_pk_b.view(),
            w2_sc_b.view(),
            w2_am_b.view(),
            idx_b.view(),
            tw_b.view(),
            inter_b.view(),
            out_ref.view(),
            Some((tiles_b.view(), cnt_b.view(), part_b.view())),
            p,
        )
        .expect("moe ref");
    enc.barrier().expect("bar");
    moe_ops
        .nvfp4_moe_relu2_forward_w4a4_f32(
            &mut enc,
            &nvfp_ops,
            x_b.view(),
            w1_pk_b.view(),
            w1_sc_b.view(),
            w1_am_b.view(),
            w2_pk_b.view(),
            w2_sc_b.view(),
            w2_am_b.view(),
            Some((is1_b.view(), is2_b.view())),
            idx_b.view(),
            tw_b.view(),
            inter_b.view(),
            out_w4.view(),
            Some((tiles_b.view(), cnt_b.view(), part_b.view())),
            p,
        )
        .expect("moe w4a4");
    enc.barrier().expect("bar2");
    moe_ops
        .nvfp4_moe_relu2_forward_w4a4_preq_f32(
            &mut enc,
            &nvfp_ops,
            x_b.view(),
            w1_pk_b.view(),
            w1_sc_b.view(),
            w1_am_b.view(),
            w2_pk_b.view(),
            w2_sc_b.view(),
            w2_am_b.view(),
            Some((is1_b.view(), is2_b.view())),
            idx_b.view(),
            tw_b.view(),
            inter_b.view(),
            out_w4_preq.view(),
            Some((tiles_b.view(), cnt_b.view(), part_b.view())),
            Some(preq_b.view()),
            p,
        )
        .expect("moe w4a4 preq");
    enc.commit_and_wait().expect("wait");
    let ref_vals = read_f32::<TestBackend>(&out_ref);
    let cos = cosine_sim(&ref_vals, &read_f32::<TestBackend>(&out_w4));
    assert!(
        cos > 0.96,
        "grouped MoE NVFP4 W4A4 vs W4A16 cosine too low: {cos}"
    );
    let cos_preq = cosine_sim(&ref_vals, &read_f32::<TestBackend>(&out_w4_preq));
    assert!(
        cos_preq > 0.97,
        "grouped MoE NVFP4 pre-quantized W4A4 vs W4A16 cosine too low: {cos_preq}"
    );

    // 3. Batched-decode SIMT cnt=9..=16 path (T=12 all routed to experts 0..4 => cnt=12 per expert)
    //    vs W4A16 ungrouped reference (regression test for cnt<16 clamp!).
    let (t_b, k_b, e_b) = (12usize, 4usize, 8usize);
    let pairs_b = t_b * k_b;
    let mut idx_b12 = Vec::with_capacity(pairs_b);
    let mut tw_b12 = Vec::with_capacity(pairs_b);
    for _tok in 0..t_b {
        for j in 0..k_b {
            idx_b12.push(j as u32);
            tw_b12.push(0.25_f32);
        }
    }
    let idx_b12_buf = ctx
        .device_buffer_from_slice(&u32_bytes(&idx_b12))
        .expect("idx_b12");
    let tw_b12_buf = ctx
        .device_buffer_from_slice(&f32_bytes(&tw_b12))
        .expect("tw_b12");
    let out_simt = ctx
        .alloc_zeroed_buffer(t_b * d * 4, Placement::Host)
        .expect("out_simt");
    let out_simt_ref = ctx
        .alloc_zeroed_buffer(t_b * d * 4, Placement::Host)
        .expect("out_simt_ref");
    let p_b = Relu2MoeParams {
        num_tokens: t_b as u32,
        top_k: k_b as u32,
        hidden_dim: d as u32,
        inter_dim: inter as u32,
        num_experts: e_b as u32,
        group_size: 16,
        outer_denom: 1.0,
        pad0: 0,
    };
    let mut enc2 = ctx.begin_batch().expect("enc2");
    moe_ops
        .nvfp4_moe_relu2_forward_f32(
            &mut enc2,
            &nvfp_ops,
            x_b.slice(0, t_b * d * 2).expect("xb"),
            w1_pk_b.view(),
            w1_sc_b.view(),
            w1_am_b.view(),
            w2_pk_b.view(),
            w2_sc_b.view(),
            w2_am_b.view(),
            idx_b12_buf.view(),
            tw_b12_buf.view(),
            inter_b.slice(0, pairs_b * inter * 2).expect("intb"),
            out_simt_ref.view(),
            None,
            p_b,
        )
        .expect("simt ref");
    enc2.barrier().expect("bar3");
    moe_ops
        .nvfp4_moe_relu2_forward_w4a4_f32(
            &mut enc2,
            &nvfp_ops,
            x_b.slice(0, t_b * d * 2).expect("xb"),
            w1_pk_b.view(),
            w1_sc_b.view(),
            w1_am_b.view(),
            w2_pk_b.view(),
            w2_sc_b.view(),
            w2_am_b.view(),
            Some((is1_b.view(), is2_b.view())),
            idx_b12_buf.view(),
            tw_b12_buf.view(),
            inter_b.slice(0, pairs_b * inter * 2).expect("intb"),
            out_simt.view(),
            Some((
                tiles_b.slice(0, pairs_b * NVFP_MOE_TILE_BYTES).expect("tb"),
                cnt_b.view(),
                part_b.slice(0, pairs_b * d * 4).expect("pb"),
            )),
            p_b,
        )
        .expect("simt grouped");
    enc2.commit_and_wait().expect("wait2");
    let cos_simt = cosine_sim(
        &read_f32::<TestBackend>(&out_simt_ref),
        &read_f32::<TestBackend>(&out_simt),
    );
    assert!(
        cos_simt > 0.999,
        "grouped MoE NVFP4 SIMT cnt<=16 vs ungrouped ref cosine too low: {cos_simt}"
    );

    // 4. Large-T 64x128 pre-quantized W4A4 grouped MoE (T=260, pad0=64, zero SIMT launch)
    let (t_lg, k_lg, e_lg) = (260usize, 2usize, 8usize);
    let pairs_lg = t_lg * k_lg;
    let x_lg_f32 = rng.vec(t_lg * d, 0.5);
    let x_lg_b = ctx
        .device_buffer_from_slice(&f32_to_bf16_bytes(&x_lg_f32))
        .expect("x_lg");
    let mut idx_lg = Vec::with_capacity(pairs_lg);
    let mut tw_lg = Vec::with_capacity(pairs_lg);
    for tok in 0..t_lg {
        let e0 = (tok * 3) % e_lg;
        let e1 = (e0 + 1 + (tok % (e_lg - 1))) % e_lg;
        idx_lg.push(e0 as u32);
        idx_lg.push(e1 as u32);
        tw_lg.push(0.6);
        tw_lg.push(0.4);
    }
    let idx_lg_b = ctx
        .device_buffer_from_slice(&u32_bytes(&idx_lg))
        .expect("idx_lg");
    let tw_lg_b = ctx
        .device_buffer_from_slice(&f32_bytes(&tw_lg))
        .expect("tw_lg");
    let inter_lg_b = ctx
        .alloc_zeroed_buffer(pairs_lg * inter * 2, Placement::Device)
        .expect("inter_lg");
    let tiles_lg_b = ctx
        .alloc_zeroed_buffer(pairs_lg * NVFP_MOE_TILE_BYTES, Placement::Device)
        .expect("tiles_lg");
    let part_lg_b = ctx
        .alloc_zeroed_buffer(pairs_lg * d * 4, Placement::Device)
        .expect("part_lg");
    let preq_lg_b = ctx
        .alloc_zeroed_buffer(
            tensa_ops::nvfp4_moe_preq_scratch_bytes(t_lg, pairs_lg, d, inter),
            Placement::Device,
        )
        .expect("preq_lg");
    let out_lg_ref = ctx
        .alloc_zeroed_buffer(t_lg * d * 4, Placement::Host)
        .expect("out_lg_ref");
    let out_lg_64x128 = ctx
        .alloc_zeroed_buffer(t_lg * d * 4, Placement::Host)
        .expect("out_lg_64x128");
    let p_lg = Relu2MoeParams {
        num_tokens: t_lg as u32,
        top_k: k_lg as u32,
        hidden_dim: d as u32,
        inter_dim: inter as u32,
        num_experts: e_lg as u32,
        group_size: 16,
        outer_denom: 1.0,
        pad0: 0,
    };
    let mut enc3 = ctx.begin_batch().expect("enc3");
    moe_ops
        .nvfp4_moe_relu2_forward_f32(
            &mut enc3,
            &nvfp_ops,
            x_lg_b.view(),
            w1_pk_b.view(),
            w1_sc_b.view(),
            w1_am_b.view(),
            w2_pk_b.view(),
            w2_sc_b.view(),
            w2_am_b.view(),
            idx_lg_b.view(),
            tw_lg_b.view(),
            inter_lg_b.view(),
            out_lg_ref.view(),
            None,
            p_lg,
        )
        .expect("lg ref");
    enc3.barrier().expect("bar_lg");
    moe_ops
        .nvfp4_moe_relu2_forward_w4a4_preq_f32(
            &mut enc3,
            &nvfp_ops,
            x_lg_b.view(),
            w1_pk_b.view(),
            w1_sc_b.view(),
            w1_am_b.view(),
            w2_pk_b.view(),
            w2_sc_b.view(),
            w2_am_b.view(),
            Some((is1_b.view(), is2_b.view())),
            idx_lg_b.view(),
            tw_lg_b.view(),
            inter_lg_b.view(),
            out_lg_64x128.view(),
            Some((tiles_lg_b.view(), cnt_b.view(), part_lg_b.view())),
            Some(preq_lg_b.view()),
            p_lg,
        )
        .expect("lg 64x128");
    enc3.commit_and_wait().expect("wait3");
    let cos_64x128 = cosine_sim(
        &read_f32::<TestBackend>(&out_lg_ref),
        &read_f32::<TestBackend>(&out_lg_64x128),
    );
    assert!(
        cos_64x128 > 0.97,
        "grouped MoE NVFP4 preq 64x128 vs W4A16 ref cosine too low: {cos_64x128}"
    );
}

#[test]
fn test_add3_rmsnorm_opt_fp4_matches_reference_on_all_backends() {
    let ctx = new_test_ctx();
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let nvfp_ops = SharedNvfpOps::from_library(ctx.as_ref(), lib.library()).expect("nvfp ops");
    let moe_ops =
        SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("relu2 moe ops");

    let mut rng = Rng::new(0xA100_5EED);
    let (t, d) = (16usize, 256usize);
    let eps = 1e-5_f32;
    let hidden_f32 = bf16_bytes_to_f32(&f32_to_bf16_bytes(&rng.vec(t * d, 0.5)));
    let routed_f32 = rng.vec(t * d, 0.4);
    let shared_f32 = bf16_bytes_to_f32(&f32_to_bf16_bytes(&rng.vec(t * d, 0.3)));
    let norm_w_f32 = bf16_bytes_to_f32(&f32_to_bf16_bytes(&rng.vec(d, 0.8)));

    let mut exp_hidden = vec![0.0_f32; t * d];
    let mut exp_norm = vec![0.0_f32; t * d];
    for row in 0..t {
        let base = row * d;
        let mut ss = 0.0_f32;
        for c in 0..d {
            let h =
                bf16::from_f32(hidden_f32[base + c] + routed_f32[base + c] + shared_f32[base + c])
                    .to_f32();
            exp_hidden[base + c] = h;
            ss += h * h;
        }
        let rstd = 1.0_f32 / (ss / d as f32 + eps).sqrt();
        for c in 0..d {
            exp_norm[base + c] =
                bf16::from_f32(exp_hidden[base + c] * rstd * norm_w_f32[c]).to_f32();
        }
    }

    let hidden_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&hidden_f32))
        .expect("hidden");
    let routed_b = ctx.buffer_from_slice(&routed_f32).expect("routed");
    let shared_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&shared_f32))
        .expect("shared");
    let norm_w_b = ctx
        .buffer_from_slice(&f32_to_bf16_bytes(&norm_w_f32))
        .expect("norm_w");
    let norm_out_b = ctx
        .alloc_zeroed_buffer(t * d * 2, Placement::Host)
        .expect("norm_out");
    let fp4_bytes = tensa_ops::nvfp4_dense_preq_scratch_bytes(t, d);
    let fp4_b = ctx
        .alloc_zeroed_buffer(fp4_bytes, Placement::Device)
        .expect("fp4");

    let mut enc = ctx.begin_batch().expect("batch");
    let used_fp4 = moe_ops
        .add3_f32_bf16_rmsnorm_opt_fp4_bf16(
            &mut enc,
            hidden_b.view(),
            routed_b.view(),
            Some(shared_b.view()),
            norm_w_b.view(),
            norm_out_b.view(),
            Some(fp4_b.view()),
            t,
            d,
            eps,
        )
        .expect("add3_rmsnorm_opt_fp4");
    enc.commit_and_wait().expect("wait");

    assert_eq!(
        used_fp4,
        nvfp_ops.has_sm120_w4a4(),
        "add3_f32_bf16_rmsnorm_opt_fp4_bf16 must emit FP4 iff SM120a W4A4 is active"
    );
    let got_hidden = read_bf16::<TestBackend>(&hidden_b);
    let got_norm = read_bf16::<TestBackend>(&norm_out_b);
    let diff_h = max_abs_diff(&exp_hidden, &got_hidden);
    let diff_n = max_abs_diff(&exp_norm, &got_norm);
    assert!(diff_h < 2e-2, "hidden mismatch: max_abs={diff_h}");
    assert!(diff_n < 2e-2, "norm_out mismatch: max_abs={diff_n}");
}

#[test]
fn test_nvfp4_marlin_dense_and_moe_parity() {
    let ctx = new_test_ctx();
    if ctx.caps().kind != tensa_core::DeviceKind::Cuda || !ctx.caps().has_matrix_units {
        return;
    }
    let lib = SharedOpsLibrary::load(Arc::clone(&ctx)).expect("shared ops lib");
    let nvfp_ops = SharedNvfpOps::from_library(ctx.as_ref(), lib.library()).expect("nvfp ops");
    let moe_ops =
        SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("relu2 moe ops");

    // 1. Dense Marlin NVFP4 parity across M=1 (qmv_b1), M=4, 16 (m16_tc + m16n32_tc with 3-stage
    //    cp.async BF16 & tail K), and M=192, N=1856 (64x128_tc with non-128-multiple N).
    for &(m, n, k) in &[
        (1usize, 256usize, 320usize),
        (1, 256, 576),
        (4, 256, 320),
        (16, 512, 576),
        (16, 3712, 320),
        (192, 1856, 256),
    ] {
        let mut rng = Rng::new(0x51a7_9e31_u64 ^ ((m as u64) << 16) ^ (n as u64));
        let a_bytes = f32_to_bf16_bytes(&rng.vec(m * k, 0.5));
        let (w_pk, w_sc, w_am, _) = make_modelopt_nvfp4(1, n, k, &mut rng);
        let outer_scale = w_am[0];
        let (wm_pk, wm_sc) =
            tensa_ops::repack_nvfp4_marlin_2d(&w_pk, &w_sc, n, k).expect("repack dense");

        let a_b = ctx.device_buffer_from_slice(&a_bytes).expect("a");
        let w_pk_b = ctx.device_buffer_from_slice(&w_pk).expect("w_pk");
        let w_sc_b = ctx.device_buffer_from_slice(&w_sc).expect("w_sc");
        let wm_pk_b = ctx.device_buffer_from_slice(&wm_pk).expect("wm_pk");
        let wm_sc_b = ctx.device_buffer_from_slice(&wm_sc).expect("wm_sc");
        let ref_b = ctx
            .alloc_zeroed_buffer(m * n * 2, Placement::Host)
            .expect("ref");
        let got_b = ctx
            .alloc_zeroed_buffer(m * n * 2, Placement::Host)
            .expect("got");

        let mut enc = ctx.begin_batch().expect("enc");
        nvfp_ops
            .linear_nvfp4(
                &mut enc,
                a_b.view(),
                tensa_ops::Nvfp4View {
                    packed: w_pk_b.view(),
                    scales: w_sc_b.view(),
                    outer_scale,
                    out_dim: n,
                    in_dim: k,
                },
                ref_b.view(),
                m,
                false,
            )
            .expect("raw linear_nvfp4");
        enc.barrier().expect("bar");
        nvfp_ops
            .linear_nvfp4_marlin(
                &mut enc,
                a_b.view(),
                tensa_ops::Nvfp4View {
                    packed: wm_pk_b.view(),
                    scales: wm_sc_b.view(),
                    outer_scale,
                    out_dim: n,
                    in_dim: k,
                },
                got_b.view(),
                m,
                false,
            )
            .expect("marlin linear_nvfp4");
        enc.commit_and_wait().expect("wait");

        let ref_v = read_bf16::<TestBackend>(&ref_b);
        let got_v = read_bf16::<TestBackend>(&got_b);
        let diff = max_abs_diff(&ref_v, &got_v);
        assert!(
            diff < 5e-2,
            "Marlin dense NVFP4 parity M={m} N={n} K={k}: max_abs={diff}"
        );
    }

    // 2. Grouped MoE Marlin NVFP4 parity across T=1 (b1), T=8 (16x64), and T=128 (64x128).
    let (e, top_k, d, inter) = (4usize, 2usize, 256usize, 256usize);
    let mut rng = Rng::new(0x77b1_c409_u64);
    let (w1_raw, ws1_raw, am1, _) = make_modelopt_nvfp4(e, inter, d, &mut rng);
    let (w2_raw, ws2_raw, am2, _) = make_modelopt_nvfp4(e, d, inter, &mut rng);
    let mut w1_mar = Vec::with_capacity(w1_raw.len());
    let mut ws1_mar = Vec::with_capacity(ws1_raw.len());
    let mut w2_mar = Vec::with_capacity(w2_raw.len());
    let mut ws2_mar = Vec::with_capacity(ws2_raw.len());
    let w1_stride = inter * (d / 2);
    let ws1_stride = inter * (d / 16);
    let w2_stride = d * (inter / 2);
    let ws2_stride = d * (inter / 16);
    for ei in 0..e {
        let (mpk, msc) = tensa_ops::repack_nvfp4_marlin_2d(
            &w1_raw[ei * w1_stride..(ei + 1) * w1_stride],
            &ws1_raw[ei * ws1_stride..(ei + 1) * ws1_stride],
            inter,
            d,
        )
        .expect("repack w1");
        w1_mar.extend_from_slice(&mpk);
        ws1_mar.extend_from_slice(&msc);
        let (mpk2, msc2) = tensa_ops::repack_nvfp4_marlin_2d(
            &w2_raw[ei * w2_stride..(ei + 1) * w2_stride],
            &ws2_raw[ei * ws2_stride..(ei + 1) * ws2_stride],
            d,
            inter,
        )
        .expect("repack w2");
        w2_mar.extend_from_slice(&mpk2);
        ws2_mar.extend_from_slice(&msc2);
    }
    let w1_rb = ctx.device_buffer_from_slice(&w1_raw).expect("w1_r");
    let ws1_rb = ctx.device_buffer_from_slice(&ws1_raw).expect("ws1_r");
    let w1_mb = ctx.device_buffer_from_slice(&w1_mar).expect("w1_m");
    let ws1_mb = ctx.device_buffer_from_slice(&ws1_mar).expect("ws1_m");
    let am1_b = ctx.device_buffer_from_slice(&f32_bytes(&am1)).expect("am1");
    let w2_rb = ctx.device_buffer_from_slice(&w2_raw).expect("w2_r");
    let ws2_rb = ctx.device_buffer_from_slice(&ws2_raw).expect("ws2_r");
    let w2_mb = ctx.device_buffer_from_slice(&w2_mar).expect("w2_m");
    let ws2_mb = ctx.device_buffer_from_slice(&ws2_mar).expect("ws2_m");
    let am2_b = ctx.device_buffer_from_slice(&f32_bytes(&am2)).expect("am2");

    for &t in &[1usize, 8usize, 128usize] {
        let pairs = t * top_k;
        let x_bytes = f32_to_bf16_bytes(&rng.vec(t * d, 0.5));
        let topk_idx: Vec<u32> = (0..t)
            .flat_map(|i| [(i % e) as u32, ((i + 1) % e) as u32])
            .collect();
        let topk_w: Vec<f32> = vec![0.6; pairs];

        let x_b = ctx.device_buffer_from_slice(&x_bytes).expect("x");
        let idx_b = ctx
            .device_buffer_from_slice(&u32_bytes(&topk_idx))
            .expect("idx");
        let tw_b = ctx
            .device_buffer_from_slice(&f32_bytes(&topk_w))
            .expect("tw");
        let inter_b = ctx
            .alloc_zeroed_buffer(pairs * inter * 2, Placement::Device)
            .expect("inter");
        let tiles_b = ctx
            .alloc_zeroed_buffer(pairs * NVFP_MOE_TILE_BYTES, Placement::Device)
            .expect("tiles");
        let tcnt_b = ctx
            .alloc_zeroed_buffer(12, Placement::Device)
            .expect("tcnt");
        let part_b = ctx
            .alloc_zeroed_buffer(pairs * d * 4, Placement::Device)
            .expect("part");
        let out_ref = ctx
            .alloc_zeroed_buffer(t * d * 4, Placement::Host)
            .expect("out_ref");
        let out_got = ctx
            .alloc_zeroed_buffer(t * d * 4, Placement::Host)
            .expect("out_got");

        let p = Relu2MoeParams {
            num_tokens: t as u32,
            top_k: top_k as u32,
            hidden_dim: d as u32,
            inter_dim: inter as u32,
            num_experts: e as u32,
            group_size: 16,
            outer_denom: 1.0,
            pad0: 0,
        };
        let grouped = (t >= 2).then(|| (tiles_b.view(), tcnt_b.view(), part_b.view()));
        let mut enc = ctx.begin_batch().expect("enc");
        moe_ops
            .nvfp4_moe_relu2_forward_f32(
                &mut enc,
                &nvfp_ops,
                x_b.view(),
                w1_rb.view(),
                ws1_rb.view(),
                am1_b.view(),
                w2_rb.view(),
                ws2_rb.view(),
                am2_b.view(),
                idx_b.view(),
                tw_b.view(),
                inter_b.view(),
                out_ref.view(),
                grouped,
                p,
            )
            .expect("raw moe");
        enc.barrier().expect("bar");
        moe_ops
            .nvfp4_moe_relu2_marlin_forward_f32(
                &mut enc,
                x_b.view(),
                w1_mb.view(),
                ws1_mb.view(),
                am1_b.view(),
                w2_mb.view(),
                ws2_mb.view(),
                am2_b.view(),
                idx_b.view(),
                tw_b.view(),
                inter_b.view(),
                out_got.view(),
                grouped,
                p,
            )
            .expect("marlin moe");
        enc.commit_and_wait().expect("wait");

        let ref_v = read_f32::<TestBackend>(&out_ref);
        let got_v = read_f32::<TestBackend>(&out_got);
        let diff = max_abs_diff(&ref_v, &got_v);
        assert!(diff < 5e-2, "Marlin MoE NVFP4 parity T={t}: max_abs={diff}");
    }
}
