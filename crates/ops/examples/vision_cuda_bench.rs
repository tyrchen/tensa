//! Micro-benchmark and multi-scale UNet LoRA step benchmark for `tensa-ops` CUDA 2D vision
//! forward & backward kernels on NVIDIA GPUs (A100 / H100 / L40S).
//!
//! Run on a CUDA host with:
//! `cargo run --release -p tensa-ops --no-default-features --features cuda,train,train-vision,infer-bf16,infer-f32 --example vision_cuda_bench`
#![allow(
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

#[cfg(not(feature = "cuda"))]
fn main() {
    println!("Build with `--features cuda` on an NVIDIA GPU host to run vision_cuda_bench.");
}

#[cfg(feature = "cuda")]
fn main() {
    use std::{sync::Arc, time::Instant};

    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_cuda::CudaContext;
    use tensa_ops::{
        Conv2dSpec, SharedVisionOps, SharedVisionTrainOps, VisionActivation, VisionBackend,
        VisionTrainBackend,
    };

    let dev = Arc::new(CudaContext::with_ordinal(0).expect("open CUDA device 0"));
    let fwd = dev.load_vision_ops().expect("load SharedVisionOps");
    let bwd = dev
        .load_vision_train_ops()
        .expect("load SharedVisionTrainOps");
    let caps = dev.caps();
    println!(
        "Device: {} | SM {:?} | {} SMs | matrix_units={}",
        dev.device_name(),
        caps.compute_capability,
        caps.compute_units,
        caps.has_matrix_units
    );

    fn bench_op(label: &str, warmup: usize, iters: usize, mut f: impl FnMut()) -> f64 {
        for _ in 0..warmup {
            f();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("  {label:<44}: {ms:8.3} ms");
        ms
    }

    let batch = 4_usize;
    let rank = 32_usize;

    // Reusable scratch sized for max layer (B=4, 128x128, C=128 or 64x64, C=256 or 32x32, C=512).
    let max_col = (batch * 128 * 128 * 128 * 9)
        .max(batch * 64 * 64 * 256 * 9)
        .max(batch * 32 * 32 * 512 * 9);
    let max_gemm = (batch * 128 * 128 * 128)
        .max(batch * 64 * 64 * 256)
        .max(batch * 32 * 32 * 512);
    let col = dev
        .alloc_zeroed_buffer(max_col * 4, Placement::Device)
        .unwrap();
    let gemm = dev
        .alloc_zeroed_buffer(max_gemm * 4, Placement::Device)
        .unwrap();
    let dcol = dev
        .alloc_zeroed_buffer(max_col * 4, Placement::Device)
        .unwrap();
    let lora_h = dev
        .alloc_zeroed_buffer(batch * 128 * 128 * rank * 4, Placement::Device)
        .unwrap();
    let lora_dh = dev
        .alloc_zeroed_buffer(batch * 128 * 128 * rank * 4, Placement::Device)
        .unwrap();

    println!("\n=== 1. Per-Op Breakdown (B={batch}, rank={rank}) ===");

    // Conv2d 3x3 s1p1 shapes matching 128x128 UNet stages
    for &(h, c_in, c_out, label) in &[
        (128_usize, 64_usize, 64_usize, "conv3x3 B4 128x128 64->64"),
        (64, 128, 128, "conv3x3 B4  64x64 128->128"),
        (32, 256, 256, "conv3x3 B4  32x32 256->256"),
        (16, 512, 512, "conv3x3 B4  16x16 512->512"),
    ] {
        let spec = Conv2dSpec {
            batch,
            c_in,
            c_out,
            h_in: h,
            w_in: h,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let x = dev
            .alloc_zeroed_buffer(batch * c_in * h * h * 4, Placement::Device)
            .unwrap();
        let y = dev
            .alloc_zeroed_buffer(batch * c_out * h * h * 4, Placement::Device)
            .unwrap();
        let dy = dev
            .alloc_zeroed_buffer(batch * c_out * h * h * 4, Placement::Device)
            .unwrap();
        let dx = dev
            .alloc_zeroed_buffer(batch * c_in * h * h * 4, Placement::Device)
            .unwrap();
        let w = dev
            .alloc_zeroed_buffer(c_out * c_in * 9 * 4, Placement::Device)
            .unwrap();
        let bias = dev
            .alloc_zeroed_buffer(c_out * 4, Placement::Device)
            .unwrap();
        // LoRA weights as Placement::Host (matching real trainer checkpoint/export layout!)
        let lora_a = dev
            .alloc_zeroed_buffer(rank * c_in * 9 * 4, Placement::Host)
            .unwrap();
        let lora_b = dev
            .alloc_zeroed_buffer(c_out * rank * 4, Placement::Host)
            .unwrap();
        let d_lora_a = dev
            .alloc_zeroed_buffer(rank * c_in * 9 * 4, Placement::Host)
            .unwrap();
        let d_lora_b = dev
            .alloc_zeroed_buffer(c_out * rank * 4, Placement::Host)
            .unwrap();

        bench_op(
            &format!("{label} fwd (base)"),
            3,
            20,
            || {
                let mut cmd = dev.begin_batch().unwrap();
                fwd.conv2d_nchw_f32(
                    &mut cmd,
                    x.view(),
                    w.view(),
                    Some(bias.view()),
                    y.view(),
                    col.view(),
                    gemm.view(),
                    spec,
                    VisionActivation::None,
                )
                .unwrap();
                cmd.commit_and_wait().unwrap();
            },
        );

        bench_op(
            &format!("{label} lora_fwd (Host LoRA)"),
            3,
            20,
            || {
                let mut cmd = dev.begin_batch().unwrap();
                bwd.lora_conv2d_fwd_f32(
                    &fwd,
                    &mut cmd,
                    x.view(),
                    w.view(),
                    Some(bias.view()),
                    lora_a.view(),
                    lora_b.view(),
                    y.view(),
                    col.view(),
                    gemm.view(),
                    lora_h.view(),
                    spec,
                    rank,
                    1.0,
                    VisionActivation::None,
                )
                .unwrap();
                cmd.commit_and_wait().unwrap();
            },
        );

        bench_op(
            &format!("{label} lora_bwd (Host LoRA)"),
            3,
            20,
            || {
                let mut cmd = dev.begin_batch().unwrap();
                bwd.lora_conv2d_bwd_f32(
                    &fwd,
                    &mut cmd,
                    x.view(),
                    dy.view(),
                    w.view(),
                    lora_a.view(),
                    lora_b.view(),
                    dx.view(),
                    d_lora_a.view(),
                    d_lora_b.view(),
                    col.view(),
                    gemm.view(),
                    dcol.view(),
                    lora_h.view(),
                    lora_dh.view(),
                    spec,
                    rank,
                    1.0,
                    0.0,
                    1.0,
                )
                .unwrap();
                cmd.commit_and_wait().unwrap();
            },
        );

        // Component breakdown for the 64x64 128->128 representative layer
        if h == 64 {
            bench_op(
                "  -> im2col_nchw_f32 (64x64 C=128)",
                3,
                30,
                || {
                    let mut cmd = dev.begin_batch().unwrap();
                    fwd.im2col_nchw_f32(&mut cmd, x.view(), col.view(), spec)
                        .unwrap();
                    cmd.commit_and_wait().unwrap();
                },
            );
            bench_op(
                "  -> col2im_nchw_f32 (64x64 C=128)",
                3,
                30,
                || {
                    let mut cmd = dev.begin_batch().unwrap();
                    bwd.col2im_nchw_f32(&mut cmd, dcol.view(), dx.view(), spec, 0.0)
                        .unwrap();
                    cmd.commit_and_wait().unwrap();
                },
            );
            bench_op(
                "  -> nchw_to_nhwc_f32 (64x64 C=128)",
                3,
                30,
                || {
                    let mut cmd = dev.begin_batch().unwrap();
                    fwd.nchw_to_nhwc_f32(&mut cmd, dy.view(), gemm.view(), batch, c_out, h * h)
                        .unwrap();
                    cmd.commit_and_wait().unwrap();
                },
            );
            bench_op(
                "  -> nhwc_to_nchw_f32 (64x64 C=128)",
                3,
                30,
                || {
                    let mut cmd = dev.begin_batch().unwrap();
                    fwd.nhwc_to_nchw_f32(
                        &mut cmd,
                        gemm.view(),
                        y.view(),
                        batch,
                        c_out,
                        h * h,
                        VisionActivation::None,
                    )
                    .unwrap();
                    cmd.commit_and_wait().unwrap();
                },
            );
            bench_op(
                "  -> linear_f32 GEMM (M=16384 K=1152 N=128)",
                3,
                30,
                || {
                    let mut cmd = dev.begin_batch().unwrap();
                    fwd.linear_f32(
                        &mut cmd,
                        col.view(),
                        w.view(),
                        Some(bias.view()),
                        gemm.view(),
                        batch * h * h,
                        c_in * 9,
                        c_out,
                    )
                    .unwrap();
                    cmd.commit_and_wait().unwrap();
                },
            );
            bench_op(
                "  -> f32_gemm_nn dX (M=16384 K=128 N=1152)",
                3,
                30,
                || {
                    let mut cmd = dev.begin_batch().unwrap();
                    bwd.f32_gemm_nn(
                        &mut cmd,
                        gemm.view(),
                        w.view(),
                        dcol.view(),
                        batch * h * h,
                        c_out,
                        c_in * 9,
                        1.0,
                        0.0,
                    )
                    .unwrap();
                    cmd.commit_and_wait().unwrap();
                },
            );
        }
    }

    // GroupNorm fwd & bwd
    {
        let (h, c, groups) = (128_usize, 64_usize, 32_usize);
        let x = dev
            .alloc_zeroed_buffer(batch * c * h * h * 4, Placement::Device)
            .unwrap();
        let dy = dev
            .alloc_zeroed_buffer(batch * c * h * h * 4, Placement::Device)
            .unwrap();
        let y = dev
            .alloc_zeroed_buffer(batch * c * h * h * 4, Placement::Device)
            .unwrap();
        let gw = dev.alloc_zeroed_buffer(c * 4, Placement::Device).unwrap();
        let gb = dev.alloc_zeroed_buffer(c * 4, Placement::Device).unwrap();
        bench_op(
            "group_norm_f32 B4 128x128 C=64 G=32",
            3,
            30,
            || {
                let mut cmd = dev.begin_batch().unwrap();
                fwd.group_norm_f32(
                    &mut cmd,
                    x.view(),
                    Some(gw.view()),
                    Some(gb.view()),
                    y.view(),
                    batch,
                    c,
                    h * h,
                    groups,
                    1e-5,
                    VisionActivation::Silu,
                )
                .unwrap();
                cmd.commit_and_wait().unwrap();
            },
        );
        bench_op(
            "group_norm_bwd_f32 B4 128x128 C=64 G=32",
            3,
            30,
            || {
                let mut cmd = dev.begin_batch().unwrap();
                bwd.group_norm_bwd_f32(
                    &mut cmd,
                    x.view(),
                    dy.view(),
                    Some(gw.view()),
                    y.view(),
                    batch,
                    c,
                    h * h,
                    groups,
                    1e-5,
                    0.0,
                )
                .unwrap();
                cmd.commit_and_wait().unwrap();
            },
        );
    }

    // MHA SDPA fwd & bwd (head_dim=32 AND head_dim=64, q_len=1024)
    for &(heads, hd, seq, label) in &[
        (8_usize, 32_usize, 1024_usize, "mha_sdpa B4 H8 D32 S1024"),
        (8, 64, 1024, "mha_sdpa B4 H8 D64 S1024"),
        (8, 64, 256, "mha_sdpa B4 H8 D64 S256"),
    ] {
        let dim = heads * hd;
        let q = dev
            .alloc_zeroed_buffer(batch * seq * dim * 4, Placement::Device)
            .unwrap();
        let k = dev
            .alloc_zeroed_buffer(batch * seq * dim * 4, Placement::Device)
            .unwrap();
        let v = dev
            .alloc_zeroed_buffer(batch * seq * dim * 4, Placement::Device)
            .unwrap();
        let out = dev
            .alloc_zeroed_buffer(batch * seq * dim * 4, Placement::Device)
            .unwrap();
        let dout = dev
            .alloc_zeroed_buffer(batch * seq * dim * 4, Placement::Device)
            .unwrap();
        let dq = dev
            .alloc_zeroed_buffer(batch * seq * dim * 4, Placement::Device)
            .unwrap();
        let dk = dev
            .alloc_zeroed_buffer(batch * seq * dim * 4, Placement::Device)
            .unwrap();
        let dv = dev
            .alloc_zeroed_buffer(batch * seq * dim * 4, Placement::Device)
            .unwrap();
        let lse = dev
            .alloc_zeroed_buffer(batch * heads * seq * 4, Placement::Device)
            .unwrap();
        let delta = dev
            .alloc_zeroed_buffer(batch * heads * seq * 4, Placement::Device)
            .unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        bench_op(
            &format!("{label} fwd"),
            3,
            20,
            || {
                let mut cmd = dev.begin_batch().unwrap();
                fwd.mha_sdpa_f32(
                    &mut cmd,
                    q.view(),
                    k.view(),
                    v.view(),
                    out.view(),
                    batch,
                    heads,
                    seq,
                    seq,
                    hd,
                    scale,
                )
                .unwrap();
                cmd.commit_and_wait().unwrap();
            },
        );
        bench_op(
            &format!("{label} bwd"),
            3,
            20,
            || {
                let mut cmd = dev.begin_batch().unwrap();
                bwd.mha_sdpa_bwd_f32(
                    &mut cmd,
                    q.view(),
                    k.view(),
                    v.view(),
                    out.view(),
                    dout.view(),
                    dq.view(),
                    dk.view(),
                    dv.view(),
                    lse.view(),
                    delta.view(),
                    batch,
                    heads,
                    seq,
                    seq,
                    hd,
                    scale,
                )
                .unwrap();
                cmd.commit_and_wait().unwrap();
            },
        );
    }

    // 2. Full 4-stage UNet LoRA ResBlock + Attention Fwd+Bwd Step (matches companion PyTorch bench!)
    println!("\n=== 2. Full Multi-Scale 128x128 UNet LoRA Fwd+Bwd Step (B={batch}, rank={rank}) ===");
    struct Stage {
        h: usize,
        c: usize,
        blocks: usize,
        has_attn: bool,
        heads: usize,
        x: <CudaContext as Backend>::Buffer,
        h1: <CudaContext as Backend>::Buffer,
        h2: <CudaContext as Backend>::Buffer,
        y: <CudaContext as Backend>::Buffer,
        dy: <CudaContext as Backend>::Buffer,
        dx: <CudaContext as Backend>::Buffer,
        gn_w: <CudaContext as Backend>::Buffer,
        gn_b: <CudaContext as Backend>::Buffer,
        w1: <CudaContext as Backend>::Buffer,
        b1: <CudaContext as Backend>::Buffer,
        w2: <CudaContext as Backend>::Buffer,
        b2: <CudaContext as Backend>::Buffer,
        la1: <CudaContext as Backend>::Buffer,
        lb1: <CudaContext as Backend>::Buffer,
        dla1: <CudaContext as Backend>::Buffer,
        dlb1: <CudaContext as Backend>::Buffer,
        la2: <CudaContext as Backend>::Buffer,
        lb2: <CudaContext as Backend>::Buffer,
        dla2: <CudaContext as Backend>::Buffer,
        dlb2: <CudaContext as Backend>::Buffer,
        qkv_w: <CudaContext as Backend>::Buffer,
        q: <CudaContext as Backend>::Buffer,
        k: <CudaContext as Backend>::Buffer,
        v: <CudaContext as Backend>::Buffer,
        ao: <CudaContext as Backend>::Buffer,
        dq: <CudaContext as Backend>::Buffer,
        dk: <CudaContext as Backend>::Buffer,
        dv: <CudaContext as Backend>::Buffer,
        lse: <CudaContext as Backend>::Buffer,
        delta: <CudaContext as Backend>::Buffer,
    }
    let stage_cfgs: &[(usize, usize, usize, bool, usize)] = &[
        (128, 64, 4, false, 4),
        (64, 128, 4, false, 4),
        (32, 256, 4, true, 8),
        (16, 512, 4, true, 8),
    ];
    let stages: Vec<Stage> = stage_cfgs
        .iter()
        .map(|&(h, c, blocks, has_attn, heads)| {
            let n_act = batch * c * h * h;
            let seq = h * h;
            Stage {
                h,
                c,
                blocks,
                has_attn,
                heads,
                x: dev
                    .alloc_zeroed_buffer(n_act * 4, Placement::Device)
                    .unwrap(),
                h1: dev
                    .alloc_zeroed_buffer(n_act * 4, Placement::Device)
                    .unwrap(),
                h2: dev
                    .alloc_zeroed_buffer(n_act * 4, Placement::Device)
                    .unwrap(),
                y: dev
                    .alloc_zeroed_buffer(n_act * 4, Placement::Device)
                    .unwrap(),
                dy: dev
                    .alloc_zeroed_buffer(n_act * 4, Placement::Device)
                    .unwrap(),
                dx: dev
                    .alloc_zeroed_buffer(n_act * 4, Placement::Device)
                    .unwrap(),
                gn_w: dev.alloc_zeroed_buffer(c * 4, Placement::Device).unwrap(),
                gn_b: dev.alloc_zeroed_buffer(c * 4, Placement::Device).unwrap(),
                w1: dev
                    .alloc_zeroed_buffer(c * c * 9 * 4, Placement::Device)
                    .unwrap(),
                b1: dev.alloc_zeroed_buffer(c * 4, Placement::Device).unwrap(),
                w2: dev
                    .alloc_zeroed_buffer(c * c * 9 * 4, Placement::Device)
                    .unwrap(),
                b2: dev.alloc_zeroed_buffer(c * 4, Placement::Device).unwrap(),
                la1: dev
                    .alloc_zeroed_buffer(rank * c * 9 * 4, Placement::Host)
                    .unwrap(),
                lb1: dev
                    .alloc_zeroed_buffer(c * rank * 4, Placement::Host)
                    .unwrap(),
                dla1: dev
                    .alloc_zeroed_buffer(rank * c * 9 * 4, Placement::Host)
                    .unwrap(),
                dlb1: dev
                    .alloc_zeroed_buffer(c * rank * 4, Placement::Host)
                    .unwrap(),
                la2: dev
                    .alloc_zeroed_buffer(rank * c * 9 * 4, Placement::Host)
                    .unwrap(),
                lb2: dev
                    .alloc_zeroed_buffer(c * rank * 4, Placement::Host)
                    .unwrap(),
                dla2: dev
                    .alloc_zeroed_buffer(rank * c * 9 * 4, Placement::Host)
                    .unwrap(),
                dlb2: dev
                    .alloc_zeroed_buffer(c * rank * 4, Placement::Host)
                    .unwrap(),
                qkv_w: dev
                    .alloc_zeroed_buffer(c * c * 4, Placement::Device)
                    .unwrap(),
                q: dev
                    .alloc_zeroed_buffer(batch * seq * c * 4, Placement::Device)
                    .unwrap(),
                k: dev
                    .alloc_zeroed_buffer(batch * seq * c * 4, Placement::Device)
                    .unwrap(),
                v: dev
                    .alloc_zeroed_buffer(batch * seq * c * 4, Placement::Device)
                    .unwrap(),
                ao: dev
                    .alloc_zeroed_buffer(batch * seq * c * 4, Placement::Device)
                    .unwrap(),
                dq: dev
                    .alloc_zeroed_buffer(batch * seq * c * 4, Placement::Device)
                    .unwrap(),
                dk: dev
                    .alloc_zeroed_buffer(batch * seq * c * 4, Placement::Device)
                    .unwrap(),
                dv: dev
                    .alloc_zeroed_buffer(batch * seq * c * 4, Placement::Device)
                    .unwrap(),
                lse: dev
                    .alloc_zeroed_buffer(batch * heads * seq * 4, Placement::Device)
                    .unwrap(),
                delta: dev
                    .alloc_zeroed_buffer(batch * heads * seq * 4, Placement::Device)
                    .unwrap(),
            }
        })
        .collect();

    let run_unet_step = |fwd: &SharedVisionOps<CudaContext>,
                         bwd: &SharedVisionTrainOps<CudaContext>| {
        // Forward batch
        let mut cmd = dev.begin_batch().unwrap();
        for s in &stages {
            let spec = Conv2dSpec {
                batch,
                c_in: s.c,
                c_out: s.c,
                h_in: s.h,
                w_in: s.h,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 1,
            };
            let hw = s.h * s.h;
            for _ in 0..s.blocks {
                fwd.group_norm_f32(
                    &mut cmd,
                    s.x.view(),
                    Some(s.gn_w.view()),
                    Some(s.gn_b.view()),
                    s.h1.view(),
                    batch,
                    s.c,
                    hw,
                    32,
                    1e-5,
                    VisionActivation::Silu,
                )
                .unwrap();
                bwd.lora_conv2d_fwd_f32(
                    fwd,
                    &mut cmd,
                    s.h1.view(),
                    s.w1.view(),
                    Some(s.b1.view()),
                    s.la1.view(),
                    s.lb1.view(),
                    s.h2.view(),
                    col.view(),
                    gemm.view(),
                    lora_h.view(),
                    spec,
                    rank,
                    1.0,
                    VisionActivation::None,
                )
                .unwrap();
                fwd.group_norm_f32(
                    &mut cmd,
                    s.h2.view(),
                    Some(s.gn_w.view()),
                    Some(s.gn_b.view()),
                    s.h1.view(),
                    batch,
                    s.c,
                    hw,
                    32,
                    1e-5,
                    VisionActivation::Silu,
                )
                .unwrap();
                bwd.lora_conv2d_fwd_f32(
                    fwd,
                    &mut cmd,
                    s.h1.view(),
                    s.w2.view(),
                    Some(s.b2.view()),
                    s.la2.view(),
                    s.lb2.view(),
                    s.y.view(),
                    col.view(),
                    gemm.view(),
                    lora_h.view(),
                    spec,
                    rank,
                    1.0,
                    VisionActivation::None,
                )
                .unwrap();
                fwd.add_scaled_f32(
                    &mut cmd,
                    s.x.view(),
                    s.y.view(),
                    s.y.view(),
                    batch * s.c * hw,
                    1.0,
                    1.0,
                )
                .unwrap();
                if s.has_attn {
                    let m = batch * hw;
                    let hd = s.c / s.heads;
                    let scale = 1.0 / (hd as f32).sqrt();
                    fwd.nchw_to_nhwc_f32(&mut cmd, s.y.view(), col.view(), batch, s.c, hw)
                        .unwrap();
                    fwd.linear_f32(&mut cmd, col.view(), s.qkv_w.view(), None, s.q.view(), m, s.c, s.c)
                        .unwrap();
                    fwd.linear_f32(&mut cmd, col.view(), s.qkv_w.view(), None, s.k.view(), m, s.c, s.c)
                        .unwrap();
                    fwd.linear_f32(&mut cmd, col.view(), s.qkv_w.view(), None, s.v.view(), m, s.c, s.c)
                        .unwrap();
                    fwd.mha_sdpa_f32(
                        &mut cmd,
                        s.q.view(),
                        s.k.view(),
                        s.v.view(),
                        s.ao.view(),
                        batch,
                        s.heads,
                        hw,
                        hw,
                        hd,
                        scale,
                    )
                    .unwrap();
                    fwd.linear_f32(
                        &mut cmd,
                        s.ao.view(),
                        s.qkv_w.view(),
                        None,
                        gemm.view(),
                        m,
                        s.c,
                        s.c,
                    )
                    .unwrap();
                    fwd.nhwc_to_nchw_f32(
                        &mut cmd,
                        gemm.view(),
                        s.y.view(),
                        batch,
                        s.c,
                        hw,
                        VisionActivation::None,
                    )
                    .unwrap();
                }
            }
        }
        cmd.commit_and_wait().unwrap();

        // Backward batch
        let mut cmd = dev.begin_batch().unwrap();
        for s in stages.iter().rev() {
            let spec = Conv2dSpec {
                batch,
                c_in: s.c,
                c_out: s.c,
                h_in: s.h,
                w_in: s.h,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 1,
            };
            let hw = s.h * s.h;
            for _ in 0..s.blocks {
                if s.has_attn {
                    let m = batch * hw;
                    let hd = s.c / s.heads;
                    let scale = 1.0 / (hd as f32).sqrt();
                    fwd.nchw_to_nhwc_f32(&mut cmd, s.dy.view(), gemm.view(), batch, s.c, hw)
                        .unwrap();
                    bwd.f32_gemm_nn(&mut cmd, gemm.view(), s.qkv_w.view(), col.view(), m, s.c, s.c, 1.0, 0.0)
                        .unwrap();
                    bwd.mha_sdpa_bwd_f32(
                        &mut cmd,
                        s.q.view(),
                        s.k.view(),
                        s.v.view(),
                        s.ao.view(),
                        col.view(),
                        s.dq.view(),
                        s.dk.view(),
                        s.dv.view(),
                        s.lse.view(),
                        s.delta.view(),
                        batch,
                        s.heads,
                        hw,
                        hw,
                        hd,
                        scale,
                    )
                    .unwrap();
                    bwd.f32_gemm_nn(&mut cmd, s.dq.view(), s.qkv_w.view(), gemm.view(), m, s.c, s.c, 1.0, 0.0)
                        .unwrap();
                    bwd.f32_gemm_nn(&mut cmd, s.dk.view(), s.qkv_w.view(), gemm.view(), m, s.c, s.c, 1.0, 1.0)
                        .unwrap();
                    bwd.f32_gemm_nn(&mut cmd, s.dv.view(), s.qkv_w.view(), gemm.view(), m, s.c, s.c, 1.0, 1.0)
                        .unwrap();
                    fwd.nhwc_to_nchw_f32(
                        &mut cmd,
                        gemm.view(),
                        s.dy.view(),
                        batch,
                        s.c,
                        hw,
                        VisionActivation::None,
                    )
                    .unwrap();
                }
                bwd.lora_conv2d_bwd_f32(
                    fwd,
                    &mut cmd,
                    s.h1.view(),
                    s.dy.view(),
                    s.w2.view(),
                    s.la2.view(),
                    s.lb2.view(),
                    s.dx.view(),
                    s.dla2.view(),
                    s.dlb2.view(),
                    col.view(),
                    gemm.view(),
                    dcol.view(),
                    lora_h.view(),
                    lora_dh.view(),
                    spec,
                    rank,
                    1.0,
                    0.0,
                    1.0,
                )
                .unwrap();
                bwd.activation_bwd_f32(
                    &mut cmd,
                    s.h2.view(),
                    s.dx.view(),
                    s.dx.view(),
                    batch * s.c * hw,
                    VisionActivation::Silu,
                    0.0,
                )
                .unwrap();
                bwd.group_norm_bwd_f32(
                    &mut cmd,
                    s.h2.view(),
                    s.dx.view(),
                    Some(s.gn_w.view()),
                    s.dx.view(),
                    batch,
                    s.c,
                    hw,
                    32,
                    1e-5,
                    0.0,
                )
                .unwrap();
                bwd.lora_conv2d_bwd_f32(
                    fwd,
                    &mut cmd,
                    s.h1.view(),
                    s.dx.view(),
                    s.w1.view(),
                    s.la1.view(),
                    s.lb1.view(),
                    s.dx.view(),
                    s.dla1.view(),
                    s.dlb1.view(),
                    col.view(),
                    gemm.view(),
                    dcol.view(),
                    lora_h.view(),
                    lora_dh.view(),
                    spec,
                    rank,
                    1.0,
                    0.0,
                    1.0,
                )
                .unwrap();
                bwd.activation_bwd_f32(
                    &mut cmd,
                    s.x.view(),
                    s.dx.view(),
                    s.dx.view(),
                    batch * s.c * hw,
                    VisionActivation::Silu,
                    0.0,
                )
                .unwrap();
                bwd.group_norm_bwd_f32(
                    &mut cmd,
                    s.x.view(),
                    s.dx.view(),
                    Some(s.gn_w.view()),
                    s.dx.view(),
                    batch,
                    s.c,
                    hw,
                    32,
                    1e-5,
                    0.0,
                )
                .unwrap();
            }
        }
        cmd.commit_and_wait().unwrap();
    };

    let ms = bench_op(
        "UNet 128x128 16-block LoRA fwd+bwd step",
        2,
        10,
        || run_unet_step(&fwd, &bwd),
    );
    println!("  Throughput: {:.2} step/s ({:.1} img/s)", 1000.0 / ms, 1000.0 * batch as f64 / ms);
}
