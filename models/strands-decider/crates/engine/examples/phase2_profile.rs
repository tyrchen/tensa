//! Micro-profiler for Gemma 4 E2B (`S=750`) forward & backward GPU kernels on Metal 4 / CUDA.
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(
    clippy::disallowed_methods,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout,
    clippy::cast_precision_loss
)]

use std::time::Instant;

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{SdpaBwdParams, SdpaMaskMode};
use tensa_strands_decider::{
    Gemma4DeciderKernels,
    params::{PrefixBidirSdpaParams, QkvNormRopeSplitParams},
};

#[cfg(feature = "cuda")]
type ProfileBackend = tensa_cuda::CudaContext;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
type ProfileBackend = tensa_metal::MetalContext;

fn open_backend() -> ProfileBackend {
    #[cfg(feature = "cuda")]
    {
        tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext")
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        tensa_metal::MetalContext::new().expect("MetalContext")
    }
}

fn bench<F: FnMut(&mut <ProfileBackend as Backend>::Batch)>(
    dev: &ProfileBackend,
    name: &str,
    iters: usize,
    mut f: F,
) -> f64 {
    // Warmup
    let mut b = dev.begin_batch().unwrap();
    f(&mut b);
    b.commit_and_wait().unwrap();

    let t0 = Instant::now();
    let mut b = dev.begin_batch().unwrap();
    for _ in 0..iters {
        f(&mut b);
        b.barrier().unwrap();
    }
    b.commit_and_wait().unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("{name:<44} : {ms:7.3} ms");
    ms
}

fn main() {
    let dev = open_backend();
    let k = Gemma4DeciderKernels::load(&dev).expect("load kernels");
    let tr = k.train_ops();
    println!(
        "Device caps: {:?} | has_nax_gemm={}",
        dev.caps(),
        tr.has_nax_gemm()
    );

    let s = 750_usize;
    let d = 1536_usize;
    let inter = 6144_usize;
    let inter2 = 12288_usize;
    let r = 16_usize;

    let x = dev
        .alloc_zeroed_buffer(s * inter2 * 2, Placement::Device)
        .unwrap();
    let w = dev
        .alloc_zeroed_buffer(inter2 * inter2 * 2, Placement::Device)
        .unwrap();
    let y = dev
        .alloc_zeroed_buffer(s * inter2 * 2, Placement::Device)
        .unwrap();
    let u = dev
        .alloc_zeroed_buffer(s * r * 2, Placement::Device)
        .unwrap();
    let g_f32 = dev
        .alloc_zeroed_buffer(inter2 * r * 4, Placement::Device)
        .unwrap();
    let q = dev
        .alloc_zeroed_buffer(s * 8 * 512 * 2, Placement::Device)
        .unwrap();
    let kv = dev
        .alloc_zeroed_buffer(s * 512 * 2, Placement::Device)
        .unwrap();
    let out = dev
        .alloc_zeroed_buffer(s * 8 * 512 * 2, Placement::Device)
        .unwrap();
    let dq = dev
        .alloc_zeroed_buffer(s * 8 * 512 * 2, Placement::Device)
        .unwrap();
    let lse = dev
        .alloc_zeroed_buffer(s * 8 * 4, Placement::Device)
        .unwrap();
    let delta = dev
        .alloc_zeroed_buffer(s * 8 * 4, Placement::Device)
        .unwrap();
    let dk = dev
        .alloc_zeroed_buffer(s * 512 * 4, Placement::Device)
        .unwrap();
    let dv = dev
        .alloc_zeroed_buffer(s * 512 * 4, Placement::Device)
        .unwrap();
    let norm_w = dev.alloc_zeroed_buffer(d * 2, Placement::Device).unwrap();
    let pos = dev
        .device_buffer_from_slice(&(0..s as u32).collect::<Vec<_>>())
        .unwrap();
    let cos = dev
        .alloc_zeroed_buffer(s * 256 * 4, Placement::Device)
        .unwrap();

    println!("\n--- GEMM (Forward vs Backward) ---");
    let fwd_gu = bench(&dev, "fwd linear_bf16 [750,1536]x[12288,1536]^T", 20, |b| {
        k.linear_bf16(
            b,
            x.view(),
            w.view(),
            y.view(),
            s as u32,
            inter2 as u32,
            d as u32,
        )
        .unwrap();
    });
    let bwd_gu = bench(&dev, "bwd gemm_nn     [750,12288]x[12288,1536]", 20, |b| {
        tr.bf16_gemm_nn(
            b,
            x.view(),
            w.view(),
            y.view(),
            s,
            inter2,
            d,
            1.0,
            0.0,
            false,
        )
        .unwrap();
    });
    let bwd_dn = bench(&dev, "bwd gemm_nn     [750,1536]x[1536,6144]", 20, |b| {
        tr.bf16_gemm_nn(
            b,
            x.view(),
            w.view(),
            y.view(),
            s,
            d,
            inter,
            1.0,
            0.0,
            false,
        )
        .unwrap();
    });
    let bwd_m1_gu = bench(&dev, "bwd gemm_nn M=1 [1,24576]x[24576,1536]", 20, |b| {
        tr.bf16_gemm_nn(
            b,
            x.view(),
            w.view(),
            y.view(),
            1,
            24576,
            d,
            1.0,
            0.0,
            false,
        )
        .unwrap();
    });
    let bwd_m1_dn = bench(&dev, "bwd gemm_nn M=1 [1,1536]x[1536,12288]", 20, |b| {
        tr.bf16_gemm_nn(
            b,
            x.view(),
            w.view(),
            y.view(),
            1,
            d,
            12288,
            1.0,
            0.0,
            false,
        )
        .unwrap();
    });
    let bwd_tn = bench(&dev, "bwd gemm_tn_f32 [750,6144]^T x [750,16]", 20, |b| {
        tr.bf16_gemm_tn_f32(
            b,
            x.view(),
            u.view(),
            g_f32.view(),
            inter,
            s,
            r,
            1.0,
            1.0,
            false,
        )
        .unwrap();
    });
    let bwd_tn_m1 = bench(&dev, "bwd gemm_tn M=1 [1,12288]^T x [1,16]", 20, |b| {
        tr.bf16_gemm_tn_f32(
            b,
            x.view(),
            u.view(),
            g_f32.view(),
            12288,
            1,
            r,
            1.0,
            1.0,
            false,
        )
        .unwrap();
    });

    println!("\n--- SDPA (Forward vs Backward) ---");
    let fwd_sdpa256 = bench(&dev, "fwd prefix_bidir_sdpa S=750 hd=256", 10, |b| {
        k.prefix_bidir_sdpa(
            b,
            q.view(),
            kv.view(),
            kv.view(),
            out.view(),
            PrefixBidirSdpaParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: 8,
                kv_heads: 1,
                head_dim: 256,
                split: 27,
                scale: 1.0,
                _pad: 0,
            },
        )
        .unwrap();
    });
    let fwd_sdpa512 = bench(&dev, "fwd prefix_bidir_sdpa S=750 hd=512", 10, |b| {
        k.prefix_bidir_sdpa(
            b,
            q.view(),
            kv.view(),
            kv.view(),
            out.view(),
            PrefixBidirSdpaParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: 8,
                kv_heads: 1,
                head_dim: 512,
                split: 27,
                scale: 1.0,
                _pad: 0,
            },
        )
        .unwrap();
    });
    let p256 = SdpaBwdParams {
        q_len: s as u32,
        kv_len: s as u32,
        n_heads: 8,
        kv_heads: 1,
        head_dim: 256,
        mask_mode: SdpaMaskMode::PrefixBidir as u32,
        split_or_window: 27,
        accumulate_kv: 0,
        scale: 1.0,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let p512 = SdpaBwdParams {
        head_dim: 512,
        ..p256
    };
    let dq256 = bench(&dev, "bwd sdpa_dq_vec4      S=750 hd=256", 10, |b| {
        tr.sdpa_bwd_dq_lse_bf16(
            b,
            q.view(),
            kv.view(),
            kv.view(),
            out.view(),
            out.view(),
            dq.view(),
            lse.view(),
            delta.view(),
            &p256,
        )
        .unwrap();
    });
    let dkv256 = bench(&dev, "bwd sdpa_dkv_vec4     S=750 hd=256", 10, |b| {
        tr.sdpa_bwd_dkv_bf16(
            b,
            q.view(),
            kv.view(),
            kv.view(),
            out.view(),
            lse.view(),
            delta.view(),
            dk.view(),
            dv.view(),
            &p256,
        )
        .unwrap();
    });
    let dq512 = bench(&dev, "bwd sdpa_dq_vec4      S=750 hd=512", 10, |b| {
        tr.sdpa_bwd_dq_lse_bf16(
            b,
            q.view(),
            kv.view(),
            kv.view(),
            out.view(),
            out.view(),
            dq.view(),
            lse.view(),
            delta.view(),
            &p512,
        )
        .unwrap();
    });
    let dkv512 = bench(&dev, "bwd sdpa_dkv_vec4     S=750 hd=512", 10, |b| {
        tr.sdpa_bwd_dkv_bf16(
            b,
            q.view(),
            kv.view(),
            kv.view(),
            out.view(),
            lse.view(),
            delta.view(),
            dk.view(),
            dv.view(),
            &p512,
        )
        .unwrap();
    });

    println!("\n--- Norms / GeGLU / QKV ---");
    let _ = bench(&dev, "bwd rmsnorm_bwd       S=750 D=1536", 20, |b| {
        tr.rmsnorm_bwd_bf16(
            b,
            x.view(),
            norm_w.view(),
            y.view(),
            y.view(),
            s,
            d,
            true,
            1e-6,
            0.0,
        )
        .unwrap();
    });
    let _ = bench(&dev, "bwd geglu_split_bwd   S=750 I=6144", 20, |b| {
        tr.geglu_split_bwd_bf16(b, x.view(), y.view(), x.view(), s, inter)
            .unwrap();
    });
    let _ = bench(&dev, "bwd qkv_norm_rope_bwd S=750 hd=256", 20, |b| {
        k.qkv_norm_rope_split_bwd(
            b,
            q.view(),
            norm_w.view(),
            norm_w.view(),
            pos.view(),
            cos.view(),
            cos.view(),
            q.view(),
            dk.view(),
            dv.view(),
            dq.view(),
            QkvNormRopeSplitParams {
                s: s as u32,
                n_heads: 8,
                kv_heads: 1,
                head_dim: 256,
                k_eq_v: 0,
                eps: 1e-6,
                _pad0: 0,
                _pad1: 0,
            },
        )
        .unwrap();
    });

    println!("\n--- 15-Layer Extrapolation ---");
    println!(
        "15L fwd SDPA: {:.1} ms | 15L bwd SDPA (dq+dkv): {:.1} ms | 15L bwd GEMM (gu+dn): {:.1} ms",
        12.0 * fwd_sdpa256 + 3.0 * fwd_sdpa512,
        12.0 * (dq256 + dkv256) + 3.0 * (dq512 + dkv512),
        15.0 * (bwd_gu + bwd_dn),
    );
    let _ = (fwd_gu, bwd_m1_gu, bwd_m1_dn, bwd_tn, bwd_tn_m1);
}
