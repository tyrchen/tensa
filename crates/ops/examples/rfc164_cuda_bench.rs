//! Comprehensive RFC-164 / DES-545 GPU operator & training primitive benchmark suite
//! (`CPU` / `Metal` / `CUDA`), emitting structured JSON paired with
//! `benchmarks/rfc164_g4_shootout.py` for apples-to-apples PyTorch 2.x comparisons.
//!
//! Run on NVIDIA CUDA (e.g. G4 Blackwell):
//! `cargo run --release -p tensa-ops --features cuda --example rfc164_cuda_bench -- --json
//! out.json`
#![allow(
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::disallowed_types,
    clippy::disallowed_methods
)]

use std::{env, fs, sync::Arc, time::Instant};

use serde::Serialize;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    CceParams, CceScratch, OPTIM_Q8_BLOCK_SIZE, OptimAdamWGuardedParams, QatScheme,
    ReadoutLossMode, SdpaBwdParams, SdpaFwdParams, SdpaMaskMode, TrainBackend, qat_clip_mask_words,
};

#[derive(Debug, Serialize)]
struct BenchEntry {
    name: String,
    shape: String,
    dtype: String,
    iters: usize,
    us_per_iter: f64,
    bytes: usize,
    flops: f64,
    effective_gbps: f64,
    tflops: f64,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    backend: String,
    device_name: String,
    entries: Vec<BenchEntry>,
}

fn measure_batch<B: Backend>(
    backend: &Arc<B>,
    warmup: usize,
    iters: usize,
    mut encode_once: impl FnMut(&mut B::Batch) -> tensa_core::Result<()>,
) -> f64 {
    for _ in 0..warmup {
        let mut b = backend.begin_batch().expect("begin warmup batch");
        encode_once(&mut b).expect("encode warmup");
        b.commit_and_wait().expect("commit warmup");
    }
    let t0 = Instant::now();
    let mut b = backend.begin_batch().expect("begin timed batch");
    for _ in 0..iters {
        encode_once(&mut b).expect("encode timed");
    }
    b.commit_and_wait().expect("commit timed");
    t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)
}

#[allow(clippy::too_many_arguments)]
fn push_entry(
    entries: &mut Vec<BenchEntry>,
    name: &str,
    shape: &str,
    dtype: &str,
    iters: usize,
    us: f64,
    bytes: usize,
    flops: f64,
) {
    let effective_gbps = if bytes > 0 {
        (bytes as f64) / (us * 1e3)
    } else {
        0.0
    };
    let tflops = if flops > 0.0 { flops / (us * 1e6) } else { 0.0 };
    println!("{name:<42} | {us:9.2} us | {effective_gbps:8.1} GB/s | {tflops:7.2} TFLOPS");
    entries.push(BenchEntry {
        name: name.to_owned(),
        shape: shape.to_owned(),
        dtype: dtype.to_owned(),
        iters,
        us_per_iter: us,
        bytes,
        flops,
        effective_gbps,
        tflops,
    });
}

fn run_suite<B: Backend + TrainBackend>(
    backend: &Arc<B>,
    backend_label: &str,
    device_name: &str,
    quick: bool,
) -> BenchReport {
    let qat_ops = backend.load_qat_ops().expect("load_qat_ops");
    let optim_ops = backend
        .load_optim_fused_ops()
        .expect("load_optim_fused_ops");
    let train_ops = backend.load_train_ops().expect("load_train_ops");

    let mut entries = Vec::new();
    let scale = if quick { 4 } else { 1 };

    // -------------------------------------------------------------------------
    // 1. Phase 1: Group-STE QAT Forward & Backward (4-bit, group_size=64, MLX-affine)
    // -------------------------------------------------------------------------
    {
        let rows = 4096 / scale;
        let cols = 4096;
        let n = rows * cols;
        let mask_words = qat_clip_mask_words(n);

        // BF16 fwd + bwd
        let src_bf16 = backend.alloc_buffer(n * 2, Placement::Device).unwrap();
        let dst_bf16 = backend.alloc_buffer(n * 2, Placement::Device).unwrap();
        let mask_buf = backend
            .alloc_buffer(mask_words * 4, Placement::Device)
            .unwrap();
        let iters = if quick { 10 } else { 100 };
        let us_fwd_bf16 = measure_batch(backend, 5, iters, |b| {
            qat_ops.fake_quantize_group_ste_fwd_bf16(
                b,
                src_bf16.view(),
                dst_bf16.view(),
                mask_buf.view(),
                n,
                4,
                64,
                QatScheme::MlxAffine,
                true,
            )
        });
        push_entry(
            &mut entries,
            "group_qat_ste_fwd_bf16_4b_gs64",
            &format!("[{rows},{cols}]"),
            "bf16",
            iters,
            us_fwd_bf16,
            n * 4 + mask_words * 4,
            0.0,
        );

        let us_bwd_bf16 = measure_batch(backend, 5, iters, |b| {
            qat_ops.fake_quantize_ste_bwd_bf16(
                b,
                dst_bf16.view(),
                mask_buf.view(),
                src_bf16.view(),
                n,
                true,
            )
        });
        push_entry(
            &mut entries,
            "group_qat_ste_bwd_bf16",
            &format!("[{rows},{cols}]"),
            "bf16",
            iters,
            us_bwd_bf16,
            n * 4 + mask_words * 4,
            0.0,
        );

        // FP32 fwd
        let src_f32 = backend.alloc_buffer(n * 4, Placement::Device).unwrap();
        let dst_f32 = backend.alloc_buffer(n * 4, Placement::Device).unwrap();
        let us_fwd_f32 = measure_batch(backend, 5, iters, |b| {
            qat_ops.fake_quantize_group_ste_fwd_f32(
                b,
                src_f32.view(),
                dst_f32.view(),
                mask_buf.view(),
                n,
                4,
                64,
                QatScheme::MlxAffine,
                true,
            )
        });
        push_entry(
            &mut entries,
            "group_qat_ste_fwd_f32_4b_gs64",
            &format!("[{rows},{cols}]"),
            "f32",
            iters,
            us_fwd_f32,
            n * 8 + mask_words * 4,
            0.0,
        );
    }

    // -------------------------------------------------------------------------
    // 2. Phase 1: Zero-Sync Multi-Tensor Grad Norm + Inf/NaN Guard (256 tensors)
    // -------------------------------------------------------------------------
    {
        let n_tensors = if quick { 32 } else { 256 };
        let per_tensor = 262_144usize; // 256K f32 = 1 MiB each -> 256 MiB total
        let grads: Vec<_> = (0..n_tensors)
            .map(|_| {
                backend
                    .alloc_buffer(per_tensor * 4, Placement::Device)
                    .unwrap()
            })
            .collect();
        let stats = backend
            .alloc_filled_u32_buffer(2, 0, Placement::Device)
            .unwrap();
        let ctrl = backend
            .alloc_filled_u32_buffer(4, 0, Placement::Device)
            .unwrap();
        let iters = if quick { 10 } else { 50 };
        let us_norm = measure_batch(backend, 3, iters, |b| {
            for g in &grads {
                optim_ops.grad_norm_sq_and_inf_f32(b, g.view(), stats.view(), per_tensor)?;
            }
            b.barrier()?;
            optim_ops.finalize_clip_and_guard_f32(b, stats.view(), ctrl.view(), 1.0, 1.0, 1e-6)
        });
        push_entry(
            &mut entries,
            "grad_norm_and_guard_256tensors_f32",
            &format!("{n_tensors}x[{per_tensor}]"),
            "f32",
            iters,
            us_norm,
            n_tensors * per_tensor * 4,
            0.0,
        );
    }

    // -------------------------------------------------------------------------
    // 3. Phase 1: Guarded FP32 AdamW & GPU-Resident Q8 AdamW
    // -------------------------------------------------------------------------
    {
        let n = (16 * 1024 * 1024) / scale;
        let n_blocks = n.div_ceil(OPTIM_Q8_BLOCK_SIZE);
        let param = backend.alloc_buffer(n * 4, Placement::Device).unwrap();
        let grad = backend.alloc_buffer(n * 4, Placement::Device).unwrap();
        let m = backend.alloc_buffer(n * 4, Placement::Device).unwrap();
        let v = backend.alloc_buffer(n * 4, Placement::Device).unwrap();
        let ctrl = backend
            .device_buffer_from_slice(&[
                1.0_f32.to_bits(),
                0u32,
                1.0_f32.to_bits(),
                1.0_f32.to_bits(),
            ])
            .unwrap();
        let step_buf = backend
            .alloc_filled_u32_buffer(1, 1, Placement::Device)
            .unwrap();
        let adamw_params = OptimAdamWGuardedParams {
            count: n as u32,
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            bc1_inv: 1.0 / 0.1,
            bc2_inv: 1.0 / 0.001,
            use_ctrl: 2,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let iters = if quick { 10 } else { 80 };
        let us_fp32 = measure_batch(backend, 5, iters, |b| {
            optim_ops.advance_adamw_step_guarded_f32(
                b,
                ctrl.view(),
                step_buf.view(),
                0.9,
                0.999,
            )?;
            b.barrier()?;
            optim_ops.adamw_fp32_guarded_f32(
                b,
                param.view(),
                grad.view(),
                m.view(),
                v.view(),
                ctrl.view(),
                &adamw_params,
            )
        });
        // Read: p, g, m, v (4*4N); Write: p, m, v (3*4N) = 28 bytes/elem
        push_entry(
            &mut entries,
            "adamw_fp32_guarded_16m",
            &format!("[{n}]"),
            "f32",
            iters,
            us_fp32,
            n * 28,
            0.0,
        );

        let m_q = backend.alloc_buffer(n, Placement::Device).unwrap();
        let m_sc = backend
            .alloc_buffer(n_blocks * 4, Placement::Device)
            .unwrap();
        let v_q = backend.alloc_buffer(n, Placement::Device).unwrap();
        let v_sc = backend
            .alloc_buffer(n_blocks * 4, Placement::Device)
            .unwrap();
        let us_q8 = measure_batch(backend, 5, iters, |b| {
            optim_ops.advance_adamw_step_guarded_f32(
                b,
                ctrl.view(),
                step_buf.view(),
                0.9,
                0.999,
            )?;
            b.barrier()?;
            optim_ops.adamw_q8_guarded_f32(
                b,
                param.view(),
                grad.view(),
                m_q.view(),
                m_sc.view(),
                v_q.view(),
                v_sc.view(),
                ctrl.view(),
                &adamw_params,
            )
        });
        // Read: p(4), g(4), m_q(1), v_q(1); Write: p(4), m_q(1), v_q(1) = 16 bytes/elem + scales
        push_entry(
            &mut entries,
            "adamw_q8_guarded_16m",
            &format!("[{n}]"),
            "f32+q8",
            iters,
            us_q8,
            n * 16 + n_blocks * 16,
            0.0,
        );
    }

    // -------------------------------------------------------------------------
    // 4. Core Training Ops Baseline: BF16 GEMM (dX / dW), RMSNorm bwd, SwiGLU bwd, FlashAttention-2
    //    Causal fwd+bwd, Apple 1 MiB Cut Cross-Entropy (V=151936)
    // -------------------------------------------------------------------------
    {
        let m = 4096 / scale;
        let k = 4096;
        let n = 4096;
        let a = backend.alloc_buffer(m * k * 2, Placement::Device).unwrap();
        let b_mat = backend.alloc_buffer(k * n * 2, Placement::Device).unwrap();
        let y_bf16 = backend.alloc_buffer(m * n * 2, Placement::Device).unwrap();
        let c_f32 = backend.alloc_buffer(k * n * 4, Placement::Device).unwrap();
        let iters = if quick { 5 } else { 50 };
        let us_nn = measure_batch(backend, 3, iters, |batch| {
            train_ops.bf16_gemm_nn(
                batch,
                a.view(),
                b_mat.view(),
                y_bf16.view(),
                m,
                k,
                n,
                1.0,
                0.0,
                false,
            )
        });
        push_entry(
            &mut entries,
            "bf16_gemm_nn_dx_4096",
            &format!("[{m},{k}]@[{k},{n}]"),
            "bf16",
            iters,
            us_nn,
            (m * k + k * n + m * n) * 2,
            2.0 * (m as f64) * (k as f64) * (n as f64),
        );

        let us_tn = measure_batch(backend, 3, iters, |batch| {
            train_ops.bf16_gemm_tn_f32(
                batch,
                a.view(),
                y_bf16.view(),
                c_f32.view(),
                k,
                m,
                n,
                1.0,
                0.0,
                false,
            )
        });
        push_entry(
            &mut entries,
            "bf16_gemm_tn_dw_f32_4096",
            &format!("[{m},{k}]^T@[{m},{n}]"),
            "bf16->f32",
            iters,
            us_tn,
            (m * k + m * n) * 2 + k * n * 4,
            2.0 * (m as f64) * (k as f64) * (n as f64),
        );
    }

    {
        let s = 4096 / scale;
        let d = 4096usize;
        let x = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let w = backend.alloc_buffer(d * 2, Placement::Device).unwrap();
        let dy = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let dx = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let iters = if quick { 10 } else { 100 };
        let us_rms = measure_batch(backend, 5, iters, |batch| {
            train_ops.rmsnorm_bwd_bf16(
                batch,
                x.view(),
                w.view(),
                dy.view(),
                dx.view(),
                s,
                d,
                true,
                1e-6,
                0.0,
            )
        });
        push_entry(
            &mut entries,
            "rmsnorm_bwd_bf16_4096x4096",
            &format!("[{s},{d}]"),
            "bf16",
            iters,
            us_rms,
            (s * d * 3 + d) * 2,
            0.0,
        );
    }

    {
        let m = 4096 / scale;
        let inter = 11008usize;
        let gate_up = backend
            .alloc_buffer(m * inter * 2 * 2, Placement::Device)
            .unwrap();
        let dy = backend
            .alloc_buffer(m * inter * 2, Placement::Device)
            .unwrap();
        let d_gu = backend
            .alloc_buffer(m * inter * 2 * 2, Placement::Device)
            .unwrap();
        let iters = if quick { 10 } else { 100 };
        let us_swi = measure_batch(backend, 5, iters, |batch| {
            train_ops.swiglu_split_bwd_bf16(batch, gate_up.view(), dy.view(), d_gu.view(), m, inter)
        });
        push_entry(
            &mut entries,
            "swiglu_split_bwd_bf16_4096x11008",
            &format!("[{m},{inter}]"),
            "bf16",
            iters,
            us_swi,
            m * inter * 5 * 2,
            0.0,
        );
    }

    {
        let s = if quick { 512usize } else { 2048usize };
        let nh = 32usize;
        let kvh = 8usize;
        let hd = 128usize;
        let q = backend
            .alloc_buffer(s * nh * hd * 2, Placement::Device)
            .unwrap();
        let k = backend
            .alloc_buffer(s * kvh * hd * 2, Placement::Device)
            .unwrap();
        let v = backend
            .alloc_buffer(s * kvh * hd * 2, Placement::Device)
            .unwrap();
        let o = backend
            .alloc_buffer(s * nh * hd * 2, Placement::Device)
            .unwrap();
        let do_in = backend
            .alloc_buffer(s * nh * hd * 2, Placement::Device)
            .unwrap();
        let dq = backend
            .alloc_buffer(s * nh * hd * 2, Placement::Device)
            .unwrap();
        let dk = backend
            .alloc_buffer(s * kvh * hd * 4, Placement::Device)
            .unwrap();
        let dv = backend
            .alloc_buffer(s * kvh * hd * 4, Placement::Device)
            .unwrap();
        let lse = backend.alloc_buffer(s * nh * 4, Placement::Device).unwrap();
        let delta = backend.alloc_buffer(s * nh * 4, Placement::Device).unwrap();

        let fwd_p = SdpaFwdParams {
            q_len: s as u32,
            kv_len: s as u32,
            n_heads: nh as u32,
            kv_heads: kvh as u32,
            head_dim: hd as u32,
            q_pos_offset: 0,
            scale: 1.0 / (hd as f32).sqrt(),
            _pad: 0,
        };
        let bwd_p = SdpaBwdParams {
            q_len: s as u32,
            kv_len: s as u32,
            n_heads: nh as u32,
            kv_heads: kvh as u32,
            head_dim: hd as u32,
            mask_mode: SdpaMaskMode::Causal as u32,
            split_or_window: 0,
            accumulate_kv: 0,
            scale: 1.0 / (hd as f32).sqrt(),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let iters = if quick { 5 } else { 30 };
        let us_fa_fwd = measure_batch(backend, 3, iters, |batch| {
            train_ops.sdpa_fwd_causal_bf16(
                batch,
                q.view(),
                k.view(),
                v.view(),
                o.view(),
                lse.view(),
                &fwd_p,
            )
        });
        let causal_flops_fwd = 2.0 * (nh as f64) * (s as f64) * (s as f64) * (hd as f64);
        push_entry(
            &mut entries,
            "sdpa_causal_fwd_bf16_gqa32x8_s2048",
            &format!("S={s},H={nh},KV={kvh},D={hd}"),
            "bf16",
            iters,
            us_fa_fwd,
            0,
            causal_flops_fwd,
        );

        let us_fa_bwd = measure_batch(backend, 3, iters, |batch| {
            train_ops.sdpa_bwd_dq_lse_bf16(
                batch,
                q.view(),
                k.view(),
                v.view(),
                o.view(),
                do_in.view(),
                dq.view(),
                lse.view(),
                delta.view(),
                &bwd_p,
            )?;
            batch.barrier()?;
            train_ops.sdpa_bwd_dkv_bf16(
                batch,
                q.view(),
                k.view(),
                v.view(),
                do_in.view(),
                lse.view(),
                delta.view(),
                dk.view(),
                dv.view(),
                &bwd_p,
            )
        });
        push_entry(
            &mut entries,
            "sdpa_causal_bwd_bf16_gqa32x8_s2048",
            &format!("S={s},H={nh},KV={kvh},D={hd}"),
            "bf16",
            iters,
            us_fa_bwd,
            0,
            causal_flops_fwd * 2.5,
        );
    }

    {
        let seq_len = if quick { 256usize } else { 1024usize };
        let hidden_dim = 2048usize;
        let vocab = if quick { 32768usize } else { 151_936usize };
        let hidden = backend
            .alloc_buffer(seq_len * hidden_dim * 2, Placement::Device)
            .unwrap();
        let lm_head = backend
            .alloc_buffer(vocab * hidden_dim * 2, Placement::Device)
            .unwrap();
        let targets = backend
            .alloc_filled_u32_buffer(seq_len, 42, Placement::Device)
            .unwrap();
        let row_w = backend
            .device_buffer_from_slice(&vec![1.0_f32 / (seq_len as f32); seq_len])
            .unwrap();
        let d_hidden = backend
            .alloc_buffer(seq_len * hidden_dim * 2, Placement::Device)
            .unwrap();
        let d_lm_head = backend
            .alloc_buffer(vocab * hidden_dim * 4, Placement::Device)
            .unwrap();
        let loss_out = backend
            .alloc_buffer(seq_len * 4, Placement::Device)
            .unwrap();
        let lp_out = backend
            .alloc_buffer(seq_len * 4, Placement::Device)
            .unwrap();
        let scratch =
            CceScratch::with_defaults(backend.as_ref()).expect("CceScratch::with_defaults");
        let cce_p = CceParams {
            seq_len,
            vocab,
            hidden_dim,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
            temperature: 1.0,
        };
        let iters = if quick { 2 } else { 10 };
        let us_cce = measure_batch(backend, 2, iters, |batch| {
            train_ops.chunked_ce_bwd_bf16(
                batch,
                &hidden,
                &lm_head,
                &targets,
                &row_w,
                &d_hidden,
                Some(&d_lm_head),
                &loss_out,
                &lp_out,
                &scratch,
                &cce_p,
            )
        });
        // Fwd GEMM + d_hidden GEMM + d_lm_head GEMM = 6 * S * D * V
        let cce_flops = 6.0 * (seq_len as f64) * (hidden_dim as f64) * (vocab as f64);
        push_entry(
            &mut entries,
            "apple_cce_1mib_fwd_bwd_v151936",
            &format!("S={seq_len},D={hidden_dim},V={vocab}"),
            "bf16",
            iters,
            us_cce,
            0,
            cce_flops,
        );
    }

    BenchReport {
        backend: backend_label.to_owned(),
        device_name: device_name.to_owned(),
        entries,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut json_out: Option<String> = None;
    let mut quick = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--json" if i + 1 < args.len() => {
                json_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--quick" => {
                quick = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    #[cfg(feature = "cuda")]
    let report = {
        let ctx = Arc::new(tensa_cuda::CudaContext::open().expect("open CUDA context"));
        let name = ctx.device_name().to_owned();
        println!("=== Tensa RFC-164 CUDA Benchmark ({name}) ===");
        run_suite(&ctx, "cuda", &name, quick)
    };

    #[cfg(all(not(feature = "cuda"), target_os = "macos"))]
    let report = {
        let ctx = Arc::new(tensa_metal::MetalContext::new().expect("open Metal context"));
        let name = format!("Apple Metal ({:?})", ctx.caps().metal_tier);
        println!("=== Tensa RFC-164 Metal Benchmark ({name}) ===");
        run_suite(&ctx, "metal", &name, quick)
    };

    #[cfg(all(not(feature = "cuda"), not(target_os = "macos")))]
    let report = {
        let ctx = Arc::new(tensa_cpu::CpuContext::new());
        println!("=== Tensa RFC-164 CPU Benchmark ===");
        run_suite(&ctx, "cpu", "CPU", quick)
    };

    if let Some(path) = json_out {
        let encoded = serde_json::to_string_pretty(&report).expect("serialize JSON");
        fs::write(&path, encoded).expect("write benchmark JSON");
        println!("Wrote Tensa benchmark JSON to {path}");
    }
}
