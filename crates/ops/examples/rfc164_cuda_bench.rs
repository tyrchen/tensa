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
use tensa_core::{
    Backend, CommandList, DType, DeviceBuffer, DeviceKind, Fp8GemmDescriptor, GemmDescriptor,
    GemmLayout, KernelEncoder, Placement,
};
use tensa_ops::{
    AxialRope2dParams, CceParams, CceScratch, ChunkedKlParams, DistillScratch, Fp8Format,
    GdnTrainParams, HcMixTrainParams, MOE_TRAIN_TILE_M, Mamba2GatedNormTrainParams,
    Mamba2SsdTrainParams, MoeGroupedGemmParams, MoePermuteParams, MoeRouterTrainParams,
    OPTIM_Q8_BLOCK_SIZE, OptimAdamWGuardedParams, PartialRopeParams, QatScheme,
    QsaSparseAttnParams, ReadoutLossMode, SdpaBwdParams, SdpaFwdParams, SdpaMaskMode, TrainBackend,
    moe_max_tiles, qat_clip_mask_words,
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

fn measure_step_batch<B: Backend>(
    backend: &Arc<B>,
    warmup: usize,
    iters: usize,
    mut encode_once: impl FnMut(&mut B::Batch) -> tensa_core::Result<()>,
) -> f64 {
    // Submit one step per batch (matching real training step boundaries so CUDA's built-in
    // `StreamGraph` captures recurring GEMM + kernel sequences and replays them with 1
    // `cuGraphLaunch`).
    for _ in 0..warmup {
        let mut b = backend.begin_batch().expect("begin step warmup");
        encode_once(&mut b).expect("encode step warmup");
        b.commit_and_wait().expect("commit step warmup");
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut b = backend.begin_batch().expect("begin step timed");
        encode_once(&mut b).expect("encode step timed");
        let _ = b.commit_async();
    }
    backend.synchronize_device().expect("sync step timed");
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
        // Use concurrent DAG batches (matching production `tensa_optim::compute_grad_clip_guard`),
        // letting CUDA `GraphCache` capture and replay all 256 norm launches in parallel via one
        // `cuGraphLaunch`.
        let encode_norm = |b: &mut B::Batch| -> tensa_core::Result<()> {
            train_ops.zero_u32(b, stats.view(), 2)?;
            b.barrier()?;
            for g in &grads {
                optim_ops.grad_norm_sq_and_inf_f32(b, g.view(), stats.view(), per_tensor)?;
            }
            b.barrier()?;
            optim_ops.finalize_clip_and_guard_f32(b, stats.view(), ctrl.view(), 1.0, 1.0, 1e-6)
        };
        for _ in 0..3 {
            let mut b = backend
                .begin_concurrent_batch(true)
                .expect("begin concurrent warmup");
            encode_norm(&mut b).expect("encode concurrent warmup");
            b.commit_and_wait().expect("commit concurrent warmup");
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut b = backend
                .begin_concurrent_batch(true)
                .expect("begin concurrent timed");
            encode_norm(&mut b).expect("encode concurrent timed");
            let _ = b.commit_async();
        }
        backend.synchronize_device().expect("sync concurrent norm");
        let us_norm = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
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
        let dq_f32 = backend
            .alloc_buffer(s * nh * hd * 4, Placement::Device)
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
            _pad0: 1, // Reuse `lse` computed by forward pass (matching PyTorch FlashAttention-2)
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
            train_ops.sdpa_bwd_bf16(
                batch,
                q.view(),
                k.view(),
                v.view(),
                o.view(),
                do_in.view(),
                dq.view(),
                Some(dq_f32.view()),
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

        // Single-launch packed varlen `cu_seqlens` causal GQA SDPA (4 packed seqs x S/4)
        let n_segs = 4usize;
        let seg_len = s / n_segs;
        let cu_host: Vec<u32> = (0..=n_segs).map(|i| (i * seg_len) as u32).collect();
        let cu_buf = backend.device_buffer_from_slice(&cu_host).unwrap();
        let vp = tensa_ops::SdpaVarlenParams {
            total_tokens: s as u32,
            n_heads: nh as u32,
            kv_heads: kvh as u32,
            head_dim: hd as u32,
            num_seqs: n_segs as u32,
            max_seqlen: seg_len as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            accumulate_kv: 0,
        };
        let varlen_flops_fwd =
            (n_segs as f64) * 2.0 * (nh as f64) * (seg_len as f64) * (seg_len as f64) * (hd as f64);
        let us_varlen_fwd = measure_batch(backend, 3, iters, |batch| {
            train_ops.sdpa_fwd_causal_varlen_bf16(
                batch,
                q.view(),
                k.view(),
                v.view(),
                cu_buf.view(),
                o.view(),
                lse.view(),
                &vp,
            )
        });
        push_entry(
            &mut entries,
            "sdpa_causal_varlen_fwd_bf16_gqa32x8_4x512",
            &format!("S={n_segs}x{seg_len},H={nh},KV={kvh},D={hd}"),
            "bf16",
            iters,
            us_varlen_fwd,
            0,
            varlen_flops_fwd,
        );
        let us_varlen_bwd = measure_batch(backend, 3, iters, |batch| {
            train_ops.sdpa_bwd_varlen_with_lse_bf16(
                batch,
                q.view(),
                k.view(),
                v.view(),
                o.view(),
                do_in.view(),
                cu_buf.view(),
                dq.view(),
                lse.view(),
                delta.view(),
                dk.view(),
                dv.view(),
                &vp,
            )
        });
        push_entry(
            &mut entries,
            "sdpa_causal_varlen_bwd_bf16_gqa32x8_4x512",
            &format!("S={n_segs}x{seg_len},H={nh},KV={kvh},D={hd}"),
            "bf16",
            iters,
            us_varlen_bwd,
            0,
            varlen_flops_fwd * 2.5,
        );
    }

    // Fused QLoRA Q4 / Q8 Tensor Core tiled GEMM (Qwen2.5-3B gate_proj: M=4096, N=11008, K=2048)
    {
        let iters = if quick { 5 } else { 30 };
        let m = if quick { 256usize } else { 4096usize };
        let n = if quick { 1024usize } else { 11008usize };
        let k = if quick { 512usize } else { 2048usize };
        let gs = 64u32;
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let x = backend
            .alloc_zeroed_buffer(m * k * 2, Placement::Device)
            .unwrap();
        let y = backend
            .alloc_zeroed_buffer(m * n * 2, Placement::Device)
            .unwrap();
        let dy = backend
            .alloc_zeroed_buffer(m * n * 2, Placement::Device)
            .unwrap();
        let dx = backend
            .alloc_zeroed_buffer(m * k * 2, Placement::Device)
            .unwrap();
        let n_groups = k / (gs as usize);
        let shape_tag = format!("{m}x{n}x{k}");
        let dq_scratch = backend
            .alloc_zeroed_buffer(n * k * 2, Placement::Device)
            .unwrap();
        for (bits, tag) in [(4u32, "q4"), (8u32, "q8")] {
            let w_bytes = n * k * (bits as usize) / 8;
            let w_q = backend
                .alloc_zeroed_buffer(w_bytes, Placement::Device)
                .unwrap();
            let scales = backend
                .alloc_zeroed_buffer(n * n_groups * 2, Placement::Device)
                .unwrap();
            let biases = backend
                .alloc_zeroed_buffer(n * n_groups * 2, Placement::Device)
                .unwrap();
            let qv = tensa_core::QuantView {
                w_q: w_q.view(),
                scales: scales.view(),
                biases: biases.view(),
                out_dim: n as u32,
                in_dim: k as u32,
                bits,
                group_size: gs,
            };
            let us_nt = measure_batch(backend, 3, iters, |b| {
                train_ops.qmm_nt_bf16(b, x.view(), qv, y.view(), m, 1.0, 0.0)
            });
            push_entry(
                &mut entries,
                &format!("qlora_{tag}_nt_fwd_{shape_tag}"),
                &format!("M={m},N={n},K={k},gs={gs}"),
                tag,
                iters,
                us_nt,
                0,
                flops,
            );
            let us_nn = measure_batch(backend, 3, iters, |b| {
                train_ops.qmm_nn_bf16(b, dy.view(), qv, dx.view(), m, 1.0, 0.0)
            });
            push_entry(
                &mut entries,
                &format!("qlora_{tag}_nn_bwd_{shape_tag}"),
                &format!("M={m},N={n},K={k},gs={gs}"),
                tag,
                iters,
                us_nn,
                0,
                flops,
            );
            let us_nt_dq = measure_batch(backend, 3, iters, |b| {
                train_ops
                    .qmm_nt_bf16_with_scratch(
                        b,
                        x.view(),
                        qv,
                        None,
                        y.view(),
                        Some(dq_scratch.view()),
                        m,
                        1.0,
                        0.0,
                    )
                    .map(|_| ())
            });
            push_entry(
                &mut entries,
                &format!("qlora_{tag}_nt_fwd_dequant_cublas_{shape_tag}"),
                &format!("M={m},N={n},K={k},gs={gs}"),
                tag,
                iters,
                us_nt_dq,
                0,
                flops,
            );
            let us_nn_dq = measure_batch(backend, 3, iters, |b| {
                train_ops.qmm_nn_bf16_with_scratch(
                    b,
                    dy.view(),
                    qv,
                    dx.view(),
                    Some(dq_scratch.view()),
                    m,
                    1.0,
                    0.0,
                )
            });
            push_entry(
                &mut entries,
                &format!("qlora_{tag}_nn_bwd_dequant_cublas_{shape_tag}"),
                &format!("M={m},N={n},K={k},gs={gs}"),
                tag,
                iters,
                us_nn_dq,
                0,
                flops,
            );
        }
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
        let us_cce = measure_step_batch(backend, 3, iters, |batch| {
            train_ops.chunked_ce_bwd_bf16_ex(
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
                false,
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

        let adaptive_scratch = CceScratch::with_adaptive_budget(backend.as_ref())
            .expect("CceScratch::with_adaptive_budget");
        let us_cce_adaptive = measure_step_batch(backend, 3, iters, |batch| {
            train_ops.chunked_ce_bwd_bf16_ex(
                batch,
                &hidden,
                &lm_head,
                &targets,
                &row_w,
                &d_hidden,
                Some(&d_lm_head),
                &loss_out,
                &lp_out,
                &adaptive_scratch,
                &cce_p,
                false,
            )
        });
        push_entry(
            &mut entries,
            "apple_cce_adaptive_fwd_bwd_v151936",
            &format!(
                "S={seq_len},D={hidden_dim},V={vocab},scratch={}MiB",
                adaptive_scratch.memory_bytes() / (1024 * 1024)
            ),
            "bf16",
            iters,
            us_cce_adaptive,
            0,
            cce_flops,
        );
    }

    // -------------------------------------------------------------------------
    // 9. Phase 4: 1 MiB Chunked Top-K KL Distillation (V=151,936, K=64)
    // -------------------------------------------------------------------------
    {
        let distill_ops = backend.load_distill_ops().expect("load_distill_ops");
        let seq_len = 256 / scale.min(2);
        let hidden_dim = 2048;
        let vocab = if quick { 32_768 } else { 151_936 };
        let top_k = 64usize;
        let hidden = backend
            .alloc_buffer(seq_len * hidden_dim * 2, Placement::Device)
            .unwrap();
        let lm_head = backend
            .alloc_buffer(vocab * hidden_dim * 2, Placement::Device)
            .unwrap();
        let t_ids_host: Vec<u32> = (0..seq_len * top_k).map(|i| (i % vocab) as u32).collect();
        let t_ids = backend.device_buffer_from_slice(&t_ids_host).unwrap();
        let t_probs = backend
            .device_buffer_from_slice(&vec![1.0_f32 / (top_k as f32); seq_len * top_k])
            .unwrap();
        let row_weights = backend
            .device_buffer_from_slice(&vec![1.0_f32 / (seq_len as f32); seq_len])
            .unwrap();
        let d_hidden = backend
            .alloc_zeroed_buffer(seq_len * hidden_dim * 2, Placement::Device)
            .unwrap();
        let d_lm = backend
            .alloc_zeroed_buffer(vocab * hidden_dim * 4, Placement::Device)
            .unwrap();
        let kl_out = backend
            .alloc_zeroed_buffer(seq_len * 4, Placement::Device)
            .unwrap();
        let cce_scratch =
            CceScratch::with_defaults(backend.as_ref()).expect("CceScratch::with_defaults");
        let scratch =
            DistillScratch::with_defaults(backend.as_ref()).expect("DistillScratch::with_defaults");
        let kl_p = ChunkedKlParams {
            seq_len,
            vocab,
            hidden_dim,
            top_k,
            temperature: 2.0,
            softcap: 0.0,
            scale_by_t2: true,
            accumulate_d_hidden: false,
        };
        let iters = if quick { 2 } else { 10 };
        let us_kl = measure_step_batch(backend, 3, iters, |batch| {
            distill_ops.chunked_topk_kl_bwd_bf16_ex(
                &train_ops,
                batch,
                &hidden,
                &lm_head,
                &t_ids,
                &t_probs,
                &row_weights,
                None,
                &d_hidden,
                Some(&d_lm),
                &kl_out,
                &cce_scratch,
                &scratch,
                &kl_p,
                false,
            )
        });
        let kl_flops = 6.0 * (seq_len as f64) * (hidden_dim as f64) * (vocab as f64);
        push_entry(
            &mut entries,
            "distill_1mib_topk_kl_bwd_v151936",
            &format!("S={seq_len},D={hidden_dim},V={vocab},K={top_k}"),
            "bf16",
            iters,
            us_kl,
            0,
            kl_flops,
        );

        let adaptive_cce = CceScratch::with_adaptive_budget(backend.as_ref())
            .expect("CceScratch::with_adaptive_budget");
        let adaptive_dist = DistillScratch::for_cce(backend.as_ref(), &adaptive_cce)
            .expect("DistillScratch::for_cce");
        let us_kl_adaptive = measure_step_batch(backend, 3, iters, |batch| {
            distill_ops.chunked_topk_kl_bwd_bf16_ex(
                &train_ops,
                batch,
                &hidden,
                &lm_head,
                &t_ids,
                &t_probs,
                &row_weights,
                None,
                &d_hidden,
                Some(&d_lm),
                &kl_out,
                &adaptive_cce,
                &adaptive_dist,
                &kl_p,
                false,
            )
        });
        push_entry(
            &mut entries,
            "distill_adaptive_topk_kl_bwd_v151936",
            &format!(
                "S={seq_len},D={hidden_dim},V={vocab},K={top_k},scratch={}MiB",
                adaptive_cce.memory_bytes() / (1024 * 1024)
            ),
            "bf16",
            iters,
            us_kl_adaptive,
            0,
            kl_flops,
        );
    }

    // -------------------------------------------------------------------------
    // 10. Phase 5: Zero-Sync Grouped-MoE (N=512, D=1024, H=2048, E=16, K=4)
    // -------------------------------------------------------------------------
    {
        let moe_ops = backend.load_moe_train_ops().expect("load_moe_train_ops");
        let n_tok = 512 / scale;
        let d = 1024;
        let h = 2048 / scale.min(2);
        let e = 16usize;
        let k = 4usize;
        let slots = n_tok * k;
        let max_t = moe_max_tiles(n_tok, k, e);

        let x = backend
            .alloc_zeroed_buffer(n_tok * d * 4, Placement::Device)
            .unwrap();
        let logits_host: Vec<f32> = (0..n_tok * e)
            .map(|i| {
                let t = i / e;
                let ex = i % e;
                if (ex + e - (t % e)) % e < k {
                    2.0
                } else {
                    -2.0
                }
            })
            .collect();
        let logits = backend.device_buffer_from_slice(&logits_host).unwrap();
        let probs = backend
            .alloc_zeroed_buffer(n_tok * e * 4, Placement::Device)
            .unwrap();
        let lse = backend
            .alloc_zeroed_buffer(n_tok * 4, Placement::Device)
            .unwrap();
        let topk_ids = backend
            .alloc_zeroed_buffer(slots * 4, Placement::Device)
            .unwrap();
        let topk_w = backend
            .alloc_zeroed_buffer(slots * 4, Placement::Device)
            .unwrap();
        let counts = backend
            .alloc_zeroed_buffer(e * 4, Placement::Device)
            .unwrap();
        let prob_sum = backend
            .alloc_zeroed_buffer(e * 4, Placement::Device)
            .unwrap();
        let z_acc = backend.alloc_zeroed_buffer(4, Placement::Device).unwrap();
        let offsets = backend
            .alloc_zeroed_buffer((e + 1) * 4, Placement::Device)
            .unwrap();
        let cursor = backend
            .alloc_zeroed_buffer(e * 4, Placement::Device)
            .unwrap();
        let tile_e = backend
            .alloc_zeroed_buffer(max_t * 4, Placement::Device)
            .unwrap();
        let tile_s = backend
            .alloc_zeroed_buffer(max_t * 4, Placement::Device)
            .unwrap();
        let tile_r = backend
            .alloc_zeroed_buffer(max_t * 4, Placement::Device)
            .unwrap();
        let tile_c = backend.alloc_zeroed_buffer(4, Placement::Device).unwrap();
        let losses = backend.alloc_zeroed_buffer(8, Placement::Device).unwrap();
        let perm_x = backend
            .alloc_zeroed_buffer(slots * d * 4, Placement::Device)
            .unwrap();
        let tok_slot = backend
            .alloc_zeroed_buffer(slots * 4, Placement::Device)
            .unwrap();
        let perm_tok = backend
            .alloc_zeroed_buffer(slots * 4, Placement::Device)
            .unwrap();
        let w_up = backend
            .alloc_zeroed_buffer(e * h * d * 4, Placement::Device)
            .unwrap();
        let w_down = backend
            .alloc_zeroed_buffer(e * d * h * 4, Placement::Device)
            .unwrap();
        let up_y = backend
            .alloc_zeroed_buffer(slots * h * 4, Placement::Device)
            .unwrap();
        let act_y = backend
            .alloc_zeroed_buffer(slots * h * 4, Placement::Device)
            .unwrap();
        let exp_y = backend
            .alloc_zeroed_buffer(slots * d * 4, Placement::Device)
            .unwrap();
        let out_y = backend
            .alloc_zeroed_buffer(n_tok * d * 4, Placement::Device)
            .unwrap();

        let rp = MoeRouterTrainParams {
            num_tokens: n_tok as u32,
            num_experts: e as u32,
            top_k: k as u32,
            norm_topk_prob: 1,
            aux_loss_coef: 0.01,
            z_loss_coef: 0.001,
            _pad0: 0,
            _pad1: 0,
        };
        let pp = MoePermuteParams {
            num_tokens: n_tok as u32,
            hidden_dim: d as u32,
            top_k: k as u32,
            num_experts: e as u32,
            total_slots: slots as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let up_p = MoeGroupedGemmParams {
            total_slots: slots as u32,
            in_dim: d as u32,
            out_dim: h as u32,
            num_experts: e as u32,
            tile_m: MOE_TRAIN_TILE_M as u32,
            max_tiles: max_t as u32,
            act_mode: 0,
            _pad0: 0,
        };
        let dn_p = MoeGroupedGemmParams {
            total_slots: slots as u32,
            in_dim: h as u32,
            out_dim: d as u32,
            num_experts: e as u32,
            tile_m: MOE_TRAIN_TILE_M as u32,
            max_tiles: max_t as u32,
            act_mode: 0,
            _pad0: 0,
        };
        let iters = if quick { 3 } else { 20 };
        let us_moe = measure_batch(backend, 2, iters, |b| {
            train_ops.zero_u32(b, counts.view(), e)?;
            train_ops.zero_u32(b, prob_sum.view(), e)?;
            train_ops.zero_u32(b, z_acc.view(), 1)?;
            b.barrier()?;
            moe_ops.router_topk_softmax_fwd(
                b,
                logits.view(),
                probs.view(),
                lse.view(),
                topk_ids.view(),
                topk_w.view(),
                counts.view(),
                prob_sum.view(),
                z_acc.view(),
                rp,
            )?;
            b.barrier()?;
            moe_ops.expert_prefix_tiles(
                b,
                counts.view(),
                prob_sum.view(),
                z_acc.view(),
                offsets.view(),
                cursor.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                losses.view(),
                rp,
            )?;
            b.barrier()?;
            moe_ops.permute_tokens(
                b,
                x.view(),
                topk_ids.view(),
                offsets.view(),
                cursor.view(),
                perm_x.view(),
                tok_slot.view(),
                perm_tok.view(),
                pp,
            )?;
            b.barrier()?;
            moe_ops.grouped_gemm_fwd(
                b,
                perm_x.view(),
                w_up.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                up_y.view(),
                up_p,
            )?;
            b.barrier()?;
            moe_ops.relu2_act_fwd(b, up_y.view(), act_y.view(), slots * h)?;
            b.barrier()?;
            moe_ops.grouped_gemm_fwd(
                b,
                act_y.view(),
                w_down.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                exp_y.view(),
                dn_p,
            )?;
            b.barrier()?;
            moe_ops.unpermute_combine_fwd(
                b,
                exp_y.view(),
                tok_slot.view(),
                topk_w.view(),
                out_y.view(),
                pp,
            )
        });
        let moe_flops = 4.0 * (slots as f64) * (d as f64) * (h as f64);
        push_entry(
            &mut entries,
            "moe_grouped_relu2_fwd_e16_k4",
            &format!("N={n_tok},D={d},H={h},E={e},K={k}"),
            "f32",
            iters,
            us_moe,
            0,
            moe_flops,
        );

        // Full MoE Forward + Backward (including TF32 Tensor Core dX & dW Grouped-GEMMs)
        let d_out_y = backend
            .alloc_zeroed_buffer(n_tok * d * 4, Placement::Device)
            .unwrap();
        let d_exp_y = backend
            .alloc_zeroed_buffer(slots * d * 4, Placement::Device)
            .unwrap();
        let d_topk_w = backend
            .alloc_zeroed_buffer(slots * 4, Placement::Device)
            .unwrap();
        let d_act_y = backend
            .alloc_zeroed_buffer(slots * h * 4, Placement::Device)
            .unwrap();
        let d_up_y = backend
            .alloc_zeroed_buffer(slots * h * 4, Placement::Device)
            .unwrap();
        let d_perm_x = backend
            .alloc_zeroed_buffer(slots * d * 4, Placement::Device)
            .unwrap();
        let d_x = backend
            .alloc_zeroed_buffer(n_tok * d * 4, Placement::Device)
            .unwrap();
        let d_w_up = backend
            .alloc_zeroed_buffer(e * h * d * 4, Placement::Device)
            .unwrap();
        let d_w_down = backend
            .alloc_zeroed_buffer(e * d * h * 4, Placement::Device)
            .unwrap();
        let d_logits = backend
            .alloc_zeroed_buffer(n_tok * e * 4, Placement::Device)
            .unwrap();
        let us_moe_fb = measure_batch(backend, 2, iters, |b| {
            train_ops.zero_u32(b, counts.view(), e)?;
            train_ops.zero_u32(b, prob_sum.view(), e)?;
            train_ops.zero_u32(b, z_acc.view(), 1)?;
            b.barrier()?;
            moe_ops.router_topk_softmax_fwd(
                b,
                logits.view(),
                probs.view(),
                lse.view(),
                topk_ids.view(),
                topk_w.view(),
                counts.view(),
                prob_sum.view(),
                z_acc.view(),
                rp,
            )?;
            b.barrier()?;
            moe_ops.expert_prefix_tiles(
                b,
                counts.view(),
                prob_sum.view(),
                z_acc.view(),
                offsets.view(),
                cursor.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                losses.view(),
                rp,
            )?;
            b.barrier()?;
            moe_ops.permute_tokens(
                b,
                x.view(),
                topk_ids.view(),
                offsets.view(),
                cursor.view(),
                perm_x.view(),
                tok_slot.view(),
                perm_tok.view(),
                pp,
            )?;
            b.barrier()?;
            moe_ops.grouped_gemm_fwd(
                b,
                perm_x.view(),
                w_up.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                up_y.view(),
                up_p,
            )?;
            b.barrier()?;
            moe_ops.relu2_act_fwd(b, up_y.view(), act_y.view(), slots * h)?;
            b.barrier()?;
            moe_ops.grouped_gemm_fwd(
                b,
                act_y.view(),
                w_down.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                exp_y.view(),
                dn_p,
            )?;
            b.barrier()?;
            moe_ops.unpermute_combine_fwd(
                b,
                exp_y.view(),
                tok_slot.view(),
                topk_w.view(),
                out_y.view(),
                pp,
            )?;
            b.barrier()?;
            moe_ops.unpermute_combine_bwd(
                b,
                d_out_y.view(),
                exp_y.view(),
                tok_slot.view(),
                topk_w.view(),
                d_exp_y.view(),
                d_topk_w.view(),
                pp,
            )?;
            b.barrier()?;
            moe_ops.grouped_gemm_bwd_dx(
                b,
                d_exp_y.view(),
                w_down.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                d_act_y.view(),
                dn_p,
            )?;
            moe_ops.grouped_gemm_bwd_dw(
                b,
                d_exp_y.view(),
                act_y.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                d_w_down.view(),
                dn_p,
            )?;
            b.barrier()?;
            moe_ops.relu2_act_bwd(b, up_y.view(), d_act_y.view(), d_up_y.view(), slots * h)?;
            b.barrier()?;
            moe_ops.grouped_gemm_bwd_dx(
                b,
                d_up_y.view(),
                w_up.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                d_perm_x.view(),
                up_p,
            )?;
            moe_ops.grouped_gemm_bwd_dw(
                b,
                d_up_y.view(),
                perm_x.view(),
                tile_e.view(),
                tile_s.view(),
                tile_r.view(),
                tile_c.view(),
                d_w_up.view(),
                up_p,
            )?;
            b.barrier()?;
            moe_ops.unpermute_dx(b, d_perm_x.view(), tok_slot.view(), d_x.view(), pp)?;
            moe_ops.router_bwd(
                b,
                probs.view(),
                lse.view(),
                topk_ids.view(),
                topk_w.view(),
                d_topk_w.view(),
                counts.view(),
                d_logits.view(),
                rp,
            )
        });
        push_entry(
            &mut entries,
            "moe_grouped_relu2_fwd_bwd_e16_k4",
            &format!("N={n_tok},D={d},H={h},E={e},K={k}"),
            "f32",
            iters,
            us_moe_fb,
            0,
            moe_flops * 3.0,
        );
    }

    // -------------------------------------------------------------------------
    // 11. Phase 5: Gemma 4 Partial RoPE (head_dim=512), Mamba-2 SSD, Qwen4 GDN & HC
    // -------------------------------------------------------------------------
    {
        let g4_ops = backend.load_gemma4_bwd_ops().expect("load_gemma4_bwd_ops");
        let (bs, nh, seq, hd, rot) = (4usize, 16usize, 1024 / scale, 512usize, 128usize);
        let n = bs * nh * seq * hd;
        let x = backend
            .alloc_zeroed_buffer(n * 4, Placement::Device)
            .unwrap();
        let y = backend
            .alloc_zeroed_buffer(n * 4, Placement::Device)
            .unwrap();
        let rp = PartialRopeParams {
            num_seqs: bs as u32,
            num_heads: nh as u32,
            seq_len: seq as u32,
            head_dim: hd as u32,
            rotary_dim: rot as u32,
            pos_offset: 0,
            rope_theta: 1_000_000.0,
            _pad0: 0,
        };
        let iters = if quick { 5 } else { 50 };
        let us_rope = measure_batch(backend, 3, iters, |b| {
            g4_ops.partial_rope_fwd(b, x.view(), y.view(), rp)?;
            b.barrier()?;
            g4_ops.partial_rope_bwd(b, y.view(), x.view(), rp)
        });
        push_entry(
            &mut entries,
            "gemma4_partial_rope_hd512_fwd_bwd",
            &format!("[{bs},{nh},{seq},{hd}]"),
            "f32",
            iters,
            us_rope,
            n * 4 * 4,
            0.0,
        );
    }

    {
        let m2_ops = backend.load_mamba2_bwd_ops().expect("load_mamba2_bwd_ops");
        let (bs, t, nh, hd, ng, ns, csz) = (
            4usize,
            256 / scale,
            32usize,
            64usize,
            8usize,
            16usize,
            16usize,
        );
        let nc = t.div_ceil(csz);
        let u = backend
            .alloc_zeroed_buffer(bs * t * nh * hd * 4, Placement::Device)
            .unwrap();
        let dt = backend
            .alloc_zeroed_buffer(bs * t * nh * 4, Placement::Device)
            .unwrap();
        let a_neg = backend
            .alloc_zeroed_buffer(nh * ns * 4, Placement::Device)
            .unwrap();
        let b_m = backend
            .alloc_zeroed_buffer(bs * t * ng * ns * 4, Placement::Device)
            .unwrap();
        let c_m = backend
            .alloc_zeroed_buffer(bs * t * ng * ns * 4, Placement::Device)
            .unwrap();
        let d_s = backend
            .alloc_zeroed_buffer(nh * 4, Placement::Device)
            .unwrap();
        let cs = backend
            .alloc_zeroed_buffer(bs * nc * nh * hd * ns * 4, Placement::Device)
            .unwrap();
        let y = backend
            .alloc_zeroed_buffer(bs * t * nh * hd * 4, Placement::Device)
            .unwrap();
        let du = backend
            .alloc_zeroed_buffer(bs * t * nh * hd * 4, Placement::Device)
            .unwrap();
        let ddt = backend
            .alloc_zeroed_buffer(bs * t * nh * 4, Placement::Device)
            .unwrap();
        let da = backend
            .alloc_zeroed_buffer(nh * ns * 4, Placement::Device)
            .unwrap();
        let db = backend
            .alloc_zeroed_buffer(bs * t * ng * ns * 4, Placement::Device)
            .unwrap();
        let dc = backend
            .alloc_zeroed_buffer(bs * t * ng * ns * 4, Placement::Device)
            .unwrap();
        let dd = backend
            .alloc_zeroed_buffer(nh * 4, Placement::Device)
            .unwrap();
        let sp = Mamba2SsdTrainParams {
            batch: bs as u32,
            seq_len: t as u32,
            num_heads: nh as u32,
            head_dim: hd as u32,
            n_groups: ng as u32,
            n_state: ns as u32,
            chunk_size: csz as u32,
            num_chunks: nc as u32,
        };
        let iters = if quick { 3 } else { 20 };
        let us_ssd = measure_batch(backend, 2, iters, |b| {
            m2_ops.chunked_ssd_fwd(
                b,
                u.view(),
                dt.view(),
                a_neg.view(),
                b_m.view(),
                c_m.view(),
                d_s.view(),
                cs.view(),
                y.view(),
                sp,
            )?;
            b.barrier()?;
            m2_ops.chunked_ssd_bwd(
                b,
                u.view(),
                dt.view(),
                a_neg.view(),
                b_m.view(),
                c_m.view(),
                d_s.view(),
                cs.view(),
                y.view(),
                du.view(),
                ddt.view(),
                da.view(),
                db.view(),
                dc.view(),
                dd.view(),
                sp,
            )
        });
        push_entry(
            &mut entries,
            "mamba2_chunked_ssd_fwd_bwd",
            &format!("B={bs},T={t},H={nh},P={hd},N={ns}"),
            "f32",
            iters,
            us_ssd,
            0,
            0.0,
        );
    }

    {
        let gdn_ops = backend.load_gdn_bwd_ops().expect("load_gdn_bwd_ops");
        let (bs, t, hk, hv, dk, dv, csz) = (
            2usize,
            128 / scale,
            8usize,
            16usize,
            64usize,
            64usize,
            8usize,
        );
        let nc = t.div_ceil(csz);
        let q = backend
            .alloc_zeroed_buffer(bs * t * hk * dk * 4, Placement::Device)
            .unwrap();
        let k = backend
            .alloc_zeroed_buffer(bs * t * hk * dk * 4, Placement::Device)
            .unwrap();
        let v = backend
            .alloc_zeroed_buffer(bs * t * hv * dv * 4, Placement::Device)
            .unwrap();
        let g = backend
            .alloc_zeroed_buffer(bs * t * hv * 4, Placement::Device)
            .unwrap();
        let beta = backend
            .alloc_zeroed_buffer(bs * t * hv * 4, Placement::Device)
            .unwrap();
        let cs = backend
            .alloc_zeroed_buffer(bs * nc * hv * dv * dk * 4, Placement::Device)
            .unwrap();
        let out = backend
            .alloc_zeroed_buffer(bs * t * hv * dv * 4, Placement::Device)
            .unwrap();
        let scr = backend
            .alloc_zeroed_buffer(bs * hv * dv * csz * dk * 4, Placement::Device)
            .unwrap();
        let dq = backend
            .alloc_zeroed_buffer(bs * t * hk * dk * 4, Placement::Device)
            .unwrap();
        let dk_b = backend
            .alloc_zeroed_buffer(bs * t * hk * dk * 4, Placement::Device)
            .unwrap();
        let dv_b = backend
            .alloc_zeroed_buffer(bs * t * hv * dv * 4, Placement::Device)
            .unwrap();
        let dg = backend
            .alloc_zeroed_buffer(bs * t * hv * 4, Placement::Device)
            .unwrap();
        let db = backend
            .alloc_zeroed_buffer(bs * t * hv * 4, Placement::Device)
            .unwrap();
        let gp = GdnTrainParams {
            batch: bs as u32,
            seq_len: t as u32,
            hk: hk as u32,
            hv: hv as u32,
            dk: dk as u32,
            dv: dv as u32,
            chunk_size: csz as u32,
            num_chunks: nc as u32,
        };
        let iters = if quick { 3 } else { 20 };
        let us_gdn = measure_batch(backend, 2, iters, |b| {
            gdn_ops.gdn_chunked_fwd(
                b,
                q.view(),
                k.view(),
                v.view(),
                g.view(),
                beta.view(),
                cs.view(),
                out.view(),
                gp,
            )?;
            b.barrier()?;
            gdn_ops.gdn_chunked_bwd(
                b,
                q.view(),
                k.view(),
                v.view(),
                g.view(),
                beta.view(),
                cs.view(),
                out.view(),
                scr.view(),
                dq.view(),
                dk_b.view(),
                dv_b.view(),
                dg.view(),
                db.view(),
                gp,
            )
        });
        push_entry(
            &mut entries,
            "qwen4_gdn_chunked_fwd_bwd",
            &format!("B={bs},T={t},Hv={hv},Dk={dk},Dv={dv}"),
            "f32",
            iters,
            us_gdn,
            0,
            0.0,
        );

        let (nt, hc, hd) = (2048 / scale, 4usize, 2048usize);
        let x = backend
            .alloc_zeroed_buffer(nt * hc * hd * 4, Placement::Device)
            .unwrap();
        let br = backend
            .alloc_zeroed_buffer(nt * hd * 4, Placement::Device)
            .unwrap();
        let al = backend
            .alloc_zeroed_buffer(nt * hc * hc * 4, Placement::Device)
            .unwrap();
        let bt = backend
            .alloc_zeroed_buffer(nt * hc * 4, Placement::Device)
            .unwrap();
        let yo = backend
            .alloc_zeroed_buffer(nt * hc * hd * 4, Placement::Device)
            .unwrap();
        let dx = backend
            .alloc_zeroed_buffer(nt * hc * hd * 4, Placement::Device)
            .unwrap();
        let dbr = backend
            .alloc_zeroed_buffer(nt * hd * 4, Placement::Device)
            .unwrap();
        let dal = backend
            .alloc_zeroed_buffer(nt * hc * hc * 4, Placement::Device)
            .unwrap();
        let dbt = backend
            .alloc_zeroed_buffer(nt * hc * 4, Placement::Device)
            .unwrap();
        let hp = HcMixTrainParams {
            num_tokens: nt as u32,
            hc: hc as u32,
            hidden_dim: hd as u32,
            _pad0: 0,
        };
        let us_hc = measure_batch(backend, 3, iters, |b| {
            gdn_ops.hc_mix_fwd(b, x.view(), br.view(), al.view(), bt.view(), yo.view(), hp)?;
            b.barrier()?;
            gdn_ops.hc_mix_bwd(
                b,
                x.view(),
                br.view(),
                al.view(),
                bt.view(),
                yo.view(),
                dx.view(),
                dbr.view(),
                dal.view(),
                dbt.view(),
                hp,
            )
        });
        push_entry(
            &mut entries,
            "qwen4_hc_mix_fwd_bwd",
            &format!("N={nt},HC={hc},D={hd}"),
            "f32",
            iters,
            us_hc,
            nt * (4 * hc + 3) * hd * 4,
            0.0,
        );

        // Qwen4 QSA Block-Sparse Causal Attention Fwd+Bwd
        let (bs_q, hq_q, hkv_q, s_q, d_q, blk_q, tb_q) = (
            2usize,
            16usize,
            4usize,
            512 / scale,
            128usize,
            32usize,
            4usize,
        );
        let q_q = backend
            .alloc_zeroed_buffer(bs_q * hq_q * s_q * d_q * 4, Placement::Device)
            .unwrap();
        let k_q = backend
            .alloc_zeroed_buffer(bs_q * hkv_q * s_q * d_q * 4, Placement::Device)
            .unwrap();
        let v_q = backend
            .alloc_zeroed_buffer(bs_q * hkv_q * s_q * d_q * 4, Placement::Device)
            .unwrap();
        let blk_host: Vec<u32> = (0..bs_q * s_q * tb_q).map(|i| (i % tb_q) as u32).collect();
        let blks = backend.device_buffer_from_slice(&blk_host).unwrap();
        let o_q = backend
            .alloc_zeroed_buffer(bs_q * hq_q * s_q * d_q * 4, Placement::Device)
            .unwrap();
        let lse_q = backend
            .alloc_zeroed_buffer(bs_q * hq_q * s_q * 4, Placement::Device)
            .unwrap();
        let dq_q = backend
            .alloc_zeroed_buffer(bs_q * hq_q * s_q * d_q * 4, Placement::Device)
            .unwrap();
        let dk_q = backend
            .alloc_zeroed_buffer(bs_q * hkv_q * s_q * d_q * 4, Placement::Device)
            .unwrap();
        let dv_q = backend
            .alloc_zeroed_buffer(bs_q * hkv_q * s_q * d_q * 4, Placement::Device)
            .unwrap();
        let qp = QsaSparseAttnParams {
            batch: bs_q as u32,
            hq: hq_q as u32,
            hkv: hkv_q as u32,
            seq_len: s_q as u32,
            head_dim: d_q as u32,
            block_size: blk_q as u32,
            top_b: tb_q as u32,
            scale: 1.0 / (d_q as f32).sqrt(),
        };
        let iters_qsa = if quick { 3 } else { 20 };
        let us_qsa = measure_batch(backend, 2, iters_qsa, |b| {
            gdn_ops.qsa_sparse_attn_fwd(
                b,
                q_q.view(),
                k_q.view(),
                v_q.view(),
                blks.view(),
                o_q.view(),
                lse_q.view(),
                qp,
            )?;
            b.barrier()?;
            gdn_ops.qsa_sparse_attn_bwd(
                b,
                q_q.view(),
                k_q.view(),
                v_q.view(),
                blks.view(),
                o_q.view(),
                lse_q.view(),
                o_q.view(),
                dq_q.view(),
                dk_q.view(),
                dv_q.view(),
                qp,
            )
        });
        push_entry(
            &mut entries,
            "qwen4_qsa_sparse_attn_fwd_bwd",
            &format!("B={bs_q},Hq={hq_q},S={s_q},D={d_q},topB={tb_q}"),
            "f32",
            iters_qsa,
            us_qsa,
            0,
            0.0,
        );
    }

    // -------------------------------------------------------------------------
    // 12. Phase 5: Mamba-2 Gated RMSNorm & Gemma 4 2D Axial RoPE
    // -------------------------------------------------------------------------
    {
        let m2_ops = backend.load_mamba2_bwd_ops().expect("load_mamba2_bwd_ops");
        let (rows, d_in, ng) = (4096 / scale, 4096usize, 8usize);
        let x = backend
            .alloc_zeroed_buffer(rows * d_in * 4, Placement::Device)
            .unwrap();
        let z = backend
            .alloc_zeroed_buffer(rows * d_in * 4, Placement::Device)
            .unwrap();
        let w = backend
            .alloc_zeroed_buffer(d_in * 4, Placement::Device)
            .unwrap();
        let inv = backend
            .alloc_zeroed_buffer(rows * ng * 4, Placement::Device)
            .unwrap();
        let y = backend
            .alloc_zeroed_buffer(rows * d_in * 4, Placement::Device)
            .unwrap();
        let dx = backend
            .alloc_zeroed_buffer(rows * d_in * 4, Placement::Device)
            .unwrap();
        let dz = backend
            .alloc_zeroed_buffer(rows * d_in * 4, Placement::Device)
            .unwrap();
        let dw = backend
            .alloc_zeroed_buffer(d_in * 4, Placement::Device)
            .unwrap();
        let gp = Mamba2GatedNormTrainParams {
            rows: rows as u32,
            d_inner: d_in as u32,
            n_groups: ng as u32,
            eps: 1e-5,
        };
        let iters = if quick { 5 } else { 50 };
        let us_gn = measure_batch(backend, 3, iters, |b| {
            m2_ops.grouped_rmsnorm_gated_fwd(
                b,
                x.view(),
                z.view(),
                w.view(),
                inv.view(),
                y.view(),
                gp,
            )?;
            b.barrier()?;
            m2_ops.grouped_rmsnorm_gated_bwd(
                b,
                x.view(),
                z.view(),
                w.view(),
                inv.view(),
                y.view(),
                dx.view(),
                dz.view(),
                dw.view(),
                gp,
            )
        });
        push_entry(
            &mut entries,
            "mamba2_gated_rmsnorm_fwd_bwd",
            &format!("[{rows},{d_in}],G={ng}"),
            "f32",
            iters,
            us_gn,
            rows * d_in * 8 * 4,
            0.0,
        );

        let g4_ops = backend.load_gemma4_bwd_ops().expect("load_gemma4_bwd_ops");
        let (bs, nh, np, hd) = (4usize, 16usize, 1024 / scale, 128usize);
        let n_ax = bs * nh * np * hd;
        let xa = backend
            .alloc_zeroed_buffer(n_ax * 4, Placement::Device)
            .unwrap();
        let ya = backend
            .alloc_zeroed_buffer(n_ax * 4, Placement::Device)
            .unwrap();
        let px = backend
            .alloc_zeroed_buffer(np * 4, Placement::Device)
            .unwrap();
        let py = backend
            .alloc_zeroed_buffer(np * 4, Placement::Device)
            .unwrap();
        let ap = AxialRope2dParams {
            batch: bs as u32,
            num_heads: nh as u32,
            num_patches: np as u32,
            head_dim: hd as u32,
            rope_theta: 100.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let us_ax = measure_batch(backend, 3, iters, |b| {
            g4_ops.axial_rope_2d_fwd(b, xa.view(), px.view(), py.view(), ya.view(), ap)?;
            b.barrier()?;
            g4_ops.axial_rope_2d_bwd(b, ya.view(), px.view(), py.view(), xa.view(), ap)
        });
        push_entry(
            &mut entries,
            "gemma4_axial_rope_2d_fwd_bwd",
            &format!("[{bs},{nh},{np},{hd}]"),
            "f32",
            iters,
            us_ax,
            n_ax * 4 * 4,
            0.0,
        );
    }

    // -------------------------------------------------------------------------
    // 13. Phase 6: Mixed FP8 Quant/Transpose+Amax + cuBLASLt E4M3/E5M2 GEMMs
    // -------------------------------------------------------------------------
    {
        let fp8_ops = backend.load_fp8_train_ops().expect("load_fp8_train_ops");
        let rows = 4096 / scale;
        let cols = 4096usize;
        let n = rows * cols;
        let src_bf16 = backend.alloc_buffer(n * 2, Placement::Device).unwrap();
        let dst_fp8 = backend.alloc_buffer(n, Placement::Device).unwrap();
        let dst_t_fp8 = backend.alloc_buffer(n, Placement::Device).unwrap();
        let scale_buf = backend.device_buffer_from_slice(&[1.0_f32]).unwrap();
        let amax_buf = backend
            .alloc_filled_u32_buffer(1, 0, Placement::Device)
            .unwrap();
        let iters = if quick { 10 } else { 80 };

        let us_q = measure_batch(backend, 5, iters, |b| {
            train_ops.zero_u32(b, amax_buf.view(), 1)?;
            b.barrier()?;
            fp8_ops.quant_amax_bf16(
                b,
                src_bf16.view(),
                dst_fp8.view(),
                scale_buf.view(),
                amax_buf.view(),
                n,
                Fp8Format::E4m3,
            )
        });
        push_entry(
            &mut entries,
            "fp8_quant_amax_bf16_4096x4096",
            &format!("[{rows},{cols}]"),
            "bf16->e4m3",
            iters,
            us_q,
            n * 3,
            0.0,
        );

        let us_tq = measure_batch(backend, 5, iters, |b| {
            train_ops.zero_u32(b, amax_buf.view(), 1)?;
            b.barrier()?;
            fp8_ops.quant_transpose_amax_bf16(
                b,
                src_bf16.view(),
                dst_t_fp8.view(),
                scale_buf.view(),
                amax_buf.view(),
                rows,
                cols,
                Fp8Format::E4m3,
            )
        });
        push_entry(
            &mut entries,
            "fp8_transpose_quant_amax_bf16_4096",
            &format!("[{rows},{cols}]"),
            "bf16->e4m3",
            iters,
            us_tq,
            n * 3,
            0.0,
        );

        // FP8 Tensor Core GEMMs via Backend::try_encode_fp8_gemm_ex (CUDA cuBLASLt)
        let m = rows;
        let k = cols;
        let n_d = cols;
        let a_fp8 = backend.alloc_buffer(m * k, Placement::Device).unwrap();
        let b_fp8 = backend.alloc_buffer(n_d * k, Placement::Device).unwrap();
        let c_bf16 = backend
            .alloc_buffer(m * n_d * 2, Placement::Device)
            .unwrap();
        let s_a = backend.device_buffer_from_slice(&[1.0_f32]).unwrap();
        let s_b = backend.device_buffer_from_slice(&[1.0_f32]).unwrap();
        let desc_e4m3 = Fp8GemmDescriptor::from_gemm(GemmDescriptor {
            m,
            k,
            n: n_d,
            layout: GemmLayout::Nt,
            in_dtype: DType::F8E4M3,
            out_dtype: DType::BF16,
            alpha: 1.0,
            beta: 0.0,
        });
        let mut probe_batch = backend.begin_batch().unwrap();
        let fp8_supported = probe_batch
            .try_encode_fp8_gemm_ex(
                a_fp8.view(),
                b_fp8.view(),
                s_a.view(),
                s_b.view(),
                None,
                c_bf16.view(),
                None,
                desc_e4m3,
            )
            .unwrap_or(false);
        let _ = probe_batch.commit_and_wait();

        if fp8_supported {
            let iters_g = if quick { 5 } else { 50 };
            let us_fp8_fwd = measure_batch(backend, 5, iters_g, |b| {
                let _ = b.try_encode_fp8_gemm_ex(
                    a_fp8.view(),
                    b_fp8.view(),
                    s_a.view(),
                    s_b.view(),
                    None,
                    c_bf16.view(),
                    None,
                    desc_e4m3,
                )?;
                Ok(())
            });
            let flops_fp8 = 2.0 * (m as f64) * (k as f64) * (n_d as f64);
            push_entry(
                &mut entries,
                "fp8_gemm_e4m3_4096",
                &format!("[{m},{k}]@[{n_d},{k}]^T"),
                "e4m3->bf16",
                iters_g,
                us_fp8_fwd,
                m * k + n_d * k + m * n_d * 2,
                flops_fp8,
            );

            let desc_mixed = Fp8GemmDescriptor {
                base: GemmDescriptor {
                    m,
                    k,
                    n: n_d,
                    layout: GemmLayout::Nt,
                    in_dtype: DType::F8E5M2,
                    out_dtype: DType::BF16,
                    alpha: 1.0,
                    beta: 0.0,
                },
                b_dtype: Some(DType::F8E4M3),
                fast_accum: true,
            };
            let us_fp8_bwd = measure_batch(backend, 5, iters_g, |b| {
                let _ = b.try_encode_fp8_gemm_ex(
                    a_fp8.view(),
                    b_fp8.view(),
                    s_a.view(),
                    s_b.view(),
                    None,
                    c_bf16.view(),
                    None,
                    desc_mixed,
                )?;
                Ok(())
            });
            push_entry(
                &mut entries,
                "fp8_gemm_e5m2_e4m3_bwd_4096",
                &format!("[{m},{k}]@[{n_d},{k}]^T"),
                "e5m2xe4m3->bf16",
                iters_g,
                us_fp8_bwd,
                m * k + n_d * k + m * n_d * 2,
                flops_fp8,
            );
        }
    }

    // -------------------------------------------------------------------------
    // 14. Phase 6/7/8: End-to-End BF16 Transformer Decoder Layer Step (RMSNorm + QKV/O + GQA
    //     FlashAttn-2 + SwiGLU + Zero-Sync AdamW) Comparing Eager vs Whole-Step CUDA Graph Replay
    // -------------------------------------------------------------------------
    {
        let s = if quick { 512usize } else { 2048usize };
        let d = 2048usize;
        let nh = 16usize;
        let kvh = 4usize;
        let hd = d / nh; // 128
        let kv_d = kvh * hd; // 512
        let inter = 5632usize;

        let x = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let norm1 = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let w_norm1 = backend.alloc_buffer(d * 2, Placement::Device).unwrap();
        let w_q = backend.alloc_buffer(d * d * 2, Placement::Device).unwrap();
        let w_k = backend
            .alloc_buffer(kv_d * d * 2, Placement::Device)
            .unwrap();
        let w_v = backend
            .alloc_buffer(kv_d * d * 2, Placement::Device)
            .unwrap();
        let w_o = backend.alloc_buffer(d * d * 2, Placement::Device).unwrap();
        let w_gu = backend
            .alloc_buffer(inter * 2 * d * 2, Placement::Device)
            .unwrap();
        let w_dn = backend
            .alloc_buffer(d * inter * 2, Placement::Device)
            .unwrap();

        let q = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let k = backend
            .alloc_buffer(s * kv_d * 2, Placement::Device)
            .unwrap();
        let v = backend
            .alloc_buffer(s * kv_d * 2, Placement::Device)
            .unwrap();
        let attn_o = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let proj_o = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let lse = backend.alloc_buffer(s * nh * 4, Placement::Device).unwrap();
        let delta = backend.alloc_buffer(s * nh * 4, Placement::Device).unwrap();
        let norm2 = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let gu = backend
            .alloc_buffer(s * inter * 2 * 2, Placement::Device)
            .unwrap();
        let swi = backend
            .alloc_buffer(s * inter * 2, Placement::Device)
            .unwrap();
        let mlp_o = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();

        let dy = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let d_swi = backend
            .alloc_buffer(s * inter * 2, Placement::Device)
            .unwrap();
        let d_gu = backend
            .alloc_buffer(s * inter * 2 * 2, Placement::Device)
            .unwrap();
        let d_norm2 = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let d_attn_o = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let d_q = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let d_q_f32 = backend.alloc_buffer(s * d * 4, Placement::Device).unwrap();
        let d_k = backend
            .alloc_buffer(s * kv_d * 4, Placement::Device)
            .unwrap();
        let d_v = backend
            .alloc_buffer(s * kv_d * 4, Placement::Device)
            .unwrap();
        let d_norm1 = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();
        let d_x = backend.alloc_buffer(s * d * 2, Placement::Device).unwrap();

        let dw_o = backend.alloc_buffer(d * d * 4, Placement::Device).unwrap();
        let dw_q = backend.alloc_buffer(d * d * 4, Placement::Device).unwrap();
        let dw_gu = backend
            .alloc_buffer(d * inter * 2 * 4, Placement::Device)
            .unwrap();
        let dw_dn = backend
            .alloc_buffer(inter * d * 4, Placement::Device)
            .unwrap();

        // Zero-Sync Guarded AdamW state for MLP down-projection parameter
        let p_cnt = d * inter;
        let p_f32 = backend.alloc_buffer(p_cnt * 4, Placement::Device).unwrap();
        let m_f32 = backend.alloc_buffer(p_cnt * 4, Placement::Device).unwrap();
        let v_f32 = backend.alloc_buffer(p_cnt * 4, Placement::Device).unwrap();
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
        let adamw_p = OptimAdamWGuardedParams {
            count: p_cnt as u32,
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            bc1_inv: 10.0,
            bc2_inv: 1000.0,
            use_ctrl: 2,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let fwd_sdpa = SdpaFwdParams {
            q_len: s as u32,
            kv_len: s as u32,
            n_heads: nh as u32,
            kv_heads: kvh as u32,
            head_dim: hd as u32,
            q_pos_offset: 0,
            scale: 1.0 / (hd as f32).sqrt(),
            _pad: 0,
        };
        let bwd_sdpa = SdpaBwdParams {
            q_len: s as u32,
            kv_len: s as u32,
            n_heads: nh as u32,
            kv_heads: kvh as u32,
            head_dim: hd as u32,
            mask_mode: SdpaMaskMode::Causal as u32,
            split_or_window: 0,
            accumulate_kv: 0,
            scale: 1.0 / (hd as f32).sqrt(),
            _pad0: 1, // Reuse `lse` from `sdpa_fwd_causal_bf16` above
            _pad1: 0,
            _pad2: 0,
        };

        let is_cuda = backend.caps().kind == DeviceKind::Cuda;
        let dummy_bias = backend.alloc_zeroed_buffer(4, Placement::Device).unwrap();

        let encode_layer_step = |b: &mut B::Batch| -> tensa_core::Result<()> {
            // Forward
            train_ops.rmsnorm_bf16(b, x.view(), w_norm1.view(), norm1.view(), s, d, 1e-6)?;
            b.barrier()?;
            b.parallel_branch_begin()?;
            train_ops.bf16_gemm_nt(
                b,
                norm1.view(),
                w_q.view(),
                None,
                dummy_bias.view(),
                q.view(),
                s,
                d,
                d,
                is_cuda,
            )?;
            b.parallel_branch_next()?;
            train_ops.bf16_gemm_nt(
                b,
                norm1.view(),
                w_k.view(),
                None,
                dummy_bias.view(),
                k.view(),
                s,
                kv_d,
                d,
                is_cuda,
            )?;
            b.parallel_branch_next()?;
            train_ops.bf16_gemm_nt(
                b,
                norm1.view(),
                w_v.view(),
                None,
                dummy_bias.view(),
                v.view(),
                s,
                kv_d,
                d,
                is_cuda,
            )?;
            b.parallel_branch_join()?;
            train_ops.sdpa_fwd_causal_bf16(
                b,
                q.view(),
                k.view(),
                v.view(),
                attn_o.view(),
                lse.view(),
                &fwd_sdpa,
            )?;
            b.barrier()?;
            train_ops.bf16_gemm_nt(
                b,
                attn_o.view(),
                w_o.view(),
                None,
                dummy_bias.view(),
                proj_o.view(),
                s,
                d,
                d,
                is_cuda,
            )?;
            b.barrier()?;
            train_ops.add_rmsnorm_bf16(
                b,
                x.view(),
                proj_o.view(),
                w_norm1.view(),
                proj_o.view(),
                norm2.view(),
                1.0,
                s,
                d,
                1e-6,
            )?;
            b.barrier()?;
            train_ops.bf16_gemm_nt(
                b,
                norm2.view(),
                w_gu.view(),
                None,
                dummy_bias.view(),
                gu.view(),
                s,
                inter * 2,
                d,
                is_cuda,
            )?;
            b.barrier()?;
            train_ops.swiglu_split_bf16(b, gu.view(), swi.view(), s, inter)?;
            b.barrier()?;
            train_ops.bf16_gemm_nt(
                b,
                swi.view(),
                w_dn.view(),
                None,
                dummy_bias.view(),
                mlp_o.view(),
                s,
                d,
                inter,
                is_cuda,
            )?;
            b.barrier()?;
            train_ops.add_scaled_bf16(b, proj_o.view(), mlp_o.view(), mlp_o.view(), 1.0, s * d)?;
            b.barrier()?;
            // Backward Region A: overlap full MLP + Attn-O activation chain (Branch 0) against
            // `dw_dn -> Zero-Sync AdamW(dw_dn)` (Branch 1), hiding the entire 204 us HBM-bound
            // AdamW step completely behind compute-bound backward GEMMs!
            b.parallel_branch_begin()?;
            train_ops.bf16_gemm_nn(
                b,
                dy.view(),
                w_dn.view(),
                d_swi.view(),
                s,
                d,
                inter,
                1.0,
                0.0,
                false,
            )?;
            b.barrier()?;
            train_ops.swiglu_split_bwd_bf16(b, gu.view(), d_swi.view(), d_gu.view(), s, inter)?;
            b.barrier()?;
            train_ops.bf16_gemm_nn(
                b,
                d_gu.view(),
                w_gu.view(),
                d_norm2.view(),
                s,
                inter * 2,
                d,
                1.0,
                0.0,
                false,
            )?;
            b.barrier()?;
            train_ops.rmsnorm_bwd_bf16(
                b,
                proj_o.view(),
                w_norm1.view(),
                d_norm2.view(),
                d_norm2.view(),
                s,
                d,
                true,
                1e-6,
                0.0,
            )?;
            b.barrier()?;
            train_ops.add_scaled_bf16(b, d_norm2.view(), dy.view(), d_norm2.view(), 1.0, s * d)?;
            b.barrier()?;
            train_ops.bf16_gemm_nn(
                b,
                d_norm2.view(),
                w_o.view(),
                d_attn_o.view(),
                s,
                d,
                d,
                1.0,
                0.0,
                false,
            )?;
            b.parallel_branch_next()?;
            train_ops.bf16_gemm_tn_f32(
                b,
                swi.view(),
                dy.view(),
                dw_dn.view(),
                inter,
                s,
                d,
                1.0,
                0.0,
                false,
            )?;
            b.barrier()?;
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
                p_f32.view(),
                dw_dn.view(),
                m_f32.view(),
                v_f32.view(),
                ctrl.view(),
                &adamw_p,
            )?;
            b.parallel_branch_join()?;

            // Backward Region B: overlap single-pass 5-GEMM FA2 backward (`sdpa_bwd`) against
            // `dw_gu` AND `dw_o` concurrently across 3 streams!
            b.parallel_branch_begin()?;
            train_ops.sdpa_bwd_bf16(
                b,
                q.view(),
                k.view(),
                v.view(),
                attn_o.view(),
                d_attn_o.view(),
                d_q.view(),
                Some(d_q_f32.view()),
                lse.view(),
                delta.view(),
                d_k.view(),
                d_v.view(),
                &bwd_sdpa,
            )?;
            b.parallel_branch_next()?;
            train_ops.bf16_gemm_tn_f32(
                b,
                norm2.view(),
                d_gu.view(),
                dw_gu.view(),
                d,
                s,
                inter * 2,
                1.0,
                0.0,
                false,
            )?;
            b.parallel_branch_next()?;
            train_ops.bf16_gemm_tn_f32(
                b,
                attn_o.view(),
                d_norm2.view(),
                dw_o.view(),
                d,
                s,
                d,
                1.0,
                0.0,
                false,
            )?;
            b.parallel_branch_join()?;

            // Backward Region C: overlap `d_norm1 -> rmsnorm_bwd(d_x)` against `dw_q`!
            b.parallel_branch_begin()?;
            train_ops.bf16_gemm_nn(
                b,
                d_q.view(),
                w_q.view(),
                d_norm1.view(),
                s,
                d,
                d,
                1.0,
                0.0,
                false,
            )?;
            b.barrier()?;
            train_ops.rmsnorm_bwd_bf16(
                b,
                x.view(),
                w_norm1.view(),
                d_norm1.view(),
                d_x.view(),
                s,
                d,
                true,
                1e-6,
                0.0,
            )?;
            b.parallel_branch_next()?;
            train_ops.bf16_gemm_tn_f32(
                b,
                norm1.view(),
                d_q.view(),
                dw_q.view(),
                d,
                s,
                d,
                1.0,
                0.0,
                false,
            )?;
            b.parallel_branch_join()
        };

        let iters_e2e = if quick { 3 } else { 25 };
        let us_eager = measure_batch(backend, 3, iters_e2e, |b| encode_layer_step(b));
        // Fwd + Bwd GEMMs (~6 * S * (2*D*D + 2*D*kv_d + 3*D*inter)) + Causal SDPA (7 * H * S^2 *
        // hd)
        let layer_flops = 6.0 * (s as f64) * ((2 * d * d + 2 * d * kv_d + 3 * d * inter) as f64)
            + 7.0 * (nh as f64) * (s as f64) * (s as f64) * (hd as f64);
        push_entry(
            &mut entries,
            "e2e_transformer_layer_bf16_eager",
            &format!("S={s},D={d},H={nh},KV={kvh},I={inter}"),
            "bf16",
            iters_e2e,
            us_eager,
            0,
            layer_flops,
        );

        // Whole-Step CUDA Graph Capture & Replay (zero host launch overhead)
        if backend.begin_step_graph_capture().is_ok() {
            let cap_res = (|| -> tensa_core::Result<u64> {
                let mut b = backend.begin_batch()?;
                encode_layer_step(&mut b)?;
                let _ = b.commit_async();
                backend.end_step_graph_capture()
            })();
            match cap_res {
                Ok(handle) => {
                    for _ in 0..3 {
                        backend
                            .replay_step_graph(handle)
                            .expect("warmup graph replay");
                    }
                    backend.synchronize_device().expect("sync graph warmup");
                    let t0 = Instant::now();
                    for _ in 0..iters_e2e {
                        backend
                            .replay_step_graph(handle)
                            .expect("timed graph replay");
                    }
                    backend.synchronize_device().expect("sync graph timed");
                    let us_graph = t0.elapsed().as_secs_f64() * 1e6 / (iters_e2e as f64);
                    backend.destroy_step_graph(handle);
                    push_entry(
                        &mut entries,
                        "e2e_transformer_layer_bf16_cudagraph",
                        &format!("S={s},D={d},H={nh},KV={kvh},I={inter}"),
                        "bf16",
                        iters_e2e,
                        us_graph,
                        0,
                        layer_flops,
                    );
                }
                Err(_) => {
                    backend.abort_step_graph_capture();
                }
            }
        }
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
