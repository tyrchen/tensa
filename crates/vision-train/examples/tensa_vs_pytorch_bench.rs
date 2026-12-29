//! Comprehensive Apple Silicon / CUDA / CPU Single-Device Benchmark Suite designed for
//! apples-to-apples comparison against PyTorch 2.x (`benchmarks/tensa_vs_pytorch.py`).
//!
//! Run with:
//! `cargo run --release -p tensa-vision-train --example tensa_vs_pytorch_bench -- --json-out
//! benchmarks/results/tensa_raw.json`
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::disallowed_methods)]

use std::{path::PathBuf, sync::Arc, time::Instant};

use serde::Serialize;
use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_graph::{GraphBuilder, GraphUnaryOp, JitBackend, JitCompiler};
use tensa_nn::{Module, TransformerBlock};
use tensa_optim::{AdamW, Optimizer, ParamGroup};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tensa_vision_train::{
    CtcAsrModel, DiTConfig, DiTModel, PinnMlp, flow_matching_loss, pinn_helmholtz_1d_loss,
    sinusoidal_timestep_embedding,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BenchEntry {
    id: String,
    label: String,
    device: String,
    mean_ms: f64,
    throughput: f64,
    throughput_unit: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DeviceSummary {
    device: String,
    allocator_hit_rate_pct: f64,
    peak_live_mib: f64,
    entries: Vec<BenchEntry>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TensaBenchSuite {
    framework: String,
    version: String,
    cold_start_ms: f64,
    devices: Vec<DeviceSummary>,
}

fn bench_device<B: PrimBackend + JitBackend>(
    device_tag: &str,
    dev: &Device<B>,
) -> Result<DeviceSummary> {
    dev.manual_seed(42);
    let mut entries = Vec::new();
    println!("\n==================== tensa ({device_tag}) ====================");

    // 1. FP32 GEMM 1024^3
    for &(n, iters) in &[(1024_usize, 15_usize), (2048_usize, 6_usize)] {
        let a = Tensor::randn(dev, [n, n])?;
        let b = Tensor::randn(dev, [n, n])?;
        for _ in 0..3 {
            let _ = a.matmul(&b)?;
            dev.flush()?;
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = a.matmul(&b)?;
            dev.flush()?;
        }
        let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let flops = 2.0 * (n as f64).powi(3);
        let tflops = (flops / (mean_ms / 1000.0)) / 1e12;
        println!("gemm_{n}: {mean_ms:.2} ms | {tflops:.3} TFLOP/s");
        entries.push(BenchEntry {
            id: format!("gemm_{n}"),
            label: format!("FP32 GEMM ({n}x{n}x{n})"),
            device: device_tag.to_owned(),
            mean_ms,
            throughput: tflops,
            throughput_unit: "TFLOP/s".to_owned(),
        });
    }

    // 2. 8-op Elementwise Fusion Chain (1M floats) via tensa-graph JIT
    {
        let n = 1_048_576_usize;
        let x = Tensor::randn(dev, [n])?;
        let y = Tensor::randn(dev, [n])?;
        let mut g = GraphBuilder::new();
        let ix = g.input(DType::F32);
        let iy = g.input(DType::F32);
        let a = g.affine(ix, 1.1, 0.0);
        let b = g.add(a, iy);
        let c = g.silu(b);
        let d = g.affine(iy, 0.5, 0.0);
        let e = g.sub(ix, d);
        let f = g.sigmoid(e);
        let prod = g.mul(c, f);
        let abs_x = g.unary(GraphUnaryOp::Abs, ix);
        let neg_abs = g.unary(GraphUnaryOp::Neg, abs_x);
        let tail = g.unary(GraphUnaryOp::Exp, neg_abs);
        let out_id = g.add(prod, tail);
        let graph = g.finish(vec![out_id]);

        let jit = JitCompiler::new(dev.clone());
        let prog = jit.compile(&graph)?;
        for _ in 0..3 {
            let _ = prog.run(&[&x, &y])?;
        }
        let iters = 30;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = prog.run(&[&x, &y])?;
        }
        let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        // Effective bandwidth: 2 inputs + 1 output = 12 bytes/elem
        let gbps = ((n as f64) * 12.0 / (mean_ms / 1000.0)) / 1e9;
        println!("fused_8op_1m: {mean_ms:.3} ms | {gbps:.1} GB/s");
        entries.push(BenchEntry {
            id: "fused_8op_1m".to_owned(),
            label: "Fused 8-Op Elementwise Chain (1M FP32)".to_owned(),
            device: device_tag.to_owned(),
            mean_ms,
            throughput: gbps,
            throughput_unit: "GB/s".to_owned(),
        });
    }

    // 3. Causal Transformer 4L (B=4, S=128, D=256, H=8, MLP=1024) + AdamW
    {
        let (b, s, d, h, mlp) = (4, 128, 256, 8, 1024);
        let mut blocks = Vec::new();
        let mut params = Vec::new();
        for _ in 0..4 {
            let blk = TransformerBlock::new(dev, d, h, h, mlp, 1e-5)?;
            params.extend(blk.parameters());
            blocks.push(blk);
        }
        let mut opt = AdamW::new(vec![ParamGroup::new(params, 1e-3, 0.01)]);
        let x_in = Variable::constant(Tensor::randn(dev, [b, s, d])?);
        let target = Variable::constant(Tensor::randn(dev, [b, s, d])?);

        for _ in 0..2 {
            opt.zero_grad();
            let mut h_var = x_in.clone();
            for blk in &blocks {
                h_var = blk.forward(&h_var, true)?;
            }
            let loss = h_var.mse_loss(&target)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let steps = 10;
        let t0 = Instant::now();
        for _ in 0..steps {
            opt.zero_grad();
            let mut h_var = x_in.clone();
            for blk in &blocks {
                h_var = blk.forward(&h_var, true)?;
            }
            let loss = h_var.mse_loss(&target)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
        let tok_s = (b * s) as f64 / (mean_ms / 1000.0);
        println!("transformer_4l_s128: {mean_ms:.2} ms/step | {tok_s:.0} tokens/s");
        entries.push(BenchEntry {
            id: "transformer_4l_s128".to_owned(),
            label: "Causal Transformer 4L (B=4, S=128, D=256, AdamW)".to_owned(),
            device: device_tag.to_owned(),
            mean_ms,
            throughput: tok_s,
            throughput_unit: "tokens/s".to_owned(),
        });
    }

    // 4. Mid-Scale Causal Transformer 4L (B=4, S=256, D=512, H=8, MLP=1536) + AdamW
    {
        let (b, s, d, h, mlp) = (4, 256, 512, 8, 1536);
        let mut blocks = Vec::new();
        let mut params = Vec::new();
        for _ in 0..4 {
            let blk = TransformerBlock::new(dev, d, h, h, mlp, 1e-5)?;
            params.extend(blk.parameters());
            blocks.push(blk);
        }
        let mut opt = AdamW::new(vec![ParamGroup::new(params, 1e-3, 0.01)]);
        let x_in = Variable::constant(Tensor::randn(dev, [b, s, d])?);
        let target = Variable::constant(Tensor::randn(dev, [b, s, d])?);

        for _ in 0..2 {
            opt.zero_grad();
            let mut h_var = x_in.clone();
            for blk in &blocks {
                h_var = blk.forward(&h_var, true)?;
            }
            let loss = h_var.mse_loss(&target)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let steps = 5;
        let t0 = Instant::now();
        for _ in 0..steps {
            opt.zero_grad();
            let mut h_var = x_in.clone();
            for blk in &blocks {
                h_var = blk.forward(&h_var, true)?;
            }
            let loss = h_var.mse_loss(&target)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
        let tok_s = (b * s) as f64 / (mean_ms / 1000.0);
        println!("transformer_4l_s256_d512: {mean_ms:.2} ms/step | {tok_s:.0} tokens/s");
        entries.push(BenchEntry {
            id: "transformer_4l_s256_d512".to_owned(),
            label: "Causal Transformer 4L (B=4, S=256, D=512, AdamW)".to_owned(),
            device: device_tag.to_owned(),
            mean_ms,
            throughput: tok_s,
            throughput_unit: "tokens/s".to_owned(),
        });
    }

    // 4b. Long-Sequence Causal Transformer 4L (B=2, S=1024, D=512, H=8, MLP=1536) + AdamW
    {
        let (b, s, d, h, mlp) = (2, 1024, 512, 8, 1536);
        let mut blocks = Vec::new();
        let mut params = Vec::new();
        for _ in 0..4 {
            let blk = TransformerBlock::new(dev, d, h, h, mlp, 1e-5)?;
            params.extend(blk.parameters());
            blocks.push(blk);
        }
        let mut opt = AdamW::new(vec![ParamGroup::new(params, 1e-3, 0.01)]);
        let x_in = Variable::constant(Tensor::randn(dev, [b, s, d])?);
        let target = Variable::constant(Tensor::randn(dev, [b, s, d])?);

        for _ in 0..2 {
            opt.zero_grad();
            let mut h_var = x_in.clone();
            for blk in &blocks {
                h_var = blk.forward(&h_var, true)?;
            }
            let loss = h_var.mse_loss(&target)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let steps = 5;
        let t0 = Instant::now();
        for _ in 0..steps {
            opt.zero_grad();
            let mut h_var = x_in.clone();
            for blk in &blocks {
                h_var = blk.forward(&h_var, true)?;
            }
            let loss = h_var.mse_loss(&target)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
        let tok_s = (b * s) as f64 / (mean_ms / 1000.0);
        println!("transformer_4l_s1024_d512: {mean_ms:.2} ms/step | {tok_s:.0} tokens/s");
        entries.push(BenchEntry {
            id: "transformer_4l_s1024_d512".to_owned(),
            label: "Long-Seq Causal Transformer 4L (B=2, S=1024, D=512, AdamW)".to_owned(),
            device: device_tag.to_owned(),
            mean_ms,
            throughput: tok_s,
            throughput_unit: "tokens/s".to_owned(),
        });
    }

    // 5. 2D Diffusion DiT Flow Matching 4L (B=8, 3x32x32, patch=4, D=256) + AdamW
    {
        let b = 8;
        let dit = DiTModel::new(
            dev,
            DiTConfig {
                in_channels: 3,
                image_size: 32,
                patch_size: 4,
                hidden_size: 256,
                depth: 4,
                num_heads: 4,
                mlp_dim: 512,
            },
        )?;
        let mut opt = AdamW::new(vec![ParamGroup::new(dit.parameters(), 1e-3, 0.01)]);
        let x_clean = Tensor::randn(dev, [b, 3, 32, 32])?;
        let noise = Tensor::randn(dev, [b, 3, 32, 32])?;
        let t_vals: Vec<f32> = (0..b).map(|i| (i as f32 + 0.5) / b as f32).collect();
        let t_b = Tensor::from_slice_f32(dev, &t_vals, [b, 1, 1, 1])?;
        let t_emb = Variable::constant(sinusoidal_timestep_embedding(dev, &t_vals, 256)?);

        for _ in 0..2 {
            opt.zero_grad();
            let loss = flow_matching_loss(&x_clean, &noise, &t_b, |xt| dit.forward(xt, &t_emb))?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let steps = 10;
        let t0 = Instant::now();
        for _ in 0..steps {
            opt.zero_grad();
            let loss = flow_matching_loss(&x_clean, &noise, &t_b, |xt| dit.forward(xt, &t_emb))?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
        let img_s = (b as f64) / (mean_ms / 1000.0);
        println!("dit_flow_matching_4l: {mean_ms:.2} ms/step | {img_s:.1} images/s");
        entries.push(BenchEntry {
            id: "dit_flow_matching_4l".to_owned(),
            label: "2D DiT Flow Matching 4L (B=8, 3x32x32, D=256, AdamW)".to_owned(),
            device: device_tag.to_owned(),
            mean_ms,
            throughput: img_s,
            throughput_unit: "images/s".to_owned(),
        });
    }

    // 6. Audio CTC ASR (B=8, mel=80, T=128, D=256, vocab=64) + AdamW
    {
        let (b, mel_bins, t_len) = (8, 80, 128);
        let asr = CtcAsrModel::new(dev, mel_bins, 256, 4, 64)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(asr.parameters(), 1e-3, 0.0)]);
        let mel = Variable::constant(Tensor::randn(dev, [b, mel_bins, t_len])?);
        let tgt_vec: Vec<usize> = (1..=12).collect();
        let targets: Vec<&[usize]> = vec![tgt_vec.as_slice(); b];

        for _ in 0..2 {
            opt.zero_grad();
            let loss = asr.ctc_loss(&mel, &targets, 0)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let steps = 10;
        let t0 = Instant::now();
        for _ in 0..steps {
            opt.zero_grad();
            let loss = asr.ctc_loss(&mel, &targets, 0)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
        let frames_s = (b * t_len) as f64 / (mean_ms / 1000.0);
        println!("audio_ctc_asr: {mean_ms:.2} ms/step | {frames_s:.0} frames/s");
        entries.push(BenchEntry {
            id: "audio_ctc_asr".to_owned(),
            label: "Audio CTC ASR (B=8, mel=80, T=128, D=256, AdamW)".to_owned(),
            device: device_tag.to_owned(),
            mean_ms,
            throughput: frames_s,
            throughput_unit: "frames/s".to_owned(),
        });
    }

    // 7. 2nd-Order Helmholtz PINN (64 collocation pts, 1->32->32->1 tanh MLP, nested grad) + AdamW
    {
        let pinn = PinnMlp::new(dev, 1, 32)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(pinn.parameters(), 1e-2, 0.0)]);
        let xs: Vec<f32> = (1..=64).map(|i| i as f32 / 65.0).collect();
        let x_col = Tensor::from_slice_f32(dev, &xs, [64, 1])?;

        for _ in 0..3 {
            opt.zero_grad();
            let loss = pinn_helmholtz_1d_loss(&pinn, &x_col, 25.0)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let steps = 30;
        let t0 = Instant::now();
        for _ in 0..steps {
            opt.zero_grad();
            let loss = pinn_helmholtz_1d_loss(&pinn, &x_col, 25.0)?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
        let steps_s = 1000.0 / mean_ms;
        println!("pinn_2nd_order: {mean_ms:.3} ms/step | {steps_s:.1} steps/s");
        entries.push(BenchEntry {
            id: "pinn_2nd_order".to_owned(),
            label: "2nd-Order PDE PINN (N=64, 2x32 tanh MLP, AdamW)".to_owned(),
            device: device_tag.to_owned(),
            mean_ms,
            throughput: steps_s,
            throughput_unit: "steps/s".to_owned(),
        });
    }

    let stats = dev.allocator_stats();
    let total_allocs = stats.cache_hits + stats.cache_misses;
    let hit_rate = if total_allocs > 0 {
        100.0 * (stats.cache_hits as f64) / (total_allocs as f64)
    } else {
        0.0
    };
    let peak_mib = stats.peak_live_bytes as f64 / (1024.0 * 1024.0);
    println!(
        "CachingAllocator: hits={} misses={} ({hit_rate:.1}% reuse) | peak_live={peak_mib:.2} MiB",
        stats.cache_hits, stats.cache_misses
    );

    Ok(DeviceSummary {
        device: device_tag.to_owned(),
        allocator_hit_rate_pct: hit_rate,
        peak_live_mib: peak_mib,
        entries,
    })
}

fn run_profile<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    let (b, s, d, h, mlp) = (4, 256, 512, 8, 1536);
    let mut blocks = Vec::new();
    let mut params = Vec::new();
    for _ in 0..4 {
        let blk = TransformerBlock::new(dev, d, h, h, mlp, 1e-5)?;
        params.extend(blk.parameters());
        blocks.push(blk);
    }
    let mut opt = AdamW::new(vec![ParamGroup::new(params, 1e-3, 0.01)]);
    let x_in = Variable::constant(Tensor::randn(dev, [b, s, d])?);
    let target = Variable::constant(Tensor::randn(dev, [b, s, d])?);

    // Warmup
    for _ in 0..3 {
        opt.zero_grad();
        let mut h_var = x_in.clone();
        for blk in &blocks {
            h_var = blk.forward(&h_var, true)?;
        }
        let loss = h_var.mse_loss(&target)?;
        loss.backward()?;
        opt.step()?;
        dev.flush()?;
    }

    let s0 = dev.allocator_stats();
    let t0 = Instant::now();
    opt.zero_grad();
    let mut h_var = x_in.clone();
    for blk in &blocks {
        h_var = blk.forward(&h_var, true)?;
    }
    let loss = h_var.mse_loss(&target)?;
    dev.flush()?;
    let t_fwd = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    loss.backward()?;
    dev.flush()?;
    let t_bwd = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    opt.step()?;
    dev.flush()?;
    let t_opt = t2.elapsed().as_secs_f64() * 1000.0;
    let s1 = dev.allocator_stats();
    println!(
        "Total={:.2} ms (fwd={t_fwd:.2}, bwd={t_bwd:.2}, opt={t_opt:.2}) | step_hits={} \
         step_misses={} live={:.1} MiB cached={:.1} MiB",
        t_fwd + t_bwd + t_opt,
        s1.cache_hits - s0.cache_hits,
        s1.cache_misses - s0.cache_misses,
        s1.live_bytes as f64 / 1048576.0,
        s1.cached_bytes as f64 / 1048576.0,
    );

    // Per-op breakdown inside 1 TransformerBlock forward + backward
    let blk = &blocks[0];
    let x = Variable::param(Tensor::randn(dev, [b, s, d])?);
    let dy = Tensor::randn(dev, [b, s, d])?;

    let measure = |name: &str, f: &mut dyn FnMut() -> Result<()>| -> Result<()> {
        f()?;
        dev.flush()?;
        let t = Instant::now();
        for _ in 0..5 {
            f()?;
            dev.flush()?;
        }
        println!(
            "  {name:24}: {:.3} ms",
            t.elapsed().as_secs_f64() * 1000.0 / 5.0
        );
        Ok(())
    };

    measure("rms_norm_fwd", &mut || {
        let _ = blk.attn_norm.forward(&x)?;
        Ok(())
    })?;
    let xn = blk.attn_norm.forward(&x)?;
    measure("q_proj_fwd (1024x512x512)", &mut || {
        let _ = blk.attn.q_proj.forward(&xn)?;
        Ok(())
    })?;
    let q_lin = blk.attn.q_proj.forward(&xn)?;
    measure("reshape+transpose+contig", &mut || {
        let _ = q_lin
            .data()
            .reshape([b, s, h, d / h])?
            .transpose(1, 2)?
            .contiguous()?;
        Ok(())
    })?;
    let q4 = q_lin
        .data()
        .reshape([b, s, h, d / h])?
        .transpose(1, 2)?
        .contiguous()?;
    let k4 = q4.clone();
    let v4 = q4.clone();
    measure("sdpa_fwd (causal S=256)", &mut || {
        let _ = Tensor::sdpa_fwd(&q4, &k4, &v4, true, 1.0 / ((d / h) as f32).sqrt())?;
        Ok(())
    })?;
    let (o4, lse) = Tensor::sdpa_fwd(&q4, &k4, &v4, true, 1.0 / ((d / h) as f32).sqrt())?;
    measure("sdpa_bwd (causal S=256)", &mut || {
        let _ = Tensor::sdpa_bwd(
            &q4,
            &k4,
            &v4,
            &o4,
            &q4,
            &lse,
            true,
            1.0 / ((d / h) as f32).sqrt(),
        )?;
        Ok(())
    })?;
    measure("gate_proj_fwd (1024x512x1536)", &mut || {
        let _ = blk.gate_proj.forward(&xn)?;
        Ok(())
    })?;
    let g = blk.gate_proj.forward(&xn)?;
    let u = blk.up_proj.forward(&xn)?;
    measure("swiglu_fwd", &mut || {
        let _ = tensa_autograd::swiglu(&g, &u)?;
        Ok(())
    })?;
    measure("1_block_fwd_bwd", &mut || {
        let y = blk.forward(&x, true)?;
        y.backward_with_grad(dy.clone())?;
        Ok(())
    })?;

    // DiT 4L breakdown
    {
        let b = 8;
        let dit = DiTModel::new(
            dev,
            DiTConfig {
                in_channels: 3,
                image_size: 32,
                patch_size: 4,
                hidden_size: 256,
                depth: 4,
                num_heads: 4,
                mlp_dim: 512,
            },
        )?;
        let mut opt = AdamW::new(vec![ParamGroup::new(dit.parameters(), 1e-3, 0.01)]);
        let x_clean = Tensor::randn(dev, [b, 3, 32, 32])?;
        let noise = Tensor::randn(dev, [b, 3, 32, 32])?;
        let t_vals: Vec<f32> = (0..b).map(|i| (i as f32 + 0.5) / b as f32).collect();
        let t_b = Tensor::from_slice_f32(dev, &t_vals, [b, 1, 1, 1])?;
        let t_emb = Variable::constant(sinusoidal_timestep_embedding(dev, &t_vals, 256)?);
        for _ in 0..2 {
            opt.zero_grad();
            let loss = flow_matching_loss(&x_clean, &noise, &t_b, |xt| dit.forward(xt, &t_emb))?;
            loss.backward()?;
            opt.step()?;
            dev.flush()?;
        }
        let t0 = Instant::now();
        opt.zero_grad();
        let loss = flow_matching_loss(&x_clean, &noise, &t_b, |xt| dit.forward(xt, &t_emb))?;
        dev.flush()?;
        let tf = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        loss.backward()?;
        dev.flush()?;
        let tb = t1.elapsed().as_secs_f64() * 1000.0;
        let t2 = Instant::now();
        opt.step()?;
        dev.flush()?;
        let to = t2.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  DiT 4L total={:.2} ms (fwd={tf:.2}, bwd={tb:.2}, opt={to:.2})",
            tf + tb + to
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let gpu_only = args.iter().any(|a| a == "--gpu-only");
    if args.iter().any(|a| a == "--cold-start-probe") {
        // Measure process startup -> first gradient step completion on CUDA / Metal / CPU
        let t0 = Instant::now();
        #[cfg(feature = "cuda")]
        let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
        #[cfg(all(not(feature = "cuda"), target_os = "macos"))]
        let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        #[cfg(all(not(feature = "cuda"), not(target_os = "macos")))]
        let dev = Device::new(Arc::new(tensa_cpu::CpuContext::new()))?;
        let x = Variable::param(Tensor::randn(&dev, [32, 64])?);
        let w = Variable::param(Tensor::randn(&dev, [64, 64])?);
        let loss = x.matmul(&w)?.square()?.mean_all()?;
        loss.backward()?;
        dev.flush()?;
        println!("{:.3}", t0.elapsed().as_secs_f64() * 1000.0);
        return Ok(());
    }

    if args.iter().any(|a| a == "--profile") {
        let profile_dev = |tag: &str| -> Result<()> {
            println!("\n=== PROFILE ({tag}) ===");
            #[cfg(feature = "cuda")]
            if tag == "cuda" {
                let dev = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
                return run_profile(&dev);
            }
            #[cfg(target_os = "macos")]
            if tag == "metal" {
                let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
                return run_profile(&dev);
            }
            let dev = Device::new(Arc::new(tensa_cpu::CpuContext::new()))?;
            run_profile(&dev)
        };
        if !gpu_only {
            profile_dev("cpu")?;
        }
        #[cfg(feature = "cuda")]
        profile_dev("cuda")?;
        #[cfg(target_os = "macos")]
        profile_dev("metal")?;
        return Ok(());
    }

    let json_out = args
        .windows(2)
        .find(|w| w[0] == "--json-out")
        .map(|w| PathBuf::from(&w[1]));

    let t_start = Instant::now();
    let cpu = Device::new(Arc::new(tensa_cpu::CpuContext::new()))?;
    let cold_init_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    let mut devices = Vec::new();
    if !gpu_only {
        devices.push(bench_device("cpu", &cpu)?);
    }

    #[cfg(feature = "cuda")]
    {
        let cuda = Device::new(Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?))?;
        devices.push(bench_device("cuda", &cuda)?);
    }

    #[cfg(target_os = "macos")]
    {
        let metal = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        devices.push(bench_device("metal", &metal)?);
    }

    let suite = TensaBenchSuite {
        framework: "tensa".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        cold_start_ms: cold_init_ms,
        devices,
    };

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_path, serde_json::to_string_pretty(&suite)?)?;
        println!("\nSaved Tensa benchmark JSON -> {}", out_path.display());
    }
    Ok(())
}
