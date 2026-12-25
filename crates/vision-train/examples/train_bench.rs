//! Single-Device Hardware-Limit Training Throughput & Memory Allocator Benchmark (`clade:DES-497`).
//!
//! Run with:
//! `cargo run --release -p tensa-vision-train --example train_bench`
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout)]

use std::{sync::Arc, time::Instant};

use tensa_autograd::Variable;
use tensa_nn::{Module, TransformerBlock};
use tensa_optim::{AdamW, Optimizer, ParamGroup};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tensa_vision_train::{
    CtcAsrModel, DiTConfig, DiTModel, flow_matching_loss, sinusoidal_timestep_embedding,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn bench_device<B: PrimBackend>(label: &str, dev: &Device<B>) -> Result<()> {
    dev.manual_seed(42);
    println!("\n==================== {label} ====================");

    // 1. Causal Transformer Block (4 layers, B=4, S=128, D=256, H=8 -> 512 tokens/step)
    {
        let (b, s, d, h) = (4, 128, 256, 8);
        let mut blocks = Vec::new();
        let mut params = Vec::new();
        for _ in 0..4 {
            let blk = TransformerBlock::new(dev, d, h, h, d * 4, 1e-5)?;
            params.extend(blk.parameters());
            blocks.push(blk);
        }
        let mut opt = AdamW::new(vec![ParamGroup::new(params, 1e-3, 0.01)]);
        let x_in = Variable::constant(Tensor::randn(dev, [b, s, d])?);
        let target = Variable::constant(Tensor::randn(dev, [b, s, d])?);

        // Warmup
        for _ in 0..2 {
            opt.zero_grad();
            let mut h_var = x_in.clone();
            for blk in &blocks {
                h_var = blk.forward(&h_var, true)?;
            }
            let loss = h_var.mse_loss(&target)?;
            loss.backward()?;
            opt.step()?;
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
            let _ = loss.data().item_f32()?;
            loss.backward()?;
            opt.step()?;
        }
        let dt = t0.elapsed().as_secs_f64();
        let tok_s = (steps * b * s) as f64 / dt;
        println!(
            "Transformer 4L (B={b}, S={s}, D={d}): {:.2} ms/step | {:.0} tokens/s",
            dt * 1000.0 / f64::from(steps as u32),
            tok_s
        );
    }

    // 2. 2D DiT Rectified Flow Matching (B=8, 3x32x32, patch=4, D=256, depth=4)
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
        }
        let steps = 10;
        let t0 = Instant::now();
        for _ in 0..steps {
            opt.zero_grad();
            let loss = flow_matching_loss(&x_clean, &noise, &t_b, |xt| dit.forward(xt, &t_emb))?;
            let _ = loss.data().item_f32()?;
            loss.backward()?;
            opt.step()?;
        }
        let dt = t0.elapsed().as_secs_f64();
        let img_s = (steps * b) as f64 / dt;
        println!(
            "2D DiT Flow Matching 4L (B={b}, 3x32x32, D=256): {:.2} ms/step | {:.1} images/s",
            dt * 1000.0 / f64::from(steps as u32),
            img_s
        );
    }

    // 3. Audio CTC ASR (B=8, mel=80, T=128, D=256, vocab=64)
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
        }
        let steps = 10;
        let t0 = Instant::now();
        for _ in 0..steps {
            opt.zero_grad();
            let loss = asr.ctc_loss(&mel, &targets, 0)?;
            let _ = loss.data().item_f32()?;
            loss.backward()?;
            opt.step()?;
        }
        let dt = t0.elapsed().as_secs_f64();
        let frames_s = (steps * b * t_len) as f64 / dt;
        println!(
            "Audio CTC ASR (B={b}, mel={mel_bins}, T={t_len}, D=256): {:.2} ms/step | {:.0} \
             frames/s",
            dt * 1000.0 / f64::from(steps as u32),
            frames_s
        );
    }

    let stats = dev.allocator_stats();
    let hit_rate = if stats.cache_hits + stats.cache_misses > 0 {
        100.0 * (stats.cache_hits as f64) / ((stats.cache_hits + stats.cache_misses) as f64)
    } else {
        0.0
    };
    println!(
        "CachingAllocator: hits={} misses={} ({:.1}% pool reuse) | peak_live={:.2} MiB",
        stats.cache_hits,
        stats.cache_misses,
        hit_rate,
        stats.peak_live_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn main() -> Result<()> {
    let cpu = Device::new(Arc::new(tensa_cpu::CpuContext::new()))?;
    bench_device("Apple M5 Pro CPU (faer + Accelerate AMX + rayon)", &cpu)?;

    #[cfg(target_os = "macos")]
    {
        let metal = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        bench_device("Apple M5 Pro Metal GPU", &metal)?;
    }

    Ok(())
}
