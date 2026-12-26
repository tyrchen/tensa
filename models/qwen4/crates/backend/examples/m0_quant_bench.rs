//! Phase M0 (`clade:DES-398`) bandwidth & latency profile of the native Metal 4 AOT affine
//! quantized kernels (`qmv_affine`, `qmm_small_m`, `qmm_nax`) on exact Qwen4-35B-A3B projection
//! geometries.
//!
//! Weights are random valid MLX-packed tensors ([`AffineQuant::random`]). Each row also reports
//! the max abs diff against the `qwen4-rs-reference` CPU oracle over the first
//! [`PARITY_ROWS`] output features as a sanity check.

use std::time::Instant;

use anyhow::Result;
use qwen4_rs_reference::{AffineQuant, Rng, bf16, ops};
use tensa_metal::MetalContext;
use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement, QuantView, Qwen4Kernels};

/// Output features checked against the CPU reference per geometry.
const PARITY_ROWS: usize = 64;
const BATCH: usize = 16;
const ITERS: usize = 8;

#[allow(clippy::print_stdout, clippy::cast_precision_loss)]
fn main() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x4d30_5142);
    println!(
        "Native Metal 4 AOT Runtime: device={} metallib={} KB\n",
        ctx.device_name(),
        pipes.library_bytes() / 1024
    );

    println!(
        "{:<34} | {:>9} | {:>9} | {:>8}",
        "Qwen4 Projection (M x N x K)", "M4 (us)", "M4 GB/s", "MaxDiff"
    );
    println!("{}", "-".repeat(70));

    let benches: &[(&str, u32, u32, u32, u32, u32)] = &[
        ("GDN in_proj S=1 8b g64", 8, 64, 1, 12352, 2048),
        ("GDN in_proj S=1 4b g64", 4, 64, 1, 12352, 2048),
        ("GDN in_proj S=3 8b g64", 8, 64, 3, 12352, 2048),
        ("GDN in_proj S=3 4b g64", 4, 64, 3, 12352, 2048),
        ("GDN in_proj S=512 8b g64 (NAX)", 8, 64, 512, 12352, 2048),
        ("GDN in_proj S=512 4b g64 (NAX)", 4, 64, 512, 12352, 2048),
        ("HC down S=1 8b g64", 8, 64, 1, 260, 8192),
        ("HC up S=1 8b g64", 8, 64, 1, 8192, 256),
        ("lm_head 248K S=1 6b g64", 6, 64, 1, 248320, 2048),
        ("lm_head 248K S=3 6b g64", 6, 64, 3, 248320, 2048),
        ("draft_head 151K S=1 3b g64", 3, 64, 1, 151680, 2048),
    ];

    for &(label, bits, g, m, n, k) in benches {
        let (mu, nu, ku) = (m as usize, n as usize, k as usize);
        let x = rng.normal(mu * ku, 0.25);
        let q = AffineQuant::random(&mut rng, nu, ku, bits, g, 0.3)?;

        let x_buf = ctx.buffer_from_slice(&bf16::to_bits(&x))?;
        let wq_buf = ctx.buffer_from_slice(q.packed())?;
        let sc_buf = ctx.buffer_from_slice(q.scales_bits())?;
        let bi_buf = ctx.buffer_from_slice(q.biases_bits())?;
        let y_buf = ctx.alloc_buffer(mu * nu * 2, Placement::Host)?;
        let w_view = QuantView {
            w_q: wq_buf.view(),
            scales: sc_buf.view(),
            biases: bi_buf.view(),
            out_dim: n,
            in_dim: k,
            bits,
            group_size: g,
        };

        // Warmup + parity sanity check on the first PARITY_ROWS output features.
        let mut b0 = ctx.begin_batch()?;
        pipes.qmv_or_qmm(&mut b0, x_buf.view(), w_view, y_buf.view(), m)?;
        b0.commit_and_wait()?;
        let rows = PARITY_ROWS.min(nu);
        let y_ref = ops::matmul_nt(&x, mu, ku, &q.dequantize_rows(0, rows)?, rows)?;
        let got = bf16::from_bits(&y_buf.to_vec::<u16>()?);
        let max_diff = (0..mu)
            .flat_map(|t| (0..rows).map(move |r| (t, r)))
            .map(|(t, r)| (got[t * nu + r] - y_ref[t * rows + r]).abs())
            .fold(0.0_f32, f32::max);

        let batch_n = if m >= 512 || n >= 150_000 { 4 } else { BATCH };
        for _ in 0..2 {
            let mut b = ctx.begin_batch()?;
            for _ in 0..batch_n {
                pipes.qmv_or_qmm(&mut b, x_buf.view(), w_view, y_buf.view(), m)?;
            }
            b.commit_and_wait()?;
        }
        let t1 = Instant::now();
        for _ in 0..ITERS {
            let mut b = ctx.begin_batch()?;
            for _ in 0..batch_n {
                pipes.qmv_or_qmm(&mut b, x_buf.view(), w_view, y_buf.view(), m)?;
            }
            b.commit_and_wait()?;
        }
        let m4_us = t1.elapsed().as_secs_f64() * 1e6 / (ITERS * batch_n) as f64;

        let weight_bytes = (q.packed().len() + 2 * q.scales_bits().len() * 2) as f64;
        let gb_s = (weight_bytes / 1e9) / (m4_us / 1e6);

        println!("{label:<34} | {m4_us:>9.1} | {gb_s:>9.1} | {max_diff:>8.4}");
    }
    Ok(())
}
