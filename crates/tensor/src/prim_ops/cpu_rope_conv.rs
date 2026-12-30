//! Zero-`unsafe` CPU reference implementations for fused Interleaved RoPE (`[B, S, H, D]`) and
//! channel-last Grouped 1D Convolution (`[B, T, D]` with optional fused Mish).
#![forbid(unsafe_code)]

use rayon::prelude::*;
use tensa_cpu::{CpuDispatchArgs, CpuLibraryBuilder, par_install};

use super::fused::{GroupedConv1dParams, RopeBshdParams};

pub(crate) fn register_cpu_rope_conv_kernels(b: &mut CpuLibraryBuilder) {
    b.register(
        "prim_rope_interleaved_bshd_f32",
        cpu_rope_interleaved_bshd_f32,
    )
    .register(
        "prim_rope_half_split_bshd_f32",
        cpu_rope_half_split_bshd_f32,
    )
    .register("prim_grouped_conv1d_f32", cpu_grouped_conv1d_f32);
}

const CPU_PAR_ELEMS: usize = 65_536;

pub(crate) fn cpu_rope_interleaved_bshd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: RopeBshdParams = args.bytes_as(4)?;
    let (b, s, h, half) = (
        p.batch as usize,
        p.seq as usize,
        p.heads as usize,
        p.half_dim as usize,
    );
    let d = half * 2;
    let total = b * s * h * d;
    let x = args.buffer_slice::<f32>(0, total)?;
    let cos = args.buffer_slice::<f32>(1, s * half)?;
    let sin = args.buffer_slice::<f32>(2, s * half)?;
    let y = args.buffer_mut_slice::<f32>(3, total)?;
    let sign = p.sin_sign;
    let row_stride = h * d;
    let run = |(bs, y_row): (usize, &mut [f32])| {
        let seq_idx = bs % s;
        let x_row = &x[bs * row_stride..(bs + 1) * row_stride];
        let c_row = &cos[seq_idx * half..(seq_idx + 1) * half];
        let s_row = &sin[seq_idx * half..(seq_idx + 1) * half];
        for hi in 0..h {
            let xr = &x_row[hi * d..(hi + 1) * d];
            let yr = &mut y_row[hi * d..(hi + 1) * d];
            for k in 0..half {
                let x0 = xr[2 * k];
                let x1 = xr[2 * k + 1];
                let cv = c_row[k];
                let sv = s_row[k] * sign;
                yr[2 * k] = (-x1).mul_add(sv, x0 * cv);
                yr[2 * k + 1] = x0.mul_add(sv, x1 * cv);
            }
        }
    };
    if total < CPU_PAR_ELEMS {
        y.chunks_mut(row_stride).enumerate().for_each(run);
    } else {
        par_install(|| y.par_chunks_mut(row_stride).enumerate().for_each(run));
    }
    Ok(())
}

pub(crate) fn cpu_rope_half_split_bshd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: RopeBshdParams = args.bytes_as(4)?;
    let (b, s, h, half) = (
        p.batch as usize,
        p.seq as usize,
        p.heads as usize,
        p.half_dim as usize,
    );
    let d = half * 2;
    let total = b * s * h * d;
    let x = args.buffer_slice::<f32>(0, total)?;
    let cos = args.buffer_slice::<f32>(1, s * half)?;
    let sin = args.buffer_slice::<f32>(2, s * half)?;
    let y = args.buffer_mut_slice::<f32>(3, total)?;
    let sign = p.sin_sign;
    let row_stride = h * d;
    let run = |(bs, y_row): (usize, &mut [f32])| {
        let seq_idx = bs % s;
        let x_row = &x[bs * row_stride..(bs + 1) * row_stride];
        let c_row = &cos[seq_idx * half..(seq_idx + 1) * half];
        let s_row = &sin[seq_idx * half..(seq_idx + 1) * half];
        for hi in 0..h {
            let xr = &x_row[hi * d..(hi + 1) * d];
            let yr = &mut y_row[hi * d..(hi + 1) * d];
            for k in 0..half {
                let x0 = xr[k];
                let x1 = xr[k + half];
                let cv = c_row[k];
                let sv = s_row[k] * sign;
                yr[k] = (-x1).mul_add(sv, x0 * cv);
                yr[k + half] = x0.mul_add(sv, x1 * cv);
            }
        }
    };
    if total < CPU_PAR_ELEMS {
        y.chunks_mut(row_stride).enumerate().for_each(run);
    } else {
        par_install(|| y.par_chunks_mut(row_stride).enumerate().for_each(run));
    }
    Ok(())
}

pub(crate) fn cpu_grouped_conv1d_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: GroupedConv1dParams = args.bytes_as(4)?;
    let (b, s, d, gd, ks, pad) = (
        p.batch as usize,
        p.seq as usize,
        p.dim as usize,
        p.g_dim as usize,
        p.kernel_size as usize,
        p.pad as usize,
    );
    let total = b * s * d;
    let x = args.buffer_slice::<f32>(0, total)?;
    let w = args.buffer_slice::<f32>(1, d * ks * gd)?;
    let bias = args.buffer_slice::<f32>(2, d)?;
    let y = args.buffer_mut_slice::<f32>(3, total)?;
    let act_mish = p.act_mish != 0;
    let run = |(bt, y_row): (usize, &mut [f32])| {
        let bi = bt / s;
        let t = bt % s;
        let x_b = &x[bi * s * d..(bi + 1) * s * d];
        for (out_c, dst) in y_row.iter_mut().enumerate() {
            let grp = out_c / gd;
            let c_base = grp * gd;
            let w_out = &w[out_c * ks * gd..(out_c + 1) * ks * gd];
            let mut acc = bias[out_c];
            for k in 0..ks {
                let tin = t as isize + k as isize - pad as isize;
                if tin < 0 || (tin as usize) >= s {
                    continue;
                }
                let xk = &x_b[(tin as usize) * d + c_base..(tin as usize) * d + c_base + gd];
                let wk = &w_out[k * gd..(k + 1) * gd];
                for (&xv, &wv) in xk.iter().zip(wk) {
                    acc = xv.mul_add(wv, acc);
                }
            }
            if act_mish {
                let sp = (acc.max(0.0) + (-acc.abs()).exp().ln_1p()).min(20.0);
                acc *= sp.tanh();
            }
            *dst = acc;
        }
    };
    if total < CPU_PAR_ELEMS {
        y.chunks_mut(d).enumerate().for_each(run);
    } else {
        par_install(|| y.par_chunks_mut(d).enumerate().for_each(run));
    }
    Ok(())
}
