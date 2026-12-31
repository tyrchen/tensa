//! Zero-`unsafe` CPU matrix multiplication (`sgemm` / `sgemm_strided` / fused bias) and 2D
//! convolution `im2col`/`col2im` primitive kernels (`clade:DES-504`).
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_core::PodElement;
use tensa_cpu::{
    CpuDispatchArgs, CpuLibraryBuilder, par_install, sgemm_f32, sgemm_strided_f32,
    simd::{bf16_to_f32_slice, f32_to_bf16_slice},
};

use super::{
    cpu_kernels::fast_tanh_f32,
    params::{BmmParams, Im2Col2dParams, StridedBmmParams},
};

const CPU_PAR_THRESHOLD: usize = 32_768;

fn full_slice<'a, T: PodElement>(
    args: &'a CpuDispatchArgs<'_>,
    idx: usize,
) -> tensa_core::Result<&'a [T]> {
    let n = args.buffer_bytes(idx)?.len() / std::mem::size_of::<T>();
    args.buffer_slice::<T>(idx, n)
}

fn cpu_bmm_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: BmmParams = args.bytes_as(3)?;
    let batch = p.batch as usize;
    let m = p.m as usize;
    let n = p.n as usize;
    let k = p.k as usize;
    let trans_a = p.trans_a != 0;
    let trans_b = p.trans_b != 0;
    let a_stride = m * k;
    let b_stride = k * n;
    let c_stride = m * n;
    let a = args.buffer_slice::<f32>(0, batch * a_stride)?;
    let b = args.buffer_slice::<f32>(1, batch * b_stride)?;
    let c = args.buffer_mut_slice::<f32>(2, batch * c_stride)?;

    let run_one = |bi: usize, c_slice: &mut [f32]| {
        let a_mat = &a[bi * a_stride..(bi + 1) * a_stride];
        let b_mat = &b[bi * b_stride..(bi + 1) * b_stride];
        sgemm_f32(
            trans_a, trans_b, m, n, k, p.alpha, a_mat, b_mat, p.beta, c_slice,
        );
    };

    // On macOS Apple Accelerate, `cblas_sgemm` drives the shared AMX matrix coprocessor and
    // GCD threadpool internally; nesting it inside `rayon::par_chunks_mut` causes severe AMX
    // contention. Only fan out across Rayon when using pure-Rust `faer` or tiny sub-AMX shapes.
    let single_macs = m.saturating_mul(n).saturating_mul(k);
    let serial_blas = cfg!(target_os = "macos") && single_macs >= 2_048;
    if batch == 1 || serial_blas || single_macs >= 262_144 {
        for (bi, c_slice) in c.chunks_mut(c_stride).enumerate() {
            run_one(bi, c_slice);
        }
    } else {
        par_install(|| {
            c.par_chunks_mut(c_stride)
                .enumerate()
                .for_each(|(bi, c_slice)| run_one(bi, c_slice));
        });
    }
    Ok(())
}

fn cpu_bmm_nt_bias_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: BmmParams = args.bytes_as(4)?;
    let (m, n, k) = (p.m as usize, p.n as usize, p.k as usize);
    let a = args.buffer_slice::<f32>(0, m * k)?;
    let b = args.buffer_slice::<f32>(1, n * k)?;
    let bias = args.buffer_slice::<f32>(2, n)?;
    let c = args.buffer_mut_slice::<f32>(3, m * n)?;
    sgemm_f32(false, true, m, n, k, p.alpha, a, b, 0.0, c);
    if m * n < 131_072 {
        for row in c.chunks_mut(n) {
            for (o, &bv) in row.iter_mut().zip(bias) {
                *o += bv;
            }
        }
    } else {
        par_install(|| {
            c.par_chunks_mut(n)
                .with_min_len((16_384 / n.max(1)).max(16))
                .for_each(|row| {
                    for (o, &bv) in row.iter_mut().zip(bias) {
                        *o += bv;
                    }
                });
        });
    }
    Ok(())
}

fn cpu_bmm_nt_bias_gelu_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: BmmParams = args.bytes_as(5)?;
    let (m, n, k) = (p.m as usize, p.n as usize, p.k as usize);
    let a = args.buffer_slice::<f32>(0, m * k)?;
    let b = args.buffer_slice::<f32>(1, n * k)?;
    let bias = args.buffer_slice::<f32>(2, n)?;
    let pre = args.buffer_mut_slice::<f32>(3, m * n)?;
    let act = args.buffer_mut_slice::<f32>(4, m * n)?;
    sgemm_f32(false, true, m, n, k, p.alpha, a, b, 0.0, pre);
    let run_row = |(pre_row, act_row): (&mut [f32], &mut [f32])| {
        const C: f32 = 0.797_884_6;
        for ((pv, av), &bv) in pre_row.iter_mut().zip(act_row.iter_mut()).zip(bias) {
            let v = *pv + bv;
            *pv = v;
            let inner = (C * 0.044_715_f32.mul_add(v * v * v, v)).clamp(-15.0, 15.0);
            *av = 0.5 * v * (1.0 + fast_tanh_f32(inner));
        }
    };
    if m * n < 65_536 {
        pre.chunks_mut(n).zip(act.chunks_mut(n)).for_each(run_row);
    } else {
        par_install(|| {
            pre.par_chunks_mut(n)
                .with_min_len((16_384 / n.max(1)).max(8))
                .zip(act.par_chunks_mut(n))
                .for_each(run_row);
        });
    }
    Ok(())
}

fn cpu_bmm_strided_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: StridedBmmParams = args.bytes_as(3)?;
    let (batch, heads, m, n, k) = (
        p.batch as usize,
        p.heads as usize,
        p.m as usize,
        p.n as usize,
        p.k as usize,
    );
    let trans_a = p.trans_a != 0;
    let trans_b = p.trans_b != 0;
    let (a_bs, a_hs, a_rs) = (
        p.a_batch_stride as usize,
        p.a_head_stride as usize,
        p.a_row_stride as usize,
    );
    let (b_bs, b_hs, b_rs) = (
        p.b_batch_stride as usize,
        p.b_head_stride as usize,
        p.b_row_stride as usize,
    );
    let (c_bs, c_hs, c_rs) = (
        p.c_batch_stride as usize,
        p.c_head_stride as usize,
        p.c_row_stride as usize,
    );
    let a = full_slice::<f32>(args, 0)?;
    let b = full_slice::<f32>(args, 1)?;
    let c_len = args.buffer_bytes(2)?.len() / std::mem::size_of::<f32>();
    let c = args.buffer_mut_slice::<f32>(2, c_len)?;

    let per_head_macs = m.saturating_mul(n).saturating_mul(k);
    let serial_blas = cfg!(target_os = "macos") && per_head_macs >= 524_288;
    if c_hs == m * n && c_rs == n && c_bs == heads * c_hs {
        // Output is `[B, H, M, N]` — every `(b, h)` slice is disjoint!
        let run_bh = |(bh, c_slice): (usize, &mut [f32])| {
            let bi = bh / heads;
            let hi = bh % heads;
            let a_off = bi * a_bs + hi * a_hs;
            let b_off = bi * b_bs + hi * b_hs;
            sgemm_strided_f32(
                trans_a,
                trans_b,
                m,
                n,
                k,
                p.alpha,
                &a[a_off..],
                a_rs,
                &b[b_off..],
                b_rs,
                p.beta,
                c_slice,
                c_rs,
            );
        };
        if serial_blas || per_head_macs >= 262_144 {
            c[..batch * heads * c_hs]
                .chunks_mut(c_hs)
                .enumerate()
                .for_each(run_bh);
        } else {
            par_install(|| {
                c[..batch * heads * c_hs]
                    .par_chunks_mut(c_hs)
                    .enumerate()
                    .for_each(run_bh);
            });
        }
    } else {
        // Output is interleaved across heads (e.g. `[B, S, H, D]`) — batches are disjoint!
        let run_b = |(bi, c_b): (usize, &mut [f32])| {
            for hi in 0..heads {
                let a_off = bi * a_bs + hi * a_hs;
                let b_off = bi * b_bs + hi * b_hs;
                let c_off = hi * c_hs;
                sgemm_strided_f32(
                    trans_a,
                    trans_b,
                    m,
                    n,
                    k,
                    p.alpha,
                    &a[a_off..],
                    a_rs,
                    &b[b_off..],
                    b_rs,
                    p.beta,
                    &mut c_b[c_off..],
                    c_rs,
                );
            }
        };
        if batch == 1 || serial_blas || per_head_macs >= 262_144 {
            c[..batch * c_bs]
                .chunks_mut(c_bs)
                .enumerate()
                .for_each(run_b);
        } else {
            par_install(|| {
                c[..batch * c_bs]
                    .par_chunks_mut(c_bs)
                    .enumerate()
                    .for_each(run_b);
            });
        }
    }
    Ok(())
}

fn cpu_im2col_2d_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: Im2Col2dParams = args.bytes_as(2)?;
    let (batch, c_in, h_in, w_in) = (
        p.batch as usize,
        p.c_in as usize,
        p.h_in as usize,
        p.w_in as usize,
    );
    let (kh, kw, h_out, w_out) = (
        p.kh as usize,
        p.kw as usize,
        p.h_out as usize,
        p.w_out as usize,
    );
    let (sh, sw, ph, pw, dh, dw) = (
        p.sh as usize,
        p.sw as usize,
        p.ph as usize,
        p.pw as usize,
        p.dh as usize,
        p.dw as usize,
    );
    let col_rows = c_in * kh * kw;
    let out_hw = h_out * w_out;
    let col_cols = batch * out_hw;
    let x = args.buffer_slice::<f32>(0, batch * c_in * h_in * w_in)?;
    let col = args.buffer_mut_slice::<f32>(1, col_rows * col_cols)?;

    let fill_row = |(col_r, dst_row): (usize, &mut [f32])| {
        let kw_i = col_r % kw;
        let rem = col_r / kw;
        let kh_i = rem % kh;
        let c = rem / kh;
        for n in 0..batch {
            let x_nc = (n * c_in + c) * h_in * w_in;
            let dst_n = &mut dst_row[n * out_hw..(n + 1) * out_hw];
            for oh in 0..h_out {
                let ih = (oh * sh + kh_i * dh) as isize - (ph as isize);
                let dst_h = &mut dst_n[oh * w_out..(oh + 1) * w_out];
                if ih < 0 || (ih as usize) >= h_in {
                    dst_h.fill(0.0);
                    continue;
                }
                let x_row = &x[x_nc + (ih as usize) * w_in..x_nc + ((ih as usize) + 1) * w_in];
                for (ow, out_cell) in dst_h.iter_mut().enumerate() {
                    let iw = (ow * sw + kw_i * dw) as isize - (pw as isize);
                    *out_cell = if iw >= 0 && (iw as usize) < w_in {
                        x_row[iw as usize]
                    } else {
                        0.0
                    };
                }
            }
        }
    };
    if col_rows * col_cols < CPU_PAR_THRESHOLD {
        col.chunks_mut(col_cols).enumerate().for_each(fill_row);
    } else {
        par_install(|| col.par_chunks_mut(col_cols).enumerate().for_each(fill_row));
    }
    Ok(())
}

fn cpu_col2im_2d_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: Im2Col2dParams = args.bytes_as(2)?;
    let (batch, c_in, h_in, w_in) = (
        p.batch as usize,
        p.c_in as usize,
        p.h_in as usize,
        p.w_in as usize,
    );
    let (kh, kw, h_out, w_out) = (
        p.kh as usize,
        p.kw as usize,
        p.h_out as usize,
        p.w_out as usize,
    );
    let (sh, sw, ph, pw, dh, dw) = (
        p.sh as usize,
        p.sw as usize,
        p.ph as usize,
        p.pw as usize,
        p.dh as usize,
        p.dw as usize,
    );
    let col_rows = c_in * kh * kw;
    let out_hw = h_out * w_out;
    let col_cols = batch * out_hw;
    let col = args.buffer_slice::<f32>(0, col_rows * col_cols)?;
    let dx = args.buffer_mut_slice::<f32>(1, batch * c_in * h_in * w_in)?;

    let plane = h_in * w_in;
    let run_nc = |(nc, dst_plane): (usize, &mut [f32])| {
        let n = nc / c_in;
        let c = nc % c_in;
        dst_plane.fill(0.0);
        let n_base = n * out_hw;
        let c_k_base = c * kh * kw;
        for kh_i in 0..kh {
            for kw_i in 0..kw {
                let col_r = c_k_base + kh_i * kw + kw_i;
                let col_slice = &col[col_r * col_cols + n_base..col_r * col_cols + n_base + out_hw];
                for oh in 0..h_out {
                    let ih = (oh * sh + kh_i * dh) as isize - (ph as isize);
                    if ih < 0 || (ih as usize) >= h_in {
                        continue;
                    }
                    let dst_row = &mut dst_plane[(ih as usize) * w_in..((ih as usize) + 1) * w_in];
                    let col_h = &col_slice[oh * w_out..(oh + 1) * w_out];
                    for (ow, &v) in col_h.iter().enumerate() {
                        let iw = (ow * sw + kw_i * dw) as isize - (pw as isize);
                        if iw >= 0 && (iw as usize) < w_in {
                            dst_row[iw as usize] += v;
                        }
                    }
                }
            }
        }
    };
    if batch * c_in * plane < CPU_PAR_THRESHOLD {
        dx.chunks_mut(plane).enumerate().for_each(run_nc);
    } else {
        par_install(|| dx.par_chunks_mut(plane).enumerate().for_each(run_nc));
    }
    Ok(())
}

fn cpu_bmm_bf16_impl(args: &CpuDispatchArgs<'_>, out_bf16: bool) -> tensa_core::Result<()> {
    let p: BmmParams = args.bytes_as(3)?;
    let batch = p.batch as usize;
    let m = p.m as usize;
    let n = p.n as usize;
    let k = p.k as usize;
    let trans_a = p.trans_a != 0;
    let trans_b = p.trans_b != 0;
    let a_stride = m * k;
    let b_stride = k * n;
    let c_stride = m * n;
    let a_bf16 = args.buffer_slice::<bf16>(0, batch * a_stride)?;
    let b_bf16 = args.buffer_slice::<bf16>(1, batch * b_stride)?;
    let mut a = vec![0.0_f32; batch * a_stride];
    let mut b = vec![0.0_f32; batch * b_stride];
    bf16_to_f32_slice(a_bf16, &mut a);
    bf16_to_f32_slice(b_bf16, &mut b);

    if out_bf16 {
        let c_bf16 = args.buffer_mut_slice::<bf16>(2, batch * c_stride)?;
        let mut c = vec![0.0_f32; batch * c_stride];
        if p.beta != 0.0 {
            bf16_to_f32_slice(c_bf16, &mut c);
        }
        for bi in 0..batch {
            sgemm_f32(
                trans_a,
                trans_b,
                m,
                n,
                k,
                p.alpha,
                &a[bi * a_stride..(bi + 1) * a_stride],
                &b[bi * b_stride..(bi + 1) * b_stride],
                p.beta,
                &mut c[bi * c_stride..(bi + 1) * c_stride],
            );
        }
        f32_to_bf16_slice(&c, c_bf16);
    } else {
        let c = args.buffer_mut_slice::<f32>(2, batch * c_stride)?;
        for bi in 0..batch {
            sgemm_f32(
                trans_a,
                trans_b,
                m,
                n,
                k,
                p.alpha,
                &a[bi * a_stride..(bi + 1) * a_stride],
                &b[bi * b_stride..(bi + 1) * b_stride],
                p.beta,
                &mut c[bi * c_stride..(bi + 1) * c_stride],
            );
        }
    }
    Ok(())
}

fn cpu_bmm_bf16(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    cpu_bmm_bf16_impl(args, true)
}

fn cpu_bmm_bf16_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    cpu_bmm_bf16_impl(args, false)
}

fn cpu_bmm_nt_bias_bf16_impl(args: &CpuDispatchArgs<'_>, out_bf16: bool) -> tensa_core::Result<()> {
    let p: BmmParams = args.bytes_as(4)?;
    let (m, n, k) = (p.m as usize, p.n as usize, p.k as usize);
    let a_bf16 = args.buffer_slice::<bf16>(0, m * k)?;
    let b_bf16 = args.buffer_slice::<bf16>(1, n * k)?;
    let mut a = vec![0.0_f32; m * k];
    let mut b = vec![0.0_f32; n * k];
    bf16_to_f32_slice(a_bf16, &mut a);
    bf16_to_f32_slice(b_bf16, &mut b);
    if out_bf16 {
        let bias_bf16 = args.buffer_slice::<bf16>(2, n)?;
        let mut bias = vec![0.0_f32; n];
        bf16_to_f32_slice(bias_bf16, &mut bias);
        let c_bf16 = args.buffer_mut_slice::<bf16>(3, m * n)?;
        let mut c = vec![0.0_f32; m * n];
        sgemm_f32(false, true, m, n, k, p.alpha, &a, &b, 0.0, &mut c);
        for row in c.chunks_mut(n) {
            for (o, &bv) in row.iter_mut().zip(&bias) {
                *o += bv;
            }
        }
        f32_to_bf16_slice(&c, c_bf16);
    } else {
        let bias = args.buffer_slice::<f32>(2, n)?;
        let c = args.buffer_mut_slice::<f32>(3, m * n)?;
        sgemm_f32(false, true, m, n, k, p.alpha, &a, &b, 0.0, c);
        for row in c.chunks_mut(n) {
            for (o, &bv) in row.iter_mut().zip(bias) {
                *o += bv;
            }
        }
    }
    Ok(())
}

fn cpu_bmm_nt_bias_bf16(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    cpu_bmm_nt_bias_bf16_impl(args, true)
}

fn cpu_bmm_nt_bias_bf16_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    cpu_bmm_nt_bias_bf16_impl(args, false)
}

fn cpu_bmm_strided_bf16_impl(args: &CpuDispatchArgs<'_>, out_bf16: bool) -> tensa_core::Result<()> {
    let p: StridedBmmParams = args.bytes_as(3)?;
    let (batch, heads, m, n, k) = (
        p.batch as usize,
        p.heads as usize,
        p.m as usize,
        p.n as usize,
        p.k as usize,
    );
    let trans_a = p.trans_a != 0;
    let trans_b = p.trans_b != 0;
    let (a_bs, a_hs, a_rs) = (
        p.a_batch_stride as usize,
        p.a_head_stride as usize,
        p.a_row_stride as usize,
    );
    let (b_bs, b_hs, b_rs) = (
        p.b_batch_stride as usize,
        p.b_head_stride as usize,
        p.b_row_stride as usize,
    );
    let (c_bs, c_hs, c_rs) = (
        p.c_batch_stride as usize,
        p.c_head_stride as usize,
        p.c_row_stride as usize,
    );
    let a_bf16 = full_slice::<bf16>(args, 0)?;
    let b_bf16 = full_slice::<bf16>(args, 1)?;
    let mut a = vec![0.0_f32; a_bf16.len()];
    let mut b = vec![0.0_f32; b_bf16.len()];
    bf16_to_f32_slice(a_bf16, &mut a);
    bf16_to_f32_slice(b_bf16, &mut b);

    if out_bf16 {
        let c_len = args.buffer_bytes(2)?.len() / std::mem::size_of::<bf16>();
        let c_bf16 = args.buffer_mut_slice::<bf16>(2, c_len)?;
        let mut c = vec![0.0_f32; c_len];
        if p.beta != 0.0 {
            bf16_to_f32_slice(c_bf16, &mut c);
        }
        for bi in 0..batch {
            for hi in 0..heads {
                let a_off = bi * a_bs + hi * a_hs;
                let b_off = bi * b_bs + hi * b_hs;
                let c_off = bi * c_bs + hi * c_hs;
                sgemm_strided_f32(
                    trans_a,
                    trans_b,
                    m,
                    n,
                    k,
                    p.alpha,
                    &a[a_off..],
                    a_rs,
                    &b[b_off..],
                    b_rs,
                    p.beta,
                    &mut c[c_off..],
                    c_rs,
                );
            }
        }
        f32_to_bf16_slice(&c, c_bf16);
    } else {
        let c_len = args.buffer_bytes(2)?.len() / std::mem::size_of::<f32>();
        let c = args.buffer_mut_slice::<f32>(2, c_len)?;
        for bi in 0..batch {
            for hi in 0..heads {
                let a_off = bi * a_bs + hi * a_hs;
                let b_off = bi * b_bs + hi * b_hs;
                let c_off = bi * c_bs + hi * c_hs;
                sgemm_strided_f32(
                    trans_a,
                    trans_b,
                    m,
                    n,
                    k,
                    p.alpha,
                    &a[a_off..],
                    a_rs,
                    &b[b_off..],
                    b_rs,
                    p.beta,
                    &mut c[c_off..],
                    c_rs,
                );
            }
        }
    }
    Ok(())
}

fn cpu_bmm_strided_bf16(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    cpu_bmm_strided_bf16_impl(args, true)
}

fn cpu_bmm_strided_bf16_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    cpu_bmm_strided_bf16_impl(args, false)
}

/// Registers CPU matmul/conv primitive kernels onto the `tensa-tensor` [`CpuLibraryBuilder`].
pub(super) fn register_cpu_matmul_conv_kernels(b: &mut CpuLibraryBuilder) {
    b.register("prim_bmm_f32", cpu_bmm_f32)
        .register("prim_bmm_nt_bias_f32", cpu_bmm_nt_bias_f32)
        .register("prim_bmm_nt_bias_gelu_f32", cpu_bmm_nt_bias_gelu_f32)
        .register("prim_bmm_strided_f32", cpu_bmm_strided_f32)
        .register("prim_bmm_bf16", cpu_bmm_bf16)
        .register("prim_bmm_bf16_f32", cpu_bmm_bf16_f32)
        .register("prim_bmm_nt_bias_bf16", cpu_bmm_nt_bias_bf16)
        .register("prim_bmm_nt_bias_bf16_f32", cpu_bmm_nt_bias_bf16_f32)
        .register("prim_bmm_strided_bf16", cpu_bmm_strided_bf16)
        .register("prim_bmm_strided_bf16_f32", cpu_bmm_strided_bf16_f32)
        .register("prim_im2col_2d_f32", cpu_im2col_2d_f32)
        .register("prim_col2im_2d_f32", cpu_col2im_2d_f32);
}
