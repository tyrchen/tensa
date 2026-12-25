//! High-performance zero-`unsafe` CPU primitive kernels (`rayon` + AMX/`faer` + hoisted-branch
//! SIMD) (`clade:DES-504`).
#![forbid(unsafe_code)]

use half::{bf16, f16};
use rayon::prelude::*;
use tensa_core::PodElement;
use tensa_cpu::{
    CpuDispatchArgs, CpuLibrary, sgemm_f32,
    simd::{bf16_to_f32_slice, f32_to_bf16_slice},
};

use super::params::{
    BinaryBroadcastParams, BmmParams, GatherParams, Im2Col2dParams, IndexSelectParams,
    PhiloxParams, ReduceParams, SoftmaxParams, StridedCopyParams, UnaryParams, WhereParams,
};
use crate::rng::{philox_normal4, philox_uniform4, philox4x32_10, u32_to_uniform_open0_closed1};

// ================================================================================================
// High-performance zero-unsafe CPU implementation (rayon + AMX/faer + pulp SIMD)
// ================================================================================================

fn full_slice<'a, T: PodElement>(
    args: &'a CpuDispatchArgs<'_>,
    idx: usize,
) -> tensa_core::Result<&'a [T]> {
    let n = args.buffer_bytes(idx)?.len() / std::mem::size_of::<T>();
    args.buffer_slice::<T>(idx, n)
}

#[inline]
fn eval_unary_cpu(x: f32, op: u32, alpha: f32, beta: f32) -> f32 {
    match op {
        0 => -x,
        1 => x.abs(),
        2 => x.exp(),
        3 => x.ln(),
        4 => x.sqrt(),
        5 => 1.0 / x.sqrt(),
        6 => x.sin(),
        7 => x.cos(),
        8 => x.clamp(-20.0, 20.0).tanh(),
        9 => {
            if x >= -80.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                0.0
            }
        }
        10 => {
            let sig = if x >= -80.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                0.0
            };
            x * sig
        }
        11 => {
            const C: f32 = 0.797_884_6;
            let inner = (C * (0.044_715_f32.mul_add(x * x * x, x))).clamp(-15.0, 15.0);
            0.5 * x * (1.0 + inner.tanh())
        }
        12 => x.max(0.0),
        13 => {
            if x > 20.0 {
                x
            } else {
                (1.0 + x.exp()).ln()
            }
        }
        14 => 1.0 / x,
        15 => x * x,
        16 => x.floor(),
        17 => x.ceil(),
        18 => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        19 => x.clamp(alpha, beta),
        20 => x.mul_add(alpha, beta),
        21 => alpha,
        _ => x,
    }
}

#[inline]
fn eval_binary_cpu(a: f32, b: f32, op: u32) -> f32 {
    match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a / b,
        4 => a.powf(b),
        5 => a.max(b),
        6 => a.min(b),
        7 => f32::from(u8::from(a == b)),
        8 => f32::from(u8::from(a != b)),
        9 => f32::from(u8::from(a < b)),
        10 => f32::from(u8::from(a <= b)),
        11 => f32::from(u8::from(a > b)),
        12 => f32::from(u8::from(a >= b)),
        13 => {
            let sig = 1.0 / (1.0 + fast_exp_f32(-b));
            a * sig * b.mul_add(1.0 - sig, 1.0)
        }
        14 => {
            const C: f32 = 0.797_884_6;
            const K: f32 = 0.044_715;
            let x2 = b * b;
            let inner = C * (K * x2).mul_add(b, b);
            let t = fast_tanh_f32(inner);
            let sech2 = (-t).mul_add(t, 1.0);
            let d_inner = (3.0 * K * C).mul_add(x2, C);
            a * (0.5 * (1.0 + t) + 0.5 * b * sech2 * d_inner)
        }
        _ => a + b,
    }
}

/// Auto-vectorizable degree-5 Cody-Waite `exp(x)` (`< 2e-7` relative error over `[-87, 88]`).
#[inline(always)]
pub(crate) fn fast_exp_f32(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let xc = x.clamp(-87.3, 88.3);
    let kf = (xc * LOG2E).round();
    let r = kf.mul_add(-LN2_LO, kf.mul_add(-LN2_HI, xc));
    let p = 1.388_888_9e-3_f32.mul_add(r, 8.333_334e-3);
    let p = p.mul_add(r, 4.166_666_8e-2);
    let p = p.mul_add(r, 0.166_666_67);
    let p = p.mul_add(r, 0.5);
    let p = p.mul_add(r, 1.0);
    let p = p.mul_add(r, 1.0);
    let scale = f32::from_bits(((kf as i32 + 127) as u32) << 23);
    p * scale
}

/// Auto-vectorizable `tanh(x)` built on [`fast_exp_f32`] (`< 3e-7` absolute error).
#[inline(always)]
fn fast_tanh_f32(x: f32) -> f32 {
    let xc = x.clamp(-10.0, 10.0);
    let e2 = fast_exp_f32(2.0 * xc);
    (e2 - 1.0) / (e2 + 1.0)
}

/// Minimum element count before waking the rayon thread pool on CPU elementwise kernels.
const CPU_PAR_THRESHOLD: usize = 32_768;

fn eval_unary_slice(src: &[f32], dst: &mut [f32], op: u32, alpha: f32, beta: f32) {
    match op {
        0 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = -s;
            }
        }
        1 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s.abs();
            }
        }
        2 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = fast_exp_f32(s);
            }
        }
        4 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s.sqrt();
            }
        }
        5 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = 1.0 / s.sqrt();
            }
        }
        8 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = fast_tanh_f32(s);
            }
        }
        9 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = 1.0 / (1.0 + fast_exp_f32(-s));
            }
        }
        10 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s / (1.0 + fast_exp_f32(-s));
            }
        }
        11 => {
            const C: f32 = 0.797_884_6;
            for (d, &s) in dst.iter_mut().zip(src) {
                let inner = C * 0.044_715_f32.mul_add(s * s * s, s);
                *d = 0.5 * s * (1.0 + fast_tanh_f32(inner));
            }
        }
        12 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s.max(0.0);
            }
        }
        15 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * s;
            }
        }
        20 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s.mul_add(alpha, beta);
            }
        }
        21 => dst.fill(alpha),
        _ => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = eval_unary_cpu(s, op, alpha, beta);
            }
        }
    }
}

fn eval_binary_scalar_rhs(a: &[f32], bv: f32, dst: &mut [f32], op: u32) {
    match op {
        0 => {
            for (d, &av) in dst.iter_mut().zip(a) {
                *d = av + bv;
            }
        }
        1 => {
            for (d, &av) in dst.iter_mut().zip(a) {
                *d = av - bv;
            }
        }
        2 => {
            for (d, &av) in dst.iter_mut().zip(a) {
                *d = av * bv;
            }
        }
        3 => {
            let inv = 1.0 / bv;
            for (d, &av) in dst.iter_mut().zip(a) {
                *d = av * inv;
            }
        }
        _ => {
            for (d, &av) in dst.iter_mut().zip(a) {
                *d = eval_binary_cpu(av, bv, op);
            }
        }
    }
}

fn eval_binary_contig_slice(a: &[f32], b: &[f32], dst: &mut [f32], op: u32) {
    match op {
        0 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av + bv;
            }
        }
        1 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av - bv;
            }
        }
        2 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av * bv;
            }
        }
        3 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av / bv;
            }
        }
        5 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av.max(bv);
            }
        }
        6 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av.min(bv);
            }
        }
        13 => {
            for ((d, &dy), &x) in dst.iter_mut().zip(a).zip(b) {
                let sig = 1.0 / (1.0 + fast_exp_f32(-x));
                *d = dy * sig * x.mul_add(1.0 - sig, 1.0);
            }
        }
        14 => {
            const C: f32 = 0.797_884_6;
            const K: f32 = 0.044_715;
            for ((d, &dy), &x) in dst.iter_mut().zip(a).zip(b) {
                let x2 = x * x;
                let inner = C * (K * x2).mul_add(x, x);
                let t = fast_tanh_f32(inner);
                let sech2 = (-t).mul_add(t, 1.0);
                let d_inner = (3.0 * K * C).mul_add(x2, C);
                *d = dy * (0.5 * (1.0 + t) + 0.5 * x * sech2 * d_inner);
            }
        }
        _ => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = eval_binary_cpu(av, bv, op);
            }
        }
    }
}

fn cpu_strided_copy_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: StridedCopyParams = args.bytes_as(2)?;
    let numel = p.numel as usize;
    let rank = p.rank as usize;
    let inner = (p._pad as usize).max(1);
    let src = full_slice::<f32>(args, 0)?;
    let dst = args.buffer_mut_slice::<f32>(1, numel)?;

    if inner > 1 {
        let map_row = |row_id: usize| -> usize {
            let mut rem = row_id;
            let mut off = p.offset as usize;
            for d in (0..rank).rev() {
                let dim = p.shape[d] as usize;
                let coord = rem % dim;
                rem /= dim;
                off += coord * (p.strides[d] as usize);
            }
            off
        };
        if numel < CPU_PAR_THRESHOLD {
            for (row_id, dst_row) in dst.chunks_mut(inner).enumerate() {
                let off = map_row(row_id);
                dst_row.copy_from_slice(&src[off..off + inner]);
            }
        } else {
            dst.par_chunks_mut(inner)
                .enumerate()
                .for_each(|(row_id, dst_row)| {
                    let off = map_row(row_id);
                    dst_row.copy_from_slice(&src[off..off + inner]);
                });
        }
        return Ok(());
    }

    let map_idx = |gid: usize| -> f32 {
        let mut rem = gid;
        let mut off = p.offset as usize;
        for d in (0..rank).rev() {
            let dim = p.shape[d] as usize;
            let coord = rem % dim;
            rem /= dim;
            off += coord * (p.strides[d] as usize);
        }
        src[off]
    };
    if numel < CPU_PAR_THRESHOLD {
        for (gid, out) in dst.iter_mut().enumerate() {
            *out = map_idx(gid);
        }
    } else {
        dst.par_iter_mut()
            .enumerate()
            .with_min_len(8192)
            .for_each(|(gid, out)| *out = map_idx(gid));
    }
    Ok(())
}

fn cpu_unary_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: UnaryParams = args.bytes_as(2)?;
    let n = p.count as usize;
    let src = args.buffer_slice::<f32>(0, n)?;
    let dst = args.buffer_mut_slice::<f32>(1, n)?;
    if n < CPU_PAR_THRESHOLD {
        eval_unary_slice(src, dst, p.op, p.alpha, p.beta);
    } else {
        dst.par_chunks_mut(16_384)
            .zip(src.par_chunks(16_384))
            .for_each(|(dc, sc)| eval_unary_slice(sc, dc, p.op, p.alpha, p.beta));
    }
    Ok(())
}

fn cpu_binary_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: BinaryBroadcastParams = args.bytes_as(3)?;
    let numel = p.numel as usize;
    let rank = p.rank as usize;
    let a = full_slice::<f32>(args, 0)?;
    let b = full_slice::<f32>(args, 1)?;
    let dst = args.buffer_mut_slice::<f32>(2, numel)?;
    if p.is_contig_same == 1 {
        let a_off = p.a_offset as usize;
        let b_off = p.b_offset as usize;
        let a_s = &a[a_off..a_off + numel];
        let b_s = &b[b_off..b_off + numel];
        if numel < CPU_PAR_THRESHOLD {
            eval_binary_contig_slice(a_s, b_s, dst, p.op);
        } else {
            dst.par_chunks_mut(16_384)
                .zip(a_s.par_chunks(16_384).zip(b_s.par_chunks(16_384)))
                .for_each(|(dc, (ac, bc))| eval_binary_contig_slice(ac, bc, dc, p.op));
        }
    } else if p.is_contig_same == 2 {
        let a_off = p.a_offset as usize;
        let b_off = p.b_offset as usize;
        let inner = p._pad0 as usize;
        let a_s = &a[a_off..a_off + numel];
        let b_row = &b[b_off..b_off + inner];
        if numel < CPU_PAR_THRESHOLD {
            for (dc, ac) in dst.chunks_mut(inner).zip(a_s.chunks(inner)) {
                eval_binary_contig_slice(ac, b_row, dc, p.op);
            }
        } else {
            dst.par_chunks_mut(inner)
                .zip(a_s.par_chunks(inner))
                .for_each(|(dc, ac)| eval_binary_contig_slice(ac, b_row, dc, p.op));
        }
    } else if p.is_contig_same == 3 {
        let a_off = p.a_offset as usize;
        let b_off = p.b_offset as usize;
        let inner = p._pad0 as usize;
        let a_s = &a[a_off..a_off + numel];
        if numel < CPU_PAR_THRESHOLD {
            for (o, (dc, ac)) in dst.chunks_mut(inner).zip(a_s.chunks(inner)).enumerate() {
                eval_binary_scalar_rhs(ac, b[b_off + o], dc, p.op);
            }
        } else {
            dst.par_chunks_mut(inner)
                .zip(a_s.par_chunks(inner))
                .enumerate()
                .for_each(|(o, (dc, ac))| eval_binary_scalar_rhs(ac, b[b_off + o], dc, p.op));
        }
    } else if p.is_contig_same == 4 {
        let a_off = p.a_offset as usize;
        let b_off = p.b_offset as usize;
        let inner = p._pad0 as usize;
        let mid_s = p._pad1 as usize;
        let b_ostride = p.b_strides[0] as usize;
        let batch_chunk = mid_s * inner;
        let a_s = &a[a_off..a_off + numel];
        let run_batch = |(o, (dc, ac)): (usize, (&mut [f32], &[f32]))| {
            let b_row = &b[b_off + o * b_ostride..b_off + o * b_ostride + inner];
            for (d_row, a_row) in dc.chunks_mut(inner).zip(ac.chunks(inner)) {
                eval_binary_contig_slice(a_row, b_row, d_row, p.op);
            }
        };
        if numel < CPU_PAR_THRESHOLD {
            dst.chunks_mut(batch_chunk)
                .zip(a_s.chunks(batch_chunk))
                .enumerate()
                .for_each(run_batch);
        } else {
            dst.par_chunks_mut(batch_chunk)
                .zip(a_s.par_chunks(batch_chunk))
                .enumerate()
                .for_each(run_batch);
        }
    } else {
        let eval_bcast = |gid: usize| -> f32 {
            let mut rem = gid;
            let mut oa = p.a_offset as usize;
            let mut ob = p.b_offset as usize;
            for d_ax in (0..rank).rev() {
                let dim = p.shape[d_ax] as usize;
                let coord = rem % dim;
                rem /= dim;
                oa += coord * (p.a_strides[d_ax] as usize);
                ob += coord * (p.b_strides[d_ax] as usize);
            }
            eval_binary_cpu(a[oa], b[ob], p.op)
        };
        if numel < CPU_PAR_THRESHOLD {
            for (gid, d) in dst.iter_mut().enumerate() {
                *d = eval_bcast(gid);
            }
        } else {
            dst.par_iter_mut()
                .enumerate()
                .with_min_len(8192)
                .for_each(|(gid, d)| *d = eval_bcast(gid));
        }
    }
    Ok(())
}

fn cpu_reduce_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: ReduceParams = args.bytes_as(2)?;
    let outer = p.outer as usize;
    let rlen = p.reduce_len as usize;
    let inner = p.inner as usize;
    let total = outer * inner;
    let work = total * rlen;
    let src = args.buffer_slice::<f32>(0, work)?;
    let dst = args.buffer_mut_slice::<f32>(1, total)?;
    let eval_one = |gid: usize| -> f32 {
        let o = gid / inner;
        let i = gid % inner;
        let base = o * rlen * inner + i;
        if inner == 1 && (p.op == 0 || p.op == 1) {
            let row = &src[base..base + rlen];
            let acc: f32 = row.iter().copied().sum();
            return if p.op == 1 { acc / (rlen as f32) } else { acc };
        }
        match p.op {
            0 | 1 => {
                let mut acc = 0.0_f64;
                for r in 0..rlen {
                    acc += f64::from(src[base + r * inner]);
                }
                if p.op == 1 {
                    (acc / (rlen as f64)) as f32
                } else {
                    acc as f32
                }
            }
            2 | 5 => {
                let mut best = src[base];
                let mut best_idx = 0_usize;
                for r in 1..rlen {
                    let v = src[base + r * inner];
                    if v > best {
                        best = v;
                        best_idx = r;
                    }
                }
                if p.op == 5 { best_idx as f32 } else { best }
            }
            3 | 6 => {
                let mut best = src[base];
                let mut best_idx = 0_usize;
                for r in 1..rlen {
                    let v = src[base + r * inner];
                    if v < best {
                        best = v;
                        best_idx = r;
                    }
                }
                if p.op == 6 { best_idx as f32 } else { best }
            }
            4 => {
                let mut m = src[base];
                for r in 1..rlen {
                    m = m.max(src[base + r * inner]);
                }
                let mut s = 0.0_f64;
                for r in 0..rlen {
                    s += f64::from(src[base + r * inner] - m).exp();
                }
                (f64::from(m) + s.ln()) as f32
            }
            _ => 0.0,
        }
    };
    if work < CPU_PAR_THRESHOLD || total < 4 {
        for (gid, out) in dst.iter_mut().enumerate() {
            *out = eval_one(gid);
        }
    } else {
        dst.par_iter_mut()
            .enumerate()
            .with_min_len(256)
            .for_each(|(gid, out)| *out = eval_one(gid));
    }
    Ok(())
}

fn cpu_softmax_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SoftmaxParams = args.bytes_as(2)?;
    let rows = p.rows as usize;
    let cols = p.cols as usize;
    let log_mode = p.log_mode != 0;
    let total = rows * cols;
    let src = args.buffer_slice::<f32>(0, total)?;
    let dst = args.buffer_mut_slice::<f32>(1, total)?;

    let run_row = |(out_row, in_row): (&mut [f32], &[f32])| {
        let mut rmax = f32::NEG_INFINITY;
        for &v in in_row {
            rmax = rmax.max(v);
        }
        let mut rsum = 0.0_f64;
        for &v in in_row {
            rsum += f64::from(v - rmax).exp();
        }
        let lse = f64::from(rmax) + rsum.ln();
        let inv_sum = (1.0 / rsum) as f32;
        if log_mode {
            for (o, &v) in out_row.iter_mut().zip(in_row) {
                *o = (f64::from(v) - lse) as f32;
            }
        } else {
            for (o, &v) in out_row.iter_mut().zip(in_row) {
                *o = (v - rmax).exp() * inv_sum;
            }
        }
    };

    if total < CPU_PAR_THRESHOLD {
        dst.chunks_mut(cols).zip(src.chunks(cols)).for_each(run_row);
    } else {
        dst.par_chunks_mut(cols)
            .zip(src.par_chunks(cols))
            .for_each(run_row);
    }
    Ok(())
}

fn cpu_where_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: WhereParams = args.bytes_as(4)?;
    let numel = p.numel as usize;
    let rank = p.rank as usize;
    let cond = full_slice::<f32>(args, 0)?;
    let a = full_slice::<f32>(args, 1)?;
    let b = full_slice::<f32>(args, 2)?;
    let dst = args.buffer_mut_slice::<f32>(3, numel)?;
    dst.par_iter_mut()
        .enumerate()
        .with_min_len(2048)
        .for_each(|(gid, out)| {
            let mut rem = gid;
            let mut oc = p.c_offset as usize;
            let mut oa = p.a_offset as usize;
            let mut ob = p.b_offset as usize;
            for d in (0..rank).rev() {
                let dim = p.shape[d] as usize;
                let coord = rem % dim;
                rem /= dim;
                oc += coord * (p.c_strides[d] as usize);
                oa += coord * (p.a_strides[d] as usize);
                ob += coord * (p.b_strides[d] as usize);
            }
            *out = if cond[oc] != 0.0 { a[oa] } else { b[ob] };
        });
    Ok(())
}

fn cpu_cast_f32_to_bf16(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let count: u32 = args.bytes_as(2)?;
    let n = count as usize;
    let src = args.buffer_slice::<f32>(0, n)?;
    let dst = args.buffer_mut_slice::<bf16>(1, n)?;
    f32_to_bf16_slice(src, dst);
    Ok(())
}

fn cpu_cast_bf16_to_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let count: u32 = args.bytes_as(2)?;
    let n = count as usize;
    let src = args.buffer_slice::<bf16>(0, n)?;
    let dst = args.buffer_mut_slice::<f32>(1, n)?;
    bf16_to_f32_slice(src, dst);
    Ok(())
}

fn cpu_cast_f32_to_f16(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let count: u32 = args.bytes_as(2)?;
    let n = count as usize;
    let src = args.buffer_slice::<f32>(0, n)?;
    let dst = args.buffer_mut_slice::<u16>(1, n)?;
    dst.par_iter_mut()
        .zip(src.par_iter())
        .with_min_len(4096)
        .for_each(|(d, &s)| *d = f16::from_f32(s).to_bits());
    Ok(())
}

fn cpu_cast_f16_to_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let count: u32 = args.bytes_as(2)?;
    let n = count as usize;
    let src = args.buffer_slice::<u16>(0, n)?;
    let dst = args.buffer_mut_slice::<f32>(1, n)?;
    dst.par_iter_mut()
        .zip(src.par_iter())
        .with_min_len(4096)
        .for_each(|(d, &s)| *d = f16::from_bits(s).to_f32());
    Ok(())
}

fn cpu_philox_rng_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: PhiloxParams = args.bytes_as(1)?;
    let count = p.count as usize;
    let seed = u64::from(p.seed_lo) | (u64::from(p.seed_hi) << 32);
    let offset = u64::from(p.off_lo) | (u64::from(p.off_hi) << 32);
    let dst = args.buffer_mut_slice::<f32>(0, count)?;

    dst.par_chunks_mut(4)
        .enumerate()
        .with_min_len(512)
        .for_each(|(block_id, chunk)| {
            let ctr = offset.wrapping_add(block_id as u64);
            let vals = match p.mode {
                0 => philox_uniform4(seed, ctr, p.p0, p.p1),
                1 => philox_normal4(seed, ctr, p.p0, p.p1),
                _ => {
                    let w = philox4x32_10(seed, ctr);
                    [
                        if u32_to_uniform_open0_closed1(w[0]) < p.p0 {
                            p.p1
                        } else {
                            0.0
                        },
                        if u32_to_uniform_open0_closed1(w[1]) < p.p0 {
                            p.p1
                        } else {
                            0.0
                        },
                        if u32_to_uniform_open0_closed1(w[2]) < p.p0 {
                            p.p1
                        } else {
                            0.0
                        },
                        if u32_to_uniform_open0_closed1(w[3]) < p.p0 {
                            p.p1
                        } else {
                            0.0
                        },
                    ]
                }
            };
            for (d, &v) in chunk.iter_mut().zip(&vals) {
                *d = v;
            }
        });
    Ok(())
}

fn cpu_index_select_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: IndexSelectParams = args.bytes_as(3)?;
    let outer = p.outer as usize;
    let src_dim = p.src_dim as usize;
    let idx_len = p.idx_len as usize;
    let inner = p.inner as usize;
    let src = args.buffer_slice::<f32>(0, outer * src_dim * inner)?;
    let indices = args.buffer_slice::<i32>(1, idx_len)?;
    let dst = args.buffer_mut_slice::<f32>(2, outer * idx_len * inner)?;
    dst.par_chunks_mut(inner)
        .enumerate()
        .for_each(|(row_id, out_chunk)| {
            let o = row_id / idx_len;
            let idx_pos = row_id % idx_len;
            let s_idx = indices[idx_pos];
            if s_idx >= 0 && (s_idx as usize) < src_dim {
                let s_off = (o * src_dim + s_idx as usize) * inner;
                out_chunk.copy_from_slice(&src[s_off..s_off + inner]);
            } else {
                out_chunk.fill(0.0);
            }
        });
    Ok(())
}

fn cpu_scatter_add_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: IndexSelectParams = args.bytes_as(3)?;
    let outer = p.outer as usize;
    let dst_dim = p.src_dim as usize;
    let idx_len = p.idx_len as usize;
    let inner = p.inner as usize;
    let src = args.buffer_slice::<f32>(0, outer * idx_len * inner)?;
    let indices = args.buffer_slice::<i32>(1, idx_len)?;
    let dst = args.buffer_mut_slice::<f32>(2, outer * dst_dim * inner)?;

    dst.par_chunks_mut(dst_dim * inner)
        .enumerate()
        .for_each(|(o, dst_outer)| {
            for (k, &d_idx) in indices.iter().take(idx_len).enumerate() {
                if d_idx >= 0 && (d_idx as usize) < dst_dim {
                    let s_off = (o * idx_len + k) * inner;
                    let d_off = (d_idx as usize) * inner;
                    for i in 0..inner {
                        dst_outer[d_off + i] += src[s_off + i];
                    }
                }
            }
        });
    Ok(())
}

fn cpu_gather_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: GatherParams = args.bytes_as(3)?;
    let outer = p.outer as usize;
    let src_dim = p.src_dim as usize;
    let idx_dim = p.idx_dim as usize;
    let inner = p.inner as usize;
    let total = outer * idx_dim * inner;
    let src = args.buffer_slice::<f32>(0, outer * src_dim * inner)?;
    let indices = args.buffer_slice::<i32>(1, total)?;
    let dst = args.buffer_mut_slice::<f32>(2, total)?;
    dst.par_iter_mut()
        .enumerate()
        .with_min_len(2048)
        .for_each(|(gid, out)| {
            let inner_i = gid % inner;
            let o = (gid / inner) / idx_dim;
            let s_idx = indices[gid];
            *out = if s_idx >= 0 && (s_idx as usize) < src_dim {
                src[(o * src_dim + s_idx as usize) * inner + inner_i]
            } else {
                0.0
            };
        });
    Ok(())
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

    if batch == 1 || m.saturating_mul(n).saturating_mul(k) >= 262_144 {
        for (bi, c_slice) in c.chunks_mut(c_stride).enumerate() {
            run_one(bi, c_slice);
        }
    } else {
        c.par_chunks_mut(c_stride)
            .enumerate()
            .for_each(|(bi, c_slice)| run_one(bi, c_slice));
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
        col.par_chunks_mut(col_cols).enumerate().for_each(fill_row);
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
        dx.par_chunks_mut(plane).enumerate().for_each(run_nc);
    }
    Ok(())
}

/// Builds the complete `tensa-tensor` CPU PrimOps [`CpuLibrary`].
#[must_use]
pub fn build_cpu_prim_library() -> CpuLibrary {
    let mut b = CpuLibrary::builder("tensa_tensor_cpu_prim_ops");
    b.register("prim_strided_copy_f32", cpu_strided_copy_f32)
        .register("prim_unary_f32", cpu_unary_f32)
        .register("prim_binary_f32", cpu_binary_f32)
        .register("prim_reduce_f32", cpu_reduce_f32)
        .register("prim_softmax_f32", cpu_softmax_f32)
        .register("prim_where_f32", cpu_where_f32)
        .register("prim_cast_f32_to_bf16", cpu_cast_f32_to_bf16)
        .register("prim_cast_bf16_to_f32", cpu_cast_bf16_to_f32)
        .register("prim_cast_f32_to_f16", cpu_cast_f32_to_f16)
        .register("prim_cast_f16_to_f32", cpu_cast_f16_to_f32)
        .register("prim_philox_rng_f32", cpu_philox_rng_f32)
        .register("prim_index_select_f32", cpu_index_select_f32)
        .register("prim_scatter_add_f32", cpu_scatter_add_f32)
        .register("prim_gather_f32", cpu_gather_f32)
        .register("prim_bmm_f32", cpu_bmm_f32)
        .register("prim_im2col_2d_f32", cpu_im2col_2d_f32)
        .register("prim_col2im_2d_f32", cpu_col2im_2d_f32);
    super::cpu_fused::register_cpu_fused_kernels(&mut b);
    b.build()
}
