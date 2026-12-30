//! Zero-`unsafe` auto-vectorized CPU implementations of the fused first-order linear recurrence
//! scan (`affine_scan_1d`) forward and backward kernels for `F32` and `BF16`.
//!
//! Each batch slice iterates `t` in the outer loop and contiguous `d` in the inner loop so LLVM
//! auto-vectorizes across `D` with NEON/AVX FMA while strictly accumulating the recurrence state
//! in `f32`.
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_cpu::{CpuDispatchArgs, CpuLibraryBuilder, par_install};

use super::affine_scan::AffineScan1dParams;

const CPU_SCAN_PAR_ELEMS: usize = 32_768;

pub(crate) fn register_cpu_affine_scan_kernels(b: &mut CpuLibraryBuilder) {
    b.register("prim_affine_scan_1d_fwd_f32", cpu_affine_scan_1d_fwd_f32)
        .register("prim_affine_scan_1d_bwd_f32", cpu_affine_scan_1d_bwd_f32)
        .register("prim_affine_scan_1d_fwd_bf16", cpu_affine_scan_1d_fwd_bf16)
        .register("prim_affine_scan_1d_bwd_bf16", cpu_affine_scan_1d_bwd_bf16);
}

fn scan_fwd_f32_batch(a_b: &[f32], u_b: &[f32], s_b: &mut [f32], seq: usize, dim: usize) {
    s_b[..dim].copy_from_slice(&u_b[..dim]);
    for t in 1..seq {
        let split = t * dim;
        let (prev_all, cur_all) = s_b.split_at_mut(split);
        let prev_s = &prev_all[split - dim..split];
        let cur_s = &mut cur_all[..dim];
        let cur_a = &a_b[split..split + dim];
        let cur_u = &u_b[split..split + dim];
        for (((dst, &av), &sv), &uv) in cur_s.iter_mut().zip(cur_a).zip(prev_s).zip(cur_u) {
            *dst = av.mul_add(sv, uv);
        }
    }
}

fn scan_bwd_f32_batch(
    a_b: &[f32],
    s_b: &[f32],
    gs_b: &[f32],
    ga_b: &mut [f32],
    gu_b: &mut [f32],
    seq: usize,
    dim: usize,
) {
    let last_off = (seq - 1) * dim;
    let mut delta = vec![0.0_f32; dim];
    delta.copy_from_slice(&gs_b[last_off..last_off + dim]);
    gu_b[last_off..last_off + dim].copy_from_slice(&delta);
    if seq == 1 {
        ga_b[..dim].fill(0.0);
        return;
    }
    let s_prev_last = &s_b[last_off - dim..last_off];
    for ((ga, &d), &sp) in ga_b[last_off..last_off + dim]
        .iter_mut()
        .zip(&delta)
        .zip(s_prev_last)
    {
        *ga = d * sp;
    }

    for t in (1..seq - 1).rev() {
        let cur_off = t * dim;
        let next_off = cur_off + dim;
        let prev_off = cur_off - dim;
        let a_next = &a_b[next_off..next_off + dim];
        let gs = &gs_b[cur_off..cur_off + dim];
        let s_prev = &s_b[prev_off..cur_off];
        let gu = &mut gu_b[cur_off..cur_off + dim];
        let ga = &mut ga_b[cur_off..cur_off + dim];
        for (((((d, &an), &g), &sp), uo), ao) in delta
            .iter_mut()
            .zip(a_next)
            .zip(gs)
            .zip(s_prev)
            .zip(gu.iter_mut())
            .zip(ga.iter_mut())
        {
            let next_d = an.mul_add(*d, g);
            *d = next_d;
            *uo = next_d;
            *ao = next_d * sp;
        }
    }

    let a_1 = &a_b[dim..2 * dim];
    let gs_0 = &gs_b[..dim];
    let gu_0 = &mut gu_b[..dim];
    for (((d, &an), &g), uo) in delta.iter_mut().zip(a_1).zip(gs_0).zip(gu_0.iter_mut()) {
        let next_d = an.mul_add(*d, g);
        *d = next_d;
        *uo = next_d;
    }
    ga_b[..dim].fill(0.0);
}

fn scan_fwd_bf16_batch(a_b: &[bf16], u_b: &[bf16], s_b: &mut [bf16], seq: usize, dim: usize) {
    let mut state = vec![0.0_f32; dim];
    for ((st, &uv), dst) in state.iter_mut().zip(&u_b[..dim]).zip(&mut s_b[..dim]) {
        let f = uv.to_f32();
        *st = f;
        *dst = bf16::from_f32(f);
    }
    for t in 1..seq {
        let off = t * dim;
        let cur_a = &a_b[off..off + dim];
        let cur_u = &u_b[off..off + dim];
        let cur_s = &mut s_b[off..off + dim];
        for (((st, &av), &uv), dst) in state.iter_mut().zip(cur_a).zip(cur_u).zip(cur_s.iter_mut())
        {
            let next = av.to_f32().mul_add(*st, uv.to_f32());
            *st = next;
            *dst = bf16::from_f32(next);
        }
    }
}

fn scan_bwd_bf16_batch(
    a_b: &[bf16],
    s_b: &[bf16],
    gs_b: &[bf16],
    ga_b: &mut [bf16],
    gu_b: &mut [bf16],
    seq: usize,
    dim: usize,
) {
    let last_off = (seq - 1) * dim;
    let mut delta = vec![0.0_f32; dim];
    for ((d, &g), uo) in delta
        .iter_mut()
        .zip(&gs_b[last_off..last_off + dim])
        .zip(&mut gu_b[last_off..last_off + dim])
    {
        let f = g.to_f32();
        *d = f;
        *uo = bf16::from_f32(f);
    }
    if seq == 1 {
        ga_b[..dim].fill(bf16::ZERO);
        return;
    }
    let s_prev_last = &s_b[last_off - dim..last_off];
    for ((ga, &d), &sp) in ga_b[last_off..last_off + dim]
        .iter_mut()
        .zip(&delta)
        .zip(s_prev_last)
    {
        *ga = bf16::from_f32(d * sp.to_f32());
    }

    for t in (1..seq - 1).rev() {
        let cur_off = t * dim;
        let next_off = cur_off + dim;
        let prev_off = cur_off - dim;
        let a_next = &a_b[next_off..next_off + dim];
        let gs = &gs_b[cur_off..cur_off + dim];
        let s_prev = &s_b[prev_off..cur_off];
        let gu = &mut gu_b[cur_off..cur_off + dim];
        let ga = &mut ga_b[cur_off..cur_off + dim];
        for (((((d, &an), &g), &sp), uo), ao) in delta
            .iter_mut()
            .zip(a_next)
            .zip(gs)
            .zip(s_prev)
            .zip(gu.iter_mut())
            .zip(ga.iter_mut())
        {
            let next_d = an.to_f32().mul_add(*d, g.to_f32());
            *d = next_d;
            *uo = bf16::from_f32(next_d);
            *ao = bf16::from_f32(next_d * sp.to_f32());
        }
    }

    let a_1 = &a_b[dim..2 * dim];
    let gs_0 = &gs_b[..dim];
    let gu_0 = &mut gu_b[..dim];
    for (((d, &an), &g), uo) in delta.iter_mut().zip(a_1).zip(gs_0).zip(gu_0.iter_mut()) {
        let next_d = an.to_f32().mul_add(*d, g.to_f32());
        *d = next_d;
        *uo = bf16::from_f32(next_d);
    }
    ga_b[..dim].fill(bf16::ZERO);
}

fn cpu_affine_scan_1d_fwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AffineScan1dParams = args.bytes_as(3)?;
    let (batch, seq, dim) = (p.batch as usize, p.seq as usize, p.dim as usize);
    let total = batch * seq * dim;
    if total == 0 {
        return Ok(());
    }
    let a = args.buffer_slice::<f32>(0, total)?;
    let u = args.buffer_slice::<f32>(1, total)?;
    let s = args.buffer_mut_slice::<f32>(2, total)?;
    let batch_stride = seq * dim;

    if batch == 1 || total < CPU_SCAN_PAR_ELEMS {
        for ((s_b, a_b), u_b) in s
            .chunks_mut(batch_stride)
            .zip(a.chunks(batch_stride))
            .zip(u.chunks(batch_stride))
        {
            scan_fwd_f32_batch(a_b, u_b, s_b, seq, dim);
        }
    } else {
        par_install(|| {
            s.par_chunks_mut(batch_stride)
                .zip(a.par_chunks(batch_stride))
                .zip(u.par_chunks(batch_stride))
                .for_each(|((s_b, a_b), u_b)| scan_fwd_f32_batch(a_b, u_b, s_b, seq, dim));
        });
    }
    Ok(())
}

fn cpu_affine_scan_1d_bwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AffineScan1dParams = args.bytes_as(5)?;
    let (batch, seq, dim) = (p.batch as usize, p.seq as usize, p.dim as usize);
    let total = batch * seq * dim;
    if total == 0 {
        return Ok(());
    }
    let a = args.buffer_slice::<f32>(0, total)?;
    let s = args.buffer_slice::<f32>(1, total)?;
    let gs = args.buffer_slice::<f32>(2, total)?;
    let ga = args.buffer_mut_slice::<f32>(3, total)?;
    let gu = args.buffer_mut_slice::<f32>(4, total)?;
    let batch_stride = seq * dim;

    if batch == 1 || total < CPU_SCAN_PAR_ELEMS {
        for ((((ga_b, gu_b), a_b), s_b), gs_b) in ga
            .chunks_mut(batch_stride)
            .zip(gu.chunks_mut(batch_stride))
            .zip(a.chunks(batch_stride))
            .zip(s.chunks(batch_stride))
            .zip(gs.chunks(batch_stride))
        {
            scan_bwd_f32_batch(a_b, s_b, gs_b, ga_b, gu_b, seq, dim);
        }
    } else {
        par_install(|| {
            ga.par_chunks_mut(batch_stride)
                .zip(gu.par_chunks_mut(batch_stride))
                .zip(a.par_chunks(batch_stride))
                .zip(s.par_chunks(batch_stride))
                .zip(gs.par_chunks(batch_stride))
                .for_each(|((((ga_b, gu_b), a_b), s_b), gs_b)| {
                    scan_bwd_f32_batch(a_b, s_b, gs_b, ga_b, gu_b, seq, dim);
                });
        });
    }
    Ok(())
}

fn cpu_affine_scan_1d_fwd_bf16(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AffineScan1dParams = args.bytes_as(3)?;
    let (batch, seq, dim) = (p.batch as usize, p.seq as usize, p.dim as usize);
    let total = batch * seq * dim;
    if total == 0 {
        return Ok(());
    }
    let a = args.buffer_slice::<bf16>(0, total)?;
    let u = args.buffer_slice::<bf16>(1, total)?;
    let s = args.buffer_mut_slice::<bf16>(2, total)?;
    let batch_stride = seq * dim;

    if batch == 1 || total < CPU_SCAN_PAR_ELEMS {
        for ((s_b, a_b), u_b) in s
            .chunks_mut(batch_stride)
            .zip(a.chunks(batch_stride))
            .zip(u.chunks(batch_stride))
        {
            scan_fwd_bf16_batch(a_b, u_b, s_b, seq, dim);
        }
    } else {
        par_install(|| {
            s.par_chunks_mut(batch_stride)
                .zip(a.par_chunks(batch_stride))
                .zip(u.par_chunks(batch_stride))
                .for_each(|((s_b, a_b), u_b)| scan_fwd_bf16_batch(a_b, u_b, s_b, seq, dim));
        });
    }
    Ok(())
}

fn cpu_affine_scan_1d_bwd_bf16(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AffineScan1dParams = args.bytes_as(5)?;
    let (batch, seq, dim) = (p.batch as usize, p.seq as usize, p.dim as usize);
    let total = batch * seq * dim;
    if total == 0 {
        return Ok(());
    }
    let a = args.buffer_slice::<bf16>(0, total)?;
    let s = args.buffer_slice::<bf16>(1, total)?;
    let gs = args.buffer_slice::<bf16>(2, total)?;
    let ga = args.buffer_mut_slice::<bf16>(3, total)?;
    let gu = args.buffer_mut_slice::<bf16>(4, total)?;
    let batch_stride = seq * dim;

    if batch == 1 || total < CPU_SCAN_PAR_ELEMS {
        for ((((ga_b, gu_b), a_b), s_b), gs_b) in ga
            .chunks_mut(batch_stride)
            .zip(gu.chunks_mut(batch_stride))
            .zip(a.chunks(batch_stride))
            .zip(s.chunks(batch_stride))
            .zip(gs.chunks(batch_stride))
        {
            scan_bwd_bf16_batch(a_b, s_b, gs_b, ga_b, gu_b, seq, dim);
        }
    } else {
        par_install(|| {
            ga.par_chunks_mut(batch_stride)
                .zip(gu.par_chunks_mut(batch_stride))
                .zip(a.par_chunks(batch_stride))
                .zip(s.par_chunks(batch_stride))
                .zip(gs.par_chunks(batch_stride))
                .for_each(|((((ga_b, gu_b), a_b), s_b), gs_b)| {
                    scan_bwd_bf16_batch(a_b, s_b, gs_b, ga_b, gu_b, seq, dim);
                });
        });
    }
    Ok(())
}
