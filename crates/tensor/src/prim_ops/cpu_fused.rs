//! High-performance zero-`unsafe` CPU implementations of Phase 1B fused training super-ops
//! (`AdamW`, `RMSNorm`, `LayerNorm`, `SwiGLU`, and tiled FlashAttention-2 `SDPA`)
//! (`clade:DES-504`).
#![forbid(unsafe_code)]

use rayon::prelude::*;
use tensa_cpu::{
    CpuDispatchArgs, CpuLibraryBuilder, par_install, sdpa_bshd_bwd_f32, sdpa_bshd_fwd_f32,
};

use super::{
    cpu_kernels::fast_exp_f32,
    cpu_rope_conv::register_cpu_rope_conv_kernels,
    fused::{
        AdaLnParams, AdamWParams, CausalSoftmaxParams, NormParams, SdpaParams, SoftmaxBwdParams,
        SwiGluParams,
    },
};

const CPU_FUSED_PAR_ELEMS: usize = 65_536;

#[inline(always)]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (&x, &y) in a.iter().zip(b) {
        acc = x.mul_add(y, acc);
    }
    acc
}

fn cpu_adamw_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AdamWParams = args.bytes_as(4)?;
    let n = p.count as usize;
    let grad = args.buffer_slice::<f32>(1, n)?;
    let param = args.buffer_mut_slice::<f32>(0, n)?;
    let m = args.buffer_mut_slice::<f32>(2, n)?;
    let v = args.buffer_mut_slice::<f32>(3, n)?;

    let run_chunk = |pc: &mut [f32], gc: &[f32], mc: &mut [f32], vc: &mut [f32]| {
        for (((pv, &gv), mv), vv) in pc.iter_mut().zip(gc).zip(mc.iter_mut()).zip(vc.iter_mut()) {
            let mi = p.beta1.mul_add(*mv, p.one_minus_beta1 * gv);
            let vi = p.beta2.mul_add(*vv, p.one_minus_beta2 * gv * gv);
            *mv = mi;
            *vv = vi;
            let denom = (vi * p.inv_bc2).sqrt() + p.eps;
            *pv = (*pv).mul_add(p.decay_factor, -p.step_size * (mi / denom));
        }
    };

    if n < CPU_FUSED_PAR_ELEMS {
        run_chunk(param, grad, m, v);
    } else {
        par_install(|| {
            param
                .par_chunks_mut(16_384)
                .zip(grad.par_chunks(16_384))
                .zip(m.par_chunks_mut(16_384))
                .zip(v.par_chunks_mut(16_384))
                .for_each(|(((pc, gc), mc), vc)| run_chunk(pc, gc, mc, vc));
        });
    }
    Ok(())
}

fn cpu_rms_norm_fwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: NormParams = args.bytes_as(4)?;
    let rows = p.rows as usize;
    let cols = p.cols as usize;
    let has_w = (p.flags & 1) != 0;
    let x = args.buffer_slice::<f32>(0, rows * cols)?;
    let w = if has_w {
        args.buffer_slice::<f32>(1, cols)?
    } else {
        &[]
    };
    let y = args.buffer_mut_slice::<f32>(2, rows * cols)?;
    let rstd_out = args.buffer_mut_slice::<f32>(3, rows)?;
    let inv_cols = 1.0_f32 / (cols as f32);

    let run_row = |(yr, (xr, rstd_slot)): (&mut [f32], (&[f32], &mut f32))| {
        let ss = dot_slice(xr, xr);
        let rstd = 1.0 / (ss * inv_cols + p.eps).sqrt();
        *rstd_slot = rstd;
        if has_w {
            for ((yo, &xi), &wi) in yr.iter_mut().zip(xr).zip(w) {
                *yo = xi * rstd * wi;
            }
        } else {
            for (yo, &xi) in yr.iter_mut().zip(xr) {
                *yo = xi * rstd;
            }
        }
    };

    if rows * cols < CPU_FUSED_PAR_ELEMS {
        y.chunks_mut(cols)
            .zip(x.chunks(cols).zip(rstd_out.iter_mut()))
            .for_each(run_row);
    } else {
        par_install(|| {
            y.par_chunks_mut(cols)
                .with_min_len((16_384 / cols.max(1)).max(8))
                .zip(x.par_chunks(cols).zip(rstd_out.par_iter_mut()))
                .for_each(run_row);
        });
    }
    Ok(())
}

fn cpu_rms_norm_bwd_dx_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: NormParams = args.bytes_as(5)?;
    let rows = p.rows as usize;
    let cols = p.cols as usize;
    let has_w = (p.flags & 1) != 0;
    let dy = args.buffer_slice::<f32>(0, rows * cols)?;
    let x = args.buffer_slice::<f32>(1, rows * cols)?;
    let w = if has_w {
        args.buffer_slice::<f32>(2, cols)?
    } else {
        &[]
    };
    let rstd_in = args.buffer_slice::<f32>(3, rows)?;
    let dx = args.buffer_mut_slice::<f32>(4, rows * cols)?;
    let inv_cols = 1.0_f32 / (cols as f32);

    let run_row = |(r, dxr): (usize, &mut [f32])| {
        let base = r * cols;
        let dyr = &dy[base..base + cols];
        let xr = &x[base..base + cols];
        let rstd = rstd_in[r];
        let mut dot = 0.0_f32;
        if has_w {
            for ((&g, &xi), &wi) in dyr.iter().zip(xr).zip(w) {
                dot = (g * wi).mul_add(xi, dot);
            }
            let c = dot * inv_cols * rstd * rstd;
            for (((dxi, &g), &xi), &wi) in dxr.iter_mut().zip(dyr).zip(xr).zip(w) {
                *dxi = rstd * (-xi).mul_add(c, g * wi);
            }
        } else {
            dot = dot_slice(dyr, xr);
            let c = dot * inv_cols * rstd * rstd;
            for ((dxi, &g), &xi) in dxr.iter_mut().zip(dyr).zip(xr) {
                *dxi = rstd * (-xi).mul_add(c, g);
            }
        }
    };

    if rows * cols < CPU_FUSED_PAR_ELEMS {
        dx.chunks_mut(cols).enumerate().for_each(run_row);
    } else {
        par_install(|| {
            dx.par_chunks_mut(cols)
                .with_min_len((16_384 / cols.max(1)).max(8))
                .enumerate()
                .for_each(run_row);
        });
    }
    Ok(())
}

fn cpu_rms_norm_bwd_dw_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: NormParams = args.bytes_as(4)?;
    let rows = p.rows as usize;
    let cols = p.cols as usize;
    let dy = args.buffer_slice::<f32>(0, rows * cols)?;
    let x = args.buffer_slice::<f32>(1, rows * cols)?;
    let rstd_in = args.buffer_slice::<f32>(2, rows)?;
    let dw = args.buffer_mut_slice::<f32>(3, cols)?;

    if rows * cols < 65_536 {
        dw.fill(0.0);
        for (r, &rstd) in rstd_in.iter().enumerate() {
            let base = r * cols;
            let dyr = &dy[base..base + cols];
            let xr = &x[base..base + cols];
            for ((acc, &g), &xi) in dw.iter_mut().zip(dyr).zip(xr) {
                *acc = (g * xi).mul_add(rstd, *acc);
            }
        }
    } else {
        let reduced = par_install(|| {
            (0..rows)
                .into_par_iter()
                .fold(
                    || vec![0.0_f32; cols],
                    |mut acc, r| {
                        let rstd = rstd_in[r];
                        let base = r * cols;
                        let dyr = &dy[base..base + cols];
                        let xr = &x[base..base + cols];
                        for ((a, &g), &xi) in acc.iter_mut().zip(dyr).zip(xr) {
                            *a = (g * xi).mul_add(rstd, *a);
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0_f32; cols],
                    |mut a, b| {
                        for (av, bv) in a.iter_mut().zip(b) {
                            *av += bv;
                        }
                        a
                    },
                )
        });
        dw.copy_from_slice(&reduced);
    }
    Ok(())
}

fn cpu_layer_norm_fwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: NormParams = args.bytes_as(6)?;
    let rows = p.rows as usize;
    let cols = p.cols as usize;
    let has_w = (p.flags & 1) != 0;
    let has_b = (p.flags & 2) != 0;
    let x = args.buffer_slice::<f32>(0, rows * cols)?;
    let w = if has_w {
        args.buffer_slice::<f32>(1, cols)?
    } else {
        &[]
    };
    let b = if has_b {
        args.buffer_slice::<f32>(2, cols)?
    } else {
        &[]
    };
    let y = args.buffer_mut_slice::<f32>(3, rows * cols)?;
    let mean_out = args.buffer_mut_slice::<f32>(4, rows)?;
    let rstd_out = args.buffer_mut_slice::<f32>(5, rows)?;
    let inv_cols = 1.0_f32 / (cols as f32);

    let run_row = |(r, ((yr, m_slot), r_slot)): (usize, ((&mut [f32], &mut f32), &mut f32))| {
        let xr = &x[r * cols..(r + 1) * cols];
        let mean = xr.iter().copied().sum::<f32>() * inv_cols;
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_cols;
        let rstd = 1.0 / (var + p.eps).sqrt();
        *m_slot = mean;
        *r_slot = rstd;
        match (has_w, has_b) {
            (true, true) => {
                for (((yo, &xi), &wi), &bi) in yr.iter_mut().zip(xr).zip(w).zip(b) {
                    *yo = ((xi - mean) * rstd).mul_add(wi, bi);
                }
            }
            (true, false) => {
                for ((yo, &xi), &wi) in yr.iter_mut().zip(xr).zip(w) {
                    *yo = (xi - mean) * rstd * wi;
                }
            }
            (false, true) => {
                for ((yo, &xi), &bi) in yr.iter_mut().zip(xr).zip(b) {
                    *yo = (xi - mean).mul_add(rstd, bi);
                }
            }
            (false, false) => {
                for (yo, &xi) in yr.iter_mut().zip(xr) {
                    *yo = (xi - mean) * rstd;
                }
            }
        }
    };

    if rows * cols < CPU_FUSED_PAR_ELEMS {
        y.chunks_mut(cols)
            .zip(mean_out.iter_mut())
            .zip(rstd_out.iter_mut())
            .enumerate()
            .for_each(run_row);
    } else {
        par_install(|| {
            y.par_chunks_mut(cols)
                .with_min_len((16_384 / cols.max(1)).max(8))
                .zip(mean_out.par_iter_mut())
                .zip(rstd_out.par_iter_mut())
                .enumerate()
                .for_each(run_row);
        });
    }
    Ok(())
}

fn cpu_layer_norm_bwd_dx_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: NormParams = args.bytes_as(6)?;
    let rows = p.rows as usize;
    let cols = p.cols as usize;
    let has_w = (p.flags & 1) != 0;
    let dy = args.buffer_slice::<f32>(0, rows * cols)?;
    let x = args.buffer_slice::<f32>(1, rows * cols)?;
    let w = if has_w {
        args.buffer_slice::<f32>(2, cols)?
    } else {
        &[]
    };
    let mean_in = args.buffer_slice::<f32>(3, rows)?;
    let rstd_in = args.buffer_slice::<f32>(4, rows)?;
    let dx = args.buffer_mut_slice::<f32>(5, rows * cols)?;
    let inv_cols = 1.0_f32 / (cols as f32);

    let run_row = |(r, dxr): (usize, &mut [f32])| {
        let base = r * cols;
        let dyr = &dy[base..base + cols];
        let xr = &x[base..base + cols];
        let mean = mean_in[r];
        let rstd = rstd_in[r];
        let mut a1 = 0.0_f32;
        let mut a2 = 0.0_f32;
        if has_w {
            for ((&g, &xi), &wi) in dyr.iter().zip(xr).zip(w) {
                let gw = g * wi;
                let xh = (xi - mean) * rstd;
                a1 += gw;
                a2 = gw.mul_add(xh, a2);
            }
            let c1 = a1 * inv_cols;
            let c2 = a2 * inv_cols;
            for (((dxi, &g), &xi), &wi) in dxr.iter_mut().zip(dyr).zip(xr).zip(w) {
                let xh = (xi - mean) * rstd;
                *dxi = rstd * (g * wi - c1 - xh * c2);
            }
        } else {
            for (&g, &xi) in dyr.iter().zip(xr) {
                let xh = (xi - mean) * rstd;
                a1 += g;
                a2 = g.mul_add(xh, a2);
            }
            let c1 = a1 * inv_cols;
            let c2 = a2 * inv_cols;
            for ((dxi, &g), &xi) in dxr.iter_mut().zip(dyr).zip(xr) {
                let xh = (xi - mean) * rstd;
                *dxi = rstd * (g - c1 - xh * c2);
            }
        }
    };

    if rows * cols < CPU_FUSED_PAR_ELEMS {
        dx.chunks_mut(cols).enumerate().for_each(run_row);
    } else {
        par_install(|| {
            dx.par_chunks_mut(cols)
                .with_min_len((16_384 / cols.max(1)).max(8))
                .enumerate()
                .for_each(run_row);
        });
    }
    Ok(())
}

fn cpu_layer_norm_bwd_dw_db_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: NormParams = args.bytes_as(6)?;
    let rows = p.rows as usize;
    let cols = p.cols as usize;
    let has_w = (p.flags & 1) != 0;
    let has_b = (p.flags & 2) != 0;
    let dy = args.buffer_slice::<f32>(0, rows * cols)?;
    let x = args.buffer_slice::<f32>(1, rows * cols)?;
    let mean_in = args.buffer_slice::<f32>(2, rows)?;
    let rstd_in = args.buffer_slice::<f32>(3, rows)?;
    let dw = if has_w {
        let s = args.buffer_mut_slice::<f32>(4, cols)?;
        s.fill(0.0);
        s
    } else {
        &mut []
    };
    let db = if has_b {
        let s = args.buffer_mut_slice::<f32>(5, cols)?;
        s.fill(0.0);
        s
    } else {
        &mut []
    };

    if rows * cols < 65_536 {
        for r in 0..rows {
            let base = r * cols;
            let dyr = &dy[base..base + cols];
            let xr = &x[base..base + cols];
            let mean = mean_in[r];
            let rstd = rstd_in[r];
            if has_w {
                for ((acc, &g), &xi) in dw.iter_mut().zip(dyr).zip(xr) {
                    *acc = g.mul_add((xi - mean) * rstd, *acc);
                }
            }
            if has_b {
                for (acc, &g) in db.iter_mut().zip(dyr) {
                    *acc += g;
                }
            }
        }
    } else {
        let (rw_vec, rb_vec) = par_install(|| {
            (0..rows)
                .into_par_iter()
                .fold(
                    || {
                        (
                            if has_w {
                                vec![0.0_f32; cols]
                            } else {
                                Vec::new()
                            },
                            if has_b {
                                vec![0.0_f32; cols]
                            } else {
                                Vec::new()
                            },
                        )
                    },
                    |(mut aw, mut ab), r| {
                        let base = r * cols;
                        let dyr = &dy[base..base + cols];
                        let xr = &x[base..base + cols];
                        let mean = mean_in[r];
                        let rstd = rstd_in[r];
                        if has_w {
                            for ((acc, &g), &xi) in aw.iter_mut().zip(dyr).zip(xr) {
                                *acc = g.mul_add((xi - mean) * rstd, *acc);
                            }
                        }
                        if has_b {
                            for (acc, &g) in ab.iter_mut().zip(dyr) {
                                *acc += g;
                            }
                        }
                        (aw, ab)
                    },
                )
                .reduce(
                    || {
                        (
                            if has_w {
                                vec![0.0_f32; cols]
                            } else {
                                Vec::new()
                            },
                            if has_b {
                                vec![0.0_f32; cols]
                            } else {
                                Vec::new()
                            },
                        )
                    },
                    |(mut aw1, mut ab1), (aw2, ab2)| {
                        for (a, b) in aw1.iter_mut().zip(aw2) {
                            *a += b;
                        }
                        for (a, b) in ab1.iter_mut().zip(ab2) {
                            *a += b;
                        }
                        (aw1, ab1)
                    },
                )
        });
        if has_w {
            dw.copy_from_slice(&rw_vec);
        }
        if has_b {
            db.copy_from_slice(&rb_vec);
        }
    }
    Ok(())
}

fn cpu_swiglu_fwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SwiGluParams = args.bytes_as(3)?;
    let n = p.count as usize;
    let gate = args.buffer_slice::<f32>(0, n)?;
    let up = args.buffer_slice::<f32>(1, n)?;
    let out = args.buffer_mut_slice::<f32>(2, n)?;

    let run = |oc: &mut [f32], gc: &[f32], uc: &[f32]| {
        for ((o, &g), &u) in oc.iter_mut().zip(gc).zip(uc) {
            let sig = 1.0 / (1.0 + fast_exp_f32(-g));
            *o = (g * sig) * u;
        }
    };
    if n < CPU_FUSED_PAR_ELEMS {
        run(out, gate, up);
    } else {
        par_install(|| {
            out.par_chunks_mut(16_384)
                .zip(gate.par_chunks(16_384).zip(up.par_chunks(16_384)))
                .for_each(|(oc, (gc, uc))| run(oc, gc, uc));
        });
    }
    Ok(())
}

fn cpu_swiglu_bwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SwiGluParams = args.bytes_as(5)?;
    let n = p.count as usize;
    let dy = args.buffer_slice::<f32>(0, n)?;
    let gate = args.buffer_slice::<f32>(1, n)?;
    let up = args.buffer_slice::<f32>(2, n)?;
    let dgate = args.buffer_mut_slice::<f32>(3, n)?;
    let dup = args.buffer_mut_slice::<f32>(4, n)?;

    let run = |dgc: &mut [f32], duc: &mut [f32], dyc: &[f32], gc: &[f32], uc: &[f32]| {
        for ((((dg, du), &d), &g), &u) in
            dgc.iter_mut().zip(duc.iter_mut()).zip(dyc).zip(gc).zip(uc)
        {
            let sig = 1.0 / (1.0 + fast_exp_f32(-g));
            let silu_g = g * sig;
            *du = d * silu_g;
            *dg = d * u * sig * g.mul_add(1.0 - sig, 1.0);
        }
    };
    if n < CPU_FUSED_PAR_ELEMS {
        run(dgate, dup, dy, gate, up);
    } else {
        par_install(|| {
            dgate
                .par_chunks_mut(16_384)
                .zip(dup.par_chunks_mut(16_384))
                .zip(dy.par_chunks(16_384))
                .zip(gate.par_chunks(16_384))
                .zip(up.par_chunks(16_384))
                .for_each(|((((dgc, duc), dyc), gc), uc)| run(dgc, duc, dyc, gc, uc));
        });
    }
    Ok(())
}

fn cpu_sdpa_fwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SdpaParams = args.bytes_as(5)?;
    let (b, h_q, h_kv, s_q, s_kv, d) = (
        p.batch as usize,
        p.h_q as usize,
        p.h_kv as usize,
        p.s_q as usize,
        p.s_kv as usize,
        p.d as usize,
    );
    let is_causal = p.is_causal != 0;
    let rep = h_q / h_kv;
    let q = args.buffer_slice::<f32>(0, b * h_q * s_q * d)?;
    let k = args.buffer_slice::<f32>(1, b * h_kv * s_kv * d)?;
    let v = args.buffer_slice::<f32>(2, b * h_kv * s_kv * d)?;
    let o = args.buffer_mut_slice::<f32>(3, b * h_q * s_q * d)?;
    let lse = args.buffer_mut_slice::<f32>(4, b * h_q * s_q)?;

    o.par_chunks_mut(s_q * d)
        .zip(lse.par_chunks_mut(s_q))
        .enumerate()
        .for_each(|(bh_q, (o_head, lse_head))| {
            let bi = bh_q / h_q;
            let hq = bh_q % h_q;
            let bh_kv = bi * h_kv + (hq / rep);
            let q_head = &q[bh_q * s_q * d..(bh_q + 1) * s_q * d];
            let k_head = &k[bh_kv * s_kv * d..(bh_kv + 1) * s_kv * d];
            let v_head = &v[bh_kv * s_kv * d..(bh_kv + 1) * s_kv * d];
            let mut scores = vec![0.0_f32; s_kv];

            for qi in 0..s_q {
                let q_row = &q_head[qi * d..(qi + 1) * d];
                let o_row = &mut o_head[qi * d..(qi + 1) * d];
                let kv_len = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
                if kv_len == 0 {
                    o_row.fill(0.0);
                    lse_head[qi] = f32::NEG_INFINITY;
                    continue;
                }
                let mut m_i = f32::NEG_INFINITY;
                for kj in 0..kv_len {
                    let k_row = &k_head[kj * d..(kj + 1) * d];
                    let sc = dot_slice(q_row, k_row) * p.scale;
                    scores[kj] = sc;
                    if sc > m_i {
                        m_i = sc;
                    }
                }
                let mut l_i = 0.0_f32;
                for sc in &mut scores[..kv_len] {
                    let e = fast_exp_f32(*sc - m_i);
                    *sc = e;
                    l_i += e;
                }
                lse_head[qi] = m_i + l_i.ln();
                let inv_l = 1.0 / l_i;
                o_row.fill(0.0);
                for (kj, &prob_raw) in scores[..kv_len].iter().enumerate() {
                    let w = prob_raw * inv_l;
                    let v_row = &v_head[kj * d..(kj + 1) * d];
                    for (ov, &vv) in o_row.iter_mut().zip(v_row) {
                        *ov = w.mul_add(vv, *ov);
                    }
                }
            }
        });
    Ok(())
}

fn cpu_sdpa_bwd_dq_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SdpaParams = args.bytes_as(8)?;
    let (b, h_q, h_kv, s_q, s_kv, d) = (
        p.batch as usize,
        p.h_q as usize,
        p.h_kv as usize,
        p.s_q as usize,
        p.s_kv as usize,
        p.d as usize,
    );
    let is_causal = p.is_causal != 0;
    let rep = h_q / h_kv;
    let q = args.buffer_slice::<f32>(0, b * h_q * s_q * d)?;
    let k = args.buffer_slice::<f32>(1, b * h_kv * s_kv * d)?;
    let v = args.buffer_slice::<f32>(2, b * h_kv * s_kv * d)?;
    let o = args.buffer_slice::<f32>(3, b * h_q * s_q * d)?;
    let d_o = args.buffer_slice::<f32>(4, b * h_q * s_q * d)?;
    let lse = args.buffer_slice::<f32>(5, b * h_q * s_q)?;
    let dq = args.buffer_mut_slice::<f32>(6, b * h_q * s_q * d)?;
    let delta_out = args.buffer_mut_slice::<f32>(7, b * h_q * s_q)?;

    dq.par_chunks_mut(s_q * d)
        .zip(delta_out.par_chunks_mut(s_q))
        .enumerate()
        .for_each(|(bh_q, (dq_head, delta_head))| {
            let bi = bh_q / h_q;
            let hq = bh_q % h_q;
            let bh_kv = bi * h_kv + (hq / rep);
            let q_head = &q[bh_q * s_q * d..(bh_q + 1) * s_q * d];
            let o_head = &o[bh_q * s_q * d..(bh_q + 1) * s_q * d];
            let do_head = &d_o[bh_q * s_q * d..(bh_q + 1) * s_q * d];
            let lse_head = &lse[bh_q * s_q..(bh_q + 1) * s_q];
            let k_head = &k[bh_kv * s_kv * d..(bh_kv + 1) * s_kv * d];
            let v_head = &v[bh_kv * s_kv * d..(bh_kv + 1) * s_kv * d];

            for qi in 0..s_q {
                let q_row = &q_head[qi * d..(qi + 1) * d];
                let o_row = &o_head[qi * d..(qi + 1) * d];
                let do_row = &do_head[qi * d..(qi + 1) * d];
                let dq_row = &mut dq_head[qi * d..(qi + 1) * d];
                dq_row.fill(0.0);
                let di = dot_slice(do_row, o_row);
                delta_head[qi] = di;
                let lse_i = lse_head[qi];
                let kv_len = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
                for kj in 0..kv_len {
                    let k_row = &k_head[kj * d..(kj + 1) * d];
                    let v_row = &v_head[kj * d..(kj + 1) * d];
                    let score = dot_slice(q_row, k_row) * p.scale;
                    let p_ij = fast_exp_f32(score - lse_i);
                    let dp_ij = dot_slice(do_row, v_row);
                    let ds_ij = p_ij * (dp_ij - di) * p.scale;
                    for (dqv, &kv) in dq_row.iter_mut().zip(k_row) {
                        *dqv = ds_ij.mul_add(kv, *dqv);
                    }
                }
            }
        });
    Ok(())
}

fn cpu_sdpa_bwd_dkv_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SdpaParams = args.bytes_as(8)?;
    let (b, h_q, h_kv, s_q, s_kv, d) = (
        p.batch as usize,
        p.h_q as usize,
        p.h_kv as usize,
        p.s_q as usize,
        p.s_kv as usize,
        p.d as usize,
    );
    let is_causal = p.is_causal != 0;
    let rep = h_q / h_kv;
    let q = args.buffer_slice::<f32>(0, b * h_q * s_q * d)?;
    let k = args.buffer_slice::<f32>(1, b * h_kv * s_kv * d)?;
    let v = args.buffer_slice::<f32>(2, b * h_kv * s_kv * d)?;
    let d_o = args.buffer_slice::<f32>(3, b * h_q * s_q * d)?;
    let lse = args.buffer_slice::<f32>(4, b * h_q * s_q)?;
    let delta = args.buffer_slice::<f32>(5, b * h_q * s_q)?;
    let dk = args.buffer_mut_slice::<f32>(6, b * h_kv * s_kv * d)?;
    let dv = args.buffer_mut_slice::<f32>(7, b * h_kv * s_kv * d)?;

    dk.par_chunks_mut(s_kv * d)
        .zip(dv.par_chunks_mut(s_kv * d))
        .enumerate()
        .for_each(|(bh_kv, (dk_head, dv_head))| {
            let bi = bh_kv / h_kv;
            let hkv = bh_kv % h_kv;
            let k_head = &k[bh_kv * s_kv * d..(bh_kv + 1) * s_kv * d];
            let v_head = &v[bh_kv * s_kv * d..(bh_kv + 1) * s_kv * d];
            dk_head.fill(0.0);
            dv_head.fill(0.0);

            for r in 0..rep {
                let bh_q = bi * h_q + hkv * rep + r;
                let q_head = &q[bh_q * s_q * d..(bh_q + 1) * s_q * d];
                let do_head = &d_o[bh_q * s_q * d..(bh_q + 1) * s_q * d];
                let lse_head = &lse[bh_q * s_q..(bh_q + 1) * s_q];
                let delta_head = &delta[bh_q * s_q..(bh_q + 1) * s_q];

                for qi in 0..s_q {
                    let q_row = &q_head[qi * d..(qi + 1) * d];
                    let do_row = &do_head[qi * d..(qi + 1) * d];
                    let lse_i = lse_head[qi];
                    let di = delta_head[qi];
                    let kv_len = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
                    for kj in 0..kv_len {
                        let k_row = &k_head[kj * d..(kj + 1) * d];
                        let v_row = &v_head[kj * d..(kj + 1) * d];
                        let score = dot_slice(q_row, k_row) * p.scale;
                        let p_ij = fast_exp_f32(score - lse_i);
                        let dp_ij = dot_slice(do_row, v_row);
                        let ds_ij = p_ij * (dp_ij - di) * p.scale;
                        let dk_row = &mut dk_head[kj * d..(kj + 1) * d];
                        let dv_row = &mut dv_head[kj * d..(kj + 1) * d];
                        for (dkv, &qv) in dk_row.iter_mut().zip(q_row) {
                            *dkv = ds_ij.mul_add(qv, *dkv);
                        }
                        for (dvv, &dov) in dv_row.iter_mut().zip(do_row) {
                            *dvv = p_ij.mul_add(dov, *dvv);
                        }
                    }
                }
            }
        });
    Ok(())
}

fn cpu_causal_softmax_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: CausalSoftmaxParams = args.bytes_as(2)?;
    let (bh, s_q, s_kv) = (p.batch_heads as usize, p.s_q as usize, p.s_kv as usize);
    let is_causal = p.is_causal != 0;
    let total_rows = bh * s_q;
    let src = args.buffer_slice::<f32>(0, total_rows * s_kv)?;
    let dst = args.buffer_mut_slice::<f32>(1, total_rows * s_kv)?;

    let run_row = |(row_idx, (drow, srow)): (usize, (&mut [f32], &[f32]))| {
        let qi = row_idx % s_q;
        let valid_len = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
        if valid_len == 0 {
            drow.fill(0.0);
            return;
        }
        let mut rmax = f32::NEG_INFINITY;
        for &v in &srow[..valid_len] {
            if v > rmax {
                rmax = v;
            }
        }
        let mut sum = 0.0_f32;
        for (d, &s) in drow[..valid_len].iter_mut().zip(&srow[..valid_len]) {
            let e = fast_exp_f32(s - rmax);
            *d = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for d in &mut drow[..valid_len] {
            *d *= inv;
        }
        if valid_len < s_kv {
            drow[valid_len..].fill(0.0);
        }
    };

    if total_rows * s_kv < CPU_FUSED_PAR_ELEMS {
        dst.chunks_mut(s_kv)
            .zip(src.chunks(s_kv))
            .enumerate()
            .for_each(run_row);
    } else {
        par_install(|| {
            dst.par_chunks_mut(s_kv)
                .with_min_len((16_384 / s_kv.max(1)).max(16))
                .zip(src.par_chunks(s_kv))
                .enumerate()
                .for_each(run_row);
        });
    }
    Ok(())
}

fn cpu_softmax_bwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SoftmaxBwdParams = args.bytes_as(3)?;
    let (rows, cols) = (p.rows as usize, p.cols as usize);
    let dp = args.buffer_slice::<f32>(0, rows * cols)?;
    let probs = args.buffer_slice::<f32>(1, rows * cols)?;
    let ds = args.buffer_mut_slice::<f32>(2, rows * cols)?;
    let scale = p.scale;

    let run_row = |(dsr, (dpr, pr)): (&mut [f32], (&[f32], &[f32]))| {
        let dot = dot_slice(dpr, pr);
        for ((o, &dpv), &pv) in dsr.iter_mut().zip(dpr).zip(pr) {
            *o = pv * (dpv - dot) * scale;
        }
    };

    if rows * cols < CPU_FUSED_PAR_ELEMS {
        ds.chunks_mut(cols)
            .zip(dp.chunks(cols).zip(probs.chunks(cols)))
            .for_each(run_row);
    } else {
        par_install(|| {
            ds.par_chunks_mut(cols)
                .with_min_len((16_384 / cols.max(1)).max(16))
                .zip(dp.par_chunks(cols).zip(probs.par_chunks(cols)))
                .for_each(run_row);
        });
    }
    Ok(())
}

/// Registers all Phase 1B fused super-op CPU kernels onto a [`CpuLibraryBuilder`].
fn cpu_adaln_mod_fwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AdaLnParams = args.bytes_as(3)?;
    let (b, s, d, ms, sh_off, sc_off) = (
        p.batch as usize,
        p.seq as usize,
        p.dim as usize,
        p.mod_stride as usize,
        p.shift_off as usize,
        p.scale_off as usize,
    );
    let x = args.buffer_slice::<f32>(0, b * s * d)?;
    let mod_all = args.buffer_slice::<f32>(1, b * ms)?;
    let y = args.buffer_mut_slice::<f32>(2, b * s * d)?;

    let run = |(bi, y_b): (usize, &mut [f32])| {
        let x_b = &x[bi * s * d..(bi + 1) * s * d];
        let shift = &mod_all[bi * ms + sh_off..bi * ms + sh_off + d];
        let scale = &mod_all[bi * ms + sc_off..bi * ms + sc_off + d];
        for (yr, xr) in y_b.chunks_mut(d).zip(x_b.chunks(d)) {
            for (((yo, &xi), &sc), &sh) in yr.iter_mut().zip(xr).zip(scale).zip(shift) {
                *yo = xi.mul_add(1.0 + sc, sh);
            }
        }
    };
    if b * s * d < CPU_FUSED_PAR_ELEMS {
        y.chunks_mut(s * d).enumerate().for_each(run);
    } else {
        par_install(|| y.par_chunks_mut(s * d).enumerate().for_each(run));
    }
    Ok(())
}

fn cpu_adaln_mod_bwd_dx_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AdaLnParams = args.bytes_as(3)?;
    let (b, s, d, ms, sc_off) = (
        p.batch as usize,
        p.seq as usize,
        p.dim as usize,
        p.mod_stride as usize,
        p.scale_off as usize,
    );
    let dy = args.buffer_slice::<f32>(0, b * s * d)?;
    let mod_all = args.buffer_slice::<f32>(1, b * ms)?;
    let dx = args.buffer_mut_slice::<f32>(2, b * s * d)?;

    let run = |(bi, dx_b): (usize, &mut [f32])| {
        let dy_b = &dy[bi * s * d..(bi + 1) * s * d];
        let scale = &mod_all[bi * ms + sc_off..bi * ms + sc_off + d];
        for (dxr, dyr) in dx_b.chunks_mut(d).zip(dy_b.chunks(d)) {
            for ((dxo, &g), &sc) in dxr.iter_mut().zip(dyr).zip(scale) {
                *dxo = g * (1.0 + sc);
            }
        }
    };
    if b * s * d < CPU_FUSED_PAR_ELEMS {
        dx.chunks_mut(s * d).enumerate().for_each(run);
    } else {
        par_install(|| dx.par_chunks_mut(s * d).enumerate().for_each(run));
    }
    Ok(())
}

fn cpu_adaln_mod_bwd_dmod_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AdaLnParams = args.bytes_as(3)?;
    let (b, s, d, ms, sh_off, sc_off) = (
        p.batch as usize,
        p.seq as usize,
        p.dim as usize,
        p.mod_stride as usize,
        p.shift_off as usize,
        p.scale_off as usize,
    );
    let dy = args.buffer_slice::<f32>(0, b * s * d)?;
    let x = args.buffer_slice::<f32>(1, b * s * d)?;
    let d_mod = args.buffer_mut_slice::<f32>(2, b * ms)?;

    let run = |(bi, dm_b): (usize, &mut [f32])| {
        let dy_b = &dy[bi * s * d..(bi + 1) * s * d];
        let x_b = &x[bi * s * d..(bi + 1) * s * d];
        let mut sh_acc = vec![0.0_f32; d];
        let mut sc_acc = vec![0.0_f32; d];
        for (dyr, xr) in dy_b.chunks(d).zip(x_b.chunks(d)) {
            for (((sa, ca), &g), &xi) in sh_acc.iter_mut().zip(sc_acc.iter_mut()).zip(dyr).zip(xr) {
                *sa += g;
                *ca = g.mul_add(xi, *ca);
            }
        }
        dm_b[sh_off..sh_off + d].copy_from_slice(&sh_acc);
        dm_b[sc_off..sc_off + d].copy_from_slice(&sc_acc);
    };
    if b * s * d < CPU_FUSED_PAR_ELEMS {
        d_mod.chunks_mut(ms).enumerate().for_each(run);
    } else {
        par_install(|| d_mod.par_chunks_mut(ms).enumerate().for_each(run));
    }
    Ok(())
}

fn cpu_gate_add_fwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AdaLnParams = args.bytes_as(4)?;
    let (b, s, d, ms, g_off) = (
        p.batch as usize,
        p.seq as usize,
        p.dim as usize,
        p.mod_stride as usize,
        p.shift_off as usize,
    );
    let res = args.buffer_slice::<f32>(0, b * s * d)?;
    let x = args.buffer_slice::<f32>(1, b * s * d)?;
    let mod_all = args.buffer_slice::<f32>(2, b * ms)?;
    let out = args.buffer_mut_slice::<f32>(3, b * s * d)?;

    let run = |(bi, out_b): (usize, &mut [f32])| {
        let res_b = &res[bi * s * d..(bi + 1) * s * d];
        let x_b = &x[bi * s * d..(bi + 1) * s * d];
        let gate = &mod_all[bi * ms + g_off..bi * ms + g_off + d];
        for ((or, rr), xr) in out_b.chunks_mut(d).zip(res_b.chunks(d)).zip(x_b.chunks(d)) {
            for (((o, &rv), &xv), &gv) in or.iter_mut().zip(rr).zip(xr).zip(gate) {
                *o = xv.mul_add(gv, rv);
            }
        }
    };
    if b * s * d < CPU_FUSED_PAR_ELEMS {
        out.chunks_mut(s * d).enumerate().for_each(run);
    } else {
        par_install(|| out.par_chunks_mut(s * d).enumerate().for_each(run));
    }
    Ok(())
}

fn cpu_gate_add_bwd_dx_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AdaLnParams = args.bytes_as(3)?;
    let (b, s, d, ms, g_off) = (
        p.batch as usize,
        p.seq as usize,
        p.dim as usize,
        p.mod_stride as usize,
        p.shift_off as usize,
    );
    let dy = args.buffer_slice::<f32>(0, b * s * d)?;
    let mod_all = args.buffer_slice::<f32>(1, b * ms)?;
    let dx = args.buffer_mut_slice::<f32>(2, b * s * d)?;

    let run = |(bi, dx_b): (usize, &mut [f32])| {
        let dy_b = &dy[bi * s * d..(bi + 1) * s * d];
        let gate = &mod_all[bi * ms + g_off..bi * ms + g_off + d];
        for (dxr, dyr) in dx_b.chunks_mut(d).zip(dy_b.chunks(d)) {
            for ((dxo, &g), &gv) in dxr.iter_mut().zip(dyr).zip(gate) {
                *dxo = g * gv;
            }
        }
    };
    if b * s * d < CPU_FUSED_PAR_ELEMS {
        dx.chunks_mut(s * d).enumerate().for_each(run);
    } else {
        par_install(|| dx.par_chunks_mut(s * d).enumerate().for_each(run));
    }
    Ok(())
}

fn cpu_gate_add_bwd_dmod_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: AdaLnParams = args.bytes_as(3)?;
    let (b, s, d, ms, g_off) = (
        p.batch as usize,
        p.seq as usize,
        p.dim as usize,
        p.mod_stride as usize,
        p.shift_off as usize,
    );
    let dy = args.buffer_slice::<f32>(0, b * s * d)?;
    let x = args.buffer_slice::<f32>(1, b * s * d)?;
    let d_mod = args.buffer_mut_slice::<f32>(2, b * ms)?;

    let run = |(bi, dm_b): (usize, &mut [f32])| {
        let dy_b = &dy[bi * s * d..(bi + 1) * s * d];
        let x_b = &x[bi * s * d..(bi + 1) * s * d];
        let dst = &mut dm_b[g_off..g_off + d];
        dst.fill(0.0);
        for (dyr, xr) in dy_b.chunks(d).zip(x_b.chunks(d)) {
            for ((a, &g), &xi) in dst.iter_mut().zip(dyr).zip(xr) {
                *a = g.mul_add(xi, *a);
            }
        }
    };
    if b * s * d < CPU_FUSED_PAR_ELEMS {
        d_mod.chunks_mut(ms).enumerate().for_each(run);
    } else {
        par_install(|| d_mod.par_chunks_mut(ms).enumerate().for_each(run));
    }
    Ok(())
}

fn cpu_sdpa_bshd_fwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SdpaParams = args.bytes_as(5)?;
    let (b, h_q, h_kv, s_q, s_kv, d) = (
        p.batch as usize,
        p.h_q as usize,
        p.h_kv as usize,
        p.s_q as usize,
        p.s_kv as usize,
        p.d as usize,
    );
    let q = args.buffer_slice::<f32>(0, b * s_q * h_q * d)?;
    let k = args.buffer_slice::<f32>(1, b * s_kv * h_kv * d)?;
    let v = args.buffer_slice::<f32>(2, b * s_kv * h_kv * d)?;
    let o = args.buffer_mut_slice::<f32>(3, b * s_q * h_q * d)?;
    let lse = args.buffer_mut_slice::<f32>(4, b * h_q * s_q)?;
    sdpa_bshd_fwd_f32(
        q,
        k,
        v,
        o,
        lse,
        b,
        h_q,
        h_kv,
        s_q,
        s_kv,
        d,
        p.is_causal != 0,
        p.scale,
    );
    Ok(())
}

fn cpu_sdpa_bshd_bwd_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SdpaParams = args.bytes_as(9)?;
    let (b, h, s_q, s_kv, d) = (
        p.batch as usize,
        p.h_q as usize,
        p.s_q as usize,
        p.s_kv as usize,
        p.d as usize,
    );
    let q = args.buffer_slice::<f32>(0, b * s_q * h * d)?;
    let k = args.buffer_slice::<f32>(1, b * s_kv * h * d)?;
    let v = args.buffer_slice::<f32>(2, b * s_kv * h * d)?;
    let o = args.buffer_slice::<f32>(3, b * s_q * h * d)?;
    let d_o = args.buffer_slice::<f32>(4, b * s_q * h * d)?;
    let lse = args.buffer_slice::<f32>(5, b * h * s_q)?;
    let dq = args.buffer_mut_slice::<f32>(6, b * s_q * h * d)?;
    let dk = args.buffer_mut_slice::<f32>(7, b * s_kv * h * d)?;
    let dv = args.buffer_mut_slice::<f32>(8, b * s_kv * h * d)?;
    sdpa_bshd_bwd_f32(
        q,
        k,
        v,
        o,
        d_o,
        lse,
        dq,
        dk,
        dv,
        b,
        h,
        s_q,
        s_kv,
        d,
        p.is_causal != 0,
        p.scale,
    );
    Ok(())
}

pub(crate) fn register_cpu_fused_kernels(b: &mut CpuLibraryBuilder) {
    b.register("prim_adamw_f32", cpu_adamw_f32)
        .register("prim_rms_norm_fwd_f32", cpu_rms_norm_fwd_f32)
        .register("prim_rms_norm_bwd_dx_f32", cpu_rms_norm_bwd_dx_f32)
        .register("prim_rms_norm_bwd_dw_f32", cpu_rms_norm_bwd_dw_f32)
        .register("prim_layer_norm_fwd_f32", cpu_layer_norm_fwd_f32)
        .register("prim_layer_norm_bwd_dx_f32", cpu_layer_norm_bwd_dx_f32)
        .register(
            "prim_layer_norm_bwd_dw_db_f32",
            cpu_layer_norm_bwd_dw_db_f32,
        )
        .register("prim_swiglu_fwd_f32", cpu_swiglu_fwd_f32)
        .register("prim_swiglu_bwd_f32", cpu_swiglu_bwd_f32)
        .register("prim_sdpa_fwd_f32", cpu_sdpa_fwd_f32)
        .register("prim_sdpa_bwd_dq_f32", cpu_sdpa_bwd_dq_f32)
        .register("prim_sdpa_bwd_dkv_f32", cpu_sdpa_bwd_dkv_f32)
        .register("prim_sdpa_bshd_fwd_f32", cpu_sdpa_bshd_fwd_f32)
        .register("prim_sdpa_bshd_bwd_f32", cpu_sdpa_bshd_bwd_f32)
        .register("prim_causal_softmax_f32", cpu_causal_softmax_f32)
        .register("prim_softmax_bwd_f32", cpu_softmax_bwd_f32)
        .register("prim_adaln_mod_fwd_f32", cpu_adaln_mod_fwd_f32)
        .register("prim_adaln_mod_bwd_dx_f32", cpu_adaln_mod_bwd_dx_f32)
        .register("prim_adaln_mod_bwd_dmod_f32", cpu_adaln_mod_bwd_dmod_f32)
        .register("prim_gate_add_fwd_f32", cpu_gate_add_fwd_f32)
        .register("prim_gate_add_bwd_dx_f32", cpu_gate_add_bwd_dx_f32)
        .register("prim_gate_add_bwd_dmod_f32", cpu_gate_add_bwd_dmod_f32);
    register_cpu_rope_conv_kernels(b);
}
