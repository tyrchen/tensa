//! CPU reference & Rayon-parallel implementations of [`crate::SharedSeqBlockOps`] kernels
//! (`# ![forbid(unsafe_code)]`, bit-faithful with `seq_block.metal` and `seq_block.cu`).
#![forbid(unsafe_code)]

use rayon::prelude::*;
use tensa_cpu::CpuLibraryBuilder;

use crate::seq_block::{BiasNormParams, DepthwiseConv1dParams, RelPosSdpaParams, SwooshParams};

#[inline]
fn softplus_stable(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn chunk_k_range(i: usize, t: usize, chunk_size: usize, left_chunks: usize) -> (usize, usize) {
    if chunk_size == 0 {
        return (0, t);
    }
    let q_chunk = i / chunk_size;
    let j_hi = ((q_chunk + 1) * chunk_size).min(t);
    let j_lo = if left_chunks == 0 {
        0
    } else {
        q_chunk.saturating_sub(left_chunks) * chunk_size
    };
    (j_lo, j_hi)
}

#[inline]
fn chunk_q_range(j: usize, t: usize, chunk_size: usize, left_chunks: usize) -> (usize, usize) {
    if chunk_size == 0 {
        return (0, t);
    }
    let k_chunk = j / chunk_size;
    let i_lo = k_chunk * chunk_size;
    let i_hi = if left_chunks == 0 {
        t
    } else {
        ((k_chunk + left_chunks + 1) * chunk_size).min(t)
    };
    (i_lo, i_hi)
}

/// Registers all `seq_block` CPU kernels into `b`.
pub(crate) fn register_seq_block_kernels(b: &mut CpuLibraryBuilder) {
    b.register("seq_dwconv1d_fwd_f32", |args| {
        let p: DepthwiseConv1dParams = args.bytes_as(4)?;
        let (bs, t, c, k) = (
            p.batch as usize,
            p.seq_len as usize,
            p.channels as usize,
            p.kernel_size as usize,
        );
        let lp = p.left_pad as isize;
        let x = args.buffer_slice::<f32>(0, bs * t * c)?;
        let w = args.buffer_slice::<f32>(1, c * k)?;
        let bias = if p.has_bias != 0 {
            Some(args.buffer_slice::<f32>(2, c)?)
        } else {
            None
        };
        let y = args.buffer_mut_slice::<f32>(3, bs * t * c)?;

        y.par_chunks_mut(t * c).enumerate().for_each(|(bi, y_b)| {
            let x_b = &x[bi * t * c..(bi + 1) * t * c];
            for ti in 0..t {
                let dst = &mut y_b[ti * c..(ti + 1) * c];
                for ci in 0..c {
                    let mut acc = bias.map_or(0.0, |bv| bv[ci]);
                    let w_c = &w[ci * k..(ci + 1) * k];
                    for (ki, &wv) in w_c.iter().enumerate() {
                        let st = (ti as isize) + (ki as isize) - lp;
                        if st >= 0 && (st as usize) < t {
                            acc += wv * x_b[(st as usize) * c + ci];
                        }
                    }
                    dst[ci] = acc;
                }
            }
        });
        Ok(())
    });

    b.register("seq_dwconv1d_bwd_x_f32", |args| {
        let p: DepthwiseConv1dParams = args.bytes_as(3)?;
        let (bs, t, c, k) = (
            p.batch as usize,
            p.seq_len as usize,
            p.channels as usize,
            p.kernel_size as usize,
        );
        let lp = p.left_pad as isize;
        let dy = args.buffer_slice::<f32>(0, bs * t * c)?;
        let w = args.buffer_slice::<f32>(1, c * k)?;
        let dx = args.buffer_mut_slice::<f32>(2, bs * t * c)?;

        dx.par_chunks_mut(t * c).enumerate().for_each(|(bi, dx_b)| {
            let dy_b = &dy[bi * t * c..(bi + 1) * t * c];
            for ti in 0..t {
                let dst = &mut dx_b[ti * c..(ti + 1) * c];
                for ci in 0..c {
                    let mut acc = 0.0_f32;
                    let w_c = &w[ci * k..(ci + 1) * k];
                    for (ki, &wv) in w_c.iter().enumerate() {
                        let ot = (ti as isize) + lp - (ki as isize);
                        if ot >= 0 && (ot as usize) < t {
                            acc += wv * dy_b[(ot as usize) * c + ci];
                        }
                    }
                    dst[ci] = acc;
                }
            }
        });
        Ok(())
    });

    b.register("seq_dwconv1d_bwd_w_f32", |args| {
        let p: DepthwiseConv1dParams = args.bytes_as(4)?;
        let (bs, t, c, k) = (
            p.batch as usize,
            p.seq_len as usize,
            p.channels as usize,
            p.kernel_size as usize,
        );
        let lp = p.left_pad as isize;
        let dy = args.buffer_slice::<f32>(0, bs * t * c)?;
        let x = args.buffer_slice::<f32>(1, bs * t * c)?;
        let dw = args.buffer_mut_slice::<f32>(2, c * k)?;

        dw.par_chunks_mut(k).enumerate().for_each(|(ci, dw_c)| {
            for (ki, dw_slot) in dw_c.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for bi in 0..bs {
                    let dy_b = &dy[bi * t * c..(bi + 1) * t * c];
                    let x_b = &x[bi * t * c..(bi + 1) * t * c];
                    for ti in 0..t {
                        let st = (ti as isize) + (ki as isize) - lp;
                        if st >= 0 && (st as usize) < t {
                            acc += dy_b[ti * c + ci] * x_b[(st as usize) * c + ci];
                        }
                    }
                }
                *dw_slot = acc;
            }
        });
        if p.has_bias != 0 {
            let db = args.buffer_mut_slice::<f32>(3, c)?;
            db.par_iter_mut().enumerate().for_each(|(ci, dst)| {
                let mut acc = 0.0_f32;
                for bi in 0..bs {
                    let dy_b = &dy[bi * t * c..(bi + 1) * t * c];
                    for ti in 0..t {
                        acc += dy_b[ti * c + ci];
                    }
                }
                *dst = acc;
            });
        }
        Ok(())
    });

    b.register("seq_swoosh_fwd_f32", |args| {
        let p: SwooshParams = args.bytes_as(2)?;
        let n = p.count as usize;
        let x = args.buffer_slice::<f32>(0, n)?;
        let y = args.buffer_mut_slice::<f32>(1, n)?;
        y.par_iter_mut().zip(x.par_iter()).for_each(|(dst, &xv)| {
            *dst = match p.mode {
                0 => softplus_stable(xv - 1.0) - 0.08 * xv - 0.313_261_7,
                1 => softplus_stable(xv - 4.0) - 0.08 * xv - 0.035,
                _ => xv * sigmoid_f32(xv - 1.0),
            };
        });
        Ok(())
    });

    b.register("seq_swoosh_bwd_f32", |args| {
        let p: SwooshParams = args.bytes_as(3)?;
        let n = p.count as usize;
        let dy = args.buffer_slice::<f32>(0, n)?;
        let x = args.buffer_slice::<f32>(1, n)?;
        let dx = args.buffer_mut_slice::<f32>(2, n)?;
        dx.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let xv = x[i];
            let grad = match p.mode {
                0 => sigmoid_f32(xv - 1.0) - 0.08,
                1 => sigmoid_f32(xv - 4.0) - 0.08,
                _ => {
                    let s = sigmoid_f32(xv - 1.0);
                    s * (1.0 + xv * (1.0 - s))
                }
            };
            *dst = dy[i] * grad;
        });
        Ok(())
    });

    b.register("seq_bias_norm_fwd_f32", |args| {
        let p: BiasNormParams = args.bytes_as(5)?;
        let (rows, dim) = (p.rows as usize, p.dim as usize);
        let eps = p.eps.max(1e-12);
        let x = args.buffer_slice::<f32>(0, rows * dim)?;
        let bias = args.buffer_slice::<f32>(1, dim)?;
        let log_scale = args.buffer_slice::<f32>(2, 1)?[0];
        let scale = log_scale.exp();
        let y = args.buffer_mut_slice::<f32>(3, rows * dim)?;
        let inv_rms_out = args.buffer_mut_slice::<f32>(4, rows)?;

        y.par_chunks_mut(dim)
            .zip(inv_rms_out.par_iter_mut())
            .enumerate()
            .for_each(|(r, (yr, ir_dst))| {
                let xr = &x[r * dim..(r + 1) * dim];
                let mut ss = 0.0_f32;
                for d in 0..dim {
                    let diff = xr[d] - bias[d];
                    ss += diff * diff;
                }
                let inv_rms = (ss / (dim as f32) + eps).sqrt().recip();
                *ir_dst = inv_rms;
                let c = inv_rms * scale;
                for d in 0..dim {
                    yr[d] = xr[d] * c;
                }
            });
        Ok(())
    });

    b.register("seq_bias_norm_bwd_dx_f32", |args| {
        let p: BiasNormParams = args.bytes_as(7)?;
        let (rows, dim) = (p.rows as usize, p.dim as usize);
        let dy = args.buffer_slice::<f32>(0, rows * dim)?;
        let x = args.buffer_slice::<f32>(1, rows * dim)?;
        let bias = args.buffer_slice::<f32>(2, dim)?;
        let scale = args.buffer_slice::<f32>(3, 1)?[0].exp();
        let inv_rms = args.buffer_slice::<f32>(4, rows)?;
        let dx = args.buffer_mut_slice::<f32>(5, rows * dim)?;
        let scratch = args.buffer_mut_slice::<f32>(6, 2 * rows)?;
        let (row_alpha, row_dls) = scratch.split_at_mut(rows);

        dx.par_chunks_mut(dim)
            .zip(row_alpha.par_iter_mut())
            .zip(row_dls.par_iter_mut())
            .enumerate()
            .for_each(|(r, ((dxr, a_dst), ls_dst))| {
                let dyr = &dy[r * dim..(r + 1) * dim];
                let xr = &x[r * dim..(r + 1) * dim];
                let ir = inv_rms[r];
                let mut s = 0.0_f32;
                for d in 0..dim {
                    s += dyr[d] * xr[d];
                }
                let c = ir * scale;
                let alpha = scale * s * (ir * ir * ir) / (dim as f32);
                *a_dst = alpha;
                *ls_dst = c * s;
                for d in 0..dim {
                    dxr[d] = c * dyr[d] - alpha * (xr[d] - bias[d]);
                }
            });
        Ok(())
    });

    b.register("seq_bias_norm_bwd_param_f32", |args| {
        let p: BiasNormParams = args.bytes_as(5)?;
        let (rows, dim) = (p.rows as usize, p.dim as usize);
        let x = args.buffer_slice::<f32>(0, rows * dim)?;
        let bias = args.buffer_slice::<f32>(1, dim)?;
        let scratch = args.buffer_slice::<f32>(2, 2 * rows)?;
        let (row_alpha, row_dls) = scratch.split_at(rows);
        let d_bias = args.buffer_mut_slice::<f32>(3, dim)?;
        let d_log_scale = args.buffer_mut_slice::<f32>(4, 1)?;

        d_bias.par_iter_mut().enumerate().for_each(|(d, dst)| {
            let bd = bias[d];
            let mut acc = 0.0_f32;
            for r in 0..rows {
                acc += row_alpha[r] * (x[r * dim + d] - bd);
            }
            *dst = acc;
        });
        d_log_scale[0] = row_dls.iter().copied().sum();
        Ok(())
    });

    b.register("seq_rel_pos_sdpa_fwd_f32", |args| {
        let p: RelPosSdpaParams = args.bytes_as(7)?;
        let (bs, h, t) = (p.batch as usize, p.heads as usize, p.seq_len as usize);
        let (dq, dv, dp) = (p.q_dim as usize, p.v_dim as usize, p.p_dim as usize);
        let cs = p.chunk_size as usize;
        let lc = p.left_chunks as usize;
        let q = args.buffer_slice::<f32>(0, bs * h * t * dq)?;
        let k = args.buffer_slice::<f32>(1, bs * h * t * dq)?;
        let v = args.buffer_slice::<f32>(2, bs * h * t * dv)?;
        let pos = if dp > 0 {
            Some(args.buffer_slice::<f32>(3, bs * h * t * dp)?)
        } else {
            None
        };
        let r_proj = if dp > 0 {
            Some(args.buffer_slice::<f32>(4, h * (2 * t - 1) * dp)?)
        } else {
            None
        };
        let out = args.buffer_mut_slice::<f32>(5, bs * h * t * dv)?;
        let lse = args.buffer_mut_slice::<f32>(6, bs * h * t)?;
        let n_lags = 2 * t - 1;

        out.par_chunks_mut(dv)
            .zip(lse.par_iter_mut())
            .enumerate()
            .for_each(|(row_idx, (out_i, lse_i))| {
                let bh = row_idx / t;
                let i = row_idx % t;
                let hi = bh % h;
                let (j_lo, j_hi) = chunk_k_range(i, t, cs, lc);
                let q_i = &q[row_idx * dq..(row_idx + 1) * dq];
                let p_i = pos.map(|pb| &pb[row_idx * dp..(row_idx + 1) * dp]);

                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0_f32;
                out_i.fill(0.0);

                for j in j_lo..j_hi {
                    let kj_off = (bh * t + j) * dq;
                    let mut sc = 0.0_f32;
                    for d in 0..dq {
                        sc += q_i[d] * k[kj_off + d];
                    }
                    sc *= p.scale;
                    if let (Some(pv), Some(rp)) = (p_i, r_proj) {
                        let lag = i + (t - 1) - j;
                        let r_off = (hi * n_lags + lag) * dp;
                        for d in 0..dp {
                            sc += pv[d] * rp[r_off + d];
                        }
                    }
                    let m_new = m.max(sc);
                    let alpha = (m - m_new).exp();
                    let w = (sc - m_new).exp();
                    l = l * alpha + w;
                    let vj_off = (bh * t + j) * dv;
                    for d in 0..dv {
                        out_i[d] = out_i[d] * alpha + w * v[vj_off + d];
                    }
                    m = m_new;
                }
                let inv_l = if l > 0.0 { l.recip() } else { 0.0 };
                for dst in out_i.iter_mut() {
                    *dst *= inv_l;
                }
                *lse_i = if l > 0.0 {
                    m + l.ln()
                } else {
                    f32::NEG_INFINITY
                };
            });
        Ok(())
    });

    b.register("seq_rel_pos_sdpa_bwd_dq_dp_f32", |args| {
        let p: RelPosSdpaParams = args.bytes_as(11)?;
        let (bs, h, t) = (p.batch as usize, p.heads as usize, p.seq_len as usize);
        let (dq, dv, dp) = (p.q_dim as usize, p.v_dim as usize, p.p_dim as usize);
        let cs = p.chunk_size as usize;
        let lc = p.left_chunks as usize;
        let q = args.buffer_slice::<f32>(0, bs * h * t * dq)?;
        let k = args.buffer_slice::<f32>(1, bs * h * t * dq)?;
        let v = args.buffer_slice::<f32>(2, bs * h * t * dv)?;
        let pos = if dp > 0 {
            Some(args.buffer_slice::<f32>(3, bs * h * t * dp)?)
        } else {
            None
        };
        let r_proj = if dp > 0 {
            Some(args.buffer_slice::<f32>(4, h * (2 * t - 1) * dp)?)
        } else {
            None
        };
        let out = args.buffer_slice::<f32>(5, bs * h * t * dv)?;
        let lse = args.buffer_slice::<f32>(6, bs * h * t)?;
        let d_out = args.buffer_slice::<f32>(7, bs * h * t * dv)?;
        let delta = args.buffer_mut_slice::<f32>(8, bs * h * t)?;
        let d_q = args.buffer_mut_slice::<f32>(9, bs * h * t * dq)?;
        let d_p = if dp > 0 {
            Some(args.buffer_mut_slice::<f32>(10, bs * h * t * dp)?)
        } else {
            None
        };
        let n_lags = 2 * t - 1;

        d_q.par_chunks_mut(dq)
            .zip(delta.par_iter_mut())
            .enumerate()
            .for_each(|(row_idx, (dq_i, delta_i))| {
                let bh = row_idx / t;
                let i = row_idx % t;
                let hi = bh % h;
                let (j_lo, j_hi) = chunk_k_range(i, t, cs, lc);
                let q_i = &q[row_idx * dq..(row_idx + 1) * dq];
                let do_i = &d_out[row_idx * dv..(row_idx + 1) * dv];
                let o_i = &out[row_idx * dv..(row_idx + 1) * dv];
                let mut di = 0.0_f32;
                for d in 0..dv {
                    di += do_i[d] * o_i[d];
                }
                *delta_i = di;
                let lse_i = lse[row_idx];
                let p_i = pos.map(|pb| &pb[row_idx * dp..(row_idx + 1) * dp]);

                dq_i.fill(0.0);
                for j in j_lo..j_hi {
                    let kj_off = (bh * t + j) * dq;
                    let mut sc = 0.0_f32;
                    for d in 0..dq {
                        sc += q_i[d] * k[kj_off + d];
                    }
                    sc *= p.scale;
                    if let (Some(pv), Some(rp)) = (p_i, r_proj) {
                        let lag = i + (t - 1) - j;
                        let r_off = (hi * n_lags + lag) * dp;
                        for d in 0..dp {
                            sc += pv[d] * rp[r_off + d];
                        }
                    }
                    let prob = (sc - lse_i).exp();
                    let vj_off = (bh * t + j) * dv;
                    let mut dp_ij = 0.0_f32;
                    for d in 0..dv {
                        dp_ij += do_i[d] * v[vj_off + d];
                    }
                    let ds = prob * (dp_ij - di);
                    let ds_s = ds * p.scale;
                    for d in 0..dq {
                        dq_i[d] += ds_s * k[kj_off + d];
                    }
                }
            });

        if let (Some(dp_out), Some(pv_all), Some(rp)) = (d_p, pos, r_proj) {
            dp_out
                .par_chunks_mut(dp)
                .enumerate()
                .for_each(|(row_idx, dp_i)| {
                    let bh = row_idx / t;
                    let i = row_idx % t;
                    let hi = bh % h;
                    let (j_lo, j_hi) = chunk_k_range(i, t, cs, lc);
                    let q_i = &q[row_idx * dq..(row_idx + 1) * dq];
                    let do_i = &d_out[row_idx * dv..(row_idx + 1) * dv];
                    let di = delta[row_idx];
                    let lse_i = lse[row_idx];
                    let pv = &pv_all[row_idx * dp..(row_idx + 1) * dp];
                    dp_i.fill(0.0);
                    for j in j_lo..j_hi {
                        let kj_off = (bh * t + j) * dq;
                        let mut sc = 0.0_f32;
                        for d in 0..dq {
                            sc += q_i[d] * k[kj_off + d];
                        }
                        sc *= p.scale;
                        let lag = i + (t - 1) - j;
                        let r_off = (hi * n_lags + lag) * dp;
                        for d in 0..dp {
                            sc += pv[d] * rp[r_off + d];
                        }
                        let prob = (sc - lse_i).exp();
                        let vj_off = (bh * t + j) * dv;
                        let mut dp_ij = 0.0_f32;
                        for d in 0..dv {
                            dp_ij += do_i[d] * v[vj_off + d];
                        }
                        let ds = prob * (dp_ij - di);
                        for d in 0..dp {
                            dp_i[d] += ds * rp[r_off + d];
                        }
                    }
                });
        }
        Ok(())
    });

    b.register("seq_rel_pos_sdpa_bwd_dk_dv_f32", |args| {
        let p: RelPosSdpaParams = args.bytes_as(10)?;
        let (bs, h, t) = (p.batch as usize, p.heads as usize, p.seq_len as usize);
        let (dq, dv, dp) = (p.q_dim as usize, p.v_dim as usize, p.p_dim as usize);
        let cs = p.chunk_size as usize;
        let lc = p.left_chunks as usize;
        let q = args.buffer_slice::<f32>(0, bs * h * t * dq)?;
        let k = args.buffer_slice::<f32>(1, bs * h * t * dq)?;
        let v = args.buffer_slice::<f32>(2, bs * h * t * dv)?;
        let pos = if dp > 0 {
            Some(args.buffer_slice::<f32>(3, bs * h * t * dp)?)
        } else {
            None
        };
        let r_proj = if dp > 0 {
            Some(args.buffer_slice::<f32>(4, h * (2 * t - 1) * dp)?)
        } else {
            None
        };
        let lse = args.buffer_slice::<f32>(5, bs * h * t)?;
        let d_out = args.buffer_slice::<f32>(6, bs * h * t * dv)?;
        let delta = args.buffer_slice::<f32>(7, bs * h * t)?;
        let d_k = args.buffer_mut_slice::<f32>(8, bs * h * t * dq)?;
        let d_v = args.buffer_mut_slice::<f32>(9, bs * h * t * dv)?;
        let n_lags = 2 * t - 1;

        d_k.par_chunks_mut(dq)
            .zip(d_v.par_chunks_mut(dv))
            .enumerate()
            .for_each(|(row_idx, (dk_j, dv_j))| {
                let bh = row_idx / t;
                let j = row_idx % t;
                let hi = bh % h;
                let (i_lo, i_hi) = chunk_q_range(j, t, cs, lc);
                let k_j = &k[row_idx * dq..(row_idx + 1) * dq];
                let v_j = &v[row_idx * dv..(row_idx + 1) * dv];
                dk_j.fill(0.0);
                dv_j.fill(0.0);

                for i in i_lo..i_hi {
                    let qi_row = bh * t + i;
                    let q_i = &q[qi_row * dq..(qi_row + 1) * dq];
                    let mut sc = 0.0_f32;
                    for d in 0..dq {
                        sc += q_i[d] * k_j[d];
                    }
                    sc *= p.scale;
                    if let (Some(pv_all), Some(rp)) = (pos, r_proj) {
                        let lag = i + (t - 1) - j;
                        let r_off = (hi * n_lags + lag) * dp;
                        let pv = &pv_all[qi_row * dp..(qi_row + 1) * dp];
                        for d in 0..dp {
                            sc += pv[d] * rp[r_off + d];
                        }
                    }
                    let prob = (sc - lse[qi_row]).exp();
                    let do_i = &d_out[qi_row * dv..(qi_row + 1) * dv];
                    let mut dp_ij = 0.0_f32;
                    for d in 0..dv {
                        dp_ij += do_i[d] * v_j[d];
                    }
                    let ds_s = prob * (dp_ij - delta[qi_row]) * p.scale;
                    for d in 0..dv {
                        dv_j[d] += prob * do_i[d];
                    }
                    for d in 0..dq {
                        dk_j[d] += ds_s * q_i[d];
                    }
                }
            });
        Ok(())
    });

    b.register("seq_rel_pos_sdpa_bwd_dr_f32", |args| {
        let p: RelPosSdpaParams = args.bytes_as(9)?;
        let (bs, h, t) = (p.batch as usize, p.heads as usize, p.seq_len as usize);
        let (dq, dv, dp) = (p.q_dim as usize, p.v_dim as usize, p.p_dim as usize);
        if dp == 0 {
            return Ok(());
        }
        let cs = p.chunk_size as usize;
        let lc = p.left_chunks as usize;
        let n_lags = 2 * t - 1;
        let q = args.buffer_slice::<f32>(0, bs * h * t * dq)?;
        let k = args.buffer_slice::<f32>(1, bs * h * t * dq)?;
        let v = args.buffer_slice::<f32>(2, bs * h * t * dv)?;
        let pos = args.buffer_slice::<f32>(3, bs * h * t * dp)?;
        let r_proj = args.buffer_slice::<f32>(4, h * n_lags * dp)?;
        let lse = args.buffer_slice::<f32>(5, bs * h * t)?;
        let d_out = args.buffer_slice::<f32>(6, bs * h * t * dv)?;
        let delta = args.buffer_slice::<f32>(7, bs * h * t)?;
        let d_r = args.buffer_mut_slice::<f32>(8, h * n_lags * dp)?;

        d_r.par_chunks_mut(dp).enumerate().for_each(|(hl, dr_hl)| {
            let hi = hl / n_lags;
            let lag = hl % n_lags;
            let diff = (lag as isize) - ((t - 1) as isize);
            let i_start = diff.max(0) as usize;
            let i_end = ((t as isize) + diff).min(t as isize).max(0) as usize;
            let r_vec = &r_proj[hl * dp..(hl + 1) * dp];
            dr_hl.fill(0.0);

            for bi in 0..bs {
                let bh = bi * h + hi;
                for i in i_start..i_end {
                    let j = ((i as isize) - diff) as usize;
                    let (j_lo, j_hi) = chunk_k_range(i, t, cs, lc);
                    if j < j_lo || j >= j_hi {
                        continue;
                    }
                    let qi_row = bh * t + i;
                    let kj_row = bh * t + j;
                    let q_i = &q[qi_row * dq..(qi_row + 1) * dq];
                    let k_j = &k[kj_row * dq..(kj_row + 1) * dq];
                    let pv = &pos[qi_row * dp..(qi_row + 1) * dp];
                    let mut sc = 0.0_f32;
                    for d in 0..dq {
                        sc += q_i[d] * k_j[d];
                    }
                    sc *= p.scale;
                    for d in 0..dp {
                        sc += pv[d] * r_vec[d];
                    }
                    let prob = (sc - lse[qi_row]).exp();
                    let do_i = &d_out[qi_row * dv..(qi_row + 1) * dv];
                    let v_j = &v[kj_row * dv..(kj_row + 1) * dv];
                    let mut dp_ij = 0.0_f32;
                    for d in 0..dv {
                        dp_ij += do_i[d] * v_j[d];
                    }
                    let ds = prob * (dp_ij - delta[qi_row]);
                    for d in 0..dp {
                        dr_hl[d] += ds * pv[d];
                    }
                }
            }
        });
        Ok(())
    });
}
