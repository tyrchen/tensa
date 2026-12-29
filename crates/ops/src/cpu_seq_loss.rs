//! Exact FP32 log-space CPU reference implementations for [`crate::SharedSeqLossOps`] (CTC,
//! unpruned/pruned RNN-T, and TDT), parallelized across batch items with `rayon`.
#![forbid(unsafe_code)]

use rayon::prelude::*;
use tensa_cpu::CpuLibraryBuilder;

use crate::seq_loss::{CtcLossParams, TdtLossParams};

const NEG_INF: f32 = -1e30_f32;
const NEG_INF_THRESH: f32 = -1e29_f32;

#[inline(always)]
fn log_add_exp(a: f32, b: f32) -> f32 {
    if a <= NEG_INF_THRESH {
        return b;
    }
    if b <= NEG_INF_THRESH {
        return a;
    }
    let m = a.max(b);
    m + (-(a - b).abs()).exp().ln_1p()
}

#[inline(always)]
fn lse_slice(vals: &[f32]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for &x in vals {
        m = m.max(x);
    }
    if !m.is_finite() {
        return m;
    }
    let mut sum = 0.0_f32;
    for &x in vals {
        sum += (x - m).exp();
    }
    m + sum.ln()
}

#[inline(always)]
fn ctc_label(s: usize, targets_b: &[u32], blank: usize) -> usize {
    if (s & 1) == 0 {
        blank
    } else {
        targets_b[s >> 1] as usize
    }
}

/// Registers CPU CTC and unified RNN-T/TDT sequence-loss kernels into `b`.
#[allow(clippy::too_many_lines)]
pub(crate) fn register_seq_loss_kernels(b: &mut CpuLibraryBuilder) {
    // -----------------------------------------------------------------------
    // CTC Pass 1: Fused online log-softmax into `grad_logits`, zeroing padded frames.
    // -----------------------------------------------------------------------
    b.register("ctc_log_softmax_f32", |args| {
        let p: CtcLossParams = args.bytes_as(3)?;
        let batch = p.batch as usize;
        let max_t = p.max_t as usize;
        let vocab = p.vocab as usize;
        let logits = args.buffer_slice::<f32>(0, batch * max_t * vocab)?;
        let in_lens = args.buffer_slice::<u32>(1, batch)?;
        let grad = args.buffer_mut_slice::<f32>(2, batch * max_t * vocab)?;

        let frame_stride = max_t * vocab;
        grad.par_chunks_mut(frame_stride)
            .enumerate()
            .for_each(|(bi, grad_b)| {
                let t_len = (in_lens[bi] as usize).min(max_t);
                let logits_b = &logits[bi * frame_stride..(bi + 1) * frame_stride];
                for t in 0..max_t {
                    let g_row = &mut grad_b[t * vocab..(t + 1) * vocab];
                    if t >= t_len {
                        g_row.fill(0.0);
                    } else {
                        let l_row = &logits_b[t * vocab..(t + 1) * vocab];
                        let lse = lse_slice(l_row);
                        for (dst, &src) in g_row.iter_mut().zip(l_row.iter()) {
                            *dst = src - lse;
                        }
                    }
                }
            });
        Ok(())
    });

    // -----------------------------------------------------------------------
    // CTC Pass 2: Full log-space forward-backward DP + exact `p - gamma` gradient writeback.
    // -----------------------------------------------------------------------
    b.register("ctc_dp_and_grad_f32", |args| {
        let p: CtcLossParams = args.bytes_as(5)?;
        let batch = p.batch as usize;
        let max_t = p.max_t as usize;
        let max_u = p.max_u as usize;
        let vocab = p.vocab as usize;
        let blank = p.blank as usize;
        let zero_inf = p.zero_infinity != 0;

        let targets = args.buffer_slice::<u32>(0, batch * max_u)?;
        let in_lens = args.buffer_slice::<u32>(1, batch)?;
        let tgt_lens = args.buffer_slice::<u32>(2, batch)?;
        let losses = args.buffer_mut_slice::<f32>(3, batch)?;
        let grad = args.buffer_mut_slice::<f32>(4, batch * max_t * vocab)?;

        let frame_stride = max_t * vocab;
        losses
            .par_iter_mut()
            .zip(grad.par_chunks_mut(frame_stride))
            .enumerate()
            .for_each(|(bi, (loss_out, grad_b))| {
                let t_len = (in_lens[bi] as usize).min(max_t);
                let u_len = (tgt_lens[bi] as usize).min(max_u);
                if t_len == 0 {
                    *loss_out = if u_len == 0 || zero_inf {
                        0.0
                    } else {
                        f32::INFINITY
                    };
                    return;
                }
                let tgt_b = if max_u > 0 {
                    &targets[bi * max_u..bi * max_u + u_len]
                } else {
                    &[]
                };
                let s_len = 2 * u_len + 1;

                // Validate target indices against vocab.
                let mut valid_targets = true;
                for &tok in tgt_b {
                    if (tok as usize) >= vocab {
                        valid_targets = false;
                        break;
                    }
                }
                if !valid_targets {
                    *loss_out = if zero_inf { 0.0 } else { f32::INFINITY };
                    grad_b[..t_len * vocab].fill(0.0);
                    return;
                }

                // Forward DP: `alpha[t * s_len + s]`
                let mut alpha = vec![NEG_INF; t_len * s_len];
                alpha[0] = grad_b[blank];
                if s_len > 1 {
                    let l1 = ctc_label(1, tgt_b, blank);
                    alpha[1] = grad_b[l1];
                }
                for t in 1..t_len {
                    let row_logp = &grad_b[t * vocab..(t + 1) * vocab];
                    let prev_off = (t - 1) * s_len;
                    let cur_off = t * s_len;
                    for s in 0..s_len {
                        let ls = ctc_label(s, tgt_b, blank);
                        let mut acc = alpha[prev_off + s];
                        if s >= 1 {
                            acc = log_add_exp(acc, alpha[prev_off + s - 1]);
                        }
                        if s >= 2 && (s & 1) == 1 && ls != ctc_label(s - 2, tgt_b, blank) {
                            acc = log_add_exp(acc, alpha[prev_off + s - 2]);
                        }
                        if acc > NEG_INF_THRESH {
                            alpha[cur_off + s] = acc + row_logp[ls];
                        }
                    }
                }

                let last_off = (t_len - 1) * s_len;
                let log_z = if s_len == 1 {
                    alpha[last_off]
                } else {
                    log_add_exp(alpha[last_off + s_len - 1], alpha[last_off + s_len - 2])
                };

                if !log_z.is_finite() || log_z <= NEG_INF_THRESH {
                    *loss_out = if zero_inf { 0.0 } else { f32::INFINITY };
                    grad_b[..t_len * vocab].fill(0.0);
                    return;
                }
                *loss_out = -log_z;

                // Backward DP + in-place gradient overwrite `grad_b[t, v] = p[t, v] - gamma[t, v]`.
                let mut beta_next = vec![NEG_INF; s_len];
                let mut beta_cur = vec![NEG_INF; s_len];
                let mut logp_next = vec![0.0_f32; s_len];
                beta_cur[s_len - 1] = 0.0;
                if s_len >= 2 {
                    beta_cur[s_len - 2] = 0.0;
                }

                for t in (0..t_len).rev() {
                    let row = &mut grad_b[t * vocab..(t + 1) * vocab];
                    if t < t_len - 1 {
                        for s in 0..s_len {
                            let ls = ctc_label(s, tgt_b, blank);
                            let mut acc = if beta_next[s] > NEG_INF_THRESH {
                                beta_next[s] + logp_next[s]
                            } else {
                                NEG_INF
                            };
                            if s + 1 < s_len && beta_next[s + 1] > NEG_INF_THRESH {
                                acc = log_add_exp(acc, beta_next[s + 1] + logp_next[s + 1]);
                            }
                            if s + 2 < s_len
                                && (s & 1) == 1
                                && ctc_label(s + 2, tgt_b, blank) != ls
                                && beta_next[s + 2] > NEG_INF_THRESH
                            {
                                acc = log_add_exp(acc, beta_next[s + 2] + logp_next[s + 2]);
                            }
                            beta_cur[s] = acc;
                        }
                    }

                    // Cache `log_p[t, l'[s]]` before overwriting `row` with gradients.
                    for s in 0..s_len {
                        logp_next[s] = row[ctc_label(s, tgt_b, blank)];
                    }

                    // Overwrite `row` with `exp(log_p) - sum_{s: l'[s]==v} exp(alpha + beta -
                    // log_z)`.
                    for v in row.iter_mut() {
                        *v = v.exp();
                    }
                    let a_off = t * s_len;
                    for s in 0..s_len {
                        let a = alpha[a_off + s];
                        let b_val = beta_cur[s];
                        if a > NEG_INF_THRESH && b_val > NEG_INF_THRESH {
                            let g = (a + b_val - log_z).exp();
                            row[ctc_label(s, tgt_b, blank)] -= g;
                        }
                    }
                    std::mem::swap(&mut beta_next, &mut beta_cur);
                }
            });
        Ok(())
    });

    // -----------------------------------------------------------------------
    // TDT / RNN-T Pass 1: Token LSE + duration log-softmax + zeroing out-of-range cells.
    // -----------------------------------------------------------------------
    b.register("tdt_lse_f32", |args| {
        let p: TdtLossParams = args.bytes_as(7)?;
        let batch = p.batch as usize;
        let max_t = p.max_t as usize;
        let max_u = p.max_u as usize;
        let sr = p.s_range as usize;
        let vocab = p.vocab as usize;
        let nd = p.num_durations as usize;

        let tok_logits = args.buffer_slice::<f32>(0, batch * max_t * sr * vocab)?;
        let dur_logits = args.buffer_slice::<f32>(1, batch * max_t * sr * nd)?;
        let in_lens = args.buffer_slice::<u32>(2, batch)?;
        let tgt_lens = args.buffer_slice::<u32>(3, batch)?;
        let offsets = args.buffer_slice::<u32>(4, batch * max_t)?;
        let grad_tok = args.buffer_mut_slice::<f32>(5, batch * max_t * sr * vocab)?;
        let grad_dur = args.buffer_mut_slice::<f32>(6, batch * max_t * sr * nd)?;

        let tok_b_stride = max_t * sr * vocab;
        let dur_b_stride = max_t * sr * nd;
        grad_tok
            .par_chunks_mut(tok_b_stride)
            .enumerate()
            .for_each(|(bi, gtok_b)| {
                let t_len = (in_lens[bi] as usize).min(max_t);
                let u_len = (tgt_lens[bi] as usize).min(max_u);
                for t in 0..max_t {
                    let off = offsets[bi * max_t + t] as usize;
                    for s in 0..sr {
                        let cell = t * sr + s;
                        let dst = &mut gtok_b[cell * vocab..(cell + 1) * vocab];
                        if t >= t_len || off + s > u_len {
                            dst.fill(0.0);
                        } else {
                            let src = &tok_logits[bi * tok_b_stride + cell * vocab
                                ..bi * tok_b_stride + (cell + 1) * vocab];
                            dst[0] = lse_slice(src);
                        }
                    }
                }
            });

        if nd > 0 {
            grad_dur
                .par_chunks_mut(dur_b_stride)
                .enumerate()
                .for_each(|(bi, gdur_b)| {
                    let t_len = (in_lens[bi] as usize).min(max_t);
                    let u_len = (tgt_lens[bi] as usize).min(max_u);
                    for t in 0..max_t {
                        let off = offsets[bi * max_t + t] as usize;
                        for s in 0..sr {
                            let cell = t * sr + s;
                            let dst = &mut gdur_b[cell * nd..(cell + 1) * nd];
                            if t >= t_len || off + s > u_len {
                                dst.fill(0.0);
                            } else {
                                let src = &dur_logits[bi * dur_b_stride + cell * nd
                                    ..bi * dur_b_stride + (cell + 1) * nd];
                                let lse = lse_slice(src);
                                for (o, &x) in dst.iter_mut().zip(src.iter()) {
                                    *o = x - lse;
                                }
                            }
                        }
                    }
                });
        }
        Ok(())
    });

    // -----------------------------------------------------------------------
    // TDT / RNN-T Pass 2: Forward DP (`alpha` into `grad_tok[..., 1]`) + `losses[b]`.
    // -----------------------------------------------------------------------
    b.register("tdt_alpha_f32", |args| {
        let p: TdtLossParams = args.bytes_as(8)?;
        let batch = p.batch as usize;
        let max_t = p.max_t as usize;
        let max_u = p.max_u as usize;
        let sr = p.s_range as usize;
        let vocab = p.vocab as usize;
        let nd = p.num_durations as usize;
        let blank = p.blank as usize;
        let emit_scale = 1.0_f32 + p.fastemit_lambda;
        let sigma = p.sigma;

        let tok_logits = args.buffer_slice::<f32>(0, batch * max_t * sr * vocab)?;
        let targets = args.buffer_slice::<u32>(1, batch * max_u)?;
        let in_lens = args.buffer_slice::<u32>(2, batch)?;
        let tgt_lens = args.buffer_slice::<u32>(3, batch)?;
        let offsets = args.buffer_slice::<u32>(4, batch * max_t)?;
        let losses = args.buffer_mut_slice::<f32>(5, batch)?;
        let grad_tok = args.buffer_mut_slice::<f32>(6, batch * max_t * sr * vocab)?;
        let grad_dur = args.buffer_slice::<f32>(7, batch * max_t * sr * nd)?;

        let tok_b_stride = max_t * sr * vocab;
        let dur_b_stride = max_t * sr * nd;
        losses
            .par_iter_mut()
            .zip(grad_tok.par_chunks_mut(tok_b_stride))
            .enumerate()
            .for_each(|(bi, (loss_out, gtok_b))| {
                let t_len = (in_lens[bi] as usize).min(max_t);
                let u_len = (tgt_lens[bi] as usize).min(max_u);
                if t_len == 0 {
                    *loss_out = if u_len == 0 { 0.0 } else { f32::INFINITY };
                    return;
                }
                let off_b = &offsets[bi * max_t..(bi + 1) * max_t];
                let tok_b = &tok_logits[bi * tok_b_stride..(bi + 1) * tok_b_stride];
                let dur_b = if nd > 0 {
                    &grad_dur[bi * dur_b_stride..(bi + 1) * dur_b_stride]
                } else {
                    &[]
                };
                let tgt_b = if max_u > 0 {
                    &targets[bi * max_u..bi * max_u + u_len]
                } else {
                    &[]
                };

                let cell_idx = |t: usize, s: usize| (t * sr + s) * vocab;

                for (t, &off_u32) in off_b.iter().enumerate().take(t_len) {
                    let off_t = off_u32 as usize;
                    for s in 0..sr {
                        let u = off_t + s;
                        if u > u_len {
                            break;
                        }
                        if t == 0 && u == 0 {
                            gtok_b[cell_idx(0, s) + 1] = 0.0;
                            continue;
                        }
                        let mut acc = NEG_INF;
                        if nd == 0 {
                            // Standard RNN-T: blank from (t-1, u), emit from (t, u-1).
                            if t >= 1 {
                                let po = off_b[t - 1] as usize;
                                if u >= po && u < po + sr {
                                    let ps = u - po;
                                    let ci = cell_idx(t - 1, ps);
                                    let a = gtok_b[ci + 1];
                                    if a > NEG_INF_THRESH {
                                        let lp = tok_b[ci + blank] - gtok_b[ci] - sigma;
                                        acc = log_add_exp(acc, a + lp);
                                    }
                                }
                            }
                            if u >= 1 && s >= 1 {
                                let y = tgt_b[u - 1] as usize;
                                if y < vocab {
                                    let ci = cell_idx(t, s - 1);
                                    let a = gtok_b[ci + 1];
                                    if a > NEG_INF_THRESH {
                                        let lp = tok_b[ci + y] - gtok_b[ci] - sigma;
                                        acc = log_add_exp(acc, a + emit_scale * lp);
                                    }
                                }
                            }
                        } else {
                            for d_idx in 0..nd {
                                let d = p.durations[d_idx] as usize;
                                // Blank transition from (t - d, u), requires d >= 1.
                                if d >= 1 && t >= d {
                                    let pt = t - d;
                                    let po = off_b[pt] as usize;
                                    if u >= po && u < po + sr {
                                        let ps = u - po;
                                        let ci = cell_idx(pt, ps);
                                        let a = gtok_b[ci + 1];
                                        if a > NEG_INF_THRESH {
                                            let lp_tok = tok_b[ci + blank] - gtok_b[ci] - sigma;
                                            let lp_dur = dur_b[(pt * sr + ps) * nd + d_idx];
                                            acc = log_add_exp(acc, a + lp_tok + lp_dur);
                                        }
                                    }
                                }
                                // Emit transition from (t - d, u - 1), allows d >= 0.
                                if u >= 1 && t >= d {
                                    let pt = t - d;
                                    let pu = u - 1;
                                    let po = off_b[pt] as usize;
                                    if pu >= po && pu < po + sr {
                                        let y = tgt_b[pu] as usize;
                                        if y < vocab {
                                            let ps = pu - po;
                                            let ci = cell_idx(pt, ps);
                                            let a = gtok_b[ci + 1];
                                            if a > NEG_INF_THRESH {
                                                let lp_tok = tok_b[ci + y] - gtok_b[ci] - sigma;
                                                let lp_dur = dur_b[(pt * sr + ps) * nd + d_idx];
                                                acc = log_add_exp(
                                                    acc,
                                                    a + emit_scale * (lp_tok + lp_dur),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        gtok_b[cell_idx(t, s) + 1] = acc;
                    }
                }

                // Terminal state `(T, U)`.
                let mut log_z = NEG_INF;
                if nd == 0 {
                    let po = off_b[t_len - 1] as usize;
                    if u_len >= po && u_len < po + sr {
                        let ps = u_len - po;
                        let ci = cell_idx(t_len - 1, ps);
                        let a = gtok_b[ci + 1];
                        if a > NEG_INF_THRESH {
                            let lp = tok_b[ci + blank] - gtok_b[ci] - sigma;
                            log_z = a + lp;
                        }
                    }
                } else {
                    for d_idx in 0..nd {
                        let d = p.durations[d_idx] as usize;
                        if d == 0 || t_len < d {
                            continue;
                        }
                        let pt = t_len - d;
                        let po = off_b[pt] as usize;
                        // Blank reaching `(T, U)` from `(T - d, U)`.
                        if u_len >= po && u_len < po + sr {
                            let ps = u_len - po;
                            let ci = cell_idx(pt, ps);
                            let a = gtok_b[ci + 1];
                            if a > NEG_INF_THRESH {
                                let lp_tok = tok_b[ci + blank] - gtok_b[ci] - sigma;
                                let lp_dur = dur_b[(pt * sr + ps) * nd + d_idx];
                                log_z = log_add_exp(log_z, a + lp_tok + lp_dur);
                            }
                        }
                        // Emit reaching `(T, U)` from `(T - d, U - 1)`.
                        if u_len >= 1 {
                            let pu = u_len - 1;
                            if pu >= po && pu < po + sr {
                                let y = tgt_b[pu] as usize;
                                if y < vocab {
                                    let ps = pu - po;
                                    let ci = cell_idx(pt, ps);
                                    let a = gtok_b[ci + 1];
                                    if a > NEG_INF_THRESH {
                                        let lp_tok = tok_b[ci + y] - gtok_b[ci] - sigma;
                                        let lp_dur = dur_b[(pt * sr + ps) * nd + d_idx];
                                        log_z =
                                            log_add_exp(log_z, a + emit_scale * (lp_tok + lp_dur));
                                    }
                                }
                            }
                        }
                    }
                }

                *loss_out = if log_z.is_finite() && log_z > NEG_INF_THRESH {
                    -log_z
                } else {
                    f32::INFINITY
                };
            });
        Ok(())
    });

    // -----------------------------------------------------------------------
    // TDT / RNN-T Pass 3: Backward DP (`beta`) + `grad_dur_logits` + token posteriors.
    // -----------------------------------------------------------------------
    b.register("tdt_beta_f32", |args| {
        let p: TdtLossParams = args.bytes_as(8)?;
        let batch = p.batch as usize;
        let max_t = p.max_t as usize;
        let max_u = p.max_u as usize;
        let sr = p.s_range as usize;
        let vocab = p.vocab as usize;
        let nd = p.num_durations as usize;
        let blank = p.blank as usize;
        let emit_scale = 1.0_f32 + p.fastemit_lambda;
        let sigma = p.sigma;
        let beta_slot = if vocab == 2 { 1 } else { 2 };

        let tok_logits = args.buffer_slice::<f32>(0, batch * max_t * sr * vocab)?;
        let targets = args.buffer_slice::<u32>(1, batch * max_u)?;
        let in_lens = args.buffer_slice::<u32>(2, batch)?;
        let tgt_lens = args.buffer_slice::<u32>(3, batch)?;
        let offsets = args.buffer_slice::<u32>(4, batch * max_t)?;
        let losses = args.buffer_slice::<f32>(5, batch)?;
        let grad_tok = args.buffer_mut_slice::<f32>(6, batch * max_t * sr * vocab)?;
        let grad_dur = args.buffer_mut_slice::<f32>(7, batch * max_t * sr * nd)?;

        let tok_b_stride = max_t * sr * vocab;
        let dur_b_stride = max_t * sr * nd;

        let process_batch = |bi: usize, gtok_b: &mut [f32], mut gdur_b: Option<&mut [f32]>| {
            let t_len = (in_lens[bi] as usize).min(max_t);
            let u_len = (tgt_lens[bi] as usize).min(max_u);
            let loss_b = losses[bi];
            if t_len == 0 || !loss_b.is_finite() {
                return;
            }
            let log_z = -loss_b;
            let off_b = &offsets[bi * max_t..(bi + 1) * max_t];
            let tok_b = &tok_logits[bi * tok_b_stride..(bi + 1) * tok_b_stride];
            let tgt_b = if max_u > 0 {
                &targets[bi * max_u..bi * max_u + u_len]
            } else {
                &[]
            };
            let cell_idx = |t: usize, s: usize| (t * sr + s) * vocab;

            for t in (0..t_len).rev() {
                let off_t = off_b[t] as usize;
                for s in (0..sr).rev() {
                    let u = off_t + s;
                    if u > u_len {
                        continue;
                    }
                    let ci = cell_idx(t, s);
                    let lse_tok = gtok_b[ci];
                    let alpha_val = gtok_b[ci + 1];
                    let lp_blank = tok_b[ci + blank] - lse_tok - sigma;
                    let has_emit = u < u_len && (tgt_b[u] as usize) < vocab;
                    let y_tok = if has_emit { tgt_b[u] as usize } else { 0 };
                    let lp_emit = if has_emit {
                        tok_b[ci + y_tok] - lse_tok - sigma
                    } else {
                        NEG_INF
                    };

                    let mut beta_val = NEG_INF;
                    let mut g_blank = 0.0_f32;
                    let mut g_emit = 0.0_f32;

                    if nd == 0 {
                        // Blank -> (t + 1, u)
                        let b_next_blank = if t + 1 == t_len {
                            if u == u_len { 0.0 } else { NEG_INF }
                        } else {
                            let no = off_b[t + 1] as usize;
                            if u >= no && u < no + sr {
                                gtok_b[cell_idx(t + 1, u - no) + beta_slot]
                            } else {
                                NEG_INF
                            }
                        };
                        if b_next_blank > NEG_INF_THRESH {
                            let w = lp_blank + b_next_blank;
                            beta_val = log_add_exp(beta_val, w);
                            if alpha_val > NEG_INF_THRESH {
                                g_blank += (alpha_val + w - log_z).exp();
                            }
                        }

                        // Emit -> (t, u + 1)
                        if has_emit && s + 1 < sr {
                            let b_next_emit = gtok_b[cell_idx(t, s + 1) + beta_slot];
                            if b_next_emit > NEG_INF_THRESH {
                                let w = emit_scale * lp_emit + b_next_emit;
                                beta_val = log_add_exp(beta_val, w);
                                if alpha_val > NEG_INF_THRESH {
                                    g_emit += emit_scale * (alpha_val + w - log_z).exp();
                                }
                            }
                        }
                    } else {
                        let dur_cell = (t * sr + s) * nd;
                        let mut lp_durs = [0.0_f32; 8];
                        if let Some(gd) = gdur_b.as_deref() {
                            lp_durs[..nd].copy_from_slice(&gd[dur_cell..dur_cell + nd]);
                        }
                        let mut g_dur = [0.0_f32; 8];

                        for d_idx in 0..nd {
                            let d = p.durations[d_idx] as usize;
                            let lpd = lp_durs[d_idx];

                            // Blank -> (t + d, u), requires d >= 1.
                            if d >= 1 && t + d <= t_len {
                                let b_next = if t + d == t_len {
                                    if u == u_len { 0.0 } else { NEG_INF }
                                } else {
                                    let no = off_b[t + d] as usize;
                                    if u >= no && u < no + sr {
                                        gtok_b[cell_idx(t + d, u - no) + beta_slot]
                                    } else {
                                        NEG_INF
                                    }
                                };
                                if b_next > NEG_INF_THRESH {
                                    let w = lp_blank + lpd + b_next;
                                    beta_val = log_add_exp(beta_val, w);
                                    if alpha_val > NEG_INF_THRESH {
                                        let post = (alpha_val + w - log_z).exp();
                                        g_blank += post;
                                        g_dur[d_idx] += post;
                                    }
                                }
                            }

                            // Emit -> (t + d, u + 1), allows d >= 0.
                            if has_emit && t + d <= t_len {
                                let b_next = if t + d == t_len {
                                    if u + 1 == u_len { 0.0 } else { NEG_INF }
                                } else {
                                    let no = off_b[t + d] as usize;
                                    let nu = u + 1;
                                    if nu >= no && nu < no + sr {
                                        gtok_b[cell_idx(t + d, nu - no) + beta_slot]
                                    } else {
                                        NEG_INF
                                    }
                                };
                                if b_next > NEG_INF_THRESH {
                                    let w = emit_scale * (lp_emit + lpd) + b_next;
                                    beta_val = log_add_exp(beta_val, w);
                                    if alpha_val > NEG_INF_THRESH {
                                        let post = emit_scale * (alpha_val + w - log_z).exp();
                                        g_emit += post;
                                        g_dur[d_idx] += post;
                                    }
                                }
                            }
                        }

                        if let Some(gd) = gdur_b.as_deref_mut() {
                            let occ = g_blank + g_emit;
                            for d_idx in 0..nd {
                                gd[dur_cell + d_idx] = occ * lp_durs[d_idx].exp() - g_dur[d_idx];
                            }
                        }
                    }

                    if vocab >= 4 {
                        gtok_b[ci + 1] = g_blank;
                        gtok_b[ci + 2] = beta_val;
                        gtok_b[ci + 3] = g_emit;
                    } else if vocab == 3 {
                        gtok_b[ci] = g_blank;
                        gtok_b[ci + 1] = g_emit;
                        gtok_b[ci + 2] = beta_val;
                    } else {
                        let occ = g_blank + g_emit;
                        let p0 = (tok_b[ci] - lse_tok).exp();
                        let mut g0 = occ * p0;
                        if blank == 0 {
                            g0 -= g_blank;
                        }
                        if has_emit && y_tok == 0 {
                            g0 -= g_emit;
                        }
                        gtok_b[ci] = g0;
                        gtok_b[ci + 1] = beta_val;
                    }
                }
            }
        };

        if nd > 0 {
            grad_tok
                .par_chunks_mut(tok_b_stride)
                .zip(grad_dur.par_chunks_mut(dur_b_stride))
                .enumerate()
                .for_each(|(bi, (gtok_b, gdur_b))| process_batch(bi, gtok_b, Some(gdur_b)));
        } else {
            grad_tok
                .par_chunks_mut(tok_b_stride)
                .enumerate()
                .for_each(|(bi, gtok_b)| process_batch(bi, gtok_b, None));
        }
        Ok(())
    });

    // -----------------------------------------------------------------------
    // TDT / RNN-T Pass 4: Token logit gradient writeback.
    // -----------------------------------------------------------------------
    b.register("tdt_grad_token_f32", |args| {
        let p: TdtLossParams = args.bytes_as(8)?;
        let batch = p.batch as usize;
        let max_t = p.max_t as usize;
        let max_u = p.max_u as usize;
        let sr = p.s_range as usize;
        let vocab = p.vocab as usize;
        let nd = p.num_durations as usize;
        let blank = p.blank as usize;

        let tok_logits = args.buffer_slice::<f32>(0, batch * max_t * sr * vocab)?;
        let targets = args.buffer_slice::<u32>(1, batch * max_u)?;
        let in_lens = args.buffer_slice::<u32>(2, batch)?;
        let tgt_lens = args.buffer_slice::<u32>(3, batch)?;
        let offsets = args.buffer_slice::<u32>(4, batch * max_t)?;
        let losses = args.buffer_slice::<f32>(5, batch)?;
        let grad_tok = args.buffer_mut_slice::<f32>(6, batch * max_t * sr * vocab)?;
        let grad_dur = args.buffer_mut_slice::<f32>(7, batch * max_t * sr * nd)?;

        let tok_b_stride = max_t * sr * vocab;
        let dur_b_stride = max_t * sr * nd;

        grad_tok
            .par_chunks_mut(tok_b_stride)
            .enumerate()
            .for_each(|(bi, gtok_b)| {
                let t_len = (in_lens[bi] as usize).min(max_t);
                let u_len = (tgt_lens[bi] as usize).min(max_u);
                if !losses[bi].is_finite() {
                    gtok_b.fill(0.0);
                    return;
                }
                let off_b = &offsets[bi * max_t..(bi + 1) * max_t];
                let tok_b = &tok_logits[bi * tok_b_stride..(bi + 1) * tok_b_stride];
                let tgt_b = if max_u > 0 {
                    &targets[bi * max_u..bi * max_u + u_len]
                } else {
                    &[]
                };
                for (t, &off_u32) in off_b.iter().enumerate().take(t_len) {
                    let off_t = off_u32 as usize;
                    for s in 0..sr {
                        let u = off_t + s;
                        if u > u_len {
                            break;
                        }
                        let ci = (t * sr + s) * vocab;
                        let dst = &mut gtok_b[ci..ci + vocab];
                        let src = &tok_b[ci..ci + vocab];
                        let has_emit = u < u_len && (tgt_b[u] as usize) < vocab;
                        let y_tok = if has_emit { tgt_b[u] as usize } else { 0 };

                        if vocab >= 4 {
                            let lse_tok = dst[0];
                            let g_blank = dst[1];
                            let g_emit = dst[3];
                            let occ = g_blank + g_emit;
                            for v in 0..vocab {
                                let mut g = occ * (src[v] - lse_tok).exp();
                                if v == blank {
                                    g -= g_blank;
                                }
                                if has_emit && v == y_tok {
                                    g -= g_emit;
                                }
                                dst[v] = g;
                            }
                        } else if vocab == 3 {
                            let g_blank = dst[0];
                            let g_emit = dst[1];
                            let occ = g_blank + g_emit;
                            let lse_tok = lse_slice(src);
                            for v in 0..3 {
                                let mut g = occ * (src[v] - lse_tok).exp();
                                if v == blank {
                                    g -= g_blank;
                                }
                                if has_emit && v == y_tok {
                                    g -= g_emit;
                                }
                                dst[v] = g;
                            }
                        } else {
                            dst[1] = -dst[0];
                        }
                    }
                }
            });

        if nd > 0 {
            grad_dur
                .par_chunks_mut(dur_b_stride)
                .enumerate()
                .for_each(|(bi, gdur_b)| {
                    if !losses[bi].is_finite() {
                        gdur_b.fill(0.0);
                    }
                });
        }
        Ok(())
    });
}
