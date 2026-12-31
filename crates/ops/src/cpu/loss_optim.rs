//! CPU readout/CCE loss backward, AdamW (FP32 / Q8), gradient norm, and top-k/top-p sampling
//! kernels.
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_core::BackendError;
use tensa_cpu::{
    CpuLibraryBuilder,
    simd::{adamw_step_f32_slice, sum_sq_f32},
};

use super::{apply_softcap, bf16_f32, softcap_deriv};
use crate::train::{
    ADAMW_Q8_BLOCK_SIZE, AdamWStepParams, CCE_IGNORE_INDEX, CceTileParams, ReadoutCeBwdParams,
    ReadoutLossMode,
};

#[allow(clippy::too_many_lines)]
pub(super) fn register_loss_optim_kernels(b: &mut CpuLibraryBuilder) {
    // 8. Readout CE / Linear / ScoreEmd + Apple CCE tile kernels
    b.register("readout_ce_bwd_bf16", |args| {
        let p: ReadoutCeBwdParams = args.bytes_as(7)?;
        let (rows, vocab) = (p.rows as usize, p.vocab as usize);
        let logits_raw = args.buffer_slice::<bf16>(0, rows * vocab)?;
        let targets = args.buffer_slice::<u32>(1, rows)?;
        let row_weights = args.buffer_slice::<f32>(2, rows)?;
        let d_logits = args.buffer_mut_slice::<bf16>(3, rows * vocab)?;
        let loss_out = args.buffer_mut_slice::<f32>(4, rows)?;
        let logprob_out = args.buffer_mut_slice::<f32>(5, rows)?;
        let entropy_out = args.buffer_mut_slice::<f32>(6, rows)?;
        let inv_t = 1.0_f32 / p.temperature;

        d_logits
            .par_chunks_mut(vocab)
            .zip(loss_out.par_iter_mut())
            .zip(logprob_out.par_iter_mut())
            .zip(entropy_out.par_iter_mut())
            .enumerate()
            .for_each(|(r, (((d_row, l_out), lp_out), ent_out))| {
                let row = &logits_raw[r * vocab..(r + 1) * vocab];
                let target_u32 = targets[r];
                if target_u32 == crate::CCE_IGNORE_INDEX || (target_u32 as usize) >= vocab {
                    d_row.fill(bf16::from_f32(0.0));
                    *l_out = 0.0;
                    *lp_out = 0.0;
                    *ent_out = 0.0;
                    return;
                }
                let target = target_u32 as usize;
                let rw = row_weights[r];

                let mut rmax = f32::NEG_INFINITY;
                let mut scaled = vec![0.0_f32; vocab];
                for j in 0..vocab {
                    let s = apply_softcap(bf16_f32(row[j]), p.softcap) * inv_t;
                    scaled[j] = s;
                    if s > rmax {
                        rmax = s;
                    }
                }
                let mut sum_exp = 0.0_f32;
                let mut s_exp = 0.0_f32;
                let mut probs = vec![0.0_f32; vocab];
                for j in 0..vocab {
                    let e = (scaled[j] - rmax).exp();
                    probs[j] = e;
                    sum_exp += e;
                    s_exp = e.mul_add(scaled[j] - rmax, s_exp);
                }
                let inv_sum = 1.0_f32 / sum_exp;
                for pr in &mut probs {
                    *pr *= inv_sum;
                }
                let lse = rmax + sum_exp.ln();
                let ent = sum_exp.ln() - s_exp / sum_exp;
                let lp = scaled[target] - lse;
                *lp_out = lp;
                *ent_out = ent;

                if p.mode == ReadoutLossMode::ScoreEmd as u32 && vocab <= 256 {
                    let mut cdf = 0.0_f32;
                    let mut emd_sq = 0.0_f32;
                    let mut g_cdf = vec![0.0_f32; vocab];
                    let inv_v = 1.0_f32 / (vocab as f32);
                    for j in 0..vocab {
                        cdf += probs[j];
                        let truth = if j >= target { 1.0_f32 } else { 0.0_f32 };
                        let diff = cdf - truth;
                        emd_sq += diff * diff;
                        g_cdf[j] = 2.0 * p.emd_weight * inv_v * diff;
                    }
                    let mut suffix = vec![0.0_f32; vocab];
                    let mut acc = 0.0_f32;
                    let mut dot_ps = 0.0_f32;
                    for j in (0..vocab).rev() {
                        acc += g_cdf[j];
                        suffix[j] = acc;
                        dot_ps = probs[j].mul_add(acc, dot_ps);
                    }
                    let emd_loss = p.emd_weight * emd_sq * inv_v;
                    *l_out = rw * (-lp + emd_loss);
                    for j in 0..vocab {
                        let z_raw = bf16_f32(row[j]);
                        let ind = if j == target { 1.0_f32 } else { 0.0_f32 };
                        let d_s = (probs[j] - ind) + probs[j] * (suffix[j] - dot_ps);
                        d_row[j] =
                            bf16::from_f32(rw * d_s * inv_t * softcap_deriv(z_raw, p.softcap));
                    }
                } else {
                    let sign = if p.mode == ReadoutLossMode::Linear as u32 {
                        -1.0_f32
                    } else {
                        1.0_f32
                    };
                    *l_out = if p.mode == ReadoutLossMode::Linear as u32 {
                        rw * lp
                    } else {
                        rw * (-lp)
                    };
                    for j in 0..vocab {
                        let z_raw = bf16_f32(row[j]);
                        let ind = if j == target { 1.0_f32 } else { 0.0_f32 };
                        let d_s = sign * rw * (probs[j] - ind);
                        d_row[j] = bf16::from_f32(d_s * inv_t * softcap_deriv(z_raw, p.softcap));
                    }
                }
            });
        Ok(())
    });

    b.register("cce_lse_update_bf16", |args| {
        let p: CceTileParams = args.bytes_as(6)?;
        let (rows, cv) = (p.rows as usize, p.chunk_v as usize);
        let z_tile = args.buffer_slice::<bf16>(0, rows * cv)?;
        let targets = args.buffer_slice::<u32>(1, rows)?;
        let row_max = args.buffer_mut_slice::<f32>(2, rows)?;
        let row_sum = args.buffer_mut_slice::<f32>(3, rows)?;
        let target_logit = args.buffer_mut_slice::<f32>(4, rows)?;
        let row_logit_sum = args.buffer_mut_slice::<f32>(5, rows)?;
        let inv_t = 1.0_f32 / p.temperature;

        row_max
            .par_iter_mut()
            .zip(row_sum.par_iter_mut())
            .zip(target_logit.par_iter_mut())
            .zip(row_logit_sum.par_iter_mut())
            .enumerate()
            .for_each(|(r, (((rm, rs), tl), rls))| {
                let target = targets[r];
                if target == CCE_IGNORE_INDEX {
                    if p.is_first != 0 {
                        *rm = 0.0;
                        *rs = 1.0;
                        *tl = 0.0;
                        *rls = 0.0;
                    }
                    return;
                }
                let row = &z_tile[r * cv..(r + 1) * cv];
                let mut tm = f32::NEG_INFINITY;
                for &z in row {
                    let s = apply_softcap(bf16_f32(z), p.softcap) * inv_t;
                    if s > tm {
                        tm = s;
                    }
                }
                let mut tot_s = 0.0_f32;
                let mut tot_logit = 0.0_f32;
                for &z in row {
                    let s = apply_softcap(bf16_f32(z), p.softcap) * inv_t;
                    tot_s += (s - tm).exp();
                    tot_logit += s;
                }
                if p.is_first != 0 {
                    *rm = tm;
                    *rs = tot_s;
                    *tl = 0.0;
                    *rls = tot_logit;
                } else {
                    let pm = *rm;
                    let ps = *rs;
                    let nm = pm.max(tm);
                    *rm = nm;
                    *rs = ps * (pm - nm).exp() + tot_s * (tm - nm).exp();
                    *rls += tot_logit;
                }
                if target >= p.v_offset && target < p.v_offset + p.chunk_v {
                    let z_t = bf16_f32(row[(target - p.v_offset) as usize]);
                    *tl = apply_softcap(z_t, p.softcap) * inv_t;
                }
            });
        Ok(())
    });

    b.register("cce_loss_finalize_f32", |args| {
        let p: CceTileParams = args.bytes_as(9)?;
        let rows = p.rows as usize;
        let row_max = args.buffer_slice::<f32>(0, rows)?;
        let row_sum = args.buffer_slice::<f32>(1, rows)?;
        let target_logit = args.buffer_slice::<f32>(2, rows)?;
        let targets = args.buffer_slice::<u32>(3, rows)?;
        let row_weights = args.buffer_slice::<f32>(4, rows)?;
        let lse_out = args.buffer_mut_slice::<f32>(5, rows)?;
        let lp_out = args.buffer_mut_slice::<f32>(6, rows)?;
        let loss_out = args.buffer_mut_slice::<f32>(7, rows)?;
        let row_logit_sum = args.buffer_slice::<f32>(8, rows)?;

        for r in 0..rows {
            if targets[r] == CCE_IGNORE_INDEX {
                lse_out[r] = 0.0;
                lp_out[r] = 0.0;
                loss_out[r] = 0.0;
            } else {
                let lse = row_max[r] + row_sum[r].max(1e-30).ln();
                let lp = target_logit[r] - lse;
                let rw = row_weights[r];
                lse_out[r] = lse;
                lp_out[r] = lp;
                let ce_loss = if p.mode == ReadoutLossMode::Linear as u32 {
                    rw * lp
                } else if p.label_smoothing > 0.0 && p.total_vocab > 0 {
                    let mean_s = row_logit_sum[r] / (p.total_vocab as f32);
                    let lp_smooth =
                        (1.0 - p.label_smoothing) * lp + p.label_smoothing * (mean_s - lse);
                    rw * (-lp_smooth)
                } else {
                    rw * (-lp)
                };
                let logz_loss = if p.log_z_scale != 0.0 {
                    let diff = lse - p.log_z_target;
                    p.log_z_scale * diff * diff
                } else {
                    0.0
                };
                loss_out[r] = ce_loss + logz_loss;
            }
        }
        Ok(())
    });

    b.register("cce_dlogits_tile_bf16", |args| {
        let p: CceTileParams = args.bytes_as(4)?;
        let (rows, cv) = (p.rows as usize, p.chunk_v as usize);
        let z_tile = args.buffer_mut_slice::<bf16>(0, rows * cv)?;
        let lse = args.buffer_slice::<f32>(1, rows)?;
        let targets = args.buffer_slice::<u32>(2, rows)?;
        let row_weights = args.buffer_slice::<f32>(3, rows)?;
        let inv_t = 1.0_f32 / p.temperature;
        let sign = if p.mode == ReadoutLossMode::Linear as u32 {
            -1.0_f32
        } else {
            1.0_f32
        };
        let eps = if p.mode == ReadoutLossMode::CrossEntropy as u32 {
            p.label_smoothing
        } else {
            0.0_f32
        };

        z_tile.par_chunks_mut(cv).enumerate().for_each(|(r, row)| {
            let target = targets[r];
            if target == CCE_IGNORE_INDEX {
                row.fill(bf16::ZERO);
                return;
            }
            let lse_r = lse[r];
            let rw = row_weights[r];
            let base_coeff = sign * rw * inv_t;
            let tgt_coeff = base_coeff * (1.0 - eps);
            let smooth_term = if eps > 0.0 && p.total_vocab > 0 {
                base_coeff * (eps / (p.total_vocab as f32))
            } else {
                0.0_f32
            };
            let prob_coeff = if p.log_z_scale != 0.0 {
                base_coeff + 2.0 * p.log_z_scale * (lse_r - p.log_z_target) * inv_t
            } else {
                base_coeff
            };
            for (j, cell) in row.iter_mut().enumerate() {
                let z_raw = bf16_f32(*cell);
                let s = apply_softcap(z_raw, p.softcap) * inv_t;
                let prob = (s - lse_r).exp();
                let ind = if p.v_offset + (j as u32) == target {
                    1.0_f32
                } else {
                    0.0_f32
                };
                let d_z = (prob_coeff * prob - tgt_coeff * ind - smooth_term)
                    * softcap_deriv(z_raw, p.softcap);
                *cell = bf16::from_f32(d_z);
            }
        });
        Ok(())
    });

    // 9. Optimizers (FP32 AdamW, block-wise 8-bit AdamW) & global gradient norm
    b.register("adamw_step_f32", |args| {
        let p: AdamWStepParams = args.bytes_as(5)?;
        let count = p.count as usize;
        let param_f32 = args.buffer_mut_slice::<f32>(0, count)?;
        let grad_f32 = args.buffer_mut_slice::<f32>(1, count)?;
        let m_f32 = args.buffer_mut_slice::<f32>(2, count)?;
        let v_f32 = args.buffer_mut_slice::<f32>(3, count)?;
        let param_bf16 = if p.sync_bf16 != 0 {
            Some(args.buffer_mut_slice::<bf16>(4, count)?)
        } else {
            None
        };
        adamw_step_f32_slice(
            param_f32,
            grad_f32,
            m_f32,
            v_f32,
            param_bf16,
            p.lr,
            p.beta1,
            p.beta2,
            p.eps,
            p.weight_decay,
            p.grad_scale,
            p.bc1,
            p.bc2,
            p.zero_grad != 0,
        );
        Ok(())
    });

    b.register("adamw_step_q8_f32", |args| {
        let p: AdamWStepParams = args.bytes_as(7)?;
        let count = p.count as usize;
        let blocks = count.div_ceil(ADAMW_Q8_BLOCK_SIZE);
        let param_f32 = args.buffer_mut_slice::<f32>(0, count)?;
        let grad_f32 = args.buffer_mut_slice::<f32>(1, count)?;
        let m_q8 = args.buffer_mut_slice::<i8>(2, count)?;
        let m_absmax = args.buffer_mut_slice::<f32>(3, blocks)?;
        let v_q8 = args.buffer_mut_slice::<u8>(4, count)?;
        let v_absmax = args.buffer_mut_slice::<f32>(5, blocks)?;
        let param_bf16 = if p.sync_bf16 != 0 {
            Some(args.buffer_mut_slice::<bf16>(6, count)?)
        } else {
            None
        };

        let one_m_b1 = 1.0 - p.beta1;
        let one_m_b2 = 1.0 - p.beta2;
        let inv_bc1 = 1.0 / p.bc1;
        let inv_bc2 = 1.0 / p.bc2;

        // Parallelize across independent 256-element quantization blocks.
        let run_block = |blk: usize,
                         pf: &mut [f32],
                         gf: &mut [f32],
                         mq: &mut [i8],
                         m_am: &mut f32,
                         vq: &mut [u8],
                         v_am: &mut f32,
                         pb: Option<&mut [bf16]>| {
            let _ = blk;
            let m_sc_old = *m_am * (1.0 / 127.0);
            let v_sc_old = *v_am * (1.0 / 255.0);
            let mut m_tmp = [0.0_f32; ADAMW_Q8_BLOCK_SIZE];
            let mut sv_tmp = [0.0_f32; ADAMW_Q8_BLOCK_SIZE];
            let mut m_max = 0.0_f32;
            let mut v_max = 0.0_f32;

            for i in 0..pf.len() {
                let m_prev = f32::from(mq[i]) * m_sc_old;
                let sv_prev = f32::from(vq[i]) * v_sc_old;
                let v_prev = sv_prev * sv_prev;
                let g = gf[i] * p.grad_scale;
                let mi = p.beta1.mul_add(m_prev, one_m_b1 * g);
                let vi = p.beta2.mul_add(v_prev, one_m_b2 * g * g);
                let svi = vi.max(0.0).sqrt();
                m_tmp[i] = mi;
                sv_tmp[i] = svi;
                m_max = m_max.max(mi.abs());
                v_max = v_max.max(svi);

                let m_hat = mi * inv_bc1;
                let v_hat = vi * inv_bc2;
                let mut w = pf[i];
                if p.weight_decay > 0.0 {
                    w -= p.lr * p.weight_decay * w;
                }
                w -= p.lr * m_hat / (v_hat.sqrt() + p.eps);
                pf[i] = w;
                if p.zero_grad != 0 {
                    gf[i] = 0.0;
                }
            }
            if let Some(bf) = pb {
                for (dst, &w) in bf.iter_mut().zip(pf.iter()) {
                    *dst = bf16::from_f32(w);
                }
            }
            *m_am = m_max;
            *v_am = v_max;
            for i in 0..pf.len() {
                let mq_i = if m_max > 0.0 {
                    (m_tmp[i] * (127.0 / m_max))
                        .round_ties_even()
                        .clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                let vq_i = if v_max > 0.0 {
                    (sv_tmp[i] * (255.0 / v_max))
                        .round_ties_even()
                        .clamp(0.0, 255.0) as u8
                } else {
                    0
                };
                mq[i] = mq_i;
                vq[i] = vq_i;
            }
        };

        if let Some(bf) = param_bf16 {
            param_f32
                .par_chunks_mut(ADAMW_Q8_BLOCK_SIZE)
                .zip(grad_f32.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(m_q8.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(m_absmax.par_iter_mut())
                .zip(v_q8.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(v_absmax.par_iter_mut())
                .zip(bf.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .enumerate()
                .for_each(|(blk, ((((((pf, gf), mq), mam), vq), vam), pb))| {
                    run_block(blk, pf, gf, mq, mam, vq, vam, Some(pb));
                });
        } else {
            param_f32
                .par_chunks_mut(ADAMW_Q8_BLOCK_SIZE)
                .zip(grad_f32.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(m_q8.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(m_absmax.par_iter_mut())
                .zip(v_q8.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(v_absmax.par_iter_mut())
                .enumerate()
                .for_each(|(blk, (((((pf, gf), mq), mam), vq), vam))| {
                    run_block(blk, pf, gf, mq, mam, vq, vam, None);
                });
        }
        Ok(())
    });

    b.register("grad_norm_sq_f32", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let num_blocks = args.threadgroups().0;
        let grad = args.buffer_slice::<f32>(0, count)?;
        let partials = args.buffer_mut_slice::<f32>(1, num_blocks)?;
        if num_blocks == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "grad_norm_sq_f32",
                reason: "num_blocks must be positive".to_owned(),
            });
        }
        partials.fill(0.0);
        partials[0] = sum_sq_f32(grad);
        Ok(())
    });

    // 7c. Batched Top-K / Top-P categorical sampler
    b.register("sample_top_k_top_p_bf16", |args| {
        let p: crate::SampleTopKTopPParams = args.bytes_as(5)?;
        let (batch, vocab) = (p.batch as usize, p.vocab as usize);
        let logits = args.buffer_slice::<bf16>(0, batch * vocab)?;
        let u_vals = args.buffer_slice::<f32>(1, batch)?;
        let out_toks = args.buffer_mut_slice::<u32>(2, batch)?;
        let out_lps = args.buffer_mut_slice::<f32>(3, batch)?;
        let out_ents = args.buffer_mut_slice::<f32>(4, batch)?;

        let is_greedy = p.temperature == 0.0;
        let inv_t = if is_greedy {
            1.0_f64
        } else {
            1.0_f64 / f64::from(p.temperature)
        };
        let top_k = p.top_k as usize;
        let use_topk = top_k > 0 && top_k < vocab;
        let use_topp = p.top_p > 0.0 && p.top_p < 1.0;

        for bi in 0..batch {
            let row = &logits[bi * vocab..(bi + 1) * vocab];
            let mut max_s = f64::NEG_INFINITY;
            let mut argmax = 0_usize;
            for (v, &z) in row.iter().enumerate() {
                let s = f64::from(bf16_f32(z)) * inv_t;
                if s > max_s {
                    max_s = s;
                    argmax = v;
                }
            }
            let mut sum_exp = 0.0_f64;
            let mut sum_ps = 0.0_f64;
            for &z in row {
                let d = f64::from(bf16_f32(z)) * inv_t - max_s;
                let e = d.exp();
                sum_exp += e;
                sum_ps += e * d;
            }
            let safe_sum = sum_exp.max(1e-300);
            let log_z = safe_sum.ln();
            let full_ent = (log_z - sum_ps / safe_sum).max(0.0);

            if is_greedy {
                out_toks[bi] = argmax as u32;
                out_lps[bi] = (-log_z) as f32;
                out_ents[bi] = full_ent as f32;
                continue;
            }

            let u = f64::from(u_vals[bi].clamp(0.0, 0.999_999_9));
            if !use_topk && !use_topp {
                let target = u * safe_sum;
                let mut acc = 0.0_f64;
                let mut chosen = vocab - 1;
                for (v, &z) in row.iter().enumerate() {
                    let e = (f64::from(bf16_f32(z)) * inv_t - max_s).exp();
                    acc += e;
                    if acc > target {
                        chosen = v;
                        break;
                    }
                }
                let sc = f64::from(bf16_f32(row[chosen])) * inv_t;
                out_toks[bi] = chosen as u32;
                out_lps[bi] = ((sc - max_s) - log_z) as f32;
                out_ents[bi] = full_ent as f32;
                continue;
            }

            let mut cands: Vec<(usize, f64, f64)> = row
                .iter()
                .enumerate()
                .map(|(v, &z)| {
                    let d = f64::from(bf16_f32(z)) * inv_t - max_s;
                    (v, d, d.exp())
                })
                .collect();
            cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if use_topk {
                cands.truncate(top_k);
            }
            if use_topp {
                let mass_target = f64::from(p.top_p) * safe_sum;
                let mut cum = 0.0_f64;
                let mut keep = 0_usize;
                for &(_, _, w) in &cands {
                    cum += w;
                    keep += 1;
                    if cum >= mass_target {
                        break;
                    }
                }
                cands.truncate(keep.max(1));
            }
            // Match deterministic index-order CDF sampling on kept set.
            cands.sort_unstable_by_key(|c| c.0);
            let renorm: f64 = cands.iter().map(|c| c.2).sum::<f64>().max(1e-300);
            let renorm_ps: f64 = cands.iter().map(|c| c.2 * c.1).sum();
            let log_renorm = renorm.ln();
            let warped_ent = (log_renorm - renorm_ps / renorm).max(0.0);
            let target = u * renorm;
            let mut acc = 0.0_f64;
            let mut chosen = cands[0];
            for &c in &cands {
                chosen = c;
                acc += c.2;
                if acc > target {
                    break;
                }
            }
            out_toks[bi] = chosen.0 as u32;
            out_lps[bi] = (chosen.1 - log_renorm) as f32;
            out_ents[bi] = warped_ent as f32;
        }
        Ok(())
    });
}
