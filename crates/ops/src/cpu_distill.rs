//! CPU reference implementation of 2-Pass 1 MiB Chunked Online Top-K KL Distillation kernels
//! (`clade:DES-545` §2.3 #2, D3; `clade:PLAN-125` PR-4.1).
//!
//! 1:1 numerical parity with `crates/ops/cuda/distill_kl.cu` and
//! `crates/ops/shaders/distill_kl.metal`.
#![forbid(unsafe_code)]

use half::bf16;
use tensa_cpu::CpuLibraryBuilder;

use crate::distill::{DISTILL_IGNORE_ID, DistillKlTileParams};

#[inline]
fn apply_softcap(z: f32, softcap: f32) -> f32 {
    if softcap <= 0.0 {
        z
    } else {
        softcap * (z / softcap).tanh()
    }
}

#[inline]
fn softcap_deriv(z: f32, softcap: f32) -> f32 {
    if softcap <= 0.0 {
        1.0
    } else {
        let t = (z / softcap).tanh();
        (1.0 - t * t).max(0.0)
    }
}

#[inline]
fn f32_order_key(v: f32) -> u32 {
    let bits = v.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn register_distill_kernels(b: &mut CpuLibraryBuilder) {
    b.register("distill_kl_lse_update_bf16", |args| {
        let p = args.bytes_as::<DistillKlTileParams>(9)?;
        let rows = p.rows as usize;
        let cv = p.chunk_v as usize;
        let k = p.top_k as usize;
        let z_tile = args.buffer_slice::<bf16>(0, rows * cv)?;
        let teacher_ids = args.buffer_slice::<u32>(1, rows * k)?;
        let teacher_probs = args.buffer_slice::<f32>(2, rows * k)?;
        let sub_w = if p.has_subspace_weights != 0 {
            let n = args.buffer_bytes(3)?.len() / 4;
            args.buffer_slice::<f32>(3, n)?
        } else {
            &[]
        };
        let row_weights = args.buffer_slice::<f32>(4, rows)?;
        let row_max = args.buffer_mut_slice::<f32>(5, rows)?;
        let row_sum = args.buffer_mut_slice::<f32>(6, rows)?;
        let kl_acc = args.buffer_mut_slice::<f32>(7, rows)?;
        let mass_acc = args.buffer_mut_slice::<f32>(8, rows)?;
        let inv_t = 1.0 / p.temperature;

        for r in 0..rows {
            if row_weights[r] == 0.0 {
                if p.is_first != 0 {
                    row_max[r] = 0.0;
                    row_sum[r] = 1.0;
                    kl_acc[r] = 0.0;
                    mass_acc[r] = 0.0;
                }
                continue;
            }
            let base = r * cv;
            let mut tm = -1e30_f32;
            for j in 0..cv {
                let s = apply_softcap(z_tile[base + j].to_f32(), p.softcap) * inv_t;
                tm = tm.max(s);
            }
            let mut ts = 0.0_f32;
            for j in 0..cv {
                let s = apply_softcap(z_tile[base + j].to_f32(), p.softcap) * inv_t;
                ts += (s - tm).exp();
            }

            let mut tile_kl = 0.0_f32;
            let mut tile_mass = 0.0_f32;
            let t_base = r * k;
            for m in 0..k {
                let id = teacher_ids[t_base + m];
                if id != DISTILL_IGNORE_ID && id >= p.v_offset && id < p.v_offset + p.chunk_v {
                    let pt = teacher_probs[t_base + m];
                    if pt > 0.0 {
                        let sw = if p.has_subspace_weights != 0 {
                            sub_w[id as usize]
                        } else {
                            1.0
                        };
                        let wpt = sw * pt;
                        let z_raw = z_tile[base + (id - p.v_offset) as usize].to_f32();
                        let s = apply_softcap(z_raw, p.softcap) * inv_t;
                        tile_kl += wpt * (pt.max(1e-30).ln() - s);
                        tile_mass += wpt;
                    }
                }
            }

            if p.is_first != 0 {
                row_max[r] = tm;
                row_sum[r] = ts;
                kl_acc[r] = tile_kl;
                mass_acc[r] = tile_mass;
            } else {
                let pm = row_max[r];
                let ps = row_sum[r];
                let nm = pm.max(tm);
                row_max[r] = nm;
                row_sum[r] = ps * (pm - nm).exp() + ts * (tm - nm).exp();
                kl_acc[r] += tile_kl;
                mass_acc[r] += tile_mass;
            }
        }
        Ok(())
    });

    b.register("distill_kl_loss_finalize_f32", |args| {
        let p = args.bytes_as::<DistillKlTileParams>(7)?;
        let rows = p.rows as usize;
        let row_max = args.buffer_slice::<f32>(0, rows)?;
        let row_sum = args.buffer_slice::<f32>(1, rows)?;
        let kl_acc = args.buffer_slice::<f32>(2, rows)?;
        let mass_acc = args.buffer_slice::<f32>(3, rows)?;
        let row_weights = args.buffer_slice::<f32>(4, rows)?;
        let lse_out = args.buffer_mut_slice::<f32>(5, rows)?;
        let loss_out = args.buffer_mut_slice::<f32>(6, rows)?;
        let loss_t_mult = if p.scale_by_t2 != 0 {
            p.temperature * p.temperature
        } else {
            1.0
        };

        for r in 0..rows {
            let rw = row_weights[r];
            let mass = mass_acc[r];
            if rw == 0.0 || mass <= 0.0 {
                lse_out[r] = 0.0;
                loss_out[r] = 0.0;
                continue;
            }
            let lse = row_max[r] + row_sum[r].max(1e-30).ln();
            lse_out[r] = lse;
            loss_out[r] = rw * loss_t_mult * (mass * lse + kl_acc[r]);
        }
        Ok(())
    });

    b.register("distill_kl_dlogits_tile_bf16", |args| {
        let p = args.bytes_as::<DistillKlTileParams>(7)?;
        let rows = p.rows as usize;
        let cv = p.chunk_v as usize;
        let k = p.top_k as usize;
        let z_tile = args.buffer_mut_slice::<bf16>(0, rows * cv)?;
        let lse = args.buffer_slice::<f32>(1, rows)?;
        let mass_acc = args.buffer_slice::<f32>(2, rows)?;
        let teacher_ids = args.buffer_slice::<u32>(3, rows * k)?;
        let teacher_probs = args.buffer_slice::<f32>(4, rows * k)?;
        let sub_w = if p.has_subspace_weights != 0 {
            let n = args.buffer_bytes(5)?.len() / 4;
            args.buffer_slice::<f32>(5, n)?
        } else {
            &[]
        };
        let row_weights = args.buffer_slice::<f32>(6, rows)?;
        let inv_t = 1.0 / p.temperature;
        let grad_t_mult = if p.scale_by_t2 != 0 {
            p.temperature
        } else {
            inv_t
        };

        let mut hits: Vec<(usize, f32)> = Vec::with_capacity(k);
        for r in 0..rows {
            let base = r * cv;
            let rw = row_weights[r];
            let mass = mass_acc[r];
            if rw == 0.0 || mass <= 0.0 {
                for j in 0..cv {
                    z_tile[base + j] = bf16::from_f32(0.0);
                }
                continue;
            }
            hits.clear();
            let t_base = r * k;
            for m in 0..k {
                let id = teacher_ids[t_base + m];
                if id != DISTILL_IGNORE_ID && id >= p.v_offset && id < p.v_offset + p.chunk_v {
                    let pt = teacher_probs[t_base + m];
                    if pt > 0.0 {
                        let sw = if p.has_subspace_weights != 0 {
                            sub_w[id as usize]
                        } else {
                            1.0
                        };
                        hits.push(((id - p.v_offset) as usize, sw * pt));
                    }
                }
            }
            let lse_r = lse[r];
            let scale_rw = rw * grad_t_mult;
            for j in 0..cv {
                let z_raw = z_tile[base + j].to_f32();
                let s = apply_softcap(z_raw, p.softcap) * inv_t;
                let p_s = (s - lse_r).exp();
                let mut hit_wpt = 0.0_f32;
                for &(col, wpt) in &hits {
                    if col == j {
                        hit_wpt += wpt;
                    }
                }
                let d_z = scale_rw * (mass * p_s - hit_wpt) * softcap_deriv(z_raw, p.softcap);
                z_tile[base + j] = bf16::from_f32(d_z);
            }
        }
        Ok(())
    });

    b.register("distill_teacher_topk_tile_bf16", |args| {
        let p = args.bytes_as::<DistillKlTileParams>(5)?;
        let rows = p.rows as usize;
        let cv = p.chunk_v as usize;
        let k = p.top_k as usize;
        let z_tile = args.buffer_slice::<bf16>(0, rows * cv)?;
        let row_max = args.buffer_mut_slice::<f32>(1, rows)?;
        let row_sum = args.buffer_mut_slice::<f32>(2, rows)?;
        let topk_vals = args.buffer_mut_slice::<f32>(3, rows * k)?;
        let topk_ids = args.buffer_mut_slice::<u32>(4, rows * k)?;
        let inv_t = 1.0 / p.temperature;

        for r in 0..rows {
            let base = r * cv;
            let mut tm = -1e30_f32;
            for j in 0..cv {
                let s = apply_softcap(z_tile[base + j].to_f32(), p.softcap) * inv_t;
                tm = tm.max(s);
            }
            let mut ts = 0.0_f32;
            for j in 0..cv {
                let s = apply_softcap(z_tile[base + j].to_f32(), p.softcap) * inv_t;
                ts += (s - tm).exp();
            }
            if p.is_first != 0 {
                row_max[r] = tm;
                row_sum[r] = ts;
            } else {
                let pm = row_max[r];
                let ps = row_sum[r];
                let nm = pm.max(tm);
                row_max[r] = nm;
                row_sum[r] = ps * (pm - nm).exp() + ts * (tm - nm).exp();
            }

            let tk_base = r * k;
            if p.is_first != 0 {
                for m in 0..k {
                    topk_vals[tk_base + m] = -1e38;
                    topk_ids[tk_base + m] = DISTILL_IGNORE_ID;
                }
            }
            let find_min = |vals: &[f32]| -> (f32, usize) {
                let mut mv = vals[0];
                let mut ms = 0_usize;
                for (m, &v) in vals.iter().enumerate().skip(1) {
                    if v < mv {
                        mv = v;
                        ms = m;
                    }
                }
                (mv, ms)
            };
            let (mut min_val, mut min_slot) = find_min(&topk_vals[tk_base..tk_base + k]);
            if tm <= min_val {
                continue;
            }
            let mut prev_key = 0_u32;
            let mut prev_col = 0_usize;
            let mut has_prev = false;
            for _ in 0..k {
                let mut best_k = 0_u32;
                let mut best_c = usize::MAX;
                let mut best_v = -1e38_f32;
                for j in 0..cv {
                    let s = apply_softcap(z_tile[base + j].to_f32(), p.softcap) * inv_t;
                    if !s.is_finite() || s <= min_val {
                        continue;
                    }
                    let key = f32_order_key(s);
                    if has_prev && (key > prev_key || (key == prev_key && j <= prev_col)) {
                        continue;
                    }
                    if best_c == usize::MAX || key > best_k || (key == best_k && j < best_c) {
                        best_k = key;
                        best_c = j;
                        best_v = s;
                    }
                }
                if best_c == usize::MAX || best_v <= min_val {
                    break;
                }
                topk_vals[tk_base + min_slot] = best_v;
                #[allow(clippy::cast_possible_truncation)]
                {
                    topk_ids[tk_base + min_slot] = p.v_offset + best_c as u32;
                }
                prev_key = best_k;
                prev_col = best_c;
                has_prev = true;
                (min_val, min_slot) = find_min(&topk_vals[tk_base..tk_base + k]);
            }
        }
        Ok(())
    });

    b.register("distill_teacher_topk_finalize_f32", |args| {
        let p = args.bytes_as::<DistillKlTileParams>(5)?;
        let rows = p.rows as usize;
        let k = p.top_k as usize;
        let row_max = args.buffer_slice::<f32>(0, rows)?;
        let row_sum = args.buffer_slice::<f32>(1, rows)?;
        let topk_probs = args.buffer_mut_slice::<f32>(2, rows * k)?;
        let topk_ids = args.buffer_mut_slice::<u32>(3, rows * k)?;
        let vmap = if p.has_vocab_map != 0 {
            args.buffer_slice::<u32>(4, p.vocab_map_len as usize)?
        } else {
            &[]
        };

        for r in 0..rows {
            let lse = row_max[r] + row_sum[r].max(1e-30).ln();
            let base = r * k;
            let mut p_sum = 0.0_f32;
            for m in 0..k {
                let mut id = topk_ids[base + m];
                if id == DISTILL_IGNORE_ID {
                    topk_probs[base + m] = 0.0;
                    continue;
                }
                if p.has_vocab_map != 0 {
                    id = vmap.get(id as usize).copied().unwrap_or(DISTILL_IGNORE_ID);
                    topk_ids[base + m] = id;
                    if id == DISTILL_IGNORE_ID {
                        topk_probs[base + m] = 0.0;
                        continue;
                    }
                }
                let prob = (topk_probs[base + m] - lse).exp();
                topk_probs[base + m] = prob;
                p_sum += prob;
            }
            if p.renormalize_topk != 0 && p_sum > 0.0 {
                let inv_sum = 1.0 / p_sum;
                for m in 0..k {
                    topk_probs[base + m] *= inv_sum;
                }
            }
        }
        Ok(())
    });

    b.register("audio_conv_reorder_fwd_bf16", |args| {
        let p = args.bytes_as::<crate::audio::AudioConvReorderBwdParams>(2)?;
        let (bb, ff, tt, cc) = (p.b as usize, p.f as usize, p.t as usize, p.c as usize);
        let total = bb * ff * tt * cc;
        let inp = args.buffer_slice::<bf16>(0, total)?;
        let out = args.buffer_mut_slice::<bf16>(1, total)?;
        let total_cf = cc * ff;
        for bi in 0..bb {
            for ti in 0..tt {
                let bt = bi * tt + ti;
                for ci in 0..cc {
                    for fi in 0..ff {
                        let cf = ci * ff + fi;
                        let src = (((bi * ff + fi) * tt + ti) * cc) + ci;
                        out[bt * total_cf + cf] = inp[src];
                    }
                }
            }
        }
        Ok(())
    });

    b.register("audio_conv_reorder_bwd_bf16", |args| {
        let p = args.bytes_as::<crate::audio::AudioConvReorderBwdParams>(2)?;
        let (bb, ff, tt, cc) = (p.b as usize, p.f as usize, p.t as usize, p.c as usize);
        let total = bb * ff * tt * cc;
        let d_out = args.buffer_slice::<bf16>(0, total)?;
        let d_inp = args.buffer_mut_slice::<bf16>(1, total)?;
        let total_cf = cc * ff;
        for bi in 0..bb {
            for ti in 0..tt {
                let bt = bi * tt + ti;
                for ci in 0..cc {
                    for fi in 0..ff {
                        let cf = ci * ff + fi;
                        let dst = (((bi * ff + fi) * tt + ti) * cc) + ci;
                        d_inp[dst] = d_out[bt * total_cf + cf];
                    }
                }
            }
        }
        Ok(())
    });
}
