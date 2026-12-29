//! CPU implementations of Group-STE QAT kernels (`clade:DES-545` §2.3 #1, D2).
//!
//! Bit-exact with `crates/core/src/quant.rs:536-590`, `crates/ops/shaders/qat_ste.metal`, and
//! `crates/ops/cuda/qat_ste.cu`.
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_cpu::CpuLibraryBuilder;

use crate::{
    qat::{GroupQatParams, QatSteBwdParams},
    vq4d_qat::Vq4dQatParams,
};

const QAT_SCALE_EPS: f32 = 1e-7;

#[inline(always)]
fn bf16_round_f32(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

#[inline]
fn compute_group_params(
    w_min: f32,
    w_max: f32,
    bits: u32,
    scheme: u32,
) -> (f32, f32, f32, f32, f32) {
    if scheme == 0 {
        // MLX-affine (exact match to `tensa_core::quant::quantize_bf16_mlx_affine`).
        let n_bins = ((1u32 << bits) - 1) as f32;
        let min_is_edge = w_min.abs() > w_max.abs();
        let mag = ((w_max - w_min) / n_bins).max(QAT_SCALE_EPS);
        let (raw_scale, edge) = if min_is_edge {
            (mag, w_min)
        } else {
            (-mag, w_max)
        };
        let q0 = (edge / raw_scale).round();
        let (scale_f, bias_f) = if q0 == 0.0 {
            (raw_scale, 0.0)
        } else {
            (edge / q0, edge)
        };
        let step = bf16_round_f32(scale_f);
        let offset = bf16_round_f32(bias_f);
        let inv_step = if step.abs() > 0.0 { 1.0 / step } else { 0.0 };
        (step, offset, inv_step, 0.0, n_bins)
    } else {
        // Symmetric signed quantization `q ∈ [-qmax, qmax]`.
        let qmax = ((1u32 << (bits - 1)) - 1).max(1) as f32;
        let amax = w_min.abs().max(w_max.abs());
        let step = (amax / qmax).max(QAT_SCALE_EPS);
        let inv_step = 1.0 / step;
        (step, 0.0, inv_step, -qmax, qmax)
    }
}

/// Registers CPU Group-STE QAT forward and backward kernels into `b`.
pub(crate) fn register_qat_kernels(b: &mut CpuLibraryBuilder) {
    b.register("fake_quantize_group_ste_fwd_f32", |args| {
        let p: GroupQatParams = args.bytes_as(3)?;
        let num_groups = p.num_groups as usize;
        let gs = p.group_size as usize;
        let total = num_groups * gs;
        let words_per_group = gs / 32;
        let src = args.buffer_slice::<f32>(0, total)?;
        let dst = args.buffer_mut_slice::<f32>(1, total)?;
        let write_mask = p.write_mask != 0;
        let mask_words = if write_mask {
            num_groups * words_per_group
        } else {
            0
        };
        let mask = args.buffer_mut_slice::<u32>(2, mask_words)?;

        if write_mask {
            dst.par_chunks_mut(gs)
                .zip(mask.par_chunks_mut(words_per_group))
                .enumerate()
                .for_each(|(g, (dst_g, mask_g))| {
                    let src_g = &src[g * gs..(g + 1) * gs];
                    let mut w_min = f32::INFINITY;
                    let mut w_max = f32::NEG_INFINITY;
                    for &v in src_g {
                        w_min = w_min.min(v);
                        w_max = w_max.max(v);
                    }
                    let (step, offset, inv_step, q_lo, q_hi) =
                        compute_group_params(w_min, w_max, p.bits, p.scheme);
                    for (w_idx, mask_slot) in mask_g.iter_mut().enumerate().take(words_per_group) {
                        let mut bits_word = 0u32;
                        for lane in 0..32 {
                            let j = w_idx * 32 + lane;
                            let v = src_g[j];
                            let q_raw = ((v - offset) * inv_step).round();
                            if q_raw >= q_lo && q_raw <= q_hi {
                                bits_word |= 1u32 << lane;
                            }
                            let q = q_raw.clamp(q_lo, q_hi);
                            dst_g[j] = step.mul_add(q, offset);
                        }
                        *mask_slot = bits_word;
                    }
                });
        } else {
            dst.par_chunks_mut(gs).enumerate().for_each(|(g, dst_g)| {
                let src_g = &src[g * gs..(g + 1) * gs];
                let mut w_min = f32::INFINITY;
                let mut w_max = f32::NEG_INFINITY;
                for &v in src_g {
                    w_min = w_min.min(v);
                    w_max = w_max.max(v);
                }
                let (step, offset, inv_step, q_lo, q_hi) =
                    compute_group_params(w_min, w_max, p.bits, p.scheme);
                for (o, &v) in dst_g.iter_mut().zip(src_g.iter()) {
                    let q = ((v - offset) * inv_step).round().clamp(q_lo, q_hi);
                    *o = step.mul_add(q, offset);
                }
            });
        }
        Ok(())
    });

    b.register("fake_quantize_group_ste_fwd_bf16", |args| {
        let p: GroupQatParams = args.bytes_as(3)?;
        let num_groups = p.num_groups as usize;
        let gs = p.group_size as usize;
        let total = num_groups * gs;
        let words_per_group = gs / 32;
        let src = args.buffer_slice::<bf16>(0, total)?;
        let dst = args.buffer_mut_slice::<bf16>(1, total)?;
        let write_mask = p.write_mask != 0;
        let mask_words = if write_mask {
            num_groups * words_per_group
        } else {
            0
        };
        let mask = args.buffer_mut_slice::<u32>(2, mask_words)?;

        if write_mask {
            dst.par_chunks_mut(gs)
                .zip(mask.par_chunks_mut(words_per_group))
                .enumerate()
                .for_each(|(g, (dst_g, mask_g))| {
                    let src_g = &src[g * gs..(g + 1) * gs];
                    let mut w_min = f32::INFINITY;
                    let mut w_max = f32::NEG_INFINITY;
                    for &vb in src_g {
                        let v = vb.to_f32();
                        w_min = w_min.min(v);
                        w_max = w_max.max(v);
                    }
                    let (step, offset, inv_step, q_lo, q_hi) =
                        compute_group_params(w_min, w_max, p.bits, p.scheme);
                    for (w_idx, mask_slot) in mask_g.iter_mut().enumerate().take(words_per_group) {
                        let mut bits_word = 0u32;
                        for lane in 0..32 {
                            let j = w_idx * 32 + lane;
                            let v = src_g[j].to_f32();
                            let q_raw = ((v - offset) * inv_step).round();
                            if q_raw >= q_lo && q_raw <= q_hi {
                                bits_word |= 1u32 << lane;
                            }
                            let q = q_raw.clamp(q_lo, q_hi);
                            dst_g[j] = bf16::from_f32(step.mul_add(q, offset));
                        }
                        *mask_slot = bits_word;
                    }
                });
        } else {
            dst.par_chunks_mut(gs).enumerate().for_each(|(g, dst_g)| {
                let src_g = &src[g * gs..(g + 1) * gs];
                let mut w_min = f32::INFINITY;
                let mut w_max = f32::NEG_INFINITY;
                for &vb in src_g {
                    let v = vb.to_f32();
                    w_min = w_min.min(v);
                    w_max = w_max.max(v);
                }
                let (step, offset, inv_step, q_lo, q_hi) =
                    compute_group_params(w_min, w_max, p.bits, p.scheme);
                for (o, &vb) in dst_g.iter_mut().zip(src_g.iter()) {
                    let v = vb.to_f32();
                    let q = ((v - offset) * inv_step).round().clamp(q_lo, q_hi);
                    *o = bf16::from_f32(step.mul_add(q, offset));
                }
            });
        }
        Ok(())
    });

    b.register("fake_quantize_ste_bwd_f32", |args| {
        let p: QatSteBwdParams = args.bytes_as(3)?;
        let count = p.count as usize;
        let apply_mask = p.apply_mask != 0;
        let grad_out = args.buffer_slice::<f32>(0, count)?;
        let mask_words = if apply_mask { count.div_ceil(32) } else { 0 };
        let mask = args.buffer_slice::<u32>(1, mask_words)?;
        let grad_in = args.buffer_mut_slice::<f32>(2, count)?;

        if apply_mask {
            grad_in.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let bit = (mask[i >> 5] >> (i & 31)) & 1u32;
                *dst = if bit != 0 { grad_out[i] } else { 0.0 };
            });
        } else {
            grad_in.copy_from_slice(grad_out);
        }
        Ok(())
    });

    b.register("fake_quantize_ste_bwd_bf16", |args| {
        let p: QatSteBwdParams = args.bytes_as(3)?;
        let count = p.count as usize;
        let apply_mask = p.apply_mask != 0;
        let grad_out = args.buffer_slice::<bf16>(0, count)?;
        let mask_words = if apply_mask { count.div_ceil(32) } else { 0 };
        let mask = args.buffer_slice::<u32>(1, mask_words)?;
        let grad_in = args.buffer_mut_slice::<bf16>(2, count)?;

        if apply_mask {
            grad_in.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let bit = (mask[i >> 5] >> (i & 31)) & 1u32;
                *dst = if bit != 0 {
                    grad_out[i]
                } else {
                    bf16::from_bits(0)
                };
            });
        } else {
            grad_in.copy_from_slice(grad_out);
        }
        Ok(())
    });

    b.register("vq4d_ste_fwd_f32", |args| {
        let p: Vq4dQatParams = args.bytes_as(7)?;
        let rows = p.rows as usize;
        let cols = p.cols as usize;
        let eff_gs = if p.group_size == 0 {
            cols
        } else {
            p.group_size as usize
        };
        let k1 = p.k1 as usize;
        let k2 = p.k2 as usize;
        let zero_c = p.zero_centroid != 0;
        let total = rows * cols;
        let num_groups = rows * (cols / eff_gs);
        let vecs_per_group = eff_gs / 4;
        let n_vecs = rows * (cols / 4);

        let w = args.buffer_slice::<f32>(0, total)?;
        let c1 = args.buffer_slice::<f32>(1, k1 * 4)?;
        let c2 = args.buffer_slice::<f32>(2, k2 * 4)?;
        let w_q = args.buffer_mut_slice::<f32>(3, total)?;
        let scales = args.buffer_mut_slice::<f32>(4, num_groups)?;
        let idx1 = args.buffer_mut_slice::<u32>(5, n_vecs)?;
        let idx2 = args.buffer_mut_slice::<u32>(6, if k2 > 0 { n_vecs } else { 0 })?;

        let mut cb1 = vec![[0.0_f32; 4]; k1];
        for k in 0..k1 {
            if !(zero_c && k == 0) {
                cb1[k] = [c1[k * 4], c1[k * 4 + 1], c1[k * 4 + 2], c1[k * 4 + 3]];
            }
        }
        let mut cb2 = vec![[0.0_f32; 4]; k2];
        for j in 0..k2 {
            if !(zero_c && j == 0) {
                cb2[j] = [c2[j * 4], c2[j * 4 + 1], c2[j * 4 + 2], c2[j * 4 + 3]];
            }
        }

        let quant_group = |g: usize,
                           wq_g: &mut [f32],
                           sc_slot: &mut f32,
                           i1_g: &mut [u32],
                           mut i2_g: Option<&mut [u32]>| {
            let w_g = &w[g * eff_gs..(g + 1) * eff_gs];
            let mut amax = 0.0_f32;
            for &val in w_g {
                amax = amax.max(val.abs());
            }
            let scale = amax.max(QAT_SCALE_EPS);
            let inv_scale = 1.0_f32 / scale;
            *sc_slot = scale;

            for v in 0..vecs_per_group {
                let b = v * 4;
                let wn = [
                    w_g[b] * inv_scale,
                    w_g[b + 1] * inv_scale,
                    w_g[b + 2] * inv_scale,
                    w_g[b + 3] * inv_scale,
                ];
                let mut best_k = 0usize;
                let mut best_d = f32::INFINITY;
                for (k, ck) in cb1.iter().enumerate() {
                    let d0 = wn[0] - ck[0];
                    let d1 = wn[1] - ck[1];
                    let d2 = wn[2] - ck[2];
                    let d3 = wn[3] - ck[3];
                    let dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                    if dist < best_d {
                        best_d = dist;
                        best_k = k;
                    }
                }
                i1_g[v] = best_k as u32;
                let mut q = cb1[best_k];

                if k2 > 0 {
                    let res = [wn[0] - q[0], wn[1] - q[1], wn[2] - q[2], wn[3] - q[3]];
                    let mut best_j = 0usize;
                    let mut best_d2 = f32::INFINITY;
                    for (j, cj) in cb2.iter().enumerate() {
                        let d0 = res[0] - cj[0];
                        let d1 = res[1] - cj[1];
                        let d2 = res[2] - cj[2];
                        let d3 = res[3] - cj[3];
                        let dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                        if dist < best_d2 {
                            best_d2 = dist;
                            best_j = j;
                        }
                    }
                    if let Some(i2_slice) = i2_g.as_deref_mut() {
                        i2_slice[v] = best_j as u32;
                    }
                    let c2_v = cb2[best_j];
                    q[0] += c2_v[0];
                    q[1] += c2_v[1];
                    q[2] += c2_v[2];
                    q[3] += c2_v[3];
                }

                wq_g[b] = q[0] * scale;
                wq_g[b + 1] = q[1] * scale;
                wq_g[b + 2] = q[2] * scale;
                wq_g[b + 3] = q[3] * scale;
            }
        };

        if k2 > 0 {
            w_q.par_chunks_mut(eff_gs)
                .zip(scales.par_iter_mut())
                .zip(idx1.par_chunks_mut(vecs_per_group))
                .zip(idx2.par_chunks_mut(vecs_per_group))
                .enumerate()
                .for_each(|(g, (((wq_g, sc), i1_g), i2_g))| {
                    quant_group(g, wq_g, sc, i1_g, Some(i2_g));
                });
        } else {
            w_q.par_chunks_mut(eff_gs)
                .zip(scales.par_iter_mut())
                .zip(idx1.par_chunks_mut(vecs_per_group))
                .enumerate()
                .for_each(|(g, ((wq_g, sc), i1_g))| {
                    quant_group(g, wq_g, sc, i1_g, None);
                });
        }
        Ok(())
    });

    b.register("vq4d_ste_bwd_codebook_f32", |args| {
        let p: Vq4dQatParams = args.bytes_as(6)?;
        let rows = p.rows as usize;
        let cols = p.cols as usize;
        let eff_gs = if p.group_size == 0 {
            cols
        } else {
            p.group_size as usize
        };
        let k1 = p.k1 as usize;
        let k2 = p.k2 as usize;
        let zero_c = p.zero_centroid != 0;
        let total = rows * cols;
        let num_groups = rows * (cols / eff_gs);
        let vecs_per_group = eff_gs / 4;
        let n_vecs = rows * (cols / 4);

        let dy = args.buffer_slice::<f32>(0, total)?;
        let scales = args.buffer_slice::<f32>(1, num_groups)?;
        let idx1 = args.buffer_slice::<u32>(2, n_vecs)?;
        let idx2 = args.buffer_slice::<u32>(3, if k2 > 0 { n_vecs } else { 0 })?;
        let dc1 = args.buffer_mut_slice::<f32>(4, k1 * 4)?;
        let dc2 = args.buffer_mut_slice::<f32>(5, k2 * 4)?;

        dc1.par_chunks_mut(4).enumerate().for_each(|(k, dst)| {
            if zero_c && k == 0 {
                dst.fill(0.0);
                return;
            }
            let ku = k as u32;
            let mut acc = [0.0_f32; 4];
            for (i, &ix) in idx1.iter().enumerate() {
                if ix == ku {
                    let s = scales[i / vecs_per_group];
                    let b = i * 4;
                    acc[0] = s.mul_add(dy[b], acc[0]);
                    acc[1] = s.mul_add(dy[b + 1], acc[1]);
                    acc[2] = s.mul_add(dy[b + 2], acc[2]);
                    acc[3] = s.mul_add(dy[b + 3], acc[3]);
                }
            }
            dst.copy_from_slice(&acc);
        });

        if k2 > 0 {
            dc2.par_chunks_mut(4).enumerate().for_each(|(j, dst)| {
                if zero_c && j == 0 {
                    dst.fill(0.0);
                    return;
                }
                let ju = j as u32;
                let mut acc = [0.0_f32; 4];
                for (i, &ix) in idx2.iter().enumerate() {
                    if ix == ju {
                        let s = scales[i / vecs_per_group];
                        let b = i * 4;
                        acc[0] = s.mul_add(dy[b], acc[0]);
                        acc[1] = s.mul_add(dy[b + 1], acc[1]);
                        acc[2] = s.mul_add(dy[b + 2], acc[2]);
                        acc[3] = s.mul_add(dy[b + 3], acc[3]);
                    }
                }
                dst.copy_from_slice(&acc);
            });
        }
        Ok(())
    });
}
