//! CPU implementations of Group-STE QAT kernels (`clade:DES-545` §2.3 #1, D2).
//!
//! Bit-exact with `crates/core/src/quant.rs:536-590`, `crates/ops/shaders/qat_ste.metal`, and
//! `crates/ops/cuda/qat_ste.cu`.
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_cpu::CpuLibraryBuilder;

use crate::qat::{GroupQatParams, QatSteBwdParams};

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
}
