//! CPU implementations of zero-sync fused gradient clip/guard and FP32/Q8 AdamW kernels
//! (`clade:DES-545` §2.3 #6, `clade:PLAN-125` PR-1.2).
#![forbid(unsafe_code)]

use rayon::prelude::*;
use tensa_cpu::CpuLibraryBuilder;

use crate::optim_fused::{
    OPTIM_Q8_BLOCK_SIZE, OptimAdamWGuardedParams, OptimGuardParams, OptimNormParams,
    OptimScaleParams, OptimStepParams,
};

/// Registers zero-sync fused optimizer & gradient-clip CPU kernels into `b`.
pub(crate) fn register_optim_fused_kernels(b: &mut CpuLibraryBuilder) {
    b.register("grad_norm_sq_and_inf_f32", |args| {
        let p: OptimNormParams = args.bytes_as(2)?;
        let count = p.count as usize;
        let grad = args.buffer_slice::<f32>(0, count)?;
        let stats = args.buffer_mut_slice::<u32>(1, 2)?;
        let (local_sum, flags) = grad
            .par_chunks(4096)
            .map(|chunk| {
                let mut acc = 0.0_f64;
                let mut fl = 0u32;
                for &v in chunk {
                    if v.is_finite() {
                        acc += f64::from(v) * f64::from(v);
                    } else if v.is_nan() {
                        fl |= 2;
                    } else {
                        fl |= 1;
                    }
                }
                (acc, fl)
            })
            .reduce(|| (0.0_f64, 0u32), |a, b| (a.0 + b.0, a.1 | b.1));
        let prev = f32::from_bits(stats[0]);
        let next = (f64::from(prev) + local_sum) as f32;
        stats[0] = next.to_bits();
        let mut out_flags = flags;
        if next.is_nan() {
            out_flags |= 2;
        } else if next.is_infinite() {
            out_flags |= 1;
        }
        if out_flags != 0 {
            stats[1] |= out_flags;
        }
        Ok(())
    });

    b.register("finalize_clip_and_guard_f32", |args| {
        let p: OptimGuardParams = args.bytes_as(2)?;
        let stats = args.buffer_slice::<u32>(0, 2)?;
        let ctrl = args.buffer_mut_slice::<u32>(1, 2)?;
        let norm_sq = f32::from_bits(stats[0]);
        let found_inf = stats[1];
        if found_inf != 0 || !norm_sq.is_finite() || norm_sq < 0.0 {
            ctrl[0] = 0.0_f32.to_bits();
            ctrl[1] = 1;
            return Ok(());
        }
        let total_norm = norm_sq.sqrt() * p.loss_inv_scale;
        if !total_norm.is_finite() {
            ctrl[0] = 0.0_f32.to_bits();
            ctrl[1] = 1;
            return Ok(());
        }
        let clip_coef = if p.max_norm > 0.0 && total_norm > p.max_norm {
            (p.max_norm / (total_norm + p.eps)) * p.loss_inv_scale
        } else {
            p.loss_inv_scale
        };
        ctrl[0] = clip_coef.to_bits();
        ctrl[1] = 0;
        Ok(())
    });

    b.register("scale_grad_guarded_f32", |args| {
        let p: OptimScaleParams = args.bytes_as(2)?;
        let count = p.count as usize;
        let grad = args.buffer_mut_slice::<f32>(0, count)?;
        let ctrl = args.buffer_slice::<u32>(1, 2)?;
        if ctrl[1] != 0 {
            return Ok(());
        }
        let scale = f32::from_bits(ctrl[0]);
        if (scale - 1.0).abs() > 0.0 {
            grad.par_iter_mut().for_each(|v| *v *= scale);
        }
        Ok(())
    });

    b.register("advance_adamw_step_guarded_f32", |args| {
        let p: OptimStepParams = args.bytes_as(2)?;
        let ctrl = args.buffer_mut_slice::<u32>(0, 4)?;
        let step_buf = args.buffer_mut_slice::<u32>(1, 1)?;
        if ctrl[1] != 0 {
            return Ok(());
        }
        let t = step_buf[0].wrapping_add(1);
        step_buf[0] = t;
        let tf = t as f32;
        let bc1 = 1.0 - p.beta1.powf(tf);
        let bc2 = 1.0 - p.beta2.powf(tf);
        ctrl[2] = (1.0 / bc1).to_bits();
        ctrl[3] = (1.0 / bc2).to_bits();
        Ok(())
    });

    b.register("adamw_fp32_guarded_f32", |args| {
        let p: OptimAdamWGuardedParams = args.bytes_as(5)?;
        let count = p.count as usize;
        let (clip_coef, skip, bc1_inv, bc2_inv, eff_lr) = if p.use_ctrl >= 3 {
            let ctrl = args.buffer_slice::<u32>(4, 5)?;
            (
                f32::from_bits(ctrl[0]),
                ctrl[1] != 0,
                f32::from_bits(ctrl[2]),
                f32::from_bits(ctrl[3]),
                f32::from_bits(ctrl[4]) * p.lr,
            )
        } else if p.use_ctrl == 2 {
            let ctrl = args.buffer_slice::<u32>(4, 4)?;
            (
                f32::from_bits(ctrl[0]),
                ctrl[1] != 0,
                f32::from_bits(ctrl[2]),
                f32::from_bits(ctrl[3]),
                p.lr,
            )
        } else if p.use_ctrl != 0 {
            let ctrl = args.buffer_slice::<u32>(4, 2)?;
            (
                f32::from_bits(ctrl[0]),
                ctrl[1] != 0,
                p.bc1_inv,
                p.bc2_inv,
                p.lr,
            )
        } else {
            (1.0_f32, false, p.bc1_inv, p.bc2_inv, p.lr)
        };
        if skip {
            return Ok(());
        }
        let param = args.buffer_mut_slice::<f32>(0, count)?;
        let grad = args.buffer_slice::<f32>(1, count)?;
        let m = args.buffer_mut_slice::<f32>(2, count)?;
        let v = args.buffer_mut_slice::<f32>(3, count)?;
        let decay = 1.0 - eff_lr * p.weight_decay;
        let one_minus_b1 = 1.0 - p.beta1;
        let one_minus_b2 = 1.0 - p.beta2;
        param
            .par_iter_mut()
            .zip(grad.par_iter())
            .zip(m.par_iter_mut())
            .zip(v.par_iter_mut())
            .for_each(|(((pv, &gv), mv), vv)| {
                let g = gv * clip_coef;
                let mn = p.beta1.mul_add(*mv, one_minus_b1 * g);
                let vn = p.beta2.mul_add(*vv, one_minus_b2 * g * g);
                *mv = mn;
                *vv = vn;
                let m_hat = mn * bc1_inv;
                let v_hat = vn * bc2_inv;
                *pv = (*pv * decay) - eff_lr * m_hat / (v_hat.sqrt() + p.eps);
            });
        Ok(())
    });

    b.register("adamw_q8_guarded_f32", |args| {
        let p: OptimAdamWGuardedParams = args.bytes_as(7)?;
        let count = p.count as usize;
        let n_blocks = count.div_ceil(OPTIM_Q8_BLOCK_SIZE);
        let (clip_coef, skip, bc1_inv, bc2_inv, eff_lr) = if p.use_ctrl >= 3 {
            let ctrl = args.buffer_slice::<u32>(6, 5)?;
            (
                f32::from_bits(ctrl[0]),
                ctrl[1] != 0,
                f32::from_bits(ctrl[2]),
                f32::from_bits(ctrl[3]),
                f32::from_bits(ctrl[4]) * p.lr,
            )
        } else if p.use_ctrl == 2 {
            let ctrl = args.buffer_slice::<u32>(6, 4)?;
            (
                f32::from_bits(ctrl[0]),
                ctrl[1] != 0,
                f32::from_bits(ctrl[2]),
                f32::from_bits(ctrl[3]),
                p.lr,
            )
        } else if p.use_ctrl != 0 {
            let ctrl = args.buffer_slice::<u32>(6, 2)?;
            (
                f32::from_bits(ctrl[0]),
                ctrl[1] != 0,
                p.bc1_inv,
                p.bc2_inv,
                p.lr,
            )
        } else {
            (1.0_f32, false, p.bc1_inv, p.bc2_inv, p.lr)
        };
        if skip {
            return Ok(());
        }
        let param = args.buffer_mut_slice::<f32>(0, count)?;
        let grad = args.buffer_slice::<f32>(1, count)?;
        let m_q = args.buffer_mut_slice::<i8>(2, count)?;
        let m_scales = args.buffer_mut_slice::<f32>(3, n_blocks)?;
        let v_sqrt_q = args.buffer_mut_slice::<u8>(4, count)?;
        let v_scales = args.buffer_mut_slice::<f32>(5, n_blocks)?;

        let decay = 1.0 - eff_lr * p.weight_decay;
        let one_minus_b1 = 1.0 - p.beta1;
        let one_minus_b2 = 1.0 - p.beta2;

        param
            .par_chunks_mut(OPTIM_Q8_BLOCK_SIZE)
            .zip(grad.par_chunks(OPTIM_Q8_BLOCK_SIZE))
            .zip(m_q.par_chunks_mut(OPTIM_Q8_BLOCK_SIZE))
            .zip(v_sqrt_q.par_chunks_mut(OPTIM_Q8_BLOCK_SIZE))
            .zip(m_scales.par_iter_mut())
            .zip(v_scales.par_iter_mut())
            .for_each(|(((((p_blk, g_blk), mq_blk), vq_blk), ms), vs)| {
                let old_ms = *ms * (1.0 / 127.0);
                let old_vs = *vs * (1.0 / 255.0);
                let len = p_blk.len();
                let mut m_tmp = [0.0_f32; OPTIM_Q8_BLOCK_SIZE];
                let mut s_tmp = [0.0_f32; OPTIM_Q8_BLOCK_SIZE];
                let mut m_amax = 0.0_f32;
                let mut s_amax = 0.0_f32;

                for i in 0..len {
                    let g = g_blk[i] * clip_coef;
                    let m_old = f32::from(mq_blk[i]) * old_ms;
                    let s_old = f32::from(vq_blk[i]) * old_vs;
                    let v_old = s_old * s_old;
                    let m_new = p.beta1.mul_add(m_old, one_minus_b1 * g);
                    let v_new = p.beta2.mul_add(v_old, one_minus_b2 * g * g);
                    let s_new = v_new.max(0.0).sqrt();
                    let m_hat = m_new * bc1_inv;
                    let v_hat = v_new * bc2_inv;
                    p_blk[i] = (p_blk[i] * decay) - eff_lr * m_hat / (v_hat.sqrt() + p.eps);
                    m_tmp[i] = m_new;
                    s_tmp[i] = s_new;
                    m_amax = m_amax.max(m_new.abs());
                    s_amax = s_amax.max(s_new);
                }

                *ms = m_amax;
                *vs = s_amax;
                let inv_ms = if m_amax > 0.0 { 127.0 / m_amax } else { 0.0 };
                let inv_vs = if s_amax > 0.0 { 255.0 / s_amax } else { 0.0 };
                for i in 0..len {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        mq_blk[i] = (m_tmp[i] * inv_ms).round().clamp(-127.0, 127.0) as i8;
                    }
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        vq_blk[i] = (s_tmp[i] * inv_vs).round().clamp(0.0, 255.0) as u8;
                    }
                }
            });
        Ok(())
    });
}
