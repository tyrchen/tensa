//! CPU reference implementation of Gemma 4 training forward & backward kernels
//! (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.1).
#![forbid(unsafe_code)]

use tensa_cpu::CpuLibraryBuilder;

use crate::gemma4_bwd::{AxialRope2dParams, ClampActParams, PartialRopeParams};

pub(crate) fn register_gemma4_bwd_kernels(b: &mut CpuLibraryBuilder) {
    b.register("gemma4_partial_rope_fwd_f32", |args| {
        let p = args.bytes_as::<PartialRopeParams>(2)?;
        let n_bh = (p.num_seqs as usize) * (p.num_heads as usize);
        let s_len = p.seq_len as usize;
        let d = p.head_dim as usize;
        let half_d = d / 2;
        let rot = p.rotary_dim as usize;
        let half_rot = rot / 2;
        let total = n_bh * s_len * d;
        let x = args.buffer_slice::<f32>(0, total)?;
        let y = args.buffer_mut_slice::<f32>(1, total)?;

        for bh in 0..n_bh {
            for s in 0..s_len {
                let base = (bh * s_len + s) * d;
                let pos = (s + p.pos_offset as usize) as f32;
                for i in 0..half_rot {
                    let exponent = -2.0 * (i as f32) / (d as f32);
                    let angle = pos * p.rope_theta.powf(exponent);
                    let (sn, c) = angle.sin_cos();
                    let x0 = x[base + i];
                    let x1 = x[base + i + half_d];
                    y[base + i] = x0 * c - x1 * sn;
                    y[base + i + half_d] = x1 * c + x0 * sn;
                }
                for i in half_rot..half_d {
                    y[base + i] = x[base + i];
                    y[base + i + half_d] = x[base + i + half_d];
                }
            }
        }
        Ok(())
    });

    b.register("gemma4_partial_rope_bwd_f32", |args| {
        let p = args.bytes_as::<PartialRopeParams>(2)?;
        let n_bh = (p.num_seqs as usize) * (p.num_heads as usize);
        let s_len = p.seq_len as usize;
        let d = p.head_dim as usize;
        let half_d = d / 2;
        let rot = p.rotary_dim as usize;
        let half_rot = rot / 2;
        let total = n_bh * s_len * d;
        let dy = args.buffer_slice::<f32>(0, total)?;
        let dx = args.buffer_mut_slice::<f32>(1, total)?;

        for bh in 0..n_bh {
            for s in 0..s_len {
                let base = (bh * s_len + s) * d;
                let pos = (s + p.pos_offset as usize) as f32;
                for i in 0..half_rot {
                    let exponent = -2.0 * (i as f32) / (d as f32);
                    let angle = pos * p.rope_theta.powf(exponent);
                    let (sn, c) = angle.sin_cos();
                    let g0 = dy[base + i];
                    let g1 = dy[base + i + half_d];
                    dx[base + i] = g0 * c + g1 * sn;
                    dx[base + i + half_d] = g1 * c - g0 * sn;
                }
                for i in half_rot..half_d {
                    dx[base + i] = dy[base + i];
                    dx[base + i + half_d] = dy[base + i + half_d];
                }
            }
        }
        Ok(())
    });

    b.register("gemma4_axial_rope_2d_fwd_f32", |args| {
        let p = args.bytes_as::<AxialRope2dParams>(4)?;
        let n_bh = (p.batch as usize) * (p.num_heads as usize);
        let n_p = p.num_patches as usize;
        let d = p.head_dim as usize;
        let half_d = d / 2;
        let quarter_d = d / 4;
        let total = n_bh * n_p * d;
        let x = args.buffer_slice::<f32>(0, total)?;
        let pos_x = args.buffer_slice::<f32>(1, n_p)?;
        let pos_y = args.buffer_slice::<f32>(2, n_p)?;
        let y = args.buffer_mut_slice::<f32>(3, total)?;

        for bh in 0..n_bh {
            for patch in 0..n_p {
                let base = (bh * n_p + patch) * d;
                for i in 0..quarter_d {
                    let exponent = -2.0 * (i as f32) / (half_d as f32);
                    let inv_freq = p.rope_theta.powf(exponent);
                    let (sx, cx) = (pos_x[patch] * inv_freq).sin_cos();
                    let x0 = x[base + i];
                    let x1 = x[base + i + quarter_d];
                    y[base + i] = x0 * cx - x1 * sx;
                    y[base + i + quarter_d] = x1 * cx + x0 * sx;

                    let (sy, cy) = (pos_y[patch] * inv_freq).sin_cos();
                    let y0 = x[base + half_d + i];
                    let y1 = x[base + half_d + i + quarter_d];
                    y[base + half_d + i] = y0 * cy - y1 * sy;
                    y[base + half_d + i + quarter_d] = y1 * cy + y0 * sy;
                }
            }
        }
        Ok(())
    });

    b.register("gemma4_axial_rope_2d_bwd_f32", |args| {
        let p = args.bytes_as::<AxialRope2dParams>(4)?;
        let n_bh = (p.batch as usize) * (p.num_heads as usize);
        let n_p = p.num_patches as usize;
        let d = p.head_dim as usize;
        let half_d = d / 2;
        let quarter_d = d / 4;
        let total = n_bh * n_p * d;
        let dy = args.buffer_slice::<f32>(0, total)?;
        let pos_x = args.buffer_slice::<f32>(1, n_p)?;
        let pos_y = args.buffer_slice::<f32>(2, n_p)?;
        let dx = args.buffer_mut_slice::<f32>(3, total)?;

        for bh in 0..n_bh {
            for patch in 0..n_p {
                let base = (bh * n_p + patch) * d;
                for i in 0..quarter_d {
                    let exponent = -2.0 * (i as f32) / (half_d as f32);
                    let inv_freq = p.rope_theta.powf(exponent);
                    let (sx, cx) = (pos_x[patch] * inv_freq).sin_cos();
                    let g0 = dy[base + i];
                    let g1 = dy[base + i + quarter_d];
                    dx[base + i] = g0 * cx + g1 * sx;
                    dx[base + i + quarter_d] = g1 * cx - g0 * sx;

                    let (sy, cy) = (pos_y[patch] * inv_freq).sin_cos();
                    let gy0 = dy[base + half_d + i];
                    let gy1 = dy[base + half_d + i + quarter_d];
                    dx[base + half_d + i] = gy0 * cy + gy1 * sy;
                    dx[base + half_d + i + quarter_d] = gy1 * cy - gy0 * sy;
                }
            }
        }
        Ok(())
    });

    b.register("gemma4_clamp_act_fwd_f32", |args| {
        let p = args.bytes_as::<ClampActParams>(2)?;
        let n = p.count as usize;
        let x = args.buffer_slice::<f32>(0, n)?;
        let y = args.buffer_mut_slice::<f32>(1, n)?;
        y.copy_from_slice(x);
        tensa_cpu_kernels::simd::clamp_inplace(y, p.min_val, p.max_val);
        Ok(())
    });

    b.register("gemma4_clamp_act_bwd_f32", |args| {
        let p = args.bytes_as::<ClampActParams>(3)?;
        let n = p.count as usize;
        let x = args.buffer_slice::<f32>(0, n)?;
        let dy = args.buffer_slice::<f32>(1, n)?;
        let dx = args.buffer_mut_slice::<f32>(2, n)?;
        for i in 0..n {
            let v = x[i];
            dx[i] = if v >= p.min_val && v <= p.max_val {
                dy[i]
            } else {
                0.0
            };
        }
        Ok(())
    });
}
