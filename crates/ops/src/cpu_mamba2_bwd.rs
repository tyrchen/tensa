//! CPU reference implementation of Mamba-2 training forward & backward kernels
//! (`clade:DES-545` §2.3 #7, §4.4; `clade:PLAN-125` PR-5.2).
#![forbid(unsafe_code)]

use tensa_cpu::CpuLibraryBuilder;

use crate::mamba2_bwd::{
    MAMBA2_BWD_CHUNK_MAX, Mamba2ConvTrainParams, Mamba2GatedNormTrainParams, Mamba2SsdTrainParams,
};

#[allow(clippy::too_many_lines)]
pub(crate) fn register_mamba2_bwd_kernels(b: &mut CpuLibraryBuilder) {
    b.register("mamba2_conv1d_silu_fwd_f32", |args| {
        let p = args.bytes_as::<Mamba2ConvTrainParams>(5)?;
        let (bs, t_len, ch, k_sz) = (
            p.batch as usize,
            p.seq_len as usize,
            p.channels as usize,
            p.kernel_size as usize,
        );
        let total = bs * t_len * ch;
        let x = args.buffer_slice::<f32>(0, total)?;
        let w = args.buffer_slice::<f32>(1, ch * k_sz)?;
        let bias_len = args.buffer_bytes(2)?.len() / 4;
        let bias = args.buffer_slice::<f32>(2, bias_len)?;
        let pre = args.buffer_mut_slice::<f32>(3, total)?;
        let out = args.buffer_mut_slice::<f32>(4, total)?;

        for bi in 0..bs {
            let b_base = bi * t_len * ch;
            for t in 0..t_len {
                for c in 0..ch {
                    let mut acc = if p.has_bias != 0 { bias[c] } else { 0.0 };
                    for k in 0..k_sz {
                        let src_t = (t as isize) + (k as isize) + 1 - (k_sz as isize);
                        if src_t >= 0 {
                            acc =
                                x[b_base + (src_t as usize) * ch + c].mul_add(w[c * k_sz + k], acc);
                        }
                    }
                    let idx = b_base + t * ch + c;
                    pre[idx] = acc;
                    out[idx] = acc / (1.0 + (-acc).exp());
                }
            }
        }
        Ok(())
    });

    b.register("mamba2_conv1d_silu_bwd_dx_f32", |args| {
        let p = args.bytes_as::<Mamba2ConvTrainParams>(3)?;
        let total = (p.batch as usize) * (p.seq_len as usize) * (p.channels as usize);
        let pre = args.buffer_slice::<f32>(0, total)?;
        let dy = args.buffer_slice::<f32>(1, total)?;
        let d_pre = args.buffer_mut_slice::<f32>(2, total)?;
        for i in 0..total {
            let v = pre[i];
            let sig = 1.0 / (1.0 + (-v).exp());
            d_pre[i] = dy[i] * sig * (1.0 + v * (1.0 - sig));
        }
        Ok(())
    });

    b.register("mamba2_conv1d_silu_bwd_scatter_f32", |args| {
        let p = args.bytes_as::<Mamba2ConvTrainParams>(6)?;
        let (bs, t_len, ch, k_sz) = (
            p.batch as usize,
            p.seq_len as usize,
            p.channels as usize,
            p.kernel_size as usize,
        );
        let total = bs * t_len * ch;
        let d_pre = args.buffer_slice::<f32>(0, total)?;
        let x = args.buffer_slice::<f32>(1, total)?;
        let w = args.buffer_slice::<f32>(2, ch * k_sz)?;
        let dx = args.buffer_mut_slice::<f32>(3, total)?;
        let dw = args.buffer_mut_slice::<f32>(4, ch * k_sz)?;
        let db_len = args.buffer_bytes(5)?.len() / 4;
        let db = args.buffer_mut_slice::<f32>(5, db_len)?;

        for bi in 0..bs {
            let b_base = bi * t_len * ch;
            for t in 0..t_len {
                for c in 0..ch {
                    let mut gx = 0.0_f32;
                    for k in 0..k_sz {
                        let out_t = t + (k_sz - 1) - k;
                        if out_t < t_len {
                            gx = d_pre[b_base + out_t * ch + c].mul_add(w[c * k_sz + k], gx);
                        }
                    }
                    let idx = b_base + t * ch + c;
                    dx[idx] = gx;
                    let dp = d_pre[idx];
                    if p.has_bias != 0 {
                        db[c] += dp;
                    }
                    for k in 0..k_sz {
                        let src_t = (t as isize) + (k as isize) + 1 - (k_sz as isize);
                        if src_t >= 0 {
                            dw[c * k_sz + k] += dp * x[b_base + (src_t as usize) * ch + c];
                        }
                    }
                }
            }
        }
        Ok(())
    });

    b.register("mamba2_chunked_ssd_fwd_f32", |args| {
        let p = args.bytes_as::<Mamba2SsdTrainParams>(8)?;
        let (bs, t_len, nh, hd, ng, ns, csz, nc) = (
            p.batch as usize,
            p.seq_len as usize,
            p.num_heads as usize,
            p.head_dim as usize,
            p.n_groups as usize,
            p.n_state as usize,
            p.chunk_size as usize,
            p.num_chunks as usize,
        );
        let u = args.buffer_slice::<f32>(0, bs * t_len * nh * hd)?;
        let dt = args.buffer_slice::<f32>(1, bs * t_len * nh)?;
        let a_neg = args.buffer_slice::<f32>(2, nh * ns)?;
        let b_mat = args.buffer_slice::<f32>(3, bs * t_len * ng * ns)?;
        let c_mat = args.buffer_slice::<f32>(4, bs * t_len * ng * ns)?;
        let d_skip = args.buffer_slice::<f32>(5, nh)?;
        let chunk_states = args.buffer_mut_slice::<f32>(6, bs * nc * nh * hd * ns)?;
        let y_out = args.buffer_mut_slice::<f32>(7, bs * t_len * nh * hd)?;
        let hpg = nh / ng;

        for bi in 0..bs {
            for h in 0..nh {
                let g = h / hpg;
                let d_val = d_skip[h];
                for pd in 0..hd {
                    for n in 0..ns {
                        let a_val = a_neg[h * ns + n];
                        let mut h_state = 0.0_f32;
                        for t in 0..t_len {
                            if t.is_multiple_of(csz) {
                                let ci = t / csz;
                                let cs_idx = ((((bi * nc + ci) * nh + h) * hd + pd) * ns) + n;
                                chunk_states[cs_idx] = h_state;
                            }
                            let dt_idx = (bi * t_len + t) * nh + h;
                            let u_idx = dt_idx * hd + pd;
                            let bc_idx = ((bi * t_len + t) * ng + g) * ns + n;
                            let dt_v = dt[dt_idx];
                            let u_v = u[u_idx];
                            h_state = (dt_v * a_val)
                                .exp()
                                .mul_add(h_state, dt_v * b_mat[bc_idx] * u_v);
                            let mut contrib = c_mat[bc_idx] * h_state;
                            if n == 0 {
                                contrib = d_val.mul_add(u_v, contrib);
                            }
                            y_out[u_idx] += contrib;
                        }
                    }
                }
            }
        }
        Ok(())
    });

    b.register("mamba2_chunked_ssd_bwd_f32", |args| {
        let p = args.bytes_as::<Mamba2SsdTrainParams>(14)?;
        let (bs, t_len, nh, hd, ng, ns, csz, nc) = (
            p.batch as usize,
            p.seq_len as usize,
            p.num_heads as usize,
            p.head_dim as usize,
            p.n_groups as usize,
            p.n_state as usize,
            p.chunk_size as usize,
            p.num_chunks as usize,
        );
        let u = args.buffer_slice::<f32>(0, bs * t_len * nh * hd)?;
        let dt = args.buffer_slice::<f32>(1, bs * t_len * nh)?;
        let a_neg = args.buffer_slice::<f32>(2, nh * ns)?;
        let b_mat = args.buffer_slice::<f32>(3, bs * t_len * ng * ns)?;
        let c_mat = args.buffer_slice::<f32>(4, bs * t_len * ng * ns)?;
        let d_skip = args.buffer_slice::<f32>(5, nh)?;
        let chunk_states = args.buffer_slice::<f32>(6, bs * nc * nh * hd * ns)?;
        let dy = args.buffer_slice::<f32>(7, bs * t_len * nh * hd)?;
        let d_u = args.buffer_mut_slice::<f32>(8, bs * t_len * nh * hd)?;
        let d_dt = args.buffer_mut_slice::<f32>(9, bs * t_len * nh)?;
        let d_a = args.buffer_mut_slice::<f32>(10, nh * ns)?;
        let d_b = args.buffer_mut_slice::<f32>(11, bs * t_len * ng * ns)?;
        let d_c = args.buffer_mut_slice::<f32>(12, bs * t_len * ng * ns)?;
        let d_d = args.buffer_mut_slice::<f32>(13, nh)?;
        let hpg = nh / ng;

        let mut h_prev_buf = [0.0_f32; MAMBA2_BWD_CHUNK_MAX];
        let mut h_cur_buf = [0.0_f32; MAMBA2_BWD_CHUNK_MAX];

        for bi in 0..bs {
            for h in 0..nh {
                let g = h / hpg;
                let d_val = d_skip[h];
                for pd in 0..hd {
                    for n in 0..ns {
                        let a_val = a_neg[h * ns + n];
                        let mut dh_next = 0.0_f32;
                        let mut da_acc = 0.0_f32;
                        let mut dd_acc = 0.0_f32;
                        for ci in (0..nc).rev() {
                            let t_start = ci * csz;
                            if t_start >= t_len {
                                continue;
                            }
                            let t_end = (t_start + csz).min(t_len);
                            let c_len = t_end - t_start;
                            let cs_idx = ((((bi * nc + ci) * nh + h) * hd + pd) * ns) + n;
                            let mut h_cur = chunk_states[cs_idx];
                            for l in 0..c_len {
                                let t = t_start + l;
                                let dt_idx = (bi * t_len + t) * nh + h;
                                let u_idx = dt_idx * hd + pd;
                                let bc_idx = ((bi * t_len + t) * ng + g) * ns + n;
                                h_prev_buf[l] = h_cur;
                                h_cur = (dt[dt_idx] * a_val)
                                    .exp()
                                    .mul_add(h_cur, dt[dt_idx] * b_mat[bc_idx] * u[u_idx]);
                                h_cur_buf[l] = h_cur;
                            }
                            for l in (0..c_len).rev() {
                                let t = t_start + l;
                                let dt_idx = (bi * t_len + t) * nh + h;
                                let u_idx = dt_idx * hd + pd;
                                let bc_idx = ((bi * t_len + t) * ng + g) * ns + n;
                                let dt_v = dt[dt_idx];
                                let u_v = u[u_idx];
                                let b_v = b_mat[bc_idx];
                                let c_v = c_mat[bc_idx];
                                let dy_v = dy[u_idx];
                                let decay = (dt_v * a_val).exp();
                                let dh = dy_v.mul_add(c_v, dh_next);
                                let h_prev = h_prev_buf[l];
                                let h_now = h_cur_buf[l];

                                d_c[bc_idx] += dy_v * h_now;
                                d_b[bc_idx] += dh * dt_v * u_v;
                                let mut du_c = dh * dt_v * b_v;
                                if n == 0 {
                                    du_c = dy_v.mul_add(d_val, du_c);
                                    dd_acc = dy_v.mul_add(u_v, dd_acc);
                                }
                                d_u[u_idx] += du_c;
                                d_dt[dt_idx] += dh * (decay * a_val * h_prev + b_v * u_v);
                                da_acc = (dh * decay * dt_v).mul_add(h_prev, da_acc);
                                dh_next = dh * decay;
                            }
                        }
                        d_a[h * ns + n] += da_acc;
                        if n == 0 {
                            d_d[h] += dd_acc;
                        }
                    }
                }
            }
        }
        Ok(())
    });

    b.register("mamba2_grouped_rmsnorm_gated_fwd_f32", |args| {
        let p = args.bytes_as::<Mamba2GatedNormTrainParams>(5)?;
        let (rows, d, ng) = (p.rows as usize, p.d_inner as usize, p.n_groups as usize);
        let gs = d / ng;
        let x = args.buffer_slice::<f32>(0, rows * d)?;
        let z = args.buffer_slice::<f32>(1, rows * d)?;
        let w = args.buffer_slice::<f32>(2, d)?;
        let inv_rms_out = args.buffer_mut_slice::<f32>(3, rows * ng)?;
        let y_out = args.buffer_mut_slice::<f32>(4, rows * d)?;

        for row in 0..rows {
            for g in 0..ng {
                let base = row * d + g * gs;
                let mut sq = 0.0_f32;
                for j in 0..gs {
                    let uv = x[base + j] * (z[base + j] / (1.0 + (-z[base + j]).exp()));
                    sq = uv.mul_add(uv, sq);
                }
                let inv_rms = 1.0 / (sq / (gs as f32) + p.eps).sqrt();
                inv_rms_out[row * ng + g] = inv_rms;
                for j in 0..gs {
                    let uv = x[base + j] * (z[base + j] / (1.0 + (-z[base + j]).exp()));
                    y_out[base + j] = uv * inv_rms * w[g * gs + j];
                }
            }
        }
        Ok(())
    });

    b.register("mamba2_grouped_rmsnorm_gated_bwd_f32", |args| {
        let p = args.bytes_as::<Mamba2GatedNormTrainParams>(8)?;
        let (rows, d, ng) = (p.rows as usize, p.d_inner as usize, p.n_groups as usize);
        let gs = d / ng;
        let x = args.buffer_slice::<f32>(0, rows * d)?;
        let z = args.buffer_slice::<f32>(1, rows * d)?;
        let w = args.buffer_slice::<f32>(2, d)?;
        let inv_rms_in = args.buffer_slice::<f32>(3, rows * ng)?;
        let dy = args.buffer_slice::<f32>(4, rows * d)?;
        let dx = args.buffer_mut_slice::<f32>(5, rows * d)?;
        let dz = args.buffer_mut_slice::<f32>(6, rows * d)?;
        let dw = args.buffer_mut_slice::<f32>(7, d)?;

        for row in 0..rows {
            for g in 0..ng {
                let base = row * d + g * gs;
                let inv_rms = inv_rms_in[row * ng + g];
                let mut dot = 0.0_f32;
                for j in 0..gs {
                    let zv = z[base + j];
                    let uv = x[base + j] * (zv / (1.0 + (-zv).exp()));
                    dot = (dy[base + j] * w[g * gs + j]).mul_add(uv, dot);
                }
                let coeff = (inv_rms * inv_rms / (gs as f32)) * dot;
                for j in 0..gs {
                    let xv = x[base + j];
                    let zv = z[base + j];
                    let sig = 1.0 / (1.0 + (-zv).exp());
                    let silu_z = zv * sig;
                    let dsilu_z = sig * (1.0 + zv * (1.0 - sig));
                    let uv = xv * silu_z;
                    let dyv = dy[base + j];
                    let wv = w[g * gs + j];
                    let du = inv_rms * (dyv * wv - uv * coeff);
                    dx[base + j] = du * silu_z;
                    dz[base + j] = du * xv * dsilu_z;
                    dw[g * gs + j] += dyv * uv * inv_rms;
                }
            }
        }
        Ok(())
    });
}
