//! CPU reference implementation of Qwen4 training forward & backward kernels
//! (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.2).
#![forbid(unsafe_code)]

use tensa_cpu::CpuLibraryBuilder;

use crate::gdn_bwd::{GDN_MAX_DK, GdnTrainParams, HcMixTrainParams, QsaSparseAttnParams};

#[allow(clippy::too_many_lines)]
pub(crate) fn register_gdn_bwd_kernels(b: &mut CpuLibraryBuilder) {
    b.register("gdn_chunked_fwd_f32", |args| {
        let p = args.bytes_as::<GdnTrainParams>(7)?;
        let (bs, t_len, hk, hv, dk, dv, csz, nc) = (
            p.batch as usize,
            p.seq_len as usize,
            p.hk as usize,
            p.hv as usize,
            p.dk as usize,
            p.dv as usize,
            p.chunk_size as usize,
            p.num_chunks as usize,
        );
        let q = args.buffer_slice::<f32>(0, bs * t_len * hk * dk)?;
        let k = args.buffer_slice::<f32>(1, bs * t_len * hk * dk)?;
        let v = args.buffer_slice::<f32>(2, bs * t_len * hv * dv)?;
        let g = args.buffer_slice::<f32>(3, bs * t_len * hv)?;
        let beta = args.buffer_slice::<f32>(4, bs * t_len * hv)?;
        let chunk_states = args.buffer_mut_slice::<f32>(5, bs * nc * hv * dv * dk)?;
        let out = args.buffer_mut_slice::<f32>(6, bs * t_len * hv * dv)?;
        let hpg = hv / hk;
        let mut s_vec = [0.0_f32; GDN_MAX_DK];

        for bi in 0..bs {
            for hvi in 0..hv {
                let hki = hvi / hpg;
                for dvi in 0..dv {
                    s_vec[..dk].fill(0.0);
                    for t in 0..t_len {
                        if t.is_multiple_of(csz) {
                            let ci = t / csz;
                            let cs_base = ((((bi * nc + ci) * hv + hvi) * dv) + dvi) * dk;
                            chunk_states[cs_base..cs_base + dk].copy_from_slice(&s_vec[..dk]);
                        }
                        let qk_base = ((bi * t_len + t) * hk + hki) * dk;
                        let hv_idx = (bi * t_len + t) * hv + hvi;
                        let v_idx = hv_idx * dv + dvi;
                        let gv = g[hv_idx];
                        let bv = beta[hv_idx];
                        let vv = v[v_idx];
                        let mut pred = 0.0_f32;
                        for j in 0..dk {
                            s_vec[j] *= gv;
                            pred = s_vec[j].mul_add(k[qk_base + j], pred);
                        }
                        let delta = bv * (vv - pred);
                        let mut ov = 0.0_f32;
                        for j in 0..dk {
                            s_vec[j] = delta.mul_add(k[qk_base + j], s_vec[j]);
                            ov = s_vec[j].mul_add(q[qk_base + j], ov);
                        }
                        out[v_idx] = ov;
                    }
                }
            }
        }
        Ok(())
    });

    b.register("gdn_chunked_bwd_f32", |args| {
        let p = args.bytes_as::<GdnTrainParams>(13)?;
        let (bs, t_len, hk, hv, dk, dv, csz, nc) = (
            p.batch as usize,
            p.seq_len as usize,
            p.hk as usize,
            p.hv as usize,
            p.dk as usize,
            p.dv as usize,
            p.chunk_size as usize,
            p.num_chunks as usize,
        );
        let q = args.buffer_slice::<f32>(0, bs * t_len * hk * dk)?;
        let k = args.buffer_slice::<f32>(1, bs * t_len * hk * dk)?;
        let v = args.buffer_slice::<f32>(2, bs * t_len * hv * dv)?;
        let g = args.buffer_slice::<f32>(3, bs * t_len * hv)?;
        let beta = args.buffer_slice::<f32>(4, bs * t_len * hv)?;
        let chunk_states = args.buffer_slice::<f32>(5, bs * nc * hv * dv * dk)?;
        let dout = args.buffer_slice::<f32>(6, bs * t_len * hv * dv)?;
        let chunk_scratch = args.buffer_mut_slice::<f32>(7, bs * hv * dv * csz * dk)?;
        let dq = args.buffer_mut_slice::<f32>(8, bs * t_len * hk * dk)?;
        let dk_out = args.buffer_mut_slice::<f32>(9, bs * t_len * hk * dk)?;
        let dv_out = args.buffer_mut_slice::<f32>(10, bs * t_len * hv * dv)?;
        let dg = args.buffer_mut_slice::<f32>(11, bs * t_len * hv)?;
        let dbeta = args.buffer_mut_slice::<f32>(12, bs * t_len * hv)?;
        let hpg = hv / hk;

        let mut s_vec = [0.0_f32; GDN_MAX_DK];
        let mut ds_vec = [0.0_f32; GDN_MAX_DK];

        for bi in 0..bs {
            for hvi in 0..hv {
                let hki = hvi / hpg;
                for dvi in 0..dv {
                    let gid = (bi * hv + hvi) * dv + dvi;
                    let scratch_base = gid * csz * dk;
                    ds_vec[..dk].fill(0.0);
                    for ci in (0..nc).rev() {
                        let t_start = ci * csz;
                        if t_start >= t_len {
                            continue;
                        }
                        let t_end = (t_start + csz).min(t_len);
                        let c_len = t_end - t_start;
                        let cs_base = ((((bi * nc + ci) * hv + hvi) * dv) + dvi) * dk;
                        s_vec[..dk].copy_from_slice(&chunk_states[cs_base..cs_base + dk]);

                        for l in 0..c_len {
                            let sl_base = scratch_base + l * dk;
                            chunk_scratch[sl_base..sl_base + dk].copy_from_slice(&s_vec[..dk]);
                            let t = t_start + l;
                            let qk_base = ((bi * t_len + t) * hk + hki) * dk;
                            let hv_idx = (bi * t_len + t) * hv + hvi;
                            let v_idx = hv_idx * dv + dvi;
                            let gv = g[hv_idx];
                            let bv = beta[hv_idx];
                            let vv = v[v_idx];
                            let mut pred = 0.0_f32;
                            for j in 0..dk {
                                s_vec[j] *= gv;
                                pred = s_vec[j].mul_add(k[qk_base + j], pred);
                            }
                            let delta = bv * (vv - pred);
                            for j in 0..dk {
                                s_vec[j] = delta.mul_add(k[qk_base + j], s_vec[j]);
                            }
                        }

                        for l in (0..c_len).rev() {
                            let t = t_start + l;
                            let sl_base = scratch_base + l * dk;
                            let qk_base = ((bi * t_len + t) * hk + hki) * dk;
                            let hv_idx = (bi * t_len + t) * hv + hvi;
                            let v_idx = hv_idx * dv + dvi;
                            let gv = g[hv_idx];
                            let bv = beta[hv_idx];
                            let vv = v[v_idx];
                            let dov = dout[v_idx];

                            let mut pred = 0.0_f32;
                            for j in 0..dk {
                                pred =
                                    (gv * chunk_scratch[sl_base + j]).mul_add(k[qk_base + j], pred);
                            }
                            let delta = bv * (vv - pred);

                            let mut d_delta = 0.0_f32;
                            for j in 0..dk {
                                let s_dec = gv * chunk_scratch[sl_base + j];
                                let kj = k[qk_base + j];
                                let qj = q[qk_base + j];
                                let s_now = delta.mul_add(kj, s_dec);
                                let ds = dov.mul_add(qj, ds_vec[j]);
                                ds_vec[j] = ds;
                                dq[qk_base + j] += dov * s_now;
                                d_delta = ds.mul_add(kj, d_delta);
                            }
                            dbeta[hv_idx] += d_delta * (vv - pred);
                            dv_out[v_idx] = d_delta * bv;

                            let d_pred = -d_delta * bv;
                            let mut g_g = 0.0_f32;
                            for j in 0..dk {
                                let sp = chunk_scratch[sl_base + j];
                                let s_dec = gv * sp;
                                let kj = k[qk_base + j];
                                let ds = ds_vec[j];
                                let d_s_dec = d_pred.mul_add(kj, ds);
                                g_g = d_s_dec.mul_add(sp, g_g);
                                dk_out[qk_base + j] += ds.mul_add(delta, d_pred * s_dec);
                                ds_vec[j] = gv * d_s_dec;
                            }
                            dg[hv_idx] += g_g;
                        }
                    }
                }
            }
        }
        Ok(())
    });

    b.register("hc_mix_fwd_f32", |args| {
        let p = args.bytes_as::<HcMixTrainParams>(5)?;
        let (nt, hc, hd) = (p.num_tokens as usize, p.hc as usize, p.hidden_dim as usize);
        let x = args.buffer_slice::<f32>(0, nt * hc * hd)?;
        let branch = args.buffer_slice::<f32>(1, nt * hd)?;
        let alpha = args.buffer_slice::<f32>(2, nt * hc * hc)?;
        let beta = args.buffer_slice::<f32>(3, nt * hc)?;
        let out = args.buffer_mut_slice::<f32>(4, nt * hc * hd)?;

        for n in 0..nt {
            for i in 0..hc {
                for d in 0..hd {
                    let mut acc = beta[n * hc + i] * branch[n * hd + d];
                    for j in 0..hc {
                        acc = alpha[(n * hc + i) * hc + j].mul_add(x[(n * hc + j) * hd + d], acc);
                    }
                    out[(n * hc + i) * hd + d] = acc;
                }
            }
        }
        Ok(())
    });

    b.register("hc_mix_bwd_f32", |args| {
        let p = args.bytes_as::<HcMixTrainParams>(9)?;
        let (nt, hc, hd) = (p.num_tokens as usize, p.hc as usize, p.hidden_dim as usize);
        let x = args.buffer_slice::<f32>(0, nt * hc * hd)?;
        let branch = args.buffer_slice::<f32>(1, nt * hd)?;
        let alpha = args.buffer_slice::<f32>(2, nt * hc * hc)?;
        let beta = args.buffer_slice::<f32>(3, nt * hc)?;
        let dy = args.buffer_slice::<f32>(4, nt * hc * hd)?;
        let dx = args.buffer_mut_slice::<f32>(5, nt * hc * hd)?;
        let dbranch = args.buffer_mut_slice::<f32>(6, nt * hd)?;
        let dalpha = args.buffer_mut_slice::<f32>(7, nt * hc * hc)?;
        let dbeta = args.buffer_mut_slice::<f32>(8, nt * hc)?;

        for n in 0..nt {
            for d in 0..hd {
                let br = branch[n * hd + d];
                let mut g_br = 0.0_f32;
                for i in 0..hc {
                    let dy_i = dy[(n * hc + i) * hd + d];
                    g_br = dy_i.mul_add(beta[n * hc + i], g_br);
                    dbeta[n * hc + i] += dy_i * br;
                }
                dbranch[n * hd + d] = g_br;

                for j in 0..hc {
                    let x_j = x[(n * hc + j) * hd + d];
                    let mut gx = 0.0_f32;
                    for i in 0..hc {
                        let dy_i = dy[(n * hc + i) * hd + d];
                        let a_idx = (n * hc + i) * hc + j;
                        gx = dy_i.mul_add(alpha[a_idx], gx);
                        dalpha[a_idx] += dy_i * x_j;
                    }
                    dx[(n * hc + j) * hd + d] = gx;
                }
            }
        }
        Ok(())
    });

    b.register("qsa_sparse_attn_fwd_f32", |args| {
        let p = args.bytes_as::<QsaSparseAttnParams>(6)?;
        let (bs, hq, hkv, s, d, bsz, top_b) = (
            p.batch as usize,
            p.hq as usize,
            p.hkv as usize,
            p.seq_len as usize,
            p.head_dim as usize,
            p.block_size as usize,
            p.top_b as usize,
        );
        let q = args.buffer_slice::<f32>(0, bs * hq * s * d)?;
        let k = args.buffer_slice::<f32>(1, bs * hkv * s * d)?;
        let v = args.buffer_slice::<f32>(2, bs * hkv * s * d)?;
        let blks = args.buffer_slice::<u32>(3, bs * s * top_b)?;
        let out = args.buffer_mut_slice::<f32>(4, bs * hq * s * d)?;
        let lse_out = args.buffer_mut_slice::<f32>(5, bs * hq * s)?;
        let hpg = hq / hkv;

        for b in 0..bs {
            for hqi in 0..hq {
                let hkvi = hqi / hpg;
                let kv_head_base = (b * hkv + hkvi) * s * d;
                for qi in 0..s {
                    let gid = (b * hq + hqi) * s + qi;
                    let q_base = gid * d;
                    let blk_base = (b * s + qi) * top_b;

                    let mut max_s = -1e38_f32;
                    for bi in 0..top_b {
                        let blk = blks[blk_base + bi];
                        if blks[blk_base..blk_base + bi].contains(&blk) {
                            continue;
                        }
                        let k_start = (blk as usize).saturating_mul(bsz);
                        if k_start > qi || k_start >= s {
                            continue;
                        }
                        let k_end = (k_start + bsz).min(qi + 1).min(s);
                        for ki in k_start..k_end {
                            let k_base = kv_head_base + ki * d;
                            let mut dot = 0.0_f32;
                            for di in 0..d {
                                dot = q[q_base + di].mul_add(k[k_base + di], dot);
                            }
                            max_s = max_s.max(dot * p.scale);
                        }
                    }

                    let mut sum_e = 0.0_f32;
                    for bi in 0..top_b {
                        let blk = blks[blk_base + bi];
                        if blks[blk_base..blk_base + bi].contains(&blk) {
                            continue;
                        }
                        let k_start = (blk as usize).saturating_mul(bsz);
                        if k_start > qi || k_start >= s {
                            continue;
                        }
                        let k_end = (k_start + bsz).min(qi + 1).min(s);
                        for ki in k_start..k_end {
                            let k_base = kv_head_base + ki * d;
                            let mut dot = 0.0_f32;
                            for di in 0..d {
                                dot = q[q_base + di].mul_add(k[k_base + di], dot);
                            }
                            sum_e += (dot * p.scale - max_s).exp();
                        }
                    }
                    let lse = max_s + sum_e.max(1e-30).ln();
                    lse_out[gid] = lse;
                    out[q_base..q_base + d].fill(0.0);

                    for bi in 0..top_b {
                        let blk = blks[blk_base + bi];
                        if blks[blk_base..blk_base + bi].contains(&blk) {
                            continue;
                        }
                        let k_start = (blk as usize).saturating_mul(bsz);
                        if k_start > qi || k_start >= s {
                            continue;
                        }
                        let k_end = (k_start + bsz).min(qi + 1).min(s);
                        for ki in k_start..k_end {
                            let k_base = kv_head_base + ki * d;
                            let mut dot = 0.0_f32;
                            for di in 0..d {
                                dot = q[q_base + di].mul_add(k[k_base + di], dot);
                            }
                            let prob = (dot * p.scale - lse).exp();
                            for di in 0..d {
                                out[q_base + di] = prob.mul_add(v[k_base + di], out[q_base + di]);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    });

    b.register("qsa_sparse_attn_bwd_f32", |args| {
        let p = args.bytes_as::<QsaSparseAttnParams>(10)?;
        let (bs, hq, hkv, s, d, bsz, top_b) = (
            p.batch as usize,
            p.hq as usize,
            p.hkv as usize,
            p.seq_len as usize,
            p.head_dim as usize,
            p.block_size as usize,
            p.top_b as usize,
        );
        let q = args.buffer_slice::<f32>(0, bs * hq * s * d)?;
        let k = args.buffer_slice::<f32>(1, bs * hkv * s * d)?;
        let v = args.buffer_slice::<f32>(2, bs * hkv * s * d)?;
        let blks = args.buffer_slice::<u32>(3, bs * s * top_b)?;
        let out = args.buffer_slice::<f32>(4, bs * hq * s * d)?;
        let lse_in = args.buffer_slice::<f32>(5, bs * hq * s)?;
        let dout = args.buffer_slice::<f32>(6, bs * hq * s * d)?;
        let dq = args.buffer_mut_slice::<f32>(7, bs * hq * s * d)?;
        let dk = args.buffer_mut_slice::<f32>(8, bs * hkv * s * d)?;
        let dv = args.buffer_mut_slice::<f32>(9, bs * hkv * s * d)?;
        let hpg = hq / hkv;

        for b in 0..bs {
            for hqi in 0..hq {
                let hkvi = hqi / hpg;
                let kv_head_base = (b * hkv + hkvi) * s * d;
                for qi in 0..s {
                    let gid = (b * hq + hqi) * s + qi;
                    let q_base = gid * d;
                    let blk_base = (b * s + qi) * top_b;
                    let lse = lse_in[gid];

                    let mut delta = 0.0_f32;
                    for di in 0..d {
                        delta = dout[q_base + di].mul_add(out[q_base + di], delta);
                        dq[q_base + di] = 0.0;
                    }
                    for bi in 0..top_b {
                        let blk = blks[blk_base + bi];
                        if blks[blk_base..blk_base + bi].contains(&blk) {
                            continue;
                        }
                        let k_start = (blk as usize).saturating_mul(bsz);
                        if k_start > qi || k_start >= s {
                            continue;
                        }
                        let k_end = (k_start + bsz).min(qi + 1).min(s);
                        for ki in k_start..k_end {
                            let k_base = kv_head_base + ki * d;
                            let mut dot = 0.0_f32;
                            let mut dp = 0.0_f32;
                            for di in 0..d {
                                dot = q[q_base + di].mul_add(k[k_base + di], dot);
                                dp = dout[q_base + di].mul_add(v[k_base + di], dp);
                            }
                            let prob = (dot * p.scale - lse).exp();
                            let ds = prob * (dp - delta) * p.scale;
                            for di in 0..d {
                                dq[q_base + di] = ds.mul_add(k[k_base + di], dq[q_base + di]);
                                dk[k_base + di] += ds * q[q_base + di];
                                dv[k_base + di] += prob * dout[q_base + di];
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    });
}
