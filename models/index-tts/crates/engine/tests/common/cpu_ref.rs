//! Pure-Rust FP64 CPU reference oracles shared by Metal/CUDA parity and canary E2E suites.

#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::disallowed_methods,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

use half::bf16;

use super::mish_f64;

pub fn f64_to_f32_vec(vals: &[f64]) -> Vec<f32> {
    vals.iter().map(|&v| v as f32).collect()
}

pub fn cpu_rope_traditional_f32(
    x: &[f32],
    cos_t: &[f32],
    sin_t: &[f32],
    (b, seq, heads, hd, off): (usize, usize, usize, usize, usize),
) -> Vec<f32> {
    let half_d = hd / 2;
    let mut out = x.to_vec();
    for bi in 0..b {
        for l in 0..seq {
            for h in 0..heads {
                for p in 0..half_d {
                    let base = ((bi * seq + l) * heads + h) * hd + 2 * p;
                    let (c, s) = (cos_t[(off + l) * half_d + p], sin_t[(off + l) * half_d + p]);
                    out[base] = x[base] * c - x[base + 1] * s;
                    out[base + 1] = x[base] * s + x[base + 1] * c;
                }
            }
        }
    }
    out
}

pub fn cpu_argmax_rows(vals: &[f32], rows: usize, cols: usize) -> Vec<u32> {
    (0..rows)
        .map(|r| {
            vals[r * cols..(r + 1) * cols]
                .iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                })
                .0 as u32
        })
        .collect()
}

pub fn cpu_matmul_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (m, k, n): (usize, usize, usize),
) -> Vec<f64> {
    let mut want = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let b = bias.map_or(0.0, |bv| f64::from(bv[c]));
            want[r * n + c] = b
                + (0..k)
                    .map(|j| f64::from(x[r * k + j]) * f64::from(w[c * k + j]))
                    .sum::<f64>();
        }
    }
    want
}

pub fn cpu_matmul_deq_f64(
    x: &[f32],
    w_deq: &[f64],
    bias: Option<&[f32]>,
    (m, k, n): (usize, usize, usize),
) -> Vec<f64> {
    let mut want = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let b = bias.map_or(0.0, |bv| f64::from(bv[c]));
            want[r * n + c] = b
                + (0..k)
                    .map(|j| f64::from(x[r * k + j]) * w_deq[c * k + j])
                    .sum::<f64>();
        }
    }
    want
}

pub fn cpu_matmul_bf16_f64(
    x: &[u16],
    w: &[u16],
    bias: Option<&[u16]>,
    (m, k, n): (usize, usize, usize),
) -> Vec<f64> {
    let xf: Vec<f32> = x.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
    let wf: Vec<f32> = w.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
    let bf: Option<Vec<f32>> =
        bias.map(|b| b.iter().map(|&u| bf16::from_bits(u).to_f32()).collect());
    cpu_matmul_f64(&xf, &wf, bf.as_deref(), (m, k, n))
}

pub fn cpu_layernorm_f64(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    (rows, cols, eps): (usize, usize, f32),
) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / cols as f64;
        let var: f64 = row
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / cols as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for c in 0..cols {
            let mut v = (f64::from(row[c]) - mean) * inv;
            if let Some(wt) = w {
                v *= f64::from(wt[c]);
            }
            if let Some(bi) = b {
                v += f64::from(bi[c]);
            }
            out[r * cols + c] = v;
        }
    }
    out
}

pub fn cpu_rmsnorm_f64(
    x: &[f32],
    w: Option<&[f32]>,
    (rows, cols, eps): (usize, usize, f32),
) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let ms: f64 = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / cols as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        for c in 0..cols {
            let mut v = f64::from(row[c]) * inv;
            if let Some(wt) = w {
                v *= f64::from(wt[c]);
            }
            out[r * cols + c] = v;
        }
    }
    out
}

pub fn cpu_groupnorm1_f64(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    (batch, time, ch, eps, apply_mish): (usize, usize, usize, f32, bool),
) -> Vec<f64> {
    let total = time * ch;
    let mut out = vec![0.0_f64; batch * total];
    for bi in 0..batch {
        let sl = &x[bi * total..(bi + 1) * total];
        let mean: f64 = sl.iter().map(|&v| f64::from(v)).sum::<f64>() / total as f64;
        let var: f64 = sl
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / total as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for (i, &val) in sl.iter().enumerate() {
            let v = (f64::from(val) - mean) * inv * f64::from(w[i % ch]) + f64::from(b[i % ch]);
            out[bi * total + i] = if apply_mish { mish_f64(v) } else { v };
        }
    }
    out
}

pub fn cpu_dw_conv1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (b, t_in, t_out, ch, ks, stride, dil, pad): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        i32,
    ),
) -> Vec<f64> {
    let mut want = vec![0.0_f64; b * t_out * ch];
    for bi in 0..b {
        for to in 0..t_out {
            for c in 0..ch {
                let mut acc = bias.map_or(0.0, |bv| f64::from(bv[c]));
                for k in 0..ks {
                    let ti = (to * stride + k * dil) as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < t_in {
                        acc += f64::from(x[(bi * t_in + ti as usize) * ch + c])
                            * f64::from(w[c * ks + k]);
                    }
                }
                want[(bi * t_out + to) * ch + c] = acc;
            }
        }
    }
    want
}

pub fn cpu_conv1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (b, t_in, t_out, c_in, c_out, ks, stride, dil, pad, groups): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        i32,
        usize,
    ),
) -> Vec<f64> {
    let (cin_g, cout_g) = (c_in / groups, c_out / groups);
    let mut want = vec![0.0_f64; b * t_out * c_out];
    for bi in 0..b {
        for to in 0..t_out {
            for co in 0..c_out {
                let grp = co / cout_g;
                let mut acc = bias.map_or(0.0, |bv| f64::from(bv[co]));
                for k in 0..ks {
                    let ti = (to * stride + k * dil) as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < t_in {
                        for ci in 0..cin_g {
                            acc +=
                                f64::from(x[(bi * t_in + ti as usize) * c_in + grp * cin_g + ci])
                                    * f64::from(w[(co * ks + k) * cin_g + ci]);
                        }
                    }
                }
                want[(bi * t_out + to) * c_out + co] = acc;
            }
        }
    }
    want
}

pub fn cpu_conv_transpose1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (b, t_in, t_out, left_skip, c_in, c_out, ks, stride): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
) -> Vec<f64> {
    let mut want = vec![0.0_f64; b * t_out * c_out];
    for bi in 0..b {
        for to in 0..t_out {
            let raw_t = to + left_skip;
            for co in 0..c_out {
                let mut acc = bias.map_or(0.0, |bv| f64::from(bv[co]));
                for k in 0..ks {
                    if raw_t >= k && (raw_t - k).is_multiple_of(stride) {
                        let ti = (raw_t - k) / stride;
                        if ti < t_in {
                            for ci in 0..c_in {
                                acc += f64::from(x[(bi * t_in + ti) * c_in + ci])
                                    * f64::from(w[(co * ks + k) * c_in + ci]);
                            }
                        }
                    }
                }
                want[(bi * t_out + to) * c_out + co] = acc;
            }
        }
    }
    want
}

pub fn cpu_im2col_1d_f32(
    x: &[f32],
    (b, t_in, t_out, c_in, ks, stride, dil, pad): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        i32,
    ),
) -> Vec<f32> {
    let mut want = vec![0.0_f32; b * t_out * ks * c_in];
    for bi in 0..b {
        for to in 0..t_out {
            for k in 0..ks {
                let ti = (to * stride + k * dil) as isize - pad as isize;
                if ti >= 0 && (ti as usize) < t_in {
                    let dst = ((bi * t_out + to) * ks + k) * c_in;
                    let src = (bi * t_in + ti as usize) * c_in;
                    want[dst..dst + c_in].copy_from_slice(&x[src..src + c_in]);
                }
            }
        }
    }
    want
}

pub fn cpu_kaiser_upsample_2x_snake_f64(
    x: &[f32],
    w_even: &[f32],
    w_odd: &[f32],
    exp_a: &[f32],
    inv_b: &[f32],
    (b, t_in, ch): (usize, usize, usize),
) -> Vec<f64> {
    let mut want = vec![0.0_f64; b * 2 * t_in * ch];
    for bi in 0..b {
        for to in 0..(2 * t_in) {
            let phase = to & 1;
            let base = (to / 2) as isize + if phase == 1 { -2 } else { -3 };
            let taps = if phase == 0 { w_even } else { w_odd };
            for c in 0..ch {
                let v: f64 = taps
                    .iter()
                    .enumerate()
                    .map(|(k, &fv)| {
                        let src_t = (base + k as isize).clamp(0, (t_in - 1) as isize) as usize;
                        f64::from(x[(bi * t_in + src_t) * ch + c]) * f64::from(fv)
                    })
                    .sum();
                let s = (f64::from(exp_a[c]) * v).sin();
                want[(bi * 2 * t_in + to) * ch + c] = v + f64::from(inv_b[c]) * s * s;
            }
        }
    }
    want
}

pub fn cpu_kaiser_downsample_2x_f64(
    x: &[f32],
    w_dn: &[f32],
    (b, t_out, ch): (usize, usize, usize),
) -> Vec<f64> {
    let t_in = 2 * t_out;
    let mut want = vec![0.0_f64; b * t_out * ch];
    for bi in 0..b {
        for to in 0..t_out {
            let base = (to * 2) as isize - 5;
            for c in 0..ch {
                want[(bi * t_out + to) * ch + c] = w_dn
                    .iter()
                    .enumerate()
                    .map(|(k, &fv)| {
                        let src_t = (base + k as isize).clamp(0, (t_in - 1) as isize) as usize;
                        f64::from(x[(bi * t_in + src_t) * ch + c]) * f64::from(fv)
                    })
                    .sum();
            }
        }
    }
    want
}

/// Shared softmax + weighted value accumulation across all attention reference oracles.
fn softmax_weighted_v(
    scores: &[f64],
    valid_ks: &[usize],
    v: &[f32],
    v_base: impl Fn(usize) -> usize,
    out: &mut [f64],
) {
    let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
    let sum: f64 = exps.iter().sum();
    for (d, slot) in out.iter_mut().enumerate() {
        *slot = exps
            .iter()
            .zip(valid_ks)
            .map(|(&e, &ki)| (e / sum) * f64::from(v[v_base(ki) + d]))
            .sum();
    }
}

pub fn cpu_sdpa_full_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    key_bias: Option<&[f32]>,
    key_mask: Option<&[u8]>,
    (b, l_q, l_k, h_q, h_kv, hd, scale): (usize, usize, usize, usize, usize, usize, f32),
) -> Vec<f64> {
    let gqa = h_q / h_kv;
    let mut want = vec![0.0_f64; b * l_q * h_q * hd];
    for bi in 0..b {
        for qi in 0..l_q {
            for h in 0..h_q {
                let (kvh, qb) = (h / gqa, ((bi * l_q + qi) * h_q + h) * hd);
                let (mut scores, mut valid_ks) = (Vec::with_capacity(l_k), Vec::with_capacity(l_k));
                for ki in 0..l_k {
                    if key_mask.is_some_and(|km| km[bi * l_k + ki] == 0) {
                        continue;
                    }
                    let kb = ((bi * l_k + ki) * h_kv + kvh) * hd;
                    let dot: f64 = (0..hd)
                        .map(|d| f64::from(q[qb + d]) * f64::from(k[kb + d]))
                        .sum();
                    scores.push(
                        dot * f64::from(scale)
                            + key_bias.map_or(0.0, |kbv| f64::from(kbv[bi * l_k + ki])),
                    );
                    valid_ks.push(ki);
                }
                softmax_weighted_v(
                    &scores,
                    &valid_ks,
                    v,
                    |ki| ((bi * l_k + ki) * h_kv + kvh) * hd,
                    &mut want[qb..qb + hd],
                );
            }
        }
    }
    want
}

pub fn cpu_sdpa_causal_kv_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (l_q, total_kv, q_off, h_q, h_kv, hd, scale): (usize, usize, usize, usize, usize, usize, f32),
) -> Vec<f64> {
    let gqa = h_q / h_kv;
    let mut want = vec![0.0_f64; l_q * h_q * hd];
    for qi in 0..l_q {
        let max_k = (q_off + qi + 1).min(total_kv);
        let valid_ks: Vec<usize> = (0..max_k).collect();
        for h in 0..h_q {
            let (kvh, qb) = (h / gqa, (qi * h_q + h) * hd);
            let scores: Vec<f64> = (0..max_k)
                .map(|ki| {
                    let kb = (ki * h_kv + kvh) * hd;
                    (0..hd)
                        .map(|d| f64::from(q[qb + d]) * f64::from(k[kb + d]))
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            softmax_weighted_v(
                &scores,
                &valid_ks,
                v,
                |ki| (ki * h_kv + kvh) * hd,
                &mut want[qb..qb + hd],
            );
        }
    }
    want
}

pub fn cpu_rel_key_attn_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dist_emb: &[f32],
    (b, t, h, d, left_max, right_max, scale): (usize, usize, usize, usize, i32, i32, f32),
) -> Vec<f64> {
    let valid_ks: Vec<usize> = (0..t).collect();
    let mut want = vec![0.0_f64; b * t * h * d];
    for bi in 0..b {
        for qi in 0..t {
            for hi in 0..h {
                let qb = ((bi * t + qi) * h + hi) * d;
                let scores: Vec<f64> = (0..t)
                    .map(|ki| {
                        let dist = (((ki as i32) - (qi as i32)).clamp(-left_max, right_max)
                            + left_max) as usize;
                        let kb = ((bi * t + ki) * h + hi) * d;
                        (0..d)
                            .map(|di| {
                                f64::from(q[qb + di])
                                    * (f64::from(k[kb + di]) + f64::from(dist_emb[dist * d + di]))
                            })
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                softmax_weighted_v(
                    &scores,
                    &valid_ks,
                    v,
                    |ki| ((bi * t + ki) * h + hi) * d,
                    &mut want[qb..qb + d],
                );
            }
        }
    }
    want
}

pub fn cpu_rel_pos_attn_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    p: &[f32],
    u: &[f32],
    vb_pos: &[f32],
    key_bias: Option<&[f32]>,
    (b, t, h, d, scale): (usize, usize, usize, usize, f32),
) -> Vec<f64> {
    let valid_ks: Vec<usize> = (0..t).collect();
    let mut want = vec![0.0_f64; b * t * h * d];
    for bi in 0..b {
        for qi in 0..t {
            for hi in 0..h {
                let qb = ((bi * t + qi) * h + hi) * d;
                let scores: Vec<f64> = (0..t)
                    .map(|ki| {
                        let kb = ((bi * t + ki) * h + hi) * d;
                        let pb = (ki * h + hi) * d;
                        let dot: f64 = (0..d)
                            .map(|di| {
                                let qv = f64::from(q[qb + di]);
                                (qv + f64::from(u[hi * d + di])) * f64::from(k[kb + di])
                                    + (qv + f64::from(vb_pos[hi * d + di])) * f64::from(p[pb + di])
                            })
                            .sum();
                        dot * f64::from(scale)
                            + key_bias.map_or(0.0, |kbv| f64::from(kbv[bi * t + ki]))
                    })
                    .collect();
                softmax_weighted_v(
                    &scores,
                    &valid_ks,
                    v,
                    |ki| ((bi * t + ki) * h + hi) * d,
                    &mut want[qb..qb + d],
                );
            }
        }
    }
    want
}

pub fn cpu_bmm_nn_f64(
    a: &[f32],
    b_mat: &[f32],
    (batch, m, k, n): (usize, usize, usize, usize),
) -> Vec<f64> {
    let mut want = vec![0.0_f64; batch * m * n];
    for bi in 0..batch {
        for r in 0..m {
            for c in 0..n {
                want[(bi * m + r) * n + c] = (0..k)
                    .map(|j| {
                        f64::from(a[(bi * m + r) * k + j]) * f64::from(b_mat[(bi * k + j) * n + c])
                    })
                    .sum();
            }
        }
    }
    want
}
