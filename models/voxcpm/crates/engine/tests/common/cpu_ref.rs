//! Independent pure-Rust FP64/FP32 CPU reference oracles and numerical tolerance assertions.

#![forbid(unsafe_code)]

use half::bf16;

pub fn cpu_gemm_bf16_f64(
    x: &[bf16],
    w: &[bf16],
    bias: Option<&[bf16]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[c].to_f32()));
            for kk in 0..k {
                acc += f64::from(x[r * k + kk].to_f32()) * f64::from(w[c * k + kk].to_f32());
            }
            out[r * n + c] = acc;
        }
    }
    out
}

pub fn cpu_affine_quant_gemm_f64(
    x: &[bf16],
    raw_q: &[u8],
    scales: &[bf16],
    biases: &[bf16],
    bias: Option<&[bf16]>,
    m: usize,
    k: usize,
    n: usize,
    group_size: usize,
) -> Vec<f64> {
    let ng = k / group_size;
    let mut out = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[c].to_f32()));
            for kk in 0..k {
                let g = kk / group_size;
                let wv = f64::from(raw_q[c * k + kk]) * f64::from(scales[c * ng + g].to_f32())
                    + f64::from(biases[c * ng + g].to_f32());
                acc += f64::from(x[r * k + kk].to_f32()) * wv;
            }
            out[r * n + c] = acc;
        }
    }
    out
}

pub fn cpu_rmsnorm_f64(x: &[bf16], w: &[bf16], rows: usize, dim: usize, eps: f32) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * dim];
    for r in 0..rows {
        let sum_sq: f64 = (0..dim)
            .map(|c| f64::from(x[r * dim + c].to_f32()).powi(2))
            .sum();
        let inv = 1.0 / (sum_sq / (dim as f64) + f64::from(eps)).sqrt();
        for c in 0..dim {
            out[r * dim + c] = f64::from(x[r * dim + c].to_f32()) * inv * f64::from(w[c].to_f32());
        }
    }
    out
}

pub fn cpu_add_rmsnorm_f64(
    a: &[bf16],
    b: &[bf16],
    w: &[bf16],
    scale: f32,
    rows: usize,
    dim: usize,
    eps: f32,
) -> (Vec<f64>, Vec<f64>) {
    let mut exp_res = vec![0.0_f64; rows * dim];
    let mut exp_norm = vec![0.0_f64; rows * dim];
    for r in 0..rows {
        let mut sum_sq = 0.0_f64;
        for c in 0..dim {
            let rv = f64::from(a[r * dim + c].to_f32())
                + f64::from(scale) * f64::from(b[r * dim + c].to_f32());
            exp_res[r * dim + c] = rv;
            sum_sq += rv * rv;
        }
        let inv = 1.0 / (sum_sq / (dim as f64) + f64::from(eps)).sqrt();
        for c in 0..dim {
            exp_norm[r * dim + c] = exp_res[r * dim + c] * inv * f64::from(w[c].to_f32());
        }
    }
    (exp_res, exp_norm)
}

pub fn cpu_rope_f64(
    x: &[bf16],
    cos_f: &[f32],
    sin_f: &[f32],
    batch_n: usize,
    seq_len: usize,
    heads: usize,
    hd: usize,
    pos_off: usize,
) -> Vec<f64> {
    let half_d = hd / 2;
    let mut exp = vec![0.0_f64; x.len()];
    for b in 0..batch_n {
        for l in 0..seq_len {
            let pos = pos_off + l;
            for hh in 0..heads {
                let base = ((b * seq_len + l) * heads + hh) * hd;
                for d in 0..half_d {
                    let a = f64::from(x[base + d].to_f32());
                    let c = f64::from(x[base + d + half_d].to_f32());
                    exp[base + d] =
                        a * f64::from(cos_f[pos * hd + d]) - c * f64::from(sin_f[pos * hd + d]);
                    exp[base + d + half_d] = c * f64::from(cos_f[pos * hd + d + half_d])
                        + a * f64::from(sin_f[pos * hd + d + half_d]);
                }
            }
        }
    }
    exp
}

pub fn cpu_sdpa_causal_f64(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    total_len: usize,
    h_q: usize,
    h_kv: usize,
    hd: usize,
    scale: f32,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; total_len * h_q * hd];
    let ratio = h_q / h_kv;
    for qp in 0..total_len {
        for h in 0..h_q {
            let kvh = h / ratio;
            let mut scores = Vec::with_capacity(qp + 1);
            let mut m_val = f64::NEG_INFINITY;
            for kp in 0..=qp {
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    dot += f64::from(q[(qp * h_q + h) * hd + d].to_f32())
                        * f64::from(k[(kp * h_kv + kvh) * hd + d].to_f32());
                }
                let sc = dot * f64::from(scale);
                m_val = m_val.max(sc);
                scores.push(sc);
            }
            let exps: Vec<f64> = scores.iter().map(|s| (s - m_val).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0_f64;
                for kp in 0..=qp {
                    acc += (exps[kp] / sum) * f64::from(v[(kp * h_kv + kvh) * hd + d].to_f32());
                }
                out[(qp * h_q + h) * hd + d] = acc;
            }
        }
    }
    out
}

pub fn cpu_sdpa_full_f64(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    batch_n: usize,
    seq_len: usize,
    h_q: usize,
    h_kv: usize,
    hd: usize,
    scale: f32,
) -> Vec<f64> {
    let mut exp = vec![0.0_f64; batch_n * seq_len * h_q * hd];
    let ratio = h_q / h_kv;
    for b in 0..batch_n {
        for qp in 0..seq_len {
            for hh in 0..h_q {
                let kvh = hh / ratio;
                let mut scores = Vec::with_capacity(seq_len);
                let mut mx = f64::NEG_INFINITY;
                for kp in 0..seq_len {
                    let mut dot = 0.0_f64;
                    for d in 0..hd {
                        let qv = f64::from(q[((b * seq_len + qp) * h_q + hh) * hd + d].to_f32());
                        let kv = f64::from(k[((b * seq_len + kp) * h_kv + kvh) * hd + d].to_f32());
                        dot += qv * kv;
                    }
                    let sc = dot * f64::from(scale);
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0_f64;
                    for kp in 0..seq_len {
                        let vv = f64::from(v[((b * seq_len + kp) * h_kv + kvh) * hd + d].to_f32());
                        acc += (exps[kp] / sum) * vv;
                    }
                    exp[((b * seq_len + qp) * h_q + hh) * hd + d] = acc;
                }
            }
        }
    }
    exp
}

pub fn cpu_cfm_cfg_euler_f64(
    x0: &[f32],
    pos: &[bf16],
    neg: &[bf16],
    batch_n: usize,
    count: usize,
    cfg: f32,
    dt: f32,
    zero_star: bool,
) -> Vec<f64> {
    let mut exp = vec![0.0_f64; batch_n * count];
    for b in 0..batch_n {
        let off = b * count;
        let st_star = if zero_star {
            let dot: f64 = (0..count)
                .map(|i| f64::from(pos[off + i].to_f32()) * f64::from(neg[off + i].to_f32()))
                .sum();
            let sq: f64 = (0..count)
                .map(|i| f64::from(neg[off + i].to_f32()).powi(2))
                .sum();
            dot / (sq + 1e-8)
        } else {
            1.0
        };
        for i in 0..count {
            let ns = f64::from(neg[off + i].to_f32()) * st_star;
            let guided = ns + f64::from(cfg) * (f64::from(pos[off + i].to_f32()) - ns);
            exp[off + i] = f64::from(x0[off + i]) - f64::from(dt) * guided;
        }
    }
    exp
}

pub fn cpu_conv1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    t_in: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Vec<f64> {
    let eff_k = (k - 1) * dilation + 1;
    let t_out = (t_in - eff_k) / stride + 1;
    let c_in_g = c_in / groups;
    let c_out_g = c_out / groups;
    let mut y = vec![0.0_f64; t_out * c_out];
    for to in 0..t_out {
        for co in 0..c_out {
            let g = co / c_out_g;
            let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[co]));
            for kk in 0..k {
                let ti = to * stride + kk * dilation;
                for ci_l in 0..c_in_g {
                    let ci = g * c_in_g + ci_l;
                    let xv = f64::from(x[ti * c_in + ci]);
                    let wv = f64::from(w[(co * k + kk) * c_in_g + ci_l]);
                    acc += xv * wv;
                }
            }
            y[to * c_out + co] = acc;
        }
    }
    y
}

pub fn cpu_conv_transpose1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    t_in: usize,
    t_out_len: usize,
    left_skip: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
) -> Vec<f64> {
    let raw_len = (t_in - 1) * stride + k;
    let mut raw = vec![0.0_f64; raw_len * c_out];
    if let Some(b) = bias {
        for t in 0..raw_len {
            for co in 0..c_out {
                raw[t * c_out + co] = f64::from(b[co]);
            }
        }
    }
    for ti in 0..t_in {
        for kk in 0..k {
            let to = ti * stride + kk;
            for co in 0..c_out {
                let mut sum = 0.0_f64;
                for ci in 0..c_in {
                    sum += f64::from(x[ti * c_in + ci]) * f64::from(w[(co * k + kk) * c_in + ci]);
                }
                raw[to * c_out + co] += sum;
            }
        }
    }
    raw[left_skip * c_out..(left_skip + t_out_len) * c_out].to_vec()
}

pub fn assert_bf16_close(got: &[bf16], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let gv = f64::from(g.to_f32());
        assert!(gv.is_finite(), "{label}: non-finite output at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

pub fn assert_f32_close(got: &[f32], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let gv = f64::from(g);
        assert!(gv.is_finite(), "{label}: non-finite output at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}
