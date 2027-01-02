//! Pure-Rust FP64 CPU reference oracles for Conformer, GQA decoder, subsampler, and alignment
//! head kernels shared across Metal parity and canary/poison E2E suites.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::too_many_arguments
)]

use super::{bits_to_f64, exact_gelu_f64, silu_f64};

pub fn transpose_conv1d_bf16(w: &[u16], c_out: usize, c_in: usize, k: usize) -> Vec<u16> {
    let mut out = vec![0_u16; c_out * k * c_in];
    for co in 0..c_out {
        for ci in 0..c_in {
            for ki in 0..k {
                out[(co * k + ki) * c_in + ci] = w[(co * c_in + ci) * k + ki];
            }
        }
    }
    out
}

pub fn cpu_linear_bf16_f64(
    x: &[u16],
    w: &[u16],
    bias: Option<&[u16]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    let xf = bits_to_f64(x);
    let wf = bits_to_f64(w);
    let bf = bias.map(bits_to_f64);
    let mut want = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = bf.as_ref().map_or(0.0, |b| b[c]);
            for j in 0..k {
                acc += xf[r * k + j] * wf[c * k + j];
            }
            want[r * n + c] = acc;
        }
    }
    want
}

pub fn cpu_rmsnorm_f64(x: &[u16], w: &[u16], rows: usize, d: usize, eps: f32) -> Vec<f64> {
    let xf = bits_to_f64(x);
    let wf = bits_to_f64(w);
    let mut want = vec![0.0_f64; rows * d];
    for r in 0..rows {
        let ss: f64 = (0..d).map(|c| xf[r * d + c].powi(2)).sum();
        let inv = (ss / d as f64 + f64::from(eps)).powf(-0.5);
        for c in 0..d {
            want[r * d + c] = xf[r * d + c] * inv * wf[c];
        }
    }
    want
}

pub fn cpu_add_rmsnorm_f64(
    a: &[u16],
    b: &[u16],
    w: &[u16],
    scale: f32,
    rows: usize,
    d: usize,
    eps: f32,
) -> (Vec<f64>, Vec<f64>) {
    let af = bits_to_f64(a);
    let bf = bits_to_f64(b);
    let wf = bits_to_f64(w);
    let mut want_res = vec![0.0_f64; rows * d];
    let mut want_norm = vec![0.0_f64; rows * d];
    for r in 0..rows {
        let mut ss = 0.0_f64;
        for c in 0..d {
            let rv = af[r * d + c] + f64::from(scale) * bf[r * d + c];
            want_res[r * d + c] = rv;
            ss += rv * rv;
        }
        let inv = (ss / d as f64 + f64::from(eps)).powf(-0.5);
        for c in 0..d {
            want_norm[r * d + c] = want_res[r * d + c] * inv * wf[c];
        }
    }
    (want_res, want_norm)
}

pub fn cpu_subsampler_conv0_f64(
    x: &[u16],
    w: &[u16],
    b: &[u16],
    (t_in, f_in, c_out, t_out, f_out, valid_t_out): (usize, usize, usize, usize, usize, usize),
) -> Vec<f64> {
    let (xf, wf, bf) = (bits_to_f64(x), bits_to_f64(w), bits_to_f64(b));
    let mut want = vec![0.0_f64; c_out * t_out * f_out];
    for c in 0..c_out {
        for to in 0..valid_t_out.min(t_out) {
            for fo in 0..f_out {
                let mut acc = bf[c];
                for kt in 0..3_isize {
                    let ti = (to as isize) * 2 + kt - 1;
                    if ti < 0 || ti >= t_in as isize {
                        continue;
                    }
                    for kf in 0..3_isize {
                        let fi = (fo as isize) * 2 + kf - 1;
                        if fi < 0 || fi >= f_in as isize {
                            continue;
                        }
                        acc += xf[ti as usize * f_in + fi as usize]
                            * wf[c * 9 + kt as usize * 3 + kf as usize];
                    }
                }
                want[(c * t_out + to) * f_out + fo] = silu_f64(acc);
            }
        }
    }
    want
}

pub fn cpu_subsampler_dw_conv2d_f64(
    x: &[u16],
    w: &[u16],
    b: &[u16],
    (c, t_in, f_in, t_out, f_out, valid_t): (usize, usize, usize, usize, usize, usize),
) -> Vec<f64> {
    let (xf, wf, bf) = (bits_to_f64(x), bits_to_f64(w), bits_to_f64(b));
    let mut want = vec![0.0_f64; c * t_out * f_out];
    for ch in 0..c {
        for to in 0..valid_t.min(t_out) {
            for fo in 0..f_out {
                let mut acc = bf[ch];
                for kt in 0..3_isize {
                    let ti = (to as isize) * 2 - 1 + kt;
                    if ti < 0 || ti >= t_in as isize {
                        continue;
                    }
                    for kf in 0..3_isize {
                        let fi = (fo as isize) * 2 - 1 + kf;
                        if fi < 0 || fi >= f_in as isize {
                            continue;
                        }
                        acc += xf[(ch * t_in + ti as usize) * f_in + fi as usize]
                            * wf[ch * 9 + kt as usize * 3 + kf as usize];
                    }
                }
                want[(ch * t_out + to) * f_out + fo] = acc;
            }
        }
    }
    want
}

pub fn cpu_subsampler_pw_conv2d_silu_f64(
    mid: &[f32],
    w: &[u16],
    b: &[u16],
    (c, t_out, f_out, valid_t): (usize, usize, usize, usize),
) -> Vec<f64> {
    let (wf, bf) = (bits_to_f64(w), bits_to_f64(b));
    let spatial = t_out * f_out;
    let mut want = vec![0.0_f64; c * spatial];
    for co in 0..c {
        for t in 0..valid_t.min(t_out) {
            for f in 0..f_out {
                let tf = t * f_out + f;
                let mut acc = bf[co];
                for ci in 0..c {
                    acc += f64::from(mid[ci * spatial + tf]) * wf[co * c + ci];
                }
                want[co * spatial + tf] = silu_f64(acc);
            }
        }
    }
    want
}

pub fn cpu_subsampler_flatten_u16(src: &[u16], c: usize, t: usize, f: usize) -> Vec<u16> {
    let mut want = vec![0_u16; c * t * f];
    for ch in 0..c {
        for ti in 0..t {
            for fi in 0..f {
                want[(ti * c + ch) * f + fi] = src[(ch * t + ti) * f + fi];
            }
        }
    }
    want
}

pub fn cpu_conformer_glu_mask_f64(x: &[u16], t: usize, c: usize, valid_t: usize) -> Vec<f64> {
    let xf = bits_to_f64(x);
    let mut want = vec![0.0_f64; t * c];
    for ti in 0..valid_t.min(t) {
        for ci in 0..c {
            let a = xf[ti * 2 * c + ci];
            let b = xf[ti * 2 * c + c + ci];
            want[ti * c + ci] = a / (1.0 + (-b).exp());
        }
    }
    want
}

pub fn cpu_conformer_dw_conv1d_silu_f64(
    x: &[u16],
    w: &[u16],
    b: &[u16],
    t: usize,
    c: usize,
    ks: usize,
) -> Vec<f64> {
    let (xf, wf, bf) = (bits_to_f64(x), bits_to_f64(w), bits_to_f64(b));
    let pad = (ks / 2) as isize;
    let mut want = vec![0.0_f64; t * c];
    for ti in 0..t {
        for ci in 0..c {
            let mut acc = bf[ci];
            for ki in 0..ks {
                let src_t = ti as isize + ki as isize - pad;
                if src_t >= 0 && (src_t as usize) < t {
                    acc += xf[src_t as usize * c + ci] * wf[ci * ks + ki];
                }
            }
            want[ti * c + ci] = silu_f64(acc);
        }
    }
    want
}

pub fn cpu_norm_rope_head_f64(
    src: &[f64],
    norm_w: &[f64],
    pos: f64,
    theta: f32,
    eps: f32,
) -> Vec<f64> {
    let d = norm_w.len();
    let half = d / 2;
    let sq: f64 = src[..d].iter().map(|v| v * v).sum();
    let inv = (sq / d as f64 + f64::from(eps)).powf(-0.5);
    let mut out = vec![0.0_f64; d];
    for i in 0..half {
        let x1 = src[i] * inv * norm_w[i];
        let x2 = src[half + i] * inv * norm_w[half + i];
        let ang = pos * f64::from(theta).powf(-(2.0 * i as f64) / (d as f64));
        out[i] = x1 * ang.cos() - x2 * ang.sin();
        out[half + i] = x2 * ang.cos() + x1 * ang.sin();
    }
    out
}

pub fn cpu_attn_head_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    k_step: usize,
    kv_len: usize,
    d: usize,
) -> Vec<f64> {
    let scale = (d as f64).powf(-0.5);
    let mut scores = Vec::with_capacity(kv_len);
    let mut mx = f64::NEG_INFINITY;
    for tk in 0..kv_len {
        let k_off = tk * k_step;
        let dot: f64 = (0..d).map(|i| q[i] * k[k_off + i]).sum();
        let s = dot * scale;
        mx = mx.max(s);
        scores.push(s);
    }
    let mut denom = 0.0_f64;
    let mut acc = vec![0.0_f64; d];
    for (tk, s) in scores.into_iter().enumerate() {
        let w = (s - mx).exp();
        denom += w;
        let v_off = tk * k_step;
        for i in 0..d {
            acc[i] += w * v[v_off + i];
        }
    }
    for v in &mut acc {
        *v /= denom;
    }
    acc
}

pub fn cpu_boundary_projector_f64(
    h18: &[u16],
    enc_w: &[u16],
    enc_b: &[u16],
    sub_tbl: &[u16],
    mel: &[f32],
    mel_w: &[u16],
    mel_b: &[u16],
    (t_mel, t_enc, d_enc, num_mel, c_align, sub_factor): (usize, usize, usize, usize, usize, usize),
) -> Vec<f64> {
    let (h18_f, enc_wf, enc_bf) = (bits_to_f64(h18), bits_to_f64(enc_w), bits_to_f64(enc_b));
    let (sub_f, mel_wf, mel_bf) = (bits_to_f64(sub_tbl), bits_to_f64(mel_w), bits_to_f64(mel_b));
    let mut want = vec![0.0_f64; t_mel * c_align];
    for tm in 0..t_mel {
        let te = tm / sub_factor;
        let sf = tm % sub_factor;
        for c in 0..c_align {
            let mut enc_val = 0.0_f64;
            if te < t_enc {
                enc_val = enc_bf[c] + sub_f[sf * c_align + c];
                for d in 0..d_enc {
                    enc_val += h18_f[te * d_enc + d] * enc_wf[c * d_enc + d];
                }
            }
            let mut mel_val = mel_bf[c];
            for k in 0..5_isize {
                let ti = tm as isize + k - 2;
                if ti >= 0 && (ti as usize) < t_mel {
                    for m in 0..num_mel {
                        mel_val += f64::from(mel[ti as usize * num_mel + m])
                            * mel_wf[(c * num_mel + m) * 5 + k as usize];
                    }
                }
            }
            want[tm * c_align + c] = enc_val + mel_val;
        }
    }
    want
}

pub fn cpu_masked_groupnorm1_f64(
    x: &[f32],
    w: &[u16],
    b: &[u16],
    t_mel: usize,
    valid_t: usize,
    c: usize,
) -> Vec<f64> {
    let (wf, bf) = (bits_to_f64(w), bits_to_f64(b));
    let n = (valid_t * c) as f64;
    let mean: f64 = x[..valid_t * c].iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var: f64 = x[..valid_t * c]
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    let mut want = vec![0.0_f64; t_mel * c];
    for t in 0..valid_t {
        for ci in 0..c {
            want[t * c + ci] = (f64::from(x[t * c + ci]) - mean) * inv * wf[ci] + bf[ci];
        }
    }
    want
}

pub fn cpu_boundary_dilated_conv_gelu_f64(
    x: &[f32],
    w: &[u16],
    b: &[u16],
    t_mel: usize,
    c: usize,
    dilation: usize,
) -> Vec<f64> {
    let (wf, bf) = (bits_to_f64(w), bits_to_f64(b));
    let mut want = vec![0.0_f64; t_mel * c];
    for t in 0..t_mel {
        for co in 0..c {
            let mut acc = bf[co];
            for k in 0..5_isize {
                let src_t = t as isize + (k - 2) * (dilation as isize);
                if src_t >= 0 && (src_t as usize) < t_mel {
                    for ci in 0..c {
                        acc += f64::from(x[src_t as usize * c + ci])
                            * wf[(co * c + ci) * 5 + k as usize];
                    }
                }
            }
            want[t * c + co] = exact_gelu_f64(acc);
        }
    }
    want
}

pub fn cpu_boundary_pw_conv_f64(
    x: &[f32],
    w: &[u16],
    b: &[u16],
    res: &[f32],
    (t_mel, valid_t, c_in, c_out): (usize, usize, usize, usize),
    add_res: bool,
    apply_mask: bool,
) -> Vec<f64> {
    let (wf, bf) = (bits_to_f64(w), bits_to_f64(b));
    let mut want = vec![0.0_f64; t_mel * c_out];
    for t in 0..t_mel {
        if apply_mask && t >= valid_t {
            continue;
        }
        for co in 0..c_out {
            let mut acc = bf[co];
            for ci in 0..c_in {
                acc += f64::from(x[t * c_in + ci]) * wf[co * c_in + ci];
            }
            if add_res {
                acc += f64::from(res[t * c_out + co]);
            }
            want[t * c_out + co] = acc;
        }
    }
    want
}
