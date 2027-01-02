//! Pure-FP32 CPU reference operators for GPU conformance and parity tests.

#![forbid(unsafe_code)]

pub fn cpu_linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = bias.map_or(0.0, |b| b[j]);
            for p in 0..k {
                acc += x[i * k + p] * w[j * k + p];
            }
            out[i * n + j] = acc;
        }
    }
    out
}

pub fn cpu_rmsnorm(x: &[f32], w: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let ms: f32 = row.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let inv = (ms + eps).sqrt().recip();
        for i in 0..d {
            out[r * d + i] = row[i] * inv * w[i];
        }
    }
    out
}

pub fn cpu_layernorm(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    d: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mean: f32 = row.iter().sum::<f32>() / (d as f32);
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv = (var + eps).sqrt().recip();
        for i in 0..d {
            let mut v = (row[i] - mean) * inv;
            if let Some(wt) = w {
                v *= wt[i];
            }
            if let Some(bi) = b {
                v += bi[i];
            }
            out[r * d + i] = v;
        }
    }
    out
}

pub fn cpu_adaln(
    x: &[f32],
    shift: &[f32],
    scale: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = cpu_layernorm(x, None, None, rows, d, eps);
    for r in 0..rows {
        for i in 0..d {
            out[r * d + i] = out[r * d + i] * (1.0 + scale[i]) + shift[i];
        }
    }
    out
}

pub fn cpu_silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

pub fn cpu_gelu_tanh(x: &[f32]) -> Vec<f32> {
    let k = (2.0_f32 / std::f32::consts::PI).sqrt();
    x.iter()
        .map(|&v| 0.5 * v * (1.0 + (k * (v + 0.044_715 * v * v * v)).tanh()))
        .collect()
}

pub fn cpu_rope_3d(
    x: &mut [f32],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    seq_len: usize,
    nh: usize,
    hd: usize,
) {
    let half = hd / 2;
    for t in 0..seq_len {
        for h in 0..nh {
            for p in 0..half {
                let idx = (t * nh + h) * hd + 2 * p;
                let (a, b) = (x[idx], x[idx + 1]);
                let (c, s) = (cos_tbl[t * half + p], sin_tbl[t * half + p]);
                x[idx] = a * c - b * s;
                x[idx + 1] = a * s + b * c;
            }
        }
    }
}

pub fn cpu_sdpa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    key_mask: Option<&[f32]>,
    rel_bias: Option<&[f32]>,
    lq: usize,
    lk: usize,
    nh: usize,
    hd: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; lq * nh * hd];
    for qi in 0..lq {
        for h in 0..nh {
            let mut scores = vec![f32::NEG_INFINITY; lk];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..lk {
                if key_mask.is_some_and(|m| m[ki] <= 0.0) {
                    continue;
                }
                let mut dot = 0.0_f32;
                for d in 0..hd {
                    dot += q[(qi * nh + h) * hd + d] * k[(ki * nh + h) * hd + d];
                }
                let mut s = dot * scale;
                if let Some(rb) = rel_bias {
                    s += rb[(h * lq + qi) * lk + ki];
                }
                scores[ki] = s;
                max_s = max_s.max(s);
            }
            let mut denom = 0.0_f32;
            let mut probs = vec![0.0_f32; lk];
            for ki in 0..lk {
                if key_mask.is_none_or(|m| m[ki] > 0.0) {
                    probs[ki] = (scores[ki] - max_s).exp();
                    denom += probs[ki];
                }
            }
            for ki in 0..lk {
                let w = probs[ki] / denom;
                for d in 0..hd {
                    out[(qi * nh + h) * hd + d] += w * v[(ki * nh + h) * hd + d];
                }
            }
        }
    }
    out
}
