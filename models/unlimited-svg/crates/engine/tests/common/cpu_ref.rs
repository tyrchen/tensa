//! Cross-platform CPU/FP64 reference math oracles and tensor comparison helpers.

#![forbid(unsafe_code)]

use half::bf16;

fn cosine_sim_iter(a: impl Iterator<Item = f64>, b: impl Iterator<Item = f64>) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (x, y) in a.zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

pub fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    cosine_sim_iter(
        a.iter().map(|&v| f64::from(v)),
        b.iter().map(|&v| f64::from(v)),
    )
}

pub fn cosine_sim_bf16(a: &[bf16], b: &[bf16]) -> f64 {
    cosine_sim_iter(
        a.iter().map(|v| f64::from(v.to_f32())),
        b.iter().map(|v| f64::from(v.to_f32())),
    )
}

pub fn bf16_to_bits(v: &[bf16]) -> Vec<u16> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub fn assert_bf16_bits_eq(got: &[bf16], exp: &[bf16], label: &str) {
    assert_eq!(bf16_to_bits(got), bf16_to_bits(exp), "{label}");
}

pub fn assert_bf16_close(got: &[bf16], exp: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (g, &e)) in got.iter().zip(exp).enumerate() {
        let gv = f64::from(g.to_f32());
        assert!(gv.is_finite(), "{label}: non-finite at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} > tol={tol:.6}"
    );
}

pub fn matmul_nt_f64(
    x: &[bf16],
    w: &[bf16],
    bias: Option<&[bf16]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    (0..m)
        .flat_map(|r| {
            (0..n).map(move |c| {
                let b = bias.map_or(0.0_f64, |bv| f64::from(bv[c].to_f32()));
                (0..k).fold(b, |acc, p| {
                    acc + f64::from(x[r * k + p].to_f32()) * f64::from(w[c * k + p].to_f32())
                })
            })
        })
        .collect()
}

pub fn matmul_nt_f32(
    x: &[bf16],
    w: &[bf16],
    bias: Option<&[bf16]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    matmul_nt_f64(x, w, bias, m, n, k)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

pub fn rms_norm_f32(row: &[f32], w: &[bf16], eps: f32) -> Vec<f32> {
    let inv = (row.iter().map(|&v| v * v).sum::<f32>() / row.len() as f32 + eps)
        .sqrt()
        .recip();
    row.iter()
        .zip(w)
        .map(|(&v, wv)| v * inv * wv.to_f32())
        .collect()
}

pub fn layer_norm_f32(row: &[f32], w: &[bf16], b: &[bf16], eps: f32) -> Vec<f32> {
    let mean = row.iter().sum::<f32>() / row.len() as f32;
    let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / row.len() as f32;
    let inv = (var + eps).sqrt().recip();
    row.iter()
        .enumerate()
        .map(|(c, &v)| (v - mean) * inv * w[c].to_f32() + b[c].to_f32())
        .collect()
}

pub fn oihw_to_okki(w_oihw: &[bf16], oc: usize, ic: usize, k: usize) -> Vec<bf16> {
    let mut out = vec![bf16::ZERO; oc * k * k * ic];
    for o in 0..oc {
        for ky in 0..k {
            for kx in 0..k {
                for c in 0..ic {
                    out[((o * k + ky) * k + kx) * ic + c] =
                        w_oihw[(o * ic + c) * (k * k) + ky * k + kx];
                }
            }
        }
    }
    out
}

pub fn sam_patch_embed_ref(
    img: &[f32],
    w: &[bf16],
    bias: &[bf16],
    pos: &[bf16],
    img_sz: usize,
    ps: usize,
    out_c: usize,
) -> Vec<f64> {
    let grid = img_sz / ps;
    let mut exp = vec![0.0_f64; grid * grid * out_c];
    for oh in 0..grid {
        for ow in 0..grid {
            for oc in 0..out_c {
                let mut acc = f64::from(bias[oc].to_f32());
                for ch in 0..3 {
                    for ky in 0..ps {
                        for kx in 0..ps {
                            let iv = f64::from(
                                img[(ch * img_sz + oh * ps + ky) * img_sz + ow * ps + kx],
                            );
                            acc += iv * f64::from(w[((oc * 3 + ch) * ps + ky) * ps + kx].to_f32());
                        }
                    }
                }
                let idx = (oh * grid + ow) * out_c + oc;
                exp[idx] = acc + f64::from(pos[idx].to_f32());
            }
        }
    }
    exp
}

pub fn im2col_conv_ref(
    col: &[f32],
    w: &[bf16],
    x_check: Option<&[bf16]>,
    dims: [usize; 7], // [ih, iw, ic, oc, k, stride, pad]
) -> Vec<f64> {
    let [ih, iw, ic, oc, k, stride, pad] = dims;
    let kk_c = k * k * ic;
    let mut exp = vec![0.0_f64; ih * iw * oc];
    for pos in 0..(ih * iw) {
        let (oy, ox) = (pos / iw, pos % iw);
        for o in 0..oc {
            let mut acc = 0.0_f64;
            for ky in 0..k {
                for kx in 0..k {
                    let (iy, ix) = (
                        (oy * stride + ky) as isize - pad as isize,
                        (ox * stride + kx) as isize - pad as isize,
                    );
                    for ci in 0..ic {
                        let cv = f64::from(col[pos * kk_c + (ky * k + kx) * ic + ci]);
                        if let Some(x) = x_check {
                            let want = if iy >= 0 && iy < ih as isize && ix >= 0 && ix < iw as isize
                            {
                                f64::from(x[(iy as usize * iw + ix as usize) * ic + ci].to_f32())
                            } else {
                                0.0
                            };
                            assert!((cv - want).abs() < 1e-6, "im2col mismatch at pos={pos}");
                        }
                        acc += cv * f64::from(w[(o * ic + ci) * (k * k) + ky * k + kx].to_f32());
                    }
                }
            }
            exp[pos * oc + o] = acc;
        }
    }
    exp
}

pub fn attn_ref(
    qkv: &[bf16],
    seq: usize,
    nh: usize,
    hd: usize,
    relpos: Option<(&[bf16], &[bf16], usize, usize)>,
) -> Vec<f32> {
    let (dim, scale) = (nh * hd, (hd as f32).sqrt().recip());
    let mut out = vec![0.0_f32; seq * dim];
    for qi in 0..seq {
        for head in 0..nh {
            let mut scores = vec![0.0_f32; seq];
            let mut mx = f32::NEG_INFINITY;
            for ki in 0..seq {
                let (mut dot, mut rb) = (0.0_f32, 0.0_f32);
                for d in 0..hd {
                    let qv = qkv[qi * 3 * dim + head * hd + d].to_f32();
                    dot += qv * qkv[ki * 3 * dim + dim + head * hd + d].to_f32();
                    if let Some((rh, rw, h, w)) = relpos {
                        rb += qv
                            * (rh[(qi / w + h - 1 - ki / w) * hd + d].to_f32()
                                + rw[(qi % w + w - 1 - ki % w) * hd + d].to_f32());
                    }
                }
                scores[ki] = dot * scale + rb;
                mx = mx.max(scores[ki]);
            }
            let denom: f32 = scores.iter().map(|&s| (s - mx).exp()).sum();
            for ki in 0..seq {
                let p = (scores[ki] - mx).exp() / denom;
                for d in 0..hd {
                    out[qi * dim + head * hd + d] +=
                        p * qkv[ki * 3 * dim + 2 * dim + head * hd + d].to_f32();
                }
            }
        }
    }
    out
}

pub fn assert_moe_topk_valid(ids: &[u32], weights: &[f32], seq: usize, e: usize, top_k: usize) {
    for tok in 0..seq {
        let mut seen = Vec::with_capacity(top_k);
        for k in 0..top_k {
            let (id, w) = (ids[tok * top_k + k], weights[tok * top_k + k]);
            assert!(
                (id as usize) < e && !seen.contains(&id) && w.is_finite() && w > 0.0 && w <= 1.0
            );
            seen.push(id);
            if k > 0 {
                assert!(weights[tok * top_k + k - 1] >= w);
            }
        }
    }
}
