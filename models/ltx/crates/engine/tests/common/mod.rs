//! Shared test helpers, deterministic generators, and FP64 reference oracles for `tensa-ltx`.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::unwrap_used
)]

pub mod ckpt;
pub mod ckpt_vae;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod metal;

use half::{bf16, f16};

pub fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

pub fn bf16_slice_bytes(vals: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &x in vals {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

pub fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn to_bf16(vals: &[f32]) -> Vec<bf16> {
    vals.iter().map(|&v| bf16::from_f32(v)).collect()
}

pub fn from_bf16(vals: &[bf16]) -> Vec<f32> {
    vals.iter().map(|v| v.to_f32()).collect()
}

pub fn f64_to_f32(vals: &[f64]) -> Vec<f32> {
    vals.iter().map(|&v| v as f32).collect()
}

/// Deterministic SplitMix64 uniform vector in `[-scale, scale]`.
pub fn det_vec_raw(mut state: u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

/// Deterministic SplitMix64 uniform vector in `[-scale, scale]` seeded with `seed`.
pub fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    det_vec_raw(seed.wrapping_add(0x9E37_79B9_7F4A_7C15), len, scale)
}

/// Deterministic signed INT8 vector in `[-120, 120]`.
pub fn det_i8(seed: u64, len: usize) -> Vec<i8> {
    let mut s = seed.wrapping_add(0x517C_C1B7_2722_0A95);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((s >> 33) % 241) as i32 - 120) as i8
        })
        .collect()
}

pub fn lcg_f32(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
    bits * 2.0 - 1.0
}

pub fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xd, yd) = (f64::from(x), f64::from(y));
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

pub fn cosine_sim_bf16(a: &[bf16], b: &[bf16]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xd, yd) = (f64::from(x.to_f32()), f64::from(y.to_f32()));
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

pub fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

pub fn max_bf16_diff(a: &[bf16], b: &[bf16]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
        .fold(0.0_f32, f32::max)
}

pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn apply_rope_cpu(x: &[f64], cos: &[f32], sin: &[f32]) -> Vec<f64> {
    let half = x.len() / 2;
    let mut out = vec![0.0_f64; x.len()];
    for i in 0..half {
        let (a, b) = (x[i], x[half + i]);
        let (c, s) = (f64::from(cos[i]), f64::from(sin[i]));
        out[i] = a * c - b * s;
        out[half + i] = b * c + a * s;
    }
    out
}

/// Exact Regular Hadamard `H_4^{\otimes k} / sqrt(G)` (or Walsh-Hadamard for non-pow4 powers of 2).
pub fn cpu_fwht_block(data: &mut [f64], group_size: usize) {
    let inv_sqrt = 1.0 / (group_size as f64).sqrt();
    let is_pow4 =
        group_size >= 4 && group_size.is_power_of_two() && (group_size & 0x5555_5555) != 0;
    for chunk in data.chunks_exact_mut(group_size) {
        if is_pow4 {
            let mut stride = 1;
            while stride < group_size {
                for base in (0..group_size).step_by(stride * 4) {
                    for off in 0..stride {
                        let a = chunk[base + off];
                        let b = chunk[base + off + stride];
                        let c = chunk[base + off + 2 * stride];
                        let d = chunk[base + off + 3 * stride];
                        let s = (a + b) + (c + d);
                        chunk[base + off] = s - 2.0 * d;
                        chunk[base + off + stride] = s - 2.0 * c;
                        chunk[base + off + 2 * stride] = s - 2.0 * b;
                        chunk[base + off + 3 * stride] = s - 2.0 * a;
                    }
                }
                stride <<= 2;
            }
        } else {
            let mut stride = 1;
            while stride < group_size {
                for base in (0..group_size).step_by(stride * 2) {
                    for off in 0..stride {
                        let a = chunk[base + off];
                        let b = chunk[base + off + stride];
                        chunk[base + off] = a + b;
                        chunk[base + off + stride] = a - b;
                    }
                }
                stride <<= 1;
            }
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

/// Applies offline FWHT + per-row absmax INT8 quantization to `[out_f, in_f]` weights.
pub fn quantize_convrot_i8(
    w_f32: &[f32],
    out_f: usize,
    in_f: usize,
    group_size: usize,
) -> (Vec<u8>, Vec<f32>) {
    let mut w_rot: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
    for row in w_rot.chunks_exact_mut(in_f) {
        cpu_fwht_block(row, group_size);
    }
    let mut w_i8 = vec![0u8; out_f * in_f];
    let mut scales = vec![0.0_f32; out_f];
    for r in 0..out_f {
        let row = &w_rot[r * in_f..(r + 1) * in_f];
        let max_abs = row
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-8);
        let sc = (max_abs / 127.0) as f32;
        scales[r] = sc;
        for c in 0..in_f {
            let q = (row[c] / f64::from(sc)).round().clamp(-127.0, 127.0) as i8;
            w_i8[r * in_f + c] = q as u8;
        }
    }
    (w_i8, scales)
}

pub fn cpu_gelu_tanh_f64(v: f64) -> f64 {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let inner = (SQRT_2_OVER_PI * (v + 0.044_715 * v * v * v)).clamp(-15.0, 15.0);
    0.5 * v * (1.0 + inner.tanh())
}

pub fn assert_bf16_close(got: &[bf16], exp: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        let gv = f64::from(g.to_f32());
        assert!(gv.is_finite(), "{label}: non-finite at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

pub fn assert_f32_close(got: &[f32], exp: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        let gv = f64::from(g);
        assert!(gv.is_finite(), "{label}: non-finite at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

pub fn unpatchify_bf16_to_rgb24(
    patched: &[bf16],
    t: usize,
    px_h: usize,
    px_w: usize,
    ps: usize,
) -> Vec<u8> {
    let (h, w, out_c) = (px_h / ps, px_w / ps, 3 * ps * ps);
    let mut rgb = vec![0u8; t * px_h * px_w * 3];
    for ft in 0..t {
        for hi in 0..h {
            for wi in 0..w {
                let base = ((ft * h + hi) * w + wi) * out_c;
                for ph in 0..ps {
                    for pw in 0..ps {
                        let dst = ((ft * px_h + hi * ps + ph) * px_w + (wi * ps + pw)) * 3;
                        for ch in 0..3 {
                            let pc = (ch * ps + pw) * ps + ph;
                            let v =
                                (patched[base + pc].to_f32().clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0;
                            rgb[dst + ch] = v.round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
    }
    rgb
}

pub fn cpu_linear_bf16_f64(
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
            let mut acc = bias.map_or(0.0, |b| f64::from(b[c].to_f32()));
            for p in 0..k {
                acc += f64::from(x[r * k + p].to_f32()) * f64::from(w[c * k + p].to_f32());
            }
            out[r * n + c] = acc;
        }
    }
    out
}

pub fn cpu_linear_int8_f64(
    x: &[bf16],
    w: &[i8],
    scales: &[f32],
    bias: Option<&[bf16]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut dot = 0.0_f64;
            for p in 0..k {
                dot += f64::from(x[r * k + p].to_f32()) * f64::from(w[c * k + p]);
            }
            out[r * n + c] =
                dot * f64::from(scales[c]) + bias.map_or(0.0, |b| f64::from(b[c].to_f32()));
        }
    }
    out
}

pub fn cpu_layernorm_adaln_f64(
    x: &[bf16],
    scale: &[bf16],
    shift: &[bf16],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean: f64 = row.iter().map(|v| f64::from(v.to_f32())).sum::<f64>() / dim as f64;
        let var: f64 = row
            .iter()
            .map(|v| (f64::from(v.to_f32()) - mean).powi(2))
            .sum::<f64>()
            / dim as f64;
        let inv = (var + f64::from(eps)).sqrt().recip();
        for c in 0..dim {
            let norm = (f64::from(row[c].to_f32()) - mean) * inv;
            out[r * dim + c] =
                norm * (1.0 + f64::from(scale[c].to_f32())) + f64::from(shift[c].to_f32());
        }
    }
    out
}

pub fn cpu_conv3d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    ci: usize,
    co: usize,
    t: usize,
    hh: usize,
    ww: usize,
    (kt, kh, kw): (usize, usize, usize),
    mode: u32,
) -> Vec<f64> {
    let mut exp = vec![0.0_f64; co * t * hh * ww];
    for oc in 0..co {
        for ot in 0..t {
            for oh in 0..hh {
                for ow in 0..ww {
                    let mut acc = bias.map_or(0.0, |b| f64::from(b[oc]));
                    for ic in 0..ci {
                        for dt in 0..kt {
                            let it_raw = match mode {
                                0 | 1 => ot as isize + dt as isize - (kt / 2) as isize,
                                _ => ot as isize + dt as isize - (kt - 1) as isize,
                            };
                            let it = if mode == 0 {
                                if it_raw < 0 || it_raw >= t as isize {
                                    continue;
                                }
                                it_raw as usize
                            } else {
                                it_raw.clamp(0, (t - 1) as isize) as usize
                            };
                            for dh in 0..kh {
                                let ih = oh as isize + dh as isize - (kh / 2) as isize;
                                if ih < 0 || ih >= hh as isize {
                                    continue;
                                }
                                for dw in 0..kw {
                                    let iw = ow as isize + dw as isize - (kw / 2) as isize;
                                    if iw < 0 || iw >= ww as isize {
                                        continue;
                                    }
                                    let xv = f64::from(
                                        x[((ic * t + it) * hh + ih as usize) * ww + iw as usize],
                                    );
                                    let wv = f64::from(
                                        w[(((oc * ci + ic) * kt + dt) * kh + dh) * kw + dw],
                                    );
                                    acc += xv * wv;
                                }
                            }
                        }
                    }
                    exp[((oc * t + ot) * hh + oh) * ww + ow] = acc;
                }
            }
        }
    }
    exp
}

pub fn cpu_conv2d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    b: usize,
    ci: usize,
    co: usize,
    hh: usize,
    ww: usize,
    (kh, kw): (usize, usize),
    causal_h: bool,
) -> Vec<f64> {
    let mut exp = vec![0.0_f64; b * co * hh * ww];
    let pad_h = if causal_h { kh - 1 } else { kh / 2 } as isize;
    let pad_w = (kw / 2) as isize;
    for bi in 0..b {
        for oc in 0..co {
            for oh in 0..hh {
                for ow in 0..ww {
                    let mut acc = bias.map_or(0.0, |bs| f64::from(bs[oc]));
                    for ic in 0..ci {
                        for dh in 0..kh {
                            let ih = oh as isize + dh as isize - pad_h;
                            if ih < 0 || ih >= hh as isize {
                                continue;
                            }
                            for dw in 0..kw {
                                let iw = ow as isize + dw as isize - pad_w;
                                if iw < 0 || iw >= ww as isize {
                                    continue;
                                }
                                let xv = f64::from(
                                    x[((bi * ci + ic) * hh + ih as usize) * ww + iw as usize],
                                );
                                let wv = f64::from(w[((oc * ci + ic) * kh + dh) * kw + dw]);
                                acc += xv * wv;
                            }
                        }
                    }
                    exp[((bi * co + oc) * hh + oh) * ww + ow] = acc;
                }
            }
        }
    }
    exp
}

pub fn cpu_conv1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    ci: usize,
    co: usize,
    len: usize,
    k: usize,
    dil: usize,
) -> Vec<f64> {
    let pad = ((k - 1) * dil) as isize / 2;
    let mut exp = vec![0.0_f64; co * len];
    for oc in 0..co {
        for t in 0..len {
            let mut acc = bias.map_or(0.0, |b| f64::from(b[oc]));
            for ic in 0..ci {
                for dk in 0..k {
                    let it = t as isize + (dk * dil) as isize - pad;
                    if it >= 0 && it < len as isize {
                        acc += f64::from(x[ic * len + it as usize])
                            * f64::from(w[(oc * ci + ic) * k + dk]);
                    }
                }
            }
            exp[oc * len + t] = acc;
        }
    }
    exp
}

pub fn cpu_transpose_conv1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    ci: usize,
    co: usize,
    l_in: usize,
    l_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> Vec<f64> {
    let mut exp = vec![0.0_f64; co * l_out];
    if let Some(b) = bias {
        for oc in 0..co {
            exp[oc * l_out..(oc + 1) * l_out].fill(f64::from(b[oc]));
        }
    }
    for ic in 0..ci {
        for it in 0..l_in {
            let xv = f64::from(x[ic * l_in + it]);
            for dk in 0..k {
                let ot_s = (it * stride + dk) as isize - pad as isize;
                if ot_s >= 0 && ot_s < l_out as isize {
                    let ot = ot_s as usize;
                    for oc in 0..co {
                        exp[oc * l_out + ot] += xv * f64::from(w[(ic * co + oc) * k + dk]);
                    }
                }
            }
        }
    }
    exp
}

/// FP64 CPU reference for Flash SDPA supporting GQA, optional causal mask, optional sliding
/// window (`window > 0`), and optional left-pad mask (`first_valid_k > 0`).
pub fn cpu_flash_sdpa_f32(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    l_q: usize,
    l_k: usize,
    h_q: usize,
    h_kv: usize,
    d: usize,
    scale: f32,
    is_causal: bool,
    window: usize,
    first_valid_k: usize,
) -> Vec<f32> {
    let mut cpu = vec![0.0_f32; l_q * h_q * d];
    let gqa = h_q / h_kv;
    for h in 0..h_q {
        let kvh = h / gqa;
        for qi in 0..l_q {
            let mut k_lo = first_valid_k;
            if window > 0 {
                k_lo = k_lo.max(qi.saturating_sub(window - 1));
            }
            let k_hi = if is_causal { (qi + 1).min(l_k) } else { l_k };
            if k_lo >= k_hi {
                continue;
            }
            let mut scores = Vec::with_capacity(k_hi - k_lo);
            let mut max_s = f64::NEG_INFINITY;
            for ki in k_lo..k_hi {
                let mut dot = 0.0_f64;
                for dd in 0..d {
                    dot += f64::from(q[(qi * h_q + h) * d + dd].to_f32())
                        * f64::from(k[(ki * h_kv + kvh) * d + dd].to_f32());
                }
                let s = dot * f64::from(scale);
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut sum = 0.0_f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            for dd in 0..d {
                let mut acc = 0.0_f64;
                for (idx, ki) in (k_lo..k_hi).enumerate() {
                    acc += (scores[idx] / sum) * f64::from(v[(ki * h_kv + kvh) * d + dd].to_f32());
                }
                cpu[(qi * h_q + h) * d + dd] = acc as f32;
            }
        }
    }
    cpu
}
