//! FP64 golden numerical bounds & algebraic invariant E2E test suite for `qwen4-rs-reference`
//! (`clade:VP-50` Domain D50).
//!
//! Strictly orthogonal to `qwen4_reference_e2e.rs`: verifies 0-ULP FP64 oracle parity,
//! bilinearity/distributivity, extreme scales (`±1e18`, `±1e20`, `±1e38`), subnormal/bf16
//! monotonicity, batch-row NaN/Inf poison isolation, exact MoE top-k score ties, 1D RoPE & 3D
//! MRoPE norm/shift invariance up to `pos=131_072`, GQA causal attention prefill-vs-decode parity
//! (`< 1e-5`) and bit-exact future-token poison invariance, GDN linear attention algebraic decay
//! laws & causal poison isolation, and a full 2-layer hybrid GDN + QSA + MoE + LM Head stack.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use qwen4_rs_reference::{
    AffineQuant, Rng, bf16, ops,
    quant::{SUPPORTED_BITS, SUPPORTED_GROUP_SIZES},
};

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum();
    let den: f64 = b.iter().map(|&y| f64::from(y).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn assert_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: bit mismatch at idx={i} ({x} vs {y})"
        );
    }
}

/// Applies Qwen4 partial RoPE (NeoX half-split over `[0..rotary_dim]`, leaving `[rotary_dim..d]`
/// untouched) in f64 trigonometry.
fn apply_partial_rope_1d(vec: &mut [f32], pos: usize, rotary_dim: usize, theta: f64) {
    let half = rotary_dim / 2;
    for i in 0..half {
        let freq = theta.powf(-(2.0 * i as f64) / rotary_dim as f64);
        let angle = (pos as f64) * freq;
        let (sin, cos) = angle.sin_cos();
        let x0 = f64::from(vec[i]);
        let x1 = f64::from(vec[i + half]);
        vec[i] = (x0 * cos - x1 * sin) as f32;
        vec[i + half] = (x0 * sin + x1 * cos) as f32;
    }
}

/// Applies Qwen4 3D MRoPE partitioning `half = rotary_dim / 2` frequencies across `(t, h, w)`
/// sections `[sec_t, sec_h, sec_w]` summing to `half`.
fn apply_mrope_3d(
    vec: &mut [f32],
    pos_thw: [usize; 3],
    sections: [usize; 3],
    rotary_dim: usize,
    theta: f64,
) {
    let half = rotary_dim / 2;
    assert_eq!(sections.iter().sum::<usize>(), half);
    for i in 0..half {
        let pos = if i < sections[0] {
            pos_thw[0]
        } else if i < sections[0] + sections[1] {
            pos_thw[1]
        } else {
            pos_thw[2]
        };
        let freq = theta.powf(-(2.0 * i as f64) / rotary_dim as f64);
        let angle = (pos as f64) * freq;
        let (sin, cos) = angle.sin_cos();
        let x0 = f64::from(vec[i]);
        let x1 = f64::from(vec[i + half]);
        vec[i] = (x0 * cos - x1 * sin) as f32;
        vec[i + half] = (x0 * sin + x1 * cos) as f32;
    }
}

/// Reference GQA causal self-attention layer built purely on `qwen4-rs-reference::ops`.
struct RefGqaLayer {
    hq: usize,
    hk: usize,
    d: usize,
    rotary_dim: usize,
    theta: f64,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wg: Vec<f32>,
    wo: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

impl RefGqaLayer {
    fn random(rng: &mut Rng, hq: usize, hk: usize, d: usize, rotary_dim: usize) -> Self {
        let model_d = hq * d;
        let kv_d = hk * d;
        Self {
            hq,
            hk,
            d,
            rotary_dim,
            theta: 10_000_000.0,
            wq: rng.normal(model_d * model_d, 0.08),
            wk: rng.normal(kv_d * model_d, 0.08),
            wv: rng.normal(kv_d * model_d, 0.08),
            wg: rng.normal(model_d * model_d, 0.08),
            wo: rng.normal(model_d * model_d, 0.08),
            q_norm: vec![1.0_f32; d],
            k_norm: vec![1.0_f32; d],
        }
    }

    fn forward_with_kv(
        &self,
        x: &[f32],
        s: usize,
        offset: usize,
        k_cache: &mut Vec<Vec<f32>>,
        v_cache: &mut Vec<Vec<f32>>,
    ) -> Vec<f32> {
        let model_d = self.hq * self.d;
        let kv_d = self.hk * self.d;
        let gqa = self.hq / self.hk;
        let scale = (self.d as f64).sqrt().recip();

        let q_raw = ops::matmul_nt(x, s, model_d, &self.wq, model_d).expect("q");
        let k_raw = ops::matmul_nt(x, s, model_d, &self.wk, kv_d).expect("k");
        let v_raw = ops::matmul_nt(x, s, model_d, &self.wv, kv_d).expect("v");
        let gate_raw = ops::matmul_nt(x, s, model_d, &self.wg, model_d).expect("g");

        let mut attn_out = vec![0.0_f32; s * model_d];

        for t in 0..s {
            let pos = offset + t;
            // Norm + RoPE K and push to KV cache at exact causal position `pos`.
            let mut k_heads = Vec::with_capacity(kv_d);
            for kh in 0..self.hk {
                let slice = &k_raw[t * kv_d + kh * self.d..t * kv_d + (kh + 1) * self.d];
                let mut kn = ops::rms_norm(slice, 1, self.d, &self.k_norm, 1e-6).expect("kn");
                apply_partial_rope_1d(&mut kn, pos, self.rotary_dim, self.theta);
                k_heads.extend_from_slice(&kn);
            }
            let v_heads = v_raw[t * kv_d..(t + 1) * kv_d].to_vec();
            k_cache.push(k_heads);
            v_cache.push(v_heads);

            // Causal attention strictly over `0..=pos` (never reads future entries!).
            let causal_len = pos + 1;
            for qh in 0..self.hq {
                let kh = qh / gqa;
                let q_slice = &q_raw[t * model_d + qh * self.d..t * model_d + (qh + 1) * self.d];
                let mut qn = ops::rms_norm(q_slice, 1, self.d, &self.q_norm, 1e-6).expect("qn");
                apply_partial_rope_1d(&mut qn, pos, self.rotary_dim, self.theta);

                let mut scores = Vec::with_capacity(causal_len);
                for k_entry in k_cache.iter().take(causal_len) {
                    let kp = &k_entry[kh * self.d..(kh + 1) * self.d];
                    let dot: f64 = qn
                        .iter()
                        .zip(kp)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    scores.push((dot * scale) as f32);
                }
                let probs = ops::softmax(&scores);
                for c in 0..self.d {
                    let mut acc = 0.0_f64;
                    for prev in 0..causal_len {
                        acc += f64::from(probs[prev]) * f64::from(v_cache[prev][kh * self.d + c]);
                    }
                    let gate = ops::sigmoid(gate_raw[t * model_d + qh * self.d + c]);
                    attn_out[t * model_d + qh * self.d + c] = (acc as f32) * gate;
                }
            }
        }

        ops::matmul_nt(&attn_out, s, model_d, &self.wo, model_d).expect("wo")
    }
}

/// Reference Gated DeltaNet recurrent layer built on `qwen4-rs-reference::ops`.
struct RefGdnLayer {
    hk: usize,
    hv: usize,
    d: usize,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wg: Vec<f32>,
    wb: Vec<f32>,
    wo: Vec<f32>,
    norm_w: Vec<f32>,
}

impl RefGdnLayer {
    fn random(rng: &mut Rng, hk: usize, hv: usize, d: usize, model_d: usize) -> Self {
        Self {
            hk,
            hv,
            d,
            wq: rng.normal(hk * d * model_d, 0.08),
            wk: rng.normal(hk * d * model_d, 0.08),
            wv: rng.normal(hv * d * model_d, 0.08),
            wg: rng.normal(hv * model_d, 0.1),
            wb: rng.normal(hv * model_d, 0.1),
            wo: rng.normal(model_d * (hv * d), 0.08),
            norm_w: vec![1.0_f32; d],
        }
    }

    fn forward_with_state(
        &self,
        x: &[f32],
        s: usize,
        model_d: usize,
        state: &mut [f32],
    ) -> Vec<f32> {
        let q_all = ops::matmul_nt(x, s, model_d, &self.wq, self.hk * self.d).expect("q");
        let k_all = ops::matmul_nt(x, s, model_d, &self.wk, self.hk * self.d).expect("k");
        let v_all = ops::matmul_nt(x, s, model_d, &self.wv, self.hv * self.d).expect("v");
        let g_all = ops::matmul_nt(x, s, model_d, &self.wg, self.hv).expect("g");
        let b_all = ops::matmul_nt(x, s, model_d, &self.wb, self.hv).expect("b");

        let ratio = self.hv / self.hk;
        let mut y_all = vec![0.0_f32; s * self.hv * self.d];

        for t in 0..s {
            for h in 0..self.hv {
                let kh = h / ratio;
                let q_raw = &q_all[(t * self.hk + kh) * self.d..(t * self.hk + kh + 1) * self.d];
                let k_raw = &k_all[(t * self.hk + kh) * self.d..(t * self.hk + kh + 1) * self.d];
                let v = &v_all[(t * self.hv + h) * self.d..(t * self.hv + h + 1) * self.d];

                // L2-normalize Q and K like Qwen4 GDN
                let q = ops::rms_norm(q_raw, 1, self.d, &self.norm_w, 1e-6).expect("qn");
                let k = ops::rms_norm(k_raw, 1, self.d, &self.norm_w, 1e-6).expect("kn");
                let g = ops::sigmoid(g_all[t * self.hv + h]);
                let beta = ops::sigmoid(b_all[t * self.hv + h]);

                let st = &mut state[h * self.d * self.d..(h + 1) * self.d * self.d];
                for elem in st.iter_mut() {
                    *elem *= g;
                }
                let pred = ops::matmul_nt(&k, 1, self.d, st, self.d).expect("pred");
                for r in 0..self.d {
                    let delta = beta * (v[r] - pred[r]);
                    for c in 0..self.d {
                        st[r * self.d + c] += delta * k[c];
                    }
                }
                let y = ops::matmul_nt(&q, 1, self.d, st, self.d).expect("y");
                let y_norm = ops::rms_norm(&y, 1, self.d, &self.norm_w, 1e-6).expect("yn");
                y_all[(t * self.hv + h) * self.d..(t * self.hv + h + 1) * self.d]
                    .copy_from_slice(&y_norm);
            }
        }

        ops::matmul_nt(&y_all, s, self.hv * self.d, &self.wo, model_d).expect("wo")
    }
}

#[test]
fn test_num_fp64_golden_matmul_nt_vs_naive_fp64_ulp_bound() {
    let mut rng = Rng::new(0xFA64_0001);
    for (m, k, n) in [
        (1, 1, 1),
        (1, 17, 3),
        (3, 65, 7),
        (7, 257, 13),
        (17, 128, 19),
    ] {
        let a = rng.normal(m * k, 0.5);
        let b = rng.normal(n * k, 0.5);
        let got = ops::matmul_nt(&a, m, k, &b, n).expect("matmul");

        let mut golden = Vec::with_capacity(m * n);
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for p in 0..k {
                    acc += f64::from(a[i * k + p]) * f64::from(b[j * k + p]);
                }
                golden.push(acc as f32);
            }
        }
        assert_bits_eq(&got, &golden, &format!("matmul_nt ({m},{k},{n})"));
    }
}

#[test]
fn test_num_matmul_nt_bilinearity_distributivity_and_associativity_bound() {
    let mut rng = Rng::new(0xFA64_0002);
    let (m, k, n, p) = (5_usize, 13_usize, 7_usize, 9_usize);
    let a1 = rng.normal(m * k, 0.4);
    let a2 = rng.normal(m * k, 0.4);
    let b = rng.normal(n * k, 0.4);
    let c = rng.normal(p * n, 0.4);

    // Bilinearity: (2.5 * A1 - 1.25 * A2) B^T == 2.5 (A1 B^T) - 1.25 (A2 B^T)
    let combo_a: Vec<f32> = a1
        .iter()
        .zip(&a2)
        .map(|(&x, &y)| 2.5 * x - 1.25 * y)
        .collect();
    let lhs = ops::matmul_nt(&combo_a, m, k, &b, n).expect("lhs");
    let y1 = ops::matmul_nt(&a1, m, k, &b, n).expect("y1");
    let y2 = ops::matmul_nt(&a2, m, k, &b, n).expect("y2");
    let rhs: Vec<f32> = y1
        .iter()
        .zip(&y2)
        .map(|(&u, &v)| 2.5 * u - 1.25 * v)
        .collect();
    assert!(rel_l2(&lhs, &rhs) < 1e-6);

    // Associativity: (A1 B^T) C^T == A1 (C B)^T
    let ab = ops::matmul_nt(&a1, m, k, &b, n).expect("ab");
    let left = ops::matmul_nt(&ab, m, n, &c, p).expect("left");
    // Compute CB = C[p, n] @ B[n, k] -> transpose B to [k, n] for matmul_nt
    let mut bt = vec![0.0_f32; k * n];
    for r in 0..n {
        for col in 0..k {
            bt[col * n + r] = b[r * k + col];
        }
    }
    let cb = ops::matmul_nt(&c, p, n, &bt, k).expect("cb");
    let right = ops::matmul_nt(&a1, m, k, &cb, p).expect("right");
    assert!(rel_l2(&left, &right) < 1e-5);
}

#[test]
fn test_num_matmul_nt_extreme_scales_and_subnormal_stability() {
    let a_big = [1e18_f32, -1e18, 2e18, 0.5e18];
    let b_small = [1e-18_f32, 2e-18, 1e-18, -2e-18];
    let y = ops::matmul_nt(&a_big, 1, 4, &b_small, 1).expect("extreme scale");
    // Expected: 1 - 2 + 2 - 1 = 0.0
    assert!(y[0].is_finite() && y[0].abs() < 1e-6, "got {}", y[0]);

    let a_sub = [f32::MIN_POSITIVE; 8];
    let b_one = [1.0_f32; 8];
    let y_sub = ops::matmul_nt(&a_sub, 1, 8, &b_one, 1).expect("subnormal");
    assert!((y_sub[0] - 8.0 * f32::MIN_POSITIVE).abs() <= f32::MIN_POSITIVE);
}

#[test]
fn test_num_matmul_nt_batch_row_nan_inf_poison_isolation() {
    let mut rng = Rng::new(0xFA64_0004);
    let (m, k, n) = (5_usize, 32_usize, 16_usize);
    let a_clean = rng.normal(m * k, 0.5);
    let b = rng.normal(n * k, 0.5);
    let y_clean = ops::matmul_nt(&a_clean, m, k, &b, n).expect("clean");

    let mut a_poison = a_clean;
    a_poison[k..2 * k].fill(f32::NAN);
    a_poison[2 * k..3 * k].fill(f32::INFINITY);
    a_poison[3 * k..4 * k].fill(f32::NEG_INFINITY);
    let y_poison = ops::matmul_nt(&a_poison, m, k, &b, n).expect("poison");

    assert_bits_eq(&y_poison[..n], &y_clean[..n], "row 0");
    assert_bits_eq(&y_poison[4 * n..5 * n], &y_clean[4 * n..5 * n], "row 4");
    assert!(y_poison[n..2 * n].iter().all(|v| v.is_nan()));
}

#[test]
fn test_num_quantized_matmul_nt_batch_row_poison_isolation() {
    let mut rng = Rng::new(0xFA64_0005);
    let (m, n, k) = (4_usize, 16_usize, 128_usize);
    let x_clean = rng.normal(m * k, 0.3);
    let w = rng.normal(n * k, 0.15);

    for bits in SUPPORTED_BITS {
        let q = AffineQuant::quantize(&w, n, k, bits, 64).expect("q");
        let y_clean = ops::quantized_matmul_nt(&x_clean, m, &q).expect("clean");
        let mut x_poison = x_clean.clone();
        x_poison[k..2 * k].fill(f32::NAN);
        x_poison[2 * k..3 * k].fill(f32::INFINITY);
        let y_poison = ops::quantized_matmul_nt(&x_poison, m, &q).expect("poison");

        assert_bits_eq(&y_poison[..n], &y_clean[..n], &format!("bits={bits} row0"));
        assert_bits_eq(
            &y_poison[3 * n..4 * n],
            &y_clean[3 * n..4 * n],
            &format!("bits={bits} row3"),
        );
    }
}

#[test]
fn test_num_softmax_extreme_negative_and_positive_scales_fp64_golden() {
    let cases = [
        vec![-1e38_f32, -1e38, -1e38],
        vec![1e38_f32 - 1e31, 1e38, 1e38],
        vec![-88.0_f32, -89.0, -90.0, -100.0],
        vec![0.0_f32, -1000.0, -500.0, 2.0],
        vec![-500.0_f32, -499.0, -498.0],
    ];
    for (idx, row) in cases.iter().enumerate() {
        let got = ops::softmax(row);
        assert!(got.iter().all(|v| v.is_finite() && *v >= 0.0), "case {idx}");
        let sum: f64 = got.iter().map(|&v| f64::from(v)).sum();
        assert!((sum - 1.0).abs() < 1e-6, "case {idx} sum={sum}");

        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = row
            .iter()
            .map(|&v| (f64::from(v) - f64::from(max_v)).exp())
            .collect();
        let esum: f64 = exps.iter().sum();
        let golden: Vec<f32> = exps.iter().map(|&e| (e / esum) as f32).collect();
        assert!(max_abs_err(&got, &golden) < 1e-6, "case {idx}");
    }
}

#[test]
fn test_num_softmax_temperature_limits_and_permutation_equivariance() {
    let logits = [-1.5_f32, 0.25, 2.75, 1.0, -0.5, 2.0];
    let cold: Vec<f32> = logits.iter().map(|&v| v / 0.01).collect();
    let p_cold = ops::softmax(&cold);
    assert!(p_cold[2] > 0.999_99);

    let hot: Vec<f32> = logits.iter().map(|&v| v / 1000.0).collect();
    let p_hot = ops::softmax(&hot);
    let uniform = 1.0_f32 / logits.len() as f32;
    assert!(p_hot.iter().all(|&p| (p - uniform).abs() < 5e-3));

    // Permutation equivariance
    let perm = [3_usize, 0, 5, 2, 1, 4];
    let p_base = ops::softmax(&logits);
    let perm_logits: Vec<f32> = perm.iter().map(|&i| logits[i]).collect();
    let p_perm = ops::softmax(&perm_logits);
    for (out_i, &src_i) in perm.iter().enumerate() {
        assert!((p_perm[out_i] - p_base[src_i]).abs() < 1e-6);
    }
}

#[test]
fn test_num_rms_norm_extreme_magnitude_1e20_and_1e_20_f64_prevents_overflow() {
    // In f32, (1e20)^2 = inf and (1e-20)^2 = 0.0; `ops::rms_norm` accumulates in f64!
    let base = [1.0_f32, -2.0, 3.0, -4.0, 2.0, -1.0, 0.5, -0.5];
    let w = [1.0_f32; 8];
    let y_base = ops::rms_norm(&base, 1, 8, &w, 0.0).expect("base");

    for scale in [1e20_f32, 1e-20_f32, -1e19_f32] {
        let scaled: Vec<f32> = base.iter().map(|&v| v * scale).collect();
        let y = ops::rms_norm(&scaled, 1, 8, &w, 0.0).expect("extreme rms");
        assert!(y.iter().all(|v| v.is_finite()), "scale={scale} non-finite");
        let sign = scale.signum();
        let expected: Vec<f32> = y_base.iter().map(|&v| v * sign).collect();
        assert!(
            max_abs_err(&y, &expected) < 1e-5,
            "scale={scale} diverged: {y:?} vs {expected:?}"
        );
    }
}

#[test]
fn test_num_rms_norm_negative_weights_and_row_poison_isolation() {
    let x_clean = [
        1.0_f32, -2.0, 3.0, -4.0, // row 0
        0.5, 1.5, -0.5, 2.5, // row 1
        -3.0, 1.0, 2.0, -1.0, // row 2
    ];
    let w = [-10.0_f32, 0.0, 5.0, -0.25];
    let y_clean = ops::rms_norm(&x_clean, 3, 4, &w, 1e-6).expect("clean");
    assert_eq!(y_clean[1], 0.0);
    assert_eq!(y_clean[5], 0.0);
    assert_eq!(y_clean[9], 0.0);

    let mut x_poison = x_clean;
    x_poison[4..8].fill(f32::NAN);
    let y_poison = ops::rms_norm(&x_poison, 3, 4, &w, 1e-6).expect("poison");
    assert_bits_eq(&y_poison[..4], &y_clean[..4], "row 0");
    assert_bits_eq(&y_poison[8..12], &y_clean[8..12], "row 2");
}

#[test]
fn test_num_top_k_and_argmax_adversarial_ties_nan_inf_and_subnormals() {
    // 256-way exact tie -> strictly ascending [0..k]
    let all_tied = vec![-0.125_f32; 256];
    assert_eq!(
        ops::top_k(&all_tied, 8).expect("256 tie"),
        vec![0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(ops::argmax(&all_tied).expect("argmax tie"), 0);

    // Special float ordering via `total_cmp`: NaN > +Inf > subnormal > +0.0 > -0.0 > -subnormal >
    // -Inf
    let specials = [
        f32::NEG_INFINITY,
        -f32::MIN_POSITIVE,
        -0.0_f32,
        0.0_f32,
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NAN,
    ];
    let ranked = ops::top_k(&specials, specials.len()).expect("specials");
    assert_eq!(ranked, vec![6, 5, 4, 3, 2, 1, 0]);
}

#[test]
fn test_num_sigmoid_and_silu_extreme_inputs_and_fp64_derivative_consistency() {
    assert_eq!(ops::sigmoid(f32::INFINITY), 1.0);
    assert_eq!(ops::sigmoid(f32::NEG_INFINITY), 0.0);
    for x in [
        -1e20_f32, -1000.0, -88.0, -20.0, 0.0, 20.0, 88.0, 1000.0, 1e20,
    ] {
        let s = ops::sigmoid(x);
        let u = ops::silu(x);
        assert!(
            s.is_finite() && (0.0..=1.0).contains(&s),
            "sigmoid({x})={s}"
        );
        assert!(u.is_finite(), "silu({x})={u}");
    }

    // Check numerical derivative of silu(x) matches analytic sigmoid(x) * (1 + x * (1 -
    // sigmoid(x))).
    let h = 1e-3_f32;
    for x in [-4.0_f32, -1.5, -0.25, 0.0, 0.25, 1.5, 4.0] {
        let fd = (f64::from(ops::silu(x + h)) - f64::from(ops::silu(x - h))) / (2.0 * f64::from(h));
        let sig = 1.0 / (1.0 + (-f64::from(x)).exp());
        let analytic = sig * (1.0 + f64::from(x) * (1.0 - sig));
        assert!(
            (fd - analytic).abs() < 1e-3,
            "silu'({x}): fd={fd} analytic={analytic}"
        );
    }
}

#[test]
fn test_num_bf16_subnormals_overflow_boundaries_and_monotonicity() {
    // Smallest positive bf16 subnormal is 2^-133 (0x0001).
    let tiny = bf16::from_bits(&[0x0001])[0];
    assert!(tiny > 0.0 && tiny.is_finite());
    assert_eq!(bf16::to_bits(&[tiny]), vec![0x0001]);

    // Largest finite bf16 is 0x7F7F (~3.3895e38); 3.4e38 overflows to +Inf.
    let max_bf16 = bf16::from_bits(&[0x7F7F])[0];
    assert!(max_bf16.is_finite());
    assert!(bf16::round(3.4e38_f32).is_infinite());

    // Monotonicity: x <= y => bf16::round(x) <= bf16::round(y)
    let mut prev = f32::NEG_INFINITY;
    for i in -5000..=5000 {
        let x = (i as f32) * 0.001_37;
        let r = bf16::round(x);
        assert!(
            r >= prev,
            "bf16::round broke monotonicity at {x}: {r} < {prev}"
        );
        prev = r;
    }
}

#[test]
fn test_num_affine_quant_asymmetric_outliers_and_negative_only_groups() {
    let mut cases: Vec<Vec<f32>> = vec![
        (0..128).map(|i| -10.0 + (i as f32) * 0.04).collect(), // all negative
        (0..128).map(|i| 5.0 + (i as f32) * 0.04).collect(),   // all positive
    ];
    let mut outlier = vec![0.01_f32; 128];
    outlier[0] = 0.0;
    outlier[63] = 10.0; // 1000:1 spike
    outlier[127] = -10.0;
    cases.push(outlier);

    for (ci, w) in cases.iter().enumerate() {
        for bits in SUPPORTED_BITS {
            for gs in SUPPORTED_GROUP_SIZES {
                let q = AffineQuant::quantize(w, 1, 128, bits, gs).expect("q");
                let deq = q.dequantize();
                assert!(
                    deq.iter().all(|v| v.is_finite()),
                    "case={ci} bits={bits} gs={gs} non-finite"
                );
            }
        }
    }
}

#[test]
fn test_num_affine_quant_re_quantize_idempotency_at_8bit() {
    let mut rng = Rng::new(0xFA64_0014);
    let w = rng.normal(16 * 128, 0.2);
    let q1 = AffineQuant::quantize(&w, 16, 128, 8, 64).expect("q1");
    let d1 = q1.dequantize();
    let q2 = AffineQuant::quantize(&d1, 16, 128, 8, 64).expect("q2");
    let d2 = q2.dequantize();
    assert!(rel_l2(&d2, &d1) < 5e-3);
    assert!(cosine_sim(&d2, &d1) > 0.999_99);
}

#[test]
fn test_num_affine_quant_row_independence_poison_invariance() {
    let mut rng = Rng::new(0xFA64_0015);
    let (rows, cols) = (4_usize, 128_usize);
    let w_clean = rng.normal(rows * cols, 0.2);
    let mut w_poison = w_clean.clone();
    for (j, v) in w_poison[cols..2 * cols].iter_mut().enumerate() {
        *v = if j % 2 == 0 { 500.0 } else { -500.0 };
    }

    for bits in SUPPORTED_BITS {
        let qc = AffineQuant::quantize(&w_clean, rows, cols, bits, 64).expect("qc");
        let qp = AffineQuant::quantize(&w_poison, rows, cols, bits, 64).expect("qp");
        for r in [0_usize, 2, 3] {
            let dc = qc.dequantize_rows(r, 1).expect("dc");
            let dp = qp.dequantize_rows(r, 1).expect("dp");
            assert_bits_eq(&dp, &dc, &format!("bits={bits} row={r}"));
        }
    }
}

#[test]
fn test_num_affine_quant_u32_word_alignment_invariant_all_valid_combos() {
    for bits in SUPPORTED_BITS {
        for gs in SUPPORTED_GROUP_SIZES {
            for mult in 1..=3_usize {
                let cols = gs as usize * mult;
                let q = AffineQuant::quantize(&vec![0.1_f32; cols], 1, cols, bits, gs).expect("q");
                assert_eq!(q.packed().len() % 4, 0, "bits={bits} gs={gs} cols={cols}");
                assert_eq!(q.packed().len(), cols * bits as usize / 8);
            }
        }
    }
}

#[test]
fn test_num_rope_1d_norm_preservation_and_shift_invariance_extreme_positions() {
    let mut rng = Rng::new(0xFA64_0017);
    let (d, rotary_dim) = (256_usize, 64_usize);
    let q0 = rng.normal(d, 0.5);
    let k0 = rng.normal(d, 0.5);
    let norm_q0: f64 = q0
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();

    for theta in [10_000.0_f64, 1_000_000.0, 10_000_000.0] {
        for pos in [0_usize, 1, 7, 1024, 65_536, 131_072] {
            let mut q = q0.clone();
            apply_partial_rope_1d(&mut q, pos, rotary_dim, theta);
            let norm_q: f64 = q
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            assert!(
                (norm_q - norm_q0).abs() < 1e-4,
                "RoPE norm drift theta={theta} pos={pos}: {norm_q} vs {norm_q0}"
            );
            // Unrotated tail `[rotary_dim..d]` MUST be bit-for-bit untouched.
            assert_bits_eq(&q[rotary_dim..], &q0[rotary_dim..], "RoPE tail");
        }

        // Shift invariance: <RoPE(q, m+Δ), RoPE(k, n+Δ)> == <RoPE(q, m), RoPE(k, n)>
        let (m, n, delta) = (17_usize, 5_usize, 65_536_usize);
        let (mut qm, mut kn) = (q0.clone(), k0.clone());
        apply_partial_rope_1d(&mut qm, m, rotary_dim, theta);
        apply_partial_rope_1d(&mut kn, n, rotary_dim, theta);
        let dot_base = ops::matmul_nt(&qm, 1, d, &kn, 1).expect("dot_base")[0];

        let (mut qm2, mut kn2) = (q0.clone(), k0.clone());
        apply_partial_rope_1d(&mut qm2, m + delta, rotary_dim, theta);
        apply_partial_rope_1d(&mut kn2, n + delta, rotary_dim, theta);
        let dot_shift = ops::matmul_nt(&qm2, 1, d, &kn2, 1).expect("dot_shift")[0];

        assert!(
            (dot_base - dot_shift).abs() < 1e-4,
            "RoPE shift invariance failed theta={theta}: {dot_base} vs {dot_shift}"
        );
    }
}

#[test]
fn test_num_mrope_3d_text_degeneracy_and_spatial_shift_invariance() {
    let mut rng = Rng::new(0xFA64_0018);
    let (d, rotary_dim) = (128_usize, 64_usize);
    let sections = [12_usize, 10, 10]; // sum = 32 = rotary_dim / 2
    let theta = 10_000_000.0_f64;

    let q0 = rng.normal(d, 0.5);
    let k0 = rng.normal(d, 0.5);

    // 1. Text token degeneracy: pos_thw = [p, p, p] is bit-for-bit identical to 1D RoPE(p).
    for p in [0_usize, 1, 65_536, 131_072] {
        let mut q1d = q0.clone();
        let mut q3d = q0.clone();
        apply_partial_rope_1d(&mut q1d, p, rotary_dim, theta);
        apply_mrope_3d(&mut q3d, [p, p, p], sections, rotary_dim, theta);
        assert_bits_eq(&q3d, &q1d, &format!("MRoPE text degeneracy pos={p}"));
    }

    // 2. 3D spatial/temporal shift invariance: shifting (t,h,w) by (Δt, Δh, Δw) preserves <q, k>.
    let pos_q = [2_usize, 14, 29];
    let pos_k = [1_usize, 7, 11];
    let shift = [100_usize, 4096, 65_536];

    let (mut qa, mut ka) = (q0.clone(), k0.clone());
    apply_mrope_3d(&mut qa, pos_q, sections, rotary_dim, theta);
    apply_mrope_3d(&mut ka, pos_k, sections, rotary_dim, theta);
    let dot_a = ops::matmul_nt(&qa, 1, d, &ka, 1).expect("dot_a")[0];

    let (mut qb, mut kb) = (q0, k0);
    apply_mrope_3d(
        &mut qb,
        [
            pos_q[0] + shift[0],
            pos_q[1] + shift[1],
            pos_q[2] + shift[2],
        ],
        sections,
        rotary_dim,
        theta,
    );
    apply_mrope_3d(
        &mut kb,
        [
            pos_k[0] + shift[0],
            pos_k[1] + shift[1],
            pos_k[2] + shift[2],
        ],
        sections,
        rotary_dim,
        theta,
    );
    let dot_b = ops::matmul_nt(&qb, 1, d, &kb, 1).expect("dot_b")[0];
    assert!(
        (dot_a - dot_b).abs() < 1e-4,
        "3D MRoPE shift invariance failed: {dot_a} vs {dot_b}"
    );
}

#[test]
fn test_num_gqa_causal_attention_prefill_vs_incremental_decode_parity() {
    let mut rng = Rng::new(0xFA64_0019);
    let (hq, hk, d, rotary_dim, s) = (8_usize, 2_usize, 32_usize, 16_usize, 11_usize);
    let layer = RefGqaLayer::random(&mut rng, hq, hk, d, rotary_dim);
    let x = rng.normal(s * hq * d, 0.3);

    // Full prefill
    let (mut kc_pre, mut vc_pre) = (Vec::new(), Vec::new());
    let y_prefill = layer.forward_with_kv(&x, s, 0, &mut kc_pre, &mut vc_pre);

    // 1-by-1 incremental decode
    let (mut kc_dec, mut vc_dec) = (Vec::new(), Vec::new());
    let mut y_decode = Vec::with_capacity(y_prefill.len());
    for t in 0..s {
        let xt = &x[t * hq * d..(t + 1) * hq * d];
        y_decode.extend(layer.forward_with_kv(xt, 1, t, &mut kc_dec, &mut vc_dec));
    }

    let err = max_abs_err(&y_prefill, &y_decode);
    assert!(err < 1e-5, "GQA prefill vs 1-by-1 decode err={err}");
}

#[test]
fn test_num_gqa_causal_attention_future_token_poison_bit_exact_invariance() {
    let mut rng = Rng::new(0xFA64_0020);
    let (hq, hk, d, rotary_dim, s) = (4_usize, 2_usize, 32_usize, 16_usize, 13_usize);
    let model_d = hq * d;
    let layer = RefGqaLayer::random(&mut rng, hq, hk, d, rotary_dim);
    let x_clean = rng.normal(s * model_d, 0.3);

    let (mut kc0, mut vc0) = (Vec::new(), Vec::new());
    let y_clean = layer.forward_with_kv(&x_clean, s, 0, &mut kc0, &mut vc0);

    for pivot in [0_usize, 4, 9] {
        for poison_val in [1e6_f32, -1e6_f32, f32::NAN] {
            let mut x_poison = x_clean.clone();
            x_poison[(pivot + 1) * model_d..].fill(poison_val);
            let (mut kcp, mut vcp) = (Vec::new(), Vec::new());
            let y_poison = layer.forward_with_kv(&x_poison, s, 0, &mut kcp, &mut vcp);

            assert_bits_eq(
                &y_poison[..(pivot + 1) * model_d],
                &y_clean[..(pivot + 1) * model_d],
                &format!("GQA causal poison pivot={pivot} val={poison_val}"),
            );
        }
    }
}

#[test]
fn test_num_gqa_causal_attention_extreme_logits_and_zero_input_stability() {
    let mut rng = Rng::new(0xFA64_0021);
    let (hq, hk, d, s) = (4_usize, 2_usize, 32_usize, 5_usize);
    let model_d = hq * d;
    let layer = RefGqaLayer::random(&mut rng, hq, hk, d, 16);

    // Zero input produces exact zeros.
    let (mut kc, mut vc) = (Vec::new(), Vec::new());
    let y_zero = layer.forward_with_kv(&vec![0.0_f32; s * model_d], s, 0, &mut kc, &mut vc);
    assert!(y_zero.iter().all(|&v| v == 0.0));

    // Large positive & negative input scales stay finite.
    for scale in [100.0_f32, -50.0_f32] {
        let x = rng.normal(s * model_d, scale.abs());
        let x_signed: Vec<f32> = x.iter().map(|&v| v * scale.signum()).collect();
        let (mut kcs, mut vcs) = (Vec::new(), Vec::new());
        let y = layer.forward_with_kv(&x_signed, s, 0, &mut kcs, &mut vcs);
        assert!(y.iter().all(|v| v.is_finite()), "scale={scale} non-finite");
    }
}

#[test]
fn test_num_gdn_linear_attention_prefill_vs_1by1_decode_and_chunked_parity() {
    let mut rng = Rng::new(0xFA64_0022);
    let (hk, hv, d, model_d, s) = (2_usize, 4_usize, 16_usize, 64_usize, 13_usize);
    let layer = RefGdnLayer::random(&mut rng, hk, hv, d, model_d);
    let x = rng.normal(s * model_d, 0.35);

    let mut st_full = vec![0.0_f32; hv * d * d];
    let y_full = layer.forward_with_state(&x, s, model_d, &mut st_full);

    // 1-by-1 incremental decode
    let mut st_dec = vec![0.0_f32; hv * d * d];
    let mut y_dec = Vec::with_capacity(y_full.len());
    for t in 0..s {
        let xt = &x[t * model_d..(t + 1) * model_d];
        y_dec.extend(layer.forward_with_state(xt, 1, model_d, &mut st_dec));
    }
    assert!(max_abs_err(&y_full, &y_dec) < 1e-5);
    assert!(max_abs_err(&st_full, &st_dec) < 1e-5);

    // Prime chunked prefill [5, 3, 5]
    let mut st_chk = vec![0.0_f32; hv * d * d];
    let mut y_chk = Vec::with_capacity(y_full.len());
    let mut off = 0;
    for chunk in [5_usize, 3, 5] {
        y_chk.extend(layer.forward_with_state(
            &x[off * model_d..(off + chunk) * model_d],
            chunk,
            model_d,
            &mut st_chk,
        ));
        off += chunk;
    }
    assert!(max_abs_err(&y_full, &y_chk) < 1e-5);
    assert!(max_abs_err(&st_full, &st_chk) < 1e-5);
}

#[test]
fn test_num_gdn_causal_future_token_poison_bit_exact_invariance() {
    let mut rng = Rng::new(0xFA64_0023);
    let (hk, hv, d, model_d, s) = (2_usize, 4_usize, 16_usize, 64_usize, 11_usize);
    let layer = RefGdnLayer::random(&mut rng, hk, hv, d, model_d);
    let x_clean = rng.normal(s * model_d, 0.3);

    let mut st_clean = vec![0.0_f32; hv * d * d];
    let y_clean = layer.forward_with_state(&x_clean, s, model_d, &mut st_clean);

    for pivot in [0_usize, 3, 7] {
        for poison_val in [1e6_f32, -1e6_f32, f32::NAN] {
            let mut x_poison = x_clean.clone();
            x_poison[(pivot + 1) * model_d..].fill(poison_val);
            let mut st_p = vec![0.0_f32; hv * d * d];
            let y_poison = layer.forward_with_state(&x_poison, s, model_d, &mut st_p);
            assert_bits_eq(
                &y_poison[..(pivot + 1) * model_d],
                &y_clean[..(pivot + 1) * model_d],
                &format!("GDN causal poison pivot={pivot} val={poison_val}"),
            );
        }
    }
}

#[test]
fn test_num_gdn_algebraic_decay_and_delta_overwrite_invariants() {
    let mut rng = Rng::new(0xFA64_0024);
    let d = 16_usize;
    let init_state = rng.normal(d * d, 0.5);
    let k_raw = rng.normal(d, 0.5);
    let k_norm_sq: f32 = k_raw.iter().map(|&v| v * v).sum();
    let k_unit: Vec<f32> = k_raw.iter().map(|&v| v / k_norm_sq.sqrt()).collect();
    let v_target = rng.normal(d, 0.5);

    let step = |state: &mut [f32], k: &[f32], v: &[f32], g: f32, beta: f32| {
        for s_elem in state.iter_mut() {
            *s_elem *= g;
        }
        let pred = ops::matmul_nt(k, 1, d, state, d).expect("pred");
        for r in 0..d {
            let delta = beta * (v[r] - pred[r]);
            for c in 0..d {
                state[r * d + c] += delta * k[c];
            }
        }
    };

    // 1. `g=0, beta=0` wipes memory to exact 0.0.
    let mut st_wipe = init_state.clone();
    step(&mut st_wipe, &k_unit, &v_target, 0.0, 0.0);
    assert!(st_wipe.iter().all(|&v| v == 0.0));

    // 2. `g=1, beta=0` retains state bit-for-bit over 16 steps.
    let mut st_hold = init_state.clone();
    for _ in 0..16 {
        step(&mut st_hold, &k_unit, &v_target, 1.0, 0.0);
    }
    assert_bits_eq(&st_hold, &init_state, "GDN lossless hold");

    // 3. `g=1, beta=1` with unit-norm `k` overwrites associative retrieval `S_t @ k == v_target`!
    let mut st_write = init_state;
    step(&mut st_write, &k_unit, &v_target, 1.0, 1.0);
    let retrieved = ops::matmul_nt(&k_unit, 1, d, &st_write, d).expect("retrieve");
    assert!(
        max_abs_err(&retrieved, &v_target) < 1e-5,
        "GDN delta overwrite retrieval error too large"
    );
}

#[test]
fn test_num_moe_exact_topk_score_ties_deterministic_routing() {
    let mut rng = Rng::new(0xFA64_0025);
    let (d, inter, experts, top_k) = (64_usize, 64_usize, 16_usize, 4_usize);
    let x = rng.normal(d, 0.3);
    // All 16 experts have identical router row -> exact 16-way tie on every token!
    let row0 = rng.normal(d, 0.2);
    let mut router_w = Vec::with_capacity(experts * d);
    for _ in 0..experts {
        router_w.extend_from_slice(&row0);
    }
    let logits = ops::matmul_nt(&x, 1, d, &router_w, experts).expect("logits");
    let chosen = ops::top_k(&logits, top_k).expect("topk");
    assert_eq!(chosen, vec![0, 1, 2, 3]);
    let wts = ops::softmax(&chosen.iter().map(|&e| logits[e]).collect::<Vec<_>>());
    assert!(wts.iter().all(|&w| (w - 0.25).abs() < 1e-6));

    // Mid-table 4-way tie among experts {5, 8, 11, 14} with higher score than others.
    let mut mid_logits = vec![-1.0_f32; experts];
    for idx in [5_usize, 8, 11, 14] {
        mid_logits[idx] = 2.5;
    }
    assert_eq!(ops::top_k(&mid_logits, 2).expect("mid tie"), vec![5, 8]);
    assert_eq!(
        ops::top_k(&mid_logits, 4).expect("mid tie 4"),
        vec![5, 8, 11, 14]
    );
    let _ = inter;
}

#[test]
fn test_num_moe_degenerate_k1_and_k_all_and_zero_router_logits() {
    let mut rng = Rng::new(0xFA64_0026);
    let (d, inter, experts) = (64_usize, 64_usize, 8_usize);
    let x = rng.normal(d, 0.3);
    let w_gate = AffineQuant::random(&mut rng, experts * inter, d, 4, 64, 0.15).expect("g");
    let w_up = AffineQuant::random(&mut rng, experts * inter, d, 4, 64, 0.15).expect("u");
    let w_down = AffineQuant::random(&mut rng, experts * d, inter, 4, 64, 0.15).expect("d");

    let run = |logits: &[f32], k: usize| -> (Vec<usize>, Vec<f32>, Vec<f32>) {
        let top = ops::top_k(logits, k).expect("topk");
        let wts = ops::softmax(&top.iter().map(|&e| logits[e]).collect::<Vec<_>>());
        let mut acc = vec![0.0_f32; d];
        for (&e, &w) in top.iter().zip(&wts) {
            let g = ops::matmul_nt(
                &x,
                1,
                d,
                &w_gate.dequantize_rows(e * inter, inter).unwrap(),
                inter,
            )
            .unwrap();
            let u = ops::matmul_nt(
                &x,
                1,
                d,
                &w_up.dequantize_rows(e * inter, inter).unwrap(),
                inter,
            )
            .unwrap();
            let act: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| ops::silu(a) * b).collect();
            let dn = ops::matmul_nt(
                &act,
                1,
                inter,
                &w_down.dequantize_rows(e * d, d).unwrap(),
                d,
            )
            .unwrap();
            for (dst, &src) in acc.iter_mut().zip(&dn) {
                *dst += w * src;
            }
        }
        (top, wts, acc)
    };

    // Single-expert k=1 -> weight == 1.0
    let logits = [0.1_f32, -0.5, 3.2, 1.0, 0.0, -2.0, 2.9, 0.4];
    let (top1, w1, out1) = run(&logits, 1);
    assert_eq!(top1, vec![2]);
    assert!((w1[0] - 1.0).abs() < 1e-6);
    assert!(out1.iter().all(|v| v.is_finite()));

    // All-experts k=E -> sum of weights == 1.0
    let (top_all, w_all, out_all) = run(&logits, experts);
    assert_eq!(top_all.len(), experts);
    assert!((w_all.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(out_all.iter().all(|v| v.is_finite()));

    // All-zero router logits -> uniform 1/k on [0, 1, 2, 3]
    let (top_z, w_z, _) = run(&vec![0.0_f32; experts], 4);
    assert_eq!(top_z, vec![0, 1, 2, 3]);
    assert!(w_z.iter().all(|&w| (w - 0.25).abs() < 1e-6));
}

#[test]
fn test_num_moe_router_shift_invariance_and_batch_poison_isolation() {
    let mut rng = Rng::new(0xFA64_0027);
    let (d, experts, top_k) = (64_usize, 16_usize, 4_usize);
    let router_w = rng.normal(experts * d, 0.2);
    let x_clean = rng.normal(3 * d, 0.3);

    let logits_clean = ops::matmul_nt(&x_clean, 3, d, &router_w, experts).expect("clean");
    // Constant shift on row 0 logits preserves top-k and softmax weights within f32 shift ULP!
    for (shift, tol) in [
        (16.0_f32, 1e-6_f32),
        (-16.0_f32, 1e-6_f32),
        (1000.0_f32, 5e-4_f32),
        (-1000.0_f32, 5e-4_f32),
    ] {
        let row0 = &logits_clean[..experts];
        let shifted: Vec<f32> = row0.iter().map(|&v| v + shift).collect();
        let top_a = ops::top_k(row0, top_k).expect("ta");
        let top_b = ops::top_k(&shifted, top_k).expect("tb");
        assert_eq!(top_a, top_b);
        let wa = ops::softmax(&top_a.iter().map(|&i| row0[i]).collect::<Vec<_>>());
        let wb = ops::softmax(&top_b.iter().map(|&i| shifted[i]).collect::<Vec<_>>());
        assert!(
            max_abs_err(&wa, &wb) < tol,
            "shift={shift}: max_abs_err={} >= tol={tol}",
            max_abs_err(&wa, &wb)
        );
    }

    // Batch poison row 1 with NaN leaves rows 0 and 2 bit-for-bit identical.
    let mut x_poison = x_clean;
    x_poison[d..2 * d].fill(f32::NAN);
    let logits_poison = ops::matmul_nt(&x_poison, 3, d, &router_w, experts).expect("poison");
    assert_bits_eq(
        &logits_poison[..experts],
        &logits_clean[..experts],
        "moe row 0",
    );
    assert_bits_eq(
        &logits_poison[2 * experts..3 * experts],
        &logits_clean[2 * experts..3 * experts],
        "moe row 2",
    );
}

#[test]
fn test_num_hybrid_gdn_qsa_moe_stack_prefill_vs_decode_parity() {
    let mut rng = Rng::new(0xFA64_0028);
    let (model_d, s, vocab) = (64_usize, 7_usize, 128_usize);
    let gdn = RefGdnLayer::random(&mut rng, 2, 4, 16, model_d);
    let qsa = RefGqaLayer::random(&mut rng, 4, 2, 16, 8);
    let w_gate = AffineQuant::random(&mut rng, 128, model_d, 4, 64, 0.12).expect("gate");
    let w_up = AffineQuant::random(&mut rng, 128, model_d, 4, 64, 0.12).expect("up");
    let w_down = AffineQuant::random(&mut rng, model_d, 128, 4, 64, 0.12).expect("down");
    let lm_head = AffineQuant::random(&mut rng, vocab, model_d, 6, 64, 0.12).expect("lm");
    let norm_w = vec![1.0_f32; model_d];
    let x_in = rng.normal(s * model_d, 0.3);

    let run_block = |x: &[f32],
                     seq: usize,
                     offset: usize,
                     gdn_st: &mut [f32],
                     kc: &mut Vec<Vec<f32>>,
                     vc: &mut Vec<Vec<f32>>|
     -> Vec<f32> {
        // Layer 0: RMSNorm -> GDN -> Residual
        let n0 = ops::rms_norm(x, seq, model_d, &norm_w, 1e-6).expect("n0");
        let h0_gdn = gdn.forward_with_state(&n0, seq, model_d, gdn_st);
        let h1: Vec<f32> = x.iter().zip(&h0_gdn).map(|(&a, &b)| a + b).collect();

        // Layer 1: RMSNorm -> GQA-QSA -> Residual -> SwiGLU -> Residual -> LM Head
        let n1 = ops::rms_norm(&h1, seq, model_d, &norm_w, 1e-6).expect("n1");
        let h1_qsa = qsa.forward_with_kv(&n1, seq, offset, kc, vc);
        let h2: Vec<f32> = h1.iter().zip(&h1_qsa).map(|(&a, &b)| a + b).collect();

        let n2 = ops::rms_norm(&h2, seq, model_d, &norm_w, 1e-6).expect("n2");
        let g = ops::quantized_matmul_nt(&n2, seq, &w_gate).expect("g");
        let u = ops::quantized_matmul_nt(&n2, seq, &w_up).expect("u");
        let act: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| ops::silu(a) * b).collect();
        let mlp = ops::quantized_matmul_nt(&act, seq, &w_down).expect("d");
        let h3: Vec<f32> = h2.iter().zip(&mlp).map(|(&a, &b)| a + b).collect();

        let nf = ops::rms_norm(&h3, seq, model_d, &norm_w, 1e-6).expect("nf");
        ops::quantized_matmul_nt(&nf, seq, &lm_head).expect("logits")
    };

    let mut st_pre = vec![0.0_f32; 4 * 16 * 16];
    let (mut kc_pre, mut vc_pre) = (Vec::new(), Vec::new());
    let logits_pre = run_block(&x_in, s, 0, &mut st_pre, &mut kc_pre, &mut vc_pre);

    let mut st_dec = vec![0.0_f32; 4 * 16 * 16];
    let (mut kc_dec, mut vc_dec) = (Vec::new(), Vec::new());
    let mut logits_dec = Vec::with_capacity(logits_pre.len());
    for t in 0..s {
        logits_dec.extend(run_block(
            &x_in[t * model_d..(t + 1) * model_d],
            1,
            t,
            &mut st_dec,
            &mut kc_dec,
            &mut vc_dec,
        ));
    }

    let err = max_abs_err(&logits_pre, &logits_dec);
    assert!(err < 1e-5, "hybrid stack prefill vs decode err={err}");
    for t in 0..s {
        let a_pre = ops::argmax(&logits_pre[t * vocab..(t + 1) * vocab]).expect("a_pre");
        let a_dec = ops::argmax(&logits_dec[t * vocab..(t + 1) * vocab]).expect("a_dec");
        assert_eq!(a_pre, a_dec, "argmax diverged at position {t}");
    }
}

#[test]
fn test_num_hybrid_stack_causal_future_poison_bit_exact_logits() {
    let mut rng = Rng::new(0xFA64_0029);
    let (model_d, s, vocab) = (64_usize, 9_usize, 64_usize);
    let gdn = RefGdnLayer::random(&mut rng, 2, 4, 16, model_d);
    let qsa = RefGqaLayer::random(&mut rng, 4, 2, 16, 8);
    let lm_head = AffineQuant::random(&mut rng, vocab, model_d, 6, 64, 0.12).expect("lm");
    let norm_w = vec![1.0_f32; model_d];
    let x_clean = rng.normal(s * model_d, 0.3);

    let eval = |x: &[f32]| -> Vec<f32> {
        let mut st = vec![0.0_f32; 4 * 16 * 16];
        let (mut kc, mut vc) = (Vec::new(), Vec::new());
        let h0 = gdn.forward_with_state(x, s, model_d, &mut st);
        let h1: Vec<f32> = x.iter().zip(&h0).map(|(&a, &b)| a + b).collect();
        let h2 = qsa.forward_with_kv(&h1, s, 0, &mut kc, &mut vc);
        let h3: Vec<f32> = h1.iter().zip(&h2).map(|(&a, &b)| a + b).collect();
        let nf = ops::rms_norm(&h3, s, model_d, &norm_w, 1e-6).expect("nf");
        ops::quantized_matmul_nt(&nf, s, &lm_head).expect("lm")
    };

    let clean_logits = eval(&x_clean);
    let pivot = 4_usize;
    for poison in [1e5_f32, -1e5_f32, f32::NAN] {
        let mut x_p = x_clean.clone();
        x_p[(pivot + 1) * model_d..].fill(poison);
        let poison_logits = eval(&x_p);
        assert_bits_eq(
            &poison_logits[..(pivot + 1) * vocab],
            &clean_logits[..(pivot + 1) * vocab],
            &format!("hybrid stack poison={poison}"),
        );
    }
}

#[test]
fn test_num_rng_splitmix_avalanche_and_extreme_std_bf16_invariants() {
    let base_seed = 0x1234_5678_9ABC_DEF0_u64;
    let base_vec = Rng::new(base_seed).normal(2048, 1.0);
    for bit in [0_u32, 1, 31, 63] {
        let flipped = Rng::new(base_seed ^ (1_u64 << bit)).normal(2048, 1.0);
        let cos = cosine_sim(&base_vec, &flipped).abs();
        assert!(cos < 0.15, "poor avalanche at seed bit {bit}: |cos|={cos}");
    }

    for std in [1e-10_f32, 1e10_f32] {
        let samples = Rng::new(77).normal(4096, std);
        for &v in &samples {
            assert!(v.is_finite(), "std={std} produced non-finite {v}");
            assert_eq!(bf16::round(v).to_bits(), v.to_bits());
        }
    }
}
