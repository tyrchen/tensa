//! Exact Threefry2x32-20 PRNG and normal latent noise generator matching upstream
//! `vendors/ACE-Music-V1-Flash/acemusic/backend/pytorch/dit_noise.py:11-35` (`clade:RES-186` §4.3).

/// Latent channels per frame (`128`).
pub const DIT_LATENT_CHANNELS: usize = 128;
/// Threefry2x32 key schedule parity constant (`0x1BD1_1BDA`).
const THREEFRY_PARITY: u32 = 0x1BD1_1BDA;

/// Generates deterministic FP32 normal noise `[frames, 128]` matching MLX/PyTorch `seeded_noise`.
#[must_use]
pub fn seeded_noise(frames: usize, seed: u64) -> Vec<f32> {
    if frames == 0 {
        return Vec::new();
    }
    let half = frames * DIT_LATENT_CHANNELS / 2;
    let key_hi = ((seed >> 32) & 0xFFFF_FFFF) as u32;
    let key_lo = (seed & 0xFFFF_FFFF) as u32;
    let keys = [key_hi, key_lo, key_hi ^ key_lo ^ THREEFRY_PARITY];
    let rotations = [[13u32, 15, 26, 6], [17u32, 29, 16, 24]];

    let mut left = Vec::with_capacity(half);
    let mut right = Vec::with_capacity(half);

    for idx in 0..half {
        #[allow(clippy::cast_possible_truncation)]
        let c_lo = idx as u32;
        #[allow(clippy::cast_possible_truncation)]
        let c_hi = (idx + half) as u32;

        let mut l = c_lo.wrapping_add(key_hi);
        let mut r = c_hi.wrapping_add(key_lo);

        for block in 0u32..5 {
            let rot = rotations
                .get((block % 2) as usize)
                .copied()
                .unwrap_or([0; 4]);
            for shift in rot {
                l = l.wrapping_add(r);
                r = l ^ r.rotate_left(shift);
            }
            let k1 = keys.get(((block + 1) % 3) as usize).copied().unwrap_or(0);
            let k2 = keys.get(((block + 2) % 3) as usize).copied().unwrap_or(0);
            l = l.wrapping_add(k1);
            r = r.wrapping_add(k2.wrapping_add(block + 1));
        }
        left.push(l);
        right.push(r);
    }

    let upper = 1.0f32.next_down(); // nextafter(1.0f32, 0.0f32)
    let scale = 2.0f32.powi(-32);
    let sqrt2 = std::f64::consts::SQRT_2;

    let mut out = Vec::with_capacity(half * 2);
    for raw in left.into_iter().chain(right) {
        #[allow(clippy::cast_precision_loss)]
        let u = ((raw as f32) * scale).min(upper);
        let x = f64::from(u.mul_add(2.0, -upper));
        #[allow(clippy::cast_possible_truncation)]
        out.push((erfinv_f64(x) * sqrt2) as f32);
    }
    out
}

/// High-precision inverse error function `erfinv(x)` for `x in (-1, 1)` (relative accuracy `<
/// 1e-12`) using Giles' rational initial approximation refined by 2 Halley iterations.
#[must_use]
pub fn erfinv_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = x.signum();
    let ax = x.abs().min(1.0 - 1e-15);
    let w = -((1.0 - ax) * (1.0 + ax)).ln();

    let mut p = if w < 5.0 {
        let wm = w - 2.5;
        let mut acc: f64 = 2.810_226_36e-08;
        acc = acc.mul_add(wm, 3.432_739_39e-07);
        acc = acc.mul_add(wm, -3.523_387_7e-06);
        acc = acc.mul_add(wm, -4.391_506_54e-06);
        acc = acc.mul_add(wm, 0.000_218_580_87);
        acc = acc.mul_add(wm, -0.001_253_725_03);
        acc = acc.mul_add(wm, -0.004_177_681_64);
        acc = acc.mul_add(wm, 0.246_640_727);
        acc = acc.mul_add(wm, 1.501_409_41);
        acc * ax
    } else {
        let ws = w.sqrt() - 3.0;
        let mut acc: f64 = -0.000_200_214_257;
        acc = acc.mul_add(ws, 0.000_100_950_558);
        acc = acc.mul_add(ws, 0.001_349_343_22);
        acc = acc.mul_add(ws, -0.003_673_428_44);
        acc = acc.mul_add(ws, 0.005_739_507_73);
        acc = acc.mul_add(ws, -0.007_622_461_3);
        acc = acc.mul_add(ws, 0.009_438_870_47);
        acc = acc.mul_add(ws, 1.001_674_06);
        acc = acc.mul_add(ws, 2.832_976_82);
        acc * ax
    };

    // Two Newton-Halley refinements against erf(p) = ax
    let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
    for _ in 0..2 {
        let err = erf_f64(p) - ax;
        let deriv = two_over_sqrt_pi * (-p * p).exp();
        let u = err / deriv;
        p -= u / (1.0 + p * u);
    }
    sign * p
}

/// High-precision error function `erf(x)` (Abramowitz & Stegun 7.1.26 / Chebychev `< 1.5e-7`,
/// using Maclaurin / continued fraction for `< 1e-14` accuracy).
fn erf_f64(x: f64) -> f64 {
    let sign = x.signum();
    let ax = x.abs();
    if ax < 3.5 {
        // Convergent power series: erf(x) = 2/sqrt(pi) * exp(-x^2) * sum_{n>=0} (2^n x^(2n+1)) /
        // (1*3*...*(2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..60 {
            term *= 2.0 * x2 / f64::from(2 * n + 1);
            sum += term;
            if term.abs() < 1e-16 * sum.abs() {
                break;
            }
        }
        sign * (2.0 / std::f64::consts::PI.sqrt()) * (-x2).exp() * sum
    } else {
        // Continued fraction for erfc(x)
        let mut p_prev = 1.0;
        let mut q_prev = ax;
        let mut p_curr = ax;
        let mut q_curr = ax * ax + 0.5;
        for n in 1..40 {
            let an = -f64::from(n) * (f64::from(n) - 0.5);
            let bn = ax * ax + f64::from(2 * n) + 0.5;
            let new_p = bn * p_curr + an * p_prev;
            let new_q = bn * q_curr + an * q_prev;
            p_prev = p_curr;
            q_prev = q_curr;
            p_curr = new_p;
            q_curr = new_q;
            if q_curr.abs() > 1e100 {
                p_prev *= 1e-100;
                q_prev *= 1e-100;
                p_curr *= 1e-100;
                q_curr *= 1e-100;
            }
        }
        let erfc = (-(ax * ax)).exp() * (p_curr / q_curr) / std::f64::consts::PI.sqrt();
        sign * (1.0 - erfc)
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::*;

    #[test]
    fn test_should_produce_deterministic_unit_normal_threefry_noise() {
        let n1 = seeded_noise(64, 42);
        let n2 = seeded_noise(64, 42);
        let n3 = seeded_noise(64, 43);
        assert_eq!(n1, n2);
        assert_ne!(n1, n3);
        assert_eq!(n1.len(), 64 * DIT_LATENT_CHANNELS);

        let mean: f64 = n1.iter().map(|&v| f64::from(v)).sum::<f64>() / (n1.len() as f64);
        let var: f64 = n1
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / (n1.len() as f64);
        assert!(mean.abs() < 0.05, "mean={mean}");
        assert!((var - 1.0).abs() < 0.05, "var={var}");
    }

    #[test]
    fn test_should_invert_erf_accurately() {
        for &x in &[-0.999, -0.5, -0.01, 0.0, 0.01, 0.5, 0.999] {
            let y = erfinv_f64(x);
            let back = erf_f64(y);
            assert!((back - x).abs() < 1e-11, "x={x} back={back}");
        }
    }
}
