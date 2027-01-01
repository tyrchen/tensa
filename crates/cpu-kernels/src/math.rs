//! Compact zero-`libm` `f32` / `f64` transcendental math, scalar activations, and IEEE-754
//! `f16` / `bf16` bit-level codecs (`clade:DES-605`).

use core::f32::consts::{FRAC_1_SQRT_2, FRAC_2_PI, LN_2, LOG2_E, LOG10_E, SQRT_2};

/// Compact `exp(x)` accurate to `< 5e-7` without linking `libm::expf`.
#[inline]
#[must_use]
pub fn exp_fast(x: f32) -> f32 {
    let xc = x.clamp(-88.0, 88.0);
    let kf = (xc * LOG2_E).round_ties_even();
    let k = kf as i32;
    let r = (xc - kf * 0.693_115_23) - kf * 3.194_618_3e-5;
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    let pow2 = f32::from_bits(((k + 127) as u32) << 23);
    poly * pow2
}

/// Compact `ln(x)` for `x > 0` accurate to `< 2e-7` without linking `libm::logf`.
#[inline]
#[must_use]
pub fn ln_fast(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 127;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if m > SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 2.0
        * t
        * (1.0 + t2 * (0.333_333_34 + t2 * (0.2 + t2 * (0.142_857_15 + t2 * 0.111_111_11))));
    (e as f32) * LN_2 + poly
}

/// Compact `log10(x)` for `x > 0` without linking `libm::log10`.
#[inline]
#[must_use]
pub fn log10_fast(x: f32) -> f32 {
    ln_fast(x) * LOG10_E
}

/// Compact `tanh(x)` accurate to `< 5e-7` without linking `libm::tanhf`.
#[inline]
#[must_use]
pub fn tanh_fast(x: f32) -> f32 {
    let xc = x.clamp(-9.0, 9.0);
    let e2 = exp_fast(2.0 * xc);
    (e2 - 1.0) / (e2 + 1.0)
}

/// Fast positive integer power `base^exp` via binary exponentiation (zero `libm`).
#[inline]
#[must_use]
pub fn powi_fast(mut base: f32, mut exp: u32) -> f32 {
    let mut acc = 1.0f32;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc *= base;
        }
        base *= base;
        exp >>= 1;
    }
    acc
}

/// Compact `powf(base, exp)` for `base >= 0` without linking `libm::powf`.
#[inline]
#[must_use]
pub fn powf_fast(base: f32, exp: f32) -> f32 {
    if base <= 0.0 {
        if exp == 0.0 { 1.0 } else { 0.0 }
    } else {
        exp_fast(exp * ln_fast(base))
    }
}

/// Compact `(sin(x), cos(x))` accurate to `< 2e-7` via `pi/2` quadrant reduction without `libm`.
#[inline]
#[must_use]
pub fn sin_cos_fast(x: f32) -> (f32, f32) {
    let qf = (x * FRAC_2_PI).round_ties_even();
    let q = qf as i32;
    let r = (x - qf * 1.570_796_4) + qf * 4.371_139e-8;
    let r2 = r * r;
    let s = r * (1.0 + r2 * (-0.166_666_67 + r2 * (0.008_333_334 - r2 * 0.000_198_412_7)));
    let c =
        1.0 + r2 * (-0.5 + r2 * (0.041_666_668 + r2 * (-0.001_388_888_9 + r2 * 2.480_158_7e-5)));
    match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Logistic sigmoid `1 / (1 + exp(-x))` (zero `libm`).
#[inline]
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp_fast(-x))
}

/// SiLU / Swish activation `x * sigmoid(x)`.
#[inline]
#[must_use]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))`.
#[inline]
#[must_use]
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + ln_fast(1.0 + exp_fast(-x.abs()))
}

/// Exact erf-based GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`) accurate to `< 5e-7`.
#[inline]
#[must_use]
pub fn gelu_exact(x: f32) -> f32 {
    let z = x * FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_f32(z))
}

/// Tanh-approximated GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
#[inline]
#[must_use]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + tanh_fast(inner))
}

#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_7) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t
            * exp_fast(-ax * ax);
    sign * y
}

/// Zapformer `Swash(x) = 0.25 * softplus(4*x - 1.0) - 0.08 * x - 0.07831542175`.
#[inline]
#[must_use]
pub fn swash(x: f32) -> f32 {
    0.25 * softplus(4.0 * x - 1.0) - 0.08 * x - 0.078_315_42
}

/// Zipformer `SwooshR(x) = softplus(x - 1.0) - 0.08 * x - 0.313261687`.
#[inline]
#[must_use]
pub fn swoosh_r(x: f32) -> f32 {
    softplus(x - 1.0) - 0.08 * x - 0.313_261_7
}

/// Zipformer `SwooshL(x) = softplus(x - 4.0) - 0.08 * x - 0.035`.
#[inline]
#[must_use]
pub fn swoosh_l(x: f32) -> f32 {
    softplus(x - 4.0) - 0.08 * x - 0.035
}

/// IEEE 754 binary16 (`u16`) to `f32` decoder without external dependencies.
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

/// IEEE 754 `f32` to binary16 (`u16`) encoder (round-to-nearest-even).
#[inline]
#[must_use]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((mant >> 13) as u16)
        };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e);
        let round = (m >> 12) & 1;
        return sign | ((m >> 13) as u16).saturating_add(round as u16);
    }
    let rounded = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

/// Converts raw `bf16` bit pattern (`u16`) to `f32` (exact `u16 << 16`).
#[inline(always)]
#[must_use]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts `f32` to raw `bf16` bit pattern (`u16`) using round-to-nearest-even.
#[inline(always)]
#[must_use]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // Quiet NaN
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Compact `f64` `exp(x)` without linking `libm::exp`.
#[inline]
#[must_use]
pub fn exp_f64(x: f64) -> f64 {
    let xc = x.clamp(-700.0, 700.0);
    let kf = (xc * core::f64::consts::LOG2_E).round_ties_even();
    let k = kf as i64;
    let r = (xc - kf * core::f64::consts::LN_2) - kf * 2.319_046_813_846_299_6e-17_f64;
    let mut poly = 1.0_f64;
    let mut term = 1.0_f64;
    for i in 1..=12 {
        term *= r / (i as f64);
        poly += term;
    }
    let pow2 = f64::from_bits(((k + 1023) as u64) << 52);
    poly * pow2
}

/// Compact `f64` `ln(x)` for `x > 0` without linking `libm::log`.
#[inline]
#[must_use]
pub fn ln_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut poly = 0.0_f64;
    let mut p = t;
    for k in 0..9 {
        poly += p / ((2 * k + 1) as f64);
        p *= t2;
    }
    (e as f64) * core::f64::consts::LN_2 + 2.0 * poly
}

/// Compact `f64` `(sin(x), cos(x))` without linking `libm`.
#[inline]
#[must_use]
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    let qf = (x * core::f64::consts::FRAC_2_PI).round_ties_even();
    let q = qf as i64;
    const PIO2_HI: f64 = core::f64::consts::FRAC_PI_2;
    const PIO2_LO: f64 = 6.123_233_995_736_766e-17;
    let r = (x - qf * PIO2_HI) - qf * PIO2_LO;
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0 + r2 * (1.0 / 6_227_020_800.0)))))));
    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0
                            + r2 * (1.0 / 479_001_600.0 - r2 / 87_178_291_200.0))))));
    match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Compact `f64` `powf(base, exp)` for `base >= 0` without linking `libm::pow`.
#[inline]
#[must_use]
pub fn powf_f64(base: f64, exp: f64) -> f64 {
    if base <= 0.0 {
        if exp == 0.0 { 1.0 } else { 0.0 }
    } else {
        exp_f64(exp * ln_f64(base))
    }
}

/// Compact `f64` `atan(x)` without linking `libm::atan` (accurate to `< 1e-12`).
#[inline]
#[must_use]
pub fn atan_f64(x: f64) -> f64 {
    let neg = x < 0.0;
    let ax = if neg { -x } else { x };
    let (z, offset, sign_z) = if ax > 2.414_213_562_373_095 {
        (1.0 / ax, core::f64::consts::FRAC_PI_2, -1.0)
    } else if ax > 0.414_213_562_373_095_03 {
        ((ax - 1.0) / (ax + 1.0), core::f64::consts::FRAC_PI_4, 1.0)
    } else {
        (ax, 0.0, 1.0)
    };
    let z2 = z * z;
    let mut poly = 0.0_f64;
    let mut p = z;
    for k in 0..15 {
        let term = p / ((2 * k + 1) as f64);
        if (k & 1) == 0 {
            poly += term;
        } else {
            poly -= term;
        }
        p *= z2;
    }
    let res = offset + sign_z * poly;
    if neg { -res } else { res }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_math_matches_std_within_tolerance() {
        for i in -400..=400 {
            let x = (i as f32) * 0.037;
            let (s, c) = sin_cos_fast(x);
            assert!((s - x.sin()).abs() < 2e-6, "sin({x})");
            assert!((c - x.cos()).abs() < 2e-6, "cos({x})");
        }
        for i in -120..=120 {
            let x = (i as f32) * 0.1;
            let e = exp_fast(x);
            let rel = (e - x.exp()).abs() / x.exp().max(1e-6);
            assert!(rel < 2e-6, "exp({x}) rel={rel}");
        }
        for i in 1..=200 {
            let x = (i as f32) * 0.13;
            assert!((ln_fast(x) - x.ln()).abs() < 2e-6, "ln({x})");
        }
        for i in -50..=50 {
            let x = (i as f32) * 0.15;
            assert!((tanh_fast(x) - x.tanh()).abs() < 2e-6, "tanh({x})");
            assert!((gelu_exact(x) - gelu_tanh(x)).abs() < 5e-4, "gelu({x})");
        }
    }

    #[test]
    fn f16_and_bf16_roundtrip() {
        for &v in &[0.0f32, -0.0, 1.0, -2.5, 0.0625, 65504.0, 1e-4] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-5, "f16({v})={back}");
        }
        for &v in &[0.0f32, -1.0, 1.5, 3.140_625, -42.5, 1e-10] {
            let b = f32_to_bf16_bits(v);
            let back = bf16_bits_to_f32(b);
            assert!(
                (back - v).abs() <= v.abs() * 1e-2 + 1e-10,
                "bf16({v})={back}"
            );
        }
        assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn f64_math_matches_std() {
        for i in -300..=300 {
            let x = (i as f64) * 0.05;
            let (s, c) = sin_cos_f64(x);
            assert!((s - x.sin()).abs() < 1e-12, "sin64({x})");
            assert!((c - x.cos()).abs() < 1e-12, "cos64({x})");
        }
        for i in 1..=100 {
            let x = (i as f64) * 0.17;
            assert!((ln_f64(x) - x.ln()).abs() < 1e-12, "ln64({x})");
            assert!(
                (powf_f64(x, 0.85) - x.powf(0.85)).abs() < 1e-11,
                "pow64({x})"
            );
            assert!((atan_f64(x) - x.atan()).abs() < 1e-11, "atan64({x})");
        }
    }
}
