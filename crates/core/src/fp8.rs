//! IEEE / OCP FP8 E4M3FN (`torch.float8_e4m3fn`) dtype, bit-exact conversion utilities, and
//! per-tensor / per-channel scaled FP8 weight metadata (`clade:DES-460`, §2.1).
//!
//! Layout of `F8E4M3` (`float8_e4m3fn`):
//! - 1 sign bit (`bit 7`)
//! - 4 exponent bits (`bits 6..3`, bias = `7`)
//! - 3 mantissa bits (`bits 2..0`)
//! - No infinities: `0x7F` (`+NaN`) and `0xFF` (`-NaN`) are the only NaN encodings; maximum finite
//!   magnitude is `0x7E` = `1.75 * 2^8 = 448.0`; smallest positive subnormal is `0x01` = `2^-9`.

use half::bf16;
use safetensors::Dtype as StDtype;

use crate::{
    device::{Backend, DeviceBuffer},
    error::{BackendError, Result},
};

/// Maximum finite representable magnitude of `float8_e4m3fn` (`(1 + 6/8) * 2^(15 - 7) = 448.0`).
pub const F8E4M3_MAX: f32 = 448.0;

/// Smallest positive subnormal representable by `float8_e4m3fn` (`2^-9`).
pub const F8E4M3_MIN_SUBNORMAL: f32 = 1.0 / 512.0;

/// Maximum finite representable magnitude of `float8_e5m2` (`(1 + 3/4) * 2^(30 - 15) = 57344.0`).
pub const F8E5M2_MAX: f32 = 57_344.0;

/// Smallest positive subnormal representable by `float8_e5m2` (`2^-16`).
pub const F8E5M2_MIN_SUBNORMAL: f32 = 1.0 / 65_536.0;

/// Tensor element data type supported across `tensa-core` backends and model crates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE floating point (`4` bytes).
    F32,
    /// 64-bit IEEE floating point (`8` bytes).
    F64,
    /// 16-bit Brain Float (`2` bytes).
    BF16,
    /// 16-bit IEEE half float (`2` bytes).
    F16,
    /// 8-bit OCP FP8 E4M3FN (`1` byte, matches `torch.float8_e4m3fn` & safetensors `F8_E4M3`).
    F8E4M3,
    /// 8-bit OCP FP8 E5M2 (`1` byte, matches `torch.float8_e5m2` & safetensors `F8_E5M2`).
    F8E5M2,
    /// 8-bit signed integer (`1` byte).
    I8,
    /// 8-bit unsigned integer (`1` byte).
    U8,
    /// 32-bit signed integer (`4` bytes).
    I32,
    /// 32-bit unsigned integer (`4` bytes).
    U32,
    /// 64-bit signed integer (`8` bytes).
    I64,
    /// Boolean mask stored as `u8` (`0` = false, `1` = true).
    Bool,
    /// 64-bit interleaved complex (`[re: f32, im: f32]`, `8` bytes).
    Complex64,
}

impl DType {
    /// Byte size per scalar element.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::Complex64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::BF16 | Self::F16 => 2,
            Self::F8E4M3 | Self::F8E5M2 | Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    /// Returns `true` if this is a floating-point data type.
    #[must_use]
    pub const fn is_floating(self) -> bool {
        matches!(
            self,
            Self::F32 | Self::F64 | Self::BF16 | Self::F16 | Self::F8E4M3 | Self::F8E5M2
        )
    }

    /// Maps a `safetensors::Dtype` tag into [`DType`], returning `None` for unsupported tags.
    #[must_use]
    pub const fn from_safetensors(dt: StDtype) -> Option<Self> {
        match dt {
            StDtype::F32 => Some(Self::F32),
            StDtype::F64 => Some(Self::F64),
            StDtype::BF16 => Some(Self::BF16),
            StDtype::F16 => Some(Self::F16),
            StDtype::F8_E4M3 => Some(Self::F8E4M3),
            StDtype::F8_E5M2 => Some(Self::F8E5M2),
            StDtype::I8 => Some(Self::I8),
            StDtype::U8 => Some(Self::U8),
            StDtype::I32 => Some(Self::I32),
            StDtype::U32 => Some(Self::U32),
            StDtype::I64 => Some(Self::I64),
            StDtype::BOOL => Some(Self::Bool),
            _ => None,
        }
    }

    /// Converts this [`DType`] into its matching `safetensors::Dtype`, if representable.
    #[must_use]
    pub const fn to_safetensors(self) -> Option<StDtype> {
        match self {
            Self::F32 => Some(StDtype::F32),
            Self::F64 => Some(StDtype::F64),
            Self::BF16 => Some(StDtype::BF16),
            Self::F16 => Some(StDtype::F16),
            Self::F8E4M3 => Some(StDtype::F8_E4M3),
            Self::F8E5M2 => Some(StDtype::F8_E5M2),
            Self::I8 => Some(StDtype::I8),
            Self::U8 => Some(StDtype::U8),
            Self::I32 => Some(StDtype::I32),
            Self::U32 => Some(StDtype::U32),
            Self::I64 => Some(StDtype::I64),
            Self::Bool => Some(StDtype::BOOL),
            Self::Complex64 => None,
        }
    }
}

/// Decodes a single `float8_e4m3fn` byte into `f32` at compile time.
const fn decode_f8e4m3_const(bits: u8) -> f32 {
    let sign = ((bits >> 7) as u32) << 31;
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;

    if exp == 0x0F && mant == 0x07 {
        // Canonical quiet NaN preserving sign bit (`0x7F` -> +NaN, `0xFF` -> -NaN).
        return f32::from_bits(sign | 0x7FC0_0000);
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: mant * 2^(-9). Normalize mantissa into IEEE f32.
        let mut m = mant as u32;
        let mut e: i32 = -9;
        while (m & 0x08) == 0 {
            m <<= 1;
            e -= 1;
        }
        // Hidden 1-bit is now at bit 3; shift fractional 3 bits into f32 mantissa bits 22..20.
        let f32_exp = ((e + 3 + 127) as u32) << 23;
        let f32_mant = (m & 0x07) << 20;
        return f32::from_bits(sign | f32_exp | f32_mant);
    }

    // Normal: (1 + mant / 8) * 2^(exp - 7).
    let f32_exp = ((exp as u32) + 120) << 23; // (exp - 7) + 127 = exp + 120
    let f32_mant = (mant as u32) << 20;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Compile-time 256-entry lookup table mapping every `float8_e4m3fn` byte to its exact `f32`.
const F8E4M3_TO_F32_LUT: [f32; 256] = {
    let mut lut = [0.0_f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = decode_f8e4m3_const(i as u8);
        i += 1;
    }
    lut
};

/// Converts an OCP `float8_e4m3fn` byte to its exact `f32` value (bit-exact with PyTorch
/// `torch.float8_e4m3fn`).
#[inline]
#[must_use]
pub const fn f8e4m3_to_f32(bits: u8) -> f32 {
    F8E4M3_TO_F32_LUT[bits as usize]
}

/// Converts an OCP `float8_e4m3fn` byte to `bf16`.
#[inline]
#[must_use]
pub fn f8e4m3_to_bf16(bits: u8) -> bf16 {
    bf16::from_f32(f8e4m3_to_f32(bits))
}

/// Quantizes an `f32` scalar to OCP `float8_e4m3fn` using round-to-nearest-even, clamping finite
/// overflows and infinities to `±448.0` (`0x7E` / `0xFE`) and mapping `NaN` to `0x7F` / `0xFF`
/// (matching PyTorch `tensor.to(torch.float8_e4m3fn)` saturating semantics).
#[inline]
#[must_use]
pub fn f32_to_f8e4m3(val: f32) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let abs_bits = bits & 0x7FFF_FFFF;

    // NaN -> 0x7F | sign
    if abs_bits > 0x7F80_0000 {
        return sign | 0x7F;
    }
    // Clamp magnitudes >= 448.0 (including infinities) to 0x7E (max finite 448.0).
    // Note: midpoint between 448.0 (0x7E) and 480.0 is 464.0, and saturating cast clamps >= 448.0.
    if abs_bits >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    // Zero or tiny underflow (< half of smallest subnormal 2^-10 = 0x3A80_0000).
    if abs_bits < 0x3A80_0000 {
        return sign;
    }

    let f32_exp = ((abs_bits >> 23) & 0xFF) as i32;
    let f32_mant = abs_bits & 0x007F_FFFF;

    // Normal threshold in f8e4m3fn is 2^-6 => f32 unbiased exp = -6 => biased exp = 121.
    if f32_exp < 121 {
        // Subnormal range: value = (1.f32_mant) * 2^(f32_exp - 127), representable as m * 2^-9.
        // Effective shift to align f32 hidden+mantissa (24 bits, LSB at 2^(f32_exp - 150)) to 2^-9:
        // shift = (150 - f32_exp) - 9 = 141 - f32_exp (in 21..=25).
        let full_mant = 0x0080_0000_u32 | f32_mant;
        let shift = (141 - f32_exp) as u32;
        let truncated = full_mant >> shift;
        let remainder = full_mant & ((1_u32 << shift) - 1);
        let halfway = 1_u32 << (shift - 1);
        let round_up = remainder > halfway || (remainder == halfway && (truncated & 1) != 0);
        let rounded = truncated + u32::from(round_up);
        // `rounded == 8` seamlessly carries into exp=1, mant=0 (`0x08` = 2^-6)!
        return sign | (rounded as u8);
    }

    // Normal range: f8_exp = f32_exp - 120 (in 1..=15).
    // Round 23-bit f32 mantissa down to 3 bits (shift = 20) with round-to-nearest-even.
    let f8_exp = (f32_exp - 120) as u32;
    let truncated_mant = f32_mant >> 20;
    let remainder = f32_mant & 0x000F_FFFF;
    let round_up =
        remainder > 0x0008_0000 || (remainder == 0x0008_0000 && (truncated_mant & 1) != 0);
    let mut out = (f8_exp << 3) | truncated_mant;
    if round_up {
        out += 1;
    }
    // Never overflow into NaN (`0x7F`); saturate at `0x7E` (448.0).
    if out > 0x7E {
        out = 0x7E;
    }
    sign | (out as u8)
}

/// Quantizes an `f32` slice into `(f8e4m3_bytes, per_tensor_scale)` such that
/// `f8e4m3_to_f32(byte) * scale ≈ src`.
#[must_use]
pub fn quantize_f32_to_f8e4m3_per_tensor(src: &[f32]) -> (Vec<u8>, f32) {
    let amax = src
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    if amax == 0.0 {
        return (vec![0_u8; src.len()], 1.0);
    }
    let scale_f64 = f64::from(amax) / f64::from(F8E4M3_MAX);
    let scale = (scale_f64 as f32).max(f32::MIN_POSITIVE);
    let inv_scale = 1.0_f64 / f64::from(scale);
    let out = src
        .iter()
        .map(|&v| {
            let scaled = if v == 0.0 {
                v
            } else {
                (f64::from(v) * inv_scale) as f32
            };
            f32_to_f8e4m3(scaled)
        })
        .collect();
    (out, scale)
}

/// Dequantizes an `f8e4m3fn` byte slice into `f32` using a scalar per-tensor `scale`.
#[must_use]
pub fn dequantize_f8e4m3_to_f32(src: &[u8], scale: f32) -> Vec<f32> {
    src.iter().map(|&b| f8e4m3_to_f32(b) * scale).collect()
}

/// Decodes a single OCP `float8_e5m2` byte into `f32` at compile time.
///
/// Layout of `F8E5M2` (`torch.float8_e5m2`):
/// - 1 sign bit (`bit 7`)
/// - 5 exponent bits (`bits 6..2`, bias = `15`)
/// - 2 mantissa bits (`bits 1..0`)
/// - `exp == 31, mant == 0`: `±Inf` (`0x7C` / `0xFC`)
/// - `exp == 31, mant != 0`: `NaN` (`0x7D..=0x7F` / `0xFD..=0xFF`)
const fn decode_f8e5m2_const(bits: u8) -> f32 {
    let sign = ((bits >> 7) as u32) << 31;
    let exp = (bits >> 2) & 0x1F;
    let mant = bits & 0x03;

    if exp == 0x1F {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | ((mant as u32) << 21));
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: mant * 2^(-16). Normalize into IEEE f32.
        let mut m = mant as u32;
        let mut e: i32 = -16;
        while (m & 0x04) == 0 {
            m <<= 1;
            e -= 1;
        }
        // Hidden 1-bit is now at bit 2; fractional 2 bits shift to f32 mantissa bits 22..21.
        let f32_exp = ((e + 2 + 127) as u32) << 23;
        let f32_mant = (m & 0x03) << 21;
        return f32::from_bits(sign | f32_exp | f32_mant);
    }

    // Normal: (1 + mant / 4) * 2^(exp - 15).
    let f32_exp = ((exp as u32) + 112) << 23; // (exp - 15) + 127 = exp + 112
    let f32_mant = (mant as u32) << 21;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Compile-time 256-entry lookup table mapping every `float8_e5m2` byte to its exact `f32`.
const F8E5M2_TO_F32_LUT: [f32; 256] = {
    let mut lut = [0.0_f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = decode_f8e5m2_const(i as u8);
        i += 1;
    }
    lut
};

/// Converts an OCP `float8_e5m2` byte to its exact `f32` value (bit-exact with PyTorch
/// `torch.float8_e5m2`, `clade:DES-545` §2.1).
#[inline]
#[must_use]
pub const fn f8e5m2_to_f32(bits: u8) -> f32 {
    F8E5M2_TO_F32_LUT[bits as usize]
}

/// Converts an OCP `float8_e5m2` byte to `bf16`.
#[inline]
#[must_use]
pub fn f8e5m2_to_bf16(bits: u8) -> bf16 {
    bf16::from_f32(f8e5m2_to_f32(bits))
}

#[inline]
fn f32_to_f8e5m2_impl(val: f32, saturate: bool) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let abs_bits = bits & 0x7FFF_FFFF;

    // NaN -> canonical quiet NaN (`0x7E` / `0xFE` preserves IEEE quiet bit, `0x7F` also NaN).
    if abs_bits > 0x7F80_0000 {
        return sign | 0x7F;
    }
    // Infinity
    if abs_bits == 0x7F80_0000 {
        return sign | if saturate { 0x7B } else { 0x7C };
    }
    // Magnitude >= 57344.0 (`0x4760_0000`).
    // In IEEE mode, values >= 61440.0 (`0x4770_0000`, midpoint between 57344 and 65536) round to
    // ±Inf (`0x7C`), while [57344, 61440) round to max finite `0x7B` (57344.0; tie at 61440
    // rounds to even `0x7C`).
    if saturate && abs_bits >= 0x4760_0000 {
        return sign | 0x7B;
    }
    if !saturate && abs_bits >= 0x4770_0000 {
        return sign | 0x7C;
    }
    // Zero or tiny underflow (< half of smallest subnormal 2^-17 = `0x3700_0000`).
    if abs_bits < 0x3700_0000 {
        return sign;
    }

    let f32_exp = ((abs_bits >> 23) & 0xFF) as i32;
    let f32_mant = abs_bits & 0x007F_FFFF;

    // Normal threshold in f8e5m2 is 2^-14 => f32 unbiased exp = -14 => biased exp = 113.
    if f32_exp < 113 {
        // Subnormal range: representable as m * 2^-16.
        // Effective shift from f32 hidden+mantissa (LSB at 2^(f32_exp - 150)) to 2^-16:
        // shift = (150 - f32_exp) - 16 = 134 - f32_exp (in 22..=24).
        let full_mant = 0x0080_0000_u32 | f32_mant;
        let shift = (134 - f32_exp) as u32;
        let truncated = full_mant >> shift;
        let remainder = full_mant & ((1_u32 << shift) - 1);
        let halfway = 1_u32 << (shift - 1);
        let round_up = remainder > halfway || (remainder == halfway && (truncated & 1) != 0);
        let rounded = truncated + u32::from(round_up);
        // `rounded == 4` seamlessly carries into exp=1, mant=0 (`0x04` = 2^-14).
        return sign | (rounded as u8);
    }

    // Normal range: f8_exp = f32_exp - 112 (in 1..=30).
    // Round 23-bit f32 mantissa down to 2 bits (shift = 21) with round-to-nearest-even.
    let f8_exp = (f32_exp - 112) as u32;
    let truncated_mant = f32_mant >> 21;
    let remainder = f32_mant & 0x001F_FFFF;
    let round_up =
        remainder > 0x0010_0000 || (remainder == 0x0010_0000 && (truncated_mant & 1) != 0);
    let mut out = (f8_exp << 2) | truncated_mant;
    if round_up {
        out += 1;
    }
    if saturate && out > 0x7B {
        out = 0x7B;
    }
    sign | (out as u8)
}

/// Converts an `f32` scalar to OCP `float8_e5m2` using IEEE round-to-nearest-even semantics
/// (preserving `±Inf` as `0x7C`/`0xFC` and `NaN` as `0x7F`/`0xFF`, matching PyTorch
/// `tensor.to(torch.float8_e5m2)`).
#[inline]
#[must_use]
pub fn f32_to_f8e5m2(val: f32) -> u8 {
    f32_to_f8e5m2_impl(val, false)
}

/// Quantizes an `f32` scalar to OCP `float8_e5m2` using round-to-nearest-even with saturation
/// clamping overflows and infinities to `±57344.0` (`0x7B` / `0xFB`) for FP8 backward gradient
/// quantization.
#[inline]
#[must_use]
pub fn f32_to_f8e5m2_sat(val: f32) -> u8 {
    f32_to_f8e5m2_impl(val, true)
}

/// Quantizes an `f32` slice into `(f8e5m2_bytes, per_tensor_scale)` such that
/// `f8e5m2_to_f32(byte) * scale ≈ src`.
#[must_use]
pub fn quantize_f32_to_f8e5m2_per_tensor(src: &[f32]) -> (Vec<u8>, f32) {
    let amax = src
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    if amax == 0.0 {
        return (vec![0_u8; src.len()], 1.0);
    }
    let scale_f64 = f64::from(amax) / f64::from(F8E5M2_MAX);
    let scale = (scale_f64 as f32).max(f32::MIN_POSITIVE);
    let inv_scale = 1.0_f64 / f64::from(scale);
    let out = src
        .iter()
        .map(|&v| {
            let scaled = if v == 0.0 {
                v
            } else {
                (f64::from(v) * inv_scale) as f32
            };
            f32_to_f8e5m2_sat(scaled)
        })
        .collect();
    (out, scale)
}

/// Dequantizes an `f8e5m2` byte slice into `f32` using a scalar per-tensor `scale`.
#[must_use]
pub fn dequantize_f8e5m2_to_f32(src: &[u8], scale: f32) -> Vec<f32> {
    src.iter().map(|&b| f8e5m2_to_f32(b) * scale).collect()
}

/// OCP FP4 E2M1 lookup table mapping every 4-bit code (`0..16`) to its exact `f32` value.
///
/// Layout: 1 sign bit (`bit 3`), 2 exponent bits (`bits 2..1`, bias = `1`), 1 mantissa bit
/// (`bit 0`). Magnitudes are `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`.
pub const FP4_E2M1_TO_F32_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Maximum finite representable magnitude of OCP FP4 E2M1 (`6.0`).
pub const FP4_E2M1_MAX: f32 = 6.0;

/// Decodes a single 4-bit OCP FP4 E2M1 nibble (`code & 0x0F`) into its exact `f32` value.
#[inline]
#[must_use]
pub const fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    FP4_E2M1_TO_F32_LUT[(nibble & 0x0F) as usize]
}

/// Quantizes an `f32` scalar to its nearest 4-bit OCP FP4 E2M1 nibble (`0..16`) using
/// round-to-nearest-even (RNE) per OCP MX v1.0, clamping finite overflows and infinities to
/// `±6.0` (`0x7` / `0xF`).
#[inline]
#[must_use]
pub fn f32_to_fp4_e2m1(val: f32) -> u8 {
    let sign = if val.is_sign_negative() { 0x08_u8 } else { 0 };
    let a = val.abs();
    if !a.is_finite() {
        return if val.is_nan() { 0 } else { sign | 0x07 };
    }
    // Midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    // Even codes (0, 2, 4, 6) win exact ties (`<=`); odd codes (1, 3, 5, 7) use strict `<`.
    let mag = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.50 {
        4
    } else if a < 3.50 {
        5
    } else if a <= 5.00 {
        6
    } else {
        7
    };
    sign | mag
}

/// Decodes an OCP MX `UE8M0` exponent-only scale byte (`2^(e - 127)`) into `f32`.
///
/// Byte `0` maps to `2^-127` (`5.87747175e-39`) and `255` maps to `NaN` per OCP MX v1.0.
#[inline]
#[must_use]
pub const fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000) // exact 2^-127 subnormal
    } else if e == 255 {
        f32::NAN
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// Encodes a positive `f32` scale into the smallest `UE8M0` power-of-two scale `>= s` (ceil
/// quantization, clamped to `[1, 254]`; `+Inf` saturates to `254`, `NaN` / `<= 0` map to `1`).
#[inline]
#[must_use]
pub fn f32_to_ue8m0_ceil(s: f32) -> u8 {
    if s.is_nan() || s <= 0.0 {
        return 1;
    }
    if s.is_infinite() {
        return 254;
    }
    let bits = s.to_bits();
    let mut exp = ((bits >> 23) & 0xFF) as i32;
    if (bits & 0x007F_FFFF) != 0 {
        exp += 1;
    }
    exp.clamp(1, 254) as u8
}

/// Dequantizes an NVIDIA ModelOpt NVFP4 `[1, 16]` matrix into row-major `f32` (`[rows, cols]`).
///
/// Formula (`clade:RES-289`, `clade:DES-525`):
/// `value = (fp4_e2m1(nibble) * f8e4m3_to_f32(block_scale)) * outer_scale`,
/// where `outer_scale = amax / outer_scale_denominator`.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if `cols` is not a positive multiple of `16`,
/// `outer_scale` is non-finite, or `packed` / `scales_f8e4m3` slice lengths do not match `rows *
/// cols`.
pub fn dequantize_nvfp4_block16_to_f32(
    packed: &[u8],
    scales_f8e4m3: &[u8],
    outer_scale: f32,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(16) || !outer_scale.is_finite() {
        return Err(BackendError::InvalidArgs {
            kernel: "dequantize_nvfp4_block16_to_f32",
            reason: format!(
                "invalid shape or outer_scale: rows={rows}, cols={cols}, outer_scale={outer_scale}"
            ),
        });
    }
    let total_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: "dequantize_nvfp4_block16_to_f32",
            reason: "rows * cols overflow".to_owned(),
        })?;
    let expected_packed = total_elems / 2;
    let expected_scales = total_elems / 16;
    if packed.len() != expected_packed || scales_f8e4m3.len() != expected_scales {
        return Err(BackendError::InvalidArgs {
            kernel: "dequantize_nvfp4_block16_to_f32",
            reason: format!(
                "length mismatch: packed={} (expected {}), scales={} (expected {})",
                packed.len(),
                expected_packed,
                scales_f8e4m3.len(),
                expected_scales
            ),
        });
    }

    let mut out = vec![0.0_f32; total_elems];
    for ((dst_blk, pk_blk), &sc_byte) in out
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(packed.as_chunks::<8>().0.iter())
        .zip(scales_f8e4m3.iter())
    {
        let eff_scale = f8e4m3_to_f32(sc_byte) * outer_scale;
        for ([d0, d1], &byte) in dst_blk.as_chunks_mut::<2>().0.iter_mut().zip(pk_blk.iter()) {
            *d0 = fp4_e2m1_to_f32(byte & 0x0F) * eff_scale;
            *d1 = fp4_e2m1_to_f32((byte >> 4) & 0x0F) * eff_scale;
        }
    }
    Ok(out)
}

/// Dequantizes an OCP MXFP8 `[1, 32]` matrix (`F8_E4M3` weights + `UE8M0` per-32-element scales)
/// into row-major `f32` (`[rows, cols]`).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if `cols` is not a positive multiple of `32` or slice
/// lengths do not match `rows * cols`.
pub fn dequantize_mxfp8_block32_to_f32(
    weights_f8e4m3: &[u8],
    scales_ue8m0: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        return Err(BackendError::InvalidArgs {
            kernel: "dequantize_mxfp8_block32_to_f32",
            reason: format!("invalid shape: rows={rows}, cols={cols}"),
        });
    }
    let total_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: "dequantize_mxfp8_block32_to_f32",
            reason: "rows * cols overflow".to_owned(),
        })?;
    let expected_scales = total_elems / 32;
    if weights_f8e4m3.len() != total_elems || scales_ue8m0.len() != expected_scales {
        return Err(BackendError::InvalidArgs {
            kernel: "dequantize_mxfp8_block32_to_f32",
            reason: format!(
                "length mismatch: weights={} (expected {}), scales={} (expected {})",
                weights_f8e4m3.len(),
                total_elems,
                scales_ue8m0.len(),
                expected_scales
            ),
        });
    }

    let mut out = vec![0.0_f32; total_elems];
    for ((dst_blk, w_blk), &sc_byte) in out
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(weights_f8e4m3.as_chunks::<32>().0.iter())
        .zip(scales_ue8m0.iter())
    {
        let scale = ue8m0_to_f32(sc_byte);
        for (dst, &wb) in dst_blk.iter_mut().zip(w_blk.iter()) {
            *dst = f8e4m3_to_f32(wb) * scale;
        }
    }
    Ok(out)
}

/// Granularity of an FP8 tensor's `f32` dequantization scale (`weight_scale` / `scale_weight`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fp8ScaleGranularity {
    /// Single `f32` scalar applied to the entire weight matrix (`shape: []` or `[1]`).
    PerTensor,
    /// One `f32` scale per output row (`shape: [out_features]` or `[out_features, 1]`).
    PerChannel,
    /// 2D block-wise `f32` inverse scale grid (`shape: [ceil(out/block_n), ceil(in/block_k)]`),
    /// matching DeepSeek / Qwen / ComfyUI `128×128` FP8 checkpoints (`clade:DES-602`).
    Block2D {
        /// Block height along `out_features`.
        block_n: u32,
        /// Block width along `in_features`.
        block_k: u32,
    },
}

/// Device-resident FP8 (`F8E4M3`) linear projection weight with `f32` dequantization scale(s) and
/// optional activation scale & bias (`clade:DES-460`, §2.1).
#[derive(Debug)]
pub struct Fp8Weight<B: Backend> {
    /// Packed `F8E4M3` matrix `[out_features, in_features]` (1 byte/elem).
    pub weight: B::Buffer,
    /// Device `F32` scale buffer (`[1]` for `PerTensor`, `[out_features]` for `PerChannel`).
    pub weight_scale: B::Buffer,
    /// Cached host-side scalar weight scale when [`Self::granularity`] is `PerTensor`.
    pub weight_scale_scalar: Option<f32>,
    /// Optional static activation input scale (`scale_input` / `input_scale` in scaled FP8
    /// checkpoints).
    pub input_scale: Option<f32>,
    /// Optional BF16 bias vector `[out_features]`.
    pub bias: Option<B::Buffer>,
    /// Output feature dimension (`N`).
    pub out_features: usize,
    /// Input feature dimension (`K`).
    pub in_features: usize,
    /// Scale granularity (`PerTensor` or `PerChannel`).
    pub granularity: Fp8ScaleGranularity,
}

impl<B: Backend> Fp8Weight<B> {
    /// Total device bytes consumed by this FP8 weight, its scale(s), and optional bias.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.weight.len_bytes()
            + self.weight_scale.len_bytes()
            + self.bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_match_ieee_ocp_f8e4m3fn_exact_values_and_all_256_roundtrip() {
        // Exact landmark values matching PyTorch `torch.float8_e4m3fn`.
        assert_eq!(f8e4m3_to_f32(0x00).to_bits(), 0.0_f32.to_bits());
        assert_eq!(f8e4m3_to_f32(0x80).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f8e4m3_to_f32(0x01), F8E4M3_MIN_SUBNORMAL); // 2^-9 = 0.001953125
        assert_eq!(f8e4m3_to_f32(0x07), 7.0 / 512.0);
        assert_eq!(f8e4m3_to_f32(0x08), 1.0 / 64.0); // smallest normal 2^-6
        assert_eq!(f8e4m3_to_f32(0x38), 1.0); // exp=7, mant=0
        assert_eq!(f8e4m3_to_f32(0x3C), 1.5); // exp=7, mant=4
        assert_eq!(f8e4m3_to_f32(0x40), 2.0); // exp=8, mant=0
        assert_eq!(f8e4m3_to_f32(0x7E), 448.0); // max finite
        assert_eq!(f8e4m3_to_f32(0xFE), -448.0); // min finite
        assert!(f8e4m3_to_f32(0x7F).is_nan());
        assert!(f8e4m3_to_f32(0xFF).is_nan());

        // Every single one of the 256 byte patterns must roundtrip bit-identically!
        for b in 0u8..=255 {
            let f = f8e4m3_to_f32(b);
            let back = f32_to_f8e4m3(f);
            if b == 0x7F || b == 0xFF {
                assert!(f8e4m3_to_f32(back).is_nan(), "NaN pattern 0x{b:02X}");
            } else {
                assert_eq!(
                    back, b,
                    "roundtrip mismatch for byte 0x{b:02X} (f32={f}): got 0x{back:02X}"
                );
            }
        }
    }

    #[test]
    fn test_should_round_to_nearest_even_and_saturate_overflows() {
        // Saturation on overflow & infinities.
        assert_eq!(f32_to_f8e4m3(500.0), 0x7E);
        assert_eq!(f32_to_f8e4m3(-1000.0), 0xFE);
        assert_eq!(f32_to_f8e4m3(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_f8e4m3(f32::NEG_INFINITY), 0xFE);
        assert_eq!(f32_to_f8e4m3(f32::NAN), 0x7F);

        // Round-to-nearest-even at midpoints between normal values:
        // 1.0 = 0x38 (even), 1.125 = 0x39 (odd), 1.25 = 0x3A (even).
        assert_eq!(f32_to_f8e4m3(1.0625), 0x38); // tie -> even (1.0)
        assert_eq!(f32_to_f8e4m3(1.1875), 0x3A); // tie -> even (1.25)

        // Subnormal -> normal boundary carry: 7.5/512 -> ties to even 8/512 = 2^-6 = 0x08!
        assert_eq!(f32_to_f8e4m3(7.5 / 512.0), 0x08);
        // Underflow to signed zero: 0.5 * 2^-9 = 2^-10 ties to even 0x00.
        assert_eq!(f32_to_f8e4m3(1.0 / 1024.0), 0x00);
        assert_eq!(f32_to_f8e4m3(-1.0 / 1024.0), 0x80);
        // Strictly above 2^-10 rounds up to smallest subnormal 0x01.
        assert_eq!(f32_to_f8e4m3(1.01 / 1024.0), 0x01);
    }

    #[test]
    fn test_should_quantize_and_dequantize_per_tensor_within_fp8_precision() {
        let src: Vec<f32> = (-64..64).map(|i| (i as f32) * 0.037).collect();
        let (q, scale) = quantize_f32_to_f8e4m3_per_tensor(&src);
        let deq = dequantize_f8e4m3_to_f32(&q, scale);
        for (&a, &b) in src.iter().zip(&deq) {
            let err = (a - b).abs();
            // 3 mantissa bits -> max relative error <= 1/16 = 6.25% (+ tiny subnormal floor).
            assert!(
                err <= a.abs() * 0.07 + 1e-3,
                "a={a}, b={b}, err={err}, scale={scale}"
            );
        }
    }

    #[test]
    fn test_should_map_dtype_byte_sizes_and_safetensors_tags() {
        assert_eq!(DType::F8E4M3.byte_size(), 1);
        assert_eq!(DType::BF16.byte_size(), 2);
        assert_eq!(DType::F32.byte_size(), 4);
        assert_eq!(
            DType::from_safetensors(StDtype::F8_E4M3),
            Some(DType::F8E4M3)
        );
    }

    #[test]
    fn test_should_roundtrip_all_fp4_e2m1_codes_and_ue8m0_scales() {
        for code in 0u8..16 {
            let val = fp4_e2m1_to_f32(code);
            assert_eq!(f32_to_fp4_e2m1(val), code, "mismatch for code {code}");
        }
        assert_eq!(f32_to_fp4_e2m1(100.0), 0x07);
        assert_eq!(f32_to_fp4_e2m1(-100.0), 0x0F);
        // RNE ties-to-even at every midpoint
        assert_eq!(f32_to_fp4_e2m1(0.25), 0x00); // tie 0.0 (even) vs 0.5 (odd) -> 0.0
        assert_eq!(f32_to_fp4_e2m1(0.75), 0x02); // tie 0.5 (odd) vs 1.0 (even) -> 1.0
        assert_eq!(f32_to_fp4_e2m1(1.25), 0x02); // tie 1.0 (even) vs 1.5 (odd) -> 1.0
        assert_eq!(f32_to_fp4_e2m1(1.75), 0x04); // tie 1.5 (odd) vs 2.0 (even) -> 2.0
        assert_eq!(f32_to_fp4_e2m1(2.50), 0x04); // tie 2.0 (even) vs 3.0 (odd) -> 2.0
        assert_eq!(f32_to_fp4_e2m1(3.50), 0x06); // tie 3.0 (odd) vs 4.0 (even) -> 4.0
        assert_eq!(f32_to_fp4_e2m1(5.00), 0x06); // tie 4.0 (even) vs 6.0 (odd) -> 4.0
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);
        assert!(ue8m0_to_f32(255).is_nan());
        assert_eq!(f32_to_ue8m0_ceil(1.0), 127);
        assert_eq!(f32_to_ue8m0_ceil(1.5), 128);
        assert_eq!(f32_to_ue8m0_ceil(0.0), 1);
        assert_eq!(f32_to_ue8m0_ceil(f32::INFINITY), 254);
        assert_eq!(f32_to_ue8m0_ceil(f32::NAN), 1);
    }

    #[test]
    fn test_should_dequantize_nvfp4_and_mxfp8_and_reject_bad_shapes() {
        // NVFP4: 1 row x 16 cols -> 8 packed bytes, 1 f8e4m3 scale (0x40 = 2.0), outer = 0.5
        // eff_scale = 2.0 * 0.5 = 1.0
        let packed = [0x21_u8, 0x43, 0x65, 0x70, 0xA9, 0xCB, 0xED, 0xF8];
        let deq = dequantize_nvfp4_block16_to_f32(&packed, &[0x40], 0.5, 1, 16)
            .expect("valid nvfp4 shape");
        let expected = [
            0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 0.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -0.0, -6.0,
        ];
        for (a, b) in deq.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "a={a}, b={b}");
        }
        assert!(dequantize_nvfp4_block16_to_f32(&packed, &[0x40], 0.5, 1, 12).is_err());
        assert!(dequantize_nvfp4_block16_to_f32(&packed, &[0x40], f32::NAN, 1, 16).is_err());

        // MXFP8: 1 row x 32 cols -> 32 fp8 bytes (0x38 = 1.0), 1 ue8m0 scale (128 = 2.0)
        let w = [0x38_u8; 32];
        let deq8 = dequantize_mxfp8_block32_to_f32(&w, &[128], 1, 32).expect("valid mxfp8 shape");
        assert!(deq8.iter().all(|&v| (v - 2.0).abs() < 1e-6));
        assert!(dequantize_mxfp8_block32_to_f32(&w, &[128], 1, 16).is_err());
        assert!(dequantize_mxfp8_block32_to_f32(&w[..16], &[128], 1, 32).is_err());
    }

    #[test]
    fn test_should_roundtrip_all_256_f8e5m2_codes_and_quantize_per_tensor() {
        for code in 0u8..=255 {
            let val = f8e5m2_to_f32(code);
            let exp = (code >> 2) & 0x1F;
            let mant = code & 0x03;
            if exp == 0x1F && mant != 0 {
                assert!(val.is_nan(), "expected NaN for code 0x{code:02X}");
                let rt = f32_to_f8e5m2(val);
                assert_eq!((rt >> 2) & 0x1F, 0x1F);
                assert_ne!(rt & 0x03, 0);
            } else if exp == 0x1F {
                assert!(val.is_infinite(), "expected Inf for code 0x{code:02X}");
                assert_eq!(f32_to_f8e5m2(val), code);
                assert_eq!(f32_to_f8e5m2_sat(val), (code & 0x80) | 0x7B);
            } else {
                assert_eq!(
                    f32_to_f8e5m2(val),
                    code,
                    "IEEE roundtrip mismatch for 0x{code:02X} ({val})"
                );
                assert_eq!(
                    f32_to_f8e5m2_sat(val),
                    code,
                    "sat roundtrip mismatch for 0x{code:02X} ({val})"
                );
            }
        }
        assert_eq!(f8e5m2_to_f32(0x7B), F8E5M2_MAX);
        assert_eq!(f8e5m2_to_f32(0x01), F8E5M2_MIN_SUBNORMAL);
        assert_eq!(f8e5m2_to_f32(0x3C), 1.0);
        // Subnormal-to-normal carry: 3.5 * 2^-16 = 0x03.5 rounds to even `0x04` (2^-14).
        assert_eq!(f32_to_f8e5m2(3.5 * F8E5M2_MIN_SUBNORMAL), 0x04);
        // Underflow tie-to-even at 2^-17 (`0x3700_0000`) -> 0x00, 1 ULP above -> 0x01.
        assert_eq!(f32_to_f8e5m2(0.5 * F8E5M2_MIN_SUBNORMAL), 0x00);
        assert_eq!(f32_to_f8e5m2(f32::from_bits(0x3700_0001)), 0x01);
        // Negative zero & negative overflow tie boundaries.
        assert_eq!(f32_to_f8e5m2(-0.0), 0x80);
        assert_eq!(f32_to_f8e5m2(-61_440.0), 0xFC);
        assert_eq!(f32_to_f8e5m2_sat(-61_440.0), 0xFB);
        // Tie at +61440.0 rounds to even (+Inf `0x7C`) in IEEE mode, clamps to `0x7B` in sat mode.
        assert_eq!(f32_to_f8e5m2(61_440.0), 0x7C);
        assert_eq!(f32_to_f8e5m2_sat(61_440.0), 0x7B);

        let src: Vec<f32> = (-64..64).map(|i| (i as f32) * 0.125).collect();
        let (q, scale) = quantize_f32_to_f8e5m2_per_tensor(&src);
        let deq = dequantize_f8e5m2_to_f32(&q, scale);
        for (&a, &b) in src.iter().zip(&deq) {
            let err = (a - b).abs();
            // 2 mantissa bits -> max relative error <= 1/8 = 12.5% (+ tiny subnormal floor).
            assert!(
                err <= a.abs() * 0.13 + 1e-3,
                "a={a}, b={b}, err={err}, scale={scale}"
            );
        }
    }
}
