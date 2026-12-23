//! OCP MXFP4 / MXFP8 / Int4Row (W4A8) quantization formats, selective shared-weight protection
//! policy, and full-vocabulary KL divergence quality metrics (`clade:RES-236` P0-3).

use tensa_core::{Backend, BackendError, DeviceBuffer, Result};

/// Target micro-scaling weight format for on-load shared projection requantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MxfpFormat {
    /// Keep checkpoint native affine weights (lossless default).
    #[default]
    Native,
    /// OCP MXFP4 (FP4 E2M1 + UE8M0 group-32 scales, 4.25 bpw, Metal 4.1 hardware multi-plane NAX).
    Mxfp4,
    /// OCP MXFP8 (FP8 E4M3 + UE8M0 group-32 scales, 8.25 bpw, Metal 4.1 hardware multi-plane NAX).
    Mxfp8,
    /// Signed INT4 + FP32 per-row scale (4.00 bpw, unlocks 90-TOPS W4A8 INT8xINT4->INT32 NAX).
    Int4Row,
}

impl MxfpFormat {
    /// Parses `TENSA_DENSE_FORMAT` or CLI `--dense-format` value.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "none" | "" => Some(Self::Native),
            "mxfp4" => Some(Self::Mxfp4),
            "mxfp8" => Some(Self::Mxfp8),
            "int4-row" | "int4row" | "w4a8" => Some(Self::Int4Row),
            _ => None,
        }
    }

    /// Reads optional `TENSA_DENSE_FORMAT` env override (defaults to [`Self::Native`]).
    #[must_use]
    pub fn from_env() -> Self {
        std::env::var("TENSA_DENSE_FORMAT")
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(Self::Native)
    }

    /// Required input-dimension alignment in elements for this format.
    #[must_use]
    pub const fn cols_alignment(self) -> u32 {
        match self {
            Self::Native => 1,
            Self::Mxfp4 | Self::Mxfp8 | Self::Int4Row => 256,
        }
    }

    /// Returns `true` for 4-bit formats where `lm_head` stays native by default.
    #[must_use]
    pub const fn is_4bit(self) -> bool {
        matches!(self, Self::Mxfp4 | Self::Int4Row)
    }
}

/// Selective protection policy deciding whether a shared projection tensor should be requantized
/// on load (`clade:RES-236` P0-3).
///
/// Mirrors `inferrax`'s verified KLD-safe defaults: keeps tiny routers/gates, hyper-connection
/// `mix_weight`, `.mtp.` layers, routed `.switch_mlp.` experts, and `lm_head` (under 4-bit unless
/// explicitly opted in) at native precision while compressing heavy shared attention and shared
/// expert projections.
#[must_use]
pub fn should_requantize_shared_tensor(
    name: &str,
    rows: u32,
    cols: u32,
    format: MxfpFormat,
    allow_lm_head_4bit: bool,
) -> bool {
    if format == MxfpFormat::Native {
        return false;
    }
    let is_protected_small = name.ends_with(".gate")
        || name.contains("shared_expert_gate")
        || name.contains("mix_weight")
        || name.contains(".w_decay_beta")
        || name.contains(".mtp.")
        || name.contains("mtp.")
        || name.contains(".switch_mlp.");
    let is_lm_head = name.ends_with(".lm_head") || name == "lm_head";
    !is_protected_small
        && !(is_lm_head && format.is_4bit() && !allow_lm_head_4bit)
        && rows >= 64
        && cols >= 256
        && cols.is_multiple_of(format.cols_alignment())
}

/// GPU-resident micro-scaling weight tensor (`MXFP4`, `MXFP8`, or `Int4Row`).
pub struct MxfpWeight<B: Backend> {
    /// Packed low-bit weight buffer (`[out_dim, in_dim / 2]` for 4-bit, `[out_dim, in_dim]` for
    /// 8-bit).
    pub w_q: B::Buffer,
    /// Scales buffer (`[out_dim, in_dim / 32]` UE8M0 bytes for MX formats; `[out_dim]` f32 for
    /// `Int4Row`).
    pub scales: B::Buffer,
    /// Output feature dimension (`N`).
    pub out_dim: u32,
    /// Input feature dimension (`K`).
    pub in_dim: u32,
    /// Concrete quantization format.
    pub format: MxfpFormat,
}

impl<B: Backend> std::fmt::Debug for MxfpWeight<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MxfpWeight")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("format", &self.format)
            .finish()
    }
}

/// Non-owning view into an [`MxfpWeight`] for encoder binding.
#[derive(Clone, Copy)]
pub struct MxfpWeightView<'a, B: Backend> {
    /// Packed weight view.
    pub w_q: B::View<'a>,
    /// Scales view.
    pub scales: B::View<'a>,
    /// Output dimension (`N`).
    pub out_dim: u32,
    /// Input dimension (`K`).
    pub in_dim: u32,
    /// Quantization format.
    pub format: MxfpFormat,
}

impl<B: Backend> std::fmt::Debug for MxfpWeightView<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MxfpWeightView")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("format", &self.format)
            .finish()
    }
}

impl<B: Backend> MxfpWeight<B> {
    /// Borrows a non-owning [`MxfpWeightView`].
    #[must_use]
    pub fn as_view(&self) -> MxfpWeightView<'_, B> {
        MxfpWeightView {
            w_q: self.w_q.view(),
            scales: self.scales.view(),
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            format: self.format,
        }
    }

    /// Total resident GPU bytes across packed weights and scales.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.w_q.len_bytes().saturating_add(self.scales.len_bytes())
    }
}

/// Uniform parameters for MXFP / Int4Row matrix multiplication kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MxfpMatParams {
    /// Batch / sequence rows (`M`).
    pub m: u32,
    /// Output features (`N`).
    pub n: u32,
    /// Input features (`K`).
    pub k: u32,
    /// Alignment padding.
    pub pad: u32,
}

/// Uniform parameters for on-GPU affine-to-MXFP4 / affine-to-Int4Row requantizers.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RequantMxParams {
    /// Output rows (`N`).
    pub n: u32,
    /// Input columns (`K`).
    pub k: u32,
    /// Source affine bit width (`3`, `4`, `6`, `8`).
    pub bits: u32,
    /// Source affine group size (`64` or `128`).
    pub g: u32,
}

/// OCP FP4 E2M1 lookup table (`code 0..16 -> f32`).
pub const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Converts an OCP UE8M0 exponent byte to its exact power-of-two `f32` scale.
#[must_use]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        // Exact 2^-127 subnormal (0x0040_0000).
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits(u32::from(e) << 23)
    }
}

/// Rounds a positive `f32` scale up to the smallest UE8M0 power-of-two byte >= `scale`.
#[must_use]
pub fn f32_to_ue8m0_ceil(scale: f32) -> u8 {
    if scale <= 0.0 || !scale.is_finite() {
        return 1;
    }
    let bits = scale.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32;
    if (bits & 0x7f_ffff) != 0 {
        e += 1;
    }
    e.clamp(1, 254) as u8
}

/// Quantizes a normalized scalar into 4-bit OCP FP4 E2M1 code (`0..=15`).
#[must_use]
pub fn f32_to_fp4_e2m1(x: f32) -> u8 {
    let sign = if x < 0.0 { 8_u8 } else { 0_u8 };
    let a = x.abs();
    let mag = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.50 {
        4
    } else if a < 3.50 {
        5
    } else if a < 5.00 {
        6
    } else {
        7
    };
    sign | mag
}

/// Reference CPU OCP MXFP4 quantizer (`[N, K] f32 -> (packed_u4, ue8m0_scales)`).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if `k` is not a multiple of 32 or `data.len() != n * k`.
pub fn quantize_mxfp4_cpu(data: &[f32], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if k == 0 || !k.is_multiple_of(32) || data.len() != n.saturating_mul(k) {
        return Err(BackendError::InvalidArgs {
            kernel: "quantize_mxfp4_cpu",
            reason: format!("invalid shape n={n}, k={k}, len={}", data.len()),
        });
    }
    let groups = k / 32;
    let mut packed = vec![0_u8; n * (k / 2)];
    let mut scales = vec![0_u8; n * groups];
    for r in 0..n {
        for g in 0..groups {
            let base = r * k + g * 32;
            let block = &data[base..base + 32];
            let amax = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let e = f32_to_ue8m0_ceil(amax / 6.0);
            scales[r * groups + g] = e;
            let inv = 1.0_f32 / ue8m0_to_f32(e);
            let dst = &mut packed[r * (k / 2) + g * 16..r * (k / 2) + g * 16 + 16];
            for i in 0..16 {
                let lo = f32_to_fp4_e2m1(block[2 * i] * inv);
                let hi = f32_to_fp4_e2m1(block[2 * i + 1] * inv);
                dst[i] = lo | (hi << 4);
            }
        }
    }
    Ok((packed, scales))
}

/// Computes exact full-vocabulary KL divergence `KL(P_ref || P_test)` in nats along with top-1
/// agreement (`clade:RES-236` P0-3 quality gate).
#[must_use]
pub fn compute_full_vocab_kld(ref_logits: &[f32], test_logits: &[f32]) -> (f64, bool) {
    if ref_logits.is_empty() || ref_logits.len() != test_logits.len() {
        return (f64::NAN, false);
    }
    let mut max_r = f32::NEG_INFINITY;
    let mut max_t = f32::NEG_INFINITY;
    let mut arg_r = 0_usize;
    let mut arg_t = 0_usize;
    for (i, (&r, &t)) in ref_logits.iter().zip(test_logits).enumerate() {
        if r > max_r {
            max_r = r;
            arg_r = i;
        }
        if t > max_t {
            max_t = t;
            arg_t = i;
        }
    }
    let mut sum_r = 0.0_f64;
    let mut sum_t = 0.0_f64;
    for (&r, &t) in ref_logits.iter().zip(test_logits) {
        sum_r += f64::from(r - max_r).exp();
        sum_t += f64::from(t - max_t).exp();
    }
    let log_zr = sum_r.ln();
    let log_zt = sum_t.ln();
    let mut kld = 0.0_f64;
    for (&r, &t) in ref_logits.iter().zip(test_logits) {
        let log_pr = f64::from(r - max_r) - log_zr;
        let log_pt = f64::from(t - max_t) - log_zt;
        let pr = log_pr.exp();
        if pr > 0.0 {
            kld += pr * (log_pr - log_pt);
        }
    }
    (kld.max(0.0), arg_r == arg_t)
}

#[cfg(test)]
mod tests {
    use super::{
        FP4_E2M1_LUT, MxfpFormat, compute_full_vocab_kld, quantize_mxfp4_cpu,
        should_requantize_shared_tensor, ue8m0_to_f32,
    };

    #[test]
    fn test_should_protect_sensitive_tensors_from_4bit_requantization() {
        assert!(!should_requantize_shared_tensor(
            "model.layers.0.mlp.gate",
            256,
            2048,
            MxfpFormat::Mxfp4,
            false
        ));
        assert!(!should_requantize_shared_tensor(
            "model.layers.0.mlp.switch_mlp.gate_proj",
            512,
            2048,
            MxfpFormat::Mxfp4,
            false
        ));
        assert!(!should_requantize_shared_tensor(
            "mtp.layers.0.self_attn.in_proj",
            2048,
            2048,
            MxfpFormat::Mxfp4,
            false
        ));
        assert!(!should_requantize_shared_tensor(
            "lm_head",
            248_320,
            2048,
            MxfpFormat::Mxfp4,
            false
        ));
        assert!(should_requantize_shared_tensor(
            "lm_head",
            248_320,
            2048,
            MxfpFormat::Mxfp4,
            true
        ));
        assert!(should_requantize_shared_tensor(
            "model.layers.0.self_attn.o_proj",
            2048,
            4096,
            MxfpFormat::Mxfp4,
            false
        ));
    }

    #[test]
    fn test_should_roundtrip_mxfp4_cpu_with_high_sqnr_and_compute_zero_kld_on_identical() {
        let n = 8;
        let k = 256;
        let src: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.137).sin() * 2.5)
            .collect();
        let (packed, scales) = quantize_mxfp4_cpu(&src, n, k).expect("mxfp4 quant");
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        for r in 0..n {
            for c in 0..k {
                let sc = ue8m0_to_f32(scales[r * (k / 32) + (c / 32)]);
                let byte = packed[r * (k / 2) + (c / 2)];
                let nib = if (c & 1) == 0 { byte & 0xF } else { byte >> 4 };
                let rec = FP4_E2M1_LUT[nib as usize] * sc;
                let orig = src[r * k + c];
                sig += f64::from(orig) * f64::from(orig);
                err += f64::from(orig - rec) * f64::from(orig - rec);
            }
        }
        let sqnr_db = 10.0 * (sig / err.max(1e-12)).log10();
        assert!(
            sqnr_db > 14.0,
            "expected MXFP4 SQNR > 14 dB, got {sqnr_db:.2} dB"
        );

        let (kld, top1) = compute_full_vocab_kld(&[1.0, 4.0, 2.0], &[1.0, 4.0, 2.0]);
        assert!(kld < 1e-12);
        assert!(top1);
    }
}
