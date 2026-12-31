//! GGML quantization type descriptors and bit-exact pure-Rust CPU dequantization reference
//! implementations (`clade:RFC-176`, `clade:DES-602`).
//!
//! Covers the dominant Hugging Face GGUF quantization formats: `F32`, `F16`, `BF16`, `Q8_0`,
//! `Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, and `IQ4_XS`, strictly matching upstream llama.cpp block byte
//! layouts with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use half::{bf16, f16};

use crate::error::{BackendError, Result};

/// Non-linear 4-bit lookup table used by GGML `IQ4_NL` and `IQ4_XS` super-blocks.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// GGML tensor storage type tag encoded in GGUF v2/v3 tensor headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GgmlType {
    /// 32-bit IEEE float (`type_id = 0`, 4 B/elem).
    F32,
    /// 16-bit IEEE half (`type_id = 1`, 2 B/elem).
    F16,
    /// 4-bit symmetric block-32 (`type_id = 2`, 18 B / 32 elems).
    Q4_0,
    /// 4-bit affine block-32 (`type_id = 3`, 20 B / 32 elems).
    Q4_1,
    /// 5-bit symmetric block-32 (`type_id = 6`, 22 B / 32 elems).
    Q5_0,
    /// 5-bit affine block-32 (`type_id = 7`, 24 B / 32 elems).
    Q5_1,
    /// 8-bit symmetric block-32 (`type_id = 8`, 34 B / 32 elems).
    Q8_0,
    /// 8-bit affine block-32 (`type_id = 9`, 36 B / 32 elems).
    Q8_1,
    /// 2-bit K-quant super-block 256 (`type_id = 10`, 84 B / 256 elems).
    Q2K,
    /// 3-bit K-quant super-block 256 (`type_id = 11`, 110 B / 256 elems).
    Q3K,
    /// 4-bit K-quant super-block 256 (`type_id = 12`, 144 B / 256 elems).
    Q4K,
    /// 5-bit K-quant super-block 256 (`type_id = 13`, 176 B / 256 elems).
    Q5K,
    /// 6-bit K-quant super-block 256 (`type_id = 14`, 210 B / 256 elems).
    Q6K,
    /// 8-bit K-quant super-block 256 (`type_id = 15`, 292 B / 256 elems).
    Q8K,
    /// 4-bit non-linear lookup block-32 (`type_id = 20`, 18 B / 32 elems).
    Iq4Nl,
    /// 4-bit non-linear lookup super-block 256 (`type_id = 23`, 136 B / 256 elems).
    Iq4Xs,
    /// 16-bit Brain Float (`type_id = 30`, 2 B/elem).
    Bf16,
    /// Unrecognized or exotic GGML type ID preserved for header inspection.
    Unknown(u32),
}

impl GgmlType {
    /// Decodes a raw GGUF `ggml_type` integer ID.
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            20 => Self::Iq4Nl,
            23 => Self::Iq4Xs,
            30 => Self::Bf16,
            other => Self::Unknown(other),
        }
    }

    /// Encodes this type back to its canonical GGML integer ID.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq4Nl => 20,
            Self::Iq4Xs => 23,
            Self::Bf16 => 30,
            Self::Unknown(id) => id,
        }
    }

    /// Canonical short name for diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq4Xs => "IQ4_XS",
            Self::Bf16 => "BF16",
            Self::Unknown(_) => "UNKNOWN",
        }
    }

    /// Number of scalar elements per quantization block (`1` for unquantized float types), or
    /// `None` for [`Self::Unknown`].
    #[must_use]
    pub const fn block_size(self) -> Option<usize> {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => Some(1),
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::Iq4Nl => Some(32),
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K | Self::Iq4Xs => {
                Some(256)
            }
            Self::Unknown(_) => None,
        }
    }

    /// Exact byte size of one quantization block, or `None` for [`Self::Unknown`].
    #[must_use]
    pub const fn block_bytes(self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::Bf16 => Some(2),
            Self::Q4_0 | Self::Iq4Nl => Some(18),
            Self::Q4_1 => Some(20),
            Self::Q5_0 => Some(22),
            Self::Q5_1 => Some(24),
            Self::Q8_0 => Some(34),
            Self::Q8_1 => Some(36),
            Self::Q2K => Some(84),
            Self::Q3K => Some(110),
            Self::Q4K => Some(144),
            Self::Q5K => Some(176),
            Self::Q6K => Some(210),
            Self::Q8K => Some(292),
            Self::Iq4Xs => Some(136),
            Self::Unknown(_) => None,
        }
    }

    /// Returns `true` if `tensa-ops::SharedGgufOps` provides native fused GPU QMV/QMM/MoE kernels
    /// for this type.
    #[must_use]
    pub const fn has_fused_gpu_kernel(self) -> bool {
        matches!(
            self,
            Self::Q8_0
                | Self::Q4_0
                | Self::Q3K
                | Self::Q4K
                | Self::Q5K
                | Self::Q6K
                | Self::Iq4Nl
                | Self::Iq4Xs
        )
    }

    /// Computes exact byte size for `num_elements` (requiring `ne0 % block_size == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unknown type, misaligned inner dimension, or
    /// integer overflow.
    pub fn tensor_byte_len(self, ne0: u64, total_elements: u64) -> Result<u64> {
        let (Some(bs), Some(bb)) = (self.block_size(), self.block_bytes()) else {
            return Err(BackendError::InvalidArgs {
                kernel: "GgmlType::tensor_byte_len",
                reason: format!("unsupported GGML type id {}", self.as_u32()),
            });
        };
        let bs_u64 = bs as u64;
        if bs_u64 > 1 && !ne0.is_multiple_of(bs_u64) {
            return Err(BackendError::InvalidArgs {
                kernel: "GgmlType::tensor_byte_len",
                reason: format!(
                    "innermost dim ne0={ne0} is not a multiple of {} block size {bs}",
                    self.name()
                ),
            });
        }
        let blocks = total_elements / bs_u64;
        blocks
            .checked_mul(bb as u64)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "GgmlType::tensor_byte_len",
                reason: format!(
                    "tensor byte length overflow for {} elements of {}",
                    total_elements,
                    self.name()
                ),
            })
    }
}

/// Decodes one `Q8_0` block (34 bytes: `f16 d` + `32 x i8`) into 32 `f32` values.
#[inline]
pub fn dequantize_q8_0_block(block: &[u8; 34], out: &mut [f32; 32]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    for (dst, &q) in out.iter_mut().zip(&block[2..34]) {
        *dst = d * f32::from(q as i8);
    }
}

/// Decodes one `Q4_0` block (18 bytes: `f16 d` + `16 x u8`) into 32 `f32` values.
///
/// Matches llama.cpp layout: low nibble `qs[j] & 0x0F` populates `out[j]`, high nibble `qs[j] >> 4`
/// populates `out[j + 16]`, centered by `-8`.
#[inline]
pub fn dequantize_q4_0_block(block: &[u8; 18], out: &mut [f32; 32]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    for j in 0..16 {
        let byte = block[2 + j];
        let lo = i32::from(byte & 0x0F) - 8;
        let hi = i32::from(byte >> 4) - 8;
        out[j] = d * (lo as f32);
        out[j + 16] = d * (hi as f32);
    }
}

/// Decodes one `Q4_1` block (20 bytes: `f16 d` + `f16 m` + `16 x u8`) into 32 `f32` values.
#[inline]
pub fn dequantize_q4_1_block(block: &[u8; 20], out: &mut [f32; 32]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let m = f16::from_le_bytes([block[2], block[3]]).to_f32();
    for j in 0..16 {
        let byte = block[4 + j];
        out[j] = d * f32::from(byte & 0x0F) + m;
        out[j + 16] = d * f32::from(byte >> 4) + m;
    }
}

/// Unpacks 6-bit `(scale, min)` pair `j` (`0..8`) from the 12-byte `Q4_K` `scales` field.
#[inline]
#[must_use]
pub const fn unpack_q4_k_scale_min(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

/// Decodes one `Q4_K` super-block (144 bytes) into 256 `f32` values.
#[inline]
pub fn dequantize_q4_k_block(block: &[u8; 144], out: &mut [f32; 256]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
    let scales: [u8; 12] = [
        block[4], block[5], block[6], block[7], block[8], block[9], block[10], block[11],
        block[12], block[13], block[14], block[15],
    ];
    let qs = &block[16..144];

    for chunk in 0..4 {
        let is = chunk * 2;
        let (sc0, mn0) = unpack_q4_k_scale_min(is, &scales);
        let (sc1, mn1) = unpack_q4_k_scale_min(is + 1, &scales);
        let d1 = d * f32::from(sc0);
        let m1 = dmin * f32::from(mn0);
        let d2 = d * f32::from(sc1);
        let m2 = dmin * f32::from(mn1);
        let q_off = chunk * 32;
        let out_off = chunk * 64;
        for l in 0..32 {
            let b = qs[q_off + l];
            out[out_off + l] = d1 * f32::from(b & 0x0F) - m1;
            out[out_off + 32 + l] = d2 * f32::from(b >> 4) - m2;
        }
    }
}

/// Decodes one `Q6_K` super-block (210 bytes) into 256 `f32` values.
#[inline]
pub fn dequantize_q6_k_block(block: &[u8; 210], out: &mut [f32; 256]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16::from_le_bytes([block[208], block[209]]).to_f32();

    for half_idx in 0..2 {
        let out_base = half_idx * 128;
        let ql_off = half_idx * 64;
        let qh_off = half_idx * 32;
        let sc_off = half_idx * 8;
        for l in 0..32 {
            let is = l / 16;
            let qh_b = qh[qh_off + l];
            let ql_lo = ql[ql_off + l];
            let ql_hi = ql[ql_off + 32 + l];
            let q1 = i32::from((ql_lo & 0x0F) | ((qh_b & 3) << 4)) - 32;
            let q2 = i32::from((ql_hi & 0x0F) | (((qh_b >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) - 32;

            out[out_base + l] = d * f32::from(scales[sc_off + is] as i8) * (q1 as f32);
            out[out_base + l + 32] = d * f32::from(scales[sc_off + is + 2] as i8) * (q2 as f32);
            out[out_base + l + 64] = d * f32::from(scales[sc_off + is + 4] as i8) * (q3 as f32);
            out[out_base + l + 96] = d * f32::from(scales[sc_off + is + 6] as i8) * (q4 as f32);
        }
    }
}

/// Decodes one `IQ4_NL` block (18 bytes: `f16 d` + `16 x u8`) into 32 `f32` values using the
/// 16-entry non-linear [`KVALUES_IQ4NL`] lookup table.
#[inline]
pub fn dequantize_iq4_nl_block(block: &[u8; 18], out: &mut [f32; 32]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    for j in 0..16 {
        let b = block[2 + j];
        out[j] = d * f32::from(KVALUES_IQ4NL[(b & 0x0F) as usize]);
        out[j + 16] = d * f32::from(KVALUES_IQ4NL[(b >> 4) as usize]);
    }
}

/// Decodes one `Q5_K` super-block (176 bytes: `f16 d` + `f16 dmin` + `12B scales` + `32B qh` +
/// `128B qs`) into 256 `f32` values, matching llama.cpp `dequantize_row_q5_K` bit-for-bit.
#[inline]
pub fn dequantize_q5_k_block(block: &[u8; 176], out: &mut [f32; 256]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
    let scales: [u8; 12] = [
        block[4], block[5], block[6], block[7], block[8], block[9], block[10], block[11],
        block[12], block[13], block[14], block[15],
    ];
    let qh = &block[16..48];
    let qs = &block[48..176];

    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for chunk in 0..4 {
        let is = chunk * 2;
        let (sc0, mn0) = unpack_q4_k_scale_min(is, &scales);
        let (sc1, mn1) = unpack_q4_k_scale_min(is + 1, &scales);
        let d1 = d * f32::from(sc0);
        let m1 = dmin * f32::from(mn0);
        let d2 = d * f32::from(sc1);
        let m2 = dmin * f32::from(mn1);
        let q_off = chunk * 32;
        let out_off = chunk * 64;
        for l in 0..32 {
            let b = qs[q_off + l];
            let hi0: u8 = if (qh[l] & u1) != 0 { 16 } else { 0 };
            let hi1: u8 = if (qh[l] & u2) != 0 { 16 } else { 0 };
            out[out_off + l] = d1 * f32::from((b & 0x0F) + hi0) - m1;
            out[out_off + 32 + l] = d2 * f32::from((b >> 4) + hi1) - m2;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Unpacks the 16 6-bit unsigned scales (`0..64`, bias `-32`) from a `Q3_K` 12-byte `scales`
/// array, matching llama.cpp `dequantize_row_q3_K`.
#[inline]
#[must_use]
pub const fn unpack_q3_k_scales(raw: &[u8; 12]) -> [u8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let a0 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let a1 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let tmp = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);

    let w0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
    let w1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let w2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    let w3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);

    let b0 = w0.to_le_bytes();
    let b1 = w1.to_le_bytes();
    let b2 = w2.to_le_bytes();
    let b3 = w3.to_le_bytes();
    [
        b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3], b2[0], b2[1], b2[2], b2[3], b3[0],
        b3[1], b3[2], b3[3],
    ]
}

/// Decodes one `Q3_K` super-block (110 bytes: `32B hmask` + `64B qs` + `12B scales` + `f16 d`)
/// into 256 `f32` values, matching llama.cpp `dequantize_row_q3_K` bit-for-bit.
#[inline]
pub fn dequantize_q3_k_block(block: &[u8; 110], out: &mut [f32; 256]) {
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let scales_raw: [u8; 12] = [
        block[96], block[97], block[98], block[99], block[100], block[101], block[102], block[103],
        block[104], block[105], block[106], block[107],
    ];
    let d = f16::from_le_bytes([block[108], block[109]]).to_f32();
    let scales = unpack_q3_k_scales(&scales_raw);

    let mut m: u8 = 1;
    let mut is = 0_usize;
    for half_idx in 0..2 {
        let q = &qs[half_idx * 32..(half_idx + 1) * 32];
        let out_base = half_idx * 128;
        for j in 0..4 {
            let shift = j * 2;
            let dl0 = d * ((i32::from(scales[is]) - 32) as f32);
            is += 1;
            for l in 0..16 {
                let qv = i32::from((q[l] >> shift) & 3) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                out[out_base + j * 32 + l] = dl0 * (qv as f32);
            }
            let dl1 = d * ((i32::from(scales[is]) - 32) as f32);
            is += 1;
            for l in 16..32 {
                let qv = i32::from((q[l] >> shift) & 3) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                out[out_base + j * 32 + l] = dl1 * (qv as f32);
            }
            m <<= 1;
        }
    }
}

/// Decodes one `IQ4_XS` super-block (136 bytes) into 256 `f32` values.
#[inline]
pub fn dequantize_iq4_xs_block(block: &[u8; 136], out: &mut [f32; 256]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];

    for ib in 0..8 {
        let lo = (scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F;
        let hi = ((scales_h >> (2 * ib)) & 3) as u8;
        let ls = i32::from(lo | (hi << 4));
        let dl = d * ((ls - 32) as f32);
        let q_off = ib * 16;
        let out_off = ib * 32;
        for j in 0..16 {
            let b = qs[q_off + j];
            out[out_off + j] = dl * f32::from(KVALUES_IQ4NL[(b & 0x0F) as usize]);
            out[out_off + 16 + j] = dl * f32::from(KVALUES_IQ4NL[(b >> 4) as usize]);
        }
    }
}

/// Dequantizes a raw GGML byte slice into `num_elements` `f32` values.
///
/// Supports `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, and `IQ4_XS`.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on unsupported [`GgmlType`], misaligned element count, or
/// byte length mismatch.
pub fn dequantize_gguf_bytes_to_f32(
    ggml_type: GgmlType,
    raw: &[u8],
    num_elements: usize,
) -> Result<Vec<f32>> {
    const K: &str = "dequantize_gguf_bytes_to_f32";
    let (Some(bs), Some(bb)) = (ggml_type.block_size(), ggml_type.block_bytes()) else {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("unsupported GGML type {}", ggml_type.as_u32()),
        });
    };
    if bs > 1 && !num_elements.is_multiple_of(bs) {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "num_elements={num_elements} is not a multiple of {} block_size={bs}",
                ggml_type.name()
            ),
        });
    }
    let num_blocks = num_elements / bs;
    let expected_bytes = num_blocks
        .checked_mul(bb)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "expected byte length overflow".to_owned(),
        })?;
    if raw.len() != expected_bytes {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "{} byte length {} != expected {} ({num_elements} elements)",
                ggml_type.name(),
                raw.len(),
                expected_bytes
            ),
        });
    }

    let mut out = vec![0.0_f32; num_elements];
    match ggml_type {
        GgmlType::F32 => {
            for (dst, src) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*src);
            }
        }
        GgmlType::F16 => {
            for (dst, src) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = f16::from_le_bytes(*src).to_f32();
            }
        }
        GgmlType::Bf16 => {
            for (dst, src) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = bf16::from_le_bytes(*src).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            for (dst, blk) in out
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<34>().0)
            {
                dequantize_q8_0_block(blk, dst);
            }
        }
        GgmlType::Q4_0 => {
            for (dst, blk) in out
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<18>().0)
            {
                dequantize_q4_0_block(blk, dst);
            }
        }
        GgmlType::Q4_1 => {
            for (dst, blk) in out
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<20>().0)
            {
                dequantize_q4_1_block(blk, dst);
            }
        }
        GgmlType::Q3K => {
            for (dst, blk) in out
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<110>().0)
            {
                dequantize_q3_k_block(blk, dst);
            }
        }
        GgmlType::Q4K => {
            for (dst, blk) in out
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<144>().0)
            {
                dequantize_q4_k_block(blk, dst);
            }
        }
        GgmlType::Q5K => {
            for (dst, blk) in out
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<176>().0)
            {
                dequantize_q5_k_block(blk, dst);
            }
        }
        GgmlType::Q6K => {
            for (dst, blk) in out
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<210>().0)
            {
                dequantize_q6_k_block(blk, dst);
            }
        }
        GgmlType::Iq4Nl => {
            for (dst, blk) in out
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<18>().0)
            {
                dequantize_iq4_nl_block(blk, dst);
            }
        }
        GgmlType::Iq4Xs => {
            for (dst, blk) in out
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<136>().0)
            {
                dequantize_iq4_xs_block(blk, dst);
            }
        }
        other => {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("CPU dequantization not implemented for {}", other.name()),
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_dequantize_q8_0_and_q4_0_exact_values() {
        let mut blk8 = [0_u8; 34];
        blk8[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for i in 0..32 {
            blk8[2 + i] = ((i as i8) - 16) as u8;
        }
        let mut out8 = [0.0_f32; 32];
        dequantize_q8_0_block(&blk8, &mut out8);
        for (i, &v) in out8.iter().enumerate() {
            let expected = 0.5 * ((i as i32 - 16) as f32);
            assert!(
                (v - expected).abs() < 1e-6,
                "idx={i} got={v} exp={expected}"
            );
        }

        let mut blk4 = [0_u8; 18];
        blk4[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        for j in 0..16 {
            let lo = (j as u8) & 0x0F;
            let hi = (15 - j as u8) & 0x0F;
            blk4[2 + j] = lo | (hi << 4);
        }
        let mut out4 = [0.0_f32; 32];
        dequantize_q4_0_block(&blk4, &mut out4);
        for j in 0..16 {
            assert!((out4[j] - 0.25 * (j as f32 - 8.0)).abs() < 1e-6);
            assert!((out4[j + 16] - 0.25 * ((15 - j) as f32 - 8.0)).abs() < 1e-6);
        }
    }

    #[test]
    fn test_should_dequantize_q4_k_q6_k_and_iq4_xs_exact_bit_layouts() {
        // Q4_K: d=1.0, dmin=0.5, scale[0]=3, min[0]=2, scale[4]=17 (lo=1, hi=1), min[4]=34 (lo=2,
        // hi=2)
        let mut q4k = [0_u8; 144];
        q4k[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q4k[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q4k[4] = 3 | (1 << 6); // sc[0]=3, high bits of sc[4]=1
        q4k[8] = 2 | (2 << 6); // mn[0]=2, high bits of mn[4]=2
        q4k[12] = 1 | (2 << 4); // sc[4] lo=1 -> 17, mn[4] lo=2 -> 34
        q4k[16] = 5 | (7 << 4); // chunk 0 l=0: lo=5, hi=7
        q4k[16 + 64] = 2 | (4 << 4); // chunk 2 l=0: sub-block 4 lo=2
        let mut out4k = [0.0_f32; 256];
        dequantize_q4_k_block(&q4k, &mut out4k);
        // sub-block 0: d1=1*3=3, m1=0.5*2=1 -> 3*5 - 1 = 14
        assert!((out4k[0] - 14.0).abs() < 1e-5, "got {}", out4k[0]);
        // sub-block 4: sc=17, mn=34 -> d1=17, m1=17 -> 17*2 - 17 = 17
        assert!((out4k[128] - 17.0).abs() < 1e-5, "got {}", out4k[128]);

        // Q6_K: d=0.5, scales[0]=2, scales[2]=-3, ql[0]=0xA5 (lo=5, hi=10), ql[32]=0x31 (lo=1,
        // hi=3), qh[0] = (1) | (2<<2) | (3<<4) | (0<<6)
        let mut q6k = [0_u8; 210];
        q6k[0] = 0xA5;
        q6k[32] = 0x31;
        q6k[128] = 1 | (2 << 2) | (3 << 4);
        q6k[192] = 2_i8 as u8;
        q6k[194] = (-3_i8) as u8;
        q6k[196] = 4_i8 as u8;
        q6k[198] = (-1_i8) as u8;
        q6k[208..210].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        let mut out6k = [0.0_f32; 256];
        dequantize_q6_k_block(&q6k, &mut out6k);
        // q1 = (5 | (1<<4)) - 32 = 21 - 32 = -11 -> 0.5 * 2 * (-11) = -11
        assert!((out6k[0] - (-11.0)).abs() < 1e-5, "got {}", out6k[0]);
        // q2 = (1 | (2<<4)) - 32 = 33 - 32 = +1 -> 0.5 * (-3) * 1 = -1.5
        assert!((out6k[32] - (-1.5)).abs() < 1e-5, "got {}", out6k[32]);
        // q3 = (10 | (3<<4)) - 32 = 58 - 32 = 26 -> 0.5 * 4 * 26 = 52
        assert!((out6k[64] - 52.0).abs() < 1e-5, "got {}", out6k[64]);
        // q4 = (3 | (0<<4)) - 32 = -29 -> 0.5 * (-1) * (-29) = 14.5
        assert!((out6k[96] - 14.5).abs() < 1e-5, "got {}", out6k[96]);

        // IQ4_XS: d=0.25, ib=0 ls=34 (lo=2, hi=2 => 2 | 32 = 34 => dl = 0.25 * 2 = 0.5)
        let mut iq4 = [0_u8; 136];
        iq4[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        iq4[2..4].copy_from_slice(&2_u16.to_le_bytes()); // hi for ib=0 is 2
        iq4[4] = 2; // lo for ib=0 is 2 -> ls=34
        iq4[8] = 8 | (15 << 4); // j=0: lo=8 -> KVALUES[8]=1, hi=15 -> KVALUES[15]=113
        let mut out_iq4 = [0.0_f32; 256];
        dequantize_iq4_xs_block(&iq4, &mut out_iq4);
        assert!((out_iq4[0] - 0.5).abs() < 1e-5, "got {}", out_iq4[0]);
        assert!((out_iq4[16] - 56.5).abs() < 1e-5, "got {}", out_iq4[16]);
    }

    #[test]
    fn test_should_dequantize_q5_k_q3_k_and_iq4_nl_exact_bit_layouts() {
        // IQ4_NL: d=0.5, j=0 byte = 0xF8 (lo=8 -> +1, hi=15 -> +113)
        let mut iq4nl = [0_u8; 18];
        iq4nl[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        iq4nl[2] = 8 | (15 << 4);
        let mut out_nl = [0.0_f32; 32];
        dequantize_iq4_nl_block(&iq4nl, &mut out_nl);
        assert!((out_nl[0] - 0.5).abs() < 1e-5, "got {}", out_nl[0]);
        assert!((out_nl[16] - 56.5).abs() < 1e-5, "got {}", out_nl[16]);

        // Q5_K: d=1.0, dmin=0.5, sc[0]=2, mn[0]=4, sc[1]=3, mn[1]=2
        // chunk 0 l=0: qs[0] = 5 | (7 << 4), qh[0] = 1 (bit0=1 -> lo+16=21, bit1=0 -> hi=7)
        let mut q5k = [0_u8; 176];
        q5k[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q5k[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q5k[4] = 2; // sc[0] = 2
        q5k[5] = 3; // sc[1] = 3
        q5k[8] = 4; // mn[0] = 4 -> m1 = 2.0
        q5k[9] = 2; // mn[1] = 2 -> m2 = 1.0
        q5k[16] = 1; // qh[0]: u1(bit0)=1, u2(bit1)=0
        q5k[48] = 5 | (7 << 4); // qs[0]: lo=5, hi=7
        let mut out5k = [0.0_f32; 256];
        dequantize_q5_k_block(&q5k, &mut out5k);
        // out[0] = 2.0 * (5 + 16) - 2.0 = 40.0
        assert!((out5k[0] - 40.0).abs() < 1e-5, "got {}", out5k[0]);
        // out[32] = 3.0 * (7 + 0) - 1.0 = 20.0
        assert!((out5k[32] - 20.0).abs() < 1e-5, "got {}", out5k[32]);

        // Q3_K: d=0.5, scale[0] = 34 (lo=2, hi=2 => 2 | 32 = 34 => dl0 = 0.5 * 2 = 1.0),
        // scale[1] = 30 (lo=14, hi=1 => 14 | 16 = 30 => dl1 = 0.5 * -2 = -1.0)
        // hmask[0] = 1 (bit0=1 -> no -4), hmask[16] = 0 (bit0=0 -> -4)
        // qs[0] = 2 (shift 0 => 2), qs[16] = 1 (shift 0 => 1 - 4 = -3)
        let mut q3k = [0_u8; 110];
        q3k[0] = 1; // hmask[0] bit0 = 1
        q3k[32] = 2; // qs[0] = 2
        q3k[32 + 16] = 1; // qs[16] = 1
        q3k[96] = 2; // raw[0] lo = 2 for scale[0]
        q3k[97] = 14; // raw[1] lo = 14 for scale[1]
        q3k[104] = 2; // tmp byte 0 bits[1:0] = 2 -> scale[0] hi = 2 => 34
        q3k[105] = 1; // tmp byte 1 bits[1:0] = 1 -> scale[1] hi = 1 => 30
        q3k[108..110].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        let mut out3k = [0.0_f32; 256];
        dequantize_q3_k_block(&q3k, &mut out3k);
        assert!((out3k[0] - 2.0).abs() < 1e-5, "got {}", out3k[0]);
        assert!((out3k[16] - 3.0).abs() < 1e-5, "got {}", out3k[16]);
    }
}
