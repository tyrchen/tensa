//! Zero-new-kernel 4-bit AWQ and GPTQ weight repackers converting Hugging Face AWQ / GPTQ
//! checkpoints directly into Tensa's native MLX-affine [`QuantWeight<B>`] or CUDA SM80+ Tensor
//! Core [`SharedLinearWeight<B>`] (Marlin) layouts (`clade:RFC-176`, `clade:DES-602`).
//!
//! Because 4-bit group affine quantization `w = (q - zero) * scale` is algebraically identical to
//! `w = q * scale + bias` with `bias = -zero * scale`, repacking once at load time reuses 100% of
//! `tensa-ops`'s tuned Metal 4 NAX and CUDA Marlin kernels with zero duplicated shaders.
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{Backend, BackendError, QuantWeight, Result};

use crate::linear_weight::SharedLinearWeight;

/// Standard AWQ GEMM/GEMV nibble interleaving order within each packed `u32` word.
const AWQ_ORDER_MAP: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

/// Zero-point encoding convention used by GPTQ checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GptqZeroOffset {
    /// Classic AutoGPTQ / GPTQ v1 format storing `qzeros = zero - 1` (adds `+1` on unpack).
    #[default]
    PlusOne,
    /// GPTQModel / GPTQ v2 symmetric-zero format storing `qzeros = zero` directly.
    Zero,
}

/// Host-side borrowed view of an AWQ 4-bit quantized linear projection (`[out_dim, in_dim]`).
///
/// Matches Hugging Face `AutoAWQ` GEMM layout:
/// - `qweight`: `[in_dim, out_dim / 8]` packed `u32` with interleaved order `[0,2,4,6,1,3,5,7]`
/// - `qzeros`: `[in_dim / group_size, out_dim / 8]` packed `u32` with the same interleaved order
/// - `scales`: `[in_dim / group_size, out_dim]` `f32` per-group scales
#[derive(Debug, Clone, Copy)]
pub struct AwqPackedRef<'a> {
    /// Packed 4-bit weights `[in_dim, out_dim / 8]`.
    pub qweight: &'a [u32],
    /// Packed 4-bit zero points `[in_dim / group_size, out_dim / 8]`.
    pub qzeros: &'a [u32],
    /// Per-group scales `[in_dim / group_size, out_dim]`.
    pub scales: &'a [f32],
    /// Output dimension `N` (must be divisible by `8`).
    pub out_dim: usize,
    /// Input dimension `K` (must be divisible by `group_size`).
    pub in_dim: usize,
    /// Quantization group size (`32`, `64`, or `128`).
    pub group_size: usize,
}

/// Host-side borrowed view of a GPTQ 4-bit quantized linear projection (`[out_dim, in_dim]`).
///
/// Matches Hugging Face `AutoGPTQ` / `GPTQModel` layout:
/// - `qweight`: `[in_dim / 8, out_dim]` packed `u32` along `K` (consecutive nibbles)
/// - `qzeros`: `[in_dim / group_size, out_dim / 8]` packed `u32` along `N` (consecutive nibbles)
/// - `scales`: `[in_dim / group_size, out_dim]` `f32` per-group scales
/// - `g_idx`: optional `[in_dim]` group index per input channel (for `desc_act` checkpoints)
#[derive(Debug, Clone, Copy)]
pub struct GptqPackedRef<'a> {
    /// Packed 4-bit weights `[in_dim / 8, out_dim]`.
    pub qweight: &'a [u32],
    /// Packed 4-bit zero points `[in_dim / group_size, out_dim / 8]`.
    pub qzeros: &'a [u32],
    /// Per-group scales `[in_dim / group_size, out_dim]`.
    pub scales: &'a [f32],
    /// Optional per-input-channel group index `[in_dim]` (for `desc_act = true` models).
    pub g_idx: Option<&'a [i32]>,
    /// Output dimension `N` (must be divisible by `8`).
    pub out_dim: usize,
    /// Input dimension `K` (must be divisible by `group_size`).
    pub in_dim: usize,
    /// Quantization group size (`32`, `64`, or `128`).
    pub group_size: usize,
    /// Zero-point offset convention (`PlusOne` for v1, `Zero` for v2).
    pub zero_offset: GptqZeroOffset,
}

/// Repacked row-major MLX-compatible 4-bit affine buffers ready for GPU upload or Marlin tile
/// repacking.
#[derive(Debug, Clone)]
pub struct RepackedAffine4 {
    /// Packed `u32` words `[out_dim, in_dim / 8]` (8 consecutive `K` nibbles per word).
    pub w_q: Vec<u32>,
    /// Per-group BF16 scales `[out_dim, in_dim / group_size]` as raw little-endian `u16` bits.
    pub scales_bf16: Vec<u16>,
    /// Per-group BF16 biases `[out_dim, in_dim / group_size]` (`-zero * scale`) as raw `u16` bits.
    pub biases_bf16: Vec<u16>,
    /// Output dimension `N`.
    pub out_dim: usize,
    /// Input dimension `K`.
    pub in_dim: usize,
    /// Quantization group size (`32`, `64`, or `128`).
    pub group_size: u32,
}

impl RepackedAffine4 {
    /// Uploads this repacked weight as a row-major MLX-affine [`QuantWeight<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on dimension overflow or GPU upload failure.
    pub fn into_quant_weight<B: Backend>(self, dev: &B) -> Result<QuantWeight<B>> {
        const K: &str = "RepackedAffine4::into_quant_weight";
        let out_u32 = u32::try_from(self.out_dim).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("out_dim={} exceeds u32::MAX", self.out_dim),
        })?;
        let in_u32 = u32::try_from(self.in_dim).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("in_dim={} exceeds u32::MAX", self.in_dim),
        })?;
        Ok(QuantWeight {
            w_q: dev.device_buffer_from_slice(&self.w_q)?,
            scales: dev.device_buffer_from_slice(&self.scales_bf16)?,
            biases: dev.device_buffer_from_slice(&self.biases_bf16)?,
            out_dim: out_u32,
            in_dim: in_u32,
            bits: 4,
            group_size: self.group_size,
        })
    }

    /// Uploads this repacked weight as a [`SharedLinearWeight<B>`], automatically repacking into
    /// SM80+ Marlin Tensor Core tiles on CUDA when `allow_marlin` is `true`.
    ///
    /// # Errors
    ///
    /// Propagates repacking or GPU upload errors.
    pub fn into_shared_linear_weight<B: Backend>(
        self,
        dev: &B,
        allow_marlin: bool,
    ) -> Result<SharedLinearWeight<B>> {
        let mut w_bytes = Vec::with_capacity(self.w_q.len() * 4);
        for w in self.w_q {
            w_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let mut s_bytes = Vec::with_capacity(self.scales_bf16.len() * 2);
        for s in self.scales_bf16 {
            s_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let mut b_bytes = Vec::with_capacity(self.biases_bf16.len() * 2);
        for b in self.biases_bf16 {
            b_bytes.extend_from_slice(&b.to_le_bytes());
        }
        SharedLinearWeight::from_mlx_quant_bf16_bytes(
            dev,
            &w_bytes,
            &s_bytes,
            &b_bytes,
            self.out_dim,
            self.in_dim,
            4,
            self.group_size,
            allow_marlin,
        )
    }
}

fn validate_group_dims(
    kernel: &'static str,
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
) -> Result<usize> {
    if !matches!(group_size, 32 | 64 | 128) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("unsupported group_size={group_size} (expected 32, 64, or 128)"),
        });
    }
    if out_dim == 0 || in_dim == 0 {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("dimensions must be > 0 (got {out_dim}x{in_dim})"),
        });
    }
    if !out_dim.is_multiple_of(8) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("out_dim={out_dim} must be a multiple of 8"),
        });
    }
    if !in_dim.is_multiple_of(group_size) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("in_dim={in_dim} must be a multiple of group_size={group_size}"),
        });
    }
    Ok(in_dim / group_size)
}

/// Converts an AWQ 4-bit packed linear projection into row-major MLX-compatible 4-bit affine
/// buffers (`w = q * scale + (-zero * scale)`).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on unsupported `group_size`, misaligned dimensions, or
/// slice length mismatches.
pub fn repack_awq_to_affine4(src: &AwqPackedRef<'_>) -> Result<RepackedAffine4> {
    const K: &str = "repack_awq_to_affine4";
    let num_groups = validate_group_dims(K, src.out_dim, src.in_dim, src.group_size)?;
    let n_words = src.out_dim / 8;
    let k_words = src.in_dim / 8;

    let expected_qw = src.in_dim.saturating_mul(n_words);
    let expected_qz = num_groups.saturating_mul(n_words);
    let expected_sc = num_groups.saturating_mul(src.out_dim);
    if src.qweight.len() != expected_qw
        || src.qzeros.len() != expected_qz
        || src.scales.len() != expected_sc
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "buffer length mismatch: qweight={} (exp {}), qzeros={} (exp {}), scales={} (exp \
                 {})",
                src.qweight.len(),
                expected_qw,
                src.qzeros.len(),
                expected_qz,
                src.scales.len(),
                expected_sc
            ),
        });
    }

    let mut w_q = vec![0_u32; src.out_dim * k_words];
    for k in 0..src.in_dim {
        let kw = k / 8;
        let shift = (k % 8) * 4;
        let row_qw = &src.qweight[k * n_words..(k + 1) * n_words];
        for (nw, &packed) in row_qw.iter().enumerate() {
            let n_base = nw * 8;
            for (slot, &col_off) in AWQ_ORDER_MAP.iter().enumerate() {
                let nib = (packed >> (slot * 4)) & 0x0F;
                let n = n_base + col_off;
                w_q[n * k_words + kw] |= nib << shift;
            }
        }
    }

    let mut scales_bf16 = vec![0_u16; src.out_dim * num_groups];
    let mut biases_bf16 = vec![0_u16; src.out_dim * num_groups];
    for g in 0..num_groups {
        let row_qz = &src.qzeros[g * n_words..(g + 1) * n_words];
        let row_sc = &src.scales[g * src.out_dim..(g + 1) * src.out_dim];
        for (nw, &packed_z) in row_qz.iter().enumerate() {
            let n_base = nw * 8;
            for (slot, &col_off) in AWQ_ORDER_MAP.iter().enumerate() {
                let z = ((packed_z >> (slot * 4)) & 0x0F) as f32;
                let n = n_base + col_off;
                let s = row_sc[n];
                let b = -z * s;
                scales_bf16[n * num_groups + g] = bf16::from_f32(s).to_bits();
                biases_bf16[n * num_groups + g] = bf16::from_f32(b).to_bits();
            }
        }
    }

    Ok(RepackedAffine4 {
        w_q,
        scales_bf16,
        biases_bf16,
        out_dim: src.out_dim,
        in_dim: src.in_dim,
        group_size: src.group_size as u32,
    })
}

/// Converts a GPTQ 4-bit packed linear projection into row-major MLX-compatible 4-bit affine
/// buffers.
///
/// Supports both sequential group assignments (exact lossless repack) and arbitrary `desc_act`
/// `g_idx` permutations (dequantizes each row's per-channel group assignment and re-quantizes into
/// contiguous groups of `group_size` so downstream hardware GEMM/Marlin stays contiguous).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on unsupported `group_size`, misaligned dimensions,
/// out-of-range `g_idx`, or slice length mismatches.
pub fn repack_gptq_to_affine4(src: &GptqPackedRef<'_>) -> Result<RepackedAffine4> {
    const K: &str = "repack_gptq_to_affine4";
    let num_groups = validate_group_dims(K, src.out_dim, src.in_dim, src.group_size)?;
    let k_words = src.in_dim / 8;
    let n_words = src.out_dim / 8;

    let expected_qw = k_words.saturating_mul(src.out_dim);
    let expected_qz = num_groups.saturating_mul(n_words);
    let expected_sc = num_groups.saturating_mul(src.out_dim);
    if src.qweight.len() != expected_qw
        || src.qzeros.len() != expected_qz
        || src.scales.len() != expected_sc
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "buffer length mismatch: qweight={} (exp {}), qzeros={} (exp {}), scales={} (exp \
                 {})",
                src.qweight.len(),
                expected_qw,
                src.qzeros.len(),
                expected_qz,
                src.scales.len(),
                expected_sc
            ),
        });
    }

    let z_add: u32 = match src.zero_offset {
        GptqZeroOffset::PlusOne => 1,
        GptqZeroOffset::Zero => 0,
    };

    let is_sequential = match src.g_idx {
        None => true,
        Some(gidx) => {
            if gidx.len() != src.in_dim {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("g_idx len {} != in_dim {}", gidx.len(), src.in_dim),
                });
            }
            for (k, &g) in gidx.iter().enumerate() {
                if g < 0 || (g as usize) >= num_groups {
                    return Err(BackendError::InvalidArgs {
                        kernel: K,
                        reason: format!("g_idx[{k}]={g} out of range 0..{num_groups}"),
                    });
                }
            }
            gidx.iter()
                .enumerate()
                .all(|(k, &g)| (g as usize) == k / src.group_size)
        }
    };

    if is_sequential {
        // Exact lossless transpose of [K/8, N] -> [N, K/8] (nibbles already ordered along K!)
        let mut w_q = vec![0_u32; src.out_dim * k_words];
        for kw in 0..k_words {
            let row_qw = &src.qweight[kw * src.out_dim..(kw + 1) * src.out_dim];
            for (n, &packed) in row_qw.iter().enumerate() {
                w_q[n * k_words + kw] = packed;
            }
        }
        let mut scales_bf16 = vec![0_u16; src.out_dim * num_groups];
        let mut biases_bf16 = vec![0_u16; src.out_dim * num_groups];
        for g in 0..num_groups {
            let row_qz = &src.qzeros[g * n_words..(g + 1) * n_words];
            let row_sc = &src.scales[g * src.out_dim..(g + 1) * src.out_dim];
            for (nw, &packed_z) in row_qz.iter().enumerate() {
                let n_base = nw * 8;
                for slot in 0..8 {
                    let z = (((packed_z >> (slot * 4)) & 0x0F) + z_add) as f32;
                    let n = n_base + slot;
                    let s = row_sc[n];
                    let b = -z * s;
                    scales_bf16[n * num_groups + g] = bf16::from_f32(s).to_bits();
                    biases_bf16[n * num_groups + g] = bf16::from_f32(b).to_bits();
                }
            }
        }
        return Ok(RepackedAffine4 {
            w_q,
            scales_bf16,
            biases_bf16,
            out_dim: src.out_dim,
            in_dim: src.in_dim,
            group_size: src.group_size as u32,
        });
    }

    // Non-sequential desc_act g_idx: reconstruct exact FP32 matrix per row and re-quantize into
    // contiguous MLX affine 4-bit groups so hardware kernels stay contiguous.
    let gidx = src.g_idx.ok_or_else(|| BackendError::InvalidArgs {
        kernel: K,
        reason: "internal error: missing g_idx on non-sequential path".to_owned(),
    })?;
    let mut zeros_gn = vec![0.0_f32; num_groups * src.out_dim];
    for g in 0..num_groups {
        let row_qz = &src.qzeros[g * n_words..(g + 1) * n_words];
        for (nw, &packed_z) in row_qz.iter().enumerate() {
            let n_base = nw * 8;
            for slot in 0..8 {
                let z = (((packed_z >> (slot * 4)) & 0x0F) + z_add) as f32;
                zeros_gn[g * src.out_dim + n_base + slot] = z;
            }
        }
    }

    let mut bf16_bytes = Vec::with_capacity(src.out_dim * src.in_dim * 2);
    for n in 0..src.out_dim {
        for (k, &g_val) in gidx.iter().enumerate().take(src.in_dim) {
            let kw = k / 8;
            let shift = (k % 8) * 4;
            let q = ((src.qweight[kw * src.out_dim + n] >> shift) & 0x0F) as f32;
            let g = g_val as usize;
            let s = src.scales[g * src.out_dim + n];
            let z = zeros_gn[g * src.out_dim + n];
            let w = (q - z) * s;
            bf16_bytes.extend_from_slice(&bf16::from_f32(w).to_le_bytes());
        }
    }
    let (w_q_bytes, scales, biases) = tensa_core::quantize_bf16_mlx_affine(
        &bf16_bytes,
        src.out_dim,
        src.in_dim,
        4,
        src.group_size as u32,
    )?;
    let w_q: Vec<u32> = w_q_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    Ok(RepackedAffine4 {
        w_q,
        scales_bf16: scales.into_iter().map(bf16::to_bits).collect(),
        biases_bf16: biases.into_iter().map(bf16::to_bits).collect(),
        out_dim: src.out_dim,
        in_dim: src.in_dim,
        group_size: src.group_size as u32,
    })
}

#[cfg(test)]
mod tests {
    use tensa_core::dequantize_mlx_affine_f32;

    use super::*;

    fn u32s_to_le_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_should_repack_awq_interleaved_nibbles_losslessly_to_mlx_affine() {
        let (out_dim, in_dim, group_size) = (16, 64, 32);
        let num_groups = in_dim / group_size;
        let n_words = out_dim / 8;

        let mut expected_f32 = vec![0.0_f32; out_dim * in_dim];
        let mut qweight = vec![0_u32; in_dim * n_words];
        let mut qzeros = vec![0_u32; num_groups * n_words];
        let mut scales = vec![0.0_f32; num_groups * out_dim];

        for g in 0..num_groups {
            for n in 0..out_dim {
                scales[g * out_dim + n] = 0.0625 * ((g * 3 + n % 5 + 1) as f32);
            }
            for nw in 0..n_words {
                let mut z_word = 0_u32;
                for (slot, &col_off) in AWQ_ORDER_MAP.iter().enumerate() {
                    let n = nw * 8 + col_off;
                    let z = ((g + n) % 12 + 2) as u32;
                    z_word |= (z & 0x0F) << (slot * 4);
                }
                qzeros[g * n_words + nw] = z_word;
            }
        }
        for k in 0..in_dim {
            let g = k / group_size;
            for nw in 0..n_words {
                let mut w_word = 0_u32;
                for (slot, &col_off) in AWQ_ORDER_MAP.iter().enumerate() {
                    let n = nw * 8 + col_off;
                    let q = ((k * 5 + n * 3) % 16) as u32;
                    w_word |= (q & 0x0F) << (slot * 4);
                    let z = ((g + n) % 12 + 2) as f32;
                    let s = scales[g * out_dim + n];
                    expected_f32[n * in_dim + k] = (q as f32 - z) * s;
                }
                qweight[k * n_words + nw] = w_word;
            }
        }

        let repacked = repack_awq_to_affine4(&AwqPackedRef {
            qweight: &qweight,
            qzeros: &qzeros,
            scales: &scales,
            out_dim,
            in_dim,
            group_size,
        })
        .expect("repack awq");

        let s_bf16: Vec<bf16> = repacked
            .scales_bf16
            .iter()
            .map(|&b| bf16::from_bits(b))
            .collect();
        let b_bf16: Vec<bf16> = repacked
            .biases_bf16
            .iter()
            .map(|&b| bf16::from_bits(b))
            .collect();
        let w_bytes = u32s_to_le_bytes(&repacked.w_q);
        let deq = dequantize_mlx_affine_f32(
            &w_bytes,
            &s_bf16,
            &b_bf16,
            out_dim,
            in_dim,
            4,
            group_size as u32,
        )
        .expect("dequant");
        for (idx, (&got, &exp)) in deq.iter().zip(&expected_f32).enumerate() {
            assert!((got - exp).abs() < 2e-2, "idx={idx} got={got} exp={exp}");
        }
    }

    #[test]
    fn test_should_repack_gptq_v1_v2_and_desc_act_g_idx() {
        let (out_dim, in_dim, group_size) = (8, 64, 32);
        let num_groups = in_dim / group_size;
        let k_words = in_dim / 8;
        let n_words = out_dim / 8;

        let mut qweight = vec![0_u32; k_words * out_dim];
        let mut qzeros = vec![0_u32; num_groups * n_words];
        let mut scales = vec![0.0_f32; num_groups * out_dim];

        for g in 0..num_groups {
            let mut z_word = 0_u32;
            for n in 0..out_dim {
                scales[g * out_dim + n] = 0.125 * ((g + 1) as f32);
                let raw_z = ((n + g + 3) % 10) as u32; // stored as z-1 in v1
                z_word |= raw_z << (n * 4);
            }
            qzeros[g] = z_word;
        }
        for kw in 0..k_words {
            for n in 0..out_dim {
                let mut w_word = 0_u32;
                for slot in 0..8 {
                    let k = kw * 8 + slot;
                    let q = ((k + n * 7) % 16) as u32;
                    w_word |= q << (slot * 4);
                }
                qweight[kw * out_dim + n] = w_word;
            }
        }

        // Sequential v1 (+1 zero offset)
        let r_v1 = repack_gptq_to_affine4(&GptqPackedRef {
            qweight: &qweight,
            qzeros: &qzeros,
            scales: &scales,
            g_idx: None,
            out_dim,
            in_dim,
            group_size,
            zero_offset: GptqZeroOffset::PlusOne,
        })
        .expect("repack gptq v1");
        let s1: Vec<bf16> = r_v1
            .scales_bf16
            .iter()
            .map(|&b| bf16::from_bits(b))
            .collect();
        let b1: Vec<bf16> = r_v1
            .biases_bf16
            .iter()
            .map(|&b| bf16::from_bits(b))
            .collect();
        let w1_bytes = u32s_to_le_bytes(&r_v1.w_q);
        let deq1 = dequantize_mlx_affine_f32(&w1_bytes, &s1, &b1, out_dim, in_dim, 4, 32)
            .expect("dequant v1");
        for n in 0..out_dim {
            for k in 0..in_dim {
                let g = k / group_size;
                let q = ((k + n * 7) % 16) as f32;
                let z = (((n + g + 3) % 10) + 1) as f32;
                let exp = (q - z) * scales[g * out_dim + n];
                let got = deq1[n * in_dim + k];
                assert!((got - exp).abs() < 2e-2, "n={n} k={k} got={got} exp={exp}");
            }
        }

        // Non-sequential desc_act g_idx (v2 zero offset)
        let g_idx: Vec<i32> = (0..in_dim).map(|k| (k % num_groups) as i32).collect();
        let r_desc = repack_gptq_to_affine4(&GptqPackedRef {
            qweight: &qweight,
            qzeros: &qzeros,
            scales: &scales,
            g_idx: Some(&g_idx),
            out_dim,
            in_dim,
            group_size,
            zero_offset: GptqZeroOffset::Zero,
        })
        .expect("repack gptq desc_act");
        assert_eq!(r_desc.w_q.len(), out_dim * k_words);
    }
}
