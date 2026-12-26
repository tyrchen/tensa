//! Affine-quantized weights in device memory (MLX bit packing) and backend-neutral host-visible
//! transforms (`clade:DES-439`, `clade:RFC-109`): row slicing, concatenation, and vocabulary
//! compaction.

use std::fmt;

use half::bf16;

use crate::{
    device::{Backend, DeviceBuffer, Placement},
    error::{BackendError, Result},
};

/// Borrowed affine-quantized linear projection weight views matching MLX bit packing.
pub struct QuantView<'a, B: Backend> {
    /// Packed `u32` quantized weights `[out_dim, in_dim * bits / 32]`.
    pub w_q: B::View<'a>,
    /// Per-group BF16 scales `[out_dim, in_dim / group_size]`.
    pub scales: B::View<'a>,
    /// Per-group BF16 biases `[out_dim, in_dim / group_size]`.
    pub biases: B::View<'a>,
    /// Output features `N`.
    pub out_dim: u32,
    /// Input features `K` (must be a multiple of `group_size` and 8).
    pub in_dim: u32,
    /// Bit width (`3`, `4`, `5`, `6`, or `8`).
    pub bits: u32,
    /// Group size (`32`, `64`, or `128`).
    pub group_size: u32,
}

impl<B: Backend> Clone for QuantView<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for QuantView<'_, B> {}

impl<B: Backend> fmt::Debug for QuantView<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuantView")
            .field("w_q", &self.w_q)
            .field("scales", &self.scales)
            .field("biases", &self.biases)
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("bits", &self.bits)
            .field("group_size", &self.group_size)
            .finish()
    }
}

/// Owned affine-quantized linear weight in device memory (MLX bit packing).
#[derive(Debug)]
pub struct QuantWeight<B: Backend> {
    /// Packed `u32` quantized weights `[out_dim, in_dim * bits / 32]`.
    pub w_q: B::Buffer,
    /// Per-group BF16 scales `[out_dim, in_dim / group_size]`.
    pub scales: B::Buffer,
    /// Per-group BF16 biases `[out_dim, in_dim / group_size]`.
    pub biases: B::Buffer,
    /// Output rows `N`.
    pub out_dim: u32,
    /// Input columns `K`.
    pub in_dim: u32,
    /// Bit width (`3`, `4`, `5`, `6`, or `8`).
    pub bits: u32,
    /// Group size (`32`, `64`, or `128`).
    pub group_size: u32,
}

impl<B: Backend> QuantWeight<B> {
    /// Total device memory occupied by packed codes, scales, and biases.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.w_q.len_bytes() + self.scales.len_bytes() + self.biases.len_bytes()
    }

    /// Quantizes a row-major `[out_dim, in_dim]` BF16 weight matrix on the CPU into MLX affine
    /// format (`bits` in `{4, 8}`, `group_size` in `{32, 64, 128}`) and uploads it to device
    /// memory (`clade:RES-233`, P1 QLoRA).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `bits`, `group_size`, dimensions, or
    /// `bf16_bytes.len()` are invalid, or propagates device allocation errors.
    pub fn from_bf16_bytes(
        dev: &B,
        bf16_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<Self> {
        let (packed, scales, biases) =
            quantize_bf16_mlx_affine(bf16_bytes, out_dim, in_dim, bits, group_size)?;
        let w_q = dev.device_buffer_from_slice(&packed)?;
        let scales_buf = dev.device_buffer_from_slice(&scales)?;
        let biases_buf = dev.device_buffer_from_slice(&biases)?;
        Ok(Self {
            w_q,
            scales: scales_buf,
            biases: biases_buf,
            out_dim: u32::try_from(out_dim).map_err(|_| BackendError::InvalidArgs {
                kernel: "QuantWeight::from_bf16_bytes",
                reason: format!("out_dim={out_dim} exceeds u32::MAX"),
            })?,
            in_dim: u32::try_from(in_dim).map_err(|_| BackendError::InvalidArgs {
                kernel: "QuantWeight::from_bf16_bytes",
                reason: format!("in_dim={in_dim} exceeds u32::MAX"),
            })?,
            bits,
            group_size,
        })
    }

    /// Borrows this owned weight as a zero-cost [`QuantView`] for kernel dispatch.
    #[must_use]
    pub fn as_view(&self) -> QuantView<'_, B> {
        QuantView {
            w_q: self.w_q.view(),
            scales: self.scales.view(),
            biases: self.biases.view(),
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            bits: self.bits,
            group_size: self.group_size,
        }
    }

    /// Zero-copy prefix row view `[0..max_rows]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `max_rows == 0 || max_rows > self.out_dim`,
    /// `self.group_size == 0`, or the computed byte sizes overflow `usize`.
    pub fn slice_rows_view(&self, max_rows: u32) -> Result<QuantView<'_, B>> {
        if max_rows == 0 || max_rows > self.out_dim {
            return Err(BackendError::InvalidArgs {
                kernel: "QuantWeight::slice_rows_view",
                reason: format!(
                    "max_rows={max_rows} out of bounds for out_dim={}",
                    self.out_dim
                ),
            });
        }
        let groups_per_row =
            self.in_dim
                .checked_div(self.group_size)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "QuantWeight::slice_rows_view",
                    reason: "group_size must be non-zero".to_owned(),
                })?;
        let w_bits = (max_rows as usize)
            .checked_mul(self.in_dim as usize)
            .and_then(|v| v.checked_mul(self.bits as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "QuantWeight::slice_rows_view",
                reason: format!(
                    "weight byte size overflow for max_rows={max_rows}, in_dim={}, bits={}",
                    self.in_dim, self.bits
                ),
            })?;
        let w_bytes = w_bits / 8;
        let sb_bytes = (max_rows as usize)
            .checked_mul(groups_per_row as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "QuantWeight::slice_rows_view",
                reason: format!(
                    "scale/bias byte size overflow for max_rows={max_rows}, in_dim={}, \
                     group_size={}",
                    self.in_dim, self.group_size
                ),
            })?;
        Ok(QuantView {
            w_q: self.w_q.slice(0, w_bytes)?,
            scales: self.scales.slice(0, sb_bytes)?,
            biases: self.biases.slice(0, sb_bytes)?,
            out_dim: max_rows,
            in_dim: self.in_dim,
            bits: self.bits,
            group_size: self.group_size,
        })
    }

    /// Concatenates multiple affine quantized projections along axis 0 (`out_dim`) when all share
    /// identical `(in_dim, bits, group_size)`, producing one fused projection.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `parts` is empty or specs differ.
    pub fn concat_rows(dev: &B, parts: &[&Self]) -> Result<Self> {
        let Some(first) = parts.first() else {
            return Err(BackendError::InvalidArgs {
                kernel: "QuantWeight::concat_rows",
                reason: "parts must be non-empty".to_owned(),
            });
        };
        let (in_dim, bits, group_size) = (first.in_dim, first.bits, first.group_size);
        let mut total_out = 0_u32;
        let mut total_w_bytes = 0_usize;
        let mut total_sb_bytes = 0_usize;
        for p in parts {
            if p.in_dim != in_dim || p.bits != bits || p.group_size != group_size {
                return Err(BackendError::InvalidArgs {
                    kernel: "QuantWeight::concat_rows",
                    reason: format!(
                        "mismatched specs: ({}, {}, {}) vs ({in_dim}, {bits}, {group_size})",
                        p.in_dim, p.bits, p.group_size
                    ),
                });
            }
            if p.biases.len_bytes() != p.scales.len_bytes() {
                return Err(BackendError::InvalidArgs {
                    kernel: "QuantWeight::concat_rows",
                    reason: format!(
                        "mismatched scales/biases byte lengths: {} vs {}",
                        p.scales.len_bytes(),
                        p.biases.len_bytes()
                    ),
                });
            }
            total_out =
                total_out
                    .checked_add(p.out_dim)
                    .ok_or_else(|| BackendError::InvalidArgs {
                        kernel: "QuantWeight::concat_rows",
                        reason: "total out_dim overflowed u32".to_owned(),
                    })?;
            total_w_bytes = total_w_bytes
                .checked_add(p.w_q.len_bytes())
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "QuantWeight::concat_rows",
                    reason: "total w_q byte length overflowed usize".to_owned(),
                })?;
            total_sb_bytes = total_sb_bytes
                .checked_add(p.scales.len_bytes())
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "QuantWeight::concat_rows",
                    reason: "total scales/biases byte length overflowed usize".to_owned(),
                })?;
        }

        let mut w_buf = dev.alloc_buffer(total_w_bytes, Placement::Host)?;
        let mut s_buf = dev.alloc_buffer(total_sb_bytes, Placement::Host)?;
        let mut b_buf = dev.alloc_buffer(total_sb_bytes, Placement::Host)?;

        let mut w_off = 0_usize;
        let mut sb_off = 0_usize;
        for p in parts {
            let wb = p.w_q.as_bytes()?;
            let sb = p.scales.as_bytes()?;
            let bb = p.biases.as_bytes()?;
            w_buf.as_mut_bytes()?[w_off..w_off + wb.len()].copy_from_slice(wb);
            s_buf.as_mut_bytes()?[sb_off..sb_off + sb.len()].copy_from_slice(sb);
            b_buf.as_mut_bytes()?[sb_off..sb_off + bb.len()].copy_from_slice(bb);
            w_off += wb.len();
            sb_off += sb.len();
        }

        Ok(Self {
            w_q: w_buf,
            scales: s_buf,
            biases: b_buf,
            out_dim: total_out,
            in_dim,
            bits,
            group_size,
        })
    }

    /// Compacts `self` to keep only the rows listed in `keep_orig_ids`, returning a new contiguous
    /// [`QuantWeight`] in host-visible memory.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `keep_orig_ids` is empty or any index is out of
    /// bounds (`>= self.out_dim`).
    pub fn compact_rows(&self, dev: &B, keep_orig_ids: &[u32]) -> Result<Self> {
        const NAME: &str = "QuantWeight::compact_rows";
        if keep_orig_ids.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: "keep_orig_ids must be non-empty".to_owned(),
            });
        }
        if self.group_size == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: "group_size must be positive".to_owned(),
            });
        }
        let new_rows = keep_orig_ids.len();
        let w_row_bytes = (self.in_dim as usize)
            .checked_mul(self.bits as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "weight row size overflow: in_dim={}, bits={}",
                    self.in_dim, self.bits
                ),
            })?
            / 8;
        let groups =
            self.in_dim
                .checked_div(self.group_size)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "group count overflow: in_dim={}, group_size={}",
                        self.in_dim, self.group_size
                    ),
                })? as usize;
        let sb_row_bytes = groups
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!("scales/biases row size overflow: groups={groups}"),
            })?;
        let total_w_bytes =
            new_rows
                .checked_mul(w_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "compacted weight size overflow: new_rows={new_rows}, \
                         w_row_bytes={w_row_bytes}"
                    ),
                })?;
        let total_sb_bytes =
            new_rows
                .checked_mul(sb_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "compacted scales/biases size overflow: new_rows={new_rows}, \
                         sb_row_bytes={sb_row_bytes}"
                    ),
                })?;

        let src_w = self.w_q.as_bytes()?;
        let src_s = self.scales.as_bytes()?;
        let src_b = self.biases.as_bytes()?;

        let mut dst_w = dev.alloc_buffer(total_w_bytes, Placement::Host)?;
        let mut dst_s = dev.alloc_buffer(total_sb_bytes, Placement::Host)?;
        let mut dst_b = dev.alloc_buffer(total_sb_bytes, Placement::Host)?;

        let dw = dst_w.as_mut_bytes()?;
        let ds = dst_s.as_mut_bytes()?;
        let db = dst_b.as_mut_bytes()?;

        for (dst_idx, &orig_id) in keep_orig_ids.iter().enumerate() {
            if orig_id >= self.out_dim {
                return Err(BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "orig_id={orig_id} out of bounds for out_dim={}",
                        self.out_dim
                    ),
                });
            }
            let r = orig_id as usize;
            let sw0 = r
                .checked_mul(w_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("source weight row offset overflow for orig_id={orig_id}"),
                })?;
            let sw1 = sw0
                .checked_add(w_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("source weight row end overflow for orig_id={orig_id}"),
                })?;
            let dw0 = dst_idx * w_row_bytes;
            let src_w_row = src_w
                .get(sw0..sw1)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "source weight buffer too small ({}B) for row {orig_id}",
                        src_w.len()
                    ),
                })?;
            dw[dw0..dw0 + w_row_bytes].copy_from_slice(src_w_row);

            let ss0 = r
                .checked_mul(sb_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "source scales/biases row offset overflow for orig_id={orig_id}"
                    ),
                })?;
            let ss1 = ss0
                .checked_add(sb_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("source scales/biases row end overflow for orig_id={orig_id}"),
                })?;
            let ds0 = dst_idx * sb_row_bytes;
            let src_s_row = src_s
                .get(ss0..ss1)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "source scales buffer too small ({}B) for row {orig_id}",
                        src_s.len()
                    ),
                })?;
            let src_b_row = src_b
                .get(ss0..ss1)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "source biases buffer too small ({}B) for row {orig_id}",
                        src_b.len()
                    ),
                })?;
            ds[ds0..ds0 + sb_row_bytes].copy_from_slice(src_s_row);
            db[ds0..ds0 + sb_row_bytes].copy_from_slice(src_b_row);
        }

        Ok(Self {
            w_q: dst_w,
            scales: dst_s,
            biases: dst_b,
            out_dim: u32::try_from(new_rows).map_err(|_| BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!("new_rows={new_rows} exceeds u32::MAX"),
            })?,
            in_dim: self.in_dim,
            bits: self.bits,
            group_size: self.group_size,
        })
    }
}

/// Smallest scale magnitude mirroring MLX's `eps` guard for constant groups.
const AFFINE_SCALE_EPS: f32 = 1e-7;

/// Quantizes a row-major `[out_dim, in_dim]` BF16 matrix into MLX-compatible affine `Q4` or `Q8`
/// host buffers `(packed_bytes, scales_bf16, biases_bf16)` across CPU threads.
///
/// Matches MLX's exact affine quantization formula (`w ≈ scale * q + bias`, `0.0` exact
/// representability, little-endian nibble/byte packing into whole `u32` words).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if `bits` is not `4` or `8`, `group_size` is not in
/// `{32, 64, 128}`, `in_dim` is not a positive multiple of `group_size`, or `bf16_bytes.len()`
/// does not equal `out_dim * in_dim * 2`.
pub fn quantize_bf16_mlx_affine(
    bf16_bytes: &[u8],
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
) -> Result<(Vec<u8>, Vec<bf16>, Vec<bf16>)> {
    const NAME: &str = "quantize_bf16_mlx_affine";
    if bits != 4 && bits != 8 {
        return Err(BackendError::InvalidArgs {
            kernel: NAME,
            reason: format!("bits={bits} unsupported (expected 4 or 8)"),
        });
    }
    if !matches!(group_size, 32 | 64 | 128) {
        return Err(BackendError::InvalidArgs {
            kernel: NAME,
            reason: format!("group_size={group_size} unsupported (expected 32, 64, or 128)"),
        });
    }
    let gs = group_size as usize;
    if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(gs) {
        return Err(BackendError::InvalidArgs {
            kernel: NAME,
            reason: format!("invalid shape [{out_dim}, {in_dim}] for group_size={group_size}"),
        });
    }
    let expected_bytes = out_dim
        .checked_mul(in_dim)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: NAME,
            reason: format!("shape [{out_dim}, {in_dim}] overflows byte count"),
        })?;
    if bf16_bytes.len() != expected_bytes {
        return Err(BackendError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "bf16_bytes len ({}) != expected ({expected_bytes})",
                bf16_bytes.len()
            ),
        });
    }

    let groups_per_row = in_dim / gs;
    let row_packed_bytes = (in_dim * bits as usize) / 8;
    let mut packed = vec![0_u8; out_dim * row_packed_bytes];
    let mut scales = vec![bf16::ZERO; out_dim * groups_per_row];
    let mut biases = vec![bf16::ZERO; out_dim * groups_per_row];

    let n_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(out_dim.div_ceil(64).max(1));
    let rows_per_chunk = out_dim.div_ceil(n_threads);
    let src_row_bytes = in_dim * 2;
    let n_bins = f32::from(u8::try_from((1_u32 << bits) - 1).unwrap_or(u8::MAX));

    std::thread::scope(|scope| {
        let mut p_rest = packed.as_mut_slice();
        let mut s_rest = scales.as_mut_slice();
        let mut b_rest = biases.as_mut_slice();
        let mut r_start = 0_usize;
        while r_start < out_dim {
            let chunk_rows = (out_dim - r_start).min(rows_per_chunk);
            let src_chunk =
                &bf16_bytes[r_start * src_row_bytes..(r_start + chunk_rows) * src_row_bytes];
            let (p_chunk, p_next) = p_rest.split_at_mut(chunk_rows * row_packed_bytes);
            let (s_chunk, s_next) = s_rest.split_at_mut(chunk_rows * groups_per_row);
            let (b_chunk, b_next) = b_rest.split_at_mut(chunk_rows * groups_per_row);
            p_rest = p_next;
            s_rest = s_next;
            b_rest = b_next;
            r_start += chunk_rows;

            scope.spawn(move || {
                let mut gbuf = [0.0_f32; 128];
                for r in 0..chunk_rows {
                    let row_src = &src_chunk[r * src_row_bytes..(r + 1) * src_row_bytes];
                    let row_p = &mut p_chunk[r * row_packed_bytes..(r + 1) * row_packed_bytes];
                    let row_s = &mut s_chunk[r * groups_per_row..(r + 1) * groups_per_row];
                    let row_b = &mut b_chunk[r * groups_per_row..(r + 1) * groups_per_row];

                    for g in 0..groups_per_row {
                        let g_off = g * gs;
                        let mut w_min = f32::INFINITY;
                        let mut w_max = f32::NEG_INFINITY;
                        for (j, slot) in gbuf[..gs].iter_mut().enumerate() {
                            let idx = (g_off + j) * 2;
                            let v = bf16::from_le_bytes([row_src[idx], row_src[idx + 1]]).to_f32();
                            *slot = v;
                            w_min = w_min.min(v);
                            w_max = w_max.max(v);
                        }
                        let min_is_edge = w_min.abs() > w_max.abs();
                        let mag = ((w_max - w_min) / n_bins).max(AFFINE_SCALE_EPS);
                        let (raw_scale, edge) = if min_is_edge {
                            (mag, w_min)
                        } else {
                            (-mag, w_max)
                        };
                        let q0 = (edge / raw_scale).round();
                        let (scale_f, bias_f) = if q0 == 0.0 {
                            (raw_scale, 0.0)
                        } else {
                            (edge / q0, edge)
                        };
                        let s_bf = bf16::from_f32(scale_f);
                        let b_bf = bf16::from_f32(bias_f);
                        row_s[g] = s_bf;
                        row_b[g] = b_bf;

                        let step = s_bf.to_f32();
                        let offset = b_bf.to_f32();
                        let inv_step = if step.abs() > 0.0 { 1.0 / step } else { 0.0 };
                        if bits == 4 {
                            let dst_base = g_off >> 1;
                            for pair in 0..(gs >> 1) {
                                let v0 = gbuf[pair * 2];
                                let v1 = gbuf[pair * 2 + 1];
                                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                                let q0_u =
                                    ((v0 - offset) * inv_step).round().clamp(0.0, 15.0) as u8;
                                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                                let q1_u =
                                    ((v1 - offset) * inv_step).round().clamp(0.0, 15.0) as u8;
                                row_p[dst_base + pair] = q0_u | (q1_u << 4);
                            }
                        } else {
                            for (j, &v) in gbuf[..gs].iter().enumerate() {
                                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                                let q_u = ((v - offset) * inv_step).round().clamp(0.0, 255.0) as u8;
                                row_p[g_off + j] = q_u;
                            }
                        }
                    }
                }
            });
        }
    });

    Ok((packed, scales, biases))
}

/// Dequantizes MLX-compatible affine `Q4` or `Q8` host buffers back to row-major FP32 `[out_dim,
/// in_dim]`.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on mismatched dimensions or unsupported parameters.
pub fn dequantize_mlx_affine_f32(
    packed: &[u8],
    scales: &[bf16],
    biases: &[bf16],
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
) -> Result<Vec<f32>> {
    const NAME: &str = "dequantize_mlx_affine_f32";
    if bits != 4 && bits != 8 {
        return Err(BackendError::InvalidArgs {
            kernel: NAME,
            reason: format!("bits={bits} unsupported (expected 4 or 8)"),
        });
    }
    let gs = group_size as usize;
    if !matches!(group_size, 32 | 64 | 128)
        || out_dim == 0
        || in_dim == 0
        || !in_dim.is_multiple_of(gs)
    {
        return Err(BackendError::InvalidArgs {
            kernel: NAME,
            reason: format!("invalid shape [{out_dim}, {in_dim}] for group_size={group_size}"),
        });
    }
    let groups_per_row = in_dim / gs;
    let row_bytes = (in_dim * bits as usize) / 8;
    if packed.len() != out_dim * row_bytes
        || scales.len() != out_dim * groups_per_row
        || biases.len() != out_dim * groups_per_row
    {
        return Err(BackendError::InvalidArgs {
            kernel: NAME,
            reason: "buffer length mismatch for quantized weight".to_owned(),
        });
    }
    let mut out = vec![0.0_f32; out_dim * in_dim];
    for r in 0..out_dim {
        let row_p = &packed[r * row_bytes..(r + 1) * row_bytes];
        let row_o = &mut out[r * in_dim..(r + 1) * in_dim];
        for g in 0..groups_per_row {
            let s = scales[r * groups_per_row + g].to_f32();
            let b = biases[r * groups_per_row + g].to_f32();
            let g_off = g * gs;
            if bits == 4 {
                for j in 0..gs {
                    let byte = row_p[(g_off + j) >> 1];
                    let q = f32::from(if (j & 1) == 0 { byte & 0x0F } else { byte >> 4 });
                    row_o[g_off + j] = s.mul_add(q, b);
                }
            } else {
                for j in 0..gs {
                    let q = f32::from(row_p[g_off + j]);
                    row_o[g_off + j] = s.mul_add(q, b);
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn test_should_roundtrip_quantize_bf16_mlx_affine_q4_and_q8() {
        let out_dim = 17;
        let in_dim = 128;
        let mut src_f32 = Vec::with_capacity(out_dim * in_dim);
        let mut src_bytes = Vec::with_capacity(out_dim * in_dim * 2);
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        for _ in 0..(out_dim * in_dim) {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let u = ((state >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
            let b = bf16::from_f32(u * 0.5);
            src_f32.push(b.to_f32());
            src_bytes.extend_from_slice(&b.to_le_bytes());
        }
        // Inject exact zeros to verify MLX exact-zero representability
        for idx in [0, 31, 64, 127] {
            src_f32[idx] = 0.0;
            src_bytes[idx * 2] = 0;
            src_bytes[idx * 2 + 1] = 0;
        }

        for (bits, group_size, max_rel_l2) in
            [(4, 64, 0.08), (4, 32, 0.07), (8, 64, 0.01), (8, 128, 0.01)]
        {
            let (packed, scales, biases) =
                quantize_bf16_mlx_affine(&src_bytes, out_dim, in_dim, bits, group_size)
                    .expect("quantize");
            let dq = dequantize_mlx_affine_f32(
                &packed, &scales, &biases, out_dim, in_dim, bits, group_size,
            )
            .expect("dequantize");
            let mut err2 = 0.0_f64;
            let mut ref2 = 0.0_f64;
            for (&a, &e) in dq.iter().zip(&src_f32) {
                let d = f64::from(a - e);
                err2 += d * d;
                ref2 += f64::from(e) * f64::from(e);
            }
            let rel = (err2 / ref2).sqrt();
            assert!(
                rel < max_rel_l2,
                "bits={bits} gs={group_size} rel_l2={rel:.5} >= {max_rel_l2}"
            );
            for idx in [0, 31, 64, 127] {
                assert!(
                    dq[idx].abs() < 1e-3,
                    "bits={bits} gs={group_size} zero drift at {idx}: {}",
                    dq[idx]
                );
            }
        }
    }
}
