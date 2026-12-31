//! Marlin tile-repacked MLX affine Q4/Q8 weights, views, host repacking, and CPU reference matmul.

use std::fmt;

use half::bf16;
use tensa_core::{Backend, BackendError, DeviceBuffer, DeviceKind, Result};

/// Uniform parameters for unified Marlin affine Q4/Q8 kernels (`dense_bf16.{cu,metal}`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarlinAffineParams {
    /// Batch / sequence rows `M`.
    pub m_dim: u32,
    /// Logical output width `N`.
    pub n_dim: u32,
    /// Logical input width `K`.
    pub k_dim: u32,
    /// Tile-padded output width (`ceil(N / 16) * 16`).
    pub n_pad: u32,
    /// Tile-padded input width (`ceil(K / 64) * 64`).
    pub k_pad: u32,
    /// Bit width (`4` or `8`).
    pub bits: u32,
    /// Affine group size (`32`, `64`, or `128`).
    pub group_size: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}

/// GPU-resident Marlin tile-repacked affine Q4/Q8 weight matrix (`[out_dim, in_dim]`).
///
/// Built once at load time via [`MarlinAffineWeight::from_mlx_quant_bytes`] (backed by
/// [`repack_affine_marlin_2d`]) for zero-overhead SM80+ Tensor Core execution on CUDA and full
/// compatibility on Metal and CPU.
pub struct MarlinAffineWeight<B: Backend> {
    /// Repacked weight tiles (`[N_pad/16, K_pad/64, 32] x uint4` for Q4; `x 2` for Q8).
    pub w_marlin: B::Buffer,
    /// Repacked per-tile BF16 `(scale, bias)` pairs (`[N_pad/16, K_pad/64, 8] x uint4`).
    pub sb_marlin: B::Buffer,
    /// Logical output feature dimension `N`.
    pub out_dim: u32,
    /// Logical input feature dimension `K`.
    pub in_dim: u32,
    /// Padded output dimension (multiple of `16`).
    pub n_pad: u32,
    /// Padded input dimension (multiple of `64`).
    pub k_pad: u32,
    /// Bit width (`4` or `8`).
    pub bits: u32,
    /// Affine group size (`32`, `64`, or `128`).
    pub group_size: u32,
}

impl<B: Backend> fmt::Debug for MarlinAffineWeight<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MarlinAffineWeight")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("n_pad", &self.n_pad)
            .field("k_pad", &self.k_pad)
            .field("bits", &self.bits)
            .field("group_size", &self.group_size)
            .finish_non_exhaustive()
    }
}

/// Non-owning view into a [`MarlinAffineWeight`].
#[derive(Clone, Copy)]
pub struct MarlinAffineView<'a, B: Backend> {
    /// Repacked weight tile buffer view.
    pub w_marlin: B::View<'a>,
    /// Repacked scale+bias tile buffer view.
    pub sb_marlin: B::View<'a>,
    /// Logical output dimension `N`.
    pub out_dim: u32,
    /// Logical input dimension `K`.
    pub in_dim: u32,
    /// Padded output dimension (multiple of `16`).
    pub n_pad: u32,
    /// Padded input dimension (multiple of `64`).
    pub k_pad: u32,
    /// Bit width (`4` or `8`).
    pub bits: u32,
    /// Affine group size (`32`, `64`, or `128`).
    pub group_size: u32,
}

impl<B: Backend> fmt::Debug for MarlinAffineView<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MarlinAffineView")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("bits", &self.bits)
            .field("group_size", &self.group_size)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> MarlinAffineWeight<B> {
    /// Repacks raw row-major MLX affine Q4/Q8 bytes (`w_q`, BF16 `scales`, BF16 `biases`) into
    /// Marlin tile layout and uploads them to `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits`/`group_size` or mismatched
    /// lengths, or propagates GPU upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mlx_quant_bytes(
        dev: &B,
        w_q: &[u8],
        scales_bf16: &[u16],
        biases_bf16: &[u16],
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<Self> {
        let repacked = repack_affine_marlin_2d(
            w_q,
            scales_bf16,
            biases_bf16,
            out_dim,
            in_dim,
            bits,
            group_size,
        )?;
        let w_marlin = dev.device_buffer_from_slice(&repacked.w_marlin)?;
        let sb_marlin = dev.device_buffer_from_slice(&repacked.sb_marlin)?;
        Ok(Self {
            w_marlin,
            sb_marlin,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            n_pad: repacked.n_pad as u32,
            k_pad: repacked.k_pad as u32,
            bits,
            group_size,
        })
    }

    /// Repacks raw row-major MLX affine Q4/Q8 bytes where `scales_bf16_bytes` and
    /// `biases_bf16_bytes` are little-endian BF16 byte slices, uploading tiles to `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on odd/mismatched byte lengths or propagates GPU
    /// upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mlx_quant_bf16_bytes(
        dev: &B,
        w_q: &[u8],
        scales_bf16_bytes: &[u8],
        biases_bf16_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<Self> {
        const K: &str = "MarlinAffineWeight::from_mlx_quant_bf16_bytes";
        if !scales_bf16_bytes.len().is_multiple_of(2) || !biases_bf16_bytes.len().is_multiple_of(2)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "scales/biases BF16 byte slices must have even length".to_owned(),
            });
        }
        let scales_u16: Vec<u16> = scales_bf16_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        let biases_u16: Vec<u16> = biases_bf16_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        Self::from_mlx_quant_bytes(
            dev,
            w_q,
            &scales_u16,
            &biases_u16,
            out_dim,
            in_dim,
            bits,
            group_size,
        )
    }

    /// Quantizes row-major BF16 weight bytes (`[out_dim, in_dim]`) into affine Q4/Q8 and repacks
    /// them into Marlin tile layout on `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on odd/mismatched byte length or propagates GPU
    /// upload errors.
    pub fn from_bf16_bytes(
        dev: &B,
        bf16_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<Self> {
        const K: &str = "MarlinAffineWeight::from_bf16_bytes";
        let expected = out_dim.saturating_mul(in_dim).saturating_mul(2);
        if bf16_bytes.len() != expected {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "BF16 byte len {} != expected {} ({out_dim}x{in_dim})",
                    bf16_bytes.len(),
                    expected
                ),
            });
        }
        let (w_q, scales_bf, biases_bf) =
            tensa_core::quantize_bf16_mlx_affine(bf16_bytes, out_dim, in_dim, bits, group_size)?;
        let scales_u16: Vec<u16> = scales_bf.into_iter().map(bf16::to_bits).collect();
        let biases_u16: Vec<u16> = biases_bf.into_iter().map(bf16::to_bits).collect();
        Self::from_mlx_quant_bytes(
            dev,
            &w_q,
            &scales_u16,
            &biases_u16,
            out_dim,
            in_dim,
            bits,
            group_size,
        )
    }

    /// Quantizes row-major BF16 weights (`[out_dim, in_dim]`) into affine Q4/Q8 and immediately
    /// repacks them into Marlin tile layout on `dev`.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU upload errors.
    pub fn from_bf16_slice(
        dev: &B,
        weights_bf16: &[bf16],
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<Self> {
        let (w_q, scales, biases) =
            quantize_bf16_to_affine_parts(weights_bf16, out_dim, in_dim, bits, group_size)?;
        Self::from_mlx_quant_bytes(
            dev, &w_q, &scales, &biases, out_dim, in_dim, bits, group_size,
        )
    }

    /// Borrows a non-owning [`MarlinAffineView`].
    #[must_use]
    pub fn as_view(&self) -> MarlinAffineView<'_, B> {
        MarlinAffineView {
            w_marlin: self.w_marlin.view(),
            sb_marlin: self.sb_marlin.view(),
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            n_pad: self.n_pad,
            k_pad: self.k_pad,
            bits: self.bits,
            group_size: self.group_size,
        }
    }

    /// Total device memory bytes occupied by this Marlin weight.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.w_marlin.len_bytes() + self.sb_marlin.len_bytes()
    }
}

/// Host-side output of [`repack_affine_marlin_2d`].
#[derive(Debug, Clone)]
pub struct RepackedMarlinAffine {
    /// Tile-repacked weight bytes.
    pub w_marlin: Vec<u8>,
    /// Tile-repacked BF16 `(scale, bias)` bytes.
    pub sb_marlin: Vec<u8>,
    /// Padded output dimension (`ceil(out_dim / 16) * 16`).
    pub n_pad: usize,
    /// Padded input dimension (`ceil(in_dim / 64) * 64`).
    pub k_pad: usize,
}

/// Returns `true` when `dev` should automatically repack MLX affine Q4/Q8 weights into Marlin
/// tiles at load time (NVIDIA CUDA SM80+ Tensor Core GPUs).
#[must_use]
pub fn should_repack_affine_marlin<B: Backend>(dev: &B) -> bool {
    let caps = dev.caps();
    caps.kind == DeviceKind::Cuda && caps.has_matrix_units
}

/// Quantizes a row-major BF16 weight matrix `[out_dim, in_dim]` into raw MLX-compatible affine
/// Q4/Q8 components `(w_q_bytes, scales_bf16_u16, biases_bf16_u16)`.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on invalid geometry or bit width.
pub fn quantize_bf16_to_affine_parts(
    weights: &[bf16],
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
) -> Result<(Vec<u8>, Vec<u16>, Vec<u16>)> {
    const K: &str = "quantize_bf16_to_affine_parts";
    let gs = group_size as usize;
    if !matches!(bits, 4 | 8)
        || !matches!(group_size, 32 | 64 | 128)
        || out_dim == 0
        || in_dim == 0
        || !in_dim.is_multiple_of(gs)
        || weights.len() < out_dim.saturating_mul(in_dim)
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "invalid affine quant shape: out_dim={out_dim}, in_dim={in_dim}, bits={bits}, \
                 group_size={group_size}"
            ),
        });
    }
    let mut raw_bf16 = Vec::with_capacity(out_dim * in_dim * 2);
    for &w in &weights[..out_dim * in_dim] {
        raw_bf16.extend_from_slice(&w.to_le_bytes());
    }
    let (w_q, scales_bf, biases_bf) =
        tensa_core::quantize_bf16_mlx_affine(&raw_bf16, out_dim, in_dim, bits, group_size)?;
    let scales = scales_bf.into_iter().map(bf16::to_bits).collect();
    let biases = biases_bf.into_iter().map(bf16::to_bits).collect();
    Ok((w_q, scales, biases))
}

/// Repacks a row-major MLX affine Q4 or Q8 weight matrix into the unified `tensa-ops` Marlin
/// tile-contiguous layout (`N_pad = ceil(N/16)*16`, `K_pad = ceil(K/64)*64`).
///
/// Works identically for aligned and non-multiple `(out_dim, in_dim)` shapes (zero-padding
/// tail rows/columns with zero scales/biases).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on unsupported `bits`/`group_size` or undersized slices.
pub fn repack_affine_marlin_2d(
    w_q: &[u8],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
) -> Result<RepackedMarlinAffine> {
    const K: &str = "repack_affine_marlin_2d";
    if !matches!(bits, 4 | 8)
        || !matches!(group_size, 32 | 64 | 128)
        || out_dim == 0
        || in_dim == 0
        || !in_dim.is_multiple_of(group_size as usize)
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "Marlin affine repack requires bits in {{4,8}}, group_size in {{32,64,128}}, \
                 in_dim % group_size == 0; got out_dim={out_dim}, in_dim={in_dim}, bits={bits}, \
                 group_size={group_size}"
            ),
        });
    }
    let gs = group_size as usize;
    let num_groups = in_dim / gs;
    let pk_cols = (in_dim * (bits as usize)) / 8;
    let w_need = out_dim.saturating_mul(pk_cols);
    let sb_need = out_dim.saturating_mul(num_groups);
    if w_q.len() < w_need || scales_bf16.len() < sb_need || biases_bf16.len() < sb_need {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "input quant slices smaller than declared dimensions".to_owned(),
        });
    }

    let n_pad = out_dim.next_multiple_of(16);
    let k_pad = in_dim.next_multiple_of(64);
    let num_nt = n_pad / 16;
    let num_kt = k_pad / 64;
    let total_tiles = num_nt * num_kt;

    let sb_bytes = total_tiles * 8 * 16;
    let mut sb_marlin = vec![0u8; sb_bytes];
    let w_bytes = if bits == 4 {
        total_tiles * 32 * 16
    } else {
        total_tiles * 2 * 32 * 16
    };
    let mut w_marlin = vec![0u8; w_bytes];

    let pack_sb = |r: usize, k_start: usize| -> u32 {
        if r >= out_dim || k_start >= in_dim {
            return 0u32;
        }
        let g = k_start / gs;
        let sc = u32::from(scales_bf16[r * num_groups + g]);
        let zr = u32::from(biases_bf16[r * num_groups + g]);
        sc | (zr << 16)
    };

    let get_q4 = |r: usize, k: usize| -> u8 {
        if r >= out_dim || k >= in_dim {
            return 0;
        }
        let byte = w_q[r * pk_cols + (k >> 1)];
        if (k & 1) == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        }
    };

    let get_q8 = |r: usize, k: usize| -> u8 {
        if r >= out_dim || k >= in_dim {
            return 0;
        }
        w_q[r * pk_cols + k]
    };

    for nt in 0..num_nt {
        for kt in 0..num_kt {
            let tile_idx = nt * num_kt + kt;
            let k_base = kt * 64;

            for gid in 0..8usize {
                let r0 = nt * 16 + gid;
                let r1 = r0 + 8;
                let sb_off = (tile_idx * 8 + gid) * 16;
                let w0 = pack_sb(r0, k_base);
                let w1 = pack_sb(r0, k_base + 32);
                let w2 = pack_sb(r1, k_base);
                let w3 = pack_sb(r1, k_base + 32);
                sb_marlin[sb_off..sb_off + 4].copy_from_slice(&w0.to_le_bytes());
                sb_marlin[sb_off + 4..sb_off + 8].copy_from_slice(&w1.to_le_bytes());
                sb_marlin[sb_off + 8..sb_off + 12].copy_from_slice(&w2.to_le_bytes());
                sb_marlin[sb_off + 12..sb_off + 16].copy_from_slice(&w3.to_le_bytes());
            }

            if bits == 4 {
                for lane in 0..32usize {
                    let gid = lane >> 2;
                    let tid4 = lane & 3;
                    let r0 = nt * 16 + gid;
                    let r1 = r0 + 8;
                    let pack_k32 = |r: usize, k0: usize| -> u32 {
                        let mut word = 0u32;
                        for sub in 0..4usize {
                            let ke = k0 + sub * 8 + tid4 * 2;
                            let b = (get_q4(r, ke) & 0x0F) | ((get_q4(r, ke + 1) & 0x0F) << 4);
                            word |= u32::from(b) << (sub * 8);
                        }
                        word
                    };
                    let q0 = pack_k32(r0, k_base);
                    let q1 = pack_k32(r0, k_base + 32);
                    let q2 = pack_k32(r1, k_base);
                    let q3 = pack_k32(r1, k_base + 32);
                    let w_off = (tile_idx * 32 + lane) * 16;
                    w_marlin[w_off..w_off + 4].copy_from_slice(&q0.to_le_bytes());
                    w_marlin[w_off + 4..w_off + 8].copy_from_slice(&q1.to_le_bytes());
                    w_marlin[w_off + 8..w_off + 12].copy_from_slice(&q2.to_le_bytes());
                    w_marlin[w_off + 12..w_off + 16].copy_from_slice(&q3.to_le_bytes());
                }
            } else {
                for kh in 0..2usize {
                    let k0 = k_base + kh * 32;
                    for lane in 0..32usize {
                        let gid = lane >> 2;
                        let tid4 = lane & 3;
                        let r0 = nt * 16 + gid;
                        let r1 = r0 + 8;
                        let pack_sub = |r: usize, sub_base: usize| -> u32 {
                            let ka = k0 + sub_base + tid4 * 2;
                            let kb = k0 + sub_base + 8 + tid4 * 2;
                            u32::from(get_q8(r, ka))
                                | (u32::from(get_q8(r, ka + 1)) << 8)
                                | (u32::from(get_q8(r, kb)) << 16)
                                | (u32::from(get_q8(r, kb + 1)) << 24)
                        };
                        let qx = pack_sub(r0, 0);
                        let qy = pack_sub(r0, 16);
                        let qz = pack_sub(r1, 0);
                        let qw = pack_sub(r1, 16);
                        let w_off = ((tile_idx * 2 + kh) * 32 + lane) * 16;
                        w_marlin[w_off..w_off + 4].copy_from_slice(&qx.to_le_bytes());
                        w_marlin[w_off + 4..w_off + 8].copy_from_slice(&qy.to_le_bytes());
                        w_marlin[w_off + 8..w_off + 12].copy_from_slice(&qz.to_le_bytes());
                        w_marlin[w_off + 12..w_off + 16].copy_from_slice(&qw.to_le_bytes());
                    }
                }
            }
        }
    }

    Ok(RepackedMarlinAffine {
        w_marlin,
        sb_marlin,
        n_pad,
        k_pad,
    })
}

/// Repacks 3D stacked row-major MLX affine Q4/Q8 expert weights (`[num_experts, out_dim, in_dim]`)
/// into contiguous per-expert Marlin tile layout by reusing [`repack_affine_marlin_2d`] for each
/// expert slice.
///
/// Requires `out_dim % 16 == 0` and `in_dim % 64 == 0` so every expert occupies identical unpadded
/// tile strides `[E, out_dim/16, in_dim/64, ...]`.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on unsupported `bits`/`group_size`, non-multiple
/// dimensions, or undersized slices.
#[allow(clippy::too_many_arguments)]
pub fn repack_affine_marlin_3d(
    w_q: &[u8],
    scales_bf16_bytes: &[u8],
    biases_bf16_bytes: &[u8],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
) -> Result<RepackedMarlinAffine> {
    const K: &str = "repack_affine_marlin_3d";
    if num_experts == 0
        || out_dim == 0
        || in_dim == 0
        || !out_dim.is_multiple_of(16)
        || !in_dim.is_multiple_of(64)
        || !matches!(bits, 4 | 8)
        || !matches!(group_size, 32 | 64 | 128)
        || !in_dim.is_multiple_of(group_size as usize)
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "invalid 3D Marlin repack dims: E={num_experts}, out={out_dim}, in={in_dim}, \
                 bits={bits}, group_size={group_size}"
            ),
        });
    }
    let gs = group_size as usize;
    let w_expert_bytes = out_dim * in_dim * (bits as usize) / 8;
    let sb_expert_elems = out_dim * (in_dim / gs);
    let sb_expert_bytes = sb_expert_elems * 2;
    if w_q.len() < num_experts * w_expert_bytes
        || scales_bf16_bytes.len() < num_experts * sb_expert_bytes
        || biases_bf16_bytes.len() < num_experts * sb_expert_bytes
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "3D input quant slices smaller than declared expert dimensions".to_owned(),
        });
    }

    let num_tiles_per_exp = (out_dim / 16) * (in_dim / 64);
    let w_per_exp = num_tiles_per_exp * 32 * 16 * if bits == 8 { 2 } else { 1 };
    let sb_per_exp = num_tiles_per_exp * 8 * 16;
    let mut w_all = Vec::with_capacity(num_experts * w_per_exp);
    let mut sb_all = Vec::with_capacity(num_experts * sb_per_exp);
    let mut s_u16 = vec![0u16; sb_expert_elems];
    let mut z_u16 = vec![0u16; sb_expert_elems];

    for ei in 0..num_experts {
        let w_sl = &w_q[ei * w_expert_bytes..(ei + 1) * w_expert_bytes];
        let s_sl = &scales_bf16_bytes[ei * sb_expert_bytes..(ei + 1) * sb_expert_bytes];
        let z_sl = &biases_bf16_bytes[ei * sb_expert_bytes..(ei + 1) * sb_expert_bytes];
        for (dst, &c) in s_u16.iter_mut().zip(s_sl.as_chunks::<2>().0) {
            *dst = u16::from_le_bytes(c);
        }
        for (dst, &c) in z_u16.iter_mut().zip(z_sl.as_chunks::<2>().0) {
            *dst = u16::from_le_bytes(c);
        }
        let rep = repack_affine_marlin_2d(w_sl, &s_u16, &z_u16, out_dim, in_dim, bits, group_size)?;
        w_all.extend_from_slice(&rep.w_marlin);
        sb_all.extend_from_slice(&rep.sb_marlin);
    }

    Ok(RepackedMarlinAffine {
        w_marlin: w_all,
        sb_marlin: sb_all,
        n_pad: out_dim,
        k_pad: in_dim,
    })
}

/// Pure-Rust CPU reference matmul executing directly on [`RepackedMarlinAffine`] tile buffers
/// (`out[m, out_dim] = x[m, in_dim] @ dequant(repacked)^T`).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on mismatched dimensions or unsupported bit widths.
pub fn marlin_affine_matmul_cpu(
    x: &[bf16],
    repacked: &RepackedMarlinAffine,
    m: usize,
    out_dim: usize,
    in_dim: usize,
    bits: u32,
) -> Result<Vec<f32>> {
    const K: &str = "marlin_affine_matmul_cpu";
    if !matches!(bits, 4 | 8) || x.len() < m.saturating_mul(in_dim) {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "invalid inputs for marlin_affine_matmul_cpu".to_owned(),
        });
    }
    let num_nt = repacked.n_pad / 16;
    let num_kt = repacked.k_pad / 64;
    let read_u32 = |buf: &[u8], off: usize| -> u32 {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };
    let mut out = vec![0.0f32; m * out_dim];

    for row_m in 0..m {
        let x_row = &x[row_m * in_dim..(row_m + 1) * in_dim];
        for nt in 0..num_nt {
            for kt in 0..num_kt {
                let tile_idx = nt * num_kt + kt;
                let k_base = kt * 64;
                for lane in 0..32usize {
                    let gid = lane >> 2;
                    let tid4 = lane & 3;
                    let r0 = nt * 16 + gid;
                    let r1 = r0 + 8;
                    let sb_off = (tile_idx * 8 + gid) * 16;
                    let sb = [
                        read_u32(&repacked.sb_marlin, sb_off),
                        read_u32(&repacked.sb_marlin, sb_off + 4),
                        read_u32(&repacked.sb_marlin, sb_off + 8),
                        read_u32(&repacked.sb_marlin, sb_off + 12),
                    ];
                    if bits == 4 {
                        let w_off = (tile_idx * 32 + lane) * 16;
                        let qs = [
                            read_u32(&repacked.w_marlin, w_off),
                            read_u32(&repacked.w_marlin, w_off + 4),
                            read_u32(&repacked.w_marlin, w_off + 8),
                            read_u32(&repacked.w_marlin, w_off + 12),
                        ];
                        for (idx, (r, k0)) in [
                            (r0, k_base),
                            (r0, k_base + 32),
                            (r1, k_base),
                            (r1, k_base + 32),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            if r >= out_dim {
                                continue;
                            }
                            let sc = bf16::from_bits((sb[idx] & 0xFFFF) as u16).to_f32();
                            let zr = bf16::from_bits((sb[idx] >> 16) as u16).to_f32();
                            let mut acc = 0.0f32;
                            for sub in 0..4usize {
                                let ke = k0 + sub * 8 + tid4 * 2;
                                let b = (qs[idx] >> (sub * 8)) & 0xFF;
                                if ke < in_dim {
                                    acc += x_row[ke].to_f32() * ((b & 0x0F) as f32 * sc + zr);
                                }
                                if ke + 1 < in_dim {
                                    acc += x_row[ke + 1].to_f32() * ((b >> 4) as f32 * sc + zr);
                                }
                            }
                            out[row_m * out_dim + r] += acc;
                        }
                    } else {
                        for kh in 0..2usize {
                            let k0 = k_base + kh * 32;
                            let w_off = ((tile_idx * 2 + kh) * 32 + lane) * 16;
                            let qx = read_u32(&repacked.w_marlin, w_off);
                            let qy = read_u32(&repacked.w_marlin, w_off + 4);
                            let qz = read_u32(&repacked.w_marlin, w_off + 8);
                            let qw = read_u32(&repacked.w_marlin, w_off + 12);
                            for (r, s0, s1, sb_w) in
                                [(r0, qx, qy, sb[kh]), (r1, qz, qw, sb[2 + kh])]
                            {
                                if r >= out_dim {
                                    continue;
                                }
                                let sc = bf16::from_bits((sb_w & 0xFFFF) as u16).to_f32();
                                let zr = bf16::from_bits((sb_w >> 16) as u16).to_f32();
                                let pairs = [s0 & 0xFFFF, s0 >> 16, s1 & 0xFFFF, s1 >> 16];
                                let mut acc = 0.0f32;
                                for (sub, &pr) in pairs.iter().enumerate() {
                                    let ke = k0 + sub * 8 + tid4 * 2;
                                    if ke < in_dim {
                                        acc += x_row[ke].to_f32() * ((pr & 0xFF) as f32 * sc + zr);
                                    }
                                    if ke + 1 < in_dim {
                                        acc += x_row[ke + 1].to_f32()
                                            * (((pr >> 8) & 0xFF) as f32 * sc + zr);
                                    }
                                }
                                out[row_m * out_dim + r] += acc;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
