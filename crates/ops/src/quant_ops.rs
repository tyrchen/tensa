//! Backend-generic dense BF16, MLX affine Q4/Q5/Q6/Q8, fused GeGLU, and fused LM-head argmax
//! compute kernels over [`tensa_core::Backend`] (`clade:DES-479`).
//!
//! Works uniformly across Apple Metal (Metal 2.4 / 3.1 / 4.0 / 4.1 NAX) and NVIDIA CUDA (SM80+
//! Tensor Cores) without backend-specific `#[cfg]` branches in downstream model crates.

use std::fmt;

use half::bf16;
use tensa_core::{
    Backend, BackendError, CommandList, DType, DeviceBuffer, DeviceKind, DeviceView,
    GemmDescriptor, GemmLayout, KernelEncoder, KernelLibrary, Placement, QuantView, Result,
};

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

/// Maximum number of threadgroups launched by fused LM-head argmax pass 1.
///
/// Callers allocating scratch partial buffers should allocate `LM_HEAD_ARGMAX_MAX_TGS * 4` bytes
/// each for `partial_vals` (`f32`) and `partial_idxs` (`u32`).
pub const LM_HEAD_ARGMAX_MAX_TGS: usize = 512;

/// Compiled backend-generic `tensa-ops` forward quantized & fused readout kernels.
pub struct SharedQuantOps<B: Backend> {
    is_cuda: bool,
    qmv_affine_packed: B::Kernel,
    qmm_affine_5b: B::Kernel,
    qmm_affine_6b: B::Kernel,
    qmv_geglu_packed: B::Kernel,
    embed_lookup_packed: B::Kernel,
    qmv_lm_head_argmax_packed: B::Kernel,
    qmv_affine_8b: B::Kernel,
    qmv_affine_4b: B::Kernel,
    qmv_affine_4b_nr2: Option<B::Kernel>,
    qmv_lm_head_logits_4b: Option<B::Kernel>,
    qmv_affine_8b_smallm: B::Kernel,
    qmv_affine_4b_smallm: B::Kernel,
    qmv_affine_4b_medm: Option<B::Kernel>,
    qmm_affine_4b_m16_tc: Option<B::Kernel>,
    qmm_affine_8b: B::Kernel,
    qmm_affine_4b: B::Kernel,
    qmm_nax_8b: Option<B::Kernel>,
    qmm_nax_4b: Option<B::Kernel>,
    qmm_nax_4b_bn64: Option<B::Kernel>,
    embed_lookup_q8: B::Kernel,
    embed_lookup_q4: B::Kernel,
    qmv_geglu_8b: B::Kernel,
    qmv_geglu_4b: B::Kernel,
    qmv_geglu_mul_8b: B::Kernel,
    qmv_geglu_mul_4b: B::Kernel,
    qmv_lm_head_argmax_bf16: B::Kernel,
    qmv_lm_head_argmax_8b: B::Kernel,
    qmv_lm_head_argmax_4b: B::Kernel,
    qmv_lm_head_argmax_bf16_masked: Option<B::Kernel>,
    qmv_lm_head_argmax_8b_masked: Option<B::Kernel>,
    qmv_lm_head_argmax_4b_masked: Option<B::Kernel>,
    argmax_reduce_partials_f32: B::Kernel,
    // Shared zero-cold-start dense BF16 GEMV / Tensor Core GEMM pipelines
    // (`dense_bf16.{cu,metal}`).
    bf16_gemv: B::Kernel,
    bf16_gemv_nr2: Option<B::Kernel>,
    bf16_gemv_smallm: B::Kernel,
    bf16_gemv_medm: Option<B::Kernel>,
    bf16_gemm_m16_tc: Option<B::Kernel>,
    bf16_gemm_m16n16_tc: Option<B::Kernel>,
    bf16_gemm_m16n8_tc: Option<B::Kernel>,
    bf16_gemm: B::Kernel,
    bf16_gemm_nax: Option<B::Kernel>,
    // Unified Marlin affine Q4/Q8 kernels (`dense_bf16.{cu,metal}`).
    marlin_q4_gemv_b1: Option<B::Kernel>,
    marlin_q8_gemv_b1: Option<B::Kernel>,
    marlin_q4_m16_tc: Option<B::Kernel>,
    marlin_q8_m16_tc: Option<B::Kernel>,
    marlin_q4_32x64_tc: Option<B::Kernel>,
    marlin_q8_32x64_tc: Option<B::Kernel>,
    marlin_q4_64x64_tc: Option<B::Kernel>,
    marlin_q8_64x64_tc: Option<B::Kernel>,
    marlin_q4_64x128_tc: Option<B::Kernel>,
    marlin_q8_64x128_tc: Option<B::Kernel>,
    marlin_q4_metal: Option<B::Kernel>,
    marlin_q8_metal: Option<B::Kernel>,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedQuantOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedQuantOps")
            .field("is_cuda", &self.is_cuda)
            .field("has_qmm_nax_8b", &self.qmm_nax_8b.is_some())
            .field("has_qmm_nax_4b", &self.qmm_nax_4b.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedQuantOps<B> {
    /// Loads and caches all shared quantized/fused kernels from the already-loaded `tensa-ops`
    /// library bound to `dev`.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or dummy buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        let caps = dev.caps();
        let is_cuda = caps.kind == DeviceKind::Cuda;
        let has_matrix_units = caps.has_matrix_units;
        Ok(Self {
            is_cuda,
            qmv_affine_packed: lib.kernel("qmv_affine_packed")?,
            qmm_affine_5b: lib.kernel("qmm_affine_5b")?,
            qmm_affine_6b: lib.kernel("qmm_affine_6b")?,
            qmv_geglu_packed: lib.kernel("qmv_geglu_packed")?,
            embed_lookup_packed: lib.kernel("embed_lookup_packed")?,
            qmv_lm_head_argmax_packed: lib.kernel("qmv_lm_head_argmax_packed")?,
            qmv_affine_8b: lib.kernel("qmv_affine_8b")?,
            qmv_affine_4b: lib.kernel("qmv_affine_4b")?,
            qmv_affine_4b_nr2: lib.kernel("qmv_affine_4b_nr2").ok(),
            qmv_lm_head_logits_4b: lib.kernel("qmv_lm_head_logits_4b").ok(),
            qmv_affine_8b_smallm: lib.kernel("qmv_affine_8b_smallm")?,
            qmv_affine_4b_smallm: lib.kernel("qmv_affine_4b_smallm")?,
            qmv_affine_4b_medm: lib.kernel("qmv_affine_4b_medm").ok(),
            qmm_affine_4b_m16_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("qmm_affine_4b_m16_tc").ok())
                .flatten(),
            qmm_affine_8b: lib.kernel("qmm_affine_8b")?,
            qmm_affine_4b: lib.kernel("qmm_affine_4b")?,
            qmm_nax_8b: has_matrix_units
                .then(|| lib.kernel("qmm_nax_8b").ok())
                .flatten(),
            qmm_nax_4b: has_matrix_units
                .then(|| lib.kernel("qmm_nax_4b").ok())
                .flatten(),
            qmm_nax_4b_bn64: has_matrix_units
                .then(|| lib.kernel("qmm_nax_4b_bn64").ok())
                .flatten(),
            embed_lookup_q8: lib.kernel("embed_lookup_q8")?,
            embed_lookup_q4: lib.kernel("embed_lookup_q4")?,
            qmv_geglu_8b: lib.kernel("qmv_geglu_8b")?,
            qmv_geglu_4b: lib.kernel("qmv_geglu_4b")?,
            qmv_geglu_mul_8b: lib.kernel("qmv_geglu_mul_8b")?,
            qmv_geglu_mul_4b: lib.kernel("qmv_geglu_mul_4b")?,
            qmv_lm_head_argmax_bf16: lib.kernel("qmv_lm_head_argmax_bf16")?,
            qmv_lm_head_argmax_8b: lib.kernel("qmv_lm_head_argmax_8b")?,
            qmv_lm_head_argmax_4b: lib.kernel("qmv_lm_head_argmax_4b")?,
            qmv_lm_head_argmax_bf16_masked: lib.kernel("qmv_lm_head_argmax_bf16_masked").ok(),
            qmv_lm_head_argmax_8b_masked: lib.kernel("qmv_lm_head_argmax_8b_masked").ok(),
            qmv_lm_head_argmax_4b_masked: lib.kernel("qmv_lm_head_argmax_4b_masked").ok(),
            argmax_reduce_partials_f32: lib.kernel("argmax_reduce_partials_f32")?,
            bf16_gemv: lib.kernel("bf16_gemv")?,
            bf16_gemv_nr2: is_cuda.then(|| lib.kernel("bf16_gemv_nr2").ok()).flatten(),
            bf16_gemv_smallm: lib.kernel("bf16_gemv_smallm")?,
            bf16_gemv_medm: is_cuda.then(|| lib.kernel("bf16_gemv_medm").ok()).flatten(),
            bf16_gemm_m16_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_m16_tc").ok())
                .flatten(),
            bf16_gemm_m16n16_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_m16n16_tc").ok())
                .flatten(),
            bf16_gemm_m16n8_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_m16n8_tc").ok())
                .flatten(),
            bf16_gemm: lib.kernel("bf16_gemm")?,
            bf16_gemm_nax: has_matrix_units
                .then(|| lib.kernel("bf16_gemm_nax").ok())
                .flatten(),
            marlin_q4_gemv_b1: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_gemv_b1").ok())
                .flatten(),
            marlin_q8_gemv_b1: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_gemv_b1").ok())
                .flatten(),
            marlin_q4_m16_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_m16_tc").ok())
                .flatten(),
            marlin_q8_m16_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_m16_tc").ok())
                .flatten(),
            marlin_q4_32x64_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_32x64_tc").ok())
                .flatten(),
            marlin_q8_32x64_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_32x64_tc").ok())
                .flatten(),
            marlin_q4_64x64_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_64x64_tc").ok())
                .flatten(),
            marlin_q8_64x64_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_64x64_tc").ok())
                .flatten(),
            marlin_q4_64x128_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_64x128_tc").ok())
                .flatten(),
            marlin_q8_64x128_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_64x128_tc").ok())
                .flatten(),
            marlin_q4_metal: (!is_cuda)
                .then(|| lib.kernel("marlin_affine_q4_gemm_bf16").ok())
                .flatten(),
            marlin_q8_metal: (!is_cuda)
                .then(|| lib.kernel("marlin_affine_q8_gemm_bf16").ok())
                .flatten(),
            dummy_buf: dev.alloc_buffer(64, Placement::Device)?,
        })
    }

    /// Encodes unified Marlin tile-repacked affine Q4/Q8 linear projection
    /// `out[m, N] = x[m, K] @ dequant(w_marlin)^T`:
    /// - On CUDA SM80+: `marlin_affine_q{4,8}_gemv_b1` (`m == 1`), `m16_tc` (`2..=32`), `64x128_tc`
    ///   (`m > 32`) hitting Tensor Core throughput.
    /// - On Metal: `marlin_affine_q{4,8}_gemm_bf16`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry, unsupported bits, or missing
    /// backend kernels.
    pub fn linear_marlin_affine(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinAffineView<'_, B>,
        out: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::linear_marlin_affine";
        if m == 0 {
            return Ok(());
        }
        if !matches!(w.bits, 4 | 8)
            || !matches!(w.group_size, 32 | 64 | 128)
            || w.out_dim == 0
            || w.in_dim == 0
            || !w.n_pad.is_multiple_of(16)
            || !w.k_pad.is_multiple_of(64)
            || w.n_pad < w.out_dim
            || w.k_pad < w.in_dim
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("invalid MarlinAffineView: {w:?}"),
            });
        }
        let m_s = m as usize;
        let n_s = w.out_dim as usize;
        let k_s = w.in_dim as usize;
        let num_nt = (w.n_pad as usize) / 16;
        let num_kt = (w.k_pad as usize) / 64;
        let w_need = num_nt * num_kt * 32 * 16 * if w.bits == 8 { 2 } else { 1 };
        let sb_need = num_nt * num_kt * 8 * 16;
        if x.len_bytes() < m_s * k_s * 2
            || out.len_bytes() < m_s * n_s * 2
            || w.w_marlin.len_bytes() < w_need
            || w.sb_marlin.len_bytes() < sb_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "Marlin affine buffer smaller than declared tile geometry".to_owned(),
            });
        }

        let p = MarlinAffineParams {
            m_dim: m,
            n_dim: w.out_dim,
            k_dim: w.in_dim,
            n_pad: w.n_pad,
            k_pad: w.k_pad,
            bits: w.bits,
            group_size: w.group_size,
            pad0: 0,
        };

        if self.is_cuda {
            let is_q8 = w.bits == 8;
            if m == 1 {
                let kern = if is_q8 {
                    self.marlin_q8_gemv_b1.as_ref()
                } else {
                    self.marlin_q4_gemv_b1.as_ref()
                }
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: KERNEL,
                    reason: "Marlin Q4/Q8 GEMV CUDA kernel unavailable".to_owned(),
                })?;
                batch.set_kernel(kern)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &p)?;
                return batch.dispatch_threadgroups((num_nt, 1, 1), (256, 1, 1));
            }
            let ctas_64x128 = n_s.div_ceil(128).saturating_mul(m_s.div_ceil(64));
            let ctas_64x64 = n_s.div_ceil(64).saturating_mul(m_s.div_ceil(64));
            let ctas_32x64 = n_s.div_ceil(64).saturating_mul(m_s.div_ceil(32));
            if m >= 192
                && ctas_64x128 >= 324
                && let Some(kern) = if is_q8 {
                    self.marlin_q8_64x128_tc.as_ref()
                } else {
                    self.marlin_q4_64x128_tc.as_ref()
                }
            {
                batch.set_kernel(kern)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &p)?;
                return batch
                    .dispatch_threadgroups((n_s.div_ceil(128), m_s.div_ceil(64), 1), (256, 1, 1));
            }
            if m >= 48
                && ctas_64x64 >= 216
                && let Some(kern) = if is_q8 {
                    self.marlin_q8_64x64_tc.as_ref()
                } else {
                    self.marlin_q4_64x64_tc.as_ref()
                }
            {
                batch.set_kernel(kern)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &p)?;
                return batch
                    .dispatch_threadgroups((n_s.div_ceil(64), m_s.div_ceil(64), 1), (128, 1, 1));
            }
            if m >= 24
                && ctas_32x64 >= 80
                && let Some(kern) = if is_q8 {
                    self.marlin_q8_32x64_tc.as_ref()
                } else {
                    self.marlin_q4_32x64_tc.as_ref()
                }
            {
                batch.set_kernel(kern)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &p)?;
                return batch
                    .dispatch_threadgroups((n_s.div_ceil(64), m_s.div_ceil(32), 1), (128, 1, 1));
            }
            let kern = if is_q8 {
                self.marlin_q8_m16_tc.as_ref()
            } else {
                self.marlin_q4_m16_tc.as_ref()
            }
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "Marlin Q4/Q8 m16 TC CUDA kernel unavailable".to_owned(),
            })?;
            batch.set_kernel(kern)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_marlin)?;
            batch.set_buffer(2, w.sb_marlin)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &p)?;
            return batch
                .dispatch_threadgroups((n_s.div_ceil(32), m_s.div_ceil(16), 1), (128, 1, 1));
        }

        let kern = if w.bits == 8 {
            self.marlin_q8_metal.as_ref()
        } else {
            self.marlin_q4_metal.as_ref()
        }
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "Marlin Q4/Q8 Metal kernel unavailable".to_owned(),
        })?;
        batch.set_kernel(kern)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_marlin)?;
        batch.set_buffer(2, w.sb_marlin)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &p)?;
        batch.dispatch_threadgroups((num_nt, m_s, 1), (32, 1, 1))
    }

    /// Encodes dense BF16 linear `y[m, n] = x[m, k] @ w[n, k]^T` using `tensa`'s unified
    /// zero-cold-start CUDA Tensor Core + GEMV schedule (`bf16_gemv_nr2` for `m == 1`,
    /// `bf16_gemm_m16{,n16,n8}_tc` for `4 <= m <= 16`, `bf16_gemm_nax` / `bf16_gemm` for
    /// variable-length prefill `m >= 17`, and pre-warmed `cuBLASLt` only for ultra-wide
    /// `n >= 16384` such as `lm_head`).
    ///
    /// Returns `Ok(true)` when the CUDA path encoded the op, or `Ok(false)` on non-CUDA backends
    /// so Metal callers retain their specialized Metal 4 NAX multi-tile / Split-K dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow or dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_cuda(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<bool> {
        if !self.is_cuda {
            return Ok(false);
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(true);
        }
        let m_u = u32::try_from(m).map_err(|_| BackendError::InvalidArgs {
            kernel: "SharedQuantOps::linear_bf16_cuda",
            reason: format!("m ({m}) exceeds u32"),
        })?;
        let k_u = u32::try_from(k).map_err(|_| BackendError::InvalidArgs {
            kernel: "SharedQuantOps::linear_bf16_cuda",
            reason: format!("k ({k}) exceeds u32"),
        })?;
        let n_u = u32::try_from(n).map_err(|_| BackendError::InvalidArgs {
            kernel: "SharedQuantOps::linear_bf16_cuda",
            reason: format!("n ({n}) exceeds u32"),
        })?;
        let has_bias = 0u32;

        // Pre-warmed `cuBLASLt` BF16 TC ONLY for ultra-wide matrices (`n >= 16384`, e.g. lm_head).
        // All projection matrices (`n < 16384`) use zero-cold-start NVRTC TC kernels so unseen
        // prompt lengths never trigger 58-81 ms `cuBLASLt` heuristic/JIT stalls, and decode
        // buckets `m in 4..=16` run faster than `cuBLASLt` inside pure-kernel CUDA Graphs.
        if m >= 4
            && n >= 16_384
            && enc.try_encode_gemm(
                B::reborrow(x_bf16),
                B::reborrow(w_bf16),
                None,
                B::reborrow(y_bf16),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                },
            )?
        {
            return Ok(true);
        }

        if m == 1 {
            if n >= 1024
                && let Some(ref nr2) = self.bf16_gemv_nr2
            {
                enc.set_kernel(nr2)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w_bf16)?;
                enc.set_buffer(2, self.dummy_buf.view())?;
                enc.set_buffer(3, y_bf16)?;
                enc.set_bytes(4, &k_u)?;
                enc.set_bytes(5, &n_u)?;
                enc.set_bytes(6, &has_bias)?;
                enc.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1))?;
                return Ok(true);
            }
            enc.set_kernel(&self.bf16_gemv)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &k_u)?;
            enc.set_bytes(5, &n_u)?;
            enc.set_bytes(6, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (2..=3).contains(&m) {
            enc.set_kernel(&self.bf16_gemv_smallm)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (4..=16).contains(&m)
            && (64..256).contains(&n)
            && k.is_multiple_of(64)
            && let Some(ref m16n8_tc) = self.bf16_gemm_m16n8_tc
        {
            enc.set_kernel(m16n8_tc)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(8), m.div_ceil(16), 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (4..=16).contains(&m)
            && (256..3_072).contains(&n)
            && k.is_multiple_of(64)
            && let Some(ref m16n16_tc) = self.bf16_gemm_m16n16_tc
        {
            enc.set_kernel(m16n16_tc)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(16), 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (4..=16).contains(&m)
            && n >= 256
            && k.is_multiple_of(64)
            && let Some(ref m16_tc) = self.bf16_gemm_m16_tc
        {
            enc.set_kernel(m16_tc)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(16), 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (4..=8).contains(&m) && n < 16_384 {
            enc.set_kernel(&self.bf16_gemv_smallm)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (9..=16).contains(&m)
            && n < 16_384
            && let Some(ref medm) = self.bf16_gemv_medm
        {
            enc.set_kernel(medm)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))?;
            return Ok(true);
        }

        if let Some(ref nax) = self.bf16_gemm_nax
            && m >= 128
            && n >= 512
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1))?;
        } else {
            enc.set_kernel(&self.bf16_gemm)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))?;
        }
        Ok(true)
    }

    /// Validates an affine Q4/Q5/Q6/Q8 weight view against input/output dimensions and buffer
    /// sizes.
    fn validate_quant_weight(kernel: &'static str, w: QuantView<'_, B>) -> Result<()> {
        if !matches!(w.bits, 4..=6 | 8) {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "unsupported affine bit width {} (expected 4, 5, 6 or 8)",
                    w.bits
                ),
            });
        }
        if !matches!(w.group_size, 32 | 64 | 128)
            || w.out_dim == 0
            || w.in_dim == 0
            || !w.in_dim.is_multiple_of(w.group_size)
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "invalid quant geometry: out_dim={}, in_dim={}, group_size={}",
                    w.out_dim, w.in_dim, w.group_size
                ),
            });
        }
        let groups = (w.in_dim / w.group_size) as usize;
        let w_need = (w.out_dim as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(w.bits as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "weight byte size overflow".to_owned(),
            })?
            / 8;
        let sb_need = (w.out_dim as usize)
            .checked_mul(groups)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "scales/biases byte size overflow".to_owned(),
            })?;
        if w.w_q.len_bytes() < w_need
            || w.scales.len_bytes() < sb_need
            || w.biases.len_bytes() < sb_need
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: "quantized weight buffer smaller than declared dimensions".to_owned(),
            });
        }
        Ok(())
    }

    /// Encodes affine-quantized linear projection `out[m, N] = x[m, K] @ dequant(w[N, K])^T`
    /// (`bits` in `{4, 5, 6, 8}`, `group_size` in `{32, 64, 128}`).
    ///
    /// Automatically dispatches `qmv_affine` (`m == 1`), `qmv_affine_smallm` (`2..=4`),
    /// `qmm_nax` (Metal 4 NAX / CUDA SM80+ Tensor Cores), or tiled `qmm_affine`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported bit width, geometry, or buffer bounds.
    pub fn linear_affine_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::linear_affine_quantized";
        if m == 0 {
            return Ok(());
        }
        Self::validate_quant_weight(KERNEL, w)?;
        let m_s = m as usize;
        let n_s = w.out_dim as usize;
        let k_s = w.in_dim as usize;
        let x_need = m_s
            .checked_mul(k_s)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "input byte size overflow".to_owned(),
            })?;
        let y_need = m_s
            .checked_mul(n_s)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "output byte size overflow".to_owned(),
            })?;
        if x.len_bytes() < x_need || out.len_bytes() < y_need {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required BF16 shape".to_owned(),
            });
        }

        if m <= 4 && matches!(w.bits, 5 | 6) {
            batch.set_kernel(&self.qmv_affine_packed)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, out)?;
            batch.set_bytes(5, &w.in_dim)?;
            batch.set_bytes(6, &w.out_dim)?;
            batch.set_bytes(7, &w.group_size)?;
            batch.set_bytes(8, &w.bits)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(4), m_s, 1), (128, 1, 1));
        }
        let has_bias = 0_u32;
        if m == 1 {
            if w.bits == 4
                && n_s > 8192
                && let Some(lm_pso) = self.qmv_lm_head_logits_4b.as_ref()
            {
                let num_tgs = n_s.div_ceil(64).clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
                let num_tgs_u32 =
                    u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
                        kernel: KERNEL,
                        reason: "num_tgs exceeds u32".to_owned(),
                    })?;
                batch.set_kernel(lm_pso)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_q)?;
                batch.set_buffer(2, w.scales)?;
                batch.set_buffer(3, w.biases)?;
                batch.set_buffer(4, out)?;
                batch.set_bytes(5, &w.in_dim)?;
                batch.set_bytes(6, &w.out_dim)?;
                batch.set_bytes(7, &w.group_size)?;
                batch.set_bytes(8, &num_tgs_u32)?;
                return batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1));
            }
            if w.bits == 4
                && !self.is_cuda
                && n_s <= 8192
                && let Some(nr2_pso) = self.qmv_affine_4b_nr2.as_ref()
            {
                batch.set_kernel(nr2_pso)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_q)?;
                batch.set_buffer(2, w.scales)?;
                batch.set_buffer(3, w.biases)?;
                batch.set_buffer(4, self.dummy_buf.view())?;
                batch.set_buffer(5, out)?;
                batch.set_bytes(6, &w.in_dim)?;
                batch.set_bytes(7, &w.out_dim)?;
                batch.set_bytes(8, &w.group_size)?;
                batch.set_bytes(9, &has_bias)?;
                return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
            }
            let pso = if w.bits == 8 {
                &self.qmv_affine_8b
            } else {
                &self.qmv_affine_4b
            };
            let rows_per_tg = if self.is_cuda { 8 } else { 16 };
            batch.set_kernel(pso)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &w.in_dim)?;
            batch.set_bytes(7, &w.out_dim)?;
            batch.set_bytes(8, &w.group_size)?;
            batch.set_bytes(9, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(rows_per_tg), 1, 1), (128, 1, 1));
        }

        // On wide SM80/SM120 GPUs (e.g. 188-SM Blackwell), `qmv_affine_4b_smallm` (`M = 2..=8`,
        // `ceil(N/8)` CTAs) and `qmv_affine_4b_medm` (`M = 9..=16`, `ceil(N/4)` CTAs) issue
        // 512 B coalesced contiguous bursts per warp and achieve ~1.2 TB/s vs `m16_tc`'s
        // 32 B/row strided loads (~430 GB/s at `M <= 16`, `clade:RES-312`). Dispatch `m16_tc`
        // for `M >= 17` (overridable via `TENSA_Q4_M16_TC_MIN_M`).
        let m16_tc_min_m = q4_m16_tc_min_m();
        if self.is_cuda
            && w.bits == 4
            && w.in_dim.is_multiple_of(64)
            && w.group_size >= 32
            && (m16_tc_min_m..=32).contains(&m)
            && let Some(m16_tc) = self.qmm_affine_4b_m16_tc.as_ref()
        {
            batch.set_kernel(m16_tc)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return batch
                .dispatch_threadgroups((n_s.div_ceil(32), m_s.div_ceil(16), 1), (128, 1, 1));
        }

        if (2..=4).contains(&m) || (self.is_cuda && w.bits == 4 && (2..=8).contains(&m)) {
            let pso = if w.bits == 8 {
                &self.qmv_affine_8b_smallm
            } else {
                &self.qmv_affine_4b_smallm
            };
            batch.set_kernel(pso)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
        }

        if self.is_cuda
            && w.bits == 4
            && (9..=16).contains(&m)
            && let Some(medm_pso) = self.qmv_affine_4b_medm.as_ref()
        {
            batch.set_kernel(medm_pso)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(4), 1, 1), (128, 1, 1));
        }

        let use_nax = if self.is_cuda {
            m_s >= 64 && n_s >= 64
        } else {
            m_s >= 4
        };
        if !self.is_cuda
            && w.bits == 4
            && m_s >= 16
            && n_s >= 64
            && w.in_dim.is_multiple_of(64)
            && w.group_size >= 64
            && let Some(nax64) = self.qmm_nax_4b_bn64.as_ref()
        {
            batch.set_kernel(nax64)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return batch
                .dispatch_threadgroups((n_s.div_ceil(64), m_s.div_ceil(32), 1), (128, 1, 1));
        }
        if use_nax
            && matches!(w.bits, 4 | 8)
            && let Some(nax) = if w.bits == 8 {
                self.qmm_nax_8b.as_ref()
            } else {
                self.qmm_nax_4b.as_ref()
            }
        {
            batch.set_kernel(nax)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return if self.is_cuda {
                let m_tile = if w.bits == 4 { 64 } else { 128 };
                batch.dispatch_threadgroups(
                    (n_s.div_ceil(128), m_s.div_ceil(m_tile), 1),
                    (256, 1, 1),
                )
            } else {
                batch.dispatch_threadgroups((n_s.div_ceil(32), m_s.div_ceil(32), 1), (128, 1, 1))
            };
        }

        self.encode_qmm_affine(batch, x, w, out, m, w.out_dim)
    }

    /// Encodes affine-quantized linear projection writing `[m, w.out_dim]` into column slice
    /// `col_offset..col_offset + w.out_dim` of a row-major `[m, out_stride]` BF16 matrix.
    ///
    /// Used by mixed-width fused projections so prefill (`m > 1`) executes one tiled GEMM per
    /// width component instead of `m` single-token matvecs per component.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported bit width, geometry, column bounds, or
    /// buffer size mismatches.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_affine_quantized_strided(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
        m: u32,
        out_stride: u32,
        col_offset: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::linear_affine_quantized_strided";
        if m == 0 {
            return Ok(());
        }
        Self::validate_quant_weight(KERNEL, w)?;
        if col_offset
            .checked_add(w.out_dim)
            .is_none_or(|end| end > out_stride)
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!(
                    "column slice {}..+{} exceeds out_stride {}",
                    col_offset, w.out_dim, out_stride
                ),
            });
        }
        if out_stride == w.out_dim && col_offset == 0 {
            return self.linear_affine_quantized(batch, x, w, out, m);
        }
        let m_s = m as usize;
        let k_s = w.in_dim as usize;
        let stride_s = out_stride as usize;
        let x_need = m_s
            .checked_mul(k_s)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "input byte size overflow".to_owned(),
            })?;
        let y_need = m_s
            .checked_mul(stride_s)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "output byte size overflow".to_owned(),
            })?;
        if x.len_bytes() < x_need || out.len_bytes() < y_need {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required strided BF16 shape".to_owned(),
            });
        }
        let col_byte_off =
            (col_offset as usize)
                .checked_mul(2)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: KERNEL,
                    reason: "column byte offset overflow".to_owned(),
                })?;
        if m == 1 {
            let row_bytes =
                (w.out_dim as usize)
                    .checked_mul(2)
                    .ok_or_else(|| BackendError::InvalidArgs {
                        kernel: KERNEL,
                        reason: "output row byte size overflow".to_owned(),
                    })?;
            return self.linear_affine_quantized(
                batch,
                x,
                w,
                out.subslice(col_byte_off, row_bytes)?,
                1,
            );
        }
        let sub_len =
            out.len_bytes()
                .checked_sub(col_byte_off)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: KERNEL,
                    reason: "column offset exceeds output buffer".to_owned(),
                })?;
        self.encode_qmm_affine(
            batch,
            x,
            w,
            out.subslice(col_byte_off, sub_len)?,
            m,
            out_stride,
        )
    }

    fn encode_qmm_affine(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
        m: u32,
        out_stride: u32,
    ) -> Result<()> {
        let m_s = m as usize;
        let n_s = w.out_dim as usize;
        let has_bias = 0_u32;
        let pso = match w.bits {
            5 => &self.qmm_affine_5b,
            6 => &self.qmm_affine_6b,
            8 => &self.qmm_affine_8b,
            _ => &self.qmm_affine_4b,
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, self.dummy_buf.view())?;
        batch.set_buffer(5, out)?;
        batch.set_bytes(6, &m)?;
        batch.set_bytes(7, &w.in_dim)?;
        batch.set_bytes(8, &w.out_dim)?;
        batch.set_bytes(9, &w.group_size)?;
        batch.set_bytes(10, &has_bias)?;
        batch.set_bytes(11, &out_stride)?;
        let tile_n = if self.is_cuda { 64 } else { 32 };
        batch.dispatch_threadgroups((n_s.div_ceil(tile_n), m_s.div_ceil(32), 1), (128, 1, 1))
    }

    fn packed_geglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        mul: Option<B::View<'_>>,
        out: B::View<'_>,
    ) -> Result<()> {
        let n = if mul.is_some() {
            w.out_dim
        } else {
            w.out_dim / 2
        };
        batch.set_kernel(&self.qmv_geglu_packed)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        let external = u32::from(mul.is_some());
        if let Some(input) = mul {
            batch.set_buffer(4, input)?;
        } else {
            batch.set_buffer(4, self.dummy_buf.view())?;
        }
        batch.set_buffer(5, out)?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &n)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.set_bytes(9, &w.bits)?;
        batch.set_bytes(10, &external)?;
        batch.dispatch_threadgroups(((n as usize).div_ceil(4), 1, 1), (128, 1, 1))
    }

    /// Encodes fused single-token (`M == 1`) affine-quantized gate+up projection + GeGLU:
    /// `out[inter] = gelu_tanh(bf16(gate[inter])) * bf16(up[inter])`, where `w` holds stacked
    /// `[gate; up]` with `w.out_dim == 2 * inter`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `w.out_dim` is odd, unsupported bit width/group
    /// size, or buffer bounds are insufficient.
    pub fn qmv_geglu_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::qmv_geglu_quantized";
        Self::validate_quant_weight(KERNEL, w)?;
        if !w.out_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("fused gate_up out_dim must be even, got {}", w.out_dim),
            });
        }
        let inter = w.out_dim / 2;
        if x.len_bytes() < (w.in_dim as usize) * 2 || out.len_bytes() < (inter as usize) * 2 {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required BF16 shape".to_owned(),
            });
        }

        if matches!(w.bits, 5 | 6) {
            return self.packed_geglu(batch, x, w, None, out);
        }
        let pso = if w.bits == 8 {
            &self.qmv_geglu_8b
        } else {
            &self.qmv_geglu_4b
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &w.in_dim)?;
        batch.set_bytes(6, &inter)?;
        batch.set_bytes(7, &w.group_size)?;
        batch.dispatch_threadgroups(((inter as usize).div_ceil(8), 1, 1), (128, 1, 1))
    }

    /// Encodes fused single-token (`M == 1`) affine-quantized projection + GeGLU elementwise
    /// multiply: `out[n] = gelu_tanh(bf16(dot(x, W[n]))) * bf16(mul_in[n])` (`NR = 1`, 4 rows/TG).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported bit width, group size, or buffer
    /// bounds.
    pub fn qmv_geglu_mul_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        mul_in: B::View<'_>,
        out: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::qmv_geglu_mul_quantized";
        Self::validate_quant_weight(KERNEL, w)?;
        let n_s = w.out_dim as usize;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || mul_in.len_bytes() < n_s * 2
            || out.len_bytes() < n_s * 2
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required BF16 shape".to_owned(),
            });
        }
        if matches!(w.bits, 5 | 6) {
            return self.packed_geglu(batch, x, w, Some(mul_in), out);
        }
        let pso = if w.bits == 8 {
            &self.qmv_geglu_mul_8b
        } else {
            &self.qmv_geglu_mul_4b
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, mul_in)?;
        batch.set_buffer(5, out)?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &w.out_dim)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.dispatch_threadgroups((n_s.div_ceil(4), 1, 1), (128, 1, 1))
    }

    /// Encodes affine-quantized (`Q4`/`Q5`/`Q6`/`Q8`) embedding lookup `out[seq_len, D] =
    /// dequant(table[ids])
    /// * scale`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid weight geometry or buffer bounds.
    pub fn embed_lookup_affine_quantized(
        &self,
        batch: &mut B::Batch,
        ids: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
        seq_len: u32,
        scale: f32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::embed_lookup_affine_quantized";
        if seq_len == 0 {
            return Ok(());
        }
        Self::validate_quant_weight(KERNEL, w)?;
        let out_need = (seq_len as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "output byte size overflow".to_owned(),
            })?;
        if ids.len_bytes() < (seq_len as usize) * 4 || out.len_bytes() < out_need {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "ids or output buffer smaller than required shape".to_owned(),
            });
        }

        let packed = matches!(w.bits, 5 | 6);
        let pso = if packed {
            &self.embed_lookup_packed
        } else if w.bits == 8 {
            &self.embed_lookup_q8
        } else {
            &self.embed_lookup_q4
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, ids)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &seq_len)?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &w.out_dim)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.set_bytes(9, &scale)?;
        if packed {
            batch.set_bytes(10, &w.bits)?;
        }
        batch.dispatch_threads((w.in_dim as usize, seq_len as usize, 1), (256, 1, 1))
    }

    /// Encodes 2-pass fused BF16 LM-head matvec + argmax directly into `out_idx[0]` (`u32`),
    /// avoiding materialization of `[vocab]` logits in VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on empty dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_bf16";
        if vocab == 0 || k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("vocab and k must be positive, got vocab={vocab}, k={k}"),
            });
        }
        let w_need = (vocab as usize)
            .checked_mul(k as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "weight byte size overflow".to_owned(),
            })?;
        let num_tgs = (vocab as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if x.len_bytes() < (k as usize) * 2
            || w.len_bytes() < w_need
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required LM-head argmax shape".to_owned(),
            });
        }

        batch.set_kernel(&self.qmv_lm_head_argmax_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, B::reborrow(partial_vals))?;
        batch.set_buffer(3, B::reborrow(partial_idxs))?;
        batch.set_bytes(4, &k)?;
        batch.set_bytes(5, &vocab)?;
        batch.set_bytes(6, &num_tgs_u32)?;
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;

        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    /// Encodes 2-pass fused affine-quantized (`Q4`/`Q5`/`Q6`/`Q8`) LM-head matvec + argmax directly
    /// into `out_idx[0]` (`u32`), avoiding materialization of `[vocab]` logits in VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported quantization spec or undersized
    /// buffers.
    pub fn lm_head_argmax_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_quantized";
        Self::validate_quant_weight(KERNEL, w)?;
        let num_tgs = (w.out_dim as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required LM-head argmax shape".to_owned(),
            });
        }

        let packed = matches!(w.bits, 5 | 6);
        let pso = if packed {
            &self.qmv_lm_head_argmax_packed
        } else if w.bits == 8 {
            &self.qmv_lm_head_argmax_8b
        } else {
            &self.qmv_lm_head_argmax_4b
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, B::reborrow(partial_vals))?;
        batch.set_buffer(5, B::reborrow(partial_idxs))?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &w.out_dim)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.set_bytes(9, &num_tgs_u32)?;
        if packed {
            batch.set_bytes(10, &w.bits)?;
        }
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;

        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    /// Returns `true` when fused `allow_mask` sparse LM-head argmax kernels are available for the
    /// requested weight format (`bits = None` for BF16, `Some(4)` or `Some(8)` for affine Q4/Q8).
    #[must_use]
    pub const fn has_masked_lm_head_argmax(&self, bits: Option<u32>) -> bool {
        match bits {
            None => self.qmv_lm_head_argmax_bf16_masked.is_some(),
            Some(8) => self.qmv_lm_head_argmax_8b_masked.is_some(),
            Some(4) => self.qmv_lm_head_argmax_4b_masked.is_some(),
            _ => false,
        }
    }

    /// Encodes 2-pass fused BF16 LM-head matvec + argmax with sparse `allow_mask` bit-skipping
    /// (`clade:DES-541` #I8), skipping all HBM weight loads for disallowed vocabulary rows.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unavailable or buffers are undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_bf16_masked(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        allow_mask: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_bf16_masked";
        let Some(ref pso) = self.qmv_lm_head_argmax_bf16_masked else {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "masked BF16 LM-head argmax unavailable on this backend".to_owned(),
            });
        };
        let mask_bytes = (vocab as usize).div_ceil(32) * 4;
        let num_tgs = (vocab as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if vocab == 0
            || k == 0
            || allow_mask.len_bytes() < mask_bytes
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required masked LM-head argmax shape".to_owned(),
            });
        }
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, allow_mask)?;
        batch.set_buffer(3, B::reborrow(partial_vals))?;
        batch.set_buffer(4, B::reborrow(partial_idxs))?;
        batch.set_bytes(5, &k)?;
        batch.set_bytes(6, &vocab)?;
        batch.set_bytes(7, &num_tgs_u32)?;
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;
        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    /// Encodes 2-pass fused Q4/Q8 LM-head matvec + argmax with sparse `allow_mask` bit-skipping
    /// (`clade:DES-541` #I8), skipping entire CTAs and weight rows denied by `tensa-guidance`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unavailable or buffers are undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_quantized_masked(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        allow_mask: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_quantized_masked";
        Self::validate_quant_weight(KERNEL, w)?;
        let pso = match w.bits {
            8 => self.qmv_lm_head_argmax_8b_masked.as_ref(),
            4 => self.qmv_lm_head_argmax_4b_masked.as_ref(),
            _ => None,
        };
        let Some(pso) = pso else {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!(
                    "masked Q{} LM-head argmax unavailable on this backend",
                    w.bits
                ),
            });
        };
        let mask_bytes = (w.out_dim as usize).div_ceil(32) * 4;
        let num_tgs = (w.out_dim as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || allow_mask.len_bytes() < mask_bytes
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required masked LM-head argmax shape".to_owned(),
            });
        }
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, allow_mask)?;
        batch.set_buffer(5, B::reborrow(partial_vals))?;
        batch.set_buffer(6, B::reborrow(partial_idxs))?;
        batch.set_bytes(7, &w.in_dim)?;
        batch.set_bytes(8, &w.out_dim)?;
        batch.set_bytes(9, &w.group_size)?;
        batch.set_bytes(10, &num_tgs_u32)?;
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;
        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    fn encode_argmax_reduce(
        &self,
        batch: &mut B::Batch,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        batch.set_kernel(&self.argmax_reduce_partials_f32)?;
        batch.set_buffer(0, partial_vals)?;
        batch.set_buffer(1, partial_idxs)?;
        batch.set_buffer(2, out_idx)?;
        batch.set_bytes(3, &count)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }
}

fn q4_m16_tc_min_m() -> u32 {
    static MIN_M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MIN_M.get_or_init(|| {
        std::env::var("TENSA_Q4_M16_TC_MIN_M")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&m| (2..=33).contains(&m))
            .unwrap_or(17)
    })
}
